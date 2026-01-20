"""Test client for verifying the WebSocket policy server with real dataset.

Usage:
    # First, start the server in one terminal:
    python serve_policy.py \
        --checkpoint outputs/train/act_woosh_pickup_takeout/checkpoints/last/pretrained_model \
        --port 8000

    # Then, run this test in another terminal:
    python test_client.py --host localhost --port 8078 \
        --dataset local/woosh_pickup_takeout \
        --num_samples 50
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

# Add my_scripts to path
sys.path.insert(0, "/home/wuyiwei/my_code/lerobot/my_scripts")

from serving.websocket_client import WebsocketClientPolicy, ActionChunkBroker

def load_lerobot_dataset(repo_id: str):
    """ 加载真实LeRobot数据集 """
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    
    print(f"Loading dataset: {repo_id} ...")
    dataset = LeRobotDataset(repo_id)
    print(f"  Total frames: {len(dataset)}")
    print(f"  Features: {list(dataset.meta.features.keys())}")
    
    # Get episode info
    episodes = dataset.meta.episodes
    print(f"  Episodes: {len(episodes)}")
    
    return dataset


def dataset_sample_to_observation(sample: dict) -> dict:
    """从数据集中提取observation数据，发送给模型推理
    
    Dataset format (from training):
        - observation.state: (38,) float32
        - observation.images.*: (3, H, W) uint8 (CHW format)
        - action: (27,) float32 (ground truth)
    
    Inference format (for server):
        - observation.state: (38,) float32
        - observation.images.*: (3, H, W) uint8 (CHW format)
    """
    obs = {}
    
    for key, value in sample.items():
        if key.startswith("observation."):
            if isinstance(value, torch.Tensor):
                value = value.numpy()
            
            # Images: ensure CHW format and uint8
            if "images" in key:
                # Dataset stores as (C, H, W) in float32 [0, 1] or uint8 [0, 255]
                if value.dtype in [np.float32, np.float64]:
                    # Convert from [0, 1] to [0, 255] uint8
                    value = (value * 255).clip(0, 255).astype(np.uint8)
                obs[key] = value
            else:
                # State: keep as float32
                obs[key] = value.astype(np.float32)
    
    return obs


def get_ground_truth_action(sample: dict) -> np.ndarray:
    """从数据集中action数据，作为ground truth"""
    action = sample["action"]
    if isinstance(action, torch.Tensor):
        action = action.numpy()
    return action.astype(np.float32)


def compute_action_error(predicted: np.ndarray, ground_truth: np.ndarray) -> dict:
    """评估action vs GT action的误差指标的具体步骤
    
    Args:
        predicted: (chunk_size, action_dim) or (action_dim,)
        ground_truth: (action_dim,) - single frame ground truth
    
    Returns:
        Error metrics dictionary
    """
    # Use first predicted action (corresponds to current frame)
    if predicted.ndim == 2:
        # 如果维度是(chunk_size, action_dim),则取chunk的第一个
        pred_action = predicted[0]
    else:
        # 否则说明是(action_dim,),直接使用
        pred_action = predicted
    
    # Split into components for detailed analysis
    # Action format: 14 arm joints + 12 hand + 1 task_done = 27
    arm_pred = pred_action[:14]
    arm_gt = ground_truth[:14]
    hand_pred = pred_action[14:26]
    hand_gt = ground_truth[14:26]
    done_pred = pred_action[26]
    done_gt = ground_truth[26]
    
    # Compute errors
    arm_mae = np.abs(arm_pred - arm_gt).mean()
    hand_mae = np.abs(hand_pred - hand_gt).mean()
    total_mae = np.abs(pred_action - ground_truth).mean()
    total_mse = ((pred_action - ground_truth) ** 2).mean()
    
    # Arm joints are in radians, convert to degrees for interpretability
    arm_mae_deg = np.rad2deg(arm_mae)
    
    return {
        "total_mae": total_mae,
        "total_mse": total_mse,
        "total_rmse": np.sqrt(total_mse),
        "arm_mae_rad": arm_mae,
        "arm_mae_deg": arm_mae_deg,
        "hand_mae": hand_mae,
        "task_done_error": abs(done_pred - done_gt),
        "task_done_pred": done_pred,
        "task_done_gt": done_gt,
    }


def test_with_dataset(client: WebsocketClientPolicy, dataset, 
                      num_samples: int = 50, episode_idx: int = None):
    """从整个数据集/episodes挑选若干单帧进行 accuracy 测试"""
    print("\n" + "=" * 60)
    print("Test: Model Predictions vs Ground Truth")
    print("=" * 60)
    
    # Select samples to test
    total_frames = len(dataset)
    
    # LeRobot 的 dataset是按 frames 存储的，比如 woosh_pickup_takeout 有 38018 个 frames
    # 想要获取某个 frame 数据，就要指定 dataset[idx] 中的 idx 范围

    if episode_idx is not None:
        # 如果想要测试特定 episode 的 frames，就要先获取该 episode 的起止 idx
        from_idx = dataset.meta.episodes[episode_idx]["dataset_from_index"]
        to_idx = dataset.meta.episodes[episode_idx]["dataset_to_index"]
        sample_indices = list(range(from_idx, min(to_idx, from_idx + num_samples)))
        print(f"Testing episode {episode_idx}: frames {from_idx} to {to_idx}")
    else:
        # 否则，从整个 dataset 中均匀采样
        sample_indices = np.linspace(0, total_frames - 1, num_samples, dtype=int).tolist()
        print(f"Testing {num_samples} samples evenly distributed across dataset")
    
    print(f"Sample indices: {sample_indices[:5]}...{sample_indices[-5:]}")
    
    # Collect metrics
    all_errors = []
    inference_times = []
    
    print(f"\nRunning inference on {len(sample_indices)} samples...")
    for i, idx in enumerate(sample_indices):
        sample = dataset[idx]
        
        # Convert to observation format
        obs = dataset_sample_to_observation(sample)
        gt_action = get_ground_truth_action(sample)
        
        # 运行模型推理
        t0 = time.time()
        result = client.infer(obs)
        t1 = time.time()
        
        pred_actions = result["actions"]  # (chunk_size, action_dim)
        inference_times.append((t1 - t0) * 1000)
        
        # Compute errors
        errors = compute_action_error(pred_actions, gt_action)
        all_errors.append(errors)
        
        # Progress indicator
        if (i + 1) % 10 == 0 or i == 0:
            print(f"  [{i+1:3d}/{len(sample_indices)}] "
                  f"MAE: {errors['total_mae']:.4f}, "
                  f"Arm(deg): {errors['arm_mae_deg']:.2f}°, "
                  f"Hand: {errors['hand_mae']:.4f}, "
                  f"Time: {inference_times[-1]:.1f}ms")
    
    # 总计所有样本的误差统计
    print("\n" + "-" * 60)
    print("Error Statistics (across all samples):")
    print("-" * 60)
    
    metrics = {}
    for key in all_errors[0].keys():
        if key.startswith("task_done"):
            continue
        values = [e[key] for e in all_errors]
        metrics[key] = {
            "mean": np.mean(values),
            "std": np.std(values),
            "min": np.min(values),
            "max": np.max(values),
            "median": np.median(values),
        }
    
    print(f"\n{'Metric':<20} {'Mean':>10} {'Std':>10} {'Min':>10} {'Max':>10}")
    print("-" * 60)
    for key, stats in metrics.items():
        print(f"{key:<20} {stats['mean']:>10.4f} {stats['std']:>10.4f} "
              f"{stats['min']:>10.4f} {stats['max']:>10.4f}")
    
    # Task done accuracy
    done_correct = sum(1 for e in all_errors 
                       if (e['task_done_pred'] > 0.5) == (e['task_done_gt'] > 0.5))
    done_accuracy = done_correct / len(all_errors) * 100
    print(f"\nTask Done Accuracy: {done_correct}/{len(all_errors)} ({done_accuracy:.1f}%)")
    
    # Inference latency
    times = np.array(inference_times)
    print(f"\nInference Latency (ms):")
    print(f"  Mean: {times.mean():.2f}, Std: {times.std():.2f}, "
          f"Min: {times.min():.2f}, Max: {times.max():.2f}")
    
    # Quality assessment
    print("\n" + "-" * 60)
    print("Quality Assessment:")
    print("-" * 60)
    
    arm_mae_deg = metrics['arm_mae_deg']['mean']
    hand_mae = metrics['hand_mae']['mean']
    
    if arm_mae_deg < 5:
        arm_quality = "✅ Excellent (< 5°)"
    elif arm_mae_deg < 10:
        arm_quality = "⚠️  Good (5-10°)"
    elif arm_mae_deg < 20:
        arm_quality = "⚠️  Fair (10-20°)"
    else:
        arm_quality = "❌ Poor (> 20°)"
    
    if hand_mae < 0.05:
        hand_quality = "✅ Excellent (< 0.05)"
    elif hand_mae < 0.1:
        hand_quality = "⚠️  Good (0.05-0.1)"
    elif hand_mae < 0.2:
        hand_quality = "⚠️  Fair (0.1-0.2)"
    else:
        hand_quality = "❌ Poor (> 0.2)"
    
    print(f"  Arm Joint Error:  {arm_mae_deg:.2f}° - {arm_quality}")
    print(f"  Hand Joint Error: {hand_mae:.4f} - {hand_quality}")
    print(f"  Task Done Acc:    {done_accuracy:.1f}%")
    
    return metrics


def test_episode_trajectory(client: WebsocketClientPolicy, dataset, 
                            episode_idx: int = 0, max_steps: int = 100):
    """整个episode的轨迹测试"""
    print("\n" + "=" * 60)
    print(f"Test: Episode Trajectory (Episode {episode_idx})")
    print("=" * 60)
    
    # Get episode frames
    from_idx = dataset.meta.episodes[episode_idx]["dataset_from_index"]
    to_idx = dataset.meta.episodes[episode_idx]["dataset_to_index"]
    episode_length = to_idx - from_idx
    
    print(f"Episode {episode_idx}: {episode_length} frames (indices {from_idx}-{to_idx})")
    
    # 使用ActionChunkBroker模拟真实部署
    broker = ActionChunkBroker(client, action_horizon=10)
    
    num_steps = min(max_steps, episode_length)
    print(f"Simulating {num_steps} control steps...")
    
    all_errors = []
    step_times = []
    
    for step in range(num_steps):
        frame_idx = from_idx + step
        sample = dataset[frame_idx]
        
        obs = dataset_sample_to_observation(sample)
        gt_action = get_ground_truth_action(sample)

        # 模型一次推理预测 N 步,每次执行 1 步
        # 使用broker 缓存 10步的action到缓冲区,每次调用 get_action 都从缓冲区获取单步action,
        # 直到缓冲区空了再调用 infer       
        t0 = time.time()
        pred_action = broker.get_action(obs)  # Single action from broker
        t1 = time.time()
        
        step_times.append((t1 - t0) * 1000)
        
        # Compute error for single action
        errors = compute_action_error(pred_action, gt_action)
        all_errors.append(errors)
        
        # Progress (every 20 steps)
        if (step + 1) % 20 == 0:
            recent_mae = np.mean([e['total_mae'] for e in all_errors[-20:]])
            recent_arm = np.mean([e['arm_mae_deg'] for e in all_errors[-20:]])
            print(f"  Step {step+1:3d}: MAE={recent_mae:.4f}, Arm={recent_arm:.2f}°, "
                  f"Time={step_times[-1]:.1f}ms")
    
    # Summary
    print("\n" + "-" * 60)
    print("Trajectory Summary:")
    print("-" * 60)
    
    arm_errors = [e['arm_mae_deg'] for e in all_errors]
    hand_errors = [e['hand_mae'] for e in all_errors]
    
    print(f"  Arm MAE:  Mean={np.mean(arm_errors):.2f}°, Max={np.max(arm_errors):.2f}°")
    print(f"  Hand MAE: Mean={np.mean(hand_errors):.4f}, Max={np.max(hand_errors):.4f}")
    print(f"  Step Time: Mean={np.mean(step_times):.2f}ms, "
          f"First={step_times[0]:.2f}ms (with inference)")
    
    # Check if task_done is predicted correctly near end
    end_errors = all_errors[-10:] if len(all_errors) >= 10 else all_errors
    done_preds = [e['task_done_pred'] for e in end_errors]
    print(f"  Task Done (last 10 steps): {[f'{p:.2f}' for p in done_preds]}")
    
    return all_errors


def test_latency_benchmark(client: WebsocketClientPolicy, dataset, num_iterations: int = 20):
    """推理延迟测试"""
    print("\n" + "=" * 60)
    print("Test: Latency Benchmark (Real Data)")
    print("=" * 60)
    
    # Get a real sample
    sample = dataset[0]
    obs = dataset_sample_to_observation(sample)
    
    print("Input observation shapes:")
    for k, v in obs.items():
        print(f"  {k}: {v.shape} ({v.dtype})")
    
    # Warmup
    print("\nWarming up...")
    for _ in range(3):
        client.infer(obs)
    
    # Benchmark
    print(f"Running {num_iterations} inference calls...")
    times = []
    for i in range(num_iterations):
        t0 = time.time()
        result = client.infer(obs)
        t1 = time.time()
        times.append((t1 - t0) * 1000)
    
    times = np.array(times)
    print(f"\nLatency statistics (ms):")
    print(f"  Min:    {times.min():.2f}")
    print(f"  Max:    {times.max():.2f}")
    print(f"  Mean:   {times.mean():.2f}")
    print(f"  Median: {np.median(times):.2f}")
    print(f"  Std:    {times.std():.2f}")
    print(f"  P95:    {np.percentile(times, 95):.2f}")
    print(f"  P99:    {np.percentile(times, 99):.2f}")
    
    # Throughput
    fps = 1000 / times.mean()
    print(f"\nThroughput: {fps:.1f} Hz")
    
    print("\n✅ Latency benchmark PASSED!")


def main():
    parser = argparse.ArgumentParser(description="Test WebSocket policy with real dataset")
    parser.add_argument("--host", type=str, default="localhost", help="Server host")
    parser.add_argument("--port", type=int, default=8000, help="Server port")
    parser.add_argument("--dataset", type=str, default="local/woosh_pickup_takeout",
                        help="LeRobot dataset repo_id to use for testing")
    parser.add_argument("--num_samples", type=int, default=50,
                        help="Number of samples to test")
    parser.add_argument("--episode", type=int, default=None,
                        help="Specific episode index to test (default: sample across all)")
    parser.add_argument("--test", type=str, default="all", 
                        choices=["all", "accuracy", "trajectory", "latency"],
                        help="Which test to run")
    args = parser.parse_args()
    
    logging.basicConfig(level=logging.INFO)
    
    print("=" * 60)
    print("WebSocket Policy Test with Real Dataset")
    print("=" * 60)
    
    # 1. 加载真实数据集
    dataset = load_lerobot_dataset(args.dataset)
    
    # 2. 连接到WebSocket服务器
    print(f"\nConnecting to ws://{args.host}:{args.port} ...")
    client = WebsocketClientPolicy(host=args.host, port=args.port)
    
    print(f"\nServer metadata:")
    metadata = client.get_server_metadata()
    for k, v in metadata.items():
        print(f"  {k}: {v}")
    
    # 4. 根据用户选择的测试类型（精度/轨迹）执行测试
    try:
        if args.test in ["all", "accuracy"]:
            test_with_dataset(client, dataset, 
                              num_samples=args.num_samples,
                              episode_idx=args.episode)
        
        if args.test in ["all", "trajectory"]:
            # Test first episode trajectory
            test_episode_trajectory(client, dataset, 
                                    episode_idx=args.episode or 0,
                                    max_steps=100)
        
        if args.test in ["all", "latency"]:
            test_latency_benchmark(client, dataset)
        
        print("\n" + "=" * 60)
        print("🎉 All tests completed!")
        print("=" * 60)
        
    finally:
        client.close()


if __name__ == "__main__":
    main()
