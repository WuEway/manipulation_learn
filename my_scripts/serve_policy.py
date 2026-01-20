#!/usr/bin/env python3
"""Serve a trained LeRobot policy via WebSocket.

Usage:
    # Serve pickup_takeout model
    python serve_policy.py \
        --checkpoint outputs/train/act_woosh_pickup_takeout/checkpoints/last/pretrained_model \
        --port 8000

    # Serve pull_press_merged model
    python serve_policy.py \
        --checkpoint outputs/train/act_woosh_pull_press_merged/checkpoints/last/pretrained_model \
        --port 8001

Client can connect via WebSocket and send observations in the format:
{
    "observation.state": np.array([38,]),  # state vector
    "observation.images.head": np.array([3, 480, 848]),  # CHW format
    "observation.images.left_wrist": np.array([3, 480, 848]),
    "observation.images.right_wrist": np.array([3, 480, 848]),
}

Server returns:
{
    "actions": np.array([chunk_size, 27])  # action chunk
}
"""

import argparse
import json
import logging
import socket
import sys
from pathlib import Path

import torch

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from serving.websocket_server import WebsocketPolicyServer


def load_policy(checkpoint_path: str, device: str = "cuda"):
    """Load a trained policy from checkpoint.
    如果checkpoint_path是一个本地目录，则从该目录加载模型，否则被视为repo_id从HF Hub加载。
    
    参考官方例程：
        policy = ACTPolicy.from_pretrained(HF_MODEL_ID)
    
    注意：不能直接使用 PreTrainedConfig.from_pretrained()，因为需要先 import 
    对应的 Config 类来触发 register_subclass 装饰器。直接使用具体 Policy 类的
    from_pretrained() 方法可以避免这个问题。
    """
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    logging.info(f"Loading policy from: {checkpoint_path}")
    
    # 读取 config.json 获取 policy type
    config_file = checkpoint_path / "config.json"
    if not config_file.exists():
        raise FileNotFoundError(f"config.json not found in: {checkpoint_path}")
    
    with open(config_file, "r") as f:
        config_dict = json.load(f)
    
    policy_type = config_dict.get("type")
    logging.info(f"Detected policy type: {policy_type}")
    
    # 根据 policy type 导入对应的 Policy 类并加载
    # 这样可以避免 PreTrainedConfig 的 choice registry 问题
    if policy_type == "act":
        from lerobot.policies.act.modeling_act import ACTPolicy
        policy = ACTPolicy.from_pretrained(str(checkpoint_path))
    elif policy_type == "diffusion":
        from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
        policy = DiffusionPolicy.from_pretrained(str(checkpoint_path))
    elif policy_type == "vqbet":
        from lerobot.policies.vqbet.modeling_vqbet import VQBeTPolicy
        policy = VQBeTPolicy.from_pretrained(str(checkpoint_path))
    elif policy_type == "pi0":
        from lerobot.policies.pi0.modeling_pi0 import PI0Policy
        policy = PI0Policy.from_pretrained(str(checkpoint_path))
    else:
        raise ValueError(f"Unknown policy type: {policy_type}")
    
    policy.to(device)
    policy.eval()
    
    logging.info(f"Policy loaded successfully. Type: {policy_type}, Device: {device}")
    return policy


def load_processors(policy, checkpoint_path: str):
    """Load preprocessor and postprocessor from checkpoint.
    
    参考官方例程：
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=policy,              # 传入 policy 对象
            pretrained_path=HF_MODEL_ID,
            dataset_stats=dataset.meta.stats,
        )
    
    注意：当从 pretrained_path 加载时，processor 会从 checkpoint 中的
    preprocessor.json 和 postprocessor.json 读取配置，所以 dataset_stats
    不是必须的（已经保存在 json 文件中）。
    """
    from lerobot.policies.factory import make_pre_post_processors
    
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy,  # 传入 policy 对象，与官方一致
        pretrained_path=str(checkpoint_path),
        # dataset_stats 不需要传入，因为已经保存在 preprocessor.json 中
    )
    
    logging.info("Preprocessor and postprocessor loaded successfully")
    return preprocessor, postprocessor


def get_policy_metadata(policy, checkpoint_path: str) -> dict:
    """Extract metadata from policy for client."""
    config = policy.config
    
    metadata = {
        "policy_type": config.type,
        "checkpoint": str(checkpoint_path),
        "chunk_size": getattr(config, 'chunk_size', None),
        "n_action_steps": getattr(config, 'n_action_steps', None),
    }
    
    # Add feature info if available
    if hasattr(config, 'input_features') and config.input_features:
        metadata["input_features"] = {
            k: {"shape": list(v.shape)} for k, v in config.input_features.items()
        }
    if hasattr(config, 'output_features') and config.output_features:
        metadata["output_features"] = {
            k: {"shape": list(v.shape)} for k, v in config.output_features.items()
        }
    
    return metadata


def main():
    parser = argparse.ArgumentParser(description="Serve a trained LeRobot policy via WebSocket")
    parser.add_argument(
        "--checkpoint", 
        type=str, 
        required=True,
        help="Path to the pretrained_model directory"
    )
    parser.add_argument(
        "--port", 
        type=int, 
        default=8000,
        help="Port to serve on (default: 8000)"
    )
    parser.add_argument(
        "--host", 
        type=str, 
        default="0.0.0.0",
        help="Host to bind to (default: 0.0.0.0)"
    )
    parser.add_argument(
        "--device", 
        type=str, 
        default="cuda",
        help="Device to run inference on (default: cuda)"
    )
    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    # 1. Load policy 训练好的模型
    policy = load_policy(args.checkpoint, args.device)
    
    # 2. Load processors 传感器数据到深度学习数据的转换器
    preprocessor, postprocessor = load_processors(policy, args.checkpoint)
    
    # 3. Get policy metadata，用于客户端了解模型信息
    metadata = get_policy_metadata(policy, args.checkpoint)
    
    # Get network info for logging
    hostname = socket.gethostname()
    try:
        local_ip = socket.gethostbyname(hostname)
    except socket.gaierror:
        local_ip = "unknown"
    
    logging.info(f"Server info - Hostname: {hostname}, IP: {local_ip}")
    logging.info(f"Policy metadata: {metadata}")

    # 4. Create and start WebSocket server
    server = WebsocketPolicyServer(
        policy=policy,
        preprocessor=preprocessor,
        postprocessor=postprocessor,
        host=args.host,
        port=args.port,
        metadata=metadata,
    )
    
    logging.info(f"Starting server on ws://{args.host}:{args.port}")
    logging.info("Press Ctrl+C to stop")
    
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logging.info("Server stopped")


if __name__ == "__main__":
    main()
