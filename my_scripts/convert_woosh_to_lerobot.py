"""将 Woosh 数据转换为 LeRobot 数据集格式 (v3.0)

用法:
    # 转换单个任务（推荐用于单独训练DP）
    python convert_woosh_to_lerobot.py --task 提外卖
    python convert_woosh_to_lerobot.py --task 拉向上拉和压箱子
    python convert_woosh_to_lerobot.py --task 拉向上拉和压箱子带干扰
    
    # 转换所有任务到各自独立的数据集
    python convert_woosh_to_lerobot.py --all
"""

import argparse
import json
import shutil
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.constants import HF_LEROBOT_HOME


# Woosh 数据目录配置
DATASET_ROOT = "/mnt/public/datasets/woosh_data_vla"

# 每个任务的配置
TASK_CONFIGS = {
    "提外卖": {
        "description": "pick up the takeout bag",
        "repo_name": "local/woosh_pickup_takeout",
    },
    "拉向上拉和压箱子": {
        "description": "pull up and press the box",
        "repo_name": "local/woosh_pull_press_box",
    },
    "拉向上拉和压箱子带干扰": {
        "description": "pull up and press the box with disturbance",
        "repo_name": "local/woosh_pull_press_disturb",
    },
}


@dataclass
class ImageInfo:
    woosh_key: str
    lerobot_key: str
    shape: Tuple[int, ...]


class WooshDataset:
    """Woosh 数据集加载器 - 支持单任务加载"""
    
    # 初始化的时候就把所有 episode的状态和动作 加载进来，但是图像是在迭代时才加载
    def __init__(self, data_root: str, task_description: str, 
                 state_keys: List[str], action_keys: List[str]):
        self.state_keys = state_keys
        self.action_keys = action_keys
        self.task_description = task_description
        self.episodes = []
        
        root_path = Path(data_root)
        self._load_episodes_from_root(root_path)
        self.episodes.sort(key=lambda x: str(x['path']))
        
    def _load_episodes_from_root(self, root: Path):
        if not root.exists():
            print(f"警告: 目录不存在 {root}")
            return
            
        # 遍历数据集目录下的所有子目录，每个子目录对应一个 episode
        # 子目录中包含 data.csv 和可选的 metadata.json
        for dirpath in root.iterdir():
            if not dirpath.is_dir():
                continue

            # 跳过文件名包含 "failed" 的文件夹
            if "failed" in dirpath.name.lower():
                print(f"跳过失败数据: {dirpath}")
                continue

            csv_path = dirpath / "data.csv"
            if csv_path.exists():
                try:
                    df = pd.read_csv(csv_path)
                except Exception as e:
                    print(f"警告: 读取 CSV 失败 {csv_path}: {e}")
                    continue
                    
                metadata = {"task_description": self.task_description}
                metadata_path = dirpath / "metadata.json"
                if metadata_path.exists():
                    try:
                        with open(metadata_path) as f:
                            file_metadata = json.load(f)
                            metadata.update(file_metadata)
                    except Exception as e:
                        print(f"警告: 读取 metadata 失败 {metadata_path}: {e}")
                
                if metadata.get("is_bad", False):
                    print(f"跳过坏数据: {dirpath}")
                    continue
                    
                self.episodes.append({
                    "path": dirpath,
                    "length": len(df),
                    "df": df,
                    "metadata": metadata,
                })
    
    def __len__(self):
        return sum(ep["length"] for ep in self.episodes)
    
    def get_first_frame(self):
        """
        获取第一个 episode 的第一帧图像数据，用于检测图像尺寸等信息
        返回一个只有 images 字段的字典，对应的值是一个字典image
        在这个image字典中，键是图像列名，值是PIL图像对象
        """
        if not self.episodes:
            raise ValueError("没有找到任何 episode")
        
        episode = self.episodes[0]
        df = episode["df"]
        row = df.iloc[0]
        
        images = {}
        for col in df.columns:
            if "camera" in col and col.startswith("state."):
                img_path = episode["path"] / row[col]
                if img_path.exists():
                    images[col] = Image.open(img_path).convert("RGB")
        
        return {"images": images}
    
    # 定义迭代器，当类被迭代时，逐帧从硬盘读取图像数据、从变量中读取状态和动作数据
    def __iter__(self):
        for ep_idx, episode in enumerate(self.episodes):
            df = episode["df"]
            for row_idx in range(episode["length"]):
                row = df.iloc[row_idx]
                
                # 读取状态和动作数据
                state = np.array([row[k] for k in self.state_keys], dtype=np.float32)
                action = np.array([row[k] for k in self.action_keys], dtype=np.float32)
                
                # 读取图像数据
                images = {}
                for col in df.columns:
                    if "camera" in col and col.startswith("state."):
                        img_path = episode["path"] / row[col]
                        if img_path.exists():
                            images[col] = Image.open(img_path).convert("RGB")
                
                yield {
                    "episode_index": ep_idx,
                    "episode_row_index": row_idx,
                    "episode_length": episode["length"],
                    "state": state,
                    "action": action,
                    "images": images,
                    "task_description": self.task_description,
                }


def convert_single_task(task_name: str, state_keys: List[str], action_keys: List[str]):
    """转换单个任务到 LeRobot 数据集"""
    
    if task_name not in TASK_CONFIGS:
        print(f"错误: 未知任务 '{task_name}'")
        print(f"可用任务: {list(TASK_CONFIGS.keys())}")
        return
    
    config = TASK_CONFIGS[task_name]
    data_dir = f"{DATASET_ROOT}/{task_name}"
    repo_name = config["repo_name"]
    description = config["description"]
    
    print("=" * 60)
    print(f"转换任务: {task_name}")
    print(f"描述: {description}")
    print(f"数据集: {repo_name}")
    print("=" * 60)
    
    # 加载数据
    print("\n[1/5] 加载数据...")
    woosh_dataset = WooshDataset(data_dir, description, state_keys, action_keys)
    print(f"      找到 {len(woosh_dataset.episodes)} 个 episodes, 共 {len(woosh_dataset)} 帧")
    
    if len(woosh_dataset.episodes) == 0:
        print("错误: 没有找到任何有效的 episode!")
        return
    
    # 检测图像尺寸
    print("\n[2/5] 检测图像尺寸...")
    first_frame = woosh_dataset.get_first_frame()
    
    image_info_list = []
    image_key_mapping = {
        "state.head.camera": "observation.images.head",
        "state.left.wrist_camera": "observation.images.left_wrist",
        "state.right.wrist_camera": "observation.images.right_wrist",
    }
    
    for woosh_key, lerobot_key in image_key_mapping.items():
        if woosh_key in first_frame["images"]:
            shape = np.array(first_frame["images"][woosh_key]).shape
            image_info_list.append(ImageInfo(woosh_key, lerobot_key, shape))
            print(f"      {woosh_key} -> {lerobot_key}, shape={shape}")
    
    # 删除已有数据集
    output_path = HF_LEROBOT_HOME / repo_name
    if output_path.exists():
        print(f"\n[3/5] 删除已有数据集: {output_path}")
        shutil.rmtree(output_path)
    else:
        print(f"\n[3/5] 创建数据集目录: {output_path}")
    
    # 定义特征
    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (len(state_keys),),
            "names": state_keys,
        },
        "action": {
            "dtype": "float32",
            "shape": (len(action_keys) + 1,),   # +1 for task_done
            "names": action_keys + ["task_done"],
        },
    }
    
    # 在特征中添加图像信息
    for img_info in image_info_list:
        features[img_info.lerobot_key] = {
            "dtype": "video",
            "shape": img_info.shape,
            "names": ["height", "width", "channels"],
        }
    
    # 创建数据集
    print("\n[4/5] 创建 LeRobot 数据集...")
    dataset = LeRobotDataset.create(
        repo_id=repo_name,
        robot_type="woosh",
        fps=10,
        features=features,
        image_writer_threads=8,
        image_writer_processes=4,
    )
    
    # 转换数据
    print("\n[5/5] 转换数据帧...")
    total_frames = len(woosh_dataset)
    
    with tqdm(total=total_frames, desc="Converting", ncols=100) as pbar:
        for data in woosh_dataset:
            # 计算 task_done: 最后 7 帧标记为任务完成
            frame_idx = data["episode_row_index"]
            frame_num = data["episode_length"]
            task_done = 1.0 if frame_num - frame_idx <= 7 else 0.0
            
            # 将 task_done 追加到 action 向量末尾
            action_with_done = np.concatenate(
                (data["action"], np.array([task_done], dtype=np.float32))
            )
            
            # 在 frame 定义数据：任务描述、状态、动作
            frame = {
                "task": data["task_description"],
                "observation.state": data["state"],
                "action": action_with_done,
            }
            
            # 在 frame 中添加图像数据
            for img_info in image_info_list:
                if img_info.woosh_key in data["images"]:
                    frame[img_info.lerobot_key] = data["images"][img_info.woosh_key]
            
            # 将帧添加到lerobot数据集中
            dataset.add_frame(frame)
            
            if data["episode_row_index"] == data["episode_length"] - 1:
                dataset.save_episode()
            
            pbar.update(1)
    
    # 完成并关闭Parquet写入器
    dataset.finalize()
    
    print("\n" + "=" * 60)
    print(f"转换完成! 数据集: {repo_name}")
    print("=" * 60)
    
    return repo_name


def main():
    parser = argparse.ArgumentParser(description="Woosh -> LeRobot 转换器")
    parser.add_argument("--task", type=str, help="指定要转换的任务名称")
    parser.add_argument("--all", action="store_true", help="转换所有任务（各自独立数据集）")
    args = parser.parse_args()
    
    state_keys = [
        # 左臂关节 (7)
        "state.arm.left.joint1", "state.arm.left.joint2", "state.arm.left.joint3",
        "state.arm.left.joint4", "state.arm.left.joint5", "state.arm.left.joint6",
        "state.arm.left.joint7",
        # 右臂关节 (7)
        "state.arm.right.joint1", "state.arm.right.joint2", "state.arm.right.joint3",
        "state.arm.right.joint4", "state.arm.right.joint5", "state.arm.right.joint6",
        "state.arm.right.joint7",
        # 左手手指 (6)
        "state.hand.left.pinky", "state.hand.left.ring", "state.hand.left.middle",
        "state.hand.left.index", "state.hand.left.thumb_bend", "state.hand.left.thumb_rotation",
        # 右手手指 (6)
        "state.hand.right.pinky", "state.hand.right.ring", "state.hand.right.middle",
        "state.hand.right.index", "state.hand.right.thumb_bend", "state.hand.right.thumb_rotation",
        # 左腕力矩传感器 (6)
        "state.left.wrench.force.x", "state.left.wrench.force.y", "state.left.wrench.force.z",
        "state.left.wrench.torque.x", "state.left.wrench.torque.y", "state.left.wrench.torque.z",
        # 右腕力矩传感器 (6)
        "state.right.wrench.force.x", "state.right.wrench.force.y", "state.right.wrench.force.z",
        "state.right.wrench.torque.x", "state.right.wrench.torque.y", "state.right.wrench.torque.z",
    ]
    
    action_keys = [
        # 左臂关节 (7)
        "action.arm.left.joint1", "action.arm.left.joint2", "action.arm.left.joint3",
        "action.arm.left.joint4", "action.arm.left.joint5", "action.arm.left.joint6",
        "action.arm.left.joint7",
        # 右臂关节 (7)
        "action.arm.right.joint1", "action.arm.right.joint2", "action.arm.right.joint3",
        "action.arm.right.joint4", "action.arm.right.joint5", "action.arm.right.joint6",
        "action.arm.right.joint7",
        # 左手手指 (6)
        "action.hand.left.pinky", "action.hand.left.ring", "action.hand.left.middle",
        "action.hand.left.index", "action.hand.left.thumb_bend", "action.hand.left.thumb_rotation",
        # 右手手指 (6)
        "action.hand.right.pinky", "action.hand.right.ring", "action.hand.right.middle",
        "action.hand.right.index", "action.hand.right.thumb_bend", "action.hand.right.thumb_rotation",
        # 任务完成标志 (1)
        # "task_done",      # 不要包含 task_done，它会在转换时动态计算
    ]
    
    if args.task:
        # 转换单个任务
        convert_single_task(args.task, state_keys, action_keys)
    elif args.all:
        # 转换所有任务到对应的数据集（各自独立）
        for task_name in TASK_CONFIGS:
            convert_single_task(task_name, state_keys, action_keys)
            print("\n")
    else:
        print("请指定参数:")
        print("  --task 任务名  转换单个任务")
        print("  --all         转换所有任务")
        print(f"\n可用任务: {list(TASK_CONFIGS.keys())}")


if __name__ == "__main__":
    main()