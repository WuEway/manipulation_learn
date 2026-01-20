"""合并多个 Woosh 原始数据集并转换为 LeRobot 格式

这个脚本直接从原始 Woosh 数据目录读取数据，合并后转换为 LeRobot 格式。
比起先转换再合并，这种方式更高效，避免了视频解码的问题。

这个脚本需要指定待合并的多个 Woosh 数据目录及其任务描述。

用法:
    python merge_datasets.py
"""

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


# ========== 配置区域 ==========
# 要合并的原始数据目录和对应的任务描述
SOURCE_CONFIGS = [
    {
        "path": "/mnt/public/datasets/woosh_data_vla/拉向上拉和压箱子",
        "description": "pull up and press the box",
    },
    {
        "path": "/mnt/public/datasets/woosh_data_vla/拉向上拉和压箱子带干扰",
        "description": "pull up and press the box with disturbance",
    },
]

# 合并后的数据集名称
MERGED_REPO_NAME = "local/woosh_pull_press_merged"
# ========== 配置区域结束 ==========


@dataclass
class ImageInfo:
    woosh_key: str
    lerobot_key: str
    shape: Tuple[int, ...]


class MergedWooshDataset:
    """从多个 Woosh 原始数据目录加载数据"""
    
    def __init__(self, source_configs: List[dict], state_keys: List[str], action_keys: List[str]):
        self.state_keys = state_keys
        self.action_keys = action_keys
        self.episodes = []
        
        for config in source_configs:
            root_path = Path(config["path"])
            task_description = config["description"]
            self._load_episodes_from_root(root_path, task_description)
        
        self.episodes.sort(key=lambda x: str(x['path']))
        
    def _load_episodes_from_root(self, root: Path, task_description: str):
        if not root.exists():
            print(f"警告: 目录不存在 {root}")
            return
            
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
                    
                metadata = {"task_description": task_description}
                metadata_path = dirpath / "metadata.json"
                if metadata_path.exists():
                    try:
                        with open(metadata_path) as f:
                            file_metadata = json.load(f)
                            metadata.update(file_metadata)
                    except Exception as e:
                        print(f"警告: 读取 metadata 失败 {metadata_path}: {e}")
                
                # 跳过标记为坏数据的 episode
                if metadata.get("is_bad", False):
                    print(f"跳过坏数据: {dirpath}")
                    continue
                    
                self.episodes.append({
                    "path": dirpath,
                    "length": len(df),
                    "df": df,
                    "metadata": metadata,
                    "task_description": task_description,
                })
    
    def __len__(self):
        return sum(ep["length"] for ep in self.episodes)
    
    def get_first_frame(self):
        """获取第一帧用于确定图像尺寸"""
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
    
    def __iter__(self):
        for ep_idx, episode in enumerate(self.episodes):
            df = episode["df"]
            for row_idx in range(episode["length"]):
                row = df.iloc[row_idx]
                
                state = np.array([row[k] for k in self.state_keys], dtype=np.float32)
                action = np.array([row[k] for k in self.action_keys], dtype=np.float32)
                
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
                    "task_description": episode["task_description"],
                }


def merge_datasets():
    # 定义 state 和 action keys（与 convert_woosh_to_lerobot.py 保持一致）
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
    ]
    
    print("=" * 60)
    print("合并 Woosh 数据集并转换为 LeRobot 格式")
    print("=" * 60)
    print(f"源数据目录:")
    for cfg in SOURCE_CONFIGS:
        print(f"  - {cfg['path']}")
    print(f"输出数据集: {MERGED_REPO_NAME}")
    print("=" * 60)
    
    # 加载数据
    print("\n[1/5] 加载原始数据...")
    dataset = MergedWooshDataset(SOURCE_CONFIGS, state_keys, action_keys)
    print(f"      找到 {len(dataset.episodes)} 个 episodes, 共 {len(dataset)} 帧")
    
    if len(dataset.episodes) == 0:
        print("错误: 没有找到任何有效的 episode!")
        return
    
    # 统计每个源的 episode 数量
    source_counts = {}
    for ep in dataset.episodes:
        desc = ep["task_description"]
        source_counts[desc] = source_counts.get(desc, 0) + 1
    print("      各任务 episode 数量:")
    for desc, count in source_counts.items():
        print(f"        - {desc}: {count}")
    
    # 检测图像尺寸
    print("\n[2/5] 检测图像尺寸...")
    first_frame = dataset.get_first_frame()
    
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
    output_path = HF_LEROBOT_HOME / MERGED_REPO_NAME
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
            "shape": (len(action_keys) + 1,),  # +1 for task_done
            "names": action_keys + ["task_done"],
        },
    }
    
    for img_info in image_info_list:
        features[img_info.lerobot_key] = {
            "dtype": "video",
            "shape": img_info.shape,
            "names": ["height", "width", "channels"],
        }
    
    # 创建数据集
    print("\n[4/5] 创建 LeRobot 数据集...")
    merged_dataset = LeRobotDataset.create(
        repo_id=MERGED_REPO_NAME,
        robot_type="woosh",
        fps=10,
        features=features,
        image_writer_threads=8,
        image_writer_processes=4,
    )
    
    # 转换数据
    print("\n[5/5] 转换数据帧...")
    total_frames = len(dataset)
    
    with tqdm(total=total_frames, desc="Converting", ncols=100) as pbar:
        for data in dataset:
            # 计算 task_done: 最后 7 帧标记为任务完成
            frame_idx = data["episode_row_index"]
            frame_num = data["episode_length"]
            task_done = 1.0 if frame_num - frame_idx <= 7 else 0.0
            
            action_with_done = np.concatenate(
                (data["action"], np.array([task_done], dtype=np.float32))
            )
            
            frame = {
                "task": data["task_description"],
                "observation.state": data["state"],
                "action": action_with_done,
            }
            
            for img_info in image_info_list:
                if img_info.woosh_key in data["images"]:
                    frame[img_info.lerobot_key] = data["images"][img_info.woosh_key]
            
            merged_dataset.add_frame(frame)
            
            if data["episode_row_index"] == data["episode_length"] - 1:
                merged_dataset.save_episode()
            
            pbar.update(1)
    
    # 完成
    merged_dataset.finalize()
    
    print("\n" + "=" * 60)
    print("合并完成!")
    print("=" * 60)
    print(f"输出路径: {output_path}")
    print(f"总 Episodes: {len(dataset.episodes)}")
    print(f"总帧数: {total_frames}")


if __name__ == "__main__":
    merge_datasets()