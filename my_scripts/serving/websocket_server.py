"""WebSocket Policy Server for LeRobot.

Adapted from openpi project's websocket_policy_server.py.
Serves a trained policy using the websocket protocol.

Usage:
    python -m serving.websocket_server \
        --checkpoint /path/to/checkpoint/pretrained_model \
        --port 8000
"""

import asyncio
import logging
import traceback
from typing import Dict, Any

import numpy as np
import torch
import websockets.asyncio.server
import websockets.frames

from serving import msgpack_numpy


class WebsocketPolicyServer:
    """Serves a LeRobot policy using the websocket protocol."""

    def __init__(
        self,
        policy,
        preprocessor,
        postprocessor,
        host: str = "0.0.0.0",
        port: int = 8000,
        metadata: dict | None = None,
        key_mapping: dict | None = None,
    ) -> None:
        self._policy = policy
        self._preprocessor = preprocessor
        self._postprocessor = postprocessor
        self._host = host
        self._port = port
        self._metadata = metadata or {}
        
        # 键名映射：支持客户端使用不同的键名
        # 默认映射 act_woosh_client 的键名到训练时使用的键名
        self._key_mapping = key_mapping or {
            "observation.images.lefthand": "observation.images.left_wrist",
            "observation.images.righthand": "observation.images.right_wrist",
        }
        
        logging.getLogger("websockets.server").setLevel(logging.INFO)

    # 服务端启动入口，开始调度
    def serve_forever(self) -> None:
        asyncio.run(self.run())

    async def run(self):
        logging.info(f"Starting WebSocket server on {self._host}:{self._port}")
        # 创建一个 WebSocket 服务器，监听指定的 host 和 port
        # 启动监听，如果有连接进来，调用 self._handler 处理
        async with websockets.asyncio.server.serve(
            self._handler,
            self._host,
            self._port,
            compression=None,
            max_size=None,
        ) as server:
            # "让程序卡在这里别动，除非有人专门发出'关闭服务器'的信号，否则永远不要往下执行。"
            await server.serve_forever()

    async def _handler(self, websocket: websockets.asyncio.server.ServerConnection):
        logging.info(f"Connection from {websocket.remote_address} opened")
        packer = msgpack_numpy.Packer()

        # Send metadata on connection
        await websocket.send(packer.pack(self._metadata))

        while True:
            try:
                # 接收observation并解包为numpy数组
                raw_obs = msgpack_numpy.unpackb(await websocket.recv())
                
                # 调用模型进行推理，得到action
                action = self._infer(raw_obs)
                
                # 将action打包并发送回客户端
                await websocket.send(packer.pack(action))
                
            except websockets.ConnectionClosed:
                logging.info(f"Connection from {websocket.remote_address} closed")
                break
            except Exception:
                error_msg = traceback.format_exc()
                logging.error(f"Error during inference: {error_msg}")
                await websocket.send(error_msg)
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="Internal server error. Traceback included in previous frame.",
                )
                raise

    def _normalize_observation_keys(self, raw_obs: Dict[str, Any]) -> Dict[str, Any]:
        """应用键名映射，将客户端键名标准化为训练时的键名.
        
        将客户端使用的键名映射到模型训练时使用的键名。
        例如：observation.images.lefthand -> observation.images.left_wrist
        """
        normalized = {}
        for key, value in raw_obs.items():
            # 应用映射（能换就换，换不了就保持原样）
            mapped_key = self._key_mapping.get(key, key)
            normalized[mapped_key] = value
        return normalized

    def _infer(self, raw_obs: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """Run inference on the observation.
        
        参考官方 lerobot_eval.py 的推理流程 (第 175-178 行):
            observation = preprocessor(observation)
            with torch.inference_mode():
                action = policy.select_action(observation)
            action = postprocessor(action)
        
        参考官方 envs/utils.py 的 preprocess_observation 函数:
            - 图像需要转换为 float32 并归一化到 [0, 1]
            - 图像格式为 (B, C, H, W)
        
        注意：
            - preprocessor 输入输出都是 dict[str, Tensor]
            - select_action 输入是 dict[str, Tensor]，输出是 Tensor
            - postprocessor 输入是 Tensor (PolicyAction)，输出是 Tensor（不是 dict！）
        """
        # 1. 应用键名映射
        raw_obs = self._normalize_observation_keys(raw_obs)
        
        # 2. Convert numpy arrays to torch tensors and add batch dimension
        batch = {}
        for key, value in raw_obs.items():
            if isinstance(value, np.ndarray):
                if key.startswith("observation.images"):
                    # 图像处理：参考 envs/utils.py 的 preprocess_observation
                    # 1. 转为 tensor
                    tensor = torch.from_numpy(value.copy())

                    # 2. 添加 batch 维度 (C, H, W) -> (1, C, H, W)
                    if tensor.dim() == 3:
                        tensor = tensor.unsqueeze(0)

                    assert tensor.dim() == 4, f"Expected 4D tensor for images, got {tensor.dim()}D"

                    # 3. 如果是 B, H, W, C 格式，则转换为 B, C, H, W
                    if tensor.shape[-1] == 3 and tensor.dim() == 4:
                        tensor = tensor.permute(0, 3, 1, 2)  # BHWC -> BCHW

                    # 4. 转为 float32 并归一化到 [0, 1]
                    tensor = tensor.type(torch.float32) / 255.0
                    batch[key] = tensor
                else:
                    # 非图像数据（如 state）直接转为 float32
                    tensor = torch.from_numpy(value.copy()).float()
                    # 添加 batch 维度
                    if tensor.dim() == 1:
                        tensor = tensor.unsqueeze(0)
                    batch[key] = tensor
            # 如果值是字典，则进一步将其展开
            elif isinstance(value, dict):
                # Handle nested dicts (e.g., images)
                for sub_key, sub_value in value.items():
                    full_key = f"{key}.{sub_key}" if not key.startswith("observation") else f"observation.images.{sub_key}"
                    if isinstance(sub_value, np.ndarray):
                        if "images" in full_key:
                            tensor = torch.from_numpy(sub_value.copy())
                            if tensor.dim() == 3:
                                tensor = tensor.unsqueeze(0)

                            # 如果是 B, H, W, C 格式，则转换为 B, C, H, W
                            if tensor.shape[-1] == 3 and tensor.dim() == 4:
                                tensor = tensor.permute(0, 3, 1, 2)  # BHWC -> BCHW
                            tensor = tensor.type(torch.float32) / 255.0
                        else:
                            tensor = torch.from_numpy(sub_value.copy()).float()
                            if tensor.dim() == 1:
                                tensor = tensor.unsqueeze(0)
                        batch[full_key] = tensor

        # Move to device
        device = self._policy.config.device
        batch = {k: v.to(device) for k, v in batch.items()}

        # Apply preprocessor (输入输出都是 dict[str, Tensor])
        batch = self._preprocessor(batch)

        # Run inference
        # select_action 是官方推荐的推理 API，返回单个 action
        # ACT 和 Diffusion 的推理逻辑不同，需要分开处理
        with torch.inference_mode():
            policy_type = self._policy.config.type
            
            if policy_type == "diffusion":
                # Diffusion policy: 需要先准备 observation 并填充 queues
                # 参考 modeling_diffusion.py select_action 第 124-139 行
                from lerobot.policies.utils import populate_queues
                from lerobot.utils.constants import OBS_IMAGES, ACTION
                
                # 如果 batch 中有 action，需要移除（推理时不需要）
                if ACTION in batch:
                    batch.pop(ACTION)
                
                # 如果有图像特征，需要 stack 成 OBS_IMAGES
                if self._policy.config.image_features:
                    batch = dict(batch)  # shallow copy
                    batch[OBS_IMAGES] = torch.stack(
                        [batch[key] for key in self._policy.config.image_features], dim=-4
                    )
                
                # 填充 observation queues（首次调用会复制当前观测填满 queue）
                # 注意：必须在 stack images 之后调用
                self._policy._queues = populate_queues(self._policy._queues, batch)
                
                # 调用 predict_action_chunk 获取完整 chunk
                action = self._policy.predict_action_chunk(batch)
                
            else:
                # ACT 和其他 policy: 直接调用 predict_action_chunk
                # ACT 内部会自己处理 OBS_IMAGES (用 list 而不是 stack)
                action = self._policy.predict_action_chunk(batch)

        # Apply postprocessor
        # 重要：postprocessor 直接接收 Tensor，不是 dict！
        # 参考 lerobot_eval.py 第 178 行: action = postprocessor(action)
        action = self._postprocessor(action)

        # Convert back to numpy
        action_numpy = action.cpu().numpy()
        
        # 移除 batch 维度（如果 batch_size=1）
        if action_numpy.shape[0] == 1:
            action_numpy = action_numpy.squeeze(0)  # (chunk_size, action_dim)

        result = {
            "actions": action_numpy
        }

        return result
