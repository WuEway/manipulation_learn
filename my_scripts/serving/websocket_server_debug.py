"""WebSocket Policy Server for LeRobot - Debug Version.

添加了调试日志，用于诊断真机部署时的数据问题。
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

# 设置日志格式
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class WebsocketPolicyServerDebug:
    """Serves a LeRobot policy using the websocket protocol with debug logging."""

    def __init__(
        self,
        policy,
        preprocessor,
        postprocessor,
        host: str = "0.0.0.0",
        port: int = 8000,
        metadata: dict | None = None,
        key_mapping: dict | None = None,
        debug: bool = True,  # 启用调试模式
    ) -> None:
        self._policy = policy
        self._preprocessor = preprocessor
        self._postprocessor = postprocessor
        self._host = host
        self._port = port
        self._metadata = metadata or {}
        self._debug = debug
        self._infer_count = 0  # 推理计数器
        
        self._key_mapping = key_mapping or {
            "observation.images.lefthand": "observation.images.left_wrist",
            "observation.images.righthand": "observation.images.right_wrist",
        }

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    async def run(self):
        logging.info(f"Starting WebSocket server on {self._host}:{self._port}")
        async with websockets.asyncio.server.serve(
            self._handler,
            self._host,
            self._port,
            compression=None,
            max_size=None,
        ) as server:
            await server.serve_forever()

    async def _handler(self, websocket: websockets.asyncio.server.ServerConnection):
        logging.info(f"Connection from {websocket.remote_address} opened")
        packer = msgpack_numpy.Packer()
        await websocket.send(packer.pack(self._metadata))

        while True:
            try:
                raw_obs = msgpack_numpy.unpackb(await websocket.recv())
                action = self._infer(raw_obs)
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
                    reason="Internal server error.",
                )
                raise

    def _normalize_observation_keys(self, raw_obs: Dict[str, Any]) -> Dict[str, Any]:
        normalized = {}
        for key, value in raw_obs.items():
            mapped_key = self._key_mapping.get(key, key)
            normalized[mapped_key] = value
        return normalized

    def _debug_log_state(self, state: np.ndarray, prefix: str = ""):
        """打印 state 的详细信息"""
        if not self._debug:
            return
        
        logger.info(f"{prefix}State shape: {state.shape}")
        logger.info(f"{prefix}Left arm [0-6]:   {np.round(state[0:7], 3)}")
        logger.info(f"{prefix}Right arm [7-13]: {np.round(state[7:14], 3)}")
        logger.info(f"{prefix}Left hand [14-19]:  {np.round(state[14:20], 3)}")
        logger.info(f"{prefix}Right hand [20-25]: {np.round(state[20:26], 3)}")
        logger.info(f"{prefix}Wrench [26-37]:     {np.round(state[26:38], 3)}")

    def _debug_log_action(self, action: np.ndarray, prefix: str = ""):
        """打印 action 的详细信息"""
        if not self._debug:
            return
        
        # action shape: (chunk_size, 27)
        first_action = action[0] if action.ndim == 2 else action
        logger.info(f"{prefix}Action shape: {action.shape}")
        logger.info(f"{prefix}First action:")
        logger.info(f"{prefix}  Left arm [0-6]:   {np.round(first_action[0:7], 3)}")
        logger.info(f"{prefix}  Right arm [7-13]: {np.round(first_action[7:14], 3)}")
        logger.info(f"{prefix}  Left hand [14-19]:  {np.round(first_action[14:20], 3)}")
        logger.info(f"{prefix}  Right hand [20-25]: {np.round(first_action[20:26], 3)}")
        logger.info(f"{prefix}  Task done [26]:     {first_action[26]:.3f}")

    def _infer(self, raw_obs: Dict[str, Any]) -> Dict[str, np.ndarray]:
        self._infer_count += 1
        
        # 只在前几次推理时打印详细日志
        verbose = self._debug and self._infer_count <= 3
        
        if verbose:
            logger.info("=" * 60)
            logger.info(f"[Inference #{self._infer_count}] Received observation")
            logger.info("=" * 60)

        # 1. 应用键名映射
        raw_obs = self._normalize_observation_keys(raw_obs)
        
        # 2. 打印收到的 state
        if verbose and "observation.state" in raw_obs:
            logger.info("[INPUT] Raw observation.state from client:")
            self._debug_log_state(raw_obs["observation.state"], prefix="  ")

        # 3. Convert numpy arrays to torch tensors
        batch = {}
        for key, value in raw_obs.items():
            if isinstance(value, np.ndarray):
                if key.startswith("observation.images"):
                    tensor = torch.from_numpy(value.copy())
                    if tensor.dim() == 3:
                        tensor = tensor.unsqueeze(0)
                    if tensor.shape[-1] == 3 and tensor.dim() == 4:
                        tensor = tensor.permute(0, 3, 1, 2)
                    tensor = tensor.type(torch.float32) / 255.0
                    batch[key] = tensor
                else:
                    tensor = torch.from_numpy(value.copy()).float()
                    if tensor.dim() == 1:
                        tensor = tensor.unsqueeze(0)
                    batch[key] = tensor

        # Move to device
        device = self._policy.config.device
        batch = {k: v.to(device) for k, v in batch.items()}

        # Apply preprocessor
        batch = self._preprocessor(batch)

        # 打印归一化后的 state
        if verbose and "observation.state" in batch:
            normalized_state = batch["observation.state"].cpu().numpy().squeeze()
            logger.info("[PREPROCESSED] Normalized observation.state:")
            logger.info(f"  Normalized range: min={normalized_state.min():.2f}, max={normalized_state.max():.2f}")
            if np.abs(normalized_state).max() > 5:
                logger.warning("  ⚠️ WARNING: Normalized values are very large! State may be out of training distribution.")

        # Run inference
        with torch.inference_mode():
            policy_type = self._policy.config.type
            
            if policy_type == "diffusion":
                from lerobot.policies.utils import populate_queues
                from lerobot.utils.constants import OBS_IMAGES, ACTION
                
                if ACTION in batch:
                    batch.pop(ACTION)
                
                if self._policy.config.image_features:
                    batch = dict(batch)
                    batch[OBS_IMAGES] = torch.stack(
                        [batch[key] for key in self._policy.config.image_features], dim=-4
                    )
                
                self._policy._queues = populate_queues(self._policy._queues, batch)
                action = self._policy.predict_action_chunk(batch)
            else:
                action = self._policy.predict_action_chunk(batch)

        # Apply postprocessor
        action = self._postprocessor(action)

        # Convert back to numpy
        action_numpy = action.cpu().numpy()
        if action_numpy.shape[0] == 1:
            action_numpy = action_numpy.squeeze(0)

        # 打印输出的 action
        if verbose:
            logger.info("[OUTPUT] Denormalized action:")
            self._debug_log_action(action_numpy, prefix="  ")
            
            # 比较 action 和 input state 的差异
            if "observation.state" in raw_obs:
                input_state = raw_obs["observation.state"]
                first_action = action_numpy[0] if action_numpy.ndim == 2 else action_numpy
                
                # 比较 arm 关节
                arm_diff = first_action[:14] - input_state[:14]
                logger.info("[DIFF] First action - input state (arm joints):")
                logger.info(f"  Left arm diff:  {np.round(arm_diff[0:7], 4)}")
                logger.info(f"  Right arm diff: {np.round(arm_diff[7:14], 4)}")
                logger.info(f"  Max arm diff: {np.abs(arm_diff).max():.4f}")
                
                if np.abs(arm_diff).max() > 0.5:  # 约30度
                    logger.warning("  ⚠️ WARNING: Large action-state difference! Robot will jump.")
            
            logger.info("=" * 60)

        return {"actions": action_numpy}
