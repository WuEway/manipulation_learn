"""WebSocket Client for LeRobot Policy Server.

Adapted from openpi project's websocket_client_policy.py.
This can be used by the ROS2 node to communicate with the policy server.

Usage example:
    from serving.websocket_client import WebsocketClientPolicy
    
    client = WebsocketClientPolicy(host="localhost", port=8000)
    print(f"Connected! Metadata: {client.get_server_metadata()}")
    
    # Send observation and get action
    obs = {
        "observation.state": np.array([...]),  # shape (38,)
        "observation.images.head": np.array([...]),  # shape (3, 480, 848)
        ...
    }
    action = client.infer(obs)
    print(f"Action shape: {action['actions'].shape}")  # (chunk_size, 27)
"""

import logging
import time
from typing import Dict, Tuple

import numpy as np
import websockets.sync.client

from serving import msgpack_numpy


class WebsocketClientPolicy:
    """Client for communicating with the LeRobot policy server via WebSocket."""

    def __init__(self, host: str = "localhost", port: int = 8000) -> None:
        self._uri = f"ws://{host}:{port}"
        self._packer = msgpack_numpy.Packer()
        self._ws, self._server_metadata = self._wait_for_server()

    def get_server_metadata(self) -> Dict:
        """Get metadata from the server (policy info, shapes, etc.)."""
        return self._server_metadata

    def _wait_for_server(self) -> Tuple[websockets.sync.client.ClientConnection, Dict]:
        """Wait for server to be available and connect."""
        logging.info(f"Waiting for server at {self._uri}...")
        while True:
            try:
                conn = websockets.sync.client.connect(
                    self._uri, 
                    compression=None, 
                    max_size=None
                )
                metadata = msgpack_numpy.unpackb(conn.recv())
                logging.info(f"Connected to server. Metadata: {metadata}")
                return conn, metadata
            except ConnectionRefusedError:
                logging.info("Still waiting for server...")
                time.sleep(2)

    def infer(self, obs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Send observation to server and receive action.
        
        Args:
            obs: Dictionary containing:
                - "observation.state": np.array shape (38,)
                - "observation.images.head": np.array shape (3, 480, 848)
                - "observation.images.left_wrist": np.array shape (3, 480, 848)
                - "observation.images.right_wrist": np.array shape (3, 480, 848)
        
        Returns:
            Dictionary containing:
                - "actions": np.array shape (chunk_size, 27)
        """
        data = self._packer.pack(obs)
        self._ws.send(data)
        response = self._ws.recv()
        
        if isinstance(response, str):
            # Server sends string on error
            raise RuntimeError(f"Error from inference server:\n{response}")
        
        return msgpack_numpy.unpackb(response)

    def reset(self) -> None:
        """Reset the client state (if needed)."""
        pass

    def close(self) -> None:
        """Close the connection."""
        if self._ws:
            self._ws.close()
            logging.info("Connection closed")


class ActionChunkBroker:
    """Wraps a policy client to return action chunks one-at-a-time.
    
    A new inference call to the server is only made when the current
    list of chunks is exhausted.
    """

    def __init__(self, client: WebsocketClientPolicy, action_horizon: int):
        self._client = client
        self._action_horizon = action_horizon
        self._cur_step: int = 0
        self._last_actions: np.ndarray | None = None

    def get_action(self, obs: Dict[str, np.ndarray]) -> np.ndarray:
        """Get single action from the action chunk.
        
        Returns:
            np.array shape (27,) - single action
        """
        if self._last_actions is None:
            result = self._client.infer(obs)
            self._last_actions = result["actions"]  # shape (chunk_size, 27)
            self._cur_step = 0

        action = self._last_actions[self._cur_step]
        self._cur_step += 1

        if self._cur_step >= self._action_horizon:
            self._last_actions = None

        return action

    def reset(self) -> None:
        """Reset the broker state."""
        self._client.reset()
        self._last_actions = None
        self._cur_step = 0

    def close(self) -> None:
        """Close the client connection."""
        self._client.close()
