"""ACT Woosh ROS2 Client Node.

This node interfaces with a Woosh robot system and communicates with a policy server
for manipulation tasks.

Topics Subscribed:
    - /joint_states (sensor_msgs/JointState): Robot joint positions
    - /woosh/camera/woosh_head_rgbd/color/image_raw (sensor_msgs/Image): Head camera
    - /woosh/camera/woosh_left_hand_rgbd/color/image_raw (sensor_msgs/Image): Left wrist camera
    - /woosh/camera/woosh_right_hand_rgbd/color/image_raw (sensor_msgs/Image): Right wrist camera

Topics Published:
    - /left_arm_controller/joint_trajectory (trajectory_msgs/JointTrajectory): Left arm commands
    - /right_arm_controller/joint_trajectory (trajectory_msgs/JointTrajectory): Right arm commands
    - /left_hand_controller/commands (std_msgs/Float64MultiArray): Left hand commands
    - /right_hand_controller/commands (std_msgs/Float64MultiArray): Right hand commands

Services:
    - ~/stop (std_srvs/Trigger): Stop current task execution
    - ~/pickup_takeout (std_srvs/Trigger): Start pickup takeout task
    - ~/pull_press_box (std_srvs/Trigger): Start pull and press box task

Usage:
    # Terminal 1: Start the policy server
    cd /home/wuyiwei/my_code/manipulation_learn
    python my_scripts/serve_policy.py --checkpoint outputs/train/<checkpoint_path> --port 8000
    
    # Terminal 2: Run this ROS2 node
    ros2 run act_woosh_client act_client --ros-args -p server_host:=localhost -p server_port:=8000
    
    # Terminal 3: Trigger a task
    ros2 service call /act_woosh_client/pickup_takeout std_srvs/srv/Trigger
"""

import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import builtin_interfaces.msg
import cv2
import numpy as np
import rclpy
from control_msgs.action import FollowJointTrajectory
from cv_bridge import CvBridge
from rclpy.action import ActionClient
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float64MultiArray
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from .synchronized_value import SynchronizedValue
from .websocket_client import ActionChunkBroker, WebsocketClientPolicy


def sec_to_duration(sec: float) -> builtin_interfaces.msg.Duration:
    """Convert seconds to Duration message."""
    return builtin_interfaces.msg.Duration(sec=int(sec), nanosec=int((sec - int(sec)) * 1e9))


class ArmHandConfig:
    """Configuration and control for one arm-hand combination (left or right)."""

    def __init__(self, node: Node, side: str, arm_joint_names: List[str]):
        self.side = side
        self.logger = node.get_logger()
        self.node = node
        self.arm_joint_names = arm_joint_names

        # Arm controller publisher
        self.arm_controller_pub = node.create_publisher(
            JointTrajectory, f"/{side}_arm_controller/joint_trajectory", 10
        )

        # Arm action client (optional, for more complex control)
        self.arm_controller_action_client = ActionClient(
            node, FollowJointTrajectory, f"/{side}_arm_controller/follow_joint_trajectory"
        )

        # Hand controller publisher
        self.hand_pub = node.create_publisher(Float64MultiArray, f"/{side}_hand_controller/commands", 10)

    def servo_to(
        self,
        current_timestamp: builtin_interfaces.msg.Time,
        arm_action_trunk: Optional[np.ndarray],
        hand_action: np.ndarray,
        period: float,
    ):
        """Send arm and hand commands.

        Args:
            current_timestamp: Current ROS time
            arm_action_trunk: Arm trajectory chunk, shape (n_steps, 7) or None
            hand_action: Hand action, shape (6,)
            period: Time step period in seconds
        """
        if arm_action_trunk is not None:
            # Arm trajectory
            msg = JointTrajectory()
            msg.header.stamp = current_timestamp
            msg.joint_names = self.arm_joint_names

            for i, pos in enumerate(arm_action_trunk):
                traj_point = JointTrajectoryPoint()
                traj_point.time_from_start = sec_to_duration(i * period)
                traj_point.positions = list(pos)
                msg.points.append(traj_point)
            self.arm_controller_pub.publish(msg)

        # Hand command
        hand_command = Float64MultiArray()
        hand_command.data = list(hand_action)
        self.hand_pub.publish(hand_command)


@dataclass
class Observations:
    """Container for robot observations."""

    joint_state_names: List[str]
    joint_state: JointState = JointState()
    left_hand_cam: Image = Image()
    right_hand_cam: Image = Image()
    head_cam: Image = Image()
    cv_bridge: CvBridge = CvBridge()

    def convert_img(self, img: Image) -> np.ndarray:
        """Convert ROS Image to numpy array in RGB format and CHW layout.

        Args:
            img: ROS Image message

        Returns:
            np.ndarray: Image in shape (3, H, W), RGB, uint8
        """
        # Convert to BGR numpy array
        bgr = self.cv_bridge.imgmsg_to_cv2(img, desired_encoding="bgr8")
        # Convert BGR to RGB
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        # Convert HWC to CHW (channel-first format for PyTorch)
        chw = np.transpose(rgb, (2, 0, 1))
        return chw.astype(np.uint8)

    def convert_joint_state(self) -> np.ndarray:
        """Extract joint positions in canonical order.

        Returns:
            np.ndarray: Joint positions, shape (38,), float32
        """
        msg: JointState = self.joint_state
        data = np.zeros(len(self.joint_state_names), dtype=np.float32)
        for i, joint_name in enumerate(self.joint_state_names):
            try:
                idx = msg.name.index(joint_name)
                data[i] = msg.position[idx]
            except (ValueError, IndexError) as e:
                # Joint not found in message
                pass
        return data

    def to_request(self) -> Dict[str, np.ndarray]:
        """Convert observations to policy server request format.

        Returns:
            Dict with keys:
                - "observation.state": shape (38,), float32
                - "observation.images.head": shape (3, H, W), uint8
                - "observation.images.left_wrist": shape (3, H, W), uint8
                - "observation.images.right_wrist": shape (3, H, W), uint8
        """
        return {
            "observation.state": self.convert_joint_state(),
            "observation.images.head": self.convert_img(self.head_cam),
            "observation.images.left_wrist": self.convert_img(self.left_hand_cam),
            "observation.images.right_wrist": self.convert_img(self.right_hand_cam),
        }


class ActWooshClientNode(Node):
    """ROS2 node for ACT policy client with Woosh robot."""

    def __init__(self):
        super().__init__("act_woosh_client")

        # Declare parameters
        self.declare_parameter("server_host", "localhost")
        self.declare_parameter("server_port", 8000)
        self.declare_parameter("loop_rate", 10)  # Hz
        self.declare_parameter("action_horizon", 10)  # Steps to execute from each chunk
        self.declare_parameter("trajectory_lookahead", 5)  # Steps to send in trajectory

        # Get parameters
        self.server_host = self.get_parameter("server_host").value
        self.server_port = self.get_parameter("server_port").value
        self.loop_rate = self.get_parameter("loop_rate").value
        self.action_horizon = self.get_parameter("action_horizon").value
        self.trajectory_lookahead = self.get_parameter("trajectory_lookahead").value

        # Joint names configuration
        arm_joint_names = [f"joint{i}" for i in range(1, 8)]
        hand_joint_names = ["pinky", "ring", "middle", "index", "thumb_bend", "thumb_rotation"]

        left_arm_joint_names = [f"woosh_left_arm_{joint_name}" for joint_name in arm_joint_names]
        right_arm_joint_names = [f"woosh_right_arm_{joint_name}" for joint_name in arm_joint_names]
        arm_joint_state_names = left_arm_joint_names + right_arm_joint_names

        left_hand_joint_names = [f"woosh_left_hand_{joint_name}" for joint_name in hand_joint_names]
        right_hand_joint_names = [f"woosh_right_hand_{joint_name}" for joint_name in hand_joint_names]
        hand_joint_state_names = left_hand_joint_names + right_hand_joint_names

        arm_hand_joint_names = arm_joint_state_names + hand_joint_state_names

        # Initialize arm-hand controllers
        self.left_arm_hand = ArmHandConfig(self, "left", left_arm_joint_names)
        self.right_arm_hand = ArmHandConfig(self, "right", right_arm_joint_names)

        # Synchronized observations
        self.observations = SynchronizedValue(Observations(joint_state_names=arm_hand_joint_names))

        # Callback groups for concurrent processing
        self.obs_callback_group = ReentrantCallbackGroup()

        # Subscribers for observations
        self.joint_state_sub = self.create_subscription(
            JointState,
            "/joint_states",
            lambda msg: self.topic_callback("joint_state", msg),
            10,
            callback_group=self.obs_callback_group,
        )
        self.head_cam_sub = self.create_subscription(
            Image,
            "/woosh/camera/woosh_head_rgbd/color/image_raw",
            lambda msg: self.topic_callback("head_cam", msg),
            10,
            callback_group=self.obs_callback_group,
        )
        self.left_hand_cam_sub = self.create_subscription(
            Image,
            "/woosh/camera/woosh_left_hand_rgbd/color/image_raw",
            lambda msg: self.topic_callback("left_hand_cam", msg),
            10,
            callback_group=self.obs_callback_group,
        )
        self.right_hand_cam_sub = self.create_subscription(
            Image,
            "/woosh/camera/woosh_right_hand_rgbd/color/image_raw",
            lambda msg: self.topic_callback("right_hand_cam", msg),
            10,
            callback_group=self.obs_callback_group,
        )

        # Task control state
        self.is_running = False
        self.current_task = ""

        # Service callback groups
        self.stop_srv_callback_group = MutuallyExclusiveCallbackGroup()
        self.task_srv_callback_group = MutuallyExclusiveCallbackGroup()

        # Services
        self.stop_srv = self.create_service(
            Trigger, "~/stop", self._stop_callback, callback_group=self.stop_srv_callback_group
        )
        self.pickup_takeout_srv = self.create_service(
            Trigger, "~/pickup_takeout", self._pickup_takeout_callback, callback_group=self.task_srv_callback_group
        )
        self.pull_press_box_srv = self.create_service(
            Trigger, "~/pull_press_box", self._pull_press_box_callback, callback_group=self.task_srv_callback_group
        )

        self.get_logger().info(f"ACT Woosh Client initialized")
        self.get_logger().info(f"  Server: {self.server_host}:{self.server_port}")
        self.get_logger().info(f"  Loop rate: {self.loop_rate} Hz")
        self.get_logger().info(f"  Action horizon: {self.action_horizon}")

    def _stop_callback(self, request: Trigger.Request, response: Trigger.Response):
        """Service callback to stop current task."""
        self.get_logger().info("Stopping current task...")
        self.is_running = False
        response.success = True
        response.message = "Task stopped"
        return response

    def _pickup_takeout_callback(self, request: Trigger.Request, response: Trigger.Response):
        """Service callback to start pickup takeout task."""
        self.current_task = "pick up the takeout bag"
        self.get_logger().info(f"Starting task: {self.current_task}")
        self.is_running = True
        response.success = True
        response.message = f"Started task: {self.current_task}"
        return response

    def _pull_press_box_callback(self, request: Trigger.Request, response: Trigger.Response):
        """Service callback to start pull and press box task."""
        self.current_task = "pull up and press the box"
        self.get_logger().info(f"Starting task: {self.current_task}")
        self.is_running = True
        response.success = True
        response.message = f"Started task: {self.current_task}"
        return response

    def topic_callback(self, target: str, msg):
        """Generic callback for observation topics."""
        with self.observations as obs:
            setattr(obs, target, msg)

    def get_request(self) -> Dict[str, np.ndarray]:
        """Get current observation for policy inference."""
        while True:
            try:
                with self.observations as obs:
                    return obs.to_request()
            except Exception as e:
                self.get_logger().error(f"get_request() error: {e}")
                time.sleep(0.1)

    def servo_to(self, idx: int, actions: np.ndarray, period: float):
        """Send commands to robot controllers.

        Args:
            idx: Current action index in the chunk
            actions: Action chunk, shape (chunk_size, 27)
                     [0:7] left arm, [7:14] right arm, [14:20] left hand,
                     [20:26] right hand, [26] task_done
            period: Time step period in seconds
        """
        current_timestamp = self.get_clock().now().to_msg()

        # Determine arm trajectory trunk length
        trunk_len = self.trajectory_lookahead
        left_arm_action_trunk = None
        right_arm_action_trunk = None

        if idx < len(actions) - trunk_len:
            action_trunk = actions[idx : idx + trunk_len]
            left_arm_action_trunk = action_trunk[:, 0:7]
            right_arm_action_trunk = action_trunk[:, 7:14]

        # Extract hand actions (current step only)
        left_hand_action = actions[idx, 14:20]
        right_hand_action = actions[idx, 20:26]

        # Send commands
        self.left_arm_hand.servo_to(current_timestamp, left_arm_action_trunk, left_hand_action, period)
        self.right_arm_hand.servo_to(current_timestamp, right_arm_action_trunk, right_hand_action, period)


def client_main(node: ActWooshClientNode):
    """Main client loop that communicates with the policy server."""
    # Connect to policy server
    policy = WebsocketClientPolicy(host=node.server_host, port=node.server_port)
    node.get_logger().info(f"Connected to server. Metadata: {policy.get_server_metadata()}")

    # Create action broker
    broker = ActionChunkBroker(policy, action_horizon=node.action_horizon)

    # Create rate limiter
    rate = node.create_rate(node.loop_rate)

    # Warm up the policy server
    node.get_logger().info("Warming up policy server...")
    try:
        warmup_req = node.get_request()
        _ = policy.infer(warmup_req)
        node.get_logger().info("Warm up complete. Ready!")
    except Exception as e:
        node.get_logger().error(f"Warm up failed: {e}")

    # Main control loop
    while rclpy.ok():
        if not node.is_running:
            time.sleep(0.1)
            continue

        try:
            # Get current observation
            policy_req = node.get_request()

            # Get action from broker (uses cached chunks when possible)
            action = broker.get_action(policy_req)

            # Expand action to chunk for servo_to compatibility
            actions = np.expand_dims(action, axis=0)  # (27,) -> (1, 27)

            # Send command to robot
            node.servo_to(0, actions, 1 / node.loop_rate)

            rate.sleep()

        except Exception as e:
            node.get_logger().error(f"Control loop error: {e}")
            time.sleep(0.5)


def main(args=None):
    """Main entry point for the ROS2 node."""
    rclpy.init(args=args)
    node = ActWooshClientNode()

    def spin_thread():
        """Spin the node in a separate thread."""
        executor = MultiThreadedExecutor(num_threads=4)
        executor.add_node(node)
        executor.spin()
        executor.shutdown()

    # Start ROS2 spinning in background thread
    t = threading.Thread(target=spin_thread, daemon=True)
    t.start()

    try:
        # Run main client loop
        client_main(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.get_logger().info("Shutting down...")
        rclpy.shutdown()
        t.join(timeout=2.0)


if __name__ == "__main__":
    main()
