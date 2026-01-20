# ACT Woosh Client - ROS2 Policy Client

ROS2 client for controlling Woosh robot with ACT policy via WebSocket.

## 文件结构

```
act_woosh_client/
├── package.xml                    # ROS2 包配置
├── setup.py                       # Python 包配置
├── README.md                      # 本文档
├── resource/
│   └── act_woosh_client          # ROS2 资源标记
└── act_woosh_client/
    ├── __init__.py               # Python 包初始化
    ├── main.py                   # 主节点程序
    ├── synchronized_value.py     # 线程安全值容器
    └── websocket_client.py       # WebSocket 客户端
```

## 使用方法

### 1. 启动策略服务器

```bash
cd /home/wuyiwei/my_code/manipulation_learn
source .venv/bin/activate
python my_scripts/serve_policy.py \
    --checkpoint outputs/train/act_woosh_pickup_takeout/checkpoints/last/pretrained_model \
    --port 8000
```

### 2. 运行 ROS2 客户端

```bash
# 在 ROS2 环境中
ros2 run act_woosh_client act_client \
    --ros-args \
    -p server_host:=localhost \
    -p server_port:=8000
```

### 3. 触发任务

```bash
# 启动提外卖任务
ros2 service call /act_woosh_client/pickup_takeout std_srvs/srv/Trigger

# 启动拉压箱子任务
ros2 service call /act_woosh_client/pull_press_box std_srvs/srv/Trigger

# 停止当前任务
ros2 service call /act_woosh_client/stop std_srvs/srv/Trigger
```

## Topics

### 订阅的话题

- `/joint_states` - 关节状态
- `/woosh/camera/woosh_head_rgbd/color/image_raw` - 头部相机
- `/woosh/camera/woosh_left_hand_rgbd/color/image_raw` - 左手腕相机
- `/woosh/camera/woosh_right_hand_rgbd/color/image_raw` - 右手腕相机

### 发布的话题

- `/left_arm_controller/joint_trajectory` - 左臂轨迹命令
- `/right_arm_controller/joint_trajectory` - 右臂轨迹命令
- `/left_hand_controller/commands` - 左手命令
- `/right_hand_controller/commands` - 右手命令

## 参数

- `server_host` (string, 默认: "localhost") - 服务器地址
- `server_port` (int, 默认: 8000) - 服务器端口
- `loop_rate` (int, 默认: 10) - 控制频率 (Hz)
- `action_horizon` (int, 默认: 10) - 动作执行步数
- `trajectory_lookahead` (int, 默认: 5) - 轨迹预瞄步数

## 数据格式

### 观测数据（发送到服务器）

```python
{
    "observation.state": np.array([38,], dtype=float32),
    "observation.images.head": np.array([3, 480, 848], dtype=uint8),
    "observation.images.left_wrist": np.array([3, 480, 848], dtype=uint8),
    "observation.images.right_wrist": np.array([3, 480, 848], dtype=uint8),
}
```

### 动作数据（从服务器接收）

```python
{
    "actions": np.array([chunk_size, 27], dtype=float32)
    # [0:7]    - 左臂关节 (7 DOF)
    # [7:14]   - 右臂关节 (7 DOF)
    # [14:20]  - 左手关节 (6 DOF)
    # [20:26]  - 右手关节 (6 DOF)
    # [26]     - 任务完成标志
}
```
