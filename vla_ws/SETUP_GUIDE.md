# ACT Woosh Client - 完整设置指南

## 项目概览

这是一个 ROS2 客户端包，用于将 Woosh 机器人与 ACT (Action Chunking Transformer) 策略服务器连接。

## 创建的文件清单

```
manipulation_learn/vla_ws/act_woosh_client/
├── package.xml                    # ROS2 包定义
├── setup.py                       # Python 包安装配置
├── README.md                      # 使用文档
├── resource/
│   └── act_woosh_client          # ROS2 资源标记文件
└── act_woosh_client/
    ├── __init__.py               # Python 模块初始化
    ├── main.py                   # 主 ROS2 节点 (17KB)
    ├── synchronized_value.py     # 线程安全数据容器
    └── websocket_client.py       # WebSocket 客户端实现
```

## 系统架构

```
┌──────────────────────┐         WebSocket (8000)         ┌──────────────────────┐
│                      │ ◄───────────────────────────────► │                      │
│   ROS2 Client Node   │    observations → actions        │   Policy Server      │
│  (act_woosh_client)  │                                   │  (serve_policy.py)   │
└──────────────────────┘                                   └──────────────────────┘
         ▲  │                                                        │
         │  │                                                        │
  Topics │  │ Commands                                      PyTorch │ Model
         │  ▼                                                        ▼
┌──────────────────────┐                                   ┌──────────────────────┐
│   Woosh Robot        │                                   │   ACT Checkpoint     │
│   - Sensors          │                                   │   outputs/train/...  │
│   - Controllers      │                                   └──────────────────────┘
└──────────────────────┘
```

## 安装步骤

### 1. 准备 ROS2 环境

```bash
# 确保已安装 ROS2 Humble 或更高版本
source /opt/ros/humble/setup.bash  # 或你的 ROS2 版本
```

### 2. 创建 ROS2 工作空间（如果还没有）

```bash
mkdir -p ~/ros2_ws/src
cd ~/ros2_ws/src
```

### 3. 复制或链接包到工作空间

选项 A - 复制包：
```bash
cp -r /home/wuyiwei/my_code/manipulation_learn/vla_ws/act_woosh_client ~/ros2_ws/src/
```

选项 B - 创建符号链接：
```bash
ln -s /home/wuyiwei/my_code/manipulation_learn/vla_ws/act_woosh_client ~/ros2_ws/src/
```

### 4. 安装依赖

```bash
cd ~/ros2_ws
rosdep install --from-paths src --ignore-src -r -y
```

如果 rosdep 缺少 Python 依赖，手动安装：
```bash
pip install numpy opencv-python msgpack websockets
```

### 5. 编译包

```bash
cd ~/ros2_ws
colcon build --packages-select act_woosh_client
source install/setup.bash
```

## 使用流程

### 完整启动流程（3个终端）

**终端 1 - 启动策略服务器：**
```bash
cd /home/wuyiwei/my_code/manipulation_learn
source .venv/bin/activate

# 启动提外卖任务模型
python my_scripts/serve_policy.py \
    --checkpoint outputs/train/act_woosh_pickup_takeout/checkpoints/last/pretrained_model \
    --port 8000

# 或启动拉压箱子任务模型
python my_scripts/serve_policy.py \
    --checkpoint outputs/train/act_woosh_pull_press_merged/checkpoints/last/pretrained_model \
    --port 8001
```

**终端 2 - 启动 ROS2 客户端：**
```bash
source /opt/ros/humble/setup.bash
source ~/ros2_ws/install/setup.bash

# 基本启动
ros2 run act_woosh_client act_client

# 带参数启动
ros2 run act_woosh_client act_client \
    --ros-args \
    -p server_host:=localhost \
    -p server_port:=8000 \
    -p loop_rate:=10 \
    -p action_horizon:=10
```

**终端 3 - 触发任务：**
```bash
source /opt/ros/humble/setup.bash

# 查看可用服务
ros2 service list | grep act_woosh_client

# 启动提外卖任务
ros2 service call /act_woosh_client/pickup_takeout std_srvs/srv/Trigger

# 启动拉压箱子任务
ros2 service call /act_woosh_client/pull_press_box std_srvs/srv/Trigger

# 停止当前任务
ros2 service call /act_woosh_client/stop std_srvs/srv/Trigger
```

## 关键接口说明

### ROS2 Topics

**订阅（输入）：**
- `/joint_states` - 机器人关节状态（38维：14臂+12手+12力矩）
- `/woosh/camera/woosh_head_rgbd/color/image_raw` - 头部相机图像
- `/woosh/camera/woosh_left_hand_rgbd/color/image_raw` - 左手腕相机
- `/woosh/camera/woosh_right_hand_rgbd/color/image_raw` - 右手腕相机

**发布（输出）：**
- `/left_arm_controller/joint_trajectory` - 左臂轨迹（7 DOF）
- `/right_arm_controller/joint_trajectory` - 右臂轨迹（7 DOF）
- `/left_hand_controller/commands` - 左手命令（6 DOF）
- `/right_hand_controller/commands` - 右手命令（6 DOF）

### WebSocket 数据格式

**发送到服务器（观测）：**
```python
{
    "observation.state": np.float32[38],           # 关节状态
    "observation.images.head": np.uint8[3,480,848],       # CHW格式
    "observation.images.left_wrist": np.uint8[3,480,848],
    "observation.images.right_wrist": np.uint8[3,480,848],
}
```

**从服务器接收（动作）：**
```python
{
    "actions": np.float32[chunk_size, 27]
    # 维度说明：
    # [0:7]   - 左臂关节角度（弧度）
    # [7:14]  - 右臂关节角度（弧度）
    # [14:20] - 左手关节位置（归一化）
    # [20:26] - 右手关节位置（归一化）
    # [26]    - 任务完成标志（0或1）
}
```

## 调试技巧

### 查看节点信息
```bash
ros2 node info /act_woosh_client
```

### 查看话题
```bash
ros2 topic list
ros2 topic echo /joint_states --once
ros2 topic hz /joint_states
```

### 查看日志
```bash
ros2 run act_woosh_client act_client --ros-args --log-level debug
```

### 测试 WebSocket 连接
```bash
cd /home/wuyiwei/my_code/manipulation_learn
source .venv/bin/activate
python my_scripts/test_client.py --dataset local/woosh_pickup_takeout
```

## 常见问题

### 1. 连接服务器失败
- 检查服务器是否运行：`netstat -an | grep 8000`
- 检查防火墙设置
- 验证 `server_host` 和 `server_port` 参数

### 2. 图像格式错误
- 确保相机话题发布 `bgr8` 编码
- 检查图像尺寸是否为 480x848

### 3. 机器人不动
- 检查 joint_states 话题是否发布
- 验证控制器话题是否有订阅者
- 查看节点日志中的错误信息

### 4. 控制不平滑
- 调低 `loop_rate` 参数（默认10Hz）
- 增加 `trajectory_lookahead` 参数
- 检查网络延迟

## 性能优化

### 建议的参数配置

**高频率控制（低延迟优先）：**
```bash
ros2 run act_woosh_client act_client --ros-args \
    -p loop_rate:=20 \
    -p action_horizon:=5 \
    -p trajectory_lookahead:=3
```

**平滑运动（稳定性优先）：**
```bash
ros2 run act_woosh_client act_client --ros-args \
    -p loop_rate:=10 \
    -p action_horizon:=20 \
    -p trajectory_lookahead:=10
```

## 参考文档

- ROS2 官方文档: https://docs.ros.org/en/humble/
- LeRobot 项目: https://github.com/huggingface/lerobot
- ACT 论文: https://arxiv.org/abs/2304.13705

## 作者

wuyiwei - 2026年1月
