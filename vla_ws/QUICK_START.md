# 快速启动指南

## ✅ 已创建的文件（共9个）

```
vla_ws/
├── SETUP_GUIDE.md              ← 完整设置文档
├── QUICK_START.md              ← 本文档
└── act_woosh_client/           ← ROS2 包
    ├── package.xml             ← ROS2 包定义
    ├── setup.py                ← Python 安装配置
    ├── README.md               ← 包文档
    ├── resource/
    │   └── act_woosh_client    ← ROS2 资源标记
    └── act_woosh_client/       ← Python 代码
        ├── __init__.py         ← 模块初始化
        ├── main.py             ← 主节点（17KB）
        ├── synchronized_value.py   ← 线程安全容器
        └── websocket_client.py     ← WebSocket 客户端
```

## 🚀 3步启动

### 步骤1：启动策略服务器
```bash
cd /home/wuyiwei/my_code/manipulation_learn
source .venv/bin/activate
python my_scripts/serve_policy.py \
    --checkpoint outputs/train/act_woosh_pickup_takeout/checkpoints/last/pretrained_model \
    --port 8000
```

### 步骤2：启动 ROS2 客户端（新终端）
```bash
source /opt/ros/humble/setup.bash
source ~/ros2_ws/install/setup.bash
ros2 run act_woosh_client act_client
```

### 步骤3：触发任务（新终端）
```bash
source /opt/ros/humble/setup.bash
ros2 service call /act_woosh_client/pickup_takeout std_srvs/srv/Trigger
```

## 📋 关键特性

### 严格遵循参考接口
- ✅ ROS2 话题订阅/发布与 `pi0_nbman_client` 完全一致
- ✅ 传感器输入接口相同（joint_states + 3个相机）
- ✅ 控制输出接口相同（arm trajectory + hand commands）
- ✅ 服务接口相同（stop, task triggers）

### WebSocket 通信
- ✅ 与 `manipulation_learn/my_scripts/serve_policy.py` 兼容
- ✅ 使用 msgpack 序列化 numpy 数组
- ✅ 支持 ActionChunkBroker 缓存机制

### 数据格式对齐
- ✅ 图像格式：CHW (3, 480, 848) RGB uint8
- ✅ 状态向量：38 维 float32
- ✅ 动作向量：27 维 float32 (含 task_done)

## 📊 接口对照表

| 接口类型 | 参考代码 | 本实现 | 状态 |
|---------|---------|--------|------|
| joint_states 订阅 | ✓ | ✓ | ✅ 一致 |
| 3 相机订阅 | ✓ | ✓ | ✅ 一致 |
| arm trajectory 发布 | ✓ | ✓ | ✅ 一致 |
| hand commands 发布 | ✓ | ✓ | ✅ 一致 |
| stop 服务 | ✓ | ✓ | ✅ 一致 |
| task 服务 | ✓ | ✓ | ✅ 一致 |
| 线程安全观测 | ✓ | ✓ | ✅ 一致 |
| WebSocket 客户端 | - | ✓ | ✅ 新增 |

## 🔧 可配置参数

```bash
ros2 run act_woosh_client act_client --ros-args \
    -p server_host:=localhost \          # 服务器地址
    -p server_port:=8000 \               # 服务器端口
    -p loop_rate:=10 \                   # 控制频率(Hz)
    -p action_horizon:=10 \              # 动作执行步数
    -p trajectory_lookahead:=5           # 轨迹预瞄步数
```

## 📖 详细文档

- **完整设置指南**: `vla_ws/SETUP_GUIDE.md`
- **包使用文档**: `act_woosh_client/README.md`
- **参考代码**: `/home/wuyiwei/my_code/vla_ws/non_ros_pkgs/pi0_nbman_client/`

## ⚠️ 注意事项

1. **ROS2 环境**: 本机无传感器，无法实际测试，需在真实机器人环境中验证
2. **WebSocket 兼容**: 已与 `manipulation_learn/my_scripts/serving/` 对齐
3. **图像格式**: 已转换为 CHW (3,H,W) 格式，与训练时一致
4. **线程安全**: 使用 SynchronizedValue 保证多线程访问安全

## 🎯 下一步

1. 在有 ROS2 环境的机器上测试
2. 根据实际硬件调整参数
3. 添加更多任务服务回调
4. 监控延迟和性能指标
