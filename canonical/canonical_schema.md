# Canonical 数据集规范（LeRobot）
# 多任务操作（Manipulation）基准

## 文档状态
- 版本：1.1
- 状态：已冻结（FROZEN）
- 范围：仅定义"落盘数据集（on-disk dataset）"的规范

本文档定义了所有任务和所有策略共享的 canonical 数据集结构。
一旦冻结，任何算法实现（BC / ACT / DP / π0 等）都不得修改本规范。

---

## 1. 适用范围与非目标

### 本文档包含的内容
- Observation 的字段定义与顺序
- Action 的字段定义与顺序
- LeRobot feature 的语义
- 数据集在磁盘上的组织方式

### 本文档不包含的内容
- 控制频率（control frequency）
- action horizon / chunking 策略
- policy 架构设计
- 训练超参数
- 部署与控制逻辑

⚠️ 本文档是**数据层接口规范**，不是控制 API，也不是算法设计文档。

---

## 2. 任务抽象（Task Abstraction）

- 本项目是一个 **多任务（MULTI-TASK）操作基准**
- 每一个数据集只对应 **一个任务**
- 所有任务 **共享同一套 canonical 数据结构**
- 不同任务通过语言指令进行区分

示例任务包括：
1. 将箱子拆开 → 折叠 → 抓起并投入投递口
2. 从箱子中提取外卖袋

---

## 3. Observation 规范

### 3.1 本体状态（`observation.state`）

- 数据类型：`float32`
- 形状：`(38,)`
- 语义：当前时间步机器人的本体状态向量

#### 状态组成

1. 双 7-DOF 机械臂（14 维）
   - 左臂：关节 1–7（单位：弧度）
   - 右臂：关节 1–7（单位：弧度）

2. 双灵巧手（12 维）
   - 左手：小指、无名指、中指、食指、拇指弯曲、拇指旋转
   - 右手：同样顺序
   - 数值范围：归一化到 [0, 1]

3. 腕部六维力矩（12 维）
   - 左腕：力 (x,y,z)，力矩 (x,y,z)
   - 右腕：力 (x,y,z)，力矩 (x,y,z)
   - 单位：N, N·m

#### 固定字段顺序（不得修改）

```python
state_keys = [
    # 左臂（7）
    "state.arm.left.joint1", "state.arm.left.joint2", "state.arm.left.joint3",
    "state.arm.left.joint4", "state.arm.left.joint5", "state.arm.left.joint6",
    "state.arm.left.joint7",

    # 右臂（7）
    "state.arm.right.joint1", "state.arm.right.joint2", "state.arm.right.joint3",
    "state.arm.right.joint4", "state.arm.right.joint5", "state.arm.right.joint6",
    "state.arm.right.joint7",

    # 左手（6）
    "state.hand.left.pinky", "state.hand.left.ring", "state.hand.left.middle",
    "state.hand.left.index", "state.hand.left.thumb_bend",
    "state.hand.left.thumb_rotation",

    # 右手（6）
    "state.hand.right.pinky", "state.hand.right.ring", "state.hand.right.middle",
    "state.hand.right.index", "state.hand.right.thumb_bend",
    "state.hand.right.thumb_rotation",

    # 左腕力矩（6）
    "state.left.wrench.force.x", "state.left.wrench.force.y",
    "state.left.wrench.force.z", "state.left.wrench.torque.x",
    "state.left.wrench.torque.y", "state.left.wrench.torque.z",

    # 右腕力矩（6）
    "state.right.wrench.force.x", "state.right.wrench.force.y",
    "state.right.wrench.force.z", "state.right.wrench.torque.x",
    "state.right.wrench.torque.y", "state.right.wrench.torque.z",
]
```


### 3.2 RGB 图像（`observation.images.*`）

* 相机视角：

  * `observation.images.head`
  * `observation.images.left_wrist`
  * `observation.images.right_wrist`
* 数据类型：`video`（推荐）或 `image`
* 形状：`(3, H, W)` — **Channel-First 格式（PyTorch 标准）**
* 颜色空间：RGB
* 数值范围：`[0, 255]` uint8 或归一化后 `[0, 1]` float32

> **注意**：原始存储格式为 HWC，但在训练和推理时统一使用 CHW 格式。

---

### 3.3 语言指令（`task_descriptions`）

* 数据类型：`string`
* 形状：`(1,)`
* 语义：任务的自然语言描述
* 每个 episode **必须且仅有一条语言指令**

---

## 4. Action 规范

### 4.1 Action 向量（`action`）

* 数据类型：`float32`
* 形状：`(27,)`
* 语义：目标关节控制指令 + 任务完成标志

#### Action 组成

1. 双 7-DOF 机械臂（14 维）

   * 左臂关节 1–7（单位：弧度）
   * 右臂关节 1–7（单位：弧度）

2. 双灵巧手（12 维）

   * 顺序与 observation 完全一致
   * 数值范围：归一化到 [0, 1]

3. 任务完成标志（1 维）

   * `task_done`：one-hot 变量
   * 值为 `0.0` 表示任务未完成
   * 值为 `1.0` 表示任务已完成（通常在 episode 最后几帧标记）

#### 固定字段顺序（不得修改）

```python
action_keys = [
    # 左臂（7）
    "action.arm.left.joint1", "action.arm.left.joint2", "action.arm.left.joint3",
    "action.arm.left.joint4", "action.arm.left.joint5", "action.arm.left.joint6",
    "action.arm.left.joint7",

    # 右臂（7）
    "action.arm.right.joint1", "action.arm.right.joint2", "action.arm.right.joint3",
    "action.arm.right.joint4", "action.arm.right.joint5", "action.arm.right.joint6",
    "action.arm.right.joint7",

    # 左手（6）
    "action.hand.left.pinky", "action.hand.left.ring", "action.hand.left.middle",
    "action.hand.left.index", "action.hand.left.thumb_bend",
    "action.hand.left.thumb_rotation",

    # 右手（6）
    "action.hand.right.pinky", "action.hand.right.ring", "action.hand.right.middle",
    "action.hand.right.index", "action.hand.right.thumb_bend",
    "action.hand.right.thumb_rotation",

    # 任务完成标志（1）
    "task_done",
]
```

---

## 5. LeRobot Feature 定义

```python
features = {
    "observation.state": {
        "dtype": "float32",
        "shape": (38,),
        "names": state_keys,
    },
    "observation.images.head": {
        "dtype": "video",
        "shape": (3, H, W),  # Channel-First (CHW)
    },
    "observation.images.left_wrist": {
        "dtype": "video",
        "shape": (3, H, W),  # Channel-First (CHW)
    },
    "observation.images.right_wrist": {
        "dtype": "video",
        "shape": (3, H, W),  # Channel-First (CHW)
    },
    "action": {
        "dtype": "float32",
        "shape": (27,),  # 26 关节 + 1 task_done
        "names": action_keys,
    },
    "task_descriptions": {
        "dtype": "string",
        "shape": (1,),
    },
}
```

---

## 6. 数据集组织方式

* 每个任务对应一个数据集目录
* 每个 episode 对应一次完整的任务执行
* 原始数据来源：
  `/mnt/public/datasets/woosh_data_vla/`

### 6.1 已核对的原始数据（woosh_data_vla）

- 适用任务：拉向上拉和压箱子、拉向上拉和压箱子带干扰、提外卖
- 路径：`/mnt/public/datasets/woosh_data_vla/`
- 目录结构（示例）：`任务名/YYYY-MM-DD_HH-MM-SS/{data.csv, metadata.json, state.{head,left.wrist,right.wrist}.camera/*.jpg}`
- data.csv：96 列、行数因任务而异（示例：650/846/1465 行），所有数值列推断为 `float`，相机列为 `str`（文件名）
- metadata.json：字典，键包含 `version`（字符串）
- 图像：JPEG，分辨率 480x848，8-bit，推断 `uint8`，通道 3（RGB），每个 episode 对应 head/left_wrist/right_wrist 三路视角

#### data.csv 完整表头（96列）

```python
# 时间戳（1列）
timestamp

# 左臂关节状态（7列）
state.arm.left.joint1, state.arm.left.joint2, state.arm.left.joint3,
state.arm.left.joint4, state.arm.left.joint5, state.arm.left.joint6,
state.arm.left.joint7

# 右臂关节状态（7列）
state.arm.right.joint1, state.arm.right.joint2, state.arm.right.joint3,
state.arm.right.joint4, state.arm.right.joint5, state.arm.right.joint6,
state.arm.right.joint7

# 左手手指状态（6列）
state.hand.left.pinky, state.hand.left.ring, state.hand.left.middle,
state.hand.left.index, state.hand.left.thumb_bend, state.hand.left.thumb_rotation

# 右手手指状态（6列）
state.hand.right.pinky, state.hand.right.ring, state.hand.right.middle,
state.hand.right.index, state.hand.right.thumb_bend, state.hand.right.thumb_rotation

# 左臂关节动作（7列）
action.arm.left.joint1, action.arm.left.joint2, action.arm.left.joint3,
action.arm.left.joint4, action.arm.left.joint5, action.arm.left.joint6,
action.arm.left.joint7

# 右臂关节动作（7列）
action.arm.right.joint1, action.arm.right.joint2, action.arm.right.joint3,
action.arm.right.joint4, action.arm.right.joint5, action.arm.right.joint6,
action.arm.right.joint7

# 左手手指动作（6列）
action.hand.left.pinky, action.hand.left.ring, action.hand.left.middle,
action.hand.left.index, action.hand.left.thumb_bend, action.hand.left.thumb_rotation

# 右手手指动作（6列）
action.hand.right.pinky, action.hand.right.ring, action.hand.right.middle,
action.hand.right.index, action.hand.right.thumb_bend, action.hand.right.thumb_rotation

# 相机图像路径（3列）
state.head.camera, state.left.wrist_camera, state.right.wrist_camera

# 左腕力矩传感器（6列）
state.left.wrench.force.x, state.left.wrench.force.y, state.left.wrench.force.z,
state.left.wrench.torque.x, state.left.wrench.torque.y, state.left.wrench.torque.z

# 右腕力矩传感器（6列）
state.right.wrench.force.x, state.right.wrench.force.y, state.right.wrench.force.z,
state.right.wrench.torque.x, state.right.wrench.torque.y, state.right.wrench.torque.z

# 左手 TF 变换状态 - 位置(xyz) + 四元数(qx,qy,qz,qw)（7列）
state.tf.left_hand.x, state.tf.left_hand.y, state.tf.left_hand.z,
state.tf.left_hand.qx, state.tf.left_hand.qy, state.tf.left_hand.qz, state.tf.left_hand.qw

# 右手 TF 变换状态 - 位置(xyz) + 四元数(qx,qy,qz,qw)（7列）
state.tf.right_hand.x, state.tf.right_hand.y, state.tf.right_hand.z,
state.tf.right_hand.qx, state.tf.right_hand.qy, state.tf.right_hand.qz, state.tf.right_hand.qw

# 左手 TF 变换动作 - 位置(xyz) + 四元数(qx,qy,qz,qw)（7列）
action.tf.left_hand.x, action.tf.left_hand.y, action.tf.left_hand.z,
action.tf.left_hand.qx, action.tf.left_hand.qy, action.tf.left_hand.qz, action.tf.left_hand.qw

# 右手 TF 变换动作 - 位置(xyz) + 四元数(qx,qy,qz,qw)（7列）
action.tf.right_hand.x, action.tf.right_hand.y, action.tf.right_hand.z,
action.tf.right_hand.qx, action.tf.right_hand.qy, action.tf.right_hand.qz, action.tf.right_hand.qw
```

---

## 7. 变更日志

### v1.1 (2026-01-16)
- **图像格式**：从 `(H, W, 3)` 改为 `(3, H, W)` Channel-First 格式，与 PyTorch 标准一致
- **Action 维度**：从 `(26,)` 改为 `(27,)`，新增 `task_done` 字段
- **相机命名**：统一为 `left_wrist` / `right_wrist`（原 `lefthand` / `righthand`）

### v1.0 (初始版本)
- 初始规范定义

---

## 最终说明（非常重要）

本规范定义了数据层的**唯一事实来源（single source of truth）**。

所有算法（BC、ACT、Diffusion Policy、π0 等）都必须适配该 schema，
而 **schema 本身不得为任何算法做出修改**。

---
