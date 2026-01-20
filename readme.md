# 文档说明
本仓库实现了lerobot框架下的模型推理与真机部署。
通信架构为服务器推理+端侧部署，模型推理端创建一个websocket服务器，机器人端创建一个websocket客户端
端测通过ROS2框架完成传感器的获取与控制。

## environment configuration
```bash
cd [project_workspace]
uv venv --python 3.11
source .venv/bin/activate
# 1. 安装除 lerobot 以外的所有依赖（严格按照旧版本）
uv pip install -r ./env_backup.txt
# 2. 拉取lerobot代码
git submodule update --init --recursive
# 3. 单独把新目录下的 lerobot 安装进去
# --no-deps 的意思是：不要去检查依赖了，刚才第1步已经把依赖全装好了，直接注册 lerobot 就行
uv pip install -e ./lerobot --no-deps
```

## usage 
### download weights
把huggingface网站上四个权重下载在本地路径，比如：
```bash
outputs/train/act_woosh_pickup_takeout/checkpoints/last/pretrained_model
```
### 基于websocket的服务器和客户端运行
websocket server运行
```python
python serve_policy.py \
        --checkpoint outputs/train/act_woosh_pickup_takeout/checkpoints/last/pretrained_model \
        --port 8000
```
websocket client 测试
```python
python test_client.py --host localhost --port 8000 \
        --dataset local/woosh_pickup_takeout \
        --num_samples 50
```
