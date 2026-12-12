# 离线模型与数据迁移指南

本文档介绍如何在本地下载模型和数据，然后上传到 Linux 服务器使用。适用于服务器网络受限或下载速度慢的场景。

---

## 目录

1. [本地环境准备](#1-本地环境准备)
2. [下载模型](#2-下载模型)
3. [下载数据集](#3-下载数据集)
4. [上传到服务器](#4-上传到服务器)
5. [服务器端配置](#5-服务器端配置)
6. [代码中使用本地模型](#6-代码中使用本地模型)
7. [常用命令速查](#7-常用命令速查)

---

## 1. 本地环境准备

### 1.1 安装 huggingface-hub

```bash
pip install huggingface-hub
```

### 1.2 登录 Hugging Face（如需下载受限模型）

```bash
# 方式一：使用 token 登录
huggingface-cli login

# 方式二：使用环境变量
export HF_TOKEN=your_token_here
```

> 获取 Token: https://huggingface.co/settings/tokens

---

## 2. 下载模型

### 2.1 使用 huggingface-cli 下载整个模型

```bash
# 基本语法
huggingface-cli download <repo_id> --local-dir <本地保存路径>

# 示例：下载 BERT 模型
huggingface-cli download google-bert/bert-base-chinese --local-dir ./models/bert-base-chinese

# 示例：下载 LLM 模型（如 Qwen）
huggingface-cli download Qwen/Qwen2.5-7B-Instruct --local-dir ./models/Qwen2.5-7B-Instruct

# 下载特定分支或 revision
huggingface-cli download <repo_id> --revision main --local-dir ./models/<model_name>
```

### 2.2 使用 huggingface-cli 下载单个文件

```bash
# 下载指定文件
huggingface-cli download <repo_id> <文件路径> --local-dir ./models/<model_name>

# 示例：只下载 config.json
huggingface-cli download google-bert/bert-base-chinese config.json --local-dir ./models/bert-base-chinese
```

### 2.3 使用 Python 脚本批量下载

```python
from huggingface_hub import snapshot_download

# 下载完整模型
model_path = snapshot_download(
    repo_id="Qwen/Qwen2.5-7B-Instruct",
    local_dir="./models/Qwen2.5-7B-Instruct",
    local_dir_use_symlinks=False,  # 不使用符号链接，方便打包传输
    resume_download=True  # 支持断点续传
)
print(f"模型已下载到: {model_path}")
```

### 2.4 使用 modelscope 下载（国内镜像）

```bash
# 安装 modelscope
pip install modelscope

# 使用 Python 下载
python -c "
from modelscope import snapshot_download
model_dir = snapshot_download('Qwen/Qwen2.5-7B-Instruct', cache_dir='./models')
print(f'下载完成: {model_dir}')
"
```

---

## 3. 下载数据集

### 3.1 使用 huggingface-cli 下载数据集

```bash
# 下载数据集
huggingface-cli download <repo_id> --repo-type dataset --local-dir <本地路径>

# 示例
huggingface-cli download openai/gsm8k --repo-type dataset --local-dir ./datasets/gsm8k
```

### 3.2 使用 Python 下载数据集

```python
from huggingface_hub import snapshot_download

dataset_path = snapshot_download(
    repo_id="openai/gsm8k",
    repo_type="dataset",
    local_dir="./datasets/gsm8k",
    local_dir_use_symlinks=False
)
print(f"数据集已下载到: {dataset_path}")
```

### 3.3 使用 datasets 库下载并保存

```python
from datasets import load_dataset

# 下载数据集
dataset = load_dataset("openai/gsm8k")

# 保存到本地
dataset.save_to_disk("./datasets/gsm8k_local")

# 后续加载
# dataset = load_dataset("./datasets/gsm8k_local")
```

---

## 4. 上传到服务器

### 4.1 使用 scp 上传（小文件推荐）

```bash
# 上传单个模型目录
scp -r ./models/Qwen2.5-7B-Instruct user@server:/home/user/models/

# 上传多个目录
scp -r ./models/* user@server:/home/user/models/
scp -r ./datasets/* user@server:/home/user/datasets/

# 指定端口
scp -P 2222 -r ./models/* user@server:/home/user/models/
```

### 4.2 使用 rsync 上传（大文件推荐，支持断点续传）

```bash
# 基本同步
rsync -avzP ./models/ user@server:/home/user/models/

# 参数说明：
# -a: 归档模式，保留权限、时间戳等
# -v: 显示详细信息
# -z: 压缩传输
# -P: 显示进度并支持断点续传

# 排除某些文件
rsync -avzP --exclude='*.pyc' --exclude='__pycache__' ./models/ user@server:/home/user/models/

# 显示传输进度
rsync -avzP --progress ./models/ user@server:/home/user/models/
```

### 4.3 先打包再传输（网络不稳定时推荐）

```bash
# 本地打包
tar -czvf models.tar.gz ./models/
tar -czvf datasets.tar.gz ./datasets/

# 上传压缩包
rsync -avzP models.tar.gz user@server:/home/user/
rsync -avzP datasets.tar.gz user@server:/home/user/

# 服务器端解压
ssh user@server "cd /home/user && tar -xzvf models.tar.gz && tar -xzvf datasets.tar.gz"
```

### 4.4 使用 screen/tmux 防止中断

```bash
# 在服务器上安装 screen（如果没有）
sudo apt install screen  # Ubuntu/Debian
sudo yum install screen  # CentOS

# 创建会话
screen -S upload

# 然后执行上传命令...

# 断开会话（保持运行）: Ctrl+A, D
# 重新连接: screen -r upload
```

---

## 5. 服务器端配置

### 5.1 设置环境变量

```bash
# 添加到 ~/.bashrc 或 ~/.zshrc

# 设置模型缓存目录
export HF_HOME=/home/user/huggingface_cache
export TRANSFORMERS_CACHE=/home/user/models
export HF_DATASETS_CACHE=/home/user/datasets

# 设置离线模式
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# 使配置生效
source ~/.bashrc
```

### 5.2 目录结构建议

```
/home/user/
├── models/
│   ├── bert-base-chinese/
│   ├── Qwen2.5-7B-Instruct/
│   └── bge-large-zh/
├── datasets/
│   ├── medical_qa/
│   └── train_data/
└── huggingface_cache/  # HF 缓存目录
```

---

## 6. 代码中使用本地模型

### 6.1 Transformers 加载本地模型

```python
from transformers import AutoModel, AutoTokenizer

# 方式一：直接指定本地路径
model_path = "/home/user/models/Qwen2.5-7B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
model = AutoModel.from_pretrained(model_path, local_files_only=True)

# 方式二：使用环境变量自动查找
import os
os.environ["TRANSFORMERS_CACHE"] = "/home/user/models"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
model = AutoModel.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
```

### 6.2 LangChain 加载本地模型

```python
from langchain_huggingface import HuggingFaceEmbeddings

# 加载本地 embedding 模型
embeddings = HuggingFaceEmbeddings(
    model_name="/home/user/models/bge-large-zh",
    model_kwargs={"local_files_only": True}
)
```

### 6.3 LlamaIndex 加载本地模型

```python
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

embed_model = HuggingFaceEmbedding(
    model_name="/home/user/models/bge-large-zh"
)
```

### 6.4 使用 vLLM 加载本地模型

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="/home/user/models/Qwen2.5-7B-Instruct",
    trust_remote_code=True
)
```

### 6.5 加载本地数据集

```python
from datasets import load_dataset

# 加载保存的数据集
dataset = load_dataset("/home/user/datasets/medical_qa")

# 或加载 JSON/CSV 文件
dataset = load_dataset("json", data_files="/home/user/datasets/train.json")
dataset = load_dataset("csv", data_files="/home/user/datasets/train.csv")
```

---

## 7. 常用命令速查

### 下载命令

```bash
# 下载模型
huggingface-cli download <repo_id> --local-dir <path>

# 下载数据集
huggingface-cli download <repo_id> --repo-type dataset --local-dir <path>

# 查看下载的缓存
huggingface-cli scan-cache

# 删除缓存
huggingface-cli delete-cache
```

### 上传命令

```bash
# scp 上传
scp -r <local_path> user@server:<remote_path>

# rsync 上传（推荐）
rsync -avzP <local_path> user@server:<remote_path>

# 查看服务器文件
ssh user@server "ls -la /home/user/models/"
```

### 检查命令

```bash
# 检查模型文件完整性
ls -la models/Qwen2.5-7B-Instruct/
# 应包含: config.json, model.safetensors/pytorch_model.bin, tokenizer.json 等

# 检查磁盘空间
df -h

# 检查目录大小
du -sh models/
```

---

## 附录：常见问题

### Q1: 下载速度很慢怎么办？

使用国内镜像或代理：
```bash
# 使用 HF 镜像
export HF_ENDPOINT=https://hf-mirror.com

# 或使用 ModelScope
pip install modelscope
```

### Q2: 模型文件很大，上传经常中断？

使用 rsync 的断点续传功能：
```bash
rsync -avzP --partial --progress ./models/ user@server:/home/user/models/
```

### Q3: 如何验证模型是否完整？

```python
from transformers import AutoTokenizer, AutoModel

try:
    tokenizer = AutoTokenizer.from_pretrained("./models/model_name")
    model = AutoModel.from_pretrained("./models/model_name")
    print("模型加载成功！")
except Exception as e:
    print(f"模型文件可能损坏: {e}")
```

### Q4: 服务器内存不够加载大模型怎么办？

```python
# 使用 8-bit 量化
model = AutoModel.from_pretrained(
    model_path,
    load_in_8bit=True,
    device_map="auto"
)

# 使用 4-bit 量化
from transformers import BitsAndBytesConfig
bnb_config = BitsAndBytesConfig(load_in_4bit=True)
model = AutoModel.from_pretrained(
    model_path,
    quantization_config=bnb_config,
    device_map="auto"
)
```

---

## 相关资源

- [Hugging Face 官方文档](https://huggingface.co/docs/huggingface_hub)
- [Transformers 文档](https://huggingface.co/docs/transformers)
- [HF-Mirror 镜像站](https://hf-mirror.com)
- [ModelScope](https://modelscope.cn)
