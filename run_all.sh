#!/bin/bash
# ============================================================================
# Hybrid-RAG SCI二区论文实验 - 一键运行脚本
# ============================================================================
# 用法: ./run_all.sh
# 说明: 自动运行所有实验并生成论文图表
# ============================================================================

set -e  # 遇到错误立即退出

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 配置变量
DATA_DIR="data/mock"
INDEX_DIR="indexes/mock_train"
RESULTS_DIR="results/paper_experiments"
FIGURES_DIR="figures"
CHECKPOINT_DIR="checkpoints/classifier"
LOG_DIR="logs"

# 创建目录
mkdir -p $LOG_DIR

echo -e "${BLUE}=========================================="
echo "Hybrid-RAG SCI二区论文实验"
echo "==========================================${NC}"

# ============================================================================
# 阶段1: 环境检查
# ============================================================================
echo -e "\n${YELLOW}[1/6] 环境检查...${NC}"

echo "检查Python版本..."
python --version

echo "检查CUDA..."
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
python -c "import torch; print(f'GPU count: {torch.cuda.device_count()}')"

echo "检查核心模块..."
python -c "from models.visual_encoder import BioMedCLIPVisualEncoder; print('BioMedCLIP OK')"
python -c "from models.report_generator import ReportGenerator; print('LLM OK')"
python -c "from retrieval.hybrid_retriever import HybridRetriever; print('Retriever OK')"
python -c "from evaluation.metrics import compute_all_metrics; print('Metrics OK')"

echo -e "${GREEN}环境检查通过！${NC}"

# ============================================================================
# 阶段2: 数据准备
# ============================================================================
echo -e "\n${YELLOW}[2/6] 数据准备...${NC}"

if [ ! -d "$DATA_DIR" ]; then
    echo "生成模拟数据..."
    python scripts/create_mock_data.py \
        --num_samples 1000 \
        --output_dir $DATA_DIR \
        --image_size 224
else
    echo "数据目录已存在，跳过数据生成"
fi

echo "数据文件:"
ls -la $DATA_DIR/

# ============================================================================
# 阶段3: 索引构建
# ============================================================================
echo -e "\n${YELLOW}[3/6] 索引构建...${NC}"

if [ ! -d "$INDEX_DIR" ]; then
    echo "构建FAISS向量索引..."
    python scripts/build_index.py \
        --data_dir $DATA_DIR/train \
        --output_dir $INDEX_DIR \
        --index_type ivf_pq \
        --num_clusters 256
else
    echo "索引目录已存在，跳过索引构建"
fi

echo "索引文件:"
ls -la $INDEX_DIR/

# ============================================================================
# 阶段4: 模型训练
# ============================================================================
echo -e "\n${YELLOW}[4/6] 模型训练...${NC}"

if [ ! -f "$CHECKPOINT_DIR/best_model.pt" ]; then
    echo "训练疾病分类器..."
    python scripts/train.py \
        --config configs/default.yaml \
        --data_dir $DATA_DIR \
        --output_dir $CHECKPOINT_DIR \
        --epochs 20 \
        --batch_size 16 \
        --lr 1e-4 2>&1 | tee $LOG_DIR/training.log
else
    echo "模型已存在，跳过训练"
fi

echo "模型文件:"
ls -la $CHECKPOINT_DIR/

# ============================================================================
# 阶段5: 运行所有实验
# ============================================================================
echo -e "\n${YELLOW}[5/6] 运行实验 (耗时最长)...${NC}"

echo "运行所有实验..."
python scripts/run_all_experiments.py \
    --config configs/default.yaml \
    --index_path $INDEX_DIR \
    --output_dir $RESULTS_DIR \
    --max_samples 500 2>&1 | tee $LOG_DIR/experiments.log

echo "实验结果:"
ls -la $RESULTS_DIR/

# ============================================================================
# 阶段6: 生成论文图表
# ============================================================================
echo -e "\n${YELLOW}[6/6] 生成论文图表...${NC}"

python scripts/visualization.py \
    --results_dir $RESULTS_DIR \
    --output_dir $FIGURES_DIR 2>&1 | tee $LOG_DIR/visualization.log

echo "生成的图表:"
ls -la $FIGURES_DIR/

# ============================================================================
# 完成
# ============================================================================
echo -e "\n${GREEN}=========================================="
echo "所有实验完成！"
echo "==========================================${NC}"

echo -e "\n结果目录:"
echo "  - 实验结果: $RESULTS_DIR"
echo "  - 论文图表: $FIGURES_DIR"
echo "  - 训练日志: $LOG_DIR"

echo -e "\n下一步:"
echo "  1. 检查实验结果: cat $RESULTS_DIR/experiment_summary.json"
echo "  2. 查看图表: open $FIGURES_DIR/"
echo "  3. 撰写论文: 参考 docs/EXPERIMENT_GUIDE.md"

# ============================================================================
# 生成结果摘要
# ============================================================================
echo -e "\n${BLUE}实验结果摘要:${NC}"

if [ -f "$RESULTS_DIR/experiment_summary.json" ]; then
    echo "----------------------------------------"
    python -c "
import json
with open('$RESULTS_DIR/experiment_summary.json') as f:
    data = json.load(f)
    print(f'实验数量: {len(data.get(\"experiments_run\", []))}')
    print(f'输出目录: {data.get(\"output_dir\", \"N/A\")}')
"
    echo "----------------------------------------"
fi

echo -e "\n${GREEN}完成！${NC}"
