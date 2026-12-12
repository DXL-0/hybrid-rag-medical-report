# Hybrid-RAG Medical Image Report Generation

A **Vision-Semantic Hybrid Retrieval-Augmented Generation (Hybrid-RAG)** system for medical image report generation.

## Features

- **Visual-Semantic Hybrid Retrieval**: Combines BioMedCLIP visual features with semantic disease labels
- **Adaptive In-Context Learning**: Dynamically selects relevant examples
- **Difference-Aware Prompting**: Generates reports by comparing with similar cases
- **Clinical Fact Consistency**: Ensures factual accuracy using RadGraph evaluation

## Project Structure

```
hybrid-rag-medical-report/
├── configs/              # Configuration files
├── data/                 # Data processing modules
├── models/               # Visual encoder and LLM models
├── retrieval/            # Vector database and hybrid retrieval
├── rag/                  # RAG modules (prompt, ICL)
├── evaluation/           # Evaluation metrics
├── scripts/              # Training and inference scripts
├── tests/                # Unit tests
├── utils/                # Utility functions
├── docs/                 # Documentation
└── notebooks/            # Jupyter notebooks
```

## Code map (paper module → code)

If you are reading this together with the paper, this table maps each
component described in the text to the file that implements it.

| Paper module | File | What it does |
|---|---|---|
| Data loading | `data/mimic_cxr.py` | images, reports, CheXpert labels and train/valid/test splits |
| Visual encoding | `models/visual_encoder.py` — `BioMedCLIPVisualEncoder` | BioMedCLIP image encoder, 512-d embedding |
| Disease classification | `models/disease_classifier.py` — `MultiLabelClassifier` | multi-label head with sigmoid activation and BCE loss |
| Index building | `retrieval/index_builder.py` — `IndexBuilder` | batch feature extraction, persisted as a FAISS index |
| Hybrid retrieval | `retrieval/hybrid_retriever.py` — `HybridRetriever` | visual recall → semantic rerank → final candidate list |
| Difference-aware prompting | `rag/difference_aware.py` — `DifferenceDetector` | compares the current label set with retrieved reference cases |
| ICL example selection | `rag/icl_module.py` — `ICLModule` | selects in-context examples by similarity and diversity |
| LLM generation | `models/report_generator.py` — `ReportGenerator` | Qwen/Llama loading, 4-bit quantisation, text decoding |
| Ablation entry point | `scripts/ablation_study.py` — `ABLATION_CONFIGS` | runs the pipeline with and without difference-aware prompting |
| Single-image inference | `scripts/inference.py` — `HybridRAGInference` | end-to-end report generation for one image |

## Installation

```bash
# Create virtual environment
conda create -n med_rag python=3.10
conda activate med_rag

# Install dependencies
pip install -r requirements.txt

# Install project
pip install -e .

# Install development dependencies (optional)
pip install -e ".[dev]"

# Setup pre-commit hooks (optional)
pip install pre-commit
pre-commit install
```

## Development

### Code Quality

This project uses pre-commit hooks for code quality:

```bash
# Run all checks manually
pre-commit run --all-files

# Run specific checks
black .
isort .
flake8 .
mypy .
```

### Testing

Run the test suite:

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=. --cov-report=html

# Run specific test file
pytest tests/test_metrics.py -v
```

## Quick Start

### 1. Generate Mock Data (for development)

```bash
python scripts/create_mock_data.py --num_samples 100
```

### 2. Build Vector Index

```bash
python scripts/build_index.py --data_dir data/mock --output_dir indexes/mock
```

### 3. Run Inference

```bash
python scripts/inference.py --config configs/default.yaml
```

### 4. Evaluate Results

```bash
python scripts/evaluate.py --predictions results/predictions.json
```

## MIMIC-CXR Dataset

### Data Access

1. Register at [PhysioNet](https://physionet.org/register/)
2. Complete CITI training course
3. Request access to [MIMIC-CXR](https://physionet.org/content/mimic-cxr/)
4. Download dataset

### Data Structure

```
mimic_cxr/
├── files/
│   ├── p10/
│   │   ├── pXXXXXXXX/
│   │   │   ├── sXXXXXXXX/
│   │   │   │   ├── 02aa804e-bde0afdd-0c72b1f5-7
│   │   │   │   │   ├── .dcm
│   │   │   │   │   └── .txt
│   ├── ...
├── mimic_cxr_reports.csv
├── mimic_cxr_split.csv
└── chexbert_labels.csv
```

## GPU Memory Optimization

For 24GB GPU (RTX 3090/4090), the system uses 4-bit quantization:

| Component | FP16 Memory | 4-bit Memory |
|-----------|-------------|--------------|
| BioMedCLIP | ~1.5GB | ~0.4GB |
| Llama-3-8B | ~16GB | ~5GB |
| **Total** | ~17.5GB | ~5.4GB |

## Supported Models

| Model | Parameters | Max Length |
|-------|------------|------------|
| Llama-3-8B | 8B | 8192 |
| Vicuna-7B-v1.5 | 7B | 4096 |
| Qwen2-7B | 7B | 32768 |

## Evaluation Metrics

- **BLEU-4**: N-gram overlap
- **ROUGE-L**: Longest common subsequence
- **METEOR**: Semantic similarity
- **RadGraph F1**: Clinical entity accuracy
- **RadCliQ**: Comprehensive quality score

## Configuration

Edit `configs/default.yaml` to customize:

```yaml
model:
  llm:
    name: "llama3-8b"
    quantize: true

retrieval:
  hybrid:
    visual_weight: 0.6
    semantic_weight: 0.4
    top_k: 10
```

## Citation

If you use this code, please cite:

```bibtex
@article{med_rag_2024,
  title={Hybrid-RAG: Vision-Semantic Hybrid Retrieval-Augmented Generation for Medical Report Generation},
  author={Dong, Xiaolei},
  journal={arXiv preprint},
  year={2024}
}
```

Or use the CITATION.cff file for other formats.

## License

MIT License

## Acknowledgments

- [MIMIC-CXR](https://physionet.org/content/mimic-cxr/) for the dataset
- [BioMedCLIP](https://github.com/microsoft/BiomedCLIP) for the visual encoder
- [RadGraph](https://github.com/rajpurkarlab/RadGraph) for evaluation

## Contributing

Contributions are welcome! Please read our documentation for guidelines.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes
4. Run tests (`pytest`)
5. Run pre-commit hooks (`pre-commit run --all-files`)
6. Commit your changes (`git commit -m 'Add amazing feature'`)
7. Push to the branch (`git push origin feature/amazing-feature`)
8. Open a Pull Request
