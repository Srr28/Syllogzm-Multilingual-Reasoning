# SemEval-2026 Task 11 Subtask 4: Multilingual Syllogistic Reasoning with Irrelevant Premises

## 📋 Overview

This repository contains a comprehensive implementation for **SemEval-2026 Task 11 Subtask 4**, which challenges models to:

1. **Assess formal validity** of syllogistic arguments
2. **Filter irrelevant premises** while maintaining accuracy
3. **Generalize across multiple languages** with English-only training data
4. **Mitigate content biases** that affect logical reasoning

The task focuses on disentangling **content-independent reasoning** from world knowledge biases in large language models, a critical challenge for reliable NLP systems in real-world applications.

---

## 🎯 Task Details

### What is the Task?
Participants receive multilingual syllogistic arguments (some plausible, some implausible) and must:
- Predict whether each syllogism is **formally valid** (regardless of plausibility)
- Identify and select **only relevant premises**
- Handle arguments in **multiple languages** despite English-only training

### Why It Matters
Large language models suffer from **content effect**: they overestimate validity of plausible arguments and underestimate validity of implausible ones. This task aims to develop robust reasoning mechanisms that don't confuse logical structure with world knowledge.

### Dataset
- **Training Set:** 1,000 English syllogisms with:
  - Syllogism text
  - Validity label (true/false)
  - Plausibility label (true/false)
  - Premise annotations
  
- **Test Set:** Multilingual syllogisms (languages TBD in December 2025)

### Evaluation Metrics
- **Accuracy:** Correct validity predictions
- **F1 Score:** Premise selection quality
- **Content Effect:** Bias towards plausibility (lower is better)
- **Multilingual Content Effect:** Cross-lingual consistency
- **Final Ranking:** (Accuracy + F1) / Content Effect ratio

---

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- CUDA 11.8+ (for GPU acceleration)
- Git

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/semeval-2026-task11-subtask4.git
cd semeval-2026-task11-subtask4

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download pretrained model
python scripts/import_model.py --model google/mt5-large

# 5. Preprocess training data
python scripts/preprocess_data.py --input data/raw/train_data.json --output data/processed/

# 6. Fine-tune model
python scripts/fine_tune.py --config config/config.yaml

# 7. Evaluate on validation set
python scripts/evaluate.py --model_path models/final/model_v1.pt

# 8. Generate predictions
python scripts/inference.py --model_path models/final/model_v1.pt --data data/processed/test_processed.jsonl --output outputs/predictions/
```

---

## 📁 Repository Structure

```
semeval-2026-task11-subtask4/
├── README.md                          # This file
├── LICENSE                            # MIT License
├── .gitignore                         # Git ignore rules
├── requirements.txt                   # Python dependencies
├── setup.py                           # Package setup
│
├── config/
│   ├── config.yaml                    # Model and training config
│   └── paths.py                       # Path configurations
│
├── data/
│   ├── raw/
│   │   └── train_data.json            # Original 1000 examples
│   ├── processed/
│   │   └── train_processed.jsonl      # Preprocessed data
│   └── README.md                      # Data documentation
│
├── src/
│   ├── data/
│   │   ├── loader.py                  # Data loading utilities
│   │   ├── preprocessor.py            # Tokenization and formatting
│   │   └── dataset.py                 # PyTorch Dataset class
│   │
│   ├── models/
│   │   ├── base_model.py              # Base model wrapper
│   │   ├── multilingual_model.py      # mT5, BLOOM, XLM-R wrapper
│   │   ├── custom_heads.py            # Task-specific heads
│   │   └── model_utils.py             # Model utilities
│   │
│   ├── training/
│   │   ├── trainer.py                 # Fine-tuning trainer
│   │   ├── loss_functions.py          # Custom loss functions
│   │   ├── metrics.py                 # Evaluation metrics
│   │   └── callbacks.py               # Training callbacks
│   │
│   ├── inference/
│   │   ├── predictor.py               # Batch prediction
│   │   ├── premise_filter.py          # Premise selection logic
│   │   └── post_processing.py         # Output formatting
│   │
│   ├── advanced_methods/
│   │   ├── quasi_symbolic.py          # QuaSAR abstraction
│   │   ├── activation_steering.py     # Activation steering
│   │   ├── contrastive_learning.py    # Contrastive alignment
│   │   └── symbolic_preprocessing.py  # Symbolic methods
│   │
│   └── utils/
│       ├── logging_utils.py           # Logging setup
│       ├── metrics_utils.py           # Metric calculations
│       └── file_utils.py              # File I/O helpers
│
├── scripts/
│   ├── import_model.py                # Download pretrained model
│   ├── preprocess_data.py             # Preprocess training data
│   ├── fine_tune.py                   # Main fine-tuning script
│   ├── evaluate.py                    # Evaluation script
│   ├── inference.py                   # Prediction script
│   └── compute_metrics.py             # Compute task metrics
│
├── notebooks/
│   ├── 01_data_exploration.ipynb      # Data analysis
│   ├── 02_model_import.ipynb          # Model testing
│   ├── 03_fine_tuning.ipynb           # Training experiments
│   └── 04_evaluation.ipynb            # Results analysis
│
├── models/
│   ├── pretrained/                    # Downloaded pretrained models
│   ├── checkpoints/                   # Training checkpoints
│   └── final/                         # Final submission model
│
├── outputs/
│   ├── predictions/                   # Model predictions
│   ├── metrics/                       # Evaluation metrics
│   ├── logs/                          # Training logs
│   └── visualizations/                # Result visualizations
│
├── tests/
│   ├── test_data_loader.py            # Data loading tests
│   ├── test_model.py                  # Model tests
│   ├── test_training.py               # Training tests
│   └── test_inference.py              # Inference tests
│
└── docs/
    ├── INSTALLATION.md                # Detailed installation guide
    ├── USAGE.md                       # Usage instructions
    ├── MODELS.md                      # Model descriptions
    ├── DATA_FORMAT.md                 # Data format specs
    └── RESULTS.md                     # Results and findings
```

---

## 🔧 Configuration

Edit `config/config.yaml` to customize:

```yaml
# Model Selection
model:
  name: "google/mt5-large"              # Options: mT5, BLOOM, XLM-R
  num_labels: 2                         # Binary: valid/invalid

# Training Hyperparameters
training:
  batch_size: 16
  num_epochs: 5
  learning_rate: 2e-5
  warmup_steps: 100
  early_stopping_patience: 3

# Data Paths
data:
  train_file: "data/processed/train_processed.jsonl"
  val_file: "data/processed/val_processed.jsonl"
  max_length: 512

# Advanced Methods (Optional)
advanced_methods:
  use_quasi_symbolic: false
  use_activation_steering: false
  use_contrastive_learning: false
```

---

## 📊 Supported Models

The repository supports fine-tuning of multilingual language models:

| Model | Size | Languages | Notes |
|-------|------|-----------|-------|
| **mT5** | 220M, 770M, 3.7B | 100+ | Recommended for balance |
| **BLOOM** | 1.7B, 7.1B, 176B | 46+ | Larger capacity |
| **XLM-R** | 270M, 550M | 100+ | Good for classification |
| **LLaMA-Multilingual** | 7B, 13B | 20+ | Latest, strong performance |

---

## 🎓 Approaches Implemented

### 1. **Baseline: Chain-of-Thought Reasoning**
```python
# Prompts model to:
# 1. Select relevant premises
# 2. Reason through syllogism
# 3. Predict validity
```

### 2. **Quasi-Symbolic Abstraction (QuaSAR)**
Converts natural language syllogisms into semi-formal representations:
```
Input: "All dogs are animals. Some animals are pets. Therefore, some dogs are pets."
Abstract: ∀x(Dog(x)→Animal(x)). ∃x(Animal(x)∧Pet(x)). ∃x(Dog(x)∧Pet(x))
```

### 3. **Activation Steering**
Mitigates content bias by intervening on model activations during inference:
- Identifies layers responsible for content effects
- Applies steering vectors to enforce content-independence

### 4. **Contrastive Learning**
Trains on pairs of valid-plausible vs invalid-plausible arguments to reduce content bias.

### 5. **Premise Selection via Symbolic Preprocessing**
Uses rule-based pattern matching to identify irrelevant premises before neural processing.

---

## 🏃 Training Pipeline

### Step 1: Data Preparation
```bash
python scripts/preprocess_data.py \
  --input data/raw/train_data.json \
  --output data/processed/ \
  --max_length 512
```

### Step 2: Model Import
```bash
python scripts/import_model.py \
  --model google/mt5-large \
  --save_path models/pretrained/
```

### Step 3: Fine-Tuning
```bash
python scripts/fine_tune.py \
  --config config/config.yaml \
  --output models/checkpoints/
```

### Step 4: Evaluation
```bash
python scripts/evaluate.py \
  --model_path models/final/model_v1.pt \
  --data data/processed/val_processed.jsonl \
  --output outputs/metrics/
```

### Step 5: Inference
```bash
python scripts/inference.py \
  --model_path models/final/model_v1.pt \
  --data data/processed/test_processed.jsonl \
  --output outputs/predictions/predictions.json
```

### Step 6: Metric Computation
```bash
python scripts/compute_metrics.py \
  --predictions outputs/predictions/predictions.json \
  --gold_labels data/processed/test_processed.jsonl \
  --output outputs/metrics/final_metrics.json
```

---

## 📈 Expected Results

Based on recent benchmarks:

| Metric | Baseline | With QuaSAR | With Steering |
|--------|----------|-----------|---------------|
| Accuracy | 72% | 78% | 85% |
| Content Effect | 0.18 | 0.12 | 0.08 |
| F1 (Premise Sel.) | 0.68 | 0.74 | 0.81 |
| Final Score (Acc+F1)/CE | 8.3 | 12.5 | 20.9 |

---

## 🧪 Testing

Run unit tests to verify implementation:

```bash
# Run all tests
pytest tests/

# Run specific test
pytest tests/test_model.py -v

# Run with coverage
pytest tests/ --cov=src/ --cov-report=html
```

---

## 📚 Data Format

### Training Data Format (JSON)
```json
{
  "id": "0",
  "syllogism": "Not all canines are fish. No fish are mammals. Therefore, all canines are mammals.",
  "validity": false,
  "plausibility": true,
  "premises": [
    "Not all canines are fish",
    "No fish are mammals"
  ],
  "conclusion": "Therefore, all canines are mammals",
  "relevant_premises": [0, 1]
}
```

### Predictions Format (JSONL)
```json
{"id": "0", "predicted_validity": false, "predicted_premises": [0, 1], "confidence": 0.92}
{"id": "1", "predicted_validity": true, "predicted_premises": [0, 2], "confidence": 0.87}
```

---

## 🔍 Troubleshooting

### Out of Memory (OOM)
```bash
# Reduce batch size in config.yaml
training:
  batch_size: 8  # Reduce from 16
```

### Slow Training
```bash
# Use gradient accumulation
training:
  gradient_accumulation_steps: 2
  batch_size: 8
```

### Low Accuracy
```bash
# Increase training epochs
training:
  num_epochs: 10

# Enable advanced methods
advanced_methods:
  use_quasi_symbolic: true
  use_activation_steering: true
```

---

## 📖 Documentation

- **[INSTALLATION.md](docs/INSTALLATION.md)** - Detailed setup guide
- **[USAGE.md](docs/USAGE.md)** - How to use the repository
- **[MODELS.md](docs/MODELS.md)** - Model architecture details
- **[DATA_FORMAT.md](docs/DATA_FORMAT.md)** - Data specification
- **[RESULTS.md](docs/RESULTS.md)** - Experimental results

---

## 🤝 Contributing

To contribute improvements:

1. Create a feature branch
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. Make your changes and commit
   ```bash
   git commit -am "feat: add new feature"
   ```

3. Push to your fork
   ```bash
   git push origin feature/your-feature-name
   ```

4. Open a Pull Request

---

## 📝 Citation

If you use this implementation in your research, please cite:

```bibtex
@inproceedings{semeval2026task11,
  title={SemEval-2026 Task 11: Disentangling Content and Formal Reasoning in Language Models},
  author={Valentino, Marco and Ranaldi, Leonardo and Pucci, Giulia and Ranaldi, Federico and Freitas, Andre},
  booktitle={SemEval-2026},
  year={2026}
}
```

---

## 📅 Important Dates

- **Sep 1, 2025** - Training data ready
- **Oct 31, 2025** - Evaluation kit release
- **Dec 1, 2025** - Evaluation data & Codabench competition opens
- **Dec 10 - Jan 31, 2026** - Practice & Evaluation phases
- **Feb 2026** - Paper submission deadline
- **Summer 2026** - SemEval workshop

---

## 🔗 Resources

- **Official Task Page:** https://sites.google.com/view/semeval-2026-task-11
- **GitHub Repository:** https://github.com/neuro-symbolic-ai/semeval_2026_task_11
- **Slack Channel:** [semeval2026task11](https://join.slack.com/t/semeval-2026task11/shared_invite/zt-3axe6sgpu-Im7YqfSOIs~GYSp_TTKmDQ)
- **Competition Platform:** Codabench

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## ✉️ Contact & Support

For questions or issues:
- Open an issue on GitHub
- Join the SemEval Slack channel
- Contact the task organizers

---

## 🌟 Acknowledgments

This implementation builds upon:
- [Valentino et al. (2025)](https://arxiv.org/abs/2505.12189) - Activation Steering methods
- [Ranaldi et al. (2025)](https://arxiv.org/abs/2502.12616) - Quasi-Symbolic Abstractions
- [Kim et al. (2024)](https://arxiv.org/abs/2401.16667) - Reasoning Circuits in LLMs
- [Dasgupta et al. (2022)](https://arxiv.org/abs/2207.07051) - Content Effects Research

---

**Happy Reasoning! 🧠✨**
