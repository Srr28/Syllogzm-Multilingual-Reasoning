# Project Setup Guide

## Quick Setup (5 minutes)

### 1. Create Project Directory
```bash
mkdir semeval-2026-task11-subtask4
cd semeval-2026-task11-subtask4
```

### 2. File Structure
Create the following directory structure:
```
semeval-2026-task11-subtask4/
├── config.yaml
├── requirements.txt
├── .gitignore
├── LICENSE
│
├── data/
│   ├── raw/
│   │   └── train_data.json          (Your 1000 training examples)
│   └── processed/
│
├── models/
│   ├── pretrained/                  (Will be created by import_model.py)
│   ├── checkpoints/                 (Training checkpoints)
│   └── final/                       (Final model)
│
├── outputs/
│   ├── predictions/
│   ├── metrics/
│   └── logs/
│
├── scripts/
│   ├── import_model.py
│   ├── fine_tune.py
│   ├── evaluate.py
│   └── inference.py
│
└── src/
    ├── data_loader.py               (Rename from src_data_loader.py)
    ├── data_preprocessor.py         (Rename from src_data_preprocessor.py)
    ├── models_multilingual_model.py (Rename from src_models_multilingual_model.py)
    ├── training_trainer.py          (Rename from src_training_trainer.py)
    └── evaluation_evaluator.py      (Rename from src_evaluation_evaluator.py)
```

### 3. Copy Generated Files
- Copy all `requirements.txt`, `config.yaml`, `.gitignore`, `LICENSE`
- Copy all `scripts_*.py` files to `scripts/` folder (rename to remove prefix)
- Copy all `src_*.py` files to `src/` folder (rename to remove prefix)

### 4. Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 5. Prepare Training Data
Place your JSON file in `data/raw/train_data.json` with format:
```json
[
  {
    "id": "0",
    "syllogism": "...",
    "premises": [...],
    "conclusion": "...",
    "validity": true/false,
    "plausibility": true/false,
    "relevant_premises": [0, 1]
  }
]
```

### 6. Run Pipeline

**Step 1: Import Model**
```bash
python scripts/import_model.py --model google/mt5-large
```

**Step 2: Fine-tune**
```bash
python scripts/fine_tune.py --config config.yaml
```

**Step 3: Evaluate**
```bash
python scripts/evaluate.py --model_path models/final/model_v1 --data_path data/raw/train_data.json
```

**Step 4: Inference**
```bash
python scripts/inference.py --model_path models/final/model_v1 --data_path data/raw/test_data.json
```

## Troubleshooting

**Import Error: No module named 'src'**
- Make sure you're in the project root directory
- Add `import sys; sys.path.insert(0, '.')` at top of scripts

**CUDA Out of Memory**
- Reduce batch_size in config.yaml (e.g., from 16 to 8)

**Model Download Fails**
- Ensure internet connection
- Run: `huggingface-cli login` if needed

**File Not Found**
- Check file paths in config.yaml
- Ensure data/raw/ folder exists with training data
