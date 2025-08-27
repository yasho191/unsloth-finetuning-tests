# Unsloth Setup for P5e Instance (NVIDIA H200)

## Prerequisites
- P5e instance with NVIDIA H200 GPU
- CUDA 12.1+ drivers installed
- Conda/Miniconda installed

## Setup with Conda

### 1. Create Unsloth Environment
```bash
conda create --name unsloth_env \
    python=3.11 \
    pytorch-cuda=12.1 \
    pytorch cudatoolkit xformers -c pytorch -c nvidia -c xformers \
    -y
```

### 2. Activate and Install Unsloth
```bash
conda activate unsloth_env
pip install unsloth
```

### 3. Verify Installation
```python
from unsloth import FastLanguageModel
import torch

# Check GPU availability
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"GPU count: {torch.cuda.device_count()}")
print(f"GPU name: {torch.cuda.get_device_name(0)}")
```

## H200 Optimized Models
For H200's 141GB VRAM, you can run large models:

```python
# Large models that fit on H200
models = [
    "unsloth/Meta-Llama-3.1-70B-bnb-4bit",     # 70B model
    "unsloth/Meta-Llama-3.1-405B-bnb-4bit",    # 405B model!
    "unsloth/gemma-2-27b-bnb-4bit",            # Gemma 27B
    "unsloth/Llama-3.3-70B-Instruct-bnb-4bit" # Llama 3.3 70B
]
```

## Performance on H200
- **Context Length**: Up to 342K+ tokens for 8B models
- **Memory**: 75%+ VRAM reduction vs standard training
- **Speed**: 2x faster training
- **Batch Size**: Larger batches possible due to memory efficiency

## Usage
```bash
# Always activate environment first
conda activate unsloth_env
python your_training_script.py
```

Ready to fine-tune! 🦥