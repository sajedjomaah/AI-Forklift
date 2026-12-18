"""Invoke the original trainer with isolated output paths."""
from pathlib import Path
import os
import sys

sys.modules["tensorflow"] = None  # Optional TensorBoard integration is unused.
import train_dqn
import torch

root = Path(__file__).parent
train_dqn.MODEL_DIR = root / "models"
train_dqn.LOG_DIR = root / "logs"
torch.set_num_threads(1)  # Same as train_dqn.main().
print("PyTorch", torch.__version__, "intra-op", torch.get_num_threads(),
      "inter-op", torch.get_num_interop_threads(), "CUDA available", torch.cuda.is_available(), flush=True)
train_dqn.main()

