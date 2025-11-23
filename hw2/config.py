import os

import torch


ENCODER_MODEL: str = "google/embeddinggemma-300m"
DEVICE: str = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
TRAIN_SIZE: int = 18_000
N_CLASSES: int = 6
MAX_STEPS: int = 1_000
EVALUATE_EACH_N_STEPS: int = 100
LAMBDA_NDCG: float = 0.5

DATA_DIR: str = "data"
os.makedirs(DATA_DIR, exist_ok=True)

EMBEDDINGS_DIR: str = os.path.join(DATA_DIR, "embeddings")
os.makedirs(EMBEDDINGS_DIR, exist_ok=True)


