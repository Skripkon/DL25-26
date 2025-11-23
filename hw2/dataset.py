import os

import kagglehub
import pandas as pd
import torch
from torch.utils.data import Dataset
import numpy as np
from tqdm import tqdm
from sentence_transformers import SentenceTransformer


def get_raw_data(split: str):
    path = kagglehub.dataset_download("shivanandmn/multilabel-classification-dataset")
    df = pd.read_csv(os.path.join(path, f"{split}.csv"))

    target_columns = [
        col for col in df.columns.values
        if col not in ['ID', 'TITLE', 'ABSTRACT']
    ]

    titles = df["TITLE"].values
    abstracts = df["ABSTRACT"].values
    labels = df[target_columns].values

    return titles, abstracts, labels


def encode_texts(texts: list[str], encoder: SentenceTransformer, save_to: str, batch_size: int = 256) -> torch.Tensor:

    if os.path.exists(save_to):
        return torch.load(save_to)
    
    embeddings = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Encoding texts"):
        batch = texts[i:i+batch_size]
        with torch.no_grad():
            batch_embeddings = encoder.encode_query(batch)
        embeddings.append(batch_embeddings)
    
    torch_embeddings = torch.tensor(np.concatenate(embeddings))
    torch.save(torch_embeddings, save_to)
    return torch_embeddings


class ArxivDataset(Dataset):
    def __init__(self, embeddings, labels):
        self.embeddings = embeddings
        self.labels = labels
    
    def __len__(self):
        return len(self.embeddings)
    
    def __getitem__(self, idx):
        return self.embeddings[idx], self.labels[idx]

