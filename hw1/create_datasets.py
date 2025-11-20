from typing import Literal

from datasets import load_dataset
from dotenv import load_dotenv
import pandas as pd

from tqdm import tqdm
import torch
import os

load_dotenv()

from transformers import AutoTokenizer, AutoModelForCausalLM

from config import cfg

tokenizer = AutoTokenizer.from_pretrained("google/gemma-3-270m")
model = AutoModelForCausalLM.from_pretrained("google/gemma-3-270m")
model.to(cfg.device).bfloat16()

data = load_dataset("SetFit/enron_spam")
# To simplify things, let's keep only the short samples (< 800 characters)
data = data.filter(lambda x: len(x["text"]) < 800)


INFERENCE_BATCH_SIZE: int = 8
N_HIDDEN_LAYERS: int = model.config.num_hidden_layers
N_EMBEDDING_DIM: int = model.config.hidden_size

def tokenize_data(split: Literal["train", "test"]) -> None:
    print(f"=== {split.upper()} SPLIT ===")
    dataframe = data[split].to_pandas()
    dataframe = dataframe.sort_values(by="text", key=lambda x: x.str.len())
    dataframe = dataframe.drop_duplicates(subset=["text"])
    print("Samples:", dataframe.shape[0])
    X, y = dataframe.text.values.tolist(), dataframe.label.values.tolist() # X: list[str], y: list[int]

    embeddings = torch.zeros(N_HIDDEN_LAYERS, len(X), N_EMBEDDING_DIM, dtype=torch.bfloat16)

    for i in tqdm(range(0, len(X), INFERENCE_BATCH_SIZE)):
        batch_texts = X[i:i+INFERENCE_BATCH_SIZE]
        batch_tokenized = tokenizer(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=model.config.max_position_embeddings,
        )
        batch_tokenized = {key: value.to(cfg.device) for key, value in batch_tokenized.items()}

        with torch.no_grad():
            outputs = model(**batch_tokenized, output_hidden_states=True)

            for j in range(N_HIDDEN_LAYERS):
                embeddings[j, i:i+INFERENCE_BATCH_SIZE, :] = outputs.hidden_states[j][:, -1, :].cpu()

    # save input embeddings
    for i in range(N_HIDDEN_LAYERS):
        torch.save(embeddings[i], f"data/{split}/embeddings/layer_{i}.pt")
    
    # save labels
    torch.save(torch.tensor(y), f"data/{split}/labels.pt")


if __name__ == "__main__":
    tokenize_data(split="train")
    tokenize_data(split="test")
