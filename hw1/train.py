from typing import Literal

from tqdm import tqdm
from torch.utils.data import TensorDataset, DataLoader
import torch

from model import SpamClassifier
from config import cfg


def load_data(layer_idx: int, split: Literal["train", "test"]) -> tuple[torch.Tensor, torch.Tensor]:
    embeddings = torch.load(f"data/{split}/embeddings/layer_{layer_idx}.pt")
    labels = torch.load(f"data/{split}/labels.pt")
    return embeddings, labels


def evaluate(model, loader) -> tuple[float, float]:  # loss + accuracy
    model.eval()

    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(cfg.device), labels.to(cfg.device)
            with torch.autocast(device_type=cfg.device, dtype=torch.bfloat16):
                outputs = model(inputs)
                accuracy = (outputs.argmax(dim=1) == labels).float().mean()
    return accuracy.item()


def train(layer_idx: int, verbose: bool = False):
    metrics = {i: {} for i in range(1, cfg.n_epochs + 1)}
    model = SpamClassifier().to(cfg.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    loss = torch.nn.CrossEntropyLoss()

    train_embeddings, train_labels = load_data(layer_idx=layer_idx, split="train")
    test_embeddings, test_labels = load_data(layer_idx=layer_idx, split="test")

    train_dataset = TensorDataset(train_embeddings, train_labels)
    train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True)

    test_dataset = TensorDataset(test_embeddings, test_labels)
    test_loader = DataLoader(test_dataset, batch_size=cfg.batch_size, shuffle=False)

    for epoch in range(cfg.n_epochs):
        model.train()
        for inputs, labels in train_loader:

            inputs, labels = inputs.to(cfg.device), labels.to(cfg.device)
            with torch.autocast(device_type=cfg.device, dtype=torch.bfloat16):
                outputs = model(inputs)
                loss_value = loss(outputs, labels)

            optimizer.zero_grad()
            loss_value.backward()
            optimizer.step()

        if cfg.evaluate_each_epoch:
            test_acc = evaluate(model, loader=test_loader)
            train_acc = evaluate(model, loader=train_loader)
            metrics[epoch + 1]["train_accuracy"] = train_acc
            metrics[epoch + 1]["test_accuracy"] = test_acc

            if verbose:
                print(f"Epoch {epoch + 1}/{cfg.n_epochs} | Train Acc: {train_acc:.4f} | Test Acc: {test_acc:.4f}")

    return metrics
