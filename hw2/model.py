import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from sklearn.metrics import f1_score

from allrank.models.losses.neuralNDCG import neuralNDCG  # 
from config import DEVICE, MAX_STEPS, EVALUATE_EACH_N_STEPS, LAMBDA_NDCG


class ArxivClassifier(nn.Module):
    def __init__(self, num_classes: int, embedding_dim: int, hidden_dim: int = 16):
        super().__init__()
        self.abstract_projector = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU()
        )
        self.title_projector = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU()
        )
        self.classifier_head = nn.Sequential(
            nn.Linear(2 * hidden_dim, num_classes),
        )


    def forward(self, x: torch.Tensor) -> torch.Tensor:  # shape of x is (batch_size, 2, embedding_dim)
        abstract_embeddings = self.abstract_projector(x[:, 0, :])
        title_embeddings = self.title_projector(x[:, 1, :])
        combined_embeddings = torch.cat([abstract_embeddings, title_embeddings], dim=1)
        logits = self.classifier_head(combined_embeddings)
        return logits


def train_model(
    model: ArxivClassifier, train_loader: DataLoader, test_loader: DataLoader,
    lr: float = 1e-3, k: int = 3, use_neural_ndcg: bool = False
) -> tuple[list[float], list[float]]:

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    train_losses = []
    test_losses = []
    test_f1_micros = []

    step: int = 0

    while step < MAX_STEPS:
        model.train()

        for embeddings, labels in train_loader:
            embeddings = embeddings.to(DEVICE)
            labels = labels.to(DEVICE)
            
            optimizer.zero_grad()
            logits = model(embeddings)
            loss = criterion(logits, labels)
            if use_neural_ndcg:
                y_pred_probs = torch.sigmoid(logits)
                loss = loss + LAMBDA_NDCG * neuralNDCG(y_pred_probs, labels)

            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())

            if step % EVALUATE_EACH_N_STEPS == 0 or step == MAX_STEPS - 1:
                test_loss, f1_micro = evaluate_model(model, test_loader, k=k, use_neural_ndcg=use_neural_ndcg)
                print(f"Step {step+1}/{MAX_STEPS} | Train Loss: {loss.item():.4f} | Test Loss: {test_loss:.4f} | Test F1 Micro: {f1_micro:.4f}")
                test_losses.append(test_loss)
                test_f1_micros.append(f1_micro)
                
            step += 1

            if step + 1 > MAX_STEPS:
                break

    return train_losses, test_losses, test_f1_micros


def evaluate_model(model: ArxivClassifier, loader: DataLoader, k: int = 3, use_neural_ndcg: bool = False):
    """Computes loss, f1 micro and precision at k for multi-label classification"""
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    
    total_loss = 0
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for embeddings, labels in loader:
            embeddings = embeddings.to(DEVICE)
            labels = labels.to(DEVICE)

            logits = model(embeddings)
            loss = criterion(logits, labels)
            if use_neural_ndcg:
                y_pred_probs = torch.sigmoid(logits)
                loss = loss + LAMBDA_NDCG * neuralNDCG(y_pred_probs, labels)

            total_loss += loss
            
            probs = torch.sigmoid(logits)
            preds = (probs > 0.5).float()
            
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
    
    all_preds = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)
    all_probs = np.vstack(all_probs)
    
    avg_loss = total_loss / len(loader)
    f1_micro = f1_score(all_labels, all_preds, average='micro', zero_division=0)
    
    return avg_loss, f1_micro
