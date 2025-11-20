# Base model: google/gemma-3-270m
# Projector (linear layer) from the hidden layer to a 2-dimensional space (positive and negative classes)
# input shape: (batch_size, 640) -> output shape: (batch_size, 2)

import torch.nn as nn

from config import cfg


class SpamClassifier(nn.Module):
    def __init__(self):
        super(SpamClassifier, self).__init__()
        self.projector = nn.Linear(cfg.hidden_size, cfg.num_classes)

    def forward(self, x):  # the input is expected to be already fed through the base model (gemma-3-270m)
        logits = self.projector(x)
        return logits
