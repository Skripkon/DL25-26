from dataclasses import dataclass


@dataclass
class Config:
    device: str = "mps"
    hidden_size: int = 640
    num_classes: int = 2
    n_epochs: int = 50
    learning_rate: float = 1e-4
    batch_size: int = 128
    evaluate_each_epoch: bool = True
    data_dir: str = "data"
    labels_file: str = "labels.pt"
    embeddings_file: str = "embeddings.pt"
    n_layers: int = 18

cfg = Config()
