import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(self, layer: nn.Module, layer_norm: nn.Module, dropout: float = 0.1, ):
        super().__init__()
        self.layer = layer
        self.dropout_module = nn.Dropout(
            dropout,
        )
        self.layer_norm = layer_norm

    def forward(self, x, *args, **kwargs):
        # x is the mol embedding, already normalize
        residual = x
        x = self.layer_norm(x)
        outputs = self.layer(x, *args, **kwargs)

        x = outputs
        x = self.dropout_module(x)
        x = residual + x
        return x


class FeedForwardNetwork(nn.Module):
    def __init__(
            self,
            embedding_dim: int,
            ffn_embedding_dim: int,
            activation_dropout: float = 0.1,
            max_tokens_per_msa: int = 2 ** 14,
    ):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.ffn_embedding_dim = ffn_embedding_dim
        self.max_tokens_per_msa = max_tokens_per_msa
        self.activation_fn = nn.GELU()
        self.activation_dropout_module = nn.Dropout(
            activation_dropout,
        )
        self.fc1 = nn.Linear(embedding_dim, ffn_embedding_dim)
        self.fc2 = nn.Linear(ffn_embedding_dim, embedding_dim)

    def forward(self, x):
        x = self.activation_fn(self.fc1(x))
        x = self.activation_dropout_module(x)
        x = self.fc2(x)
        return x
