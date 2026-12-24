from .simformer import SIMformer
import torch
from torch import nn


class DualSIMformer(nn.Module):
    def __init__(self, grid_num, grid_embedding_size, hidden_dim, dimfeedforward=256, n_heads=16, num_layers=1, pos_encoding="learnable"):
        super().__init__()
        self.embs = nn.Embedding(num_embeddings=grid_num, embedding_dim=grid_embedding_size)

        self.simformer1 = SIMformer(
            feat_dim=2,  # input dim
            hidden_dim=hidden_dim,  # Linearly map 2D trajectories to args.hidden_dim, the Transformer input and trajectory embedding dimension
            num_layers=num_layers,  # Number of Transformer encoder blocks
            n_heads=n_heads,
            dimfeedforward=2 * hidden_dim,  # Hidden size of the Transformer feedforward network
            pos_encoding=pos_encoding,
        )  # "learnable" or "fixed"

        self.simformer2 = SIMformer(
            feat_dim=grid_embedding_size,  # input dim
            hidden_dim=hidden_dim,  # Linearly map 2D trajectories to args.hidden_dim, the Transformer input and trajectory embedding dimension
            num_layers=num_layers,  # Number of Transformer encoder blocks
            n_heads=n_heads,
            dimfeedforward=2 * hidden_dim,  # Hidden size of the Transformer feedforward network
            pos_encoding=pos_encoding,
        )  # "learnable" or "fixed"

        self.linear = nn.Linear(2 * hidden_dim, hidden_dim)

    def forward(self, x, weights, linear_idx, padding_masks):

        x = self.simformer1(x, padding_masks)
        neighbor_embeddings = self.embs(linear_idx.long())  # b, l, embedding size
        grid_embeddings = (neighbor_embeddings * weights.unsqueeze(-1)).sum(dim=-2)
        grid_x = self.simformer2(grid_embeddings, padding_masks)

        final_x = torch.concat((x, grid_x), dim=-1)

        return self.linear(final_x)
