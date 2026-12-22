"""Molecular encoder interface shared by the LiTEN task models."""
from typing import NamedTuple

import torch
from torch import Tensor, nn


class AtomFeatures(NamedTuple):
    scalar: Tensor  # [atoms, hidden_channels]
    vector: Tensor  # [atoms, 3, hidden_channels]


class LiTENBackbone(nn.Module):
    """Run the task model's registered LiTEN layers without changing parameter names."""

    # LiTENCLIP trained with BF16 atom embeddings and explicit linear-layer casts.
    _clip_mixed_precision = False

    def encode_atoms(self, z: Tensor, pos: Tensor, batch: Tensor) -> AtomFeatures:
        """Encode atomic numbers and Cartesian coordinates grouped by molecule."""
        scalar = self.embedding(z)
        edge_index, distances, directions = self.connect(pos, batch)
        radial = self.radial_fn(distances)

        vector_dtype = None
        if self._clip_mixed_precision:
            scalar = scalar.to(torch.bfloat16)
            radial = radial.to(self.edge_embedding.weight.dtype)
            vector_dtype = pos.dtype
        vector = torch.zeros((scalar.size(0), 3, scalar.size(1)),
                             device=scalar.device, dtype=vector_dtype)
        edges = self.edge_embedding(radial)

        last = len(self.Interaction) - 1
        for i, layer in enumerate(self.Interaction):
            scalar, vector, edges = layer(
                dist=distances, node_scalar=scalar, node_vector=vector,
                edge_index=edge_index, edge_feats=edges, edge_vector=directions,
                update_edge=i < last,
            )

        if self._clip_mixed_precision:
            scalar = scalar.to(self.out_norm.weight.dtype)
        return AtomFeatures(self.out_norm(scalar), vector)
