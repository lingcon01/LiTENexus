import math
import os
from argparse import Namespace
from collections import defaultdict

from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
from models.backbones.liten import LiTENBackbone
import logging
from torch_geometric.nn import global_mean_pool


from typing import Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.data import Data
from torch_scatter import scatter
from typing import List, Optional, Tuple
from torch_geometric.nn.inits import glorot
import logging


import torch
import torch.nn as nn
from torch_cluster import radius_graph
from torch_geometric.nn import MessagePassing
import math
import numpy as np
import torch.nn.functional as F
from torch_geometric.utils import to_undirected
from typing import Callable, List, Optional, Tuple, Union, Any


def get_mask(attn: torch.Tensor, ratio: float = 0.1):
    """
    Keep attention scores strictly above the specified quantile.

    Args:
        attn (Tensor): Attention scores of shape [N, 1].
        ratio (float): Quantile cutoff. For example, 0.1 selects the 10th percentile.

    Returns:
        Tensor: A boolean mask of shape [N, 1] with True for retained scores.
    """
    threshold = torch.quantile(attn, ratio)  # Compute the cutoff over all scores.
    mask = attn > threshold  # Exclude ties at the cutoff.

    return mask

class RadialEmbeddingBlock(torch.nn.Module):
    def __init__(
            self,
            r_max: float,
            num_bessel: int,
            num_polynomial_cutoff: int,
    ):
        super().__init__()

        self.bessel_fn = BesselBasis(r_max=r_max, num_basis=num_bessel)
        self.cutoff_fn = PolynomialCutoff(r_max=r_max, p=num_polynomial_cutoff)
        self.out_dim = num_bessel

    def forward(
            self,
            edge_lengths: torch.Tensor,  # [n_edges, 1]
    ):
        cutoff = self.cutoff_fn(edge_lengths)  # [n_edges, 1]
        radial = self.bessel_fn(edge_lengths)  # [n_edges, n_basis]
        return radial * cutoff  # [n_edges, n_basis]

class PolynomialCutoff(torch.nn.Module):
    """Polynomial cutoff function that goes from 1 to 0 as x goes from 0 to r_max.
    Equation (8) -- TODO: from where?
    """

    p: torch.Tensor
    r_max: torch.Tensor

    def __init__(self, r_max: float, p=6):
        super().__init__()
        self.register_buffer("p", torch.tensor(p, dtype=torch.int))
        self.register_buffer(
            "r_max", torch.tensor(r_max, dtype=torch.get_default_dtype())
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.calculate_envelope(x, self.r_max, self.p.to(torch.int))

    @staticmethod
    def calculate_envelope(
            x: torch.Tensor, r_max: torch.Tensor, p: torch.Tensor
    ) -> torch.Tensor:
        r_over_r_max = x / r_max
        envelope = (
                1.0
                - ((p + 1.0) * (p + 2.0) / 2.0) * torch.pow(r_over_r_max, p)
                + p * (p + 2.0) * torch.pow(r_over_r_max, p + 1)
                - (p * (p + 1.0) / 2) * torch.pow(r_over_r_max, p + 2)
        )
        return envelope * (x < r_max)

    def __repr__(self):
        return f"{self.__class__.__name__}(p={self.p}, r_max={self.r_max})"


class BesselBasis(torch.nn.Module):
    """
    Equation (7)
    """

    def __init__(self, r_max: float, num_basis=8, trainable=False):
        super().__init__()

        bessel_weights = (
                np.pi
                / r_max
                * torch.linspace(
            start=1.0,
            end=num_basis,
            steps=num_basis,
            dtype=torch.get_default_dtype(),
        )
        )
        if trainable:
            self.bessel_weights = torch.nn.Parameter(bessel_weights)
        else:
            self.register_buffer("bessel_weights", bessel_weights)

        self.register_buffer(
            "r_max", torch.tensor(r_max, dtype=torch.get_default_dtype())
        )
        self.register_buffer(
            "prefactor",
            torch.tensor(np.sqrt(2.0 / r_max), dtype=torch.get_default_dtype()),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [..., 1]
        numerator = torch.sin(self.bessel_weights * x)  # [..., num_basis]
        return self.prefactor * (numerator / x)

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(r_max={self.r_max}, num_basis={len(self.bessel_weights)}, "
            f"trainable={self.bessel_weights.requires_grad})"
        )


class CosineCutoff(nn.Module):

    def __init__(self, cutoff):
        super(CosineCutoff, self).__init__()

        self.cutoff = cutoff

    def forward(self, distances):
        cutoffs = 0.5 * (torch.cos(distances * math.pi / self.cutoff) + 1.0)
        cutoffs = cutoffs * (distances < self.cutoff).float()
        return cutoffs


class VecNorm(nn.Module):
    def __init__(self, hidden_channels, norm_type="norm"):
        super(VecNorm, self).__init__()

        self.hidden_channels = hidden_channels
        self.eps = 1e-6

        self.dist_norm = nn.LayerNorm(hidden_channels)

        if norm_type == "norm":
            self.norm = self.vec_norm
        else:
            self.norm = self.none_norm

        self.reset_parameters()

    def reset_parameters(self):
        self.dist_norm.reset_parameters()

    def none_norm(self, vec):
        return vec

    def vec_norm(self, vec: torch.Tensor, eps: float) -> torch.Tensor:

        dist = torch.norm(vec, dim=1, keepdim=True)

        if (dist == 0).all():
            return torch.zeros_like(vec)

        dist = dist.clamp(min=eps)
        radial = vec / dist

        min_val = torch.min(dist, dim=-1, keepdim=True)[0]
        max_val = torch.max(dist, dim=-1, keepdim=True)[0]
        dist_norm = (dist - min_val) / (max_val - min_val).clamp(min=eps)

        norm_vec = dist_norm * radial

        return norm_vec

    def forward(self, vec):

        vec = self.norm(vec, self.eps)

        return vec


class Edge_Connect(nn.Module):
    def __init__(self, cutoff, max_neighbors=32, loop=True):
        """
        Distance module for computing pairwise distances in molecular graphs.

        Args:
            cutoff (float): Maximum distance threshold for edge connections.
            max_neighbors (int, optional): Maximum number of neighbors per node. Default is 10.
            include_self (bool, optional): Whether to include self-loops. Default is True.
        """
        super(Edge_Connect, self).__init__()
        self.cutoff = cutoff
        self.max_neighbors = max_neighbors
        self.loop = loop

    def forward(self, positions, batch, edge_indices=None, shift=None):
        """
        Computes edge index, edge distances, and edge vectors.

        Args:
            positions (torch.Tensor): Atomic positions of shape (num_atoms, 3).
            batch (torch.Tensor): Batch indices of shape (num_atoms,).
            edge_indices (torch.Tensor, optional): Precomputed edge indices of shape (2, num_edges).

        Returns:
            edge_indices (torch.Tensor): Edge indices of shape (2, num_edges).
            edge_distances (torch.Tensor): Computed Euclidean distances for edges.
            edge_vectors (torch.Tensor): Edge vectors between connected atoms.
        """
        if edge_indices is None:
            edge_indices = radius_graph(positions, r=self.cutoff, loop=self.loop, batch=batch,
                                        max_num_neighbors=self.max_neighbors).to(positions.device)

        row, col = edge_indices[0], edge_indices[1]

        if shift is not None:
            edge_vectors = positions[row] - positions[col] - shift
        else:
            edge_vectors = positions[row] - positions[col]


        # # Compute edge vectors
        # row, col = edge_indices[0], edge_indices[1]
        # edge_vectors = positions[row] - positions[col]

        mask = row != col

        edge_distances = torch.zeros(edge_vectors.size(0), device=positions.device, dtype=positions.dtype)

        vec_masked = edge_vectors[mask]
        squared_sum = torch.sum(vec_masked * vec_masked, dim=-1)
        dist_safe = torch.sqrt(squared_sum + 1e-8)

        edge_distances[mask] = dist_safe

        edge_vectors[mask] = vec_masked / (dist_safe.unsqueeze(1) + 1e-8)


        return edge_indices, edge_distances, edge_vectors


def radius_graph_range(positions, min_radius, max_radius, loop, batch, max_neighbors=100):
    """
    Generates edge indices for pairs of atoms whose distances fall within [min_radius, max_radius).

    Args:
        positions (torch.Tensor): Atomic coordinates of shape (num_atoms, 3).
        min_radius (float): Minimum distance threshold.
        max_radius (float): Maximum distance threshold.
        loop (bool): Whether to include self-loops.
        batch (torch.Tensor): Batch indices of shape (num_atoms,).
        max_neighbors (int, optional): Maximum number of neighbors per atom.

    Returns:
        torch.Tensor: Edge indices of shape (2, num_edges) within the specified distance range.
    """
    # Compute edges within max_radius
    edge_indices_max = radius_graph(positions, r=max_radius, loop=loop,
                                    batch=batch, max_num_neighbors=max_neighbors)

    # Compute edges within min_radius
    edge_indices_min = radius_graph(positions, r=min_radius, loop=False,
                                    batch=batch, max_num_neighbors=max_neighbors)

    # Convert edge indices to sets for filtering
    edge_set_max = set(map(tuple, edge_indices_max.t().tolist()))
    edge_set_min = set(map(tuple, edge_indices_min.t().tolist()))

    # Compute the difference set to get edges in range [min_radius, max_radius)
    edge_set_filtered = edge_set_max - edge_set_min

    # Convert back to tensor
    edge_indices_filtered = torch.tensor(list(edge_set_filtered), dtype=torch.long).t()

    return edge_indices_filtered

def softplus_inverse(x):
    if not isinstance(x, torch.Tensor):
        x = torch.tensor(x)
    return x + torch.log(-torch.expm1(-x))

def cutoff_function(x, cutoff):
    zeros = torch.zeros_like(x)
    x_ = torch.where(x < cutoff, x, zeros)
    return torch.where(x < cutoff, torch.exp(-x_**2/((cutoff-x_)*(cutoff+x_))), zeros)

class ExponentialBernsteinRadialBasisFunctions(nn.Module):
    def __init__(self, num_basis_functions, cutoff, ini_alpha=0.5):
        super(ExponentialBernsteinRadialBasisFunctions, self).__init__()
        self.num_basis_functions = num_basis_functions
        self.ini_alpha = ini_alpha
        # compute values to initialize buffers
        logfactorial = np.zeros((num_basis_functions))
        for i in range(2,num_basis_functions):
            logfactorial[i] = logfactorial[i-1] + np.log(i)
        v = np.arange(0,num_basis_functions)
        n = (num_basis_functions-1)-v
        logbinomial = logfactorial[-1]-logfactorial[v]-logfactorial[n]
        #register buffers and parameters
        self.register_buffer('cutoff', torch.tensor(cutoff, dtype=torch.float32))
        self.register_buffer('logc', torch.tensor(logbinomial, dtype=torch.float32))
        self.register_buffer('n', torch.tensor(n, dtype=torch.float32))
        self.register_buffer('v', torch.tensor(v, dtype=torch.float32))
        self.register_parameter('_alpha', nn.Parameter(torch.tensor(1.0, dtype=torch.float32)))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.constant_(self._alpha,  softplus_inverse(self.ini_alpha))

    def forward(self, r):
        alpha = F.softplus(self._alpha)
        x = - alpha * r
        x = self.logc + self.n * x + self.v * torch.log(- torch.expm1(x) )
        rbf = cutoff_function(r, self.cutoff) * torch.exp(x)
        return rbf


class ExpNormalSmearing(nn.Module):
    def __init__(self, cutoff=5.0, num_rbf=50, trainable=False):
        super(ExpNormalSmearing, self).__init__()
        self.cutoff = cutoff
        self.num_rbf = num_rbf
        self.trainable = trainable

        self.cutoff_fn = CosineCutoff(cutoff)
        self.alpha = 5.0 / cutoff

        means, betas = self._initial_params()
        if trainable:
            self.register_parameter("means", nn.Parameter(means))
            self.register_parameter("betas", nn.Parameter(betas))
        else:
            self.register_buffer("means", means)
            self.register_buffer("betas", betas)

    def _initial_params(self):
        start_value = torch.exp(torch.scalar_tensor(-self.cutoff))
        means = torch.linspace(start_value, 1, self.num_rbf)
        betas = torch.tensor([(2 / self.num_rbf * (1 - start_value)) ** -2] * self.num_rbf)
        return means, betas

    def reset_parameters(self):
        means, betas = self._initial_params()
        self.means.data.copy_(means)
        self.betas.data.copy_(betas)

    def forward(self, dist):
        dist = dist.unsqueeze(-1)
        return self.cutoff_fn(dist) * torch.exp(-self.betas * (torch.exp(self.alpha * (-dist)) - self.means) ** 2)


class ShiftedSoftplus(torch.nn.Module):
    def __init__(self):
        super(ShiftedSoftplus, self).__init__()
        self.shift = torch.log(torch.tensor(2.0)).item()

    def forward(self, x):
        return F.softplus(x) - self.shift

class AtomicScaleShiftBlock(torch.nn.Module):
    def __init__(self, scale, shift, num_elements):
        super().__init__()
        self.register_buffer(
            "scale", torch.ones((1, 4), dtype=torch.float32) * scale
        )
        self.register_buffer(
            "shift", torch.ones((1, 4), dtype=torch.float32) * shift
        )

    def forward(self, x, node_feats):
        a = torch.sum(self.scale * node_feats, dim=-1)
        b = torch.sum(self.shift * node_feats, dim=-1)

        return a * x + b

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(scale={self.scale:.6f}, shift={self.shift:.6f})"
        )


class MBI(nn.Module):
    def __init__(self, num_heads, hidden_channels, activation, cutoff, vecnorm):
        super().__init__()

        self.num_heads = num_heads
        self.hidden_channels = hidden_channels
        self.head_dim = hidden_channels // num_heads
        self.eps = 1e-6

        self.layernorm = nn.LayerNorm(hidden_channels)
        self.vec_norm = vecnorm

        self.act = activation
        self.alpha = torch.nn.Parameter(torch.Tensor(1, self.num_heads, self.head_dim))

        self.cutoff = CosineCutoff(cutoff)

        self.vec_linear = nn.Linear(hidden_channels, hidden_channels * 2, bias=False)
        self.cross_linear = nn.Linear(hidden_channels, hidden_channels, bias=False)
        # self.vs_linear = nn.Linear(hidden_channels * 2, hidden_channels, bias=False)

        self.node_linear = nn.Linear(hidden_channels, hidden_channels)
        self.edge_linear = nn.Linear(hidden_channels, hidden_channels)
        self.part_linear1 = nn.Linear(hidden_channels, hidden_channels * 2)
        self.part_linear2 = nn.Linear(hidden_channels, hidden_channels * 3)

        self.f_linear = nn.Linear(hidden_channels, hidden_channels)

        # self.vecnorm = VecNorm(hidden_channels, norm_type="norm")

        self.reset_parameters()

    def reset_parameters(self):
        self.layernorm.reset_parameters()
        glorot(self.alpha)
        nn.init.xavier_uniform_(self.node_linear.weight)
        self.node_linear.bias.data.zero_()
        nn.init.xavier_uniform_(self.edge_linear.weight)
        self.edge_linear.bias.data.zero_()
        nn.init.xavier_uniform_(self.part_linear1.weight)
        self.part_linear1.bias.data.zero_()
        nn.init.xavier_uniform_(self.part_linear2.weight)
        self.part_linear2.bias.data.zero_()
        nn.init.xavier_uniform_(self.cross_linear.weight)
        nn.init.xavier_uniform_(self.vec_linear.weight)
        nn.init.xavier_uniform_(self.f_linear.weight)
        self.f_linear.bias.data.zero_()

    def edge_update(self, node_vector, edge_index, edge_vector, edge_feats):
        i, j = edge_index[0], edge_index[1]

        node_vector = self.cross_linear(node_vector.to(self.cross_linear.weight.dtype)) #.reshape(-1, self.num_heads, self.head_dim)

        # vec_cross = torch.cross(node_vector[i], node_vector[j], dim=1)
        edge_vector = edge_vector.to(node_vector.dtype) # TODO:
        vec_cross_i = torch.cross(node_vector[i], edge_vector.unsqueeze(-1), dim=1)
        vec_cross_j = torch.cross(node_vector[j], edge_vector.unsqueeze(-1), dim=1)
        sum_phi = torch.sum(vec_cross_i * vec_cross_j, dim=1)

        delta_edge_feats = self.act(self.f_linear(edge_feats)) * sum_phi

        return delta_edge_feats

    def message(self, node_scalar, node_vector, edge_index, dist, edge_vector, edge_feats):
        i, j = edge_index[0], edge_index[1]
        edge_feats = self.act(self.edge_linear(edge_feats)).reshape(-1, self.num_heads, self.head_dim)
        node_scalar = self.node_linear(node_scalar).reshape(-1, self.num_heads, self.head_dim)
        n_nodes = len(node_scalar)
        attn = (node_scalar[i] + node_scalar[j] + edge_feats)
        attn = self.act(attn) * self.alpha
        attn = attn.sum(dim=-1) * self.cutoff(dist).unsqueeze(1)

        node_scalar = node_scalar[j] * edge_feats
        node_scalar = (node_scalar * attn.unsqueeze(2)).view(-1, self.hidden_channels)

        node_sca1, node_sca2 = torch.split(self.act(self.part_linear1(node_scalar.to(self.part_linear1.weight.dtype))), self.hidden_channels, dim=1)
        node_vector = node_vector[j] * node_sca1.unsqueeze(1) + node_sca2.unsqueeze(
            1) * edge_vector.unsqueeze(2)

        node_scalar = scatter(node_scalar, i, dim=0, reduce="sum", dim_size=n_nodes)
        node_vector = scatter(node_vector, i, dim=0, reduce="sum", dim_size=n_nodes)

        return node_scalar, node_vector, attn

    def node_update(self, node_scalar, node_vector):

        node_vector = node_vector.to(self.vec_linear.weight.dtype)
        node_vec1, node_vec2 = torch.split(self.vec_linear(node_vector), self.hidden_channels, dim=-1)
        # vec_tri = torch.einsum('BiK,BiK->BK', node_vec1, node_vec2)
        vec_tri = torch.sum(node_vec1 * node_vec2, dim=1)

        norm_vec = torch.sqrt(torch.sum(node_vec2 ** 2, dim=-2) + 1e-8)
        vec_qua = norm_vec ** 3

        node_scalar = self.part_linear2(node_scalar.to(self.part_linear2.weight.dtype))

        node_sca1, node_sca2, node_sca3 = torch.split(node_scalar, self.hidden_channels, dim=1)

        delta_scalar = (vec_qua + vec_tri) * node_sca1 + node_sca2
        # delta_scalar = vec_tri * node_sca1 + node_sca2
        delta_vector = node_vec1 * node_sca3.unsqueeze(1)

        return delta_scalar, delta_vector

    def forward(self, node_scalar, node_vector, edge_index, dist, edge_feats, edge_vector,
                update_edge: bool = True):

        scalar_out = self.layernorm(node_scalar.to(self.layernorm.weight.dtype))

        if self.vec_norm:
            node_vector = vecnorm(node_vector, self.eps)

        scalar_out, vector_out, attn_out = self.message \
            (scalar_out, node_vector, edge_index, dist, edge_vector, edge_feats)

        if update_edge:
            delta_edge_feats = self.edge_update(node_vector, edge_index, edge_vector, edge_feats)

            edge_feats = edge_feats + delta_edge_feats

        node_scalar = node_scalar + scalar_out
        node_vector = node_vector + vector_out

        delta_scalar, delta_vector = self.node_update(node_scalar, node_vector)

        node_scalar = node_scalar + delta_scalar
        node_vector = node_vector + delta_vector

        return node_scalar, node_vector, edge_feats


@torch.jit.script
def vecnorm(vec: Tensor, eps: float) -> Tensor:
    # dist = torch.norm(vec, dim=1, keepdim=True)
    dist = torch.sqrt(torch.sum(vec ** 2, dim=1) + eps).unsqueeze(1)

    dist = dist.clamp(min=eps)
    radial = vec / dist

    min_val = torch.min(dist, dim=-1, keepdim=True)[0]
    max_val = torch.max(dist, dim=-1, keepdim=True)[0]
    dist_norm = (dist - min_val) / (max_val - min_val).clamp(min=eps)

    norm_vec = dist_norm * radial

    return norm_vec



class LiTEN(LiTENBackbone):
    _clip_mixed_precision = True

    def __init__(self, liten_args,
                 #num_heads=8, num_layers=6, hidden_channels=256, num_rbf=32,
                 #cutoff=5.0, max_neighbors=1000, max_z=100, vec_norm=True, atomic_inter_scale=None,
                 #atomic_inter_shift=None
                 ):
        super(LiTEN, self).__init__()
        num_heads = liten_args.num_heads
        num_layers = liten_args.num_layers
        hidden_channels = liten_args.hidden_channels
        num_rbf = liten_args.num_rbf
        cutoff = liten_args.cutoff
        max_neighbors = liten_args.max_neighbors
        max_z = liten_args.max_z
        vec_norm = liten_args.vec_norm
        # atomic_inter_scale = liten_args.atomic_inter_scale
        # atomic_inter_shift = liten_args.atomic_inter_shift
        self.max_z = max_z


        self.num_heads = num_heads
        self.num_layers = num_layers
        self.hidden_channels = hidden_channels
        self.num_rbf = num_rbf
        self.activation = nn.SiLU()
        self.cutoff = cutoff
        self.max_neighbors = max_neighbors
        self.drop_rate = [0.0, 0.0, 0.1, 0.05, 0.05]
        # self.atomic_inter_scale = atomic_inter_scale
        # self.atomic_inter_shift = atomic_inter_shift

        self.embedding = nn.Embedding(max_z, hidden_channels)
        self.connect = Edge_Connect(cutoff, max_neighbors=max_neighbors, loop=True)
        self.radial_fn = ExpNormalSmearing(cutoff, num_rbf)
        # self.edge_type = nn.Embedding(5, num_rbf)

        self.Interaction = nn.ModuleList()

        for idx in range(num_layers):
            if vec_norm:
                vecnorm = idx > 0
            else:
                vecnorm = False
            layer = MBI(num_heads=num_heads, hidden_channels=hidden_channels, activation=self.activation,
                        cutoff=cutoff, vecnorm=vecnorm)

            self.Interaction.append(layer)

        self.out_norm = nn.LayerNorm(hidden_channels)

        self.ShiftedSoft = ShiftedSoftplus()

        self.edge_embedding = nn.Linear(num_rbf, hidden_channels)

        # self.readout_layer = nn.Sequential(
        #     nn.Linear(hidden_channels * 2, hidden_channels),
        #     self.activation,
        #     # nn.LayerNorm(hidden_channels),
        #     nn.Linear(hidden_channels, hidden_channels // 2),
        #     self.activation,
        #     # nn.LayerNorm(hidden_channels // 2),
        #     nn.Linear(hidden_channels // 2, 1),
        # )


        self.reset_parameters()

    def reset_parameters(self):
        self.embedding.reset_parameters()
        self.radial_fn.reset_parameters()
        for layer in self.Interaction:
            layer.reset_parameters()

        self.out_norm.reset_parameters()

    def forward(self, z, pos, batch):
        return self.encode_atoms(z, pos, batch).scalar
