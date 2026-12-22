import torch
import torch.nn as nn
from torch_cluster import radius_graph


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

        # Compute edge distances
        mask = row != col  # Exclude self-loops from distance calculation
        edge_distances = torch.zeros(edge_vectors.size(0), device=positions.device)
        edge_distances[mask] = torch.norm(edge_vectors[mask], dim=-1)

        edge_vectors[mask] = edge_vectors[mask] / edge_distances[mask].unsqueeze(1)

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
