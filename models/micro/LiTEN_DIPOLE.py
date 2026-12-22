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
from models.micro.MBI_blocks.TQA import *
from models.micro.MBI_blocks.utils import *
from models.micro.MBI_blocks.DBI import *


class LiTEN(LiTENBackbone):

    def __init__(self, num_heads=8, num_layers=6, dipole_layers=2, hidden_channels=256, num_rbf=32,
                 cutoff=5.0, dipole_cutoff=10.0, max_neighbors=1000, max_z=100, vec_norm=True, atomic_inter_scale=None,
                 atomic_inter_shift=None):
        super(LiTEN, self).__init__()

        self.num_heads = num_heads
        self.num_layers = num_layers
        self.hidden_channels = hidden_channels
        self.num_rbf = num_rbf
        self.activation = nn.SiLU()
        self.cutoff = cutoff
        self.max_neighbors = max_neighbors
        self.drop_rate = [0.0, 0.0, 0.1, 0.05, 0.05]
        self.atomic_inter_scale = atomic_inter_scale
        self.atomic_inter_shift = atomic_inter_shift

        self.embedding = nn.Embedding(max_z, hidden_channels)
        self.connect = Edge_Connect(cutoff, max_neighbors=max_neighbors, loop=True)
        self.radial_fn = ExpNormalSmearing(cutoff, num_rbf)

        self.dipole_connect = Edge_Connect(dipole_cutoff, max_neighbors=max_neighbors, loop=True)
        self.dipole_fn = ExpNormalSmearing(dipole_cutoff, num_rbf)

        self.Interaction = nn.ModuleList()
        self.dipole_interaction = nn.ModuleList()

        for idx in range(num_layers):
            if vec_norm:
                vecnorm = idx > 0
            else:
                vecnorm = False
            layer = MBI(num_heads=num_heads, hidden_channels=hidden_channels, activation=self.activation,
                        cutoff=cutoff, vecnorm=vecnorm)

            self.Interaction.append(layer)

        for idx in range(dipole_layers):
            if vec_norm:
                vecnorm = idx > 0
            else:
                vecnorm = False
            layer = DBI(num_heads=num_heads, hidden_channels=hidden_channels, activation=self.activation,
                        cutoff=dipole_cutoff, vecnorm=vecnorm)
            self.dipole_interaction.append(layer)

        self.out_norm = nn.LayerNorm(hidden_channels)
        self.dipole_norm = nn.LayerNorm(hidden_channels)

        self.ShiftedSoft = ShiftedSoftplus()

        self.edge_embedding = nn.Linear(num_rbf, hidden_channels)

        self.readout_energy = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            self.activation,
            nn.Linear(hidden_channels // 2, 1),
        )

        self.readout_charge = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            self.activation,
            nn.Linear(hidden_channels // 2, 1),
        )

        self.readout_dipole = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            self.activation,
            nn.Linear(hidden_channels // 2, 1),
        )

        self.reset_parameters()

    def reset_parameters(self):
        self.embedding.reset_parameters()
        self.radial_fn.reset_parameters()
        for layer in self.Interaction:
            layer.reset_parameters()

        self.out_norm.reset_parameters()

    def forward(self, atoms_batch, if_train):

        with torch.no_grad():

            z, pos, batch = atoms_batch.z.long(), atoms_batch.pos, atoms_batch.batch

            node_dipole_scalar, node_dipole_vector = self.encode_atoms(z, pos, batch)
            dipole_index, dipole_dist, dipole_vector = self.dipole_connect(pos, batch)
            dipole_feats = self.edge_embedding(self.dipole_fn(dipole_dist))

        for idx, interaction in enumerate(self.dipole_interaction):
            node_dipole_scalar, node_dipole_vector = interaction(
                dist=dipole_dist,
                node_scalar=node_dipole_scalar,
                node_vector=node_dipole_vector,
                edge_index=dipole_index,
                edge_feats=dipole_feats,
                edge_vector=dipole_vector,
                update_edge=False,
            )

        node_dipole_scalar = self.dipole_norm(node_dipole_scalar)

        node_charge = self.readout_charge(node_dipole_scalar).squeeze(-1)
        node_dipole = self.readout_dipole(node_dipole_vector).squeeze(-1)
        total_dipole = scatter(src=node_dipole, index=batch, dim=0, reduce="sum")  # [n_graphs,3]

        total_charge_excess = scatter(src=node_charge, index=batch, dim=0, reduce="mean")
        node_charge = node_charge - total_charge_excess[batch]

        mu = pos * node_charge.unsqueeze(-1)
        baseline = scatter(src=mu, index=batch, dim=0, reduce="sum")

        total_dipole = total_dipole + baseline

        return node_charge, node_dipole, total_dipole
