import math
import os
from argparse import Namespace
from collections import defaultdict

from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
from models.backbones.liten import LiTENBackbone
import torch.nn.functional as F
import logging
from torch_scatter import scatter_add
from torch_geometric.nn import global_mean_pool
from models.admet.MBI_blocks.TQA import *
from models.admet.MBI_blocks.utils import *

class LiTEN(LiTENBackbone):

    def __init__(self, num_heads=8, num_layers=6, hidden_channels=256, num_rbf=32,
                 cutoff=5.0, max_neighbors=1000, max_z=100, vec_norm=True, num_tasks=None, task_class='reg'):
        super(LiTEN, self).__init__()

        self.num_heads = num_heads
        self.num_layers = num_layers
        self.hidden_channels = hidden_channels
        self.num_rbf = num_rbf
        self.activation = nn.SiLU()
        self.cutoff = cutoff
        self.max_neighbors = max_neighbors
        self.drop_rate = [0.0, 0.0, 0.1, 0.05, 0.05]
        self.task_class = task_class
        self.num_tasks = num_tasks

        self.embedding = nn.Embedding(max_z, hidden_channels)
        # self.embedding = nn.Linear(38, hidden_channels)
        self.charge_embedding = nn.Linear(1, hidden_channels)
        # self.mix_embedding = nn.Linear(hidden_channels * 2, hidden_channels)
        self.connect = Edge_Connect(cutoff, max_neighbors=max_neighbors, loop=True)
        self.radial_fn = ExpNormalSmearing(cutoff, num_rbf)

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

        self.readout_shared = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            self.activation,
            nn.Linear(hidden_channels, hidden_channels),
        )

        self.gates = nn.ModuleList(
            [nn.Sequential(nn.Linear(hidden_channels, hidden_channels), nn.Sigmoid()) for _ in range(self.num_tasks)])

        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_channels, hidden_channels // 2),
                self.activation,
                nn.Linear(hidden_channels // 2, 1)
            ) for _ in range(self.num_tasks)
        ])

        self.reset_parameters()

    def reset_parameters(self):
        self.embedding.reset_parameters()
        self.radial_fn.reset_parameters()
        for layer in self.Interaction:
            layer.reset_parameters()

        self.out_norm.reset_parameters()

    def forward(self, atoms_batch, mean, std):

        z, pos, batch = atoms_batch.z, atoms_batch.pos, atoms_batch.batch

        node_scalar = self.encode_atoms(z, pos, batch).scalar

        if self.task_class == 'reg':
            prop = scatter(src=node_scalar, index=batch, dim=0, reduce="sum", dim_size=batch[-1] + 1)
        else:
            prop = global_mean_pool(node_scalar, batch)

        shared_feat = self.readout_shared(prop)

        out_list = []
        for i, head in enumerate(self.heads):
            task_gate = self.gates[i](shared_feat)
            task_feat = shared_feat * task_gate
            out_list.append(head(task_feat))

        out = torch.cat(out_list, dim=-1)

        if self.task_class == 'reg':
            return out * std.view(1, -1) + mean.view(1, -1)
        else:
            return out
