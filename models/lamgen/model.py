"""Compatibility imports for the LaMGen model classes."""
from .generators import LaMGen_single, LaMGen_dual, LaMGen_triple
from .layers.attention import CrossSelfAttention, CustomCrossAttention
from .layers.feed_forward import FeedForwardNetwork, ResidualBlock
