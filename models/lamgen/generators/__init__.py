"""Protein-conditioned molecule generators."""
from .single import LaMGen_single
from .dual import LaMGen_dual
from .triple import LaMGen_triple

GENERATORS = {
    "single": LaMGen_single,
    "dual": LaMGen_dual,
    "triple": LaMGen_triple,
}
