"""Compatibility imports for the Mol-Craft model backend."""
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from models.molcraft.admet_backend import LiTENBackend, make_conformers, sha256
