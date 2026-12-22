"""Extract the inference tensors from the original, trusted LiTEN-Micro checkpoint."""
import argparse
from pathlib import Path
import pickle
import types

import torch


class Config(dict):
    """Plain mapping for the archived EasyDict training metadata."""


class TrainingUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ("easydict", "EasyDict"):
            return Config
        return super().find_class(module, name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    compat = types.ModuleType("training_pickle")
    compat.Unpickler = TrainingUnpickler
    compat.load = pickle.load
    with args.destination.open("xb") as handle:
        checkpoint = torch.load(args.source, map_location="cpu", pickle_module=compat)
        weights = checkpoint["model"]
        torch.save(weights, handle)
    restored = torch.load(args.destination, map_location="cpu", weights_only=True)
    if restored.keys() != weights.keys() or any(not torch.equal(restored[k], v) for k, v in weights.items()):
        raise ValueError("Exported tensors differ from the original")
    print(f"Verified {len(weights)} state entries")


if __name__ == "__main__":
    main()
