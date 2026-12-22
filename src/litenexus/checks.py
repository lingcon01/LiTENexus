"""Verify the local resources and runtime used by bundled inference examples."""
import csv
import importlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
FILES = {
    "micro": ["configs/micro/dipole.yml", "checkpoints/micro/LiTEN_DIPOLE.pt", "data/micro/co_biogen_dipole.sdf"],
    "admet": ["configs/admet/tasks.json"],
    "clip": ["checkpoints/clip/checkpoint_avg_31_40.pt", "resources/clip/vocab/dict_mol.txt",
             "resources/clip/vocab/dict_pkt.txt", "data/clip/abl1/mols.lmdb", "data/clip/abl1/pocket.lmdb",
             "data/clip/abl1/P00519.fasta"],
    "molcraft": ["configs/molcraft/PRMT5_gradient_smoke.json", "configs/admet/tasks.json", "resources/molcraft/fragments.csv"],
    "lamgen": ["configs/lamgen/adapter.json", "configs/lamgen/gpt2.json", "resources/lamgen/torsion_voc.csv"],
}
IMPORTS = {
    "micro": ("models.micro.LiTEN_DIPOLE", "yaml", "rdkit.Chem"),
    "admet": ("models.admet.LiTEN_ADMETLAB", "rdkit.Chem", "pandas"),
    "clip": ("litenclip.tasks.test_task", "transformers", "lmdb"),
    "molcraft": ("models.molcraft.admet_backend", "models.admet.LiTEN_ADMETLAB", "rdkit.Chem"),
    "lamgen": ("models.lamgen.generators", "models.lamgen.tokenizer", "rdkit.Chem"),
}


def example_files(task):
    yield from (ROOT / path for path in FILES[task])
    yield ROOT / "scripts" / f"infer_{task}.py"
    if task == "admet":
        for group in json.loads((ROOT / "configs/admet/tasks.json").read_text()):
            yield ROOT / "checkpoints/admet" / (group + ".pt")
    elif task == "molcraft":
        cfg = json.loads((ROOT / FILES[task][0]).read_text())
        directory = Path(os.environ.get("ADMET_CKPT_DIR") or ROOT / "checkpoints/admet")
        groups = {item["task"].split(":")[0] for item in cfg["objectives"]}
        for group in sorted(groups):
            yield directory / (group + ".pt")
    elif task == "clip":
        for name in ("config.json", "model.safetensors", "vocab.txt", "tokenizer_config.json", "special_tokens_map.json"):
            yield ROOT / "checkpoints/clip/esm2_t12_35M_UR50D" / name
    elif task == "lamgen":
        from models.lamgen.generators import GENERATORS

        for mode, generator in GENERATORS.items():
            fields = generator.target_fields
            yield ROOT / f"checkpoints/lamgen/{mode}_target_ckpt"
            pairs = ROOT / f"data/lamgen/{mode}.csv"
            yield pairs
            with pairs.open(newline="") as table:
                for row in csv.DictReader(table):
                    for field in fields:
                        name = row[field].strip().removesuffix("_WT")
                        yield ROOT / f"data/lamgen/embeddings/{name}_WT.npy"


def check(task):
    sys.path.insert(0, str(ROOT))
    if task == "clip":
        sys.path.insert(0, str(ROOT / "models"))
    try:
        assets = set()
        for path in example_files(task):
            if not path.is_file() or not os.access(path, os.R_OK) or path.stat().st_size == 0:
                raise ValueError(f"missing, empty or unreadable file: {path}")
            assets.add(path)
        import torch
        for module in IMPORTS[task]:
            importlib.import_module(module)
        cuda = torch.cuda.is_available()
        if task in ("clip", "molcraft") and not cuda:
            raise RuntimeError("the default example requires CUDA")
        device = torch.cuda.get_device_name(0) if cuda else "CPU"
    except Exception as error:
        print(f"[FAIL] {task}: {error}", file=sys.stderr)
        return 1
    print(f"[OK] {task:<9} {len(assets)} files | torch {torch.__version__} | {device}")
    return 0


if __name__ == "__main__":
    raise SystemExit(check(sys.argv[1]))
