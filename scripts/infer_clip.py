"""Rank ligands against a pocket ensemble and one protein sequence using LiTENCLIP."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
CHECKPOINT_DIR = ROOT / "checkpoints/clip"
EXAMPLE = ROOT / "data/clip/abl1"
sys.path.insert(0, str(MODEL_DIR))

def load_model(checkpoint, encoder, pocket_limit, data):
    from litenclip.tasks.test_task import ContrasRankTest
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = state["args"]
    cfg.task = "test_task"
    cfg.data = str(data)
    cfg.finetune_mol_model = cfg.finetune_pocket_model = None
    cfg.protein_model_name = str(encoder)
    cfg.protein_local_files_only = "true"
    cfg.add_mol_h = cfg.use_explicit_h_mols = False
    cfg.fp16 = cfg.bf16 = False
    cfg.max_pocket_atoms = pocket_limit
    cfg.distributed_world_size = 1
    cfg.device_id = 0
    task = ContrasRankTest.setup_task(cfg)
    model = task.build_model(cfg)
    model.load_state_dict(state["model"], strict=True)
    print(f"Loaded {len(state['model'])} checkpoint entries (strict=True)")
    return task, model.cuda().eval()

def batches(dataset, size):
    return torch.utils.data.DataLoader(dataset, batch_size=size, shuffle=False,
                                       collate_fn=dataset.collater, num_workers=0)

def read_fasta(path):
    lines = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if not lines or not lines[0].startswith(">") or any(line.startswith(">") for line in lines[1:]):
        raise ValueError("Supply one FASTA record")
    sequence = "".join(lines[1:]).upper()
    if not sequence or not sequence.isalpha() or not sequence.isascii():
        raise ValueError("Empty or invalid protein sequence")
    return sequence

@torch.inference_mode()
def rank(args):
    from unicore.utils import move_to_cuda
    sequence = read_fasta(args.fasta)
    task, model = load_model(args.checkpoint, args.encoder, args.max_pocket_atoms, args.mols.parent)
    ligands = task.load_mols_dataset(str(args.mols), "atoms", "coordinates")
    pockets = task.load_pockets_dataset(str(args.pocket))
    if not len(ligands) or not len(pockets):
        raise ValueError("Both ligand and pocket LMDBs must contain records")
    # Report the window used by the original LiTENCLIP2.0 protein_forward.
    window = model.tokenizer(sequence, truncation=True, max_length=512,
                             return_special_tokens_mask=True)
    used = window["special_tokens_mask"].count(0)
    print(f"Protein input: {len(sequence)} residues; encoded sequence tokens: {used}; "
          f"token limit including special tokens: 512 (LiTENCLIP2.0)")
    prot = model.protein_forward(protein_sequences=sequence)
    pocket_vectors = [model.pocket_forward(**move_to_cuda(b["net_input"]))
                      for b in batches(pockets, 1)]
    pocket_vectors = torch.cat(pocket_vectors)
    frames = []
    for batch in batches(ligands, args.batch_size):
        emb = model.mol_forward(**move_to_cuda(batch["net_input"]))
        poc_scores = (pocket_vectors @ emb.T).amax(dim=0)
        prot_scores = (prot @ emb.T).amax(dim=0)
        frames.append(pd.DataFrame({"smiles": list(batch["smi_name"]),
                                    "pocket_score": poc_scores.cpu().numpy(),
                                    "protein_score": prot_scores.cpu().numpy()}))
    table = pd.concat(frames, ignore_index=True)
    table.index.name = "input_index"
    table["score"] = args.alpha_poc * table.pocket_score + args.alpha_prot * table.protein_score
    if not np.isfinite(table[["pocket_score","protein_score","score"]].to_numpy()).all():
        raise ValueError("Nonfinite LiTENCLIP prediction")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.sort_values("score", ascending=False, kind="stable").to_csv(args.output)
    print(f"Ranked {len(table)} ligands against {len(pockets)} pocket(s): {args.output}")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mols", type=Path, default=EXAMPLE / "mols.lmdb")
    parser.add_argument("--pocket", type=Path, default=EXAMPLE / "pocket.lmdb")
    parser.add_argument("--fasta", type=Path, default=EXAMPLE / "P00519.fasta")
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_DIR / "checkpoint_avg_31_40.pt")
    parser.add_argument("--encoder", type=Path, default=CHECKPOINT_DIR / "esm2_t12_35M_UR50D")
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--max-pocket-atoms", type=int, default=511)
    parser.add_argument("--alpha-poc", type=float, default=1.0)
    parser.add_argument("--alpha-prot", type=float, default=1.0)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/clip/ranking.csv")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("LiTENCLIP requires a CUDA device")
    rank(args)

if __name__ == "__main__":
    main()
