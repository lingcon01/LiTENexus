"""Generate small molecules from precomputed target ESMC embeddings."""
import argparse
import csv
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from transformers import GPT2Config

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.lamgen.generators import GENERATORS
from models.lamgen.tokenizer import ExpressionBertTokenizer


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=tuple(GENERATORS), default="dual",
                        help="number of conditioning targets (default: dual)")
    parser.add_argument("--input-csv", type=Path, help="CSV with target1 for single, target1,target2 for dual, plus target3 for triple")
    parser.add_argument("--embedding-dir", type=Path, default=ROOT / "data/lamgen/embeddings")
    parser.add_argument("--checkpoint", type=Path, help="full checkpoint for the selected mode")
    parser.add_argument("--output", type=Path, required=True, help="destination CSV")
    parser.add_argument("--batch-size", type=positive, default=2, help="samples per target group per round")
    parser.add_argument("--epochs", type=positive, default=1, help="sampling rounds per target group")
    parser.add_argument("--seed", type=int, default=0, help="first round's sampling seed")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()
    if args.input_csv is None:
        args.input_csv = ROOT / f"data/lamgen/{args.mode}.csv"
    if args.checkpoint is None:
        args.checkpoint = ROOT / f"checkpoints/lamgen/{args.mode}_target_ckpt"
    return args


def read_groups(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or not set(fields).issubset(reader.fieldnames):
            raise ValueError(f"{path} requires columns {', '.join(fields)}")
        for column in reader.fieldnames:
            if re.fullmatch(r"target[0-9]+", column) and column not in fields:
                raise ValueError(f"{path}: unexpected {column}, expected only {', '.join(fields)} for this mode")
        rows = []
        for row in reader:
            targets = []
            for field in fields:
                name = (row[field] or "").strip()
                if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name):
                    raise ValueError(f"{path}, line {reader.line_num}: invalid {field} {name!r}")
                targets.append(name if name.endswith("_WT") else name + "_WT")
            refs = [row.get(f"smiles{i}", "") for i in range(1, len(fields) + 1)]
            rows.append((targets, refs))
    if not rows:
        raise ValueError(f"{path} contains no target groups")
    return rows


def load_model(mode, checkpoint, device):
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing {mode} checkpoint: {checkpoint}")
    config_dir = ROOT / "configs/lamgen"
    adapter = GPT2Config.from_json_file(str(config_dir / "adapter.json"))
    decoder = GPT2Config.from_json_file(str(config_dir / "gpt2.json"))
    model = GENERATORS[mode](decoder, adapter)
    stored = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = {key.removeprefix("module."): tensor for key, tensor in stored.items()}
    # Older Transformers serialized attention masks that 4.48 builds as buffers.
    persistent = model.state_dict().keys()
    for name, buffer in model.named_buffers():
        if name in state and name not in persistent and name.endswith((".bias", ".masked_bias")):
            if buffer.shape != state[name].shape or not torch.equal(buffer, state[name].to(buffer.dtype)):
                raise ValueError(f"Incompatible attention mask in {checkpoint}: {name}")
            del state[name]
    model.load_state_dict(state, strict=True)
    return model.eval().to(device)


def protein_batch(directory, targets, batch_size, device, max_positions):
    arrays = []
    for target in targets:
        path = directory / f"{target}.npy"
        arr = np.load(path, allow_pickle=False)
        if (arr.ndim != 2 or not arr.shape[0] or arr.shape[1] != 2560
                or arr.dtype.kind != "f" or not np.isfinite(arr).all()):
            raise ValueError(f"{path}: expected a finite float array of shape [L, 2560], got {arr.shape}, {arr.dtype}")
        arrays.append(arr)
    length = max(arr.shape[0] for arr in arrays)
    if length + 3 > max_positions:
        raise ValueError(f"{targets}: embedding length {length} exceeds the attention context")
    return [torch.tensor(np.pad(arr, ((0, length - arr.shape[0]), (0, 0))),
                         dtype=torch.float32, device=device).repeat(batch_size, 1, 1) for arr in arrays]


@torch.inference_mode()
def sample(model, tokenizer, proteins, seed, max_positions):
    device = proteins[0].device
    torch.manual_seed(seed)
    prompt = tokenizer.encode("<|beginoftext|> <|mask:0|> <|mask:0|>", add_special_tokens=False)
    eos = tokenizer.convert_tokens_to_ids("<|endofmask|>")
    tokens = torch.tensor(prompt, device=device).repeat(proteins[0].size(0), 1)
    finished = torch.zeros(tokens.size(0), device=device, dtype=torch.bool)
    for _ in range(195):
        if proteins[0].size(1) + tokens.size(1) > max_positions:
            raise ValueError(f"ESMC embedding and generated sequence exceed the {max_positions}-token attention window")
        probs = model(tokens, *proteins).logits[:, -1].softmax(dim=-1)
        token = torch.multinomial(probs, 1)
        tokens = torch.cat((tokens, token), dim=1)
        finished |= token[:, 0] == eos
        if finished.all():
            break
    for sequence in tokens[:, len(prompt):].tolist():
        ended = eos in sequence
        if ended:
            sequence = sequence[:sequence.index(eos)]
        words = tokenizer.convert_ids_to_tokens(sequence)
        boundary = words.index("GEO") if "GEO" in words else len(words)
        smiles = "".join(words[:boundary])
        valid = bool(smiles and Chem.MolFromSmiles(smiles) is not None)
        yield smiles, " ".join(words[boundary + 1:]), " ".join(words), ended, valid


def main():
    args = arguments()
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    fields = GENERATORS[args.mode].target_fields
    target_count = len(fields)
    groups = read_groups(args.input_csv, fields)
    model = load_model(args.mode, args.checkpoint, device)
    tokenizer = ExpressionBertTokenizer(str(ROOT / "resources/lamgen/torsion_voc.csv"))
    max_positions = model.CrossSelfAttention.bias.size(-1)
    headers = ["smiles", *fields, *(f"smiles{i}" for i in range(1, target_count + 1)),
               "seed", "sample", "torsions", "raw_tokens", "ended", "valid_smiles"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(mode="w", newline="", encoding="utf-8",
                                      dir=args.output.parent, delete=False)
    count = valid_count = 0
    try:
        with tmp:
            writer = csv.writer(tmp)
            writer.writerow(headers)
            for targets, refs in groups:
                print(f"Generating on {device} for {', '.join(targets)}", flush=True)
                proteins = protein_batch(args.embedding_dir, targets, args.batch_size, device, max_positions)
                for seed in range(args.seed, args.seed + args.epochs):
                    for idx, row in enumerate(sample(model, tokenizer, proteins, seed, max_positions), 1):
                        smiles, torsions, raw, ended, valid = row
                        writer.writerow([smiles, *targets, *refs, seed, idx, torsions, raw, ended, valid])
                        count += 1
                        valid_count += valid
        os.replace(tmp.name, args.output)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    print(f"Saved {count} samples ({valid_count} parseable SMILES) to {args.output}")


if __name__ == "__main__":
    main()
