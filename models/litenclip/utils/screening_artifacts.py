"""Persist screening metrics and the exact embeddings used for scoring."""

import csv
import json
from pathlib import Path

import numpy as np


RATIOS = ("0.005", "0.01", "0.02", "0.05")


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
    temporary.replace(path)


def save_screening_artifacts(
    args, dataset, target, mol_reps, pocket_reps, prot_reps, labels, scores,
    mol_names, pocket_names, sequence, uniprot, metrics,
):
    """Rows retain inference order, including duplicates in the source LMDB."""
    out = Path(args.results_path) / dataset / target
    out.mkdir(parents=True, exist_ok=True)
    if not (len(mol_reps) == len(labels) == len(scores) == len(mol_names)):
        raise RuntimeError(f"Molecule/label/score row mismatch for {dataset}/{target}")
    if len(pocket_reps) != len(pocket_names) or len(prot_reps) != 1:
        raise RuntimeError(f"Pocket/protein row mismatch for {dataset}/{target}")
    arrays = {
        "saved_mols_embed.npy": mol_reps,
        "saved_pocket_embed.npy": pocket_reps,
        "saved_prot_embed.npy": prot_reps,
        "saved_labels.npy": labels,
        "saved_preds.npy": scores,
    }
    for name, array in arrays.items():
        if not np.isfinite(array).all():
            raise RuntimeError(f"Non-finite values in {dataset}/{target}/{name}")
        np.save(out / name, array, allow_pickle=False)
    write_json(out / "saved_mol_names.json", [str(name) for name in mol_names])
    write_json(out / "saved_pocket_names.json", [str(name) for name in pocket_names])
    write_json(out / "saved_prot_names.json", [{"uniprot": uniprot, "sequence": sequence}])

    auc, bedroc, ef, re = metrics
    record = {
        "dataset": dataset,
        "target": target,
        "uniprot": uniprot,
        "n_molecules": len(labels),
        "n_active": int(np.count_nonzero(labels == 1)),
        "n_inactive": int(np.count_nonzero(labels == 0)),
        "AUROC": float(auc),
        "BEDROC": float(bedroc),
        "BEDROC_alpha": 80.5,
        "EF": {key: float(np.asarray(ef[key]).item()) for key in RATIOS},
        "RE": {key: float(np.asarray(re[key]).item()) for key in RATIOS},
        "checkpoint": str(Path(args.path).resolve()),
        "score_mode": "full_dot",
        "alpha_poc": float(args.alpha_poc),
        "alpha_prot": float(args.alpha_prot),
        "max_pocket_atoms": args.max_pocket_atoms,
        "add_mol_h": bool(args.add_mol_h),
        "use_explicit_h_mols": bool(args.use_explicit_h_mols),
        "embedding_space": "Lorentz spatial components returned by exp_map0, without an explicit time component",
        "includes_lorentz_time_component": False,
        "embedding_shapes": {name: list(value.shape) for name, value in arrays.items()},
        "row_order": "Molecule embeddings, SMILES, labels and predictions share the same row index; pocket and protein names index their respective embeddings.",
    }
    write_json(out / "metrics.json", record)
    update_screening_summary(args, dataset)


def update_screening_summary(args, dataset):
    folder = Path(args.results_path) / dataset
    subdir = "DUD-E" if dataset == "DUDE" else "lit_pcba"
    expected = sorted(p.name for p in (Path(args.data) / subdir).iterdir() if p.is_dir())
    records = []
    for target in expected:
        path = folder / target / "metrics.json"
        if path.is_file():
            with path.open() as handle:
                records.append(json.load(handle))
    rows = []
    for record in records:
        row = {key: record[key] for key in (
            "dataset", "target", "uniprot", "n_molecules", "n_active", "n_inactive", "AUROC", "BEDROC"
        )}
        for metric in ("EF", "RE"):
            for ratio in RATIOS:
                row[f"{metric}_{ratio}"] = record[metric][ratio]
        rows.append(row)
    if not rows:
        return
    temporary = folder / "metrics.csv.tmp"
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(folder / "metrics.csv")
    metric_keys = ["AUROC", "BEDROC"] + [f"{m}_{r}" for m in ("EF", "RE") for r in RATIOS]
    completed = {r["target"] for r in records}
    write_json(folder / "summary.json", {
        "dataset": dataset,
        "expected_targets": len(expected),
        "completed_targets": len(records),
        "complete": len(records) == len(expected),
        "missing_targets": sorted(set(expected) - completed),
        "aggregation": "unweighted macro mean over completed targets",
        "BEDROC_alpha": 80.5,
        "macro_mean": {key: float(np.mean([row[key] for row in rows])) for key in metric_keys},
    })
