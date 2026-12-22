#!/usr/bin/env python3
"""Generate with explicit core constraints and real LiTEN gradient guidance, or rerank saved predictions."""
from __future__ import annotations
import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / "tools/molcraft"
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(ROOT))
import chemistry_ops as chem
from design_core import read_config, fragment_library, generate, rank_candidates, canonical


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, obj):
    path = Path(path)
    text = json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def claim_output(path, signature, resume=False):
    path = Path(path)
    manifest = path / "run_manifest.json"
    if path.exists() and any(path.iterdir()):
        if not resume or not manifest.exists():
            raise ValueError("Output is not empty; choose a new output directory or --resume with unchanged inputs.")
        if json.loads(manifest.read_text(encoding="utf-8"))["signature"] != signature:
            raise ValueError("Inputs/configuration/source code changed; refusing to reuse this output directory.")
    path.mkdir(parents=True, exist_ok=True)
    write_json(manifest, {"signature": signature, "status": "started"})
    return path


def read_scores(path):
    return pd.read_csv(path, encoding="utf-8-sig")


def add_activity(scores, path, cfg):
    if path is None:
        return scores
    activity = pd.read_csv(path)
    if not {"uid", "smiles"} <= set(activity) or not activity.uid.is_unique:
        raise ValueError("Activity CSV needs unique uid and smiles.")
    if not activity.uid.eq(activity.smiles.map(chem.stable_uid)).all():
        raise ValueError("Activity UID/SMILES mismatch.")
    cols = [c["column"] for c in cfg["activity_constraints"]]
    if not cols:
        raise ValueError("Set explicit activity_constraints to use an activity CSV.")
    if not set(cols) <= set(activity) or set(cols) & set(scores):
        raise ValueError("Activity columns are missing or conflict with existing score columns.")
    return scores.merge(activity[["uid"]+cols], on="uid", how="left", validate="one_to_one")


def save_rankings(cfg, candidates, scores, output, mode):
    diagnostics, ranked, selected = rank_candidates(cfg, candidates, scores)
    diagnostics.to_csv(output/"all_candidate_diagnostics.csv", index=False)
    ranked.to_csv(output/"ranked_eligible.csv", index=False)
    selected.to_csv(output/"shortlist.csv", index=False)
    reasons = Counter(reason for value in diagnostics.rejection_reasons for reason in value.split(";") if reason)
    tasks = [t["task"] for t in cfg["objectives"]]
    finite = np.isfinite(diagnostics[tasks].to_numpy(dtype=float)).all(axis=1)
    lead = scores.loc[scores.smiles.eq(canonical(cfg["lead_smiles"]))].iloc[0]
    feasibility_warnings = []
    for term in cfg["objectives"]:
        if term["task"].split(":")[0].endswith("_cla"):
            value = float(lead[term["task"]])
            maximum = 1-value if term["direction"] == "up" else value
            if term["min_delta"] > maximum:
                feasibility_warnings.append(f"{term['task']}: requested min_delta={term['min_delta']} exceeds the maximum possible probability improvement {maximum}; no candidate can pass this objective.")
    summary = {"mode": mode, "candidate_count": len(diagnostics), "finite_complete_predictions": int(finite.sum()),
               "eligible_count": len(ranked), "shortlist_count": len(selected), "rejections": dict(reasons),
               "activity_constraints_supplied": bool(cfg["activity_constraints"]),
               "activity_status": "provided-score constraints checked" if cfg["activity_constraints"] else "NOT VERIFIED: no activity score was supplied",
               "objective_feasibility_warnings": feasibility_warnings,
               "interpretation": "Predicted improvements meeting configured thresholds; not experimentally validated designs.",
               "decision_threshold_note": "min_delta/scale and structural bounds are design policy settings, not calibrated uncertainty estimates."}
    write_json(output/"summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["design", "rerank"])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fragments", type=Path, default=PROJECT/"resources/molcraft/fragments.csv")
    parser.add_argument("--legacy-root", type=Path, default=PROJECT)
    parser.add_argument("--ckpt-dir", type=Path, default=Path(os.environ["ADMET_CKPT_DIR"]) if os.environ.get("ADMET_CKPT_DIR") else PROJECT/"checkpoints/admet")
    parser.add_argument("--saliency-json", type=Path)
    parser.add_argument("--scores-csv", type=Path)
    parser.add_argument("--candidates-csv", type=Path)
    parser.add_argument("--activity-csv", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    cfg = read_config(args.config)
    RDLogger.DisableLog("rdApp.*")
    if args.mode == "rerank" and (not args.candidates_csv or not args.scores_csv or args.generate_only):
        parser.error("rerank needs --candidates-csv and --scores-csv and does not generate molecules.")
    if args.mode == "design" and args.candidates_csv:
        parser.error("Use rerank to evaluate supplied candidates.")
    need_backend = args.mode == "design" and ((cfg["guidance"] == "gradient" and not args.saliency_json) or (not args.generate_only and not args.scores_csv))
    if need_backend and args.ckpt_dir is None:
        parser.error("Set ADMET_CKPT_DIR or --ckpt-dir to load the ADMET weights for gradient guidance and scoring.")
    sources = {str(p.resolve()): file_hash(p) for p in [args.config, args.fragments if args.mode == "design" else None,
               args.saliency_json, args.scores_csv, args.candidates_csv, args.activity_csv] if p is not None}
    code = {p.name: file_hash(p) for p in [*sorted(ROOT.glob("*.py")), Path(__file__)]}
    backend_path = PROJECT / "models/molcraft/admet_backend.py"
    code[str(backend_path.relative_to(PROJECT))] = file_hash(backend_path)
    ckpts = {}
    legacy_code = {}
    if need_backend:
        for task in {t["task"].split(":")[0] for t in cfg["objectives"]}:
            path = args.ckpt_dir / (task+".pt")
            if not path.is_file():
                raise FileNotFoundError(f"Missing LiTEN-ADMET checkpoint: {path}")
            ckpts[str(path.resolve())] = file_hash(path)
        runtime_files = [args.legacy_root/"tools/molcraft/inverse_optimize_admet.py",
                         args.legacy_root/"scripts/infer_admet.py", args.legacy_root/"configs/admet/tasks.json"]
        runtime_files.append(args.legacy_root/"models/backbone.py")
        for package in ("admet", "backbones", "geometry"):
            runtime_files += sorted((args.legacy_root / "models" / package).rglob("*.py"))
        legacy_code = {str(p.resolve()): file_hash(p) for p in runtime_files}
    signature = {"mode": args.mode, "config": cfg, "input_sha256": sources, "code_sha256": code,
                 "checkpoint_sha256": ckpts, "generate_only": args.generate_only,
                 "legacy_runtime_sha256": legacy_code,
                 "legacy_root": str(args.legacy_root.resolve())}
    output = claim_output(args.output, signature, args.resume)
    write_json(output/"resolved_config.json", cfg)
    backend = None
    if need_backend:
        from models.molcraft.admet_backend import LiTENBackend
        backend = LiTENBackend(args.legacy_root, args.ckpt_dir, cfg, output, args.device, args.workers, args.batch_size)
    if args.mode == "design":
        if args.resume and (output/"generated.csv").exists():
            candidates = pd.read_csv(output/"generated.csv")
        else:
            saliency = json.loads(args.saliency_json.read_text(encoding="utf-8")) if args.saliency_json else None
            if cfg["guidance"] == "gradient" and saliency is None:
                saliency = backend.saliency()
            if saliency is not None:
                write_json(output/"atom_saliency.json", saliency)
            library = fragment_library(args.fragments, cfg)
            library.to_csv(output/"used_fragments.csv", index=False)
            candidates, plans, generation_info = generate(cfg, library, saliency)
            candidates.to_csv(output/"generated.csv", index=False)
            write_json(output/"site_search.json", plans)
            write_json(output/"generation_summary.json", generation_info)
        if args.generate_only:
            write_json(output/"summary.json", {"mode": "generation_only", "guidance": cfg["guidance"], "candidates": len(candidates), "admet_scored": False})
            write_json(output/"run_manifest.json", {"signature": signature, "status": "completed"})
            print(f"Generation complete: {output}; candidates={len(candidates)}", flush=True)
            return
        parent = canonical(cfg["lead_smiles"])
        expected = pd.concat([pd.DataFrame([{"uid": chem.stable_uid(parent), "smiles": parent}]), candidates[["uid", "smiles"]]], ignore_index=True).drop_duplicates("uid")
        scores = read_scores(args.scores_csv) if args.scores_csv else backend.predict(expected)
        if args.scores_csv:
            missing = set(expected.uid) - set(scores.uid)
            if missing:
                raise ValueError(f"Cached scores lack {len(missing)} generated/lead molecules. Use checkpoints for fresh scoring; rerank is a separate mode.")
    else:
        candidates, scores = read_scores(args.candidates_csv), read_scores(args.scores_csv)
        if cfg["protected_atom_indices_1based"]:
            raise ValueError("Saved-pool reranking cannot prove parent-atom provenance. Supply required_core_smarts or use design mode.")
    scores = add_activity(scores, args.activity_csv, cfg)
    summary = save_rankings(cfg, candidates, scores, output, "fresh_design" if args.mode == "design" else "saved_pool_reranking_only")
    write_json(output/"run_manifest.json", {"signature": signature, "status": "completed"})
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
