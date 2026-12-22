"""Lazy adapter to the existing LiTEN-ADMET models; strict checkpoint loading."""
from __future__ import annotations
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib
import json
import multiprocessing
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def make_conformers(item):
    uid, smiles, folder, number, keep, timeout = item
    path = Path(folder) / (uid + ".sdf")
    if path.exists():
        good = [m for m in Chem.SDMolSupplier(str(path), removeHs=False) if m is not None]
        if good:
            return {"uid": uid, "status": "cached", "conformers": len(good)}
    try:
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        params.numThreads = 1
        params.timeout = int(timeout)
        ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=number, params=params))
        if not ids:
            return {"uid": uid, "status": "embedding_failed", "conformers": 0}
        if not AllChem.MMFFHasAllMoleculeParams(mol):
            return {"uid": uid, "status": "missing_mmff_parameters", "conformers": 0}
        optimization = AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=500)
        energies = sorted((float(energy), cid) for cid, (status, energy) in zip(ids, optimization)
                          if status == 0 and np.isfinite(energy))
        if not energies:
            return {"uid": uid, "status": "mmff_not_converged", "conformers": 0}
        temp = path.with_suffix(".tmp.sdf")
        writer = Chem.SDWriter(str(temp))
        for energy, cid in energies[:keep]:
            selected = Chem.Mol(mol)
            selected.RemoveAllConformers()
            selected.AddConformer(mol.GetConformer(cid), assignId=True)
            selected.SetProp("uid", uid)
            selected.SetProp("smiles", smiles)
            selected.SetDoubleProp("mmff_energy", energy)
            writer.write(selected)
        writer.close()
        temp.replace(path)
        return {"uid": uid, "status": "ok", "conformers": min(keep, len(energies))}
    except Exception as exc:
        return {"uid": uid, "status": "conformer_error:"+type(exc).__name__, "conformers": 0}


class LiTENBackend:
    def __init__(self, legacy_root, checkpoint_dir, config, output, device="cuda:0", workers=4, batch_size=16):
        self.root, self.ckpt, self.output = map(Path, (legacy_root, checkpoint_dir, output))
        self.config = config
        self.config_path = self.root / "configs/admet/tasks.json"
        classes = {t["task"].split(":")[0] for t in config["objectives"]}
        missing = [str(self.ckpt/(task+".pt")) for task in sorted(classes) if not (self.ckpt/(task+".pt")).is_file()]
        if missing:
            raise FileNotFoundError("LiTEN-ADMET checkpoints are required for gradient guidance/fresh scoring: " + ", ".join(missing))
        if not self.config_path.is_file():
            raise FileNotFoundError(self.config_path)
        sys.path.insert(0, str(self.root))
        sys.path.insert(0, str(self.root / "scripts"))
        sys.path.insert(0, str(self.root / "tools/molcraft"))
        self.opt = importlib.import_module("inverse_optimize_admet")
        import torch
        self.torch = torch
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; choose --device cpu explicitly if intended.")
        self.models = {}
        self.provenance = {}
        self.opt.load_model_for_task = self.load_model
        # Conformers are generated explicitly below; failures are never silently regenerated.
        self.opt.generate_conformers_safe = lambda *args, **kwargs: []
        self.workers, self.batch_size = workers, batch_size
        self.number, self.keep, self.timeout = 3, 3, 20
        self.cache = self.output / "conformers"
        self.cache.mkdir(parents=True, exist_ok=True)
        self.terms = self.opt.parse_objective(",".join(t["task"]+"="+t["direction"]+":1" for t in config["objectives"]))
        self.opt.validate_objective_terms(self.terms, self.opt.load_task_dict(str(self.config_path)))

    def load_model(self, task_class, ckpt_dir, conf_json, device):
        if task_class in self.models:
            return self.models[task_class]
        path = self.ckpt / (task_class+".pt")
        # Trusted project checkpoint; load the metadata as well as tensors.
        ckpt = self.torch.load(path, map_location=device, weights_only=False)
        task_names = self.opt.load_task_dict(str(self.config_path))[task_class]
        number = self.opt.get_num_tasks_from_ckpt(ckpt)
        if number != len(task_names):
            raise ValueError(f"Checkpoint/config task count mismatch for {task_class}: {number} != {len(task_names)}")
        is_reg = task_class.endswith("_reg")
        model = self.opt.LiTEN(num_tasks=number, task_class="reg" if is_reg else "cls").to(device)
        state = ckpt.get("model_state_dict", ckpt)
        ignored = {"mean", "std", "epoch", "val_avg", "test_avg", "test_detail"}
        clean = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items() if k not in ignored}
        model.load_state_dict(clean, strict=True)
        model.eval()
        mean, std = None, None
        if is_reg:
            if "mean" not in ckpt or "std" not in ckpt:
                raise ValueError(f"Missing regression normalization metadata in {path}; refusing uncalibrated scores.")
            mean, std = ckpt["mean"].to(device), ckpt["std"].to(device)
            if not self.torch.isfinite(mean).all() or not self.torch.isfinite(std).all() or not (std > 0).all():
                raise ValueError("Invalid regression normalization metadata.")
        loaded = self.opt.LoadedTaskModel(task_class, task_names, is_reg, model, mean, std)
        self.models[task_class] = loaded
        self.provenance[task_class] = {"path": str(path.resolve()), "sha256": sha256(path), "strict_load": True,
                                       "tasks": task_names, "epoch": str(ckpt.get("epoch", "unknown"))}
        (self.output/"model_provenance.json").write_text(json.dumps(self.provenance, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Strict checkpoint load OK: {task_class}, tasks={number}", flush=True)
        return loaded

    def prepare(self, frame):
        items = [(r.uid, r.smiles, str(self.cache), self.number, self.keep, self.timeout) for r in frame.itertuples()]
        if self.workers == 1:
            states = [make_conformers(x) for x in items]
        else:
            with ProcessPoolExecutor(max_workers=self.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
                states = list(pool.map(make_conformers, items))
        return pd.DataFrame(states)

    def saliency(self):
        smiles = self.config["lead_smiles"]
        uid = self.opt.stable_uid(smiles, prefix="saliency")
        status = self.prepare(pd.DataFrame([{"uid": uid, "smiles": smiles}]))
        if status.iloc[0].conformers == 0:
            raise RuntimeError("Lead conformers failed; no gradient guidance can be computed.")
        lead = Chem.MolFromSmiles(smiles)
        scores = np.zeros(lead.GetNumAtoms())
        details = []
        weights = 0.0
        for spec, term in zip(self.config["objectives"], self.terms):
            df = self.opt.embedding_saliency(smiles, [term], str(self.ckpt), str(self.config_path), str(self.cache),
                                            self.device, self.number, self.keep, self.timeout, True)
            ordered = df.set_index("atom_idx").reindex(range(lead.GetNumAtoms()))
            if ordered.saliency.isna().any() or ordered.atomic_num.astype(int).tolist() != [a.GetAtomicNum() for a in lead.GetAtoms()]:
                raise RuntimeError("Saliency/lead atom identity mismatch.")
            values = ordered.saliency.to_numpy(dtype=float, copy=True)
            values[[a.GetIdx() for a in lead.GetAtoms() if a.GetAtomicNum() == 1]] = 0
            if not np.isfinite(values).all() or (values < 0).any():
                raise RuntimeError("Nonfinite atom gradients; refusing to guide search.")
            normalized = values/values.sum() if values.sum() > 0 else values
            weight = spec.get("weight", 1)
            scores += normalized*weight
            weights += weight
            details.append({"task": spec["task"], "raw_gradient_norm": values.tolist(), "normalized": normalized.tolist()})
        result = {"input_smiles": smiles, "method": "per-endpoint normalized embedding-gradient norm",
                  "heavy_atom_scores": (scores/weights).tolist(), "conformers": int(status.iloc[0].conformers),
                  "objectives": self.config["objectives"], "per_objective": details,
                  "limitation": "Sensitivity is nondirectional; candidate predictions must demonstrate improvement."}
        (self.output/"atom_saliency.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result

    def predict(self, frame):
        results, states = [], []
        # Resumption is allowed only after the CLI has verified all input/code/model hashes.
        partial = self.output/"scores.partial.csv"
        if partial.exists():
            previous = pd.read_csv(partial)
            tasks = [t["task"] for t in self.config["objectives"]]
            if not previous.uid.is_unique or not {"uid", "smiles", *tasks} <= set(previous):
                raise ValueError("Invalid partial prediction table.")
            check = previous.merge(frame[["uid", "smiles"]], on="uid", suffixes=("", "_expected"), validate="one_to_one")
            if len(check) != len(previous) or not check.smiles.eq(check.smiles_expected).all():
                raise ValueError("Partial prediction identities do not match this run.")
            previous = previous.loc[np.isfinite(previous[tasks].to_numpy(dtype=float)).all(axis=1)]
            if len(previous):
                results.append(previous)
        done = set(results[0].uid) if results else set()
        pending = frame.loc[~frame.uid.isin(done)]
        status_path = self.output/"conformer_status.csv"
        if status_path.exists():
            states.append(pd.read_csv(status_path))
        for start in range(0, len(pending), 64):
            chunk = pending.iloc[start:start+64]
            status = self.prepare(chunk)
            states.append(status)
            ready = chunk.loc[chunk.uid.isin(status.loc[status.conformers.gt(0), "uid"])]
            if len(ready):
                prediction = self.opt.predict_candidates(ready, self.terms, str(self.ckpt), str(self.config_path), str(self.cache),
                                                         self.device, self.number, self.keep, self.timeout, self.batch_size, True)
                results.append(prediction)
            pd.concat(states, ignore_index=True).to_csv(self.output/"conformer_status.csv", index=False)
            if results:
                merged = pd.concat(results, ignore_index=True)
                temp = self.output/"scores.partial.tmp.csv"
                merged.to_csv(temp, index=False)
                temp.replace(partial)
            print(f"Scored candidates {len(done)+min(start+64, len(pending))}/{len(frame)}", flush=True)
        result = pd.concat(results, ignore_index=True) if results else pd.DataFrame(columns=["uid", "smiles"])
        result.to_csv(self.output/"scores.csv", index=False)
        return result
