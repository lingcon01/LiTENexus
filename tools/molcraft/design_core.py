"""Constrained, reproducible molecular search and prediction-based selection."""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass, asdict
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Descriptors, rdFingerprintGenerator

import chemistry_ops as chem

DEFAULTS = {
    "seed": 42, "guidance": "gradient", "fragment_mode": "builtin",
    "min_retained_parent_fraction": .7, "min_heavy_atom_ratio": .7,
    "max_heavy_atom_ratio": 1.35, "max_mw_ratio": 1.4,
    "max_charge_change": 1, "min_similarity": 0.0,
    "protected_atom_indices_1based": [], "required_core_smarts": [],
    "candidate_budget": 4096, "per_plan_budget": 512,
    "exploit_fraction": .75, "top_n": 50, "similarity_weight": .2,
    "diversity_weight": .15, "activity_constraints": [],
}
FINGERPRINT = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def canonical(smiles):
    mol = chem.parse_lead(smiles)
    if any(a.GetAtomMapNum() for a in mol.GetAtoms()):
        raise ValueError("Input molecules must not have atom-map numbers; use protected atom indices instead.")
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def read_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    return validate_config(config)


def validate_config(config):
    allowed = set(DEFAULTS) | {"name", "lead_smiles", "objectives", "exclude_paper_doi"}
    unknown = set(config) - allowed
    if unknown:
        raise ValueError(f"Unknown configuration fields: {sorted(unknown)}")
    cfg = {**DEFAULTS, **config}
    canonical(cfg["lead_smiles"])
    if not cfg.get("objectives"):
        raise ValueError("Specify at least one objective with task, direction, min_delta and scale.")
    seen = set()
    for term in cfg["objectives"]:
        if set(term) - {"task", "direction", "min_delta", "scale", "weight"}:
            raise ValueError(f"Unknown objective settings: {term}")
        if term["task"] in seen or term["direction"] not in ("up", "down"):
            raise ValueError("Objectives must be unique and use up/down directions.")
        if not np.isfinite(term["min_delta"]) or term["min_delta"] <= 0:
            raise ValueError("min_delta must be a positive, explicitly chosen decision threshold.")
        if not np.isfinite(term["scale"]) or term["scale"] <= 0 or term.get("weight", 1) <= 0:
            raise ValueError("Objective scale and weight must be positive.")
        seen.add(term["task"])
    if cfg["guidance"] not in ("gradient", "uniform"):
        raise ValueError("guidance must be gradient or uniform; no silent fallback.")
    if cfg["fragment_mode"] not in ("builtin", "leave_paper_out", "pooled_retrospective"):
        raise ValueError("Unknown fragment mode.")
    if cfg["fragment_mode"] == "leave_paper_out" and not cfg.get("exclude_paper_doi"):
        raise ValueError("leave_paper_out needs exclude_paper_doi.")
    for field in ("min_retained_parent_fraction", "min_similarity", "exploit_fraction"):
        if not 0 <= cfg[field] <= 1:
            raise ValueError(f"{field} must be in [0,1].")
    if not 0 < cfg["min_heavy_atom_ratio"] <= cfg["max_heavy_atom_ratio"]:
        raise ValueError("Invalid heavy-atom size bounds.")
    for field in ("candidate_budget", "per_plan_budget", "top_n"):
        if not isinstance(cfg[field], int) or cfg[field] <= 0:
            raise ValueError(f"{field} must be a positive integer.")
    for constraint in cfg["activity_constraints"]:
        if set(constraint) - {"column", "min", "max"} or not ({"min", "max"} & set(constraint)):
            raise ValueError("Activity constraints need column and min and/or max.")
    return cfg


def fragment_library(path, cfg):
    df = pd.read_csv(path)
    if not {"smiles", "name", "sources"} <= set(df):
        raise ValueError("Fragment CSV requires smiles,name,sources for provenance filtering.")
    df["sources"] = df.sources.fillna("")
    origins = df.sources.map(lambda s: set(s.split("|")))
    mode = cfg["fragment_mode"]
    if mode == "builtin":
        df = df.loc[origins.map(lambda s: "builtin" in s)]
    elif mode == "leave_paper_out":
        df = df.loc[origins.map(lambda s: bool(s - {cfg["exclude_paper_doi"], ""}))]
    df = df.copy()
    df["identity"] = df.smiles.map(chem._fragment_identity)
    if df.identity.isna().any():
        raise ValueError("Invalid fragment structure.")
    # Sort independently of input file order. Row-specific site constraints are preserved.
    keys = [c for c in ("identity", "site", "site_type") if c in df]
    df = df.sort_values(keys + ["name", "smiles"]).drop_duplicates(keys).reset_index(drop=True)
    if df.empty:
        raise ValueError("Fragment provenance filter produced an empty library.")
    return df


@dataclass
class Plan:
    key: str
    scaffold: str
    originals: dict
    anchors: list
    retained_atoms: list
    removed_atoms: list
    retained_fraction: float
    site_count: int
    sensitivity: float = 0.0
    sampling_weight: float = 0.0


class Guard:
    def __init__(self, cfg):
        self.cfg = cfg
        self.lead = chem.parse_lead(cfg["lead_smiles"])
        self.canonical_lead = Chem.MolToSmiles(self.lead, isomericSmiles=True)
        self.heavy = {a.GetIdx() for a in self.lead.GetAtoms() if a.GetAtomicNum() > 1}
        self.fp = FINGERPRINT.GetFingerprint(self.lead)
        self.mw = Descriptors.MolWt(self.lead)
        self.charge = Chem.GetFormalCharge(self.lead)
        self.protected = {int(i)-1 for i in cfg["protected_atom_indices_1based"]}
        if not self.protected <= self.heavy:
            raise ValueError("Protected indices must name heavy atoms in the supplied lead SMILES.")
        self.queries = [Chem.MolFromSmarts(q) for q in cfg["required_core_smarts"]]
        if any(q is None or not self.lead.HasSubstructMatch(q, useChirality=True) for q in self.queries):
            raise ValueError("Every required core SMARTS must match the lead (including specified chirality).")

    def features(self, smiles):
        mol = chem.parse_lead(smiles)
        return {"lead_tanimoto": DataStructs.TanimotoSimilarity(self.fp, FINGERPRINT.GetFingerprint(mol)),
                "heavy_atoms": mol.GetNumHeavyAtoms(), "heavy_atom_ratio": mol.GetNumHeavyAtoms()/len(self.heavy),
                "mol_weight": Descriptors.MolWt(mol), "mw_ratio": Descriptors.MolWt(mol)/self.mw,
                "charge_change": abs(Chem.GetFormalCharge(mol)-self.charge),
                "required_cores_present": all(mol.HasSubstructMatch(q, useChirality=True) for q in self.queries)}

    def rejection(self, f):
        c = self.cfg
        reasons = []
        for fail, reason in [
            (f["heavy_atom_ratio"] < c["min_heavy_atom_ratio"], "too_few_heavy_atoms"),
            (f["heavy_atom_ratio"] > c["max_heavy_atom_ratio"], "too_many_heavy_atoms"),
            (f["mw_ratio"] > c["max_mw_ratio"], "too_large_molecular_weight"),
            (f["charge_change"] > c["max_charge_change"], "charge_change"),
            (f["lead_tanimoto"] < c["min_similarity"], "similarity_below_limit"),
            (not f["required_cores_present"], "required_core_missing")]:
            if fail:
                reasons.append(reason)
        return reasons


def make_plan(guard, group):
    """Keep the actual parent atom mapping; a large new fragment cannot hide core loss."""
    lead = guard.lead
    mol = Chem.AddHs(lead, onlyOnAtoms=[a for a, b in group if b == chem.HYDROGEN])
    anchors, bounds = {a for a, _ in group}, []
    for anchor, leaving in group:
        if leaving == chem.HYDROGEN:
            leaving = next(a.GetIdx() for a in mol.GetAtomWithIdx(anchor).GetNeighbors() if a.GetAtomicNum() == 1)
        if leaving in anchors:
            return None, "overlapping_cuts"
        bounds.append(mol.GetBondBetweenAtoms(anchor, leaving).GetIdx())
    if len(set(bounds)) != len(bounds):
        return None, "duplicate_cuts"
    labels = list(range(1, len(group)+1))
    cut = Chem.FragmentOnBonds(mol, bounds, dummyLabels=[(i, i) for i in labels])
    atom_maps = []
    try:
        parts = Chem.GetMolFrags(cut, asMols=True, fragsMolAtomMapping=atom_maps)
        if len(parts) != len(group)+1:
            return None, "not_separable"
        scaffold, originals, retained = None, {}, set()
        for part, indices in zip(parts, atom_maps):
            for atom in part.GetAtoms():
                if atom.GetAtomicNum() == 0:
                    atom.SetAtomMapNum(atom.GetIsotope())
                    atom.SetIsotope(0)
            sites = chem.dummy_sites(part)
            if part.GetNumHeavyAtoms():
                part = Chem.RemoveHs(part)
            smiles = Chem.MolToSmiles(part, isomericSmiles=True)
            if anchors <= set(indices):
                if sites != labels:
                    return None, "invalid_core_sites"
                scaffold, retained = smiles, set(indices) & guard.heavy
            elif len(sites) == 1:
                originals[sites[0]] = smiles
        if scaffold is None or sorted(originals) != labels:
            return None, "invalid_fragments"
        ratio = len(retained)/len(guard.heavy)
        if ratio < guard.cfg["min_retained_parent_fraction"]:
            return None, "too_much_parent_deleted"
        if not guard.protected <= retained:
            return None, "protected_atoms_deleted"
        core = Chem.MolFromSmiles(scaffold)
        if not all(core.HasSubstructMatch(q, useChirality=True) for q in guard.queries):
            return None, "required_core_cut"
        rebuilt = scaffold
        for site in labels:
            rebuilt = chem.attach_fragment(rebuilt, originals[site], site, normalize_hydrogen=True)
        if rebuilt != guard.canonical_lead:
            return None, "roundtrip_mismatch"
        key = hashlib.sha256((scaffold+json.dumps(originals, sort_keys=True)).encode()).hexdigest()[:16]
        return Plan(key, scaffold, originals, sorted(anchors), sorted(retained), sorted(guard.heavy-retained), ratio, len(group)), ""
    except (ValueError, RuntimeError):
        return None, "chemical_assembly_error"


def build_plans(cfg, saliency=None):
    guard = Guard(cfg)
    if cfg["guidance"] == "gradient":
        if saliency is None or saliency.get("input_smiles") != cfg["lead_smiles"]:
            raise ValueError("Gradient guidance requires saliency for this exact input atom order.")
        if saliency.get("objectives") != cfg["objectives"]:
            raise ValueError("Saliency objectives do not match the current design objectives.")
        atom_scores = np.asarray(saliency["heavy_atom_scores"], dtype=float)
        if len(atom_scores) != guard.lead.GetNumAtoms() or not np.isfinite(atom_scores).all() or (atom_scores < 0).any():
            raise ValueError("Invalid saliency values/atom count.")
    else:
        atom_scores = np.zeros(guard.lead.GetNumAtoms())
    sites = sorted(chem.scaffold_network_sites(guard.lead)[0] | chem.hydrogen_sites(guard.lead))
    plans, rejected = {}, Counter()
    for size in (1, 2):
        for group in combinations(sites, size):
            plan, reason = make_plan(guard, group)
            if plan is None:
                rejected[reason] += 1
                continue
            if plan.key in plans:
                continue
            anchor_score = float(atom_scores[plan.anchors].mean())
            removed_score = float(atom_scores[plan.removed_atoms].mean()) if plan.removed_atoms else anchor_score
            plan.sensitivity = (anchor_score+removed_score)/2
            plans[plan.key] = plan
    plans = sorted(plans.values(), key=lambda p: p.key)
    if not plans:
        raise ValueError("No editable sites satisfy the core constraints. Review the explicit core or editing limits.")
    values = np.array([p.sensitivity for p in plans])
    if cfg["guidance"] == "gradient" and values.sum() <= 0:
        raise ValueError("All editable-site sensitivities are zero; choose uniform guidance explicitly or inspect the model gradients.")
    guided = values/values.sum() if values.sum() > 0 else np.full(len(plans), 1/len(plans))
    weights = cfg["exploit_fraction"]*guided + (1-cfg["exploit_fraction"])/len(plans)
    for plan, weight in zip(plans, weights):
        plan.sampling_weight = float(weight)
    return guard, plans, dict(rejected)


def balanced_pairs(n, m, seed):
    """Each option appears within max(n,m) trials; the full stream visits every pair once."""
    rng = np.random.default_rng(seed)
    a, b = rng.permutation(n), rng.permutation(m)
    if n >= m:
        for offset in rng.permutation(m):
            for i in range(n):
                yield int(a[i]), int(b[(i+offset) % m])
    else:
        for offset in rng.permutation(n):
            for j in range(m):
                yield int(a[(j+offset) % n]), int(b[j])


def sample_plan(plan, fragments, budget, seed):
    sites = chem.dummy_sites(Chem.MolFromSmiles(plan.scaffold))
    types = chem.site_types_for_scaffold(plan.scaffold)
    options = []
    for site in sites:
        original = chem._fragment_identity(plan.originals[site])
        choices = list(chem.fragments_for_site(fragments, site, types[site]))
        choices = [x for x in choices if chem._fragment_identity(x[1]) != original]
        choices.sort(key=lambda x: (chem._fragment_identity(x[1]), x[0]))
        options.append(choices)
    if any(not o for o in options):
        return [], {"attempted": 0, "valid_unique": 0, "option_counts": list(map(len, options)), "options_visited": [0]*len(sites)}
    rng = np.random.default_rng(seed)
    indices = ((int(i),) for i in rng.permutation(len(options[0]))) if len(sites) == 1 else balanced_pairs(len(options[0]), len(options[1]), seed)
    rows, seen, visited, attempted = [], set(), [set() for _ in sites], 0
    for index_tuple in indices:
        if attempted >= budget:
            break
        attempted += 1
        for k, i in enumerate(index_tuple):
            visited[k].add(i)
        current, assignments = plan.scaffold, {}
        try:
            for site, choices, idx in zip(sites, options, index_tuple):
                name, fragment = choices[idx]
                current = chem.attach_fragment(current, fragment, site, normalize_hydrogen=True)
                assignments[site] = name
        except (ValueError, RuntimeError):
            continue
        if current in seen:
            continue
        seen.add(current)
        rows.append({"uid": chem.stable_uid(current), "smiles": current, "plan_key": plan.key,
                     "site_count": plan.site_count, "anchors_1based": json.dumps([i+1 for i in plan.anchors]),
                     "retained_parent_fraction": plan.retained_fraction, "site_sensitivity": plan.sensitivity,
                     "assignments": json.dumps(assignments, sort_keys=True)})
    return rows, {"attempted": attempted, "valid_unique": len(rows), "option_counts": list(map(len, options)), "options_visited": list(map(len, visited))}


def generate(cfg, fragments, saliency=None):
    guard, plans, rejected = build_plans(cfg, saliency)
    candidates, plan_log, cache = {}, [], {}
    pools = []
    for count, plan in enumerate(plans, start=1):
        seed = int(hashlib.sha256(f"{cfg['seed']}:{plan.key}".encode()).hexdigest()[:8], 16)
        budget = min(cfg["per_plan_budget"], max(8, int(np.ceil(2*cfg["candidate_budget"]*plan.sampling_weight))))
        rows, diagnostics = sample_plan(plan, fragments, budget, seed)
        accepted = []
        reasons = Counter()
        for row in rows:
            if row["smiles"] == guard.canonical_lead:
                continue
            if row["smiles"] not in cache:
                f = guard.features(row["smiles"])
                cache[row["smiles"]] = (f, guard.rejection(f))
            f, why = cache[row["smiles"]]
            if why:
                reasons.update(why)
                continue
            accepted.append({**row, **f})
        pools.append(accepted)
        plan_log.append({**asdict(plan), **diagnostics, "allocated_attempt_budget": budget,
                         "accepted_before_global_budget": len(accepted), "rejection_counts": dict(reasons)})
        if count % 25 == 0 or count == len(plans):
            print(f"Generated plans {count}/{len(plans)}; distinct structures examined {len(cache)}", flush=True)
    rng = np.random.default_rng(cfg["seed"])
    remaining = np.array([len(pool) for pool in pools])
    weights = np.array([plan.sampling_weight for plan in plans])
    # Guided sampling applies to the final budget too; exploration is never silently disabled.
    while len(candidates) < cfg["candidate_budget"] and np.any(remaining):
        available_weights = weights * (remaining > 0)
        if available_weights.sum() == 0:
            available_weights = (remaining > 0).astype(float)
        index = int(rng.choice(len(plans), p=available_weights/available_weights.sum()))
        remaining[index] -= 1
        row = pools[index][remaining[index]]
        candidates.setdefault(row["smiles"], row)
    columns = ["uid", "smiles", "plan_key", "site_count", "anchors_1based", "retained_parent_fraction", "site_sensitivity", "assignments",
               "lead_tanimoto", "heavy_atoms", "heavy_atom_ratio", "mol_weight", "mw_ratio", "charge_change", "required_cores_present"]
    df = pd.DataFrame(candidates.values(), columns=columns).sort_values("smiles").reset_index(drop=True)
    return df, plan_log, {"plans": len(plans), "plan_rejections": rejected, "examined_unique_structures": len(cache), "candidates": len(df),
                          "core_policy": "explicit protected atoms/SMARTS plus retained parent fraction", "guidance": cfg["guidance"]}


def nondominated(values, block=128):
    result = np.ones(len(values), dtype=bool)
    for start in range(0, len(values), block):
        chunk = values[start:start+block]
        dominates = np.all(values[None, :, :] >= chunk[:, None, :], axis=2) & np.any(values[None, :, :] > chunk[:, None, :], axis=2)
        result[start:start+len(chunk)] = ~dominates.any(axis=1)
    return result


def rank_candidates(cfg, candidates, scores):
    guard = Guard(cfg)
    tasks = [t["task"] for t in cfg["objectives"]]
    activity = [c["column"] for c in cfg["activity_constraints"]]
    required = list(dict.fromkeys(tasks+activity))
    for frame in (candidates, scores):
        if not {"uid", "smiles"} <= set(frame) or not frame.uid.is_unique:
            raise ValueError("Candidates and scores require unique uid plus smiles.")
        if not frame.uid.eq(frame.smiles.map(chem.stable_uid)).all():
            raise ValueError("UID/SMILES mismatch in input; scores will not be joined by row order.")
    if not set(required) <= set(scores):
        raise ValueError(f"Missing score columns: {set(required)-set(scores)}")
    parent = scores.loc[scores.smiles.eq(guard.canonical_lead)]
    if len(parent) != 1 or not np.isfinite(parent[tasks].to_numpy(dtype=float)).all():
        raise ValueError("Exactly one finite lead prediction is required for relative improvement.")
    overlap = candidates.merge(scores[["uid", "smiles"]], on="uid", suffixes=("", "_score"))
    if not overlap.smiles.eq(overlap.smiles_score).all():
        raise ValueError("UID collision or mismatched score identity.")
    data = candidates.loc[~candidates.smiles.eq(guard.canonical_lead), ["uid", "smiles"]].copy()
    features = [guard.features(s) for s in data.smiles]
    feature_columns = ["lead_tanimoto", "heavy_atoms", "heavy_atom_ratio", "mol_weight", "mw_ratio", "charge_change", "required_cores_present"]
    data = pd.concat([data.reset_index(drop=True), pd.DataFrame(features, columns=feature_columns)], axis=1)
    data = data.merge(scores[["uid"]+required], on="uid", how="left", validate="one_to_one")
    reasons = [guard.rejection(f) for f in features]
    gains = []
    weights = []
    for term in cfg["objectives"]:
        task = term["task"]
        delta = (data[task]-float(parent.iloc[0][task])) * (1 if term["direction"] == "up" else -1)
        data["delta:"+task] = delta
        gains.append(delta.to_numpy(dtype=float)/term["scale"])
        weights.append(term.get("weight", 1))
        for i, value in enumerate(delta):
            if not np.isfinite(value):
                reasons[i].append("missing_or_nonfinite:"+task)
            elif value < term["min_delta"]:
                reasons[i].append("insufficient_improvement:"+task)
        if task.split(":")[0].endswith("_cla"):
            if not 0 <= float(parent.iloc[0][task]) <= 1:
                raise ValueError(f"Lead classification probability outside [0,1]: {task}")
            for i, value in enumerate(data[task]):
                if np.isfinite(value) and not 0 <= value <= 1:
                    reasons[i].append("invalid_probability:"+task)
    for rule in cfg["activity_constraints"]:
        for i, value in enumerate(data[rule["column"]]):
            if not np.isfinite(value) or ("min" in rule and value < rule["min"]) or ("max" in rule and value > rule["max"]):
                reasons[i].append("activity_constraint:"+rule["column"])
    data["rejection_reasons"] = [";".join(r) for r in reasons]
    data["eligible"] = [not r for r in reasons]
    data["activity_constraints_checked"] = bool(activity)
    gain_array = np.array(gains).T
    # Bounded benefit prevents one extreme ADMET output from overwhelming all other considerations.
    data["selection_score"] = np.average(np.tanh(gain_array), axis=1, weights=weights) + cfg["similarity_weight"]*data.lead_tanimoto
    data["nondominated"] = False
    indices = np.flatnonzero(data.eligible.to_numpy())
    if len(indices):
        objectives = np.column_stack([np.tanh(gain_array[indices]), data.iloc[indices].lead_tanimoto.to_numpy()])
        data.loc[indices, "nondominated"] = nondominated(objectives)
    ranked = data.loc[data.eligible].sort_values(["nondominated", "selection_score", "smiles"], ascending=[False, False, True]).copy()
    ranked.insert(0, "rank", range(1, len(ranked)+1))
    selected = []
    if len(ranked):
        frames = ranked.reset_index(drop=True)
        fps = [FINGERPRINT.GetFingerprint(Chem.MolFromSmiles(s)) for s in frames.smiles]
        similarity_to_selected = np.zeros(len(frames))
        used = np.zeros(len(frames), dtype=bool)
        for _ in range(min(cfg["top_n"], len(frames))):
            value = frames.selection_score.to_numpy() - cfg["diversity_weight"]*similarity_to_selected
            # Exhaust the first Pareto front before admitting dominated candidates.
            allowed = ~used
            if (allowed & frames.nondominated.to_numpy()).any():
                allowed &= frames.nondominated.to_numpy()
            value[~allowed] = -np.inf
            i = int(np.argmax(value))
            used[i] = True
            row = frames.iloc[i].to_dict()
            row["shortlist_order"] = len(selected)+1
            row["diversity_adjusted_score"] = float(value[i])
            selected.append(row)
            similarity_to_selected = np.maximum(similarity_to_selected, DataStructs.BulkTanimotoSimilarity(fps[i], fps))
    shortlisted = pd.DataFrame(selected, columns=list(ranked.columns)+["shortlist_order", "diversity_adjusted_score"])
    return data, ranked, shortlisted
