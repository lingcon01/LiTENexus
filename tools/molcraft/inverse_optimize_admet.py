import argparse
import hashlib
import json
import os
import re
import sys
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from rdkit import Chem
from rdkit.Chem import AllChem, BRICS
from rdkit.Chem.Scaffolds import MurckoScaffold
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

from infer_admet import (
    abs_path,
    get_num_tasks_from_ckpt,
    mol_to_pyg_data,
    post_process_predictions,
    predict,
    read_sdf_mols,
    save_mols_to_sdf,
)

sys.path.append(abs_path)
from models.admet.LiTEN_ADMETLAB import LiTEN  # noqa: E402


script_dir = os.path.dirname(os.path.abspath(__file__))
INVERT_CLASSIFICATION_TASKS = {"HIA", "F20%", "F30%", "F50%"}
SITE_FILTER_CHOICES = {"auto", "off"}


DEFAULT_FRAGMENTS = [
    ("H", "[*:1][H]"),
    ("F", "[*:1]F"),
    ("Cl", "[*:1]Cl"),
    ("Br", "[*:1]Br"),
    ("Me", "[*:1]C"),
    ("Et", "[*:1]CC"),
    ("iPr", "[*:1]C(C)C"),
    ("tBu", "[*:1]C(C)(C)C"),
    ("OMe", "[*:1]OC"),
    ("OEt", "[*:1]OCC"),
    ("OH", "[*:1]O"),
    ("NH2", "[*:1]N"),
    ("NHMe", "[*:1]NC"),
    ("NMe2", "[*:1]N(C)C"),
    ("CN", "[*:1]C#N"),
    ("CF3", "[*:1]C(F)(F)F"),
    ("CO2H", "[*:1]C(=O)O"),
    ("CONH2", "[*:1]C(=O)N"),
    ("COMe", "[*:1]C(=O)C"),
    ("NHAc", "[*:1]NC(=O)C"),
    ("SO2Me", "[*:1]S(=O)(=O)C"),
    ("SO2NH2", "[*:1]S(=O)(=O)N"),
    ("SMe", "[*:1]SC"),
    ("SEt", "[*:1]SCC"),
    ("SOMe", "[*:1]S(=O)C"),
    ("OCF3", "[*:1]OC(F)(F)F"),
    ("OCHF2", "[*:1]OC(F)F"),
    ("CHF2", "[*:1]C(F)F"),
    ("CH2F", "[*:1]CF"),
    ("CCH", "[*:1]C#C"),
    ("vinyl", "[*:1]C=C"),
    ("allyl", "[*:1]CC=C"),
    ("CHO", "[*:1]C=O"),
    ("CO2Me", "[*:1]C(=O)OC"),
    ("CO2Et", "[*:1]C(=O)OCC"),
    ("CONHMe", "[*:1]C(=O)NC"),
    ("CONMe2", "[*:1]C(=O)N(C)C"),
    ("NHCO2Me", "[*:1]NC(=O)OC"),
    ("NHSO2Me", "[*:1]NS(=O)(=O)C"),
    ("SO2NMe2", "[*:1]S(=O)(=O)N(C)C"),
    ("tetrazole", "[*:1]c1nnn[nH]1"),
    ("oxazole", "[*:1]c1ncco1"),
    ("isoxazole", "[*:1]c1ccno1"),
    ("thiazole", "[*:1]c1nccs1"),
    ("imidazole", "[*:1]c1ncc[nH]1"),
    ("pyrazole", "[*:1]c1cc[nH]n1"),
    ("triazole_1", "[*:1]c1nn[nH]n1"),
    ("furan_2", "[*:1]c1ccco1"),
    ("thiophene_2", "[*:1]c1cccs1"),
    ("pyrimidyl", "[*:1]c1ncccn1"),
    ("pyrazinyl", "[*:1]c1cnccn1"),
    ("pyridazinyl", "[*:1]c1cccnn1"),
    ("Ph", "[*:1]c1ccccc1"),
    ("pTol", "[*:1]c1ccc(C)cc1"),
    ("pFPh", "[*:1]c1ccc(F)cc1"),
    ("pClPh", "[*:1]c1ccc(Cl)cc1"),
    ("pOMePh", "[*:1]c1ccc(OC)cc1"),
    ("pCNPh", "[*:1]c1ccc(C#N)cc1"),
    ("pyridyl_2", "[*:1]c1ccccn1"),
    ("pyridyl_3", "[*:1]c1cccnc1"),
    ("pyridyl_4", "[*:1]c1ccncc1"),
    ("cyclopropyl", "[*:1]C1CC1"),
    ("cyclobutyl", "[*:1]C1CCC1"),
    ("cyclopentyl", "[*:1]C1CCCC1"),
    ("cyclohexyl", "[*:1]C1CCCCC1"),
    ("morpholino", "[*:1]N1CCOCC1"),
    ("piperidinyl", "[*:1]N1CCCCC1"),
    ("piperazinyl", "[*:1]N1CCNCC1"),
    ("azetidinyl", "[*:1]N1CCC1"),
    ("oxetanyl", "[*:1]C1COC1"),
    ("THF_2", "[*:1]C1CCOC1"),
    ("nPr", "[*:1]CCC"),
    ("nBu", "[*:1]CCCC"),
    ("secBu", "[*:1]C(C)CC"),
    ("iBu", "[*:1]CC(C)C"),
    ("neopentyl", "[*:1]CC(C)(C)C"),
    ("benzyl", "[*:1]Cc1ccccc1"),
    ("CH2OH", "[*:1]CO"),
    ("CH2OMe", "[*:1]COC"),
    ("CH2OEt", "[*:1]COCC"),
    ("CH2NH2", "[*:1]CN"),
    ("CH2NHMe", "[*:1]CNC"),
    ("CH2NMe2", "[*:1]CN(C)C"),
    ("CH2CN", "[*:1]CC#N"),
    ("CH2CO2H", "[*:1]CC(=O)O"),
    ("CH2CO2Me", "[*:1]CC(=O)OC"),
    ("CH2CONH2", "[*:1]CC(=O)N"),
    ("CH2SO2Me", "[*:1]CS(=O)(=O)C"),
    ("CH2CF3", "[*:1]CC(F)(F)F"),
    ("CCl3", "[*:1]C(Cl)(Cl)Cl"),
    ("CO2iPr", "[*:1]C(=O)OC(C)C"),
    ("CO2tBu", "[*:1]C(=O)OC(C)(C)C"),
    ("CO2Bn", "[*:1]C(=O)OCc1ccccc1"),
    ("CONHEt", "[*:1]C(=O)NCC"),
    ("CONHiPr", "[*:1]C(=O)NC(C)C"),
    ("CONHBn", "[*:1]C(=O)NCc1ccccc1"),
    ("COmorpholine", "[*:1]C(=O)N1CCOCC1"),
    ("COpiperidine", "[*:1]C(=O)N1CCCCC1"),
    ("COpyrrolidine", "[*:1]C(=O)N1CCCC1"),
    ("NHBoc", "[*:1]NC(=O)OC(C)(C)C"),
    ("NHCOEt", "[*:1]NC(=O)CC"),
    ("NHCONH2", "[*:1]NC(=O)N"),
    ("NHCONMe2", "[*:1]NC(=O)N(C)C"),
    ("NHSO2Et", "[*:1]NS(=O)(=O)CC"),
    ("SO2Et", "[*:1]S(=O)(=O)CC"),
    ("SO2iPr", "[*:1]S(=O)(=O)C(C)C"),
    ("SO2Ph", "[*:1]S(=O)(=O)c1ccccc1"),
    ("SO2NHMe", "[*:1]S(=O)(=O)NC"),
    ("SO2NHEt", "[*:1]S(=O)(=O)NCC"),
    ("SO2morpholine", "[*:1]S(=O)(=O)N1CCOCC1"),
    ("SPh", "[*:1]Sc1ccccc1"),
    ("SOPh", "[*:1]S(=O)c1ccccc1"),
    ("OPh", "[*:1]Oc1ccccc1"),
    ("OBn", "[*:1]OCc1ccccc1"),
    ("NHBn", "[*:1]NCc1ccccc1"),
    ("NHPh", "[*:1]Nc1ccccc1"),
    ("piperidinyl_4", "[*:1]C1CCNCC1"),
    ("piperidinyl_4_NMe", "[*:1]C1CCN(C)CC1"),
    ("piperidinyl_4_NBoc", "[*:1]C1CCN(C(=O)OC(C)(C)C)CC1"),
    ("pyrrolidinyl_3", "[*:1]C1CCNC1"),
    ("pyrrolidinyl_3_NMe", "[*:1]C1CCN(C)C1"),
    ("morpholinyl_2", "[*:1]C1COCCN1"),
    ("tetrahydropyranyl_4", "[*:1]C1CCOCC1"),
    ("dioxanyl", "[*:1]C1COCCO1"),
    ("cyclopropylmethyl", "[*:1]CC1CC1"),
    ("cyclobutylmethyl", "[*:1]CC1CCC1"),
    ("cyclohexylmethyl", "[*:1]CC1CCCCC1"),
    ("bicyclo_1_1_1_pentyl", "[*:1]C12CC1C2"),
    ("norbornyl", "[*:1]C1CC2CCC1C2"),
    ("pyrrolidinyl_N", "[*:1]N1CCCC1"),
    ("azepanyl_N", "[*:1]N1CCCCCC1"),
    ("homopiperazinyl_N", "[*:1]N1CCCNCC1"),
    ("thiomorpholino_N", "[*:1]N1CCSCC1"),
    ("piperazine_NMe_N", "[*:1]N1CCN(C)CC1"),
    ("piperazine_Boc_N", "[*:1]N1CCN(C(=O)OC(C)(C)C)CC1"),
    ("indolyl_5", "[*:1]c1ccc2[nH]ccc2c1"),
    ("indazolyl_5", "[*:1]c1ccc2[nH]ncc2c1"),
    ("benzimidazolyl_5", "[*:1]c1ccc2[nH]cnc2c1"),
    ("benzoxazolyl_5", "[*:1]c1ccc2ocnc2c1"),
    ("benzothiazolyl_5", "[*:1]c1ccc2scnc2c1"),
    ("quinolinyl_6", "[*:1]c1ccc2ncccc2c1"),
    ("isoquinolinyl_6", "[*:1]c1ccc2cnccc2c1"),
    ("quinazolinyl_6", "[*:1]c1ccc2ncncc2c1"),
    ("benzofuranyl_5", "[*:1]c1ccc2occc2c1"),
    ("benzothienyl_5", "[*:1]c1ccc2sccc2c1"),
    ("thienopyridyl", "[*:1]c1cc2ncccc2s1"),
    ("pyrrolyl_2", "[*:1]c1cc[nH]c1"),
    ("triazolyl_4", "[*:1]c1n[nH]nn1"),
    ("oxadiazolyl_3", "[*:1]c1nocn1"),
    ("thiadiazolyl_3", "[*:1]c1nscn1"),
    ("methylpyrazolyl", "[*:1]c1cc(C)n[nH]1"),
    ("methylimidazolyl", "[*:1]c1nc(C)c[nH]1"),
    ("dimethylisoxazolyl", "[*:1]c1c(C)noc1C"),
    ("pAcPh", "[*:1]c1ccc(C(=O)C)cc1"),
    ("pCO2HPh", "[*:1]c1ccc(C(=O)O)cc1"),
    ("pCO2MePh", "[*:1]c1ccc(C(=O)OC)cc1"),
    ("pCONH2Ph", "[*:1]c1ccc(C(=O)N)cc1"),
    ("pSO2MePh", "[*:1]c1ccc(S(=O)(=O)C)cc1"),
    ("pNMe2Ph", "[*:1]c1ccc(N(C)C)cc1"),
    ("pNHAcPh", "[*:1]c1ccc(NC(=O)C)cc1"),
    ("mFPh", "[*:1]c1cccc(F)c1"),
    ("oFPh", "[*:1]c1ccccc1F"),
    ("mClPh", "[*:1]c1cccc(Cl)c1"),
    ("oClPh", "[*:1]c1ccccc1Cl"),
    ("mOMePh", "[*:1]c1cccc(OC)c1"),
    ("oOMePh", "[*:1]c1ccccc1OC"),
    ("mCNPh", "[*:1]c1cccc(C#N)c1"),
    ("oCNPh", "[*:1]c1ccccc1C#N"),
    ("difluoroPh_24", "[*:1]c1ccc(F)c(F)c1"),
    ("difluoroPh_35", "[*:1]c1cc(F)cc(F)c1"),
    ("trifluoroPh_345", "[*:1]c1cc(F)c(F)c(F)c1"),
    ("chloro_fluoroPh", "[*:1]c1ccc(Cl)c(F)c1"),
]


@dataclass(frozen=True)
class ObjectiveTerm:
    task_class: str
    task_name: str
    mode: str
    weight: float = 1.0
    low: Optional[float] = None
    high: Optional[float] = None
    target: Optional[float] = None

    @property
    def column(self) -> str:
        return f"{self.task_class}:{self.task_name}"


@dataclass
class LoadedTaskModel:
    task_class: str
    task_names: List[str]
    is_reg: bool
    model: torch.nn.Module
    mean: Optional[torch.Tensor]
    std: Optional[torch.Tensor]


def parse_objective(spec: str) -> List[ObjectiveTerm]:
    terms = []
    if not spec.strip():
        raise ValueError("Objective string is empty.")

    for raw_term in spec.split(","):
        raw_term = raw_term.strip()
        if not raw_term:
            continue
        left, right = raw_term.split("=", 1)
        task_class, task_name = left.split(":", 1)
        parts = right.split(":")
        mode = parts[0].lower()

        if mode in {"up", "max", "increase"}:
            weight = float(parts[1]) if len(parts) > 1 else 1.0
            terms.append(ObjectiveTerm(task_class, task_name, "up", weight))
        elif mode in {"down", "min", "decrease"}:
            weight = float(parts[1]) if len(parts) > 1 else 1.0
            terms.append(ObjectiveTerm(task_class, task_name, "down", weight))
        elif mode == "target":
            if len(parts) not in {2, 3}:
                raise ValueError(f"Bad target objective: {raw_term}")
            target = float(parts[1])
            weight = float(parts[2]) if len(parts) == 3 else 1.0
            terms.append(ObjectiveTerm(task_class, task_name, "target", weight, target=target))
        elif mode == "range":
            if len(parts) not in {3, 4}:
                raise ValueError(f"Bad range objective: {raw_term}")
            low, high = float(parts[1]), float(parts[2])
            weight = float(parts[3]) if len(parts) == 4 else 1.0
            terms.append(ObjectiveTerm(task_class, task_name, "range", weight, low=low, high=high))
        else:
            raise ValueError(f"Unknown objective mode '{mode}' in: {raw_term}")

    if not terms:
        raise ValueError("No valid objective terms were parsed.")
    return terms


def load_task_dict(conf_json: str) -> Dict[str, List[str]]:
    with open(conf_json, "r") as f:
        return json.load(f)


def load_model_for_task(
    task_class: str,
    ckpt_dir: str,
    conf_json: str,
    device: torch.device,
) -> LoadedTaskModel:
    task_dict = load_task_dict(conf_json)
    task_names = task_dict.get(task_class)
    ckpt_path = os.path.join(ckpt_dir, f"{task_class}.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device)
    num_tasks = get_num_tasks_from_ckpt(ckpt)
    if task_names is None or len(task_names) != num_tasks:
        task_names = [f"Task_{i + 1}" for i in range(num_tasks)]

    is_reg = task_class.endswith("_reg")
    model = LiTEN(num_tasks=num_tasks, task_class="reg" if is_reg else "cls").to(device)
    state_dict = ckpt.get("model_state_dict", ckpt)
    ignore_keys = {"mean", "std", "epoch", "val_avg", "test_avg", "test_detail"}
    clean_state_dict = {
        (k[7:] if k.startswith("module.") else k): v
        for k, v in state_dict.items()
        if k not in ignore_keys
    }
    model.load_state_dict(clean_state_dict, strict=True)
    model.eval()

    mean_t, std_t = None, None
    if is_reg and "mean" in ckpt and "std" in ckpt:
        mean_t = ckpt["mean"].to(device)
        std_t = ckpt["std"].to(device)

    return LoadedTaskModel(task_class, task_names, is_reg, model, mean_t, std_t)


def validate_objective_terms(terms: Sequence[ObjectiveTerm], task_dict: Dict[str, List[str]]) -> None:
    errors = []
    for term in terms:
        names = task_dict.get(term.task_class)
        if names is None:
            errors.append(f"unknown task_class '{term.task_class}'")
        elif term.task_name not in names:
            errors.append(f"unknown task '{term.task_name}' for task_class '{term.task_class}'")
    if errors:
        raise ValueError("; ".join(errors))


def stable_uid(smiles: str, prefix: str = "cand") -> str:
    digest = hashlib.sha1(smiles.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}_{digest}"


def dummy_sites(mol: Chem.Mol) -> List[int]:
    sites = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 0 and atom.GetAtomMapNum() > 0:
            sites.append(atom.GetAtomMapNum())
    return sorted(set(sites))


def _dummy_site_neighbor(mol: Chem.Mol, site: int) -> Chem.Atom:
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 0 and atom.GetAtomMapNum() == site:
            neighbors = list(atom.GetNeighbors())
            if len(neighbors) != 1:
                raise ValueError(f"Site [*:{site}] must have exactly one neighbor.")
            return neighbors[0]
    raise ValueError(f"Site [*:{site}] was not found.")


def atom_has_carbonyl_neighbor(atom: Chem.Atom) -> bool:
    for neighbor in atom.GetNeighbors():
        if neighbor.GetAtomicNum() != 6:
            continue
        for bond in neighbor.GetBonds():
            other = bond.GetOtherAtom(neighbor)
            if other.GetAtomicNum() == 8 and bond.GetBondType() == Chem.BondType.DOUBLE:
                return True
    return False


def site_type_for_atom(atom: Chem.Atom) -> str:
    atomic_num = atom.GetAtomicNum()
    if atomic_num == 6:
        if atom.GetIsAromatic():
            return "aryl_c"
        if atom.GetHybridization() == Chem.HybridizationType.SP2:
            return "sp2_c"
        return "aliphatic_c"
    if atomic_num == 7:
        if atom.GetIsAromatic():
            return "aromatic_n"
        if atom_has_carbonyl_neighbor(atom):
            return "amide_n"
        return "amine_n"
    if atomic_num == 8:
        return "hetero_o"
    if atomic_num == 16:
        return "hetero_s"
    return f"atom_{atomic_num}"


def site_types_for_scaffold(scaffold_smiles: str) -> Dict[int, str]:
    mol = Chem.MolFromSmiles(scaffold_smiles)
    if mol is None:
        raise ValueError(f"Invalid scaffold SMILES: {scaffold_smiles}")
    return {site: site_type_for_atom(_dummy_site_neighbor(mol, site)) for site in dummy_sites(mol)}


def fragment_connector_atom(fragment_smiles: str) -> Optional[Chem.Atom]:
    mol = Chem.MolFromSmiles(fragment_smiles)
    if mol is None:
        return None
    _dummy_idx, neighbor_idx, _bond_type = _single_dummy_with_neighbor(mol)
    return mol.GetAtomWithIdx(neighbor_idx)


def atom_is_carbonyl_carbon(atom: Chem.Atom) -> bool:
    if atom.GetAtomicNum() != 6:
        return False
    return any(
        bond.GetOtherAtom(atom).GetAtomicNum() == 8 and bond.GetBondType() == Chem.BondType.DOUBLE
        for bond in atom.GetBonds()
    )


def atom_is_sulfonyl_sulfur(atom: Chem.Atom) -> bool:
    if atom.GetAtomicNum() != 16:
        return False
    double_o_count = sum(
        1
        for bond in atom.GetBonds()
        if bond.GetOtherAtom(atom).GetAtomicNum() == 8 and bond.GetBondType() == Chem.BondType.DOUBLE
    )
    return double_o_count >= 2


def fragment_connector_class(fragment_smiles: str) -> str:
    atom = fragment_connector_atom(fragment_smiles)
    if atom is None:
        return "invalid"
    atomic_num = atom.GetAtomicNum()
    if atomic_num == 1:
        return "hydrogen"
    if atomic_num in {9, 17, 35, 53}:
        return "halogen"
    if atom_is_carbonyl_carbon(atom):
        return "carbonyl_c"
    if atom_is_sulfonyl_sulfur(atom):
        return "sulfonyl_s"
    if atomic_num == 6 and atom.GetIsAromatic():
        return "aryl_c"
    if atomic_num == 6:
        return "aliphatic_c"
    if atomic_num == 7:
        return "nitrogen"
    if atomic_num == 8:
        return "oxygen"
    if atomic_num == 16:
        return "sulfur"
    return f"atom_{atomic_num}"


def pharmacophore_group(fragment_name: str, fragment_smiles: str) -> str:
    name = fragment_name.lower()
    connector = fragment_connector_class(fragment_smiles)
    mol = Chem.MolFromSmiles(fragment_smiles)
    if mol is None:
        return "invalid"

    if connector == "hydrogen":
        return "hydrogen"
    if connector == "halogen":
        return "halogen"
    if any(token in name for token in ["so2", "sulfon", "soph", "some"]):
        return "sulfone_sulfonamide_sulfoxide"
    if any(token in name for token in ["con", "co2", "nhco", "carb", "boc"]):
        return "amide_ester_carbamate_urea"
    if any(token in name for token in ["pyrid", "pyraz", "imid", "tria", "oxa", "thia", "fur", "thioph", "ind", "quin", "benz"]):
        return "heteroaryl_or_fused_aryl"
    if any(token in name for token in ["morph", "piper", "azet", "pyrrol", "azep", "oxet", "thf", "diox", "tetrahydro"]):
        return "saturated_heterocycle"
    if any(token in name for token in ["ph", "tol"]):
        return "aryl"
    if any(token in name for token in ["cf3", "chf2", "ch2f", "ccl3", "fluoro", "chloro"]):
        return "halogenated_alkyl_or_aryl"
    if connector in {"oxygen", "sulfur"}:
        return "ether_thioether_alcohol"
    if connector == "nitrogen":
        return "amine_aniline"
    if connector in {"aliphatic_c", "aryl_c"}:
        if mol.HasSubstructMatch(Chem.MolFromSmarts("C#N")):
            return "nitrile"
        if mol.HasSubstructMatch(Chem.MolFromSmarts("C=O")):
            return "carbonyl"
        return "hydrophobic_carbon"
    return connector


def fragment_allowed_for_site(site_type: str, fragment_smiles: str) -> bool:
    connector = fragment_connector_class(fragment_smiles)
    if connector == "invalid":
        return False

    if site_type in {"aryl_c", "sp2_c"}:
        return connector in {
            "hydrogen",
            "halogen",
            "carbonyl_c",
            "sulfonyl_s",
            "aryl_c",
            "aliphatic_c",
            "nitrogen",
            "oxygen",
            "sulfur",
        }

    if site_type == "aliphatic_c":
        return connector in {
            "hydrogen",
            "halogen",
            "carbonyl_c",
            "sulfonyl_s",
            "aryl_c",
            "aliphatic_c",
            "nitrogen",
            "oxygen",
            "sulfur",
        }

    if site_type in {"amine_n", "amide_n", "aromatic_n"}:
        return connector in {"hydrogen", "carbonyl_c", "sulfonyl_s", "aryl_c", "aliphatic_c"}

    if site_type in {"hetero_o", "hetero_s"}:
        return connector in {"hydrogen", "carbonyl_c", "sulfonyl_s", "aryl_c", "aliphatic_c"}

    return connector not in {"invalid", "halogen"}


def murcko_core_smiles(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid start SMILES: {smiles}")
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if scaffold is None or scaffold.GetNumAtoms() == 0:
        raise ValueError("Could not extract a Murcko scaffold from the start molecule.")
    return Chem.MolToSmiles(scaffold, canonical=True)


def fixed_core_to_dummy_scaffold(start_smiles: str, core_smiles: str) -> str:
    parent = Chem.MolFromSmiles(start_smiles)
    core = Chem.MolFromSmiles(core_smiles)
    if parent is None:
        raise ValueError(f"Invalid start SMILES: {start_smiles}")
    if core is None:
        raise ValueError(f"Invalid core SMILES: {core_smiles}")

    matches = parent.GetSubstructMatches(core, uniquify=True)
    if not matches:
        raise ValueError(f"Core was not found in start molecule: {core_smiles}")
    match = max(matches, key=len)
    core_atom_set = set(match)

    editable = Chem.RWMol(core)
    parent_to_core = {parent_idx: core_idx for core_idx, parent_idx in enumerate(match)}
    site_num = 1
    for parent_idx in sorted(core_atom_set):
        parent_atom = parent.GetAtomWithIdx(parent_idx)
        external_neighbors = [n for n in parent_atom.GetNeighbors() if n.GetIdx() not in core_atom_set]
        for _neighbor in external_neighbors:
            dummy = Chem.Atom(0)
            dummy.SetAtomMapNum(site_num)
            dummy_idx = editable.AddAtom(dummy)
            editable.AddBond(parent_to_core[parent_idx], dummy_idx, Chem.BondType.SINGLE)
            site_num += 1

    if site_num == 1:
        raise ValueError("The fixed core has no external attachment points in the start molecule.")

    scaffold = editable.GetMol()
    Chem.SanitizeMol(scaffold)
    return Chem.MolToSmiles(scaffold, canonical=True)


def _single_dummy_with_neighbor(mol: Chem.Mol, site: Optional[int] = None) -> Tuple[int, int, Chem.BondType]:
    matches = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 0:
            continue
        if site is not None and atom.GetAtomMapNum() not in {0, site}:
            continue
        neighbors = list(atom.GetNeighbors())
        if len(neighbors) != 1:
            continue
        bond = mol.GetBondBetweenAtoms(atom.GetIdx(), neighbors[0].GetIdx())
        matches.append((atom.GetIdx(), neighbors[0].GetIdx(), bond.GetBondType()))
    if not matches:
        raise ValueError("No usable single-attachment dummy atom was found.")
    return matches[0]


def attach_fragment(
    scaffold_smiles: str, fragment_smiles: str, site: int, *, normalize_hydrogen: bool = False
) -> str:
    scaffold = Chem.MolFromSmiles(scaffold_smiles)
    fragment = Chem.MolFromSmiles(fragment_smiles)
    if scaffold is None:
        raise ValueError(f"Invalid scaffold SMILES: {scaffold_smiles}")
    if fragment is None:
        raise ValueError(f"Invalid fragment SMILES: {fragment_smiles}")

    scaffold_dummy = None
    for atom in scaffold.GetAtoms():
        if atom.GetAtomicNum() == 0 and atom.GetAtomMapNum() == site:
            scaffold_dummy = atom
            break
    if scaffold_dummy is None:
        raise ValueError(f"Site [*:{site}] was not found in scaffold.")

    scaffold_neighbors = list(scaffold_dummy.GetNeighbors())
    if len(scaffold_neighbors) != 1:
        raise ValueError(f"Site [*:{site}] must have exactly one neighbor.")
    scaffold_neighbor_idx = scaffold_neighbors[0].GetIdx()
    scaffold_bond = scaffold.GetBondBetweenAtoms(scaffold_dummy.GetIdx(), scaffold_neighbor_idx)

    frag_dummy_idx, frag_neighbor_idx, frag_bond_type = _single_dummy_with_neighbor(fragment)
    bond_type = scaffold_bond.GetBondType()
    if bond_type == Chem.BondType.UNSPECIFIED:
        bond_type = frag_bond_type if frag_bond_type != Chem.BondType.UNSPECIFIED else Chem.BondType.SINGLE

    offset = scaffold.GetNumAtoms()
    combined = Chem.CombineMols(scaffold, fragment)
    editable = Chem.RWMol(combined)
    editable.AddBond(scaffold_neighbor_idx, offset + frag_neighbor_idx, bond_type)

    for idx in sorted([scaffold_dummy.GetIdx(), offset + frag_dummy_idx], reverse=True):
        editable.RemoveAtom(idx)

    mol = editable.GetMol()
    Chem.SanitizeMol(mol)
    if normalize_hydrogen and fragment.GetAtomWithIdx(frag_neighbor_idx).GetAtomicNum() == 1:
        mol = Chem.RemoveHs(mol)
    return Chem.MolToSmiles(mol, canonical=True)


def load_fragments(path: Optional[str]) -> pd.DataFrame:
    if path is None:
        return pd.DataFrame(DEFAULT_FRAGMENTS, columns=["name", "smiles"])

    df = pd.read_csv(path)
    if "smiles" not in df.columns:
        raise ValueError("Fragment CSV must contain a 'smiles' column.")
    if "name" not in df.columns:
        df["name"] = [f"frag_{i}" for i in range(len(df))]
    return df


def split_filter_values(value: str) -> List[str]:
    return [x for x in re.split(r"[;|, ]+", str(value)) if x]


def fragments_for_site(
    fragments: pd.DataFrame,
    site: int,
    site_type: Optional[str] = None,
    site_filter: str = "auto",
) -> Iterable[Tuple[str, str]]:
    for _, row in fragments.iterrows():
        if "site" in fragments.columns and not pd.isna(row["site"]):
            allowed_sites = {int(x) for x in split_filter_values(row["site"])}
            if site not in allowed_sites:
                continue

        frag_smiles = str(row["smiles"])
        if site_type and "site_type" in fragments.columns and not pd.isna(row["site_type"]):
            allowed_site_types = set(split_filter_values(row["site_type"]))
            if site_type not in allowed_site_types:
                continue
        elif site_type and site_filter == "auto" and not fragment_allowed_for_site(site_type, frag_smiles):
            continue

        yield str(row["name"]), frag_smiles


@lru_cache(maxsize=2048)
def _fragment_identity(smiles: str) -> Optional[str]:
    """Compare single-attachment fragments independently of their site labels."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 0:
            atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, isomericSmiles=True)


def enumerate_candidates(
    scaffold_smiles: str,
    fragments: pd.DataFrame,
    max_candidates: int,
    site_filter: str = "auto",
    *,
    allow_empty: bool = False,
    original_fragments: Optional[Dict[int, str]] = None,
) -> pd.DataFrame:
    scaffold = Chem.MolFromSmiles(scaffold_smiles)
    if scaffold is None:
        raise ValueError(f"Invalid scaffold SMILES: {scaffold_smiles}")
    sites = dummy_sites(scaffold)
    if not sites:
        raise ValueError("Scaffold must contain mapped dummy sites, e.g. [*:1].")
    site_types = site_types_for_scaffold(scaffold_smiles)

    states = [(scaffold_smiles, {})]
    for site in sites:
        if not states:
            break
        options = list(fragments_for_site(fragments, site, site_types[site], site_filter))
        extended_cuts = original_fragments is not None
        if extended_cuts:
            original = _fragment_identity(original_fragments[site])
            options = [option for option in options if _fragment_identity(option[1]) != original]

        pairs = product(states, options)
        if extended_cuts and max_candidates > 0 and len(states) > 1:
            # Visit pairs by the sum of their positions in the two option lists.
            # This lets early options at both sites combine before spending the
            # budget on a long run of replacements at either site.
            pairs = (
                (states[index], options[total - index])
                for total in range(len(states) + len(options) - 1)
                for index in range(max(0, total - len(options) + 1), min(total + 1, len(states)))
            )

        next_states = []
        seen_smiles = set()
        for (current_smiles, assignment), (frag_name, frag_smiles) in pairs:
            try:
                candidate_smiles = attach_fragment(
                    current_smiles, frag_smiles, site, normalize_hydrogen=extended_cuts
                )
            except (ValueError, RuntimeError):
                continue
            if candidate_smiles in seen_smiles:
                continue
            seen_smiles.add(candidate_smiles)
            new_assignment = dict(assignment)
            new_assignment[str(site)] = frag_name
            next_states.append((candidate_smiles, new_assignment))
            if max_candidates > 0 and len(next_states) >= max_candidates:
                break
        states = next_states
        if not states and not allow_empty:
            raise RuntimeError(f"No valid candidates remained after filling site {site}.")

    rows = []
    seen = set()
    for smiles, assignment in states:
        if smiles in seen:
            continue
        seen.add(smiles)
        rows.append(
            {
                "uid": stable_uid(smiles),
                "smiles": smiles,
                "assignments": json.dumps(assignment, sort_keys=True),
                "site_types": json.dumps({str(k): v for k, v in site_types.items()}, sort_keys=True),
            }
        )
    return pd.DataFrame(rows, columns=["uid", "smiles", "assignments", "site_types"])


def enumerate_sampled_candidates(
    scaffold_smiles: str,
    fragments: pd.DataFrame,
    num_candidates: int,
    seed: int,
    site_filter: str = "auto",
) -> pd.DataFrame:
    scaffold = Chem.MolFromSmiles(scaffold_smiles)
    if scaffold is None:
        raise ValueError(f"Invalid scaffold SMILES: {scaffold_smiles}")
    sites = dummy_sites(scaffold)
    if not sites:
        raise ValueError("Scaffold must contain mapped dummy sites, e.g. [*:1].")
    site_types = site_types_for_scaffold(scaffold_smiles)

    rng = np.random.default_rng(seed)
    site_fragments = {
        site: list(fragments_for_site(fragments, site, site_types[site], site_filter))
        for site in sites
    }
    for site, options in site_fragments.items():
        if not options:
            raise RuntimeError(f"No fragments are available for site {site}.")

    rows = []
    seen_smiles = set()
    max_attempts = max(num_candidates * 50, 1000)
    for _attempt in range(max_attempts):
        current_smiles = scaffold_smiles
        assignment = {}
        valid = True
        for site in sites:
            frag_name, frag_smiles = site_fragments[site][int(rng.integers(len(site_fragments[site])))]
            try:
                current_smiles = attach_fragment(current_smiles, frag_smiles, site)
            except Exception:
                valid = False
                break
            assignment[str(site)] = frag_name
        if not valid or current_smiles in seen_smiles:
            continue
        seen_smiles.add(current_smiles)
        rows.append(
            {
                "uid": stable_uid(current_smiles),
                "smiles": current_smiles,
                "assignments": json.dumps(assignment, sort_keys=True),
                "site_types": json.dumps({str(k): v for k, v in site_types.items()}, sort_keys=True),
            }
        )
        if len(rows) >= num_candidates:
            break

    if not rows:
        raise RuntimeError("No valid sampled candidates could be generated.")
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class BricsScaffold:
    cut_atoms: str
    smiles: str
    original_fragments: Dict[int, str]


def _scaffold_for_cuts(
    mol: Chem.Mol,
    bond_indices: Sequence[int],
    parent_smiles: str,
    normalize_hydrogens: bool,
) -> Optional[Tuple[str, Dict[int, str]]]:
    site_numbers = list(range(1, len(bond_indices) + 1))
    try:
        cut = Chem.FragmentOnBonds(mol, bond_indices, dummyLabels=[(site, site) for site in site_numbers])
        parts = list(Chem.GetMolFrags(cut, asMols=True))
        if len(parts) != len(site_numbers) + 1:
            return None
        for part in parts:
            for atom in part.GetAtoms():
                if atom.GetAtomicNum() == 0:
                    atom.SetAtomMapNum(atom.GetIsotope())
                    atom.SetIsotope(0)
        if normalize_hydrogens:
            parts = [Chem.RemoveHs(part) if part.GetNumHeavyAtoms() else part for part in parts]

        # A double cut must leave a single connected core with both attachment sites.
        # For a single cut, prefer the larger side as in the original BRICS mode.
        parts.sort(key=lambda part: (-len(dummy_sites(part)), -part.GetNumHeavyAtoms(), Chem.MolToSmiles(part)))
        scaffold, *side_chains = parts
        if dummy_sites(scaffold) != site_numbers or any(len(dummy_sites(part)) != 1 for part in side_chains):
            return None
        originals = {
            dummy_sites(part)[0]: Chem.MolToSmiles(part, isomericSmiles=True)
            for part in side_chains
        }
        if sorted(originals) != site_numbers:
            return None

        scaffold_smiles = Chem.MolToSmiles(scaffold, isomericSmiles=True)
        rebuilt = scaffold_smiles
        for site in site_numbers:
            rebuilt = attach_fragment(rebuilt, originals[site], site, normalize_hydrogen=normalize_hydrogens)
        if rebuilt == parent_smiles:
            return scaffold_smiles, originals
    except (ValueError, RuntimeError):
        # A cut that fails sanitization or cannot reproduce the lead is unusable.
        return None
    return None


def brics_replacement_scaffolds(
    start_smiles: str,
    *,
    max_cuts: int = 1,
    hydrogen_sites: bool = False,
    all_single_bonds: bool = False,
) -> List[BricsScaffold]:
    """Search for compatible one- or two-site replacement scaffolds."""
    if max_cuts not in {1, 2}:
        raise ValueError("The automatic cut limit must be 1 or 2.")
    parent = Chem.MolFromSmiles(start_smiles)
    if parent is None or len(Chem.GetMolFrags(parent)) != 1 or any(a.GetAtomicNum() == 0 for a in parent.GetAtoms()):
        raise ValueError("BRICS mode needs one fully specified start molecule without dummy sites.")

    parent_smiles = Chem.MolToSmiles(parent, isomericSmiles=True)
    if all_single_bonds:
        bond_atoms = [
            (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
            for bond in parent.GetBonds()
            if not bond.IsInRing() and bond.GetBeginAtom().GetAtomicNum() > 1 and bond.GetEndAtom().GetAtomicNum() > 1
        ]
    else:
        bond_atoms = [atoms for atoms, _ in sorted(BRICS.FindBRICSBonds(parent))]
    cuts = []
    for first, second in bond_atoms:
        bond = parent.GetBondBetweenAtoms(first, second)
        if bond.GetBondType() == Chem.BondType.SINGLE:
            cuts.append((f"{first}-{second}", bond.GetIdx()))

    hydrogen_anchors = []
    if hydrogen_sites:
        hydrogen_anchors = [
            atom.GetIdx() for atom in parent.GetAtoms()
            if atom.GetFormalCharge() == 0 and atom.GetTotalNumHs() > 0
            and (atom.GetAtomicNum() in {7, 8, 16} or atom.GetAtomicNum() == 6 and atom.GetIsAromatic())
        ]
    mol = Chem.AddHs(parent, onlyOnAtoms=hydrogen_anchors) if hydrogen_anchors else parent
    for index in hydrogen_anchors:
        anchor = mol.GetAtomWithIdx(index)
        hydrogen = next(neighbor for neighbor in anchor.GetNeighbors() if neighbor.GetIdx() >= parent.GetNumAtoms())
        cuts.append((f"{index}-H", mol.GetBondBetweenAtoms(index, hydrogen.GetIdx()).GetIdx()))

    scaffolds = []
    for size in range(1, max_cuts + 1):
        for cut_set in combinations(cuts, size):
            labels, indices = zip(*cut_set)
            result = _scaffold_for_cuts(mol, indices, parent_smiles, bool(hydrogen_anchors))
            if result is not None:
                scaffold, originals = result
                scaffolds.append(BricsScaffold(";".join(labels), scaffold, originals))
    if not scaffolds:
        if not hydrogen_sites and not all_single_bonds and max_cuts == 1:
            raise ValueError("No compatible BRICS single-bond cuts retained the start molecule on reassembly.")
        raise ValueError("No compatible automatic cuts retained the start molecule on reassembly.")
    return scaffolds


def brics_one_cut_scaffolds(start_smiles: str) -> List[Tuple[str, str]]:
    """Return the original one-cut result format for existing callers."""
    return [(cut.cut_atoms, cut.smiles) for cut in brics_replacement_scaffolds(start_smiles)]


def enumerate_brics_candidates(
    start_smiles: str,
    fragments: pd.DataFrame,
    max_candidates: int,
    site_filter: str = "auto",
    *,
    sample: bool = False,
    seed: int = 42,
    max_cuts: int = 1,
    hydrogen_sites: bool = False,
    all_single_bonds: bool = False,
) -> pd.DataFrame:
    scaffolds = brics_replacement_scaffolds(
        start_smiles, max_cuts=max_cuts, hydrogen_sites=hydrogen_sites, all_single_bonds=all_single_bonds
    )
    parent_smiles = Chem.MolToSmiles(Chem.MolFromSmiles(start_smiles), isomericSmiles=True)
    extended_cuts = max_cuts > 1 or hydrogen_sites or all_single_bonds
    pool_limit = 0
    if extended_cuts:
        # Symmetry can produce the same scaffold and original side chains from
        # several cut sets. First-match provenance is enough for candidate ranking.
        unique_scaffolds = {}
        for cut in scaffolds:
            key = (cut.smiles, tuple(sorted(cut.original_fragments.items())))
            unique_scaffolds.setdefault(key, cut)
        scaffolds = list(unique_scaffolds.values())
        if max_candidates > 0:
            pool_limit = (max_candidates + len(scaffolds) - 1) // len(scaffolds)
            if sample:
                fragments = fragments.sample(frac=1, random_state=seed)

    pools = []
    for cut in scaffolds:
        pool = enumerate_candidates(
            cut.smiles, fragments, pool_limit, site_filter, allow_empty=True,
            original_fragments=cut.original_fragments if extended_cuts else None,
        )
        pool = pool.loc[pool["smiles"] != parent_smiles].reset_index(drop=True)
        pools.append(pool.assign(brics_bond_atoms=cut.cut_atoms, brics_scaffold=cut.smiles))

    # Interleave scaffold pools before applying the global output cap.
    candidates = pd.concat(pools).sort_index(kind="stable").drop_duplicates(subset="smiles")
    if candidates.empty:
        raise RuntimeError("No BRICS replacement produced a valid candidate distinct from the start molecule.")
    if sample:
        candidates = candidates.sample(frac=1, random_state=seed)
    if max_candidates > 0:
        candidates = candidates.head(max_candidates)
    return candidates.reset_index(drop=True)


def build_data_list(
    candidates: pd.DataFrame,
    cache_dir: str,
    num_confs: int,
    top_k_confs: int,
    timeout: int,
) -> Tuple[List, List[str]]:
    os.makedirs(cache_dir, exist_ok=True)
    data_list = []
    failed = []

    for _, row in candidates.iterrows():
        uid = str(row["uid"])
        smiles = str(row["smiles"])
        cached_sdf_path = os.path.join(cache_dir, f"{uid}.sdf")
        mols = read_sdf_mols(cached_sdf_path) if os.path.exists(cached_sdf_path) else []
        if not mols:
            mols = generate_conformers_safe(
                smiles,
                num_confs,
                top_k_confs,
                timeout,
            )
            if mols:
                save_mols_to_sdf(mols, cached_sdf_path, uid, smiles)
        if not mols:
            failed.append(uid)
            continue
        for mol in mols:
            data = mol_to_pyg_data(mol, uid=uid)
            if data is not None:
                data_list.append(data)
    return data_list, failed


def generate_conformers_direct(smiles: str, num_confs: int, top_k: int) -> List[Chem.Mol]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    try:
        Chem.SanitizeMol(mol)
        mol = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        conf_ids = AllChem.EmbedMultipleConfs(mol, numConfs=num_confs, params=params)
        if not conf_ids:
            return []
        res = AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=500, nonBondedThresh=100.0)
        energies = []
        for idx, (not_converged, energy) in enumerate(res):
            if not_converged == 0:
                energies.append((idx, energy))
        if not energies:
            energies = [(idx, 0.0) for idx, _conf_id in enumerate(conf_ids)]
        energies.sort(key=lambda x: x[1])
        kept_mols = []
        for idx, _energy in energies[:top_k]:
            new_mol = Chem.Mol(mol)
            new_mol.RemoveAllConformers()
            new_mol.AddConformer(mol.GetConformer(idx), assignId=True)
            kept_mols.append(new_mol)
        return kept_mols
    except Exception:
        return []


def generate_conformers_safe(smiles: str, num_confs: int, top_k: int, timeout: int) -> List[Chem.Mol]:
    _ = timeout
    return generate_conformers_direct(smiles, num_confs=num_confs, top_k=top_k)


def predict_candidates(
    candidates: pd.DataFrame,
    terms: Sequence[ObjectiveTerm],
    ckpt_dir: str,
    conf_json: str,
    cache_dir: str,
    device: torch.device,
    num_confs: int,
    top_k_confs: int,
    timeout: int,
    batch_size: int,
    apply_postprocess: bool,
) -> pd.DataFrame:
    data_list, failed = build_data_list(candidates, cache_dir, num_confs, top_k_confs, timeout)
    if not data_list:
        raise RuntimeError("No candidate conformers could be generated.")

    result = candidates.copy()
    if failed:
        result = result[~result["uid"].isin(failed)].copy()

    loader = DataLoader(data_list, batch_size=batch_size, shuffle=False)
    for task_class in sorted({term.task_class for term in terms}):
        loaded = load_model_for_task(task_class, ckpt_dir, conf_json, device)
        pred_df = predict(
            loaded.model,
            loader,
            device,
            loaded.is_reg,
            loaded.task_names,
            loaded.mean,
            loaded.std,
        )
        if apply_postprocess:
            pred_df = post_process_predictions(pred_df)

        keep_names = [term.task_name for term in terms if term.task_class == task_class]
        rename = {name: f"{task_class}:{name}" for name in keep_names}
        pred_df = pred_df[["uid"] + keep_names].rename(columns=rename)
        result = result.merge(pred_df, on="uid", how="inner")

    return result


def term_utility(values: pd.Series, term: ObjectiveTerm) -> pd.Series:
    if term.mode == "up":
        return values.astype(float)
    if term.mode == "down":
        return -values.astype(float)
    if term.mode == "target":
        return -(values.astype(float) - float(term.target)).abs()
    if term.mode == "range":
        vals = values.astype(float)
        below = (float(term.low) - vals).clip(lower=0)
        above = (vals - float(term.high)).clip(lower=0)
        return -(below + above)
    raise ValueError(f"Unknown objective mode: {term.mode}")


def add_scores(df: pd.DataFrame, terms: Sequence[ObjectiveTerm], zscore: bool) -> pd.DataFrame:
    scored = df.copy()
    score = np.zeros(len(scored), dtype=float)
    for term in terms:
        utility = term_utility(scored[term.column], term)
        scored[f"utility:{term.column}"] = utility
        if zscore and len(utility) > 1:
            std = float(utility.std(ddof=0))
            if std > 1e-12:
                utility = (utility - float(utility.mean())) / std
        score += float(term.weight) * utility.to_numpy(dtype=float)
    scored["score"] = score
    return scored.sort_values("score", ascending=False).reset_index(drop=True)


def _pareto_values(df: pd.DataFrame, terms: Sequence[ObjectiveTerm]) -> np.ndarray:
    columns = [f"utility:{term.column}" for term in terms]
    values = df[columns].to_numpy(dtype=float)
    return np.nan_to_num(values, nan=-np.inf, posinf=np.inf, neginf=-np.inf)


def pareto_fronts(values: np.ndarray, eps: float = 1e-12) -> List[List[int]]:
    n = values.shape[0]
    if n == 0:
        return []

    domination_counts = np.zeros(n, dtype=int)
    dominated_by: List[np.ndarray] = []

    for idx in range(n):
        dominates = np.all(values[idx] >= values - eps, axis=1) & np.any(values[idx] > values + eps, axis=1)
        dominated_by.append(np.flatnonzero(dominates))
        dominated = np.all(values >= values[idx] - eps, axis=1) & np.any(values > values[idx] + eps, axis=1)
        domination_counts[idx] = int(np.count_nonzero(dominated))

    current_front = np.flatnonzero(domination_counts == 0).tolist()
    fronts = []
    ranked = np.zeros(n, dtype=bool)

    while current_front:
        fronts.append(current_front)
        next_front = []
        for idx in current_front:
            if ranked[idx]:
                continue
            ranked[idx] = True
            for dominated_idx in dominated_by[idx]:
                domination_counts[dominated_idx] -= 1
                if domination_counts[dominated_idx] == 0 and not ranked[dominated_idx]:
                    next_front.append(int(dominated_idx))
        current_front = sorted(set(next_front))

    if not np.all(ranked):
        fronts.append(np.flatnonzero(~ranked).tolist())
    return fronts


def crowding_distance(values: np.ndarray, front: Sequence[int]) -> Dict[int, float]:
    if not front:
        return {}
    if len(front) <= 2:
        return {idx: float("inf") for idx in front}

    front_values = values[list(front)]
    distances = np.zeros(len(front), dtype=float)
    num_objectives = values.shape[1]

    for obj_idx in range(num_objectives):
        order = np.argsort(front_values[:, obj_idx])
        distances[order[0]] = float("inf")
        distances[order[-1]] = float("inf")
        low = front_values[order[0], obj_idx]
        high = front_values[order[-1], obj_idx]
        span = high - low
        if abs(span) <= 1e-12:
            continue
        for pos in range(1, len(front) - 1):
            if np.isinf(distances[order[pos]]):
                continue
            prev_value = front_values[order[pos - 1], obj_idx]
            next_value = front_values[order[pos + 1], obj_idx]
            distances[order[pos]] += float((next_value - prev_value) / span)

    return {int(idx): float(distance) for idx, distance in zip(front, distances)}


def add_pareto_columns(df: pd.DataFrame, terms: Sequence[ObjectiveTerm]) -> pd.DataFrame:
    ranked = df.copy()
    values = _pareto_values(ranked, terms)
    fronts = pareto_fronts(values)
    ranks = np.full(len(ranked), fill_value=-1, dtype=int)
    distances = np.zeros(len(ranked), dtype=float)

    for rank, front in enumerate(fronts, start=1):
        for idx in front:
            ranks[idx] = rank
        for idx, distance in crowding_distance(values, front).items():
            distances[idx] = distance

    ranked["pareto_rank"] = ranks
    ranked["pareto_front"] = ranks == 1
    ranked["pareto_crowding_distance"] = distances
    return ranked


def sort_candidates(df: pd.DataFrame, selection: str) -> pd.DataFrame:
    if selection == "weighted":
        return df.sort_values("score", ascending=False).reset_index(drop=True)
    if selection == "pareto":
        return (
            df.sort_values(
                ["pareto_rank", "pareto_crowding_distance", "score"],
                ascending=[True, False, False],
            )
            .reset_index(drop=True)
        )
    raise ValueError(f"Unknown selection mode: {selection}")


def tensor_task_value(
    output: torch.Tensor,
    loaded: LoadedTaskModel,
    term: ObjectiveTerm,
    apply_postprocess: bool,
) -> torch.Tensor:
    idx = loaded.task_names.index(term.task_name)
    value = output[:, idx].mean()
    if not loaded.is_reg:
        value = torch.sigmoid(value)
        if apply_postprocess and term.task_name in INVERT_CLASSIFICATION_TASKS:
            value = 1.0 - value
    elif apply_postprocess and term.task_name == "Fu":
        value = torch.pow(torch.tensor(10.0, device=value.device), -value) * 100.0
    return value


def tensor_utility(value: torch.Tensor, term: ObjectiveTerm) -> torch.Tensor:
    if term.mode == "up":
        return value
    if term.mode == "down":
        return -value
    if term.mode == "target":
        return -torch.abs(value - float(term.target))
    if term.mode == "range":
        below = torch.relu(torch.tensor(float(term.low), device=value.device) - value)
        above = torch.relu(value - torch.tensor(float(term.high), device=value.device))
        return -(below + above)
    raise ValueError(f"Unknown objective mode: {term.mode}")


def embedding_saliency(
    smiles: str,
    terms: Sequence[ObjectiveTerm],
    ckpt_dir: str,
    conf_json: str,
    cache_dir: str,
    device: torch.device,
    num_confs: int,
    top_k_confs: int,
    timeout: int,
    apply_postprocess: bool,
) -> pd.DataFrame:
    uid = stable_uid(smiles, prefix="saliency")
    os.makedirs(cache_dir, exist_ok=True)
    cached_sdf_path = os.path.join(cache_dir, f"{uid}.sdf")
    mols = read_sdf_mols(cached_sdf_path) if os.path.exists(cached_sdf_path) else []
    if not mols:
        mols = generate_conformers_safe(smiles, num_confs, top_k_confs, timeout)
        if mols:
            save_mols_to_sdf(mols, cached_sdf_path, uid, smiles)
    if not mols:
        raise RuntimeError("Could not generate conformers for saliency input.")

    first_mol = mols[0]
    atom_symbols = [atom.GetSymbol() for atom in first_mol.GetAtoms()]
    saliency = np.zeros(len(atom_symbols), dtype=float)

    terms_by_class: Dict[str, List[ObjectiveTerm]] = {}
    for term in terms:
        terms_by_class.setdefault(term.task_class, []).append(term)

    for task_class, class_terms in terms_by_class.items():
        loaded = load_model_for_task(task_class, ckpt_dir, conf_json, device)
        captured = {}

        def capture_embedding(_module, _inputs, output):
            output.retain_grad()
            captured["embedding"] = output

        handle = loaded.model.embedding.register_forward_hook(capture_embedding)
        try:
            for mol in mols:
                data = mol_to_pyg_data(mol, uid=uid)
                if data is None:
                    continue
                batch = Batch.from_data_list([data]).to(device)
                loaded.model.zero_grad(set_to_none=True)
                captured.clear()
                output = loaded.model(batch, loaded.mean, loaded.std)
                objective = torch.tensor(0.0, device=device)
                for term in class_terms:
                    value = tensor_task_value(output, loaded, term, apply_postprocess)
                    objective = objective + float(term.weight) * tensor_utility(value, term)
                objective.backward()
                grad = captured["embedding"].grad.detach().norm(dim=1).cpu().numpy()
                saliency[: len(grad)] += grad
        finally:
            handle.remove()

    saliency = saliency / max(1, len(mols))
    rows = []
    for idx, (symbol, value) in enumerate(zip(atom_symbols, saliency)):
        atom = first_mol.GetAtomWithIdx(idx)
        rows.append(
            {
                "atom_idx": idx,
                "symbol": symbol,
                "atomic_num": atom.GetAtomicNum(),
                "is_heavy_atom": atom.GetAtomicNum() > 1,
                "saliency": float(value),
            }
        )
    return pd.DataFrame(rows).sort_values("saliency", ascending=False).reset_index(drop=True)


def substituent_atom_indices(parent: Chem.Mol, start_idx: int, core_atom_set: set) -> List[int]:
    visited = set()
    stack = [start_idx]
    while stack:
        idx = stack.pop()
        if idx in visited or idx in core_atom_set:
            continue
        visited.add(idx)
        atom = parent.GetAtomWithIdx(idx)
        for neighbor in atom.GetNeighbors():
            neighbor_idx = neighbor.GetIdx()
            if neighbor_idx not in visited and neighbor_idx not in core_atom_set:
                stack.append(neighbor_idx)
    return sorted(visited)


def core_site_saliency(
    start_smiles: str,
    core_smiles: str,
    saliency_df: pd.DataFrame,
) -> pd.DataFrame:
    parent = Chem.MolFromSmiles(start_smiles)
    core = Chem.MolFromSmiles(core_smiles)
    if parent is None:
        raise ValueError(f"Invalid start SMILES: {start_smiles}")
    if core is None:
        raise ValueError(f"Invalid core SMILES: {core_smiles}")

    matches = parent.GetSubstructMatches(core, uniquify=True)
    if not matches:
        raise ValueError(f"Core was not found in start molecule: {core_smiles}")
    match = max(matches, key=len)
    core_atom_set = set(match)
    parent_to_core = {parent_idx: core_idx for core_idx, parent_idx in enumerate(match)}
    saliency_by_atom = {
        int(row["atom_idx"]): float(row["saliency"])
        for _, row in saliency_df.iterrows()
    }

    rows = []
    site_num = 1
    for parent_idx in sorted(core_atom_set):
        parent_atom = parent.GetAtomWithIdx(parent_idx)
        external_neighbors = [n for n in parent_atom.GetNeighbors() if n.GetIdx() not in core_atom_set]
        for neighbor in external_neighbors:
            substituent_atoms = substituent_atom_indices(parent, neighbor.GetIdx(), core_atom_set)
            substituent_values = [saliency_by_atom.get(idx, 0.0) for idx in substituent_atoms]
            anchor_saliency = saliency_by_atom.get(parent_idx, 0.0)
            boundary_saliency = saliency_by_atom.get(neighbor.GetIdx(), 0.0)
            substituent_sum = float(np.sum(substituent_values)) if substituent_values else 0.0
            substituent_mean = float(np.mean(substituent_values)) if substituent_values else 0.0
            substituent_max = float(np.max(substituent_values)) if substituent_values else 0.0
            rows.append(
                {
                    "site": site_num,
                    "core_atom_idx": parent_to_core[parent_idx],
                    "parent_anchor_atom_idx": parent_idx,
                    "anchor_symbol": parent_atom.GetSymbol(),
                    "attachment_atom_idx": neighbor.GetIdx(),
                    "attachment_symbol": neighbor.GetSymbol(),
                    "anchor_saliency": anchor_saliency,
                    "attachment_saliency": boundary_saliency,
                    "substituent_sum_saliency": substituent_sum,
                    "substituent_mean_saliency": substituent_mean,
                    "substituent_max_saliency": substituent_max,
                    "site_saliency": anchor_saliency + boundary_saliency,
                    "substituent_atom_indices": json.dumps(substituent_atoms),
                }
            )
            site_num += 1

    if not rows:
        raise ValueError("No external attachment sites were found for this core.")
    return pd.DataFrame(rows).sort_values("site_saliency", ascending=False).reset_index(drop=True)


def write_default_fragments(path: str) -> None:
    ensure_parent_dir(path)
    df = pd.DataFrame(DEFAULT_FRAGMENTS, columns=["name", "smiles"])
    df["connector_class"] = df["smiles"].map(fragment_connector_class)
    df["pharmacophore_group"] = [
        pharmacophore_group(name, smiles) for name, smiles in zip(df["name"], df["smiles"])
    ]
    df.to_csv(path, index=False)


def ensure_parent_dir(path: str) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fixed-scaffold ADMET inverse optimization by fragment enumeration and model scoring."
    )
    parser.add_argument("--scaffold", type=str, help="Scaffold SMILES with mapped dummy sites, e.g. [*:1].")
    parser.add_argument("--start_smiles", type=str, help="Fully specified start molecule for automatic cuts or saliency.")
    parser.add_argument("--core_smiles", type=str, help="User-friendly fixed core SMILES found inside --start_smiles.")
    parser.add_argument(
        "--core_mode",
        choices=["murcko", "brics"],
        help="Derive a Murcko core or enumerate automatic replacement sites from --start_smiles.",
    )
    parser.add_argument(
        "--brics_max_cuts", type=int, choices=[1, 2], default=1,
        help="Maximum number of sites changed in one candidate in BRICS mode.",
    )
    parser.add_argument(
        "--brics_hydrogen_sites", action="store_true",
        help="Also allow substitution at neutral N-H, O-H, S-H, and aromatic C-H sites in BRICS mode.",
    )
    parser.add_argument(
        "--brics_all_single_bonds", action="store_true",
        help="Consider all non-ring single bonds between heavy atoms in BRICS mode.",
    )
    parser.add_argument("--fragments_csv", type=str, help="CSV with columns smiles,name and optional site.")
    parser.add_argument("--write_default_fragments", type=str, help="Write the built-in fragment library to CSV and exit.")
    parser.add_argument(
        "--objective",
        type=str,
        required=False,
        help=(
            "Comma-separated objective terms. Examples: "
            "absorption_cla:BBB=up:1,toxicity_cla:hERG_Blockers=down:2,pcp_reg:logS=up:0.5"
        ),
    )
    parser.add_argument("--ckpt_dir", type=str, default=abs_path + "/ckpt/best_models_all")
    parser.add_argument("--conf_json", type=str, default=abs_path + "/config/config.json")
    parser.add_argument("--cache_dir", type=str, default=script_dir + "/inverse_conformers_cache")
    parser.add_argument("--output", type=str, default=script_dir + "/inverse_optimization_results.csv")
    parser.add_argument("--saliency_output", type=str, default=script_dir + "/inverse_saliency.csv")
    parser.add_argument("--num_confs", type=int, default=10)
    parser.add_argument("--top_k_confs", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_candidates", type=int, default=5000)
    parser.add_argument("--sample_candidates", action="store_true", help="Randomly sample fragment combinations.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--site_filter",
        choices=sorted(SITE_FILTER_CHOICES),
        default="auto",
        help="Filter fragments by the chemical environment of each attachment site.",
    )
    parser.add_argument("--top_n", type=int, default=100)
    parser.add_argument("--enumerate_only", action="store_true", help="Write generated candidates without running LiTEN.")
    parser.add_argument("--no_postprocess", action="store_true", help="Use raw model outputs except classification sigmoid.")
    parser.add_argument("--no_zscore", action="store_true", help="Do not z-score each objective utility before summing.")
    parser.add_argument(
        "--selection",
        choices=["pareto", "weighted"],
        default="pareto",
        help="Rank candidates by Pareto front/crowding distance or by weighted summed score.",
    )
    parser.add_argument(
        "--site_saliency_output",
        type=str,
        default=script_dir + "/inverse_core_site_saliency.csv",
        help="CSV path for fixed-core attachment site saliency when --start_smiles and a core are provided.",
    )
    parser.add_argument("--no_site_saliency", action="store_true", help="Do not write fixed-core site saliency CSV.")
    args = parser.parse_args()

    if args.write_default_fragments:
        write_default_fragments(args.write_default_fragments)
        print(f"Wrote default fragment library: {args.write_default_fragments}")
        return

    brics_mode = args.core_mode == "brics"
    if brics_mode and (not args.start_smiles or args.scaffold or args.core_smiles):
        parser.error("--core_mode brics requires --start_smiles and derives its own scaffolds.")
    if not brics_mode and (args.brics_max_cuts != 1 or args.brics_hydrogen_sites or args.brics_all_single_bonds):
        parser.error("Automatic cut options require --core_mode brics.")

    if not args.enumerate_only:
        if not args.objective:
            raise ValueError("--objective is required for LiTEN scoring.")
        terms = parse_objective(args.objective)
        task_dict = load_task_dict(args.conf_json)
        validate_objective_terms(terms, task_dict)
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        apply_postprocess = not args.no_postprocess

    resolved_core_smiles = args.core_smiles
    if args.start_smiles and args.core_mode == "murcko":
        resolved_core_smiles = murcko_core_smiles(args.start_smiles)
        print(f"Murcko core: {resolved_core_smiles}")

    if args.start_smiles and not args.enumerate_only and not brics_mode:
        saliency_df = embedding_saliency(
            args.start_smiles,
            terms,
            args.ckpt_dir,
            args.conf_json,
            args.cache_dir,
            device,
            args.num_confs,
            args.top_k_confs,
            args.timeout,
            apply_postprocess,
        )
        ensure_parent_dir(args.saliency_output)
        saliency_df.to_csv(args.saliency_output, index=False)
        print(f"Saved atom embedding saliency: {args.saliency_output}")
        print(saliency_df.head(20).to_string(index=False))

        if resolved_core_smiles and not args.no_site_saliency:
            site_df = core_site_saliency(args.start_smiles, resolved_core_smiles, saliency_df)
            ensure_parent_dir(args.site_saliency_output)
            site_df.to_csv(args.site_saliency_output, index=False)
            print(f"Saved fixed-core site saliency: {args.site_saliency_output}")
            print(site_df.head(20).to_string(index=False))

    scaffold_smiles = args.scaffold
    if scaffold_smiles is None and args.start_smiles and resolved_core_smiles:
        scaffold_smiles = fixed_core_to_dummy_scaffold(args.start_smiles, resolved_core_smiles)
        print(f"Generated fixed-core scaffold: {scaffold_smiles}")

    if args.enumerate_only and not (scaffold_smiles or brics_mode):
        parser.error("--enumerate_only needs --scaffold or --start_smiles with a core.")

    if scaffold_smiles or brics_mode:
        fragments = load_fragments(args.fragments_csv)
        if brics_mode:
            candidates = enumerate_brics_candidates(
                args.start_smiles, fragments, args.max_candidates, args.site_filter,
                sample=args.sample_candidates, seed=args.seed,
                max_cuts=args.brics_max_cuts, hydrogen_sites=args.brics_hydrogen_sites,
                all_single_bonds=args.brics_all_single_bonds,
            )
        elif args.sample_candidates:
            candidates = enumerate_sampled_candidates(
                scaffold_smiles,
                fragments,
                args.max_candidates,
                args.seed,
                args.site_filter,
            )
        else:
            candidates = enumerate_candidates(scaffold_smiles, fragments, args.max_candidates, args.site_filter)
        print(f"Generated {len(candidates)} candidate molecules.")
        if args.enumerate_only:
            ensure_parent_dir(args.output)
            candidates.to_csv(args.output, index=False)
            print(f"Saved generated candidates: {args.output}")
            return

        predicted = predict_candidates(
            candidates,
            terms,
            args.ckpt_dir,
            args.conf_json,
            args.cache_dir,
            device,
            args.num_confs,
            args.top_k_confs,
            args.timeout,
            args.batch_size,
            apply_postprocess,
        )
        scored = add_scores(predicted, terms, zscore=not args.no_zscore)
        scored = add_pareto_columns(scored, terms)
        scored = sort_candidates(scored, args.selection)
        if args.top_n > 0:
            scored = scored.head(args.top_n)
        ensure_parent_dir(args.output)
        scored.to_csv(args.output, index=False)
        print(f"Saved ranked candidates: {args.output}")
        display_columns = [
            "pareto_rank",
            "pareto_front",
            "pareto_crowding_distance",
            "score",
            "smiles",
            "assignments",
        ] + [term.column for term in terms]
        print(scored[display_columns].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
