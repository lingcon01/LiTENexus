"""Pure chemical operations copied from the archived LiTEN-opt source.
The assembly/compatibility functions are unchanged; model code is not imported.
See vendor_provenance.json for original checksums.
"""
from __future__ import annotations
import hashlib
import re
from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Tuple
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdChemReactions
from rdkit.Chem.Scaffolds import MurckoScaffold
HYDROGEN = -1
NETWORK_CUT = rdChemReactions.ReactionFromSmarts("[!#0;R:1]-!@[!#0:2]>>[*:1]-[#0].[#0]-[*:2]")


def _dummy_site_neighbor(mol: Chem.Mol, site: int) -> Chem.Atom:
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 0 and atom.GetAtomMapNum() == site:
            neighbors = list(atom.GetNeighbors())
            if len(neighbors) != 1:
                raise ValueError(f'Site [*:{site}] must have exactly one neighbor.')
            return neighbors[0]
    raise ValueError(f'Site [*:{site}] was not found.')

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

def _single_dummy_with_neighbor(mol: Chem.Mol, site: Optional[int]=None) -> Tuple[int, int, Chem.BondType]:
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
        raise ValueError('No usable single-attachment dummy atom was found.')
    return matches[0]

def atom_has_carbonyl_neighbor(atom: Chem.Atom) -> bool:
    for neighbor in atom.GetNeighbors():
        if neighbor.GetAtomicNum() != 6:
            continue
        for bond in neighbor.GetBonds():
            other = bond.GetOtherAtom(neighbor)
            if other.GetAtomicNum() == 8 and bond.GetBondType() == Chem.BondType.DOUBLE:
                return True
    return False

def atom_is_carbonyl_carbon(atom: Chem.Atom) -> bool:
    if atom.GetAtomicNum() != 6:
        return False
    return any((bond.GetOtherAtom(atom).GetAtomicNum() == 8 and bond.GetBondType() == Chem.BondType.DOUBLE for bond in atom.GetBonds()))

def atom_is_sulfonyl_sulfur(atom: Chem.Atom) -> bool:
    if atom.GetAtomicNum() != 16:
        return False
    double_o_count = sum((1 for bond in atom.GetBonds() if bond.GetOtherAtom(atom).GetAtomicNum() == 8 and bond.GetBondType() == Chem.BondType.DOUBLE))
    return double_o_count >= 2

def attach_fragment(scaffold_smiles: str, fragment_smiles: str, site: int, *, normalize_hydrogen: bool=False) -> str:
    scaffold = Chem.MolFromSmiles(scaffold_smiles)
    fragment = Chem.MolFromSmiles(fragment_smiles)
    if scaffold is None:
        raise ValueError(f'Invalid scaffold SMILES: {scaffold_smiles}')
    if fragment is None:
        raise ValueError(f'Invalid fragment SMILES: {fragment_smiles}')
    scaffold_dummy = None
    for atom in scaffold.GetAtoms():
        if atom.GetAtomicNum() == 0 and atom.GetAtomMapNum() == site:
            scaffold_dummy = atom
            break
    if scaffold_dummy is None:
        raise ValueError(f'Site [*:{site}] was not found in scaffold.')
    scaffold_neighbors = list(scaffold_dummy.GetNeighbors())
    if len(scaffold_neighbors) != 1:
        raise ValueError(f'Site [*:{site}] must have exactly one neighbor.')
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

def dummy_sites(mol: Chem.Mol) -> List[int]:
    sites = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 0 and atom.GetAtomMapNum() > 0:
            sites.append(atom.GetAtomMapNum())
    return sorted(set(sites))

def fragment_allowed_for_site(site_type: str, fragment_smiles: str) -> bool:
    connector = fragment_connector_class(fragment_smiles)
    if connector == 'invalid':
        return False
    if site_type in {'aryl_c', 'sp2_c'}:
        return connector in {'hydrogen', 'halogen', 'carbonyl_c', 'sulfonyl_s', 'aryl_c', 'aliphatic_c', 'nitrogen', 'oxygen', 'sulfur'}
    if site_type == 'aliphatic_c':
        return connector in {'hydrogen', 'halogen', 'carbonyl_c', 'sulfonyl_s', 'aryl_c', 'aliphatic_c', 'nitrogen', 'oxygen', 'sulfur'}
    if site_type in {'amine_n', 'amide_n', 'aromatic_n'}:
        return connector in {'hydrogen', 'carbonyl_c', 'sulfonyl_s', 'aryl_c', 'aliphatic_c'}
    if site_type in {'hetero_o', 'hetero_s'}:
        return connector in {'hydrogen', 'carbonyl_c', 'sulfonyl_s', 'aryl_c', 'aliphatic_c'}
    return connector not in {'invalid', 'halogen'}

def fragment_connector_atom(fragment_smiles: str) -> Optional[Chem.Atom]:
    mol = Chem.MolFromSmiles(fragment_smiles)
    if mol is None:
        return None
    _dummy_idx, neighbor_idx, _bond_type = _single_dummy_with_neighbor(mol)
    return mol.GetAtomWithIdx(neighbor_idx)

def fragment_connector_class(fragment_smiles: str) -> str:
    atom = fragment_connector_atom(fragment_smiles)
    if atom is None:
        return 'invalid'
    atomic_num = atom.GetAtomicNum()
    if atomic_num == 1:
        return 'hydrogen'
    if atomic_num in {9, 17, 35, 53}:
        return 'halogen'
    if atom_is_carbonyl_carbon(atom):
        return 'carbonyl_c'
    if atom_is_sulfonyl_sulfur(atom):
        return 'sulfonyl_s'
    if atomic_num == 6 and atom.GetIsAromatic():
        return 'aryl_c'
    if atomic_num == 6:
        return 'aliphatic_c'
    if atomic_num == 7:
        return 'nitrogen'
    if atomic_num == 8:
        return 'oxygen'
    if atomic_num == 16:
        return 'sulfur'
    return f'atom_{atomic_num}'

def fragments_for_site(fragments: pd.DataFrame, site: int, site_type: Optional[str]=None, site_filter: str='auto') -> Iterable[Tuple[str, str]]:
    for _, row in fragments.iterrows():
        if 'site' in fragments.columns and (not pd.isna(row['site'])):
            allowed_sites = {int(x) for x in split_filter_values(row['site'])}
            if site not in allowed_sites:
                continue
        frag_smiles = str(row['smiles'])
        if site_type and 'site_type' in fragments.columns and (not pd.isna(row['site_type'])):
            allowed_site_types = set(split_filter_values(row['site_type']))
            if site_type not in allowed_site_types:
                continue
        elif site_type and site_filter == 'auto' and (not fragment_allowed_for_site(site_type, frag_smiles)):
            continue
        yield (str(row['name']), frag_smiles)

def site_type_for_atom(atom: Chem.Atom) -> str:
    atomic_num = atom.GetAtomicNum()
    if atomic_num == 6:
        if atom.GetIsAromatic():
            return 'aryl_c'
        if atom.GetHybridization() == Chem.HybridizationType.SP2:
            return 'sp2_c'
        return 'aliphatic_c'
    if atomic_num == 7:
        if atom.GetIsAromatic():
            return 'aromatic_n'
        if atom_has_carbonyl_neighbor(atom):
            return 'amide_n'
        return 'amine_n'
    if atomic_num == 8:
        return 'hetero_o'
    if atomic_num == 16:
        return 'hetero_s'
    return f'atom_{atomic_num}'

def site_types_for_scaffold(scaffold_smiles: str) -> Dict[int, str]:
    mol = Chem.MolFromSmiles(scaffold_smiles)
    if mol is None:
        raise ValueError(f'Invalid scaffold SMILES: {scaffold_smiles}')
    return {site: site_type_for_atom(_dummy_site_neighbor(mol, site)) for site in dummy_sites(mol)}

def split_filter_values(value: str) -> List[str]:
    return [x for x in re.split('[;|, ]+', str(value)) if x]

def stable_uid(smiles: str, prefix: str='cand') -> str:
    digest = hashlib.sha1(smiles.encode('utf-8')).hexdigest()[:12]
    return f'{prefix}_{digest}'

def parse_lead(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or len(Chem.GetMolFrags(mol)) != 1 or any((a.GetAtomicNum() == 0 for a in mol.GetAtoms())):
        raise ValueError('Supply one complete, connected SMILES without attachment dummies.')
    return mol

def label_atoms(mol):
    labeled = Chem.Mol(mol)
    for atom in labeled.GetAtoms():
        atom.SetIsotope(atom.GetIdx() + 1)
    return labeled

def atom_indices(labeled):
    return {a.GetIsotope() - 1 for a in labeled.GetAtoms() if a.GetAtomicNum() > 1 and a.GetIsotope()}

def boundary_sites(mol, kept):
    sites = set()
    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        first, second = (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
        if (first in kept) != (second in kept):
            sites.add((first, second) if first in kept else (second, first))
    return sites

def scaffold_network_sites(mol):
    """Compute the first, direct layer of the scaffold network."""
    sites = set()
    children = set()
    for products in NETWORK_CUT.RunReactants((label_atoms(mol),)):
        for core in products:
            Chem.SanitizeMol(core)
            if not core.GetRingInfo().NumRings():
                continue
            kept = frozenset(atom_indices(core))
            boundary = boundary_sites(mol, kept)
            if len(boundary) == 1:
                children.add(kept)
                sites.update(boundary)
    return (sites, len(children))

def hydrogen_sites(mol):
    return {(atom.GetIdx(), HYDROGEN) for atom in mol.GetAtoms() if atom.GetFormalCharge() == 0 and atom.GetTotalNumHs() > 0 and (atom.GetAtomicNum() in {7, 8, 16} or (atom.GetAtomicNum() == 6 and atom.GetIsAromatic()))}
