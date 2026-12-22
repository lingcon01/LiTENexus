import os
import sys
import hashlib
import argparse
import re
import json
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from torch_geometric.loader import DataLoader
from torch_geometric.data import Data
import multiprocessing

# RDKit imports
from rdkit import Chem
from rdkit.Chem import AllChem
import rdkit

# Suppress RDKit diagnostics on the console.
rdkit.RDLogger.DisableLog('rdApp.*')

# Runtime configuration
abs_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(abs_path)
from models.admet.LiTEN_ADMETLAB import LiTEN

torch.multiprocessing.set_sharing_strategy('file_system')


# ==========================================
# 1. Conformer generation, caching, and feature extraction
# ==========================================

def _generate_confs_worker(smiles, num_confs, top_k, return_dict):
    """
    Generate conformers in a worker process and return the lowest-energy structures.
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return_dict['result'] = []
            return

        # Validate the molecule before adding explicit hydrogens.
        Chem.SanitizeMol(mol)
        mol = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42

        # Embed the initial conformers.
        conf_ids = AllChem.EmbedMultipleConfs(mol, numConfs=num_confs, params=params)
        if not conf_ids:
            return_dict['result'] = []
            return

        # Optimize each conformer with MMFF.
        res = AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=500, nonBondedThresh=100.0)

        energies = []
        for idx, (not_converged, energy) in enumerate(res):
            if not_converged == 0:
                energies.append((idx, energy))

        # Keep up to top_k converged conformers with the lowest energies.
        energies.sort(key=lambda x: x[1])
        top_indices = [idx for idx, energy in energies[:top_k]]

        if not top_indices:
            return_dict['result'] = []
            return

        # Store each selected conformer in a separate molecule.
        kept_mols = []
        for idx in top_indices:
            new_mol = Chem.Mol(mol)
            new_mol.RemoveAllConformers()
            new_mol.AddConformer(mol.GetConformer(idx), assignId=True)
            kept_mols.append(new_mol)

        return_dict['result'] = kept_mols

    except Exception as e:
        # Return an empty list if the worker fails.
        return_dict['result'] = []


def generate_lowest_energy_conformers(smiles, num_confs=10, top_k=5, timeout=15):
    """
    Generate conformers and terminate the worker if it exceeds the time limit.
    """
    manager = multiprocessing.Manager()
    return_dict = manager.dict()

    p = multiprocessing.Process(
        target=_generate_confs_worker,
        args=(smiles, num_confs, top_k, return_dict)
    )
    p.start()
    p.join(timeout)

    if p.is_alive():
        print(f"\n⚠️ Timeout: Conformer generation exceeded {timeout} seconds for {smiles}")
        p.terminate()
        p.join()
        return []

    return return_dict.get('result', [])


def read_sdf_mols(sdf_path):
    """
    Read valid molecules from a cached SDF, skipping unreadable records.
    """
    try:
        suppl = Chem.SDMolSupplier(sdf_path, removeHs=False, sanitize=True)
        mols = [mol for mol in suppl if mol is not None]
        return mols
    except Exception as e:
        print(f"❌ Error loading SDF '{sdf_path}': {str(e)}")
        return []


def save_mols_to_sdf(mols, sdf_path, uid, smiles):
    """
    Cache generated conformers in an SDF for reuse.
    """
    try:
        writer = Chem.SDWriter(sdf_path)
        for mol in mols:
            # Record the input ID and SMILES for each conformer.
            mol.SetProp("_Name", str(uid))
            mol.SetProp("smiles", str(smiles))
            writer.write(mol)
        writer.close()
    except Exception as e:
        print(f"\n⚠️ Warning: Could not write the SDF cache to {sdf_path}: {str(e)}")


def mol_to_pyg_data(mol, uid=""):
    """
    Convert an RDKit molecule to a PyTorch Geometric graph.
    """
    try:
        atomic_nums = [a.GetAtomicNum() for a in mol.GetAtoms()]
        z = torch.tensor(atomic_nums, dtype=torch.long)
        pos = torch.tensor(mol.GetConformer().GetPositions(), dtype=torch.float)

        data = Data(z=z, pos=pos)
        data.uid = [uid]
        return data
    except Exception as e:
        print(f"\n❌ Error converting mol to PyG Data (uid: {uid}): {str(e)}")
        return None


# ==========================================
# 2. Model inference
# ==========================================

@torch.no_grad()
def predict(model, loader, device, is_reg, task_names, mean=None, std=None):
    model.eval()
    all_preds = []
    all_uids = []

    for batch in tqdm(loader, desc="Predicting", ascii=True, leave=False):
        try:
            batch = batch.to(device)
            output = model(batch, mean, std)

            if not is_reg:
                output = torch.sigmoid(output)

            all_preds.append(output.cpu().numpy())

            for uid in batch.uid:
                all_uids.append(uid[0] if isinstance(uid, list) else uid)
        except Exception as e:
            raise RuntimeError("ADMET inference failed for this batch") from e

    if not all_preds:
        return pd.DataFrame()

    all_preds = np.concatenate(all_preds, axis=0)
    df = pd.DataFrame(all_preds, columns=task_names)
    df['uid'] = all_uids

    cols = ['uid'] + [col for col in df.columns if col != 'uid']
    df = df[cols]

    # Average predictions across conformers with the same molecule ID.
    df_agg = df.groupby('uid').mean().reset_index()
    return df_agg


def get_num_tasks_from_ckpt(ckpt_dict):
    if 'num_tasks' in ckpt_dict:
        return ckpt_dict['num_tasks']

    state_dict = ckpt_dict.get('model_state_dict', ckpt_dict)
    max_idx = -1
    for key in state_dict.keys():
        match = re.search(r'heads\.(\d+)\.', key)
        if match:
            idx = int(match.group(1))
            if idx > max_idx:
                max_idx = idx

    if max_idx >= 0:
        return max_idx + 1
    else:
        raise ValueError("Cannot infer num_tasks from the checkpoint. Check the model architecture.")


# ==========================================
# 3. Prediction postprocessing
# ==========================================
def post_process_predictions(df):
    invert_cols = ['HIA', 'F20%', 'F30%', 'F50%']
    for col in invert_cols:
        if col in df.columns:
            df[col] = 1.0 - df[col]

    if 'Fu' in df.columns:
        df['Fu'] = (10.0 ** -df['Fu']) * 100.0

    return df


# ==========================================
# 4. Main inference workflow
# ==========================================

def main():
    parser = argparse.ArgumentParser(description="LiTEN Inference Script")
    parser.add_argument('--task_class', type=str, default='all', help='ADMET task group or all')
    parser.add_argument('--ckpt_dir', type=str, default=abs_path + '/checkpoints/admet')
    parser.add_argument('--conf_json', type=str, default=abs_path + '/configs/admet/tasks.json',
                        help='Path to the JSON task configuration')

    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--smiles', type=str, help='A single SMILES string')
    group.add_argument('--smiles_csv', type=str, help='CSV file with a lowercase smiles column')
    group.add_argument('--sdf', type=str, help='SDF file containing 3D conformers')

    parser.add_argument('--num_confs', type=int, default=10, help='Initial number of conformers to generate per SMILES')
    parser.add_argument('--top_k_confs', type=int, default=5, help='Number of lowest-energy conformers to average over')
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--timeout', type=int, default=15, help='Time limit for conformer generation per molecule in seconds')
    # Conformer cache settings
    parser.add_argument('--cache_dir', type=str, default=abs_path + '/outputs/conformers_cache',
                        help='Directory for cached SDF conformers')
    parser.add_argument('--output-dir', default=abs_path + '/outputs/admet')
    args = parser.parse_args()
    with open(args.conf_json) as f:
        tasks = json.load(f)
    selected = list(tasks) if args.task_class == 'all' else [args.task_class]
    for name in selected:
        if name not in tasks:
            parser.error(f"Unknown ADMET task {name}. Available: {', '.join(tasks)}")
        args.task_class = name
        run_task(args)


def run_task(args):

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    is_reg = args.task_class.endswith('_reg')

    # 1. Read the task configuration and load the checkpoint.
    if not os.path.exists(args.conf_json):
        print(f"❌ Error: Configuration file not found at {args.conf_json}")
        return
    with open(args.conf_json, 'r') as f:
        task_dict = json.load(f)
    task_names = task_dict.get(args.task_class)

    ckpt_path = os.path.join(args.ckpt_dir, f"{args.task_class}.pt")
    print(f"🔄 Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    num_tasks = get_num_tasks_from_ckpt(ckpt)

    if task_names is None or len(task_names) != num_tasks:
        raise ValueError(f"Checkpoint/task metadata disagree for {args.task_class}")

    # 2. Initialize the model.
    model = LiTEN(num_tasks=num_tasks, task_class='reg' if is_reg else 'cls').to(device)
    state_dict = ckpt.get('model_state_dict', ckpt)

    mean_t, std_t = None, None
    if is_reg and 'mean' in ckpt and 'std' in ckpt:
        mean_t = ckpt['mean'].to(device)
        std_t = ckpt['std'].to(device)

    ignore_keys = {'mean', 'std', 'epoch', 'val_avg', 'test_avg', 'test_detail'}
    clean_state_dict = {
        (k[7:] if k.startswith("module.") else k): v
        for k, v in state_dict.items() if k not in ignore_keys
    }
    model.load_state_dict(clean_state_dict, strict=True)

    # 3. Build molecular graphs.
    print("\n📦 Processing input molecules...")
    data_list = []
    uid_to_smiles = {}

    # Create the cache directory if needed.
    os.makedirs(args.cache_dir, exist_ok=True)

    if args.sdf:
        supplier = Chem.SDMolSupplier(args.sdf, removeHs=False, sanitize=True)
        for i, mol in enumerate(tqdm(supplier, desc="Parsing input SDF")):
            if mol is None:
                raise ValueError(f"{args.sdf}: unreadable SDF record {i + 1}")
            uid = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else ""
            if not uid:
                uid = mol.GetProp("smiles") if mol.HasProp("smiles") else f"Mol_{i}"
            smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
            if uid in uid_to_smiles and uid_to_smiles[uid] != smiles:
                raise ValueError(f"{args.sdf}: SDF record {i + 1} reuses ID {uid!r} for a different structure")
            uid_to_smiles[uid] = smiles
            data = mol_to_pyg_data(mol, uid=uid)
            if data is None:
                raise ValueError(f"{args.sdf}: failed to construct graph for record {i + 1}, ID {uid!r}")
            data_list.append(data)

    elif args.smiles or args.smiles_csv:
        smiles_dict = {}
        if args.smiles:
            smiles_dict["input_smiles"] = args.smiles
        else:
            df_smiles = pd.read_csv(args.smiles_csv, dtype=str, keep_default_na=False)
            for idx, row in df_smiles.iterrows():
                uid = str(row.get('id', row.get('uid', idx)))
                if not uid.strip():
                    raise ValueError(f"CSV record {idx + 1}: empty molecule ID")
                if uid in smiles_dict:
                    raise ValueError(f"Duplicate molecule ID: {uid}")
                smiles_dict[uid] = row['smiles']

        uid_to_smiles = smiles_dict.copy()

        for uid, smi in tqdm(smiles_dict.items(), desc="Processing Conformers"):
            key = hashlib.sha256(json.dumps([uid, smi, args.num_confs, args.top_k_confs]).encode()).hexdigest()
            cached_sdf_path = os.path.join(args.cache_dir, f"{key}.sdf")

            mols = []
            # Look for conformers cached with the same generation settings.
            if os.path.exists(cached_sdf_path):
                mols = read_sdf_mols(cached_sdf_path)
                # An empty or unreadable cache triggers a fresh conformer search.

            # Generate conformers if the cache has no usable records.
            if not mols:
                mols = generate_lowest_energy_conformers(
                    smi, num_confs=args.num_confs, top_k=args.top_k_confs, timeout=args.timeout
                )
                if mols:
                    # Cache the conformers for subsequent task groups.
                    save_mols_to_sdf(mols, cached_sdf_path, uid, smi)

            if not mols:
                raise ValueError(f"No valid conformers for molecule {uid!r} ({smi!r})")
            for mol in mols:
                data = mol_to_pyg_data(mol, uid=uid)
                if data is None:
                    raise ValueError(f"Failed to construct graph for molecule {uid!r}")
                data_list.append(data)

    if not data_list:
        raise ValueError("No valid molecular conformers in input")

    # 4. Run inference.
    loader = DataLoader(data_list, batch_size=args.batch_size, shuffle=False)
    print("\n🚀 Running Inference...")
    results_df = predict(model, loader, device, is_reg, task_names, mean_t, std_t)

    # 5. Postprocess predictions and write the results.
    if not results_df.empty:
        results_df = post_process_predictions(results_df)
        results_df.insert(1, 'smiles', results_df['uid'].map(uid_to_smiles))

    print("\n🏆 [INFERENCE RESULTS]")
    print("-" * 65)
    if not results_df.empty:
        print(results_df.head(10).to_string(index=False))
        out_name = os.path.join(args.output_dir, f"admetlab3_{args.task_class}_predictions.csv")
        os.makedirs(os.path.dirname(out_name), exist_ok=True)
        results_df.to_csv(out_name, index=False)
        print("-" * 65)
        print(f"💾 Results saved to: {os.path.abspath(out_name)}")
        print(f"📁 SDF conformer cache: {os.path.abspath(args.cache_dir)}")
    else:
        raise ValueError("No ADMET predictions")
    print("=" * 65)


if __name__ == "__main__":
    main()
