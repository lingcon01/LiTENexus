import torch
import argparse
import sys
import os
import tempfile
import yaml
import numpy as np

from torch_geometric.data import Data
from rdkit import Chem
from tqdm import tqdm
import logging

# Resolve model imports from the project root.
abs_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(abs_path)
from models.micro.LiTEN_DIPOLE import LiTEN


def load_model(model, ckpt_path, device):
    """Load model weights from a plain or distributed checkpoint."""
    logging.info(f"Loading checkpoint from {ckpt_path}...")
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    state_dict = state.get('model', state)

    # Strip the 'module.' prefix added by DistributedDataParallel.
    new_state_dict = {}
    for k, v in state_dict.items():
        name = k[7:] if k.startswith('module.') else k
        new_state_dict[name] = v

    model.load_state_dict(new_state_dict, strict=True)
    model.eval()
    return model


def mol_to_pyg_data(mol, record):
    if mol is None:
        raise ValueError(f"SDF record {record}: unreadable molecule")
    label = f"SDF record {record} ({mol.GetProp('_Name')!r})"
    charge = Chem.GetFormalCharge(mol)
    if charge:
        raise ValueError(f"{label}: formal charge {charge:+d}; this checkpoint requires a neutral molecule")
    if not mol.GetNumAtoms() or not mol.GetNumConformers() or not mol.GetConformer().Is3D():
        raise ValueError(f"{label}: a 3D conformer is required")
    positions = mol.GetConformer().GetPositions()
    if not np.isfinite(positions).all():
        raise ValueError(f"{label}: nonfinite coordinates")
    return Data(z=torch.tensor([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=torch.long),
                pos=torch.tensor(positions, dtype=torch.float32))


def run_inference(args):
    # 1. Configure logging.
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

    # 2. Load the configuration.
    with open(args.config_path, 'r') as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict) or not isinstance(config.get("model"), dict):
        raise ValueError("Micro configuration requires a model mapping")
    model_options = dict(config["model"])
    name = model_options.pop("name", "LiTEN")
    if name not in {"LumiForce", "LiTEN", "LiTEN_DIPOLE"}:
        raise ValueError(f"Unknown Micro model: {name}")

    # 3. Select the inference device.
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f"Using device: {device}")

    # 4. Initialize the model.
    model = LiTEN(**model_options).to(device)
    model = load_model(model, args.ckpt_path, device)

    # 5. Read the input SDF.
    if not os.path.exists(args.input_sdf):
        raise FileNotFoundError(f"Input file not found: {args.input_sdf}")

    if os.path.realpath(args.input_sdf) == os.path.realpath(args.output_sdf):
        raise ValueError("Input and output SDF must be different files")
    os.makedirs(os.path.dirname(os.path.abspath(args.output_sdf)), exist_ok=True)
    suppl = Chem.SDMolSupplier(args.input_sdf, removeHs=False)  # Keep explicit hydrogens for the all-atom model.
    output_dir = os.path.dirname(os.path.abspath(args.output_sdf))
    with tempfile.NamedTemporaryFile(dir=output_dir, suffix=".sdf", delete=False) as temp:
        staging = temp.name
    try:
        with Chem.SDWriter(staging) as writer:
            count = write_predictions(model, device, suppl, writer)
        if not count:
            raise ValueError("No molecules were predicted")
        os.replace(staging, args.output_sdf)
    finally:
        if os.path.exists(staging):
            os.unlink(staging)
    logging.info(f"Done! Processed {count} molecules. Results saved to {args.output_sdf}")


@torch.no_grad()
def write_predictions(model, device, supplier, writer):
    count = 0
    for record, mol in enumerate(tqdm(supplier, desc="Predicting"), start=1):
        data = mol_to_pyg_data(mol, record)
        data.batch = torch.zeros_like(data.z)
        node_charge, _, total_dipole = model(data.to(device), if_train=False)
        dipole = total_dipole.cpu().numpy().ravel()
        charges = node_charge.cpu().numpy().ravel()
        if not np.isfinite(dipole).all() or not np.isfinite(charges).all():
            raise ValueError(f"SDF record {record}: nonfinite Micro prediction")
        mol.SetProp("PRED_DIPOLE_TOTAL", f"{np.linalg.norm(dipole):.5f}")
        mol.SetProp("PRED_DIPOLE_VEC", " ".join(f"{v:.5f}" for v in dipole))
        mol.SetProp("PRED_MBIS_CHARGES", ",".join(f"{v:.5f}" for v in charges))
        for atom, value in zip(mol.GetAtoms(), charges):
            atom.SetProp("molFileAlias", f"{value:.5f}")
        writer.write(mol)
        count += 1
    return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='LiTEN Inference for SDF')
    parser.add_argument('--input_sdf', type=str, default=abs_path + '/data/micro/co_biogen_dipole.sdf', help='Path to input SDF file.')
    parser.add_argument('--output_sdf', type=str, default=abs_path + '/outputs/micro.sdf', help='Path to output SDF file.')
    parser.add_argument('--ckpt_path', type=str, required=False, default=abs_path + '/checkpoints/micro/LiTEN_DIPOLE.pt', help='Path to model checkpoint (.pt).')
    parser.add_argument('--config_path', type=str, default=abs_path + '/configs/micro/dipole.yml',
                        help='Path to config yaml.')

    args = parser.parse_args()

    run_inference(args)
