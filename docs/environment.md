# Environments and checkpoints

## Start with the command-line interface

Run these commands from the repository root on a system with Python 3 and Bash. Listing tasks and running the command-line tests use the Python standard library.

```bash
./run_litenexus.py list
python3 -m unittest discover -s tests
```

## One-command setup

From a clone or extracted ZIP on Linux x86-64, run `bash run.sh`. Automatic setup uses Bash, a Python 3.12 interpreter with `venv` and pip, and internet access to PyPI, the PyTorch and PyG wheel indexes, and GitHub. The full workflow needs an NVIDIA GPU and a driver compatible with CUDA 12.4. Allow about 25 GB of free space for installation. In the reference run, the two environments used 11.1 GiB and the pip cache used 5.1 GiB, in addition to 1.81 GB of model files.

```bash
bash run.sh
bash run.sh admet --smiles CCO
bash run.sh lamgen --mode single
```

The first command runs all five examples. The other commands show how to run one task. Set `LITENEXUS_PYTHON` to the path to Python 3.12 if it is not available as `python3.12`. Each task uses the corresponding installation under `.venv/`. The launcher reuses these environments and [cached weights](../checkpoints/README.md). The package versions are listed in [core.txt](../configs/environments/core.txt) and [lamgen.txt](../configs/environments/lamgen.txt). The [bootstrap script](../run.sh) installs PyTorch and the pinned Uni-Core source.

If pip repeatedly tries an unavailable package mirror, check your pip configuration. On Linux, `PIP_CONFIG_FILE=/dev/null PIP_INDEX_URL=https://pypi.org/simple bash run.sh` runs the installer without local pip configuration files. It leaves your permanent pip settings unchanged.

## Existing environments

Set the following variables to absolute paths to Python executables to skip automatic setup for the corresponding tasks. The Python entry point uses these overrides first, then the environments created by `run.sh`, then `python3` on your `PATH`. The reference setup uses two Python 3.12 environments on Linux with an NVIDIA RTX 4090.

```bash
export PYTHON_BIN=/path/to/litenexus/bin/python
export LAMGEN_PYTHON_BIN=/path/to/lamgen/bin/python
```

| Dependency | Micro, ADMET, CLIP, and Mol-Craft | LaMGen |
| --- | --- | --- |
| PyTorch | 2.4.0+cu124 | 2.6.0+cu124 |
| Transformers | 4.57.6 | 4.48.1 |
| RDKit | 2025.9.1 | 2025.3.6 |
| NumPy | 2.4.6 | 2.1.2 |
| pandas | 3.0.5 | 3.0.3 |

For the first environment, the reference setup also includes PyG 2.7.0, torch-cluster 1.6.3 and torch-scatter 2.1.2 built for PyTorch 2.4 and CUDA 12.4, SciPy 1.15.3, PyYAML 6.0.3, and tqdm 4.69.1. LiTENCLIP uses Uni-Core 0.0.1, LMDB 2.2.1, and scikit-learn 1.7.2. These versions describe the tested environments.

Set `CUDA_VISIBLE_DEVICES` to select a GPU and `OUTPUT_ROOT` to choose a parent directory for new runs. For task-specific options, use `./run_litenexus.py run admet --help` with the desired task name.

## Runtime checks

The [checkpoint manager](../checkpoints/README.md) runs automatically before inference. To check a fresh checkout without running inference, install the dependencies and run `python3 run_litenexus.py download all` first. The `check` command only reads local files.

Run `./run_litenexus.py check admet` for a single task or `./run_litenexus.py check` for all five. Each check imports the main dependencies and verifies that required files are readable and nonempty. The default CLIP and Mol-Craft examples also require CUDA. Run `./run_litenexus.py run all` to exercise the five default inference workflows.

## Model sources

All required files are available from the [GitHub release](https://github.com/lingcon01/LiTENexus/releases/tag/weights-v1).

- **LiTEN-Micro** loads `LiTEN_DIPOLE.pt`. The inference checkpoint contains 143 state entries verified against the source model. To export the weights from an existing checkpoint, run `python3 tools/micro/export_weights.py SOURCE.pt DESTINATION.pt`.
- **LiTEN-ADMET** uses nine checkpoints, one per [task group](../configs/admet/tasks.json).
- **LiTENCLIP** uses the averaged LiTENCLIP2.0 checkpoint and its vocabularies. The ESM2 encoder and tokenizer belong in `checkpoints/clip/esm2_t12_35M_UR50D/`. After model construction, `checkpoint_avg_31_40.pt` supplies the trained ligand, pocket, and protein parameters.
- **Mol-Craft** uses the [ADMET backend](../models/molcraft/admet_backend.py), the [fragment library](../resources/molcraft/fragments.csv), and [molecular design tools](../tools/molcraft/). The default example uses ADMET absorption classification and regression weights.
- **LaMGen** uses a different checkpoint for each target count. Place the single-target weights (`single_early_stop.pt`) at `checkpoints/lamgen/single_target_ckpt`. Qiaolin Gou released the [dual- and triple-target weights](https://zenodo.org/records/18218936) under CC BY 4.0. See the [model code license](../models/lamgen/LICENSE).

The SHA-256 digest for the tested `single_target_ckpt` file is `27a871b2ea3c6360b29c8e975e97509198eb2c1b34a426d054a9e74bff0fe558`.
