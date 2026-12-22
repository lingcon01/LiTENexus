# LiTENexus

<div align="center">

<h2>An End-to-End Virtual Drug Discovery System Based on Quantum Chemical Grounding</h2>

<p>From atomic charges and molecular dipoles to virtual screening and molecular design</p>

<p>
  <a href="docs/environment.md"><img src="https://img.shields.io/badge/Python-3.12-blue.svg" alt="Python 3.12"></a>
  <a href="docs/environment.md"><img src="https://img.shields.io/badge/PyTorch-2.4%20%26%202.6-red.svg" alt="PyTorch 2.4 and 2.6"></a>
  <a href="docs/environment.md"><img src="https://img.shields.io/badge/CUDA-12.4-478333.svg" alt="CUDA 12.4"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-green.svg" alt="Apache License 2.0 for original code"></a>
  <a href="https://chemrxiv.org/doi/full/10.26434/chemrxiv.15003380/v1"><img src="https://img.shields.io/badge/ChemRxiv-v1-6353ae.svg" alt="ChemRxiv v1"></a>
</p>

<p>
  <a href="https://chemrxiv.org/doi/full/10.26434/chemrxiv.15003380/v1">Preprint</a> ·
  <a href="https://cadd.zju.edu.cn/litenexus/">Online Platform</a> ·
  <a href="#-quick-start">Quick Start</a> ·
  <a href="https://github.com/lingcon01/LiTENexus/releases/tag/weights-v1">Model Weights</a> ·
  <a href="#-key-features">Examples</a> ·
  <a href="#-citation">Citation</a>
</p>

</div>

---

## ✨ Overview

**LiTENexus** brings five molecular modeling tasks into one command-line interface. You can start with a 3D structure to predict atomic charges, a compound library to screen against a protein, or a set of targets to generate new molecules.

The [LiTENexus preprint](https://chemrxiv.org/doi/full/10.26434/chemrxiv.15003380/v1) introduces **Quantum Chemical Information Injection (QCII)**. Its first implementation, **LiTEN-Base**, uses field reconstruction to capture how molecular geometry and long-range polarization influence the representation of each atom.

<p align="center">
  <a href="assets/abstract%20figure.png"><img src="assets/abstract%20figure.png" alt="LiTENexus framework showing the path from molecular conformations to screening and design, and how the models relate to LiTEN-Base" width="85%"></a>
</p>

<p align="center">
  <em>The full framework includes LiTEN-FF for conformational search. The LiTENexus command-line interface covers the five tasks listed below.</em>
</p>

---

## 🧩 Modular Ecosystem

| Task | What you provide | What you get |
| --- | --- | --- |
| **LiTEN-Micro** · `micro` | Neutral molecules with 3D coordinates in an SDF file | Dipole magnitudes, three-component dipole vectors, and per-atom MBIS charges |
| **LiTEN-ADMET** · `admet` | A SMILES string, a CSV with a `smiles` column, or an SDF file | Predictions for up to 77 endpoints across nine task groups |
| **LiTENCLIP** · `clip` | Ligand and pocket LMDB files plus a protein FASTA file | A ranked ligand list with pocket, protein, and combined scores |
| **Mol-Craft** · `molcraft` | A lead molecule, objectives, and structural constraints in JSON | Candidate structures, predicted property changes, and a shortlist |
| **LaMGen** · `lamgen` | Target IDs and ESMC embeddings for one, two, or three proteins | Generated SMILES, torsion angles, raw tokens, and parsing status |

Use `bash run.sh <task>` with the short name in the first column. Each task has its own sample inputs.

---

## 🚀 Quick Start

**Run all five examples with one command.** Use Linux x86-64, Bash, Python 3.12 with `venv`, and an NVIDIA GPU with a driver compatible with CUDA 12.4. For the first run, allow internet access and about 25 GB of free disk space for two PyTorch environments, installation caches, and 1.81 GB of model files.

After downloading and extracting the [source ZIP](https://github.com/lingcon01/LiTENexus/archive/refs/heads/main.zip), open the project directory and run

```bash
bash run.sh
```

The script creates isolated environments under `.venv/`, downloads [release weights](https://github.com/lingcon01/LiTENexus/releases/tag/weights-v1) into `checkpoints/`, verifies their SHA-256 checksums, and runs the examples. Later runs reuse local files. See the [environment guide](docs/environment.md) to use existing Python installations.

### Predict properties for one molecule

To run just LiTEN-ADMET for ethanol, use

```bash
bash run.sh admet --smiles CCO
```

This command predicts 77 properties for ethanol across [nine task groups](configs/admet/tasks.json). Open the run directory printed in the terminal. Here are three predictions from `admet/admetlab3_pcp_reg_predictions.csv`, rounded to four decimal places.

| `smiles` | `logS` | `logD7.4` | `logP` |
| --- | --- | --- | --- |
| `CCO` | 1.4865 | -0.2747 | -0.3451 |

### Use an existing environment

If the [dependencies](docs/environment.md) are already installed, the Python launcher can run individual tasks or all examples. It fetches the required weights automatically. The `download` command also works on a machine without a GPU.

```bash
python3 run_litenexus.py list
python3 run_litenexus.py download all
python3 run_litenexus.py check
python3 run_litenexus.py run all
```

The default LiTENCLIP and Mol-Craft examples require CUDA. Each run creates a directory under `outputs/` with a log and a results folder for each selected task. Set `OUTPUT_ROOT` to change the parent directory. See [validation](docs/validation.md) for expected output counts and reference comparisons.

---

## 🌟 Key Features

### ⚛️ Atomic Charges and Molecular Dipoles

```bash
bash run.sh micro --input_sdf data/micro/co_biogen_dipole.sdf
```

LiTEN-Micro preserves the atom order in `micro/predictions.sdf`. Use `PRED_MBIS_CHARGES` to map each charge back to its atom. The fields `PRED_DIPOLE_VEC` and `PRED_DIPOLE_TOTAL` give the three Cartesian components and the magnitude of the molecular dipole.

### 💊 ADMET Prediction for a Compound Library

```bash
bash run.sh admet --smiles_csv data/admet/example.csv --task_class absorption_reg
```

This example predicts Caco-2 and MDCK permeability for [six compounds](data/admet/example.csv). To use your own library, keep the lowercase `smiles` column. An optional `id` or `uid` column preserves compound identifiers.

### 🔍 Virtual Screening for ABL1

```bash
bash run.sh clip
```

The [ABL1 example](data/clip/abl1/) ranks 24 ligands. In `clip/ranking.csv`, compare `pocket_score` and `protein_score` to see how each branch contributes to the final `score`.

**Sequence coverage.** The protein branch accepts 512 tokens, including two special tokens. For ABL1, it reads the first 510 of 1,130 residues. The pocket branch encodes the supplied structure independently. See `clip.log` for sequence lengths.

### 🧪 Lead Optimization with Mol-Craft

```bash
bash run.sh molcraft
```

In the reference run, the [PRMT5 example](configs/molcraft/PRMT5_gradient_smoke.json) scored 16 candidates and selected three. Compare `molcraft/scores.csv` with `molcraft/shortlist.csv` to see which candidates meet the configured property thresholds.

### 🧬 Molecular Generation for One to Three Targets

```bash
bash run.sh lamgen --mode single
bash run.sh lamgen --mode dual
bash run.sh lamgen --mode triple
```

The examples use EGFR alone, EGFR with HER2, or EGFR with HER2 and ABL1. In `lamgen/generated.csv`, `valid_smiles` records whether RDKit parsed the structure and `ended` records whether the decoder sampled its end token.

For custom inputs and output fields, see the [inference guide](docs/inference.md). Append `--help` to any task command to inspect its options.

---

## 🏗️ System Architecture

LiTEN-Micro, LiTEN-ADMET, and the ligand branch of LiTENCLIP share the [LiTEN encoder interface](models/backbones/liten.py). **Each task loads its own weights for the six encoder layers.** Micro uses scalar and vector features to predict dipoles. ADMET and LiTENCLIP pool scalar features for prediction and ranking.

Mol-Craft uses ADMET gradients to choose where to edit a lead and ADMET predictions to score candidates. LaMGen uses a separate decoder conditioned on protein embeddings, with a dedicated checkpoint for each target count.

```text
LiTENexus/
├── README.md             Project overview and quick start
├── run.sh                Automatic setup and inference
├── run_litenexus.py      Command-line entry point
├── src/litenexus/        Argument parsing, task dispatch, and runtime checks
├── models/               Task models and shared components
├── checkpoints/          Release manifest and cached model weights
├── assets/               Framework illustration
├── configs/              Model settings and task parameters
├── data/                 Sample molecules, proteins, and binding pockets
├── resources/            Vocabularies and fragment libraries
├── examples/             Runnable examples
├── docs/                 Inference, architecture, setup, and validation
├── tests/                Command-line regression tests
├── scripts/              Task-specific inference scripts
├── tools/                Molecular processing and scoring utilities
└── outputs/              Run directories, results, and logs
```

[Model architecture](docs/architecture.md) · [Checkpoint guide](checkpoints/README.md) · [Examples](examples/README.md) · [Tests](tests/)

---

## 📊 Benchmark Performance

The [ChemRxiv preprint, version 1](https://chemrxiv.org/doi/full/10.26434/chemrxiv.15003380/v1) reports the following results on full benchmarks. The examples above use small inputs to check that inference runs correctly.

| Application | Benchmark | Reported result |
| --- | --- | --- |
| Property prediction | PharmaBench | Leading results on 25 of 33 metrics |
| Property prediction | ADMETlab 3.0 | Leading results on 62 of 77 tasks |
| Virtual screening | DUD-E | EF<sub>1%</sub> = 44.06 |
| Virtual screening | LIT-PCBA | EF<sub>1%</sub> = 6.77 |

The enrichment factor at 1% compares the hit rate in the top 1% of ranked compounds with the hit rate across the entire library.

---

## 📖 Citation

If you use LiTENexus in your research, please cite the [ChemRxiv preprint](https://chemrxiv.org/doi/full/10.26434/chemrxiv.15003380/v1).

**LiTENexus: An End-to-End Virtual Drug Discovery System Based on Quantum Chemical Grounding**<br>
Qun Su, Qiaolin Gou, Hui Zhang, et al.<br>
*ChemRxiv*, 15 May 2026 · Version 1 · [DOI 10.26434/chemrxiv.15003380/v1](https://chemrxiv.org/doi/full/10.26434/chemrxiv.15003380/v1)

```bibtex
@article{Su2026LiTENexus,
  title   = {{LiTENexus}: An End-to-End Virtual Drug Discovery System
             Based on Quantum Chemical Grounding},
  author  = {Su, Qun and Gou, Qiaolin and Zhang, Hui and Fang, Meijing and
             Wang, Kewen and Tian, Wangcong and Li, Yurong and
             Zhao, Donghai and Li, Yitong and Qin, Rui and
             Chen, Shicheng and Chen, Zijie and Pan, Peichen and
             Kang, Yu and Hsieh, Chang-Yu and Wang, Jike and
             Hou, Tingjun},
  journal = {ChemRxiv},
  year    = {2026},
  note    = {Preprint, version 1},
  doi     = {10.26434/chemrxiv.15003380/v1},
  url     = {https://chemrxiv.org/doi/full/10.26434/chemrxiv.15003380/v1}
}
```

---

## 📬 Correspondence

- Tingjun Hou — [tingjunhou@zju.edu.cn](mailto:tingjunhou@zju.edu.cn)
- Jike Wang — [jikewang@zju.edu.cn](mailto:jikewang@zju.edu.cn)
- Chang-Yu Hsieh — [kimhsieh@zju.edu.cn](mailto:kimhsieh@zju.edu.cn)
- Yu Kang — [yukang@zju.edu.cn](mailto:yukang@zju.edu.cn)

---

## 📄 License

Original LiTENexus code is licensed under the [Apache License 2.0](LICENSE). See [third-party notices](docs/licenses/README.md) for the LaMGen, Uni-Mol, Uni-Core, and MERU components, including the noncommercial terms for MERU-derived code.

---

## 🙏 Acknowledgements

We thank all collaborators and contributors involved in the development of LiTENexus and related quantum chemistry and AI-driven drug discovery research.

---

## ⭐ Support LiTENexus

If you find this repository useful, please consider giving it a ⭐ on GitHub.
