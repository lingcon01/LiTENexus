# Inference guide

Run these commands from the project root. Output paths are relative to the run directory printed by the launcher.

## LiTEN-Micro

```bash
./run_litenexus.py run micro --input_sdf data/micro/co_biogen_dipole.sdf
```

Each SDF record must contain a 3D conformer with a net formal charge of zero. The reader retains explicit hydrogens and reports the record number if validation fails. Micro builds the network from the YAML `model` section and loads its weights with strict matching.

The output file `micro/predictions.sdf` preserves the atom order and includes three prediction fields.

| Field | Value |
| --- | --- |
| `PRED_DIPOLE_TOTAL` | Magnitude of the molecular dipole |
| `PRED_DIPOLE_VEC` | Three Cartesian components of the dipole vector |
| `PRED_MBIS_CHARGES` | One charge per atom in input order |

## LiTEN-ADMET

```bash
./run_litenexus.py run admet --smiles 'CCO'
./run_litenexus.py run admet --smiles_csv data/admet/example.csv --task_class absorption_reg
./run_litenexus.py run admet --sdf data/micro/co_biogen_dipole.sdf --task_class pcp_reg
```

Provide a single SMILES string, a CSV with a lowercase `smiles` column, or an SDF. CSV identifiers in `id` or `uid` are read as text to preserve leading zeros.

For SDF input, ADMET averages predictions across conformers only when the molecule name and structure, including stereochemistry, match. A malformed record or a name shared by different structures stops the run and reports the record number.

The default example uses ethanol and writes one CSV for each of nine task groups. To select a single group, pass its name to `--task_class`. See the [task configuration](../configs/admet/tasks.json) for group names and endpoints.

## LiTENCLIP

```bash
./run_litenexus.py run clip --mols data/clip/abl1/mols.lmdb --pocket data/clip/abl1/pocket.lmdb --fasta data/clip/abl1/P00519.fasta
```

Provide a ligand library in LMDB format, a pocket LMDB for the target, and a FASTA file containing one protein sequence. The [ABL1 example](../data/clip/abl1/) uses the first 24 ligands in DUD-E database order, the original pocket, and the P00519 sequence. Custom LMDB records must follow the LiTENCLIP2.0 format.

The file `clip/ranking.csv` lists ligands in descending order of the weighted score. Each row records the original input index, SMILES, pocket score, protein score, and combined score. Both weights default to 1. For multiple pockets, the pocket score is the maximum dot product.

**Sequence coverage.** The LiTENCLIP2.0 protein branch takes the first 512 tokens, including two special tokens. For the 1,130-residue ABL1 example, ESM2 therefore sees the first 510 residues. The structure branch encodes the pocket independently. Check `clip.log` for the input length and the number of encoded sequence tokens.

## Mol-Craft

```bash
config=configs/molcraft/PRMT5_gradient_smoke.json
mkdir -p outputs
design_dir=$(mktemp -d outputs/design.XXXXXXXX)
./run_litenexus.py run molcraft --config "$config" --output "$design_dir"
./run_litenexus.py run molcraft rerank --config "$config" \
  --candidates-csv "$design_dir/generated.csv" \
  --scores-csv "$design_dir/scores.csv"
```

The design command generates and scores candidates in a fresh directory. The reranking command uses the saved scores. The default PRMT5 example generates 16 candidates. To customize it, copy a JSON file from [configs/molcraft/](../configs/molcraft/), edit `lead_smiles`, objectives, core constraints, and the candidate budget, then pass the file to `--config`.

Results include `generated.csv`, `scores.csv`, `shortlist.csv`, and `run_manifest.json`. The shortlist contains candidates that meet the configured prediction thresholds. To rerank a previous run, supply its candidate and score files.

## LaMGen

```bash
./run_litenexus.py run lamgen --mode single
./run_litenexus.py run lamgen --mode dual
./run_litenexus.py run lamgen --mode triple
./run_litenexus.py run lamgen --input-csv my_pairs.csv --embedding-dir /path/to/ESMC --batch-size 4 --epochs 2 --seed 0
```

LaMGen generates molecules from precomputed ESMC embeddings. Each CSV row specifies a target group.

| Mode | Required columns | Bundled example |
| --- | --- | --- |
| `single` | `target1` | [EGFR (P00533)](../data/lamgen/single.csv) |
| `dual` (default) | `target1,target2` | [EGFR and HER2 (P04626)](../data/lamgen/dual.csv) |
| `triple` | `target1,target2,target3` | [EGFR, HER2, and ABL1 (P00519)](../data/lamgen/triple.csv) |

Each ID maps to an `<ID>_WT.npy` file in `--embedding-dir` with shape `[residues, 2560]`. Optional `smiles1`, `smiles2`, and `smiles3` columns carry reference ligands into the output. The project includes all embeddings needed by the examples.

Each group produces `batch-size × epochs` samples, with two samples by default. In `lamgen/generated.csv`, `smiles` contains the molecular string, `valid_smiles` records whether RDKit parsed it, `torsions` contains the generated angles, `raw_tokens` preserves the generated token sequence, and `ended` indicates whether the model sampled the end token.
