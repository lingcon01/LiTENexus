# 🧪 LiTENexus examples

Run `bash run.sh` from the project root for automatic setup and all five examples. The individual commands below reuse these environments. Each example uses the bundled [input data](../data/) and [configuration files](../configs/).

| Task | Command | Result file |
| --- | --- | --- |
| Predict dipoles and atomic charges for neutral molecules | `./run_litenexus.py run micro` | `micro/predictions.sdf` |
| Predict absorption properties for six compounds | `./examples/profile_compounds.sh` | `admet/admetlab3_absorption_reg_predictions.csv` |
| Rank 24 ligands for ABL1 | `./run_litenexus.py run clip` | `clip/ranking.csv` |
| Optimize a lead with the PRMT5 example configuration | `./run_litenexus.py run molcraft` | `molcraft/shortlist.csv` |
| Generate molecules for EGFR | `./run_litenexus.py run lamgen --mode single` | `lamgen/generated.csv` |
| Generate molecules for EGFR and HER2 | `./run_litenexus.py run lamgen --mode dual` | `lamgen/generated.csv` |
| Generate molecules for EGFR, HER2, and ABL1 | `./examples/generate_three_targets.sh` | `lamgen/generated.csv` |

## 📂 Find your results

Each path in the table is relative to the run directory printed in the terminal. Set `OUTPUT_ROOT` to choose a different parent directory for new runs.

See the [inference guide](../docs/inference.md) for custom inputs and output fields.
