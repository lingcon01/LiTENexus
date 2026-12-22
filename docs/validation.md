# Validation

## Run the checks

From the project root, run the command-line tests, fetch the weights, verify the runtime dependencies, and execute the bundled examples.

```bash
python3 -m unittest discover -s tests
./run_litenexus.py download all
./run_litenexus.py check
./run_litenexus.py run all
```

The network-free tests also check task selection, local overrides, offline operation and corrupt downloads. The command-line tests cover argument forwarding, interpreter selection, and the exit status when a configured interpreter is missing.

## Expected results

The default examples produced these results on an NVIDIA RTX 4090.

| Task | Expected result |
| --- | --- |
| LiTEN-Micro | 64 SDF records with dipole moments and atomic charges |
| LiTEN-ADMET | 77 predictions for ethanol across nine task groups |
| LiTENCLIP | 24 ranked ABL1 ligands |
| Mol-Craft | 16 scored candidates and three shortlisted structures |
| LaMGen | Two samples for the EGFR and HER2 target pair |

Micro and ADMET predictions agreed with the reference runs within floating-point tolerance. The ligand ranking and Mol-Craft shortlist matched the reference results. The atom-level gradients also passed numerical comparison.

## LaMGen modes

Use `./run_litenexus.py run lamgen --mode single` or `--mode triple` to exercise the other target counts. With seed 0 and a batch size of 2, the dual- and triple-target generators reproduced the token sequences from their original scripts.

The single-target checkpoint passed individual comparisons for 168 model state entries and 26 attention masks. Its decoder uses one protein attention branch, with the same prompt and sampling settings as the multi-target decoder. Two EGFR runs yielded identical CSV files, and RDKit parsed both generated SMILES. Equivalence to the original single-target implementation remains unverified because the original inference code was unavailable.
