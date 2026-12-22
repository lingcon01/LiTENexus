# Model checkpoints

The repository includes inference code, configurations, sample inputs, and supporting resources. Model weights are distributed separately. Use only checkpoints and serialized inputs from sources you trust.

Place the files for your task under this directory. The launcher resolves paths from the project root.

| Task | Files relative to this directory |
| --- | --- |
| LiTEN-Micro | `micro/LiTEN_DIPOLE.pt` |
| LiTEN-ADMET | `admet/<group>.pt` for each of the nine groups in [tasks.json](../configs/admet/tasks.json) |
| LiTENCLIP | `clip/checkpoint_avg_31_40.pt` and the ESM2 directory below |
| Mol-Craft | Reuses the ADMET checkpoints for the selected objectives. The PRMT5 example needs `admet/absorption_reg.pt` and `admet/absorption_cla.pt`. |
| LaMGen | `lamgen/single_target_ckpt`, `lamgen/dual_target_ckpt`, and `lamgen/triple_target_ckpt` |

LiTENCLIP loads the encoder and tokenizer from `clip/esm2_t12_35M_UR50D/`. Include `config.json`, `model.safetensors`, `vocab.txt`, `tokenizer_config.json`, and `special_tokens_map.json`.

The three NumPy arrays under [data/lamgen/embeddings/](../data/lamgen/embeddings/) are protein inputs. Each LaMGen mode requires its own decoder checkpoint. The command `./run_litenexus.py check lamgen` checks all three modes.

See [environments and checkpoint sources](../docs/environment.md) for the reference setup and available weight links. Run `./run_litenexus.py check <task>` from the project root to check the required files and dependencies for a task.
