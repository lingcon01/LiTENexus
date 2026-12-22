# Model checkpoints

The [weights-v1 release](https://github.com/lingcon01/LiTENexus/releases/tag/weights-v1) contains 15 weight files and four ESM2 configuration and tokenizer files. The [manifest](manifest.json) pins their sizes, destination paths, and SHA-256 checksums.

## Automatic download

Run `bash run.sh` to set up the environments and run all five examples. To use a prepared environment, run `python3 run_litenexus.py run <task>`. Individual tasks fetch only the files they need. For example, `run lamgen --mode single` downloads one decoder, and `run all` fetches the complete release.

To prepare weights without running inference, use Python 3 with the standard library.

```bash
python3 run_litenexus.py download all
python3 run_litenexus.py download lamgen
python3 run_litenexus.py download clip
```

The first command covers all tasks. The other commands are alternatives for a subset. The launcher verifies existing files, downloads missing files to temporary paths, and installs each file only after verification. A failed download can be retried by rerunning the same command. Existing files with unexpected contents stay untouched.

## Offline and custom weights

To run offline, prepare the environments and weights first. Copy `checkpoints/` with the same subdirectories if moving to another machine, then set `LITENEXUS_OFFLINE=1` to prevent automatic checkpoint downloads. Use `python3 run_litenexus.py check` to check the local setup.

For custom model files, pass `--ckpt_path` to Micro, `--ckpt_dir` to ADMET, `--checkpoint` and `--encoder` to CLIP, `--ckpt-dir` to Mol-Craft, or `--checkpoint` to LaMGen. Explicit overrides bypass the release checks for the corresponding files. Only load trusted checkpoints and serialized inputs.

## Manual layout

If downloading manually, the release filenames match the final path components below. Run `sha256sum -c SHA256SUMS` in the directory containing the flat set of release assets before moving the files into these subdirectories.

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

### Weight sources

- **ESM2** uses [esm2_t12_35M_UR50D](https://huggingface.co/facebook/esm2_t12_35M_UR50D) from Meta, distributed under the [MIT license](https://github.com/lingcon01/LiTENexus/blob/main/docs/licenses/ESM.txt).
- **LaMGen** dual- and triple-target weights are unchanged copies of Qiaolin Gou's [Zenodo release](https://doi.org/10.5281/zenodo.18218936), distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The single-target checkpoint comes from the LiTENexus project.
- **LiTEN-Micro, LiTEN-ADMET, and LiTENCLIP** use the project inference checkpoints. The LiTENCLIP release omits training paths and extra training state. All 529 model tensors match the source checkpoint. Mol-Craft reuses ADMET weights.
