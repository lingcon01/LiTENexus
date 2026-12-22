# Model architecture

## Model components

| Directory | Responsibility |
| --- | --- |
| [models/backbones/](../models/backbones/) | `liten.py` defines the atomic feature interface shared by three molecular encoders. |
| [models/geometry/](../models/geometry/) | Micro and ADMET share the neighbor graph in `neighbors.py`, radial basis functions in `radial.py`, and vector normalization in `features.py`. |
| [models/micro/](../models/micro/) | Predicts atomic charges and molecular dipoles. `MBI_blocks/` contains the molecular interaction layers and dipole interaction layers (DBI). |
| [models/admet/](../models/admet/) | Implements the ADMET interaction layers, shared readout, task gates, and classification and regression heads. |
| [models/litenclip/](../models/litenclip/) | `encoders/` contains the ligand encoder, pocket encoder, and pocket transformer. `models/three_hybrid_model.py` adds the protein branch and combines the three branches. |
| [models/molcraft/](../models/molcraft/) | Uses ADMET for gradient attribution and candidate scoring. [tools/molcraft/](../tools/molcraft/) handles fragment operations and candidate search. |
| [models/lamgen/](../models/lamgen/) | The single, dual, and triple generators accept one, two, or three protein inputs. Each mode loads its own checkpoint. The decoder in `generators/base.py` computes attention for each protein against the same molecular prefix and adds each update to the molecular representation. Shared attention and feed-forward layers live in `layers/`. |

## Shared LiTEN encoder interface

LiTEN-Micro, LiTEN-ADMET, and the ligand branch of LiTENCLIP use [LiTENBackbone.encode_atoms](../models/backbones/liten.py). Each task loads its own six layers with strict checkpoint matching. The same molecule can therefore have different representations across tasks.

```python
# LiTEN-Micro or LiTEN-ADMET
features = model.encode_atoms(z, pos, batch)

# LiTENCLIP, after ligand preprocessing
features = clip_model.mol_model.encode_atoms(z, pos, batch)
```

The inputs are atomic numbers (`z`), 3D coordinates (`pos`), and the molecule index of each atom (`batch`). For a batch of `N` atoms and a hidden dimension of `H`, the encoder returns two tensors.

| Tensor | Shape | Use |
| --- | --- | --- |
| `features.scalar` | `[N, H]` | Micro, ADMET, and LiTENCLIP use scalar features in their task-specific readouts. |
| `features.vector` | `[N, 3, H]` | The Micro dipole branch combines vector and scalar features. |

ADMET and LiTENCLIP each pool the scalar features before prediction. Mol-Craft uses ADMET predictions and gradients to guide candidate selection.
