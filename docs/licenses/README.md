# Third-party notices

The [Apache License 2.0](../../LICENSE) covers original LiTENexus code. The following components retain their upstream notices and terms.

| Component | Source and terms |
| --- | --- |
| ESM2 encoder | [Model card](https://huggingface.co/facebook/esm2_t12_35M_UR50D) and [MIT license](ESM.txt) |
| LaMGen | [MIT license in the model directory](../../models/lamgen/LICENSE) |
| LiTENCLIP data processing and pocket encoder | Adapted from [Uni-Mol](https://github.com/deepmodeling/Uni-Mol) and used with [Uni-Core](https://github.com/dptech-corp/Uni-Core). See the [Uni-Mol](Uni-Mol.txt) and [Uni-Core](Uni-Core.txt) MIT notices. |
| LiTENCLIP Lorentz operations and distributed helpers | Adapted from [MERU](https://github.com/facebookresearch/meru). See [CC BY-NC 4.0](MERU.txt) for the terms covering these components, including the noncommercial restriction. |

The MERU-derived code is in [models/lorentz.py](../../models/litenclip/models/lorentz.py), [losses/lorentz.py](../../models/litenclip/losses/lorentz.py), and [models/distributed.py](../../models/litenclip/models/distributed.py). The LiTENCLIP adaptations include additional Lorentz operations and a fallback to standard Python logging.

For checkpoint sources and separate weight terms, see the [environment guide](../environment.md).
