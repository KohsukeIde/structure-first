# Licenses of the reused code

| Project | Files | License |
|:--|:--|:--|
| [NeRF-RPN](https://github.com/lyclyc52/NeRF_RPN) | `nerf_rpn/` | MIT, [`LICENSE`](../LICENSE) |
| [NeRF-MAE](https://github.com/zubair-irshad/NeRF-MAE) | `nerf_mae/`, `nerf_rpn/` | CC BY-NC 4.0 according to its README; its `LICENSE` file is the MIT license of NeRF-RPN |
| [Rotated_IoU](https://github.com/lilanxiao/Rotated_IoU) | `nerf_rpn/model/rotated_iou/` | MIT, [`LICENSE`](../nerf_rpn/model/rotated_iou/LICENSE) |
| [FCOS](https://github.com/tianzhi0549/FCOS), [FCOS_PLUS](https://github.com/yqyao/FCOS_PLUS) | `nerf_rpn/model/fcos/{fcos,inference,loss}.py` | [FCOS for non-commercial purposes](FCOS.txt) |
| [MAE](https://github.com/facebookresearch/mae) | positional embedding in `nerf_mae/model/mae/torch_utils.py` | [CC BY-NC 4.0](MAE.txt) |
| [torchvision](https://github.com/pytorch/vision) | Swin Transformer blocks in `nerf_mae/model/mae/swin_mae3d.py`, box functions in `nerf_rpn/model/fcos/utils.py` | [BSD 3-Clause](torchvision.txt) |
| [torchcv](https://github.com/kuangliu/torchcv) | `_box_inter_union_3d` in `nerf_rpn/model/fcos/utils.py` | [MIT](torchcv.txt) |
| [MONAI](https://github.com/Project-MONAI/MONAI) | `nerf_mae/model/mae/unetr_block.py` | [Apache 2.0](Apache-2.0.txt), Copyright (c) MONAI Consortium |
| [MMDetection](https://github.com/open-mmlab/mmdetection) | `nerf_rpn/model/fpn.py` | [Apache 2.0](Apache-2.0.txt), Copyright 2018-2023 OpenMMLab |
| [Detectron](https://github.com/facebookresearch/Detectron) | `nerf_rpn/eval.py` | [Apache 2.0](Apache-2.0.txt), Copyright (c) 2017-present, Facebook, Inc., [notice](Detectron_NOTICE.txt) |

The files contain changes of NeRF-RPN, NeRF-MAE or this repository, except for the C++ and CUDA sources of Rotated_IoU.
