# Structure over Appearance: Label-Efficient Pretraining for Neural Radiance Fields

Kohsuke Ide<sup>1,2</sup>, Ryousuke Yamada<sup>1,3</sup>, Yue Qiu<sup>1</sup>, Yoshihiro Fukuhara<sup>1,4</sup>, Hirokatsu Kataoka<sup>1,5</sup>, Yutaka Satoh<sup>1,2</sup>

<sup>1</sup>AIST &nbsp; <sup>2</sup>University of Tsukuba &nbsp; <sup>3</sup>Fundamental AI Lab, University of Technology Nuremberg &nbsp; <sup>4</sup>CADDi &nbsp; <sup>5</sup>Visual Geometry Group, University of Oxford

[**Paper**](https://arxiv.org/abs/2612.44466)

![Weighting the color loss during pretraining](assets/teaser.png)

[NeRF-MAE](https://github.com/zubair-irshad/NeRF-MAE) pretrains an encoder on NeRF grids by reconstructing occupancy and color with equal weight. We change only the weight of the color loss and finetune the encoder for 3D object detection. A low color weight, either throughout pretraining or only in its early phase, improves detection with few labels. The paper proposes two strategies:

- a constant color weight of 0.1
- a structure-first schedule, which increases the color weight from 0 to 1 during pretraining

AP@50 on the Front3D test split after 300 epochs of pretraining, for different fractions of the labels:

| Pretraining | 10% | 25% | 50% | 100% |
|:--|:-:|:-:|:-:|:-:|
| from scratch | 0.105 | 0.295 | 0.344 | 0.483 |
| occupancy only | 0.146 | 0.277 | 0.419 | 0.550 |
| equal weighting | 0.109 | 0.255 | 0.421 | 0.522 |
| constant weight of 0.1 | **0.171** | **0.319** | 0.461 | 0.578 |
| structure-first schedule | 0.149 | 0.293 | **0.485** | **0.580** |

All encoders are pretrained with the same settings. The values are means over three pretraining seeds with several finetuning runs each (from scratch: three finetuning runs).

## Environment

We use Python 3.11, PyTorch 2.7.0 and CUDA 11.8.

```bash
conda create -n structure-first python=3.11
conda activate structure-first
pip install -r requirements.txt
```

Detection also needs a CUDA extension for the IoU of rotated boxes. Compile it on a machine with a GPU, CUDA 11.8 (`nvcc`) and a C++ compiler:

```bash
pip install --no-build-isolation ./nerf_rpn/model/rotated_iou/cuda_op
```

## Dataset

- Pretraining: the [NeRF-MAE pretraining data](https://s3.amazonaws.com/tri-ml-public.s3.amazonaws.com/github/nerfmae/NeRF-MAE_pretrain.tar.gz) (65 GB)
- Detection: `front3d_rpn_data.zip` and `scannet_rpn_data.zip` from [NeRF-RPN](https://huggingface.co/datasets/lyclyc52/NeRF_RPN)

```
datasets
├── pretrain
│   ├── features
│   └── nerfmae_split.npz
└── finetune
    ├── front3d_rpn_data
    │   ├── features
    │   ├── obb
    │   └── 3dfront_split.npz
    └── scannet_rpn_data
        ├── features
        ├── obb
        └── scannet_split.npz
```

Semantic voxel labeling uses the same ScanNet grids. The labels are transferred from the meshes of [ScanNet](http://www.scan-net.org/) (`<scene>/<scene>_vh_clean_2.labels.ply`):

```bash
python scripts/prepare_scannet_labels.py \
    --scannet_path <folder with the ScanNet scenes> \
    --features_path datasets/finetune/scannet_rpn_data/features \
    --output_path datasets/finetune/scannet_rpn_data/voxel_labels
```

## Pretraining

```bash
bash scripts/pretrain.sh structure_first   # structure-first schedule
bash scripts/pretrain.sh constant_0.1      # constant color weight of 0.1
bash scripts/pretrain.sh equal             # equal weighting, the objective of NeRF-MAE
```

The script uses 8 GPUs with two scenes per GPU. On H200 GPUs, 300 epochs take about 12 hours. [`scripts/pretrain.sh`](scripts/pretrain.sh) also contains the other variants of the paper, and [`nerf_mae/model/mae/structure_first.py`](nerf_mae/model/mae/structure_first.py) contains the losses and the schedules.

## Finetuning

### 3D object detection

Finetune a detector with 10% of the Front3D labels on one GPU and evaluate it on the test split:

```bash
bash scripts/finetune_detection.sh front3d 0.1 \
    output/pretrain/structure_first_seed1/epoch_300.pt output/front3d_10

# training from scratch
bash scripts/finetune_detection.sh front3d 0.1 scratch output/front3d_10_scratch
```

For ScanNet, replace `front3d` with `scannet`. The script evaluates the checkpoint with the best AP@50 on the validation split and writes the results to `eval_test.json`. The labeled scenes are the first ones of the training split. For the random subsets in the paper, add `--subset_seed` with 11, 12, 13 or 14.

The paper also evaluates the detectors on the training scenes that were not used for finetuning (`--eval_split unused`) and with a changed input (`--input_change`), for example without color:

```bash
bash scripts/evaluate_detection.sh front3d output/front3d_10 \
    --eval_split unused --input_change no_color
```

### Semantic voxel labeling

```bash
bash scripts/finetune_voxel_labeling.sh 1.0 \
    output/pretrain/structure_first_seed1/epoch_300.pt output/labeling_100
```

## Citation

```bibtex
@article{ide2026structure,
  title   = {Structure over Appearance: Label-Efficient Pretraining
             for Neural Radiance Fields},
  author  = {Ide, Kohsuke and Yamada, Ryousuke and Qiu, Yue and
             Fukuhara, Yoshihiro and Kataoka, Hirokatsu and Satoh, Yutaka},
  journal = {arXiv preprint arXiv:2612.44466},
  year    = {2026}
}
```

## Acknowledgments

This code is based on [NeRF-MAE](https://github.com/zubair-irshad/NeRF-MAE) and [NeRF-RPN](https://github.com/lyclyc52/NeRF_RPN) and uses [Rotated_IoU](https://github.com/lilanxiao/Rotated_IoU). We thank the authors for releasing their code and data.

## License

Our own changes are released under the [MIT license](LICENSE). The repository also contains code of other projects under their own licenses, some of which only permit non-commercial use, in particular NeRF-MAE ([CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for its code and dataset) and FCOS. [`licenses/README.md`](licenses/README.md) lists them.
