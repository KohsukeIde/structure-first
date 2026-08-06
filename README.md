# Structure First, Appearance Later: Label-Efficient Pretraining for Neural Radiance Fields

<!-- TODO(badges): arXiv / project page / venue, at de-anonymization -->

Official code release. Pretraining prioritizes structure (occupancy) before appearance,
yielding label-efficient transfer to 3D detection on NeRF scenes.

## Highlights

<!-- TODO: 3-4 bullets from the paper's contribution list (occupancy-target pretraining,
     label-efficiency at 10%/50% budgets, minimal intervention on the NeRF-MAE/NeRF-RPN stack) -->

## TODO

- [x] Pretraining code (`nerf_mae/`)
- [x] Finetuning / 3D detection code (`nerf_rpn/`)
- [ ] Pretrained checkpoints (external hosting; not stored in-repo)
- [ ] Dataset preparation walkthrough
- [ ] Demo notebook

## Environment

```bash
conda create -n structure-first python=3.9
pip install -r requirements.txt
```

<!-- TODO: CUDA/PyTorch versions actually used for the paper runs -->

## Dataset

Front3D and ScanNet NeRF grids, following the NeRF-RPN data layout.
<!-- TODO: download links + directory tree -->

## Pretraining

```bash
# TODO: the exact pretraining command (occupancy-target masked autoencoding)
python nerf_mae/run_pretrain.py --config <config>
```

## Finetuning (3D object detection)

```bash
# TODO: the exact finetuning command per label budget (10% / 50% / 100%)
python nerf_rpn/run_fcos.py --config <config>
```

## Acknowledgements

Built on [NeRF-RPN](https://github.com/lyclyc52/NeRF_RPN) and
[NeRF-MAE](https://github.com/zubair-irshad/NeRF-MAE); we thank the authors for their
releases.

## Citation

```bibtex
% TODO at de-anonymization
```

## License

MIT (see `LICENSE`; includes the upstream NeRF-RPN notice).
