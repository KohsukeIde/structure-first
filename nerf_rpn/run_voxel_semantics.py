"""Finetuning and evaluation of semantic voxel labeling on ScanNet (20 classes).

The default options are the settings of the paper. After the training, the network with the highest mIoU on the
validation scenes is evaluated on the test scenes. scripts/prepare_scannet_labels.py makes the labels.
"""

import argparse
import json
import os

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader

from nerf_rpn.datasets import ScanNetSemanticDataset, labeled_scenes, load_split
from nerf_rpn.model.feature_extractor import SwinTransformer_VoxelSemantics_Pretrained_Skip
from nerf_rpn.train_utils import get_logger, set_random_seed

CLASSES = [
    "wall", "floor", "cabinet", "bed", "chair", "sofa", "table", "door", "window", "bookshelf", "picture", "counter",
    "desk", "curtain", "refrigerator", "shower curtain", "toilet", "sink", "bathtub", "other furniture",
]  # fmt: skip
NUM_LABELS = len(CLASSES) + 1  # label 0: empty voxels


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--mode", default="train", choices=["train", "eval"])
    parser.add_argument("--features_path", required=True, help="folder with the grids <scene>.npz")
    parser.add_argument("--labels_path", required=True, help="folder with the voxel labels <scene>.npy")
    parser.add_argument("--boxes_path", required=True, help="scenes without boxes are skipped as in detection")
    parser.add_argument("--dataset_split", required=True, help="npz file with train_scenes, val_scenes and test_scenes")
    parser.add_argument("--save_path", required=True, help="folder for the checkpoint and the results")
    parser.add_argument("--mae_checkpoint", default=None, help="pretraining checkpoint")
    parser.add_argument("--scratch_backbone", action="store_true", help="train from scratch")
    parser.add_argument("--checkpoint", default=None, help="network to evaluate")
    parser.add_argument("--percent_train", type=float, default=1.0, help="fraction of the training scenes with labels")
    parser.add_argument("--num_epochs", type=int, default=1000)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-4, help="maximum learning rate of the one-cycle schedule")
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--clip_grad_norm", type=float, default=0.1)
    parser.add_argument("--eval_interval", type=int, default=20, help="epochs between two validations")
    parser.add_argument("--preload", action="store_true", help="keep all scenes in memory")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if args.mode == "train" and bool(args.mae_checkpoint) == args.scratch_backbone:
        parser.error("training needs either --mae_checkpoint or --scratch_backbone")
    if args.mode == "eval" and not args.checkpoint:
        parser.error("evaluation needs --checkpoint")
    return args


def predict(model, batch):
    grids, labels, _ = batch
    labels, _ = model.base.pad([label.cuda().long() for label in labels])
    return model([grid.cuda() for grid in grids]), labels.squeeze(1)


def semantic_loss(logits, labels):
    """Cross-entropy of the annotated voxels. Empty voxels (0) and surfaces without annotation (-1) are ignored."""
    valid = labels > 0
    return F.cross_entropy(logits.movedim(1, -1)[valid], labels[valid])


@torch.no_grad()
def evaluate(model, loader):
    """IoU of each class over the annotated voxels of all scenes, and their mean."""
    model.eval()
    confusion = 0
    for batch in loader:
        logits, labels = predict(model, batch)
        valid = labels > 0
        pairs = labels[valid] * NUM_LABELS + logits.argmax(1)[valid]
        confusion = confusion + torch.bincount(pairs, minlength=NUM_LABELS**2).cpu()
    confusion = confusion.reshape(NUM_LABELS, NUM_LABELS).double()
    intersection = confusion.diagonal()[1:]
    annotated = confusion.sum(1)[1:]
    iou = intersection / (annotated + confusion.sum(0)[1:] - intersection + 1e-10)
    return {
        "mIoU": iou.mean().item(),
        "mAcc": (intersection / (annotated + 1e-10)).mean().item(),
        "IoU": dict(zip(CLASSES, iou.tolist())),
    }


def main():
    args = parse_args()
    set_random_seed(args.seed, benchmark=False)
    logger = get_logger(args.save_path)
    logger.info(vars(args))

    split = load_split(args.dataset_split)
    split["train"] = labeled_scenes(split["train"], args.percent_train)
    datasets = {
        name: ScanNetSemanticDataset(
            args.features_path, args.labels_path, args.boxes_path, scenes, preload=args.preload
        )
        for name, scenes in split.items()
    }
    loaders = {
        name: DataLoader(dataset, args.batch_size, shuffle=name == "train", collate_fn=dataset.collate_fn)
        for name, dataset in datasets.items()
    }
    logger.info(f"scenes: { {name: len(dataset) for name, dataset in datasets.items()} }")

    model = SwinTransformer_VoxelSemantics_Pretrained_Skip(
        args.mae_checkpoint if args.mode == "train" else None, out_channels=NUM_LABELS
    ).cuda()

    checkpoint_path = args.checkpoint
    if args.mode == "train":
        checkpoint_path = os.path.join(args.save_path, "model_best.pt")
        optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = OneCycleLR(optimizer, max_lr=args.lr, total_steps=args.num_epochs * len(loaders["train"]))
        best = -1.0
        for epoch in range(1, args.num_epochs + 1):
            model.train()
            for batch in loaders["train"]:
                loss = semantic_loss(*predict(model, batch))
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad_norm, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
            logger.info(f"epoch {epoch}  loss: {loss.item():.6f}")
            if epoch % args.eval_interval == 0 or epoch == args.num_epochs:
                result = evaluate(model, loaders["val"])
                logger.info(f"epoch {epoch}  validation mIoU: {result['mIoU']:.4f}")
                if result["mIoU"] > best:
                    best = result["mIoU"]
                    state = {"epoch": epoch, "state_dict": model.state_dict(), "val": result, "train_args": vars(args)}
                    torch.save(state, checkpoint_path)

    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu", weights_only=False)["state_dict"])
    result = {"checkpoint": checkpoint_path, "split": "test", **evaluate(model, loaders["test"])}
    logger.info(json.dumps(result, indent=2))
    with open(os.path.join(args.save_path, "eval_test.json"), "w") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
