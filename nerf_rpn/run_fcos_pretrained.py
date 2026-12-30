"""Finetuning and evaluation of 3D object detectors with the anchor-free (FCOS) head of NeRF-RPN.

The default options are the finetuning settings of the paper. scripts/finetune_detection.sh trains and tests a detector.
"""

import argparse
import json
import os
import random
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from nerf_rpn.datasets import (
    INPUT_CHANGES,
    RESOLUTION,
    Front3DRPNDataset,
    ScanNetRPNDataset,
    labeled_scenes,
    load_split,
)
from nerf_rpn.eval import evaluate_box_proposals_ap, evaluate_box_proposals_recall
from nerf_rpn.model.fcos.fcos import FCOSOverNeRF
from nerf_rpn.model.feature_extractor import SwinTransformer_FPN_Pretrained_Skip
from nerf_rpn.train_utils import check_resume, get_logger, launch, loader_seeding, parse_gpus, set_random_seed

# Settings of the FCOS head in NeRF-RPN
HEAD = SimpleNamespace(
    num_convs=4,
    norm_reg_targets=True,
    centerness_on_reg=True,
    rotated_bbox=True,
    center_sampling_radius=1.5,
    iou_loss_type="iou",
    pre_nms_thresh=0.0,
    pre_nms_top_n=2500,
    nms_thresh=0.3,
    fpn_post_nms_top_n=2500,
    min_size=0.0,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--mode", default="train", choices=["train", "eval"])
    parser.add_argument("--dataset", default="front3d", choices=["front3d", "scannet"])
    parser.add_argument("--features_path", required=True, help="folder with the grids <scene>.npz")
    parser.add_argument("--boxes_path", required=True, help="folder with the oriented boxes <scene>.npy")
    parser.add_argument("--dataset_split", required=True, help="npz file with train_scenes, val_scenes and test_scenes")
    parser.add_argument("--save_path", required=True, help="folder for the checkpoints and the results")

    parser.add_argument("--mae_checkpoint", default=None, help="pretraining checkpoint for the encoder")
    parser.add_argument("--scratch_backbone", action="store_true", help="train from scratch")
    parser.add_argument("--percent_train", type=float, default=1.0, help="fraction of the training scenes with labels")
    parser.add_argument("--subset_seed", type=int, default=None,
                        help="draw the labeled scenes at random instead of taking the first ones of the split")
    parser.add_argument("--input_change", default="none", choices=INPUT_CHANGES,
                        help="change the color or the opacity of all input grids")

    training = parser.add_argument_group("training")
    training.add_argument("--num_epochs", type=int, default=1000)
    training.add_argument("--batch_size", type=int, default=2, help="total batch size of all GPUs")
    training.add_argument("--lr", type=float, default=1e-4, help="maximum learning rate of the one-cycle schedule")
    training.add_argument("--weight_decay", type=float, default=1e-3)
    training.add_argument("--clip_grad_norm", type=float, default=0.1)
    training.add_argument("--rotate_prob", type=float, default=0.5)
    training.add_argument("--flip_prob", type=float, default=0.5)
    training.add_argument("--rot_scale_prob", type=float, default=0.5)
    training.add_argument("--preload", action="store_true", help="keep all scenes in memory (always for ScanNet)")
    training.add_argument("--gpus", default="0", help='for example "0" or "0-3"')
    training.add_argument("--seed", type=int, default=1)
    training.add_argument("--deterministic", action="store_true")
    training.add_argument("--resume", action="store_true", help="continue from <save_path>/checkpoint_last.pt")
    training.add_argument("--eval_interval", type=int, default=10, help="epochs between two validations")
    training.add_argument("--log_interval", type=int, default=10, help="iterations between two lines of the log")

    evaluation = parser.add_argument_group("evaluation")
    evaluation.add_argument("--checkpoint", default=None, help="detector to evaluate")
    evaluation.add_argument("--eval_split", default="test", choices=["test", "val", "unused"],
                            help="unused: the training scenes that had no labels when this detector was trained")
    evaluation.add_argument("--output_proposals", action="store_true", help="save the predicted boxes of each scene")

    args = parser.parse_args()
    if args.mode == "train" and bool(args.mae_checkpoint) == args.scratch_backbone:
        parser.error("training needs either --mae_checkpoint or --scratch_backbone")
    if args.mode == "eval":
        if not args.checkpoint:
            parser.error("evaluation needs --checkpoint")
        args.gpus = str(parse_gpus(args.gpus)[0])  # evaluation runs on one GPU
    return args


def build_model(args, world_size=1):
    backbone = SwinTransformer_FPN_Pretrained_Skip(args.mae_checkpoint)
    return FCOSOverNeRF(
        args=HEAD, backbone=backbone, fpn_strides=[4, 8, 16, 32], world_size=world_size, resolution=RESOLUTION
    ).cuda()


def build_dataset(args, scenes, **augmentation):
    dataset = {"front3d": Front3DRPNDataset, "scannet": ScanNetRPNDataset}[args.dataset]
    preload = args.preload or args.dataset == "scannet"
    return dataset(
        args.features_path, args.boxes_path, scenes, input_change=args.input_change, preload=preload, **augmentation
    )


@torch.no_grad()
def detect(model, dataset, batch_size):
    """Predicted boxes (x, y, z, w, l, h, theta), scores and ground-truth boxes of every scene."""
    model.eval()
    loader = DataLoader(
        dataset, batch_size=batch_size, num_workers=4, collate_fn=dataset.collate_fn, generator=torch.Generator()
    )
    boxes, scores, gt_boxes = [], [], []
    for grids, gt, _ in tqdm(loader, desc="evaluation"):
        predicted, _, score = model([grid.cuda() for grid in grids])
        boxes += [box[:, 1:].cpu() for box in predicted]  # the first column is the level of the feature pyramid
        scores += [s.cpu() for s in score]
        gt_boxes += gt
    return boxes, scores, gt_boxes


def average_precision(detections, iou_thresh):
    return evaluate_box_proposals_ap(*detections, iou_thresh=iou_thresh)["ap"].item()


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(),
    }


def set_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"])


def train(args, rank, world_size):
    torch.multiprocessing.set_sharing_strategy("file_system")
    set_random_seed(args.seed, args.deterministic)
    logger = get_logger(args.save_path, rank)
    logger.info(vars(args))

    model = build_model(args, world_size)
    ddp = model
    if world_size > 1:
        ddp = DistributedDataParallel(model, device_ids=[torch.cuda.current_device()], find_unused_parameters=True)

    split = load_split(args.dataset_split)
    train_set = build_dataset(
        args,
        labeled_scenes(split["train"], args.percent_train, args.subset_seed),
        flip_prob=args.flip_prob,
        rotate_prob=args.rotate_prob,
        rot_scale_prob=args.rot_scale_prob,
    )
    val_set = build_dataset(args, split["val"]) if rank == 0 else None
    sampler = DistributedSampler(train_set, seed=args.seed) if world_size > 1 else None
    seeding = loader_seeding(args.seed, rank)
    loader = DataLoader(
        train_set,
        batch_size=args.batch_size // world_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=2 if world_size > 1 else 4,
        pin_memory=True,
        collate_fn=train_set.collate_fn,
        **seeding,
    )
    logger.info(f"{len(train_set)} labeled scenes: {train_set.scenes}")

    parameters = [{"params": list(model.fcos_module.parameters())}, {"params": list(model.backbone.parameters())}]
    optimizer = AdamW(parameters, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = OneCycleLR(optimizer, max_lr=args.lr, total_steps=args.num_epochs * len(loader))

    first_epoch, best_ap50 = 1, -1.0
    last_checkpoint = os.path.join(args.save_path, "checkpoint_last.pt")
    if args.resume:
        checkpoint = torch.load(last_checkpoint, map_location="cpu", weights_only=False)
        check_resume(checkpoint, args)
        model.backbone.load_state_dict(checkpoint["backbone_state_dict"])
        model.fcos_module.load_state_dict(checkpoint["fcos_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        first_epoch, best_ap50 = checkpoint["epoch"] + 1, checkpoint["best_ap50"]
        set_rng_state(checkpoint["rng_state"])
        seeding["generator"].set_state(checkpoint["loader_state"])
        logger.info(f"continue from epoch {first_epoch}")

    for epoch in range(first_epoch, args.num_epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)
        ddp.train()
        for i, (grids, boxes, _) in enumerate(loader):
            _, losses, _ = ddp([grid.cuda() for grid in grids], [box.cuda() for box in boxes])
            loss = losses["loss_cls"] + losses["loss_reg"] + losses["loss_centerness"]
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ddp.parameters(), args.clip_grad_norm)
            optimizer.step()
            scheduler.step()
            if i % args.log_interval == 0:
                logger.info(f"epoch {epoch} [{i}/{len(loader)}]  loss: {loss.item():.4f}")
        if rank != 0 or (epoch % args.eval_interval != 0 and epoch != args.num_epochs):
            continue

        detections = detect(model, val_set, args.batch_size // world_size)
        ap50, ap25 = average_precision(detections, 0.5), average_precision(detections, 0.25)
        logger.info(f"epoch {epoch}  validation AP@50: {ap50:.4f}  AP@25: {ap25:.4f}")
        checkpoint = {
            "epoch": epoch,
            "backbone_state_dict": model.backbone.state_dict(),
            "fcos_state_dict": model.fcos_module.state_dict(),
            "train_args": vars(args),
            "val_ap50": ap50,
            "val_ap25": ap25,
        }
        if ap50 > best_ap50:  # the detector for the test has the highest AP@50 on the validation scenes
            best_ap50 = ap50
            torch.save(checkpoint, os.path.join(args.save_path, "model_best.pt"))
        checkpoint.update(
            optimizer_state_dict=optimizer.state_dict(),
            scheduler_state_dict=scheduler.state_dict(),
            best_ap50=best_ap50,
            rng_state=rng_state(),
            loader_state=seeding["generator"].get_state(),
        )
        torch.save(checkpoint, last_checkpoint + ".tmp")
        os.replace(last_checkpoint + ".tmp", last_checkpoint)


def evaluate(args, rank, world_size):
    os.makedirs(args.save_path, exist_ok=True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    args.mae_checkpoint = None
    model = build_model(args)
    model.backbone.load_state_dict(checkpoint["backbone_state_dict"])
    model.fcos_module.load_state_dict(checkpoint["fcos_state_dict"])

    split = load_split(args.dataset_split)
    if args.eval_split == "unused":
        trained = checkpoint["train_args"]
        labeled = labeled_scenes(split["train"], trained["percent_train"], trained.get("subset_seed"))
        scenes = [scene for scene in split["train"] if scene not in labeled]
        if not scenes:
            raise SystemExit("this detector was trained with all labels, so there are no unused scenes")
    else:
        scenes = split[args.eval_split]
    dataset = build_dataset(args, scenes)
    detections = detect(model, dataset, args.batch_size)

    results = {"checkpoint": args.checkpoint, "split": args.eval_split, "input_change": args.input_change}
    results["num_scenes"] = len(dataset)
    for iou in (0.25, 0.5, 0.75):
        results[f"AP@{100 * iou:.0f}"] = average_precision(detections, iou)
    for limit in (300, 1000, 2500):
        for iou in (0.25, 0.5):
            recall = evaluate_box_proposals_recall(*detections, thresholds=torch.tensor([iou]), limit=limit)
            results[f"recall@{100 * iou:.0f} top {limit}"] = recall["ar"].item()
    print(json.dumps(results, indent=2))
    change = "" if args.input_change == "none" else f"_{args.input_change}"
    with open(os.path.join(args.save_path, f"eval_{args.eval_split}{change}.json"), "w") as f:
        json.dump(results, f, indent=2)

    if args.output_proposals:
        folder = os.path.join(args.save_path, f"proposals_{args.eval_split}{change}")
        os.makedirs(folder, exist_ok=True)
        for scene, boxes, scores in zip(dataset.scenes, *detections[:2]):
            np.savez(os.path.join(folder, f"{scene}.npz"), proposals=boxes.numpy(), scores=scores.numpy())


if __name__ == "__main__":
    args = parse_args()
    launch(train if args.mode == "train" else evaluate, args)
