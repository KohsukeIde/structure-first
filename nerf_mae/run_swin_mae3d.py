"""Pretraining on NeRF grids with separate weights for the occupancy and the color loss.

The default options are the structure-first schedule and the pretraining settings of the paper.
scripts/pretrain.sh starts the variants by name.
"""

import argparse
import os

import torch
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from nerf_mae.model.mae.structure_first import StructureFirstMAE3D, color_weight
from nerf_rpn.datasets import Front3DRPNDataset, load_split
from nerf_rpn.train_utils import check_resume, get_logger, launch, loader_seeding, set_random_seed


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--features_path", required=True, help="folder with the grids <scene>.npz")
    parser.add_argument("--dataset_split", required=True, help="npz file with train_scenes, val_scenes and test_scenes")
    parser.add_argument("--save_path", required=True, help="folder for the checkpoints and the log")

    objective = parser.add_argument_group("objective")
    objective.add_argument("--color_schedule", default="cosine", choices=["constant", "cosine", "linear", "step"])
    objective.add_argument("--color_weight", type=float, default=1.0, help="weight for --color_schedule constant")
    objective.add_argument("--color_weight_start", type=float, default=0.0, help="weight at the start of a schedule")
    objective.add_argument("--color_weight_end", type=float, default=1.0, help="weight at the end of a schedule")
    objective.add_argument("--balanced_occupancy_loss", action="store_true",
                           help="same total weight for occupied and empty voxels in the occupancy loss")
    objective.add_argument("--uncertainty_weighting", action="store_true",
                           help="learned weights for both losses, in place of the color weight")
    objective.add_argument("--shuffle_occupancy_target", action="store_true",
                           help="shuffle the occupancy target across the voxels of a scene")
    objective.add_argument("--zero_input", action="store_true", help="set the input of the encoder to zero")

    training = parser.add_argument_group("training")
    training.add_argument("--masking_prob", type=float, default=0.75)
    training.add_argument("--num_epochs", type=int, default=300)
    training.add_argument("--batch_size", type=int, default=16, help="total batch size of all GPUs")
    training.add_argument("--lr", type=float, default=1e-3, help="maximum learning rate of the one-cycle schedule")
    training.add_argument("--weight_decay", type=float, default=0.0)
    training.add_argument("--clip_grad_norm", type=float, default=0.1)
    training.add_argument("--rotate_prob", type=float, default=0.5)
    training.add_argument("--flip_prob", type=float, default=0.5)
    training.add_argument("--gpus", default="0", help='for example "0" or "0-7"')
    training.add_argument("--seed", type=int, default=1)
    training.add_argument("--deterministic", action="store_true")
    training.add_argument("--resume", default=None, help="checkpoint of an interrupted run")
    training.add_argument("--checkpoint_interval", type=int, default=50, help="epochs between two checkpoints")
    training.add_argument("--log_interval", type=int, default=30, help="iterations between two lines of the log")
    return parser.parse_args()


def run(args, rank, world_size):
    torch.multiprocessing.set_sharing_strategy("file_system")
    set_random_seed(args.seed, args.deterministic)
    logger = get_logger(args.save_path, rank)
    logger.info(vars(args))

    model = StructureFirstMAE3D(
        masking_prob=args.masking_prob,
        balanced_occupancy_loss=args.balanced_occupancy_loss,
        uncertainty_weighting=args.uncertainty_weighting,
        shuffle_occupancy_target=args.shuffle_occupancy_target,
        zero_input=args.zero_input,
    ).cuda()
    ddp = DistributedDataParallel(model, device_ids=[torch.cuda.current_device()]) if world_size > 1 else model

    split = load_split(args.dataset_split)
    train_set = Front3DRPNDataset(
        args.features_path, None, split["train"], flip_prob=args.flip_prob, rotate_prob=args.rotate_prob
    )
    sampler = DistributedSampler(train_set, seed=args.seed) if world_size > 1 else None
    loader = DataLoader(
        train_set,
        batch_size=args.batch_size // world_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=2 if world_size > 1 else 4,
        pin_memory=True,
        collate_fn=train_set.collate_fn,
        **loader_seeding(args.seed, rank),
    )
    optimizer = AdamW(ddp.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = OneCycleLR(optimizer, max_lr=args.lr, total_steps=args.num_epochs * len(loader))
    logger.info(f"{len(train_set)} training scenes, {len(loader)} iterations per epoch")

    first_epoch = 1
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        check_resume(checkpoint, args)
        model.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        first_epoch = checkpoint["epoch"] + 1
        # the checkpoint has no random states, so the remaining epochs get a seed of their own
        set_random_seed(args.seed + first_epoch, args.deterministic)
        loader.generator.manual_seed(args.seed + first_epoch)
        logger.info(f"continue {args.resume} from epoch {first_epoch}")

    for epoch in range(first_epoch, args.num_epochs + 1):
        if args.color_schedule == "constant":
            model.color_weight = args.color_weight
        else:
            model.color_weight = color_weight(
                epoch, args.num_epochs, args.color_schedule, args.color_weight_start, args.color_weight_end
            )
        if sampler is not None:
            sampler.set_epoch(epoch)
        ddp.train()
        for i, (grids, _, _) in enumerate(loader):
            losses = ddp([grid.cuda() for grid in grids])
            optimizer.zero_grad(set_to_none=True)
            losses["loss"].backward()
            torch.nn.utils.clip_grad_norm_(ddp.parameters(), args.clip_grad_norm)
            optimizer.step()
            scheduler.step()
            if i % args.log_interval == 0:
                values = torch.stack([v.detach() for v in losses.values()])
                if world_size > 1:
                    torch.distributed.all_reduce(values)
                    values /= world_size
                logger.info(
                    f"epoch {epoch} [{i}/{len(loader)}]  color weight: {model.color_weight:.4f}  "
                    + "  ".join(f"{name}: {value:.4f}" for name, value in zip(losses, values.tolist()))
                )
        if rank == 0 and (epoch == args.num_epochs or epoch % args.checkpoint_interval == 0):
            checkpoint = {
                "epoch": epoch,
                "state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "train_args": vars(args),
            }
            torch.save(checkpoint, os.path.join(args.save_path, f"epoch_{epoch}.pt"))


if __name__ == "__main__":
    launch(run, parse_args())
