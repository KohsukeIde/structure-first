"""Seeding, logging and multi-GPU launch shared by the training programs."""

import logging
import os
import random
import socket
import sys
from functools import partial

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def set_random_seed(seed, deterministic=False, benchmark=True):
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = benchmark and not deterministic
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _seed_worker(worker_id, seed):
    random.seed(seed + worker_id)
    np.random.seed(seed + worker_id)
    torch.manual_seed(seed + worker_id)


def loader_seeding(seed, rank=0):
    """Arguments of a DataLoader that make the order of the scenes and the augmentation follow the seed."""
    seed = seed + 1000 * rank
    generator = torch.Generator()
    generator.manual_seed(seed)
    return dict(worker_init_fn=partial(_seed_worker, seed=seed), generator=generator)


def get_logger(save_path, rank=0):
    """Log to the console and to <save_path>/train.log on the first GPU only."""
    logger = logging.getLogger("structure_first")
    logger.setLevel(logging.INFO if rank == 0 else logging.ERROR)
    logger.propagate = False
    handlers = [logging.StreamHandler(sys.stdout)]
    if rank == 0:
        os.makedirs(save_path, exist_ok=True)
        handlers.append(logging.FileHandler(os.path.join(save_path, "train.log")))
    for handler in handlers:
        handler.setFormatter(logging.Formatter("[%(asctime)s] %(message)s"))
        logger.addHandler(handler)
    return logger


def parse_gpus(text):
    """ "0-3,6" -> [0, 1, 2, 3, 6] """
    gpus = []
    for token in text.split(","):
        first, _, last = token.partition("-")
        gpus.extend(range(int(first), int(last or first) + 1))
    if not gpus or len(set(gpus)) < len(gpus):
        raise ValueError(f"invalid list of GPUs: {text}")
    return gpus


def check_resume(checkpoint, args):
    """A resumed run needs the settings that it was started with."""
    free = ("resume", "gpus", "preload", "log_interval", "checkpoint_interval", "eval_interval", "output_proposals")
    changed = [
        name
        for name, value in vars(args).items()
        if name not in free and not name.endswith(("_path", "_split")) and checkpoint["train_args"].get(name) != value
    ]
    if changed:
        raise ValueError(f"these options differ from the interrupted run: {changed}")


def _worker(rank, run, args, gpus, init_method):
    dist.init_process_group("nccl", init_method=init_method, world_size=len(gpus), rank=rank)
    torch.cuda.set_device(gpus[rank])
    run(args, rank, len(gpus))
    dist.destroy_process_group()


def launch(run, args):
    """Call run(args, rank, world_size) in one process for each GPU in args.gpus."""
    gpus = parse_gpus(args.gpus)
    if args.batch_size % len(gpus) != 0:
        raise ValueError(f"--batch_size has to be a multiple of the number of GPUs ({len(gpus)})")
    if len(gpus) == 1:
        torch.cuda.set_device(gpus[0])
        run(args, 0, 1)
        return
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(_worker, nprocs=len(gpus), args=(run, args, gpus, f"tcp://127.0.0.1:{port}"), join=True)
