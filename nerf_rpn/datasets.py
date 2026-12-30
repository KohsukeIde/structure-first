"""Datasets of NeRF grids, adapted from NeRF-RPN and NeRF-MAE.

A grid file <scene>.npz holds "rgbsigma" with the shape (W, L, H, 4): the color and the density of each voxel. The
datasets return the grid as a tensor (4, W, L, H) with the channels R, G, B and opacity. Boxes are oriented
boxes (x, y, z, w, l, h, theta) in voxels.
"""

import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

RESOLUTION = 160  # side length in voxels to which all grids are padded
OCCUPIED = 0.01  # threshold on the opacity of a voxel


def load_split(path):
    """Scene names of the splits: {"train": [...], "val": [...], "test": [...]}"""
    with np.load(path) as split:
        return {name: split[f"{name}_scenes"].tolist() for name in ("train", "val", "test")}


def labeled_scenes(scenes, percent_train=1.0, subset_seed=None):
    """The training scenes with labels: the first ones of the split, or a random subset if `subset_seed` is given."""
    if not 0 < percent_train <= 1:
        raise ValueError(f"percent_train is a fraction between 0 and 1, not {percent_train}")
    if subset_seed is not None and percent_train < 1.0:
        order = np.random.RandomState(subset_seed).permutation(len(scenes))
        scenes = [scenes[i] for i in order]
    return scenes[: int(percent_train * len(scenes))]


INPUT_CHANGES = ("none", "no_color", "half_contrast", "inverted", "gray", "darker", "brighter", "warmer", "half_opacity")


def change_input(x, change):
    """Change the color or the opacity of a grid (4, W, L, H), as in the tests with a changed input in the paper."""
    if change == "none":
        return x
    x = x.clone()
    rgb, occupied = x[:3], x[3] > OCCUPIED
    if change == "half_opacity":
        x[3] *= 0.5
    elif change in ("no_color", "half_contrast"):  # move the colors to the mean color of the occupied voxels
        mean = rgb[:, occupied].mean(1)[:, None, None, None]
        x[:3] = mean + {"no_color": 0.0, "half_contrast": 0.5}[change] * (rgb - mean)
    elif change in ("gray", "inverted"):
        brightness = (rgb * x.new_tensor([0.299, 0.587, 0.114])[:, None, None, None]).sum(0, keepdim=True)
        if change == "gray":
            x[:3] = brightness
        else:  # mirror the brightness at the mean brightness of the occupied voxels
            x[:3] = rgb + 2 * (brightness[:, occupied].mean() - brightness)
    else:
        factor = {"darker": (0.5, 0.5, 0.5), "brighter": (1.5, 1.5, 1.5), "warmer": (1.2, 1.0, 0.7)}[change]
        x[:3] = (rgb * x.new_tensor(factor)[:, None, None, None]).clamp(max=1)
    return x


class Front3DRPNDataset(torch.utils.data.Dataset):
    """Front3D detection scenes, or the grids of the pretraining data if `boxes_path` is None.

    Args:
        scenes: names of the scenes. Scenes without a grid file or without boxes are skipped.
        flip_prob: probability of flipping a scene along each horizontal axis.
        rotate_prob: probability of rotating a scene by 90 degrees.
        rot_scale_prob: probability of an additional small rotation and scaling (only with boxes).
        input_change: one of INPUT_CHANGES, applied before the augmentation.
        preload: keep all scenes in memory.
    """

    def __init__(
        self,
        features_path,
        boxes_path,
        scenes,
        flip_prob=0.0,
        rotate_prob=0.0,
        rot_scale_prob=0.0,
        input_change="none",
        preload=False,
    ):
        self.features_path = features_path
        self.boxes_path = boxes_path
        self.flip_prob = flip_prob
        self.rotate_prob = rotate_prob
        self.rot_scale_prob = rot_scale_prob
        self.input_change = input_change

        self.scenes = []
        for scene in scenes:
            if not os.path.isfile(self.grid_file(scene)):
                print(f"{scene} is skipped: no file {self.grid_file(scene)}")
            elif boxes_path is not None and len(np.load(os.path.join(boxes_path, scene + ".npy"))) == 0:
                print(f"{scene} is skipped: no boxes")
            else:
                self.scenes.append(scene)
        if not self.scenes:
            raise FileNotFoundError(f"no scene of the split found in {features_path}")
        self.data = [self.load(scene) for scene in tqdm(self.scenes)] if preload else None

    def __len__(self):
        return len(self.scenes)

    def __getitem__(self, index):
        scene = self.scenes[index]
        grid, boxes = self.data[index] if self.data is not None else self.load(scene)
        grid, boxes = self.augment(grid, boxes)
        return grid, boxes, scene

    def grid_file(self, scene):
        return os.path.join(self.features_path, scene + ".npz")

    def load_grid(self, scene):
        with np.load(self.grid_file(scene)) as features:
            grid = features["rgbsigma"]
        if grid.dtype != np.float32 or max(grid.shape[:3]) > RESOLUTION:
            raise ValueError(f"expected a float32 grid with at most {RESOLUTION}^3 voxels: {self.grid_file(scene)}")
        grid[..., -1] = self.density_to_alpha(grid[..., -1])
        grid = torch.from_numpy(np.transpose(grid, (3, 0, 1, 2)))
        return change_input(grid, self.input_change)

    def load(self, scene):
        boxes = None
        if self.boxes_path is not None:
            boxes = torch.from_numpy(np.load(os.path.join(self.boxes_path, scene + ".npy")))
        return self.load_grid(scene), boxes

    @staticmethod
    def density_to_alpha(density):
        return np.clip(1.0 - np.exp(-np.exp(density) / 100.0), 0.0, 1.0)

    def augment(self, grid, boxes):
        if max(self.flip_prob, self.rotate_prob, self.rot_scale_prob) == 0:
            return grid, boxes
        if boxes is not None:
            boxes = boxes.clone()

        if random.random() < self.rotate_prob:
            grid = torch.flip(torch.transpose(grid, 1, 2), [1])
            if boxes is not None:
                boxes[:, [0, 1, 3, 4]] = boxes[:, [1, 0, 4, 3]]
                boxes[:, 0] = grid.shape[1] - boxes[:, 0]

        for axis in (0, 1):
            if random.random() < self.flip_prob:
                grid = grid.flip(dims=[axis + 1])
                if boxes is not None:
                    boxes[:, axis] = grid.shape[axis + 1] - boxes[:, axis]
                    boxes[:, -1] = -boxes[:, -1]

        if boxes is not None and random.random() < self.rot_scale_prob:
            angle = random.uniform(-np.pi / 18, np.pi / 18)
            scale = random.uniform(0.9, 1.1)
            grid, boxes = rotate_and_scale_scene(grid, boxes, angle, scale)
        return grid, boxes

    @staticmethod
    def collate_fn(batch):
        """The grids of a batch have different sizes, so they stay in a list."""
        grids, boxes, scenes = zip(*batch)
        return list(grids), list(boxes), list(scenes)


class ScanNetRPNDataset(Front3DRPNDataset):
    """ScanNet detection scenes. Their NeRFs use a ReLU for the density instead of an exponential."""

    def __init__(self, *args, preload=True, **kwargs):
        super().__init__(*args, preload=preload, **kwargs)

    @staticmethod
    def density_to_alpha(density):
        return np.clip(1.0 - np.exp(-np.clip(density, 0, None) / 100.0), 0.0, 1.0)


class ScanNetSemanticDataset(ScanNetRPNDataset):
    """ScanNet grids with a class for each voxel: 1 to 20, 0 for empty and -1 for surfaces without annotation."""

    def __init__(self, features_path, labels_path, boxes_path, scenes, preload=False):
        super().__init__(features_path, boxes_path, scenes, preload=False)  # skips the scenes that detection skips
        self.labels_path = labels_path
        self.data = [self.load(scene) for scene in tqdm(self.scenes)] if preload else None

    def load(self, scene):
        grid = self.load_grid(scene)
        labels = np.load(os.path.join(self.labels_path, scene + ".npy"))
        if labels.shape != tuple(grid.shape[1:]) or not np.isin(labels, np.arange(-1, 21)).all() or labels.max() < 1:
            raise ValueError(f"invalid labels for {scene}")
        return grid, torch.from_numpy(labels).unsqueeze(0)


def rotate_and_scale_scene(grid, boxes, angle, scale):
    """Rotate a scene around the vertical axis and scale it, both with respect to its center."""
    xform = (
        torch.tensor(
            [
                [np.cos(angle), -np.sin(angle), 0],
                [np.sin(angle), np.cos(angle), 0],
                [0, 0, 1],
            ],
            dtype=torch.float,
        )
        * scale
    )

    # affine_grid would shear the grid
    res = grid.shape[1:]
    x = torch.linspace(-1, 1, res[0]) * res[0] / 2
    y = torch.linspace(-1, 1, res[1]) * res[1] / 2
    z = torch.linspace(-1, 1, res[2]) * res[2] / 2

    points = torch.stack(torch.meshgrid(x, y, z, indexing="ij"), dim=-1)
    points = points.reshape(-1, 3)
    points = points @ xform.T
    points = points[..., [2, 1, 0]]
    points = points.reshape(res[0], res[1], res[2], 3)

    points[..., 0] = points[..., 0] / (res[2] / 2)
    points[..., 1] = points[..., 1] / (res[1] / 2)
    points[..., 2] = points[..., 2] / (res[0] / 2)

    grid = F.grid_sample(grid.unsqueeze(0), points.unsqueeze(0), align_corners=True).squeeze(0)

    boxes = boxes.clone()
    boxes[:, 6] = boxes[:, 6] - angle
    boxes[:, 3:6] = boxes[:, 3:6] / scale

    center = torch.tensor(res).unsqueeze(0) / 2
    offset = boxes[:, :3] - center
    offset = offset @ (xform.to(boxes.dtype) / (scale * scale))
    boxes[:, :3] = offset + center

    return grid, boxes
