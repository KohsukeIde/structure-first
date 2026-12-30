"""Voxel labels for ScanNet: transfer the annotations of the meshes to the voxels of the NeRF grids.

Points are sampled on the annotated mesh <scannet_path>/<scene>/<scene>_vh_clean_2.labels.ply, and each voxel gets the
most frequent label of its points. The output <output_path>/<scene>.npy contains the classes 1 to 20, 0 for empty voxels
and -1 for surfaces with other annotations or without annotation. The grids of NeRF-RPN have the coordinates of the
meshes, so the axis alignment of ScanNet is not applied.
"""

import argparse
import os

import numpy as np
from tqdm import tqdm

BENCHMARK_CLASSES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16, 24, 28, 33, 34, 36, 39]  # NYU40 ids

VERTEX = np.dtype(
    [("x", "<f4"), ("y", "<f4"), ("z", "<f4")]
    + [("red", "u1"), ("green", "u1"), ("blue", "u1"), ("alpha", "u1"), ("label", "<u2")]
)
FACE = np.dtype([("count", "u1"), ("vertices", "<i4", (3,))])


def read_mesh(path):
    """Vertices (V, 3), NYU40 label of each vertex (V,) and triangles (F, 3) of an annotated ScanNet mesh."""
    with open(path, "rb") as f:
        header = []
        while not header or header[-1] != "end_header":
            line = f.readline()
            if not line:
                raise ValueError(f"{path} is not a PLY file")
            header.append(line.decode("ascii").strip())
        counts = {line.split()[1]: int(line.split()[2]) for line in header if line.startswith("element ")}
        properties = [line.split()[-1] for line in header if line.startswith("property ")]
        if "format binary_little_endian 1.0" not in header or properties != [*VERTEX.names, "vertex_indices"]:
            raise ValueError(f"{path} does not have the format of an annotated ScanNet mesh")
        vertices = np.fromfile(f, VERTEX, counts["vertex"])
        faces = np.fromfile(f, FACE, counts["face"])
    if not (faces["count"] == 3).all():
        raise ValueError(f"{path} contains faces that are not triangles")
    points = np.column_stack([vertices[axis] for axis in ("x", "y", "z")]).astype(float)
    return points, vertices["label"], faces["vertices"]


def sample_surface(vertices, labels, faces, voxel_size, samples_per_voxel, rng, chunk=250000):
    """Uniform points on the surface. The label of a point is the majority of the three vertices of its triangle."""
    triangles = vertices[faces]
    areas = np.linalg.norm(
        np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1
    ) / 2
    sorted_labels = np.sort(labels[faces], axis=1)
    majority = np.where(sorted_labels[:, 1] == sorted_labels[:, 2], sorted_labels[:, 1], sorted_labels[:, 0])
    num_points = int(np.ceil(areas.sum() * samples_per_voxel / voxel_size**2))
    for start in range(0, num_points, chunk):
        ids = rng.choice(len(faces), min(chunk, num_points - start), p=areas / areas.sum())
        u, v = rng.random((len(ids), 2)).T
        u = np.sqrt(u)
        weights = np.stack([1 - u, u * (1 - v), u * v], axis=1)
        yield (weights[:, :, None] * triangles[ids]).sum(axis=1), majority[ids]


def voxel_labels(mesh_file, grid_file, samples_per_voxel=32, seed=1):
    vertices, labels, faces = read_mesh(mesh_file)
    with np.load(grid_file) as grid:
        resolution = tuple(int(n) for n in grid["resolution"])
        lower, upper = grid["bbox_min"], grid["bbox_max"]

    class_of = np.zeros(65536, dtype=np.int64)  # 0: not one of the 20 classes
    class_of[BENCHMARK_CLASSES] = np.arange(1, 21)

    voxel_size = min(0.05, float(np.min((upper - lower) / resolution)))
    samples = sample_surface(vertices, labels, faces, voxel_size, samples_per_voxel, np.random.default_rng(seed))
    votes = np.zeros((int(np.prod(resolution)), 21), dtype=np.uint32)
    for points, point_labels in samples:
        index = np.floor((points - lower) / (upper - lower) * resolution).astype(np.int64)
        inside = ((index >= 0) & (index < resolution)).all(axis=1)
        voxels = np.ravel_multi_index(index[inside].T, resolution)
        np.add.at(votes, (voxels, class_of[point_labels[inside]]), 1)

    result = votes.argmax(axis=1).astype(np.int16)
    result[(votes.sum(axis=1) > 0) & (result == 0)] = -1
    return result.reshape(resolution)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scannet_path", required=True, help="folder with the ScanNet scenes")
    parser.add_argument("--features_path", required=True, help="folder with the NeRF grids <scene>.npz")
    parser.add_argument("--output_path", required=True)
    args = parser.parse_args()

    os.makedirs(args.output_path, exist_ok=True)
    for name in tqdm(sorted(os.listdir(args.features_path))):
        scene, extension = os.path.splitext(name)
        if extension == ".npz":
            mesh_file = os.path.join(args.scannet_path, scene, f"{scene}_vh_clean_2.labels.ply")
            labels = voxel_labels(mesh_file, os.path.join(args.features_path, name))
            np.save(os.path.join(args.output_path, f"{scene}.npy"), labels)
