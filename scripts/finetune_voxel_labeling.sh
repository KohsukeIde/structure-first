#!/bin/bash
# Finetune semantic voxel labeling on ScanNet on one GPU and evaluate it on the test split:
#
#   bash scripts/finetune_voxel_labeling.sh 1.0 output/pretrain/structure_first_seed1/epoch_300.pt output/labeling_100
#   bash scripts/finetune_voxel_labeling.sh 1.0 scratch output/labeling_100_scratch      # training from scratch
#
# The first argument is the fraction of the labels. SEED sets the seed (default: 1).
# More options of nerf_rpn.run_voxel_semantics can follow the output folder.
set -e
cd "$(dirname "$0")/.."
usage() { sed -n '2,8p' scripts/finetune_voxel_labeling.sh; exit 1; }

[ $# -ge 3 ] || usage
fraction=$1 encoder=$2 output=$3
data=datasets/finetune/scannet_rpn_data
if [ "$encoder" = scratch ]; then backbone=(--scratch_backbone); else backbone=(--mae_checkpoint "$encoder"); fi

python -m nerf_rpn.run_voxel_semantics --mode train \
  --features_path "$data/features" --boxes_path "$data/obb" --labels_path "$data/voxel_labels" \
  --dataset_split "$data/scannet_split.npz" \
  --percent_train "$fraction" "${backbone[@]}" --seed "${SEED:-1}" --save_path "$output" "${@:4}"
