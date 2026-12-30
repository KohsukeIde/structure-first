#!/bin/bash
# Finetune a detector with a fraction of the labels on one GPU and evaluate it on the test split:
#
#   bash scripts/finetune_detection.sh front3d 0.1 output/pretrain/structure_first_seed1/epoch_300.pt output/front3d_10
#   bash scripts/finetune_detection.sh front3d 0.1 scratch output/front3d_10_scratch      # training from scratch
#
# The first argument is front3d or scannet. SEED sets the seed (default: 1).
# More options of nerf_rpn.run_fcos_pretrained can follow the output folder; they apply to training and evaluation, for
# example --input_change no_color.
set -e
cd "$(dirname "$0")/.."
usage() { sed -n '2,9p' scripts/finetune_detection.sh; exit 1; }

[ $# -ge 4 ] || usage
dataset=$1 fraction=$2 encoder=$3 output=$4

case $dataset in
  front3d) data=datasets/finetune/front3d_rpn_data; split=3dfront_split.npz ;;
  scannet) data=datasets/finetune/scannet_rpn_data; split=scannet_split.npz ;;
  *) usage ;;
esac
if [ "$encoder" = scratch ]; then backbone=(--scratch_backbone); else backbone=(--mae_checkpoint "$encoder"); fi

python -m nerf_rpn.run_fcos_pretrained --mode train --dataset "$dataset" \
  --features_path "$data/features" --boxes_path "$data/obb" --dataset_split "$data/$split" \
  --percent_train "$fraction" "${backbone[@]}" --seed "${SEED:-1}" --save_path "$output" "${@:5}"

bash scripts/evaluate_detection.sh "$dataset" "$output" "${@:5}"
