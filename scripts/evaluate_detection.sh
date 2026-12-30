#!/bin/bash
# Evaluate the detector <output folder>/model_best.pt on the test split:
#
#   bash scripts/evaluate_detection.sh front3d output/front3d_10
#
# On the training scenes that were not used for finetuning, with a changed input:
#
#   bash scripts/evaluate_detection.sh front3d output/front3d_10 --eval_split unused --input_change no_color
#
# The results are written to <output folder>/eval_<split>[_<change>].json.
set -e
cd "$(dirname "$0")/.."
usage() { sed -n '2,10p' scripts/evaluate_detection.sh; exit 1; }

[ $# -ge 2 ] || usage
dataset=$1 output=$2

case $dataset in
  front3d) data=datasets/finetune/front3d_rpn_data; split=3dfront_split.npz ;;
  scannet) data=datasets/finetune/scannet_rpn_data; split=scannet_split.npz ;;
  *) usage ;;
esac

python -m nerf_rpn.run_fcos_pretrained --mode eval --dataset "$dataset" \
  --features_path "$data/features" --boxes_path "$data/obb" --dataset_split "$data/$split" \
  --checkpoint "$output/model_best.pt" --save_path "$output" "${@:3}"
