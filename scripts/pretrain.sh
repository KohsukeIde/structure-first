#!/bin/bash
# Pretrain an encoder with one weighting strategy of the paper on a machine with 8 GPUs:
#
#   bash scripts/pretrain.sh structure_first
#
# The final checkpoint is output/pretrain/<strategy>_seed<seed>/epoch_300.pt. SEED sets the seed (default: 1).
# More options of nerf_mae.run_swin_mae3d can follow the name of the strategy, for example --gpus 0-3.
set -e
cd "$(dirname "$0")/.."
usage() { sed -n '2,7p' scripts/pretrain.sh; exit 1; }

strategy=$1
case $strategy in
  structure_first)    options="--color_schedule cosine" ;;      # the color weight increases from 0 to 1
  constant_*)         options="--color_schedule constant --color_weight ${strategy#constant_}" ;;  # constant_0.1
  equal)              options="--color_schedule constant --color_weight 1" ;;  # equal weighting, as in NeRF-MAE
  occupancy_only)     options="--color_schedule constant --color_weight 0" ;;
  step)               options="--color_schedule step" ;;        # 0, then 1 after half of the epochs
  linear)             options="--color_schedule linear" ;;
  reverse)            options="--color_schedule cosine --color_weight_start 1 --color_weight_end 0" ;;
  uncertainty)        options="--uncertainty_weighting" ;;
  balanced_occupancy) options="--color_schedule constant --color_weight 0 --balanced_occupancy_loss" ;;
  shuffled_target)    options="--color_schedule cosine --shuffle_occupancy_target" ;;
  zero_input)         options="--color_schedule constant --color_weight 0 --zero_input" ;;
  *) usage ;;
esac

data=datasets/pretrain
seed=${SEED:-1}
python -m nerf_mae.run_swin_mae3d \
  --features_path "$data/features" --dataset_split "$data/nerfmae_split.npz" \
  --save_path "output/pretrain/${strategy}_seed${seed}" --seed "$seed" --gpus 0-7 $options "${@:2}"
