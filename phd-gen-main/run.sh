#!/bin/bash

# ===== 你需要先定义这些 =====
seq_name=scene-0383
datadir=/root/autodl-tmp/HUGSIM/dataset
modeldir=/root/autodl-tmp/HUGSIM/output
dataset_name=nusc   # ⚠️ 注意大小写，通常是 nuscenes
gpu_id=0

# ===== 脚本 =====
seq=${seq_name}
input_path=${datadir}/${seq}
output_path=${modeldir}/${seq}
mkdir -p ${output_path}

CUDA_VISIBLE_DEVICES=${gpu_id} \
python -u train_ground.py \
  --data_cfg ./configs/${dataset_name}.yaml \
  --source_path ${input_path} \
  --model_path ${output_path}

CUDA_VISIBLE_DEVICES=${gpu_id} \
python -u train.py \
  --data_cfg ./configs/${dataset_name}.yaml \
  --source_path ${input_path} \
  --model_path ${output_path}
