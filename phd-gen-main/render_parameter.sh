#!/bin/bash

dataset_name=nuscenes
scenario_name=scene-0383-easy-00
method_name=ltf
ad_cuda=0

CUDA_VISIBLE_DEVICES=0 \
python closed_loop.py \
  --scenario_path ./configs/benchmark/nuscenes/scene-0383-easy-00.yaml \
  --base_path ./configs/sim/nuscenes_base.yaml \
  --camera_path ./configs/sim/nuscenes_camera.yaml \
  --kinematic_path ./configs/sim/kinematic.yaml \
  --ad ltf \
  --ad_cuda 0
