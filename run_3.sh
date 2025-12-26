#!/usr/bin/env bash
set -euo pipefail

# 探究实验
CUDA_VISIBLE_DEVICES=0 python generate_adversarial_samples.py \
  data.output=./exploratory/eps_2 \
  model.use_source_crop=false \
  model.use_target_crop=false \
  model.crop_scale="[0.5,1.0]" \
  optim.epsilon=2 \
  optim.steps=300 

CUDA_VISIBLE_DEVICES=0 python generate_adversarial_samples.py \
  data.output=./exploratory/eps_4 \
  model.use_source_crop=false \
  model.use_target_crop=false \
  model.crop_scale="[0.5,1.0]" \
  optim.epsilon=4 \
  optim.steps=300 

CUDA_VISIBLE_DEVICES=0 python generate_adversarial_samples.py \
  data.output=./exploratory/eps_8 \
  model.use_source_crop=false \
  model.use_target_crop=false \
  model.crop_scale="[0.5,1.0]" \
  optim.epsilon=8 \
  optim.steps=300 

CUDA_VISIBLE_DEVICES=0 python generate_adversarial_samples.py \
  data.output=./exploratory/eps_16 \
  model.use_source_crop=false \
  model.use_target_crop=false \
  model.crop_scale="[0.5,1.0]" \
  optim.epsilon=16 \
  optim.steps=300 

CUDA_VISIBLE_DEVICES=0 python generate_adversarial_samples.py \
  data.output=./exploratory/eps_32 \
  model.use_source_crop=false \
  model.use_target_crop=false \
  model.crop_scale="[0.5,1.0]" \
  optim.epsilon=32 \
  optim.steps=300 