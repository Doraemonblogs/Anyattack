#!/usr/bin/env bash
set -euo pipefail

# 主实验
CUDA_VISIBLE_DEVICES=0 python our.py \
  data.output=./main_experiment/anyattack \
  optim.epsilon=16 \
  optim.steps=300 \
  model.area_scale_range="[0.5,1.0]" \
  diffusion.enabled=false

CUDA_VISIBLE_DEVICES=0 python our_v1.py \
  data.output=./main_experiment/anyattack_v1 \
  optim.epsilon=16 \
  optim.steps=300 \
  model.area_scale_range="[0.5,1.0]" \
  diffusion.enabled=true

# =========================
# 消融实验 -- 不同 epsilon
# ========================= 
CUDA_VISIBLE_DEVICES=0 python our.py \
  data.output=./ablation/eps/eps2_steps300_scale5 \
  optim.epsilon=2 \
  optim.steps=300 \
  model.area_scale_range="[0.5,1.0]" \
  diffusion.enabled=false

CUDA_VISIBLE_DEVICES=0 python our.py \
  data.output=./ablation/eps/eps4_steps300_scale5 \
  optim.epsilon=4 \
  optim.steps=300 \
  model.area_scale_range="[0.5,1.0]" \
  diffusion.enabled=false

CUDA_VISIBLE_DEVICES=0 python our.py \
  data.output=./ablation/eps/eps8_steps300_scale5 \
  optim.epsilon=8 \
  optim.steps=300 \
  model.area_scale_range="[0.5,1.0]" \
  diffusion.enabled=false

CUDA_VISIBLE_DEVICES=0 python our.py \
  data.output=./ablation/eps/eps16_steps300_scale5 \
  optim.epsilon=16 \
  optim.steps=300 \
  model.area_scale_range="[0.5,1.0]" \
  diffusion.enabled=false

CUDA_VISIBLE_DEVICES=0 python our.py \
  data.output=./ablation/eps/eps32_steps300_scale5 \
  optim.epsilon=32 \
  optim.steps=300 \
  model.area_scale_range="[0.5,1.0]" \
  diffusion.enabled=false