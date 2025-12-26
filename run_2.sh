#!/usr/bin/env bash
set -euo pipefail

CUDA_VISIBLE_DEVICES=1 python our_v2.py \
  data.output=./main_experiment/anyattack_v2 \
  optim.epsilon=16 \
  optim.steps=300 \
  model.area_scale_range="[0.5,1.0]" \
  diffusion.enabled=true

# =========================
# 消融实验 -- 不同 steps
# =========================
CUDA_VISIBLE_DEVICES=1 python our.py \
  data.output=./ablation/steps/eps16_steps100_scale5 \
  optim.epsilon=16 \
  optim.steps=100 \
  model.area_scale_range="[0.5,1.0]" \
  diffusion.enabled=false

CUDA_VISIBLE_DEVICES=1 python our.py \
  data.output=./ablation/steps/eps16_steps200_scale5 \
  optim.epsilon=16 \
  optim.steps=200 \
  model.area_scale_range="[0.5,1.0]" \
  diffusion.enabled=false

CUDA_VISIBLE_DEVICES=1 python our.py \
  data.output=./ablation/steps/eps16_steps300_scale5 \
  optim.epsilon=16 \
  optim.steps=300 \
  model.area_scale_range="[0.5,1.0]" \
  diffusion.enabled=false

CUDA_VISIBLE_DEVICES=1 python our.py \
  data.output=./ablation/steps/eps16_steps400_scale5 \
  optim.epsilon=16 \
  optim.steps=400 \
  model.area_scale_range="[0.5,1.0]" \
  diffusion.enabled=false

CUDA_VISIBLE_DEVICES=1 python our.py \
  data.output=./ablation/steps/eps16_steps500_scale5 \
  optim.epsilon=16 \
  optim.steps=500 \
  model.area_scale_range="[0.5,1.0]" \
  diffusion.enabled=false

# =========================
# 消融实验 -- 不同 area_scale_range
# =========================
CUDA_VISIBLE_DEVICES=1 python our.py \
  data.output=./ablation/scale/eps16_steps300_scale1 \
  optim.epsilon=16 \
  optim.steps=300 \
  model.area_scale_range="[0.1,0.6]" \
  diffusion.enabled=false

CUDA_VISIBLE_DEVICES=1 python our.py \
  data.output=./ablation/scale/eps16_steps300_scale2 \
  optim.epsilon=16 \
  optim.steps=300 \
  model.area_scale_range="[0.2,0.7]" \
  diffusion.enabled=false

CUDA_VISIBLE_DEVICES=1 python our.py \
  data.output=./ablation/scale/eps16_steps300_scale3 \
  optim.epsilon=16 \
  optim.steps=300 \
  model.area_scale_range="[0.3,0.8]" \
  diffusion.enabled=false

CUDA_VISIBLE_DEVICES=1 python our.py \
  data.output=./ablation/scale/eps16_steps300_scale4 \
  optim.epsilon=16 \
  optim.steps=300 \
  model.area_scale_range="[0.4,0.9]" \
  diffusion.enabled=false

CUDA_VISIBLE_DEVICES=1 python our.py \
  data.output=./ablation/scale/eps16_steps300_scale5 \
  optim.epsilon=16 \
  optim.steps=300 \
  model.area_scale_range="[0.5,1.0]" \
  diffusion.enabled=false