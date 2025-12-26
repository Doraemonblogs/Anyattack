#!/usr/bin/env bash
set -euo pipefail

# =========================
# 全局日志（完整记录写入 txt）
# =========================
LOG_DIR="./logs"
mkdir -p "$LOG_DIR"
LOG_FILE="${LOG_DIR}/run_$(date +"%Y%m%d_%H%M%S").txt"

# 把脚本所有 stdout/stderr 同步写入日志（完整记录）
exec > >(tee -a "$LOG_FILE") 2>&1

echo "=================================================="
echo "[RUN]  $(date +"%F %T")"
echo "[LOG]  $LOG_FILE"
echo "=================================================="
echo

# =========================
# 计时函数
# =========================
run_and_time () {
  local name="$1"
  shift

  echo "--------------------------------------------------"
  echo "[START] $(date +"%F %T") | ${name}"
  echo "[CMD]   $*"
  local start_ts end_ts elapsed rc

  start_ts=$(date +%s)
  set +e
  "$@"
  rc=$?
  set -e
  end_ts=$(date +%s)
  elapsed=$((end_ts - start_ts))

  echo "[END]   $(date +"%F %T") | ${name}"
  echo "[RC]    ${rc}"
  echo "[TIME]  ${elapsed}s  (~$(printf "%.2f" "$(echo "$elapsed/60" | bc -l)") min)"
  echo "--------------------------------------------------"
  echo

  # 如果某条失败，立即停止（避免后续实验浪费时间）
  if [[ $rc -ne 0 ]]; then
    echo "[FATAL] Experiment failed: ${name} (rc=${rc}). Stop running."
    exit $rc
  fi
}

# =========================
# 主实验
# =========================
run_and_time "main_anyattack" \
python our.py \
  data.output=./main_experiment/anyattack \
  optim.epsilon=16 \
  optim.steps=300 \
  model.area_scale_range="[0.5,1.0]" \
  diffusion.enabled=false

run_and_time "main_anyattack_v1" \
python our_v1.py \
  data.output=./main_experiment/anyattack_v1 \
  optim.epsilon=16 \
  optim.steps=300 \
  model.area_scale_range="[0.5,1.0]" \
  diffusion.enabled=true

run_and_time "main_anyattack_v2" \
python our_v2.py \
  data.output=./main_experiment/anyattack_v2 \
  optim.epsilon=16 \
  optim.steps=300 \
  model.area_scale_range="[0.5,1.0]" \
  diffusion.enabled=true

# =========================
# 消融实验 -- 不同 epsilon
# =========================
run_and_time "abl_eps_eps2_steps300_scale5" \
python our.py \
  data.output=./ablation/eps/eps2_steps300_scale5 \
  optim.epsilon=2 \
  optim.steps=300 \
  model.area_scale_range="[0.5,1.0]" \
  diffusion.enabled=false

run_and_time "abl_eps_eps4_steps300_scale5" \
python our.py \
  data.output=./ablation/eps/eps4_steps300_scale5 \
  optim.epsilon=4 \
  optim.steps=300 \
  model.area_scale_range="[0.5,1.0]" \
  diffusion.enabled=false

run_and_time "abl_eps_eps8_steps300_scale5" \
python our.py \
  data.output=./ablation/eps/eps8_steps300_scale5 \
  optim.epsilon=8 \
  optim.steps=300 \
  model.area_scale_range="[0.5,1.0]" \
  diffusion.enabled=false

run_and_time "abl_eps_eps16_steps300_scale5" \
python our.py \
  data.output=./ablation/eps/eps16_steps300_scale5 \
  optim.epsilon=16 \
  optim.steps=300 \
  model.area_scale_range="[0.5,1.0]" \
  diffusion.enabled=false

run_and_time "abl_eps_eps32_steps300_scale5" \
python our.py \
  data.output=./ablation/eps/eps32_steps300_scale5 \
  optim.epsilon=32 \
  optim.steps=300 \
  model.area_scale_range="[0.5,1.0]" \
  diffusion.enabled=false

# =========================
# 消融实验 -- 不同 steps
# =========================
run_and_time "abl_steps_eps16_steps100_scale5" \
python our.py \
  data.output=./ablation/steps/eps16_steps100_scale5 \
  optim.epsilon=16 \
  optim.steps=100 \
  model.area_scale_range="[0.5,1.0]" \
  diffusion.enabled=false

run_and_time "abl_steps_eps16_steps200_scale5" \
python our.py \
  data.output=./ablation/steps/eps16_steps200_scale5 \
  optim.epsilon=16 \
  optim.steps=200 \
  model.area_scale_range="[0.5,1.0]" \
  diffusion.enabled=false

run_and_time "abl_steps_eps16_steps300_scale5" \
python our.py \
  data.output=./ablation/steps/eps16_steps300_scale5 \
  optim.epsilon=16 \
  optim.steps=300 \
  model.area_scale_range="[0.5,1.0]" \
  diffusion.enabled=false

run_and_time "abl_steps_eps16_steps400_scale5" \
python our.py \
  data.output=./ablation/steps/eps16_steps400_scale5 \
  optim.epsilon=16 \
  optim.steps=400 \
  model.area_scale_range="[0.5,1.0]" \
  diffusion.enabled=false

run_and_time "abl_steps_eps16_steps500_scale5" \
python our.py \
  data.output=./ablation/steps/eps16_steps500_scale5 \
  optim.epsilon=16 \
  optim.steps=500 \
  model.area_scale_range="[0.5,1.0]" \
  diffusion.enabled=false

# =========================
# 消融实验 -- 不同 area_scale_range
# =========================
run_and_time "abl_area_eps16_steps300_scale1" \
python our.py \
  data.output=./ablation/scale/eps16_steps300_scale1 \
  optim.epsilon=16 \
  optim.steps=300 \
  model.area_scale_range="[0.1,0.6]" \
  diffusion.enabled=false

run_and_time "abl_area_eps16_steps300_scale2" \
python our.py \
  data.output=./ablation/scale/eps16_steps300_scale2 \
  optim.epsilon=16 \
  optim.steps=300 \
  model.area_scale_range="[0.2,0.7]" \
  diffusion.enabled=false

run_and_time "abl_area_eps16_steps300_scale3" \
python our.py \
  data.output=./ablation/scale/eps16_steps300_scale3 \
  optim.epsilon=16 \
  optim.steps=300 \
  model.area_scale_range="[0.3,0.8]" \
  diffusion.enabled=false

run_and_time "abl_area_eps16_steps300_scale4" \
python our.py \
  data.output=./ablation/scale/eps16_steps300_scale4 \
  optim.epsilon=16 \
  optim.steps=300 \
  model.area_scale_range="[0.4,0.9]" \
  diffusion.enabled=false

run_and_time "abl_area_eps16_steps300_scale5" \
python our.py \
  data.output=./ablation/scale/eps16_steps300_scale5 \
  optim.epsilon=16 \
  optim.steps=300 \
  model.area_scale_range="[0.5,1.0]" \
  diffusion.enabled=false

echo "=================================================="
echo "[DONE] $(date +"%F %T") All experiments finished."
echo "=================================================="
