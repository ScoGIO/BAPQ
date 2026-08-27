#!/bin/bash
#SBATCH -J loopreference_algorithms
#SBATCH -p gpu              # <- 改成你们集群的 GPU partition 名
#SBATCH --gres=gpu:1        # <- 申请 1 张 GPU（有的集群用 --gpus=1）

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MAIN_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${MAIN_DIR}"
RUN_DIR="${MAIN_DIR}/runs/$(basename "$0" .sh)"
mkdir -p "${RUN_DIR}"

COMMON_ARGS=(
  --dataset cifar10
  --model resnet18
  --log_root "${RUN_DIR}/log"
  --model_root "${RUN_DIR}/checkpoint"
)

run_case() {
  local name="$1"
  shift
  echo "[RUN] ${name}"
  python -m train \
    --affix "${name}" \
    "${COMMON_ARGS[@]}" \
    "$@" \
    2>&1 | tee "${RUN_DIR}/${name}.log"
}

# 1) 仅剪枝：启用 ADMM 剪枝，关闭动态量化
run_case "ablation_pruning_only" \
  --enable_admm_pruning true \
  --dynamic_bitwidth false \
  --m_bit_up 32

# 2) 仅量化：关闭剪枝，启用 BAPQ 动态量化
run_case "ablation_quantization_only" \
  --enable_admm_pruning false \
  --dynamic_bitwidth true \
  --bitwidth_strategy bapq

# 3) 剪枝+量化：同时启用 ADMM 剪枝与 BAPQ
run_case "ablation_pruning_quantization" \
  --enable_admm_pruning true \
  --dynamic_bitwidth true \
  --bitwidth_strategy bapq
