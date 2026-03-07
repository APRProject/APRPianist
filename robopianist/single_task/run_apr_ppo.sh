#!/bin/bash


TASK=${1:-"TakeOnMe_2"}
W_G=${2:-0.5}
W_S=${3:-0.7}
NUM_ENVS=${4:-24}
TOTAL_ITERS=${5:-1}
SEED=${6:-42}

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-0}"
export WANDB_ENTITY="${WANDB_ENTITY:-}"
export WANDB_PROJECT="${WANDB_PROJECT:-robopianist-apr}"
export WANDB_API_KEY="${WANDB_API_KEY:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=========================================="
echo "APR-PPO Training"
echo "=========================================="
echo "Task:        $TASK"
echo "w_G (task):  $W_G"
echo "w_S (style): $W_S"
echo "Num envs:    $NUM_ENVS"
echo "Iterations:  $TOTAL_ITERS"
echo "Seed:        $SEED"
echo "CUDA:        $CUDA_VISIBLE_DEVICES"
echo "MUJOCO_EGL:  $MUJOCO_EGL_DEVICE_ID"
echo "W&B project: $WANDB_ENTITY/$WANDB_PROJECT"
echo "=========================================="

COMMON_ARGS=(
    --mimic_task "$TASK"
    --num_envs "$NUM_ENVS"
    --total_iters "$TOTAL_ITERS"
    --seed "$SEED"
    --n_steps 512
    --residual_action
    --residual_factor 0.03
    --initial_lr 3e-4
    --lr_decay_rate 0.999
    --discount 0.99
)

APR_ARGS=(
    --w_G "$W_G"
    --w_S "$W_S"
    --w_gp 10.0
    --lr_D 1e-4
    --apr_batch_size 256
    --apr_buffer_size 10000000
)


EXTRA_ARGS=()
if [ -z "$NO_APR" ]; then
    EXTRA_ARGS+=("${APR_ARGS[@]}")
fi

if [ -n "$EVAL" ]; then
    CAM=${CAM:-"piano/back"}
    echo ">>> Eval mode: ckpt=$CKPT camera=$CAM apr=$([ -z "$NO_APR" ] && echo yes || echo no)"
    python "$SCRIPT_DIR/train_apr_ppo.py" "${COMMON_ARGS[@]}" "${EXTRA_ARGS[@]}" \
        --eval-only \
        --pretrained "$CKPT" \
        --camera-id "$CAM"
else
    python "$SCRIPT_DIR/train_apr_ppo.py" "${COMMON_ARGS[@]}" "${EXTRA_ARGS[@]}"
fi
