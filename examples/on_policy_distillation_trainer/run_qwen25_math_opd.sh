#!/usr/bin/env bash
set -xeuo pipefail

ROLLOUT_NAME="${ROLLOUT_NAME:-vllm}"
USE_POLICY_GRADIENT="${USE_POLICY_GRADIENT:-True}"
DISTILLATION_LOSS_MODE="${DISTILLATION_LOSS_MODE:-k1}"
USE_FUSED_KERNELS="${USE_FUSED_KERNELS:-False}"
ENFORCE_EAGER="${ENFORCE_EAGER:-True}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-sdpa}"

EXTRA_ARGS=()
for arg in "$@"; do
    case "$arg" in
        DATA_ROOT=*|TRAIN_FILES=*|TEST_FILES=*|PROJECT_NAME=*|EXP_NAME=*|TOTAL_TRAINING_STEPS=*|TRAIN_PROMPT_BSZ=*|MAX_RESPONSE_LENGTH=*|MAX_PROMPT=*|MAX_NUM_TOKENS=*|LOGGER=*|SAVE_FREQ=*|TEST_FREQ=*|ATTN_IMPLEMENTATION=*|STUDENT_GPU_MEMORY_UTILIZATION=*|TEACHER_GPU_MEMORY_UTILIZATION=*|STUDENT_WORLD_SIZE=*|TEACHER_WORLD_SIZE=*|SP=*|STUDENT_MICRO_BATCH_SIZE_PER_GPU=*|STUDENT_MAX_TOKEN_LEN_PER_GPU=*|USE_DYNAMIC_BSZ=*|ROLLOUT_NAME=*|USE_POLICY_GRADIENT=*|DISTILLATION_LOSS_MODE=*|USE_FUSED_KERNELS=*|ENFORCE_EAGER=*)
            export "$arg"
            ;;
        *)
            EXTRA_ARGS+=("$arg")
            ;;
    esac
done

if [[ -z "${PYTHON_BIN:-}" ]]; then
    if [[ -x ".venv/bin/python" ]]; then
        PYTHON_BIN=".venv/bin/python"
    else
        PYTHON_BIN="python3"
    fi
fi

PROJECT_NAME="${PROJECT_NAME:-qwen25_math_opd}"
EXP_NAME="${EXP_NAME:-dft63-justrl-nemotron-dapo-mix}"

DATA_ROOT="${DATA_ROOT:-data/opd_mix/candidate1_dapo4_1k}"
TRAIN_FILES="${TRAIN_FILES:-['${DATA_ROOT}/train.parquet']}"
TEST_FILES="${TEST_FILES:-['${DATA_ROOT}/train.parquet']}"

STUDENT_BASE_MODEL="${STUDENT_BASE_MODEL:-/mnt/dataY/fsw/cache/huggingface/hub/models--Qwen--Qwen2.5-Math-1.5B/snapshots/4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2}"
STUDENT_LORA_ADAPTER="${STUDENT_LORA_ADAPTER:-/mnt/dataY/fsw/post_train/outputs/stage1_mix_long_justrl_chat_lt2048_random2000_dft/checkpoint-63}"
TEACHER_MODEL="${TEACHER_MODEL:-/mnt/dataY/fsw/cache/huggingface/hub/models--hbx--JustRL-Nemotron-1.5B/snapshots/9c904d05e6aac281a5e57f2357acd94662f66cad}"

MAX_PROMPT="${MAX_PROMPT:-2048}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-2047}"
MAX_NUM_TOKENS="${MAX_NUM_TOKENS:-$(( MAX_PROMPT + MAX_RESPONSE_LENGTH + 1 ))}"

TRAIN_PROMPT_BSZ="${TRAIN_PROMPT_BSZ:-4}"
STUDENT_MICRO_BATCH_SIZE_PER_GPU="${STUDENT_MICRO_BATCH_SIZE_PER_GPU:-1}"
STUDENT_MAX_TOKEN_LEN_PER_GPU="${STUDENT_MAX_TOKEN_LEN_PER_GPU:-$(( STUDENT_MICRO_BATCH_SIZE_PER_GPU * (MAX_PROMPT + MAX_RESPONSE_LENGTH) ))}"
USE_DYNAMIC_BSZ="${USE_DYNAMIC_BSZ:-True}"

STUDENT_WORLD_SIZE="${STUDENT_WORLD_SIZE:-1}"
TEACHER_WORLD_SIZE="${TEACHER_WORLD_SIZE:-1}"
SP="${SP:-1}"

TOTAL_WORLD_SIZE=$(( STUDENT_WORLD_SIZE + TEACHER_WORLD_SIZE ))
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -r -a VISIBLE_GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
    if (( ${#VISIBLE_GPU_IDS[@]} < TOTAL_WORLD_SIZE )); then
        echo "CUDA_VISIBLE_DEVICES has ${#VISIBLE_GPU_IDS[@]} GPUs, but OPD needs ${TOTAL_WORLD_SIZE}: STUDENT_WORLD_SIZE=${STUDENT_WORLD_SIZE}, TEACHER_WORLD_SIZE=${TEACHER_WORLD_SIZE}" >&2
        exit 2
    fi
fi

STUDENT_GPU_MEMORY_UTILIZATION="${STUDENT_GPU_MEMORY_UTILIZATION:-0.85}"
TEACHER_GPU_MEMORY_UTILIZATION="${TEACHER_GPU_MEMORY_UTILIZATION:-0.85}"
TOTAL_TRAINING_STEPS="${TOTAL_TRAINING_STEPS:-3}"
SAVE_FREQ="${SAVE_FREQ:--1}"
TEST_FREQ="${TEST_FREQ:--1}"
LOGGER="${LOGGER:-[\"console\"]}"

DISTILLATION_LOSS_MAX_CLAMP="${DISTILLATION_LOSS_MAX_CLAMP:-10.0}"
DISTILLATION_LOG_PROB_MIN_CLAMP="${DISTILLATION_LOG_PROB_MIN_CLAMP:--10.0}"

echo "OPD resource layout: student_gpus=${STUDENT_WORLD_SIZE}, teacher_gpus=${TEACHER_WORLD_SIZE}, total_gpus=${TOTAL_WORLD_SIZE}, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"

DATA=(
    data.train_files="$TRAIN_FILES"
    data.val_files="$TEST_FILES"
    data.max_prompt_length="$MAX_PROMPT"
    data.max_response_length="$MAX_RESPONSE_LENGTH"
    data.train_batch_size="$TRAIN_PROMPT_BSZ"
    data.filter_overlong_prompts=True
    data.truncation=error
    data.shuffle=False
)

MODEL=(
    actor_rollout_ref.model.path="$STUDENT_BASE_MODEL"
    actor_rollout_ref.model.lora_adapter_path="$STUDENT_LORA_ADAPTER"
    actor_rollout_ref.model.lora_rank=32
    actor_rollout_ref.model.lora_alpha=64
    +actor_rollout_ref.model.override_config.attn_implementation="$ATTN_IMPLEMENTATION"
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.use_fused_kernels="$USE_FUSED_KERNELS"
    actor_rollout_ref.actor.use_torch_compile=True
    actor_rollout_ref.rollout.enforce_eager="$ENFORCE_EAGER"
)

DISTILLATION=(
    distillation.enabled=True
    distillation.n_gpus_per_node="$TEACHER_WORLD_SIZE"
    distillation.nnodes=1
    distillation.teacher_models.teacher_model.model_path="$TEACHER_MODEL"
    distillation.teacher_models.teacher_model.inference.tensor_model_parallel_size=1
    distillation.teacher_models.teacher_model.inference.name="$ROLLOUT_NAME"
    distillation.teacher_models.teacher_model.inference.gpu_memory_utilization="$TEACHER_GPU_MEMORY_UTILIZATION"
    distillation.teacher_models.teacher_model.inference.enforce_eager="$ENFORCE_EAGER"
    distillation.teacher_models.teacher_model.inference.max_model_len="$MAX_NUM_TOKENS"
    distillation.teacher_models.teacher_model.inference.max_num_batched_tokens="$MAX_NUM_TOKENS"
    distillation.teacher_models.teacher_model.inference.max_num_seqs="$TRAIN_PROMPT_BSZ"
    distillation.teacher_models.teacher_model.inference.skip_tokenizer_init=True
    distillation.distillation_loss.loss_mode="$DISTILLATION_LOSS_MODE"
    distillation.distillation_loss.topk=64
    distillation.distillation_loss.use_task_rewards=False
    distillation.distillation_loss.use_policy_gradient="$USE_POLICY_GRADIENT"
    distillation.distillation_loss.loss_max_clamp="$DISTILLATION_LOSS_MAX_CLAMP"
    distillation.distillation_loss.log_prob_min_clamp="$DISTILLATION_LOG_PROB_MIN_CLAMP"
)

STUDENT=(
    actor_rollout_ref.actor.optim.lr=1e-6
    actor_rollout_ref.actor.ppo_mini_batch_size="$TRAIN_PROMPT_BSZ"
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="$STUDENT_MICRO_BATCH_SIZE_PER_GPU"
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$STUDENT_MAX_TOKEN_LEN_PER_GPU"
    actor_rollout_ref.actor.use_dynamic_bsz="$USE_DYNAMIC_BSZ"
    actor_rollout_ref.actor.fsdp_config.param_offload=True
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True
    actor_rollout_ref.actor.ulysses_sequence_parallel_size="$SP"
)

ROLLOUT=(
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="$STUDENT_MICRO_BATCH_SIZE_PER_GPU"
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="$STUDENT_MAX_TOKEN_LEN_PER_GPU"
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz="$USE_DYNAMIC_BSZ"
    actor_rollout_ref.rollout.tensor_model_parallel_size=1
    actor_rollout_ref.rollout.name="$ROLLOUT_NAME"
    actor_rollout_ref.rollout.gpu_memory_utilization="$STUDENT_GPU_MEMORY_UTILIZATION"
    actor_rollout_ref.rollout.calculate_log_probs=False
    actor_rollout_ref.rollout.max_model_len="$MAX_NUM_TOKENS"
    actor_rollout_ref.rollout.max_num_batched_tokens="$MAX_NUM_TOKENS"
    actor_rollout_ref.rollout.max_num_seqs="$TRAIN_PROMPT_BSZ"
    actor_rollout_ref.rollout.agent.num_workers="$TRAIN_PROMPT_BSZ"
    actor_rollout_ref.rollout.n=1
)

ALGORITHM=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False
)

TRAINER=(
    trainer.logger="$LOGGER"
    trainer.project_name="$PROJECT_NAME"
    trainer.experiment_name="$EXP_NAME"
    trainer.n_gpus_per_node="$STUDENT_WORLD_SIZE"
    trainer.nnodes=1
    trainer.save_freq="$SAVE_FREQ"
    trainer.test_freq="$TEST_FREQ"
    trainer.total_training_steps="$TOTAL_TRAINING_STEPS"
    trainer.val_before_train=False
    trainer.resume_mode=disable
    trainer.log_val_generations=0
)

"$PYTHON_BIN" -m verl.trainer.main_ppo \
    --config-path=config \
    --config-name=ppo_trainer.yaml \
    "${DATA[@]}" \
    "${ALGORITHM[@]}" \
    "${MODEL[@]}" \
    "${DISTILLATION[@]}" \
    "${ROLLOUT[@]}" \
    "${STUDENT[@]}" \
    "${TRAINER[@]}" \
    "${EXTRA_ARGS[@]}"
