# DAPO-17K OPD 计划

## 目标

使用 DAPO-17K 数据集跑标准 OPD smoke 和小子集实验。

这不是 DAPO 算法实验。DAPO-17K 只作为 prompt 数据来源，不使用 DAPO reward manager、不使用 DAPO dynamic sampling、不使用 DAPO overlong reward。

## 模型与数据

学生 base：

```text
/mnt/dataY/fsw/cache/huggingface/hub/models--Qwen--Qwen2.5-Math-1.5B/snapshots/4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2
```

学生 adapter：

```text
/home/fsw/dataY/post_train/outputs/stage1_mix_long_justrl_chat_lt2048_random2000_dft/checkpoint-63
```

教师：

```text
/mnt/dataY/fsw/cache/huggingface/hub/models--hbx--JustRL-Nemotron-1.5B/snapshots/9c904d05e6aac281a5e57f2357acd94662f66cad
```

数据：

```text
/mnt/dataY/fsw/cache/huggingface/hub/datasets--open-r1--DAPO-Math-17k-Processed/snapshots/31dd309567e3da778038cc87d868b6097a3ccf68/all/train-00000-of-00001.parquet
```

## OPD 配置口径

标准 OPD：

```text
distillation.enabled=True
distillation.distillation_loss.loss_mode=k1
distillation.distillation_loss.use_policy_gradient=True
distillation.distillation_loss.use_task_rewards=False
distillation.distillation_loss.loss_max_clamp=10.0
distillation.distillation_loss.log_prob_min_clamp=-10.0
```

资源切分：

```text
trainer.n_gpus_per_node=STUDENT_WORLD_SIZE
distillation.n_gpus_per_node=TEACHER_WORLD_SIZE
trainer.nnodes=1
distillation.nnodes=1
```

当前脚本默认两卡：

```text
STUDENT_WORLD_SIZE=1
TEACHER_WORLD_SIZE=1
```

三卡建议先用 2 张学生卡、1 张教师卡：

```text
STUDENT_WORLD_SIZE=2
TEACHER_WORLD_SIZE=1
```

verl 会在 `CUDA_VISIBLE_DEVICES` 给出的可见 GPU 集合内做 placement。脚本会检查可见 GPU 数量是否至少等于 `STUDENT_WORLD_SIZE + TEACHER_WORLD_SIZE`，但不保证物理拓扑最优。

长度：

```text
data.max_prompt_length=2048
data.max_response_length=3072
MAX_NUM_TOKENS=5121
```

rollout 和 teacher：

```text
actor_rollout_ref.rollout.name=vllm
actor_rollout_ref.rollout.tensor_model_parallel_size=1
actor_rollout_ref.rollout.n=1
actor_rollout_ref.rollout.max_model_len=5121
actor_rollout_ref.rollout.max_num_batched_tokens=5121

distillation.teacher_models.teacher_model.inference.name=vllm
distillation.teacher_models.teacher_model.inference.tensor_model_parallel_size=1
distillation.teacher_models.teacher_model.inference.max_model_len=5121
distillation.teacher_models.teacher_model.inference.max_num_batched_tokens=5121
```

LoRA：

```text
actor_rollout_ref.model.lora_adapter_path=/home/fsw/dataY/post_train/outputs/stage1_mix_long_justrl_chat_lt2048_random2000_dft/checkpoint-63
actor_rollout_ref.model.lora_rank=32
actor_rollout_ref.model.lora_alpha=64
```

## 分阶段运行

### 1. Smoke

目标：只验证链路能跑通。

建议：

```text
样本数: 128
total_training_steps: 2-5
train_batch_size: 4-8
ppo_mini_batch_size: 等于 train_batch_size
ppo_micro_batch_size_per_gpu: 1
enforce_eager: True
logger: console
```

验收：

```text
teacher vLLM 启动成功
student rollout 成功
teacher_logprobs / teacher_ids 进入 batch
old_log_probs 成功计算
actor update 成功
日志出现 distillation/loss
无 NaN
```

### 2. 1k-2k 子集

目标：观察 loss 趋势、截断率和吞吐。

建议：

```text
样本数: 1000-2000
固定 seed
保存频率低
验证频率低
重点记录 response length 和 truncation mask rate
```

### 3. 全量

目标：在 smoke 和子集稳定后再决定是否跑 17,398 条。

前置条件：

```text
subset 连续运行稳定
截断率可接受
GPU 显存稳定
没有 teacher 等待导致的明显异常
```

## 截断样本 mask 方案

不要用 DAPO overlong reward。这里不是 DAPO 算法。

推荐新增 sample-level mask：

```text
truncated = response_mask.sum(-1) == data.max_response_length
truncated = truncated and response 中没有 eos_token_id
```

处理：

```text
batch.batch["response_mask"][truncated] = 0
```

记录：

```text
opd/truncated_sample_rate
opd/num_masked_truncated_samples
```

如果一个 batch 全部被 mask：

```text
跳过 actor update
记录 opd/skipped_all_truncated_batch=1
```

需要注意：

- `distillation/loss_min` 和 `distillation/loss_max` 对全空 mask 可能报错，需要保护。
- 不建议直接删除样本，因为 teacher outputs、batch size、Ray 分片容易不对齐。

## 建议脚本

建议新增：

```text
examples/on_policy_distillation_trainer/run_qwen25_math_15b_lora_justrl_nemotron_dapo17k_2gpu.sh
```

脚本参数建议支持：

```text
TRAIN_FILE
VAL_FILE
STUDENT_BASE
STUDENT_ADAPTER
TEACHER_MODEL
MAX_PROMPT
MAX_RESPONSE_LENGTH
TRAIN_BATCH_SIZE
TOTAL_TRAINING_STEPS
```

默认先跑 smoke，不默认全量。

## 验证命令

环境：

```bash
source .venv/bin/activate
uv pip check --python .venv/bin/python
```

模型 import：

```bash
.venv/bin/python - <<'PY'
import torch, ray, vllm, verl
print(torch.__version__)
print(torch.cuda.is_available(), torch.cuda.device_count())
print(vllm.__version__)
PY
```

数据快速检查：

```bash
.venv/bin/python - <<'PY'
from datasets import load_dataset
ds = load_dataset("open-r1/DAPO-Math-17k-Processed", split="train", cache_dir="/mnt/dataY/fsw/cache/huggingface")
print(ds)
print(ds.column_names)
print(ds[0]["data_source"])
PY
```

## 待实现项

- 生成 smoke/subset parquet，避免直接改原始 cache 数据。
- 新增两卡 OPD 启动脚本。
- 新增或最小 patch 截断样本 response mask 逻辑。
- smoke 后把实际命令、日志指标和问题同步到 `cdocs/STATE.md`。
