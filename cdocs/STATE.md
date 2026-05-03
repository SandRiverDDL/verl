# 当前状态

最后更新：2026-05-03

## 仓库

- 工作目录：`/mnt/dataY/fsw/verl`
- 本地说明文档目录：`cdocs/`
- 当前未跟踪文档：`cdocs/`
- 已写入：
  - `cdocs/xxpo_algorithm_extension_guide.md`
  - `cdocs/RULES.md`
  - `cdocs/STATE.md`
  - `cdocs/ARCHITECTURE.md`
  - `cdocs/opd_dapo17k_two_gpu_plan.md`

## Python 环境

已创建并验证 `.venv`：

```text
Python: 3.12.13
torch: 2.8.0+cu128
ray: 2.55.1
vllm: 0.11.0
numpy: 1.26.4
opencv-python-headless: 4.11.0
cupy: 13.6.0
```

验证结果：

```text
uv pip check: All installed packages are compatible
verl import ok
RayPPOTrainer import ok
DAPORewardManager import ok
vllm import ok
```

未安装：

```text
deepspeed
megatron
transformer_engine
apex
sglang
```

## GPU

机器识别到 8 张 GPU：

```text
8 x NVIDIA GeForce RTX 3090
```

当前 OPD 计划按用户约束只使用 2 张。

## 模型

学生 base model：

```text
/mnt/dataY/fsw/cache/huggingface/hub/models--Qwen--Qwen2.5-Math-1.5B/snapshots/4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2
```

学生 LoRA adapter：

```text
/home/fsw/dataY/post_train/outputs/stage1_mix_long_justrl_chat_lt2048_random2000_dft/checkpoint-63
```

adapter 关键信息：

```text
base_model_name_or_path: Qwen2.5-Math-1.5B local snapshot
peft_type: LORA
r: 32
lora_alpha: 64
target_modules: gate_proj, down_proj, v_proj, q_proj, k_proj, up_proj, o_proj
```

教师模型本地 cache：

```text
/mnt/dataY/fsw/cache/huggingface/hub/models--hbx--JustRL-Nemotron-1.5B/snapshots/9c904d05e6aac281a5e57f2357acd94662f66cad
```

## 数据

DAPO-17K 本地 HF cache：

```text
/mnt/dataY/fsw/cache/huggingface/hub/datasets--open-r1--DAPO-Math-17k-Processed/snapshots/31dd309567e3da778038cc87d868b6097a3ccf68/all/train-00000-of-00001.parquet
```

字段：

```text
prompt, solution, data_source, source_prompt, ability, reward_model, extra_info
```

行数：

```text
17398
```

学生 tokenizer 下 prompt 长度估算：

```text
p50: 161
p75: 192
p90: 233
p95: 270
p99: 405
p99.5: 487
max: 1568
gt2048: 0
```

结论：`data.max_prompt_length=2048` 足够覆盖当前 DAPO-17K。

## 当前实验口径

- DAPO-17K 这里只是数据集，不表示使用 DAPO 算法。
- smoke 数据已生成：
  - `data/opd_dapo17k/smoke128/train.parquet`
  - 128 条纯 DAPO
- 正式 1K 混合数据已生成：
  - `data/opd_mix/candidate1_dapo4_1k/train.parquet`
  - `extra_info.source=opd_candidate`: 200
  - `extra_info.source=opd_dapo`: 800
  - `data_source` 统一为 `math_dapo`，用于复用 verl 默认 math reward；OPD loss 仍关闭 task reward。
  - candidate 源：`/mnt/dataY/fsw/post_train/data/on_policy_loop/query_strategy/candidate_pool.jsonl`
- 当前启动脚本：
  - `examples/on_policy_distillation_trainer/run_qwen25_math_opd.sh`
  - 物理 GPU 2/3 用法：`CUDA_VISIBLE_DEVICES=2,3 bash examples/on_policy_distillation_trainer/run_qwen25_math_opd.sh DATA_ROOT=data/opd_mix/candidate1_dapo4_1k`
  - 三卡用法：`CUDA_VISIBLE_DEVICES=0,2,7 bash examples/on_policy_distillation_trainer/run_qwen25_math_opd.sh STUDENT_WORLD_SIZE=2 TEACHER_WORLD_SIZE=1 DATA_ROOT=data/opd_mix/candidate1_dapo4_1k`
  - 脚本会检查 `CUDA_VISIBLE_DEVICES` 数量是否至少等于 `STUDENT_WORLD_SIZE + TEACHER_WORLD_SIZE`，并打印实际资源布局。
- 目标是标准 OPD。
- 使用 ThinkingMachines 风格：
  - `distillation.distillation_loss.loss_mode=k1`
  - `distillation.distillation_loss.use_policy_gradient=True`
  - `distillation.distillation_loss.use_task_rewards=False`
- 不使用 DAPO reward manager。
- 不混入 math correctness reward。
- smoke 默认使用 `max_prompt_length=2048`、`max_response_length=2047`，再为 teacher next-token logprob 预留 1 token，使 vLLM `max_model_len=4096`，匹配当前 JustRL-Nemotron teacher 的 `max_position_embeddings=4096`。
- student rollout 与 FSDP actor 同卡 colocate；teacher 使用 `distillation.n_gpus_per_node` 指定的独立资源池。三卡时当前建议 `STUDENT_WORLD_SIZE=2`、`TEACHER_WORLD_SIZE=1`。
- async agent loop 默认 worker 数固定为 8，但当前 smoke `train_batch_size=4`；脚本将 `actor_rollout_ref.rollout.agent.num_workers` 对齐到 `TRAIN_PROMPT_BSZ`，避免 `DataProto.chunk` 非整除。
- 对达到长度上限且无 EOS 的样本，计划用 sample-level loss mask 处理。

## 已知风险

- 两张 3090 可以跑 1.5B/1.5B OPD smoke，但完整 17K 会慢。
- 当前 verl 的 vLLM async server 把 `finish_reason == "length"` 和 `"stop"` 都映射成 completed；截断判定不能直接依赖 finish reason。
- 当前 OPD 主链路支持 `response_mask`，但没有内置“整条截断样本置零”的配置，需要小改 trainer 或增加派生逻辑。
- 若整 batch 都被截断 mask，需要跳过 actor update，避免空 mask 下指标异常。
