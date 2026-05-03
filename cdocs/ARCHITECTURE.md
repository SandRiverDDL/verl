# 本地架构笔记

## verl PPO/GRPO 主链路

当前 PPO-like 入口：

```text
verl.trainer.main_ppo
  -> TaskRunner
  -> RayPPOTrainer
  -> Ray worker groups
```

训练主循环位于：

```text
verl/trainer/ppo/ray_trainer.py
```

核心数据流：

```text
dataset batch
  -> rollout generate
  -> reward loop
  -> old log prob
  -> ref log prob / values if needed
  -> advantage
  -> actor update
  -> checkpoint / validation
```

OPD 启用后，teacher loop 会挂到 agent loop：

```text
student rollout
  -> teacher prompt_logprobs on prompt + response
  -> batch includes teacher_ids / teacher_logprobs
  -> actor update computes distillation loss
```

## OPD 相关模块

配置：

```text
verl/trainer/config/distillation/distillation.yaml
verl/workers/config/distillation.py
```

loss：

```text
verl/trainer/distillation/losses.py
```

teacher loop：

```text
verl/experimental/teacher_loop/
```

agent loop 注入 teacher outputs：

```text
verl/experimental/agent_loop/agent_loop.py
```

actor update：

```text
verl/trainer/ppo/ray_trainer.py::_update_actor
```

## ThinkingMachines 风格 OPD

verl 中对应逻辑：

```text
distillation.distillation_loss.use_policy_gradient=True
distillation.distillation_loss.loss_mode=k1
```

实现要点：

- teacher 给当前 student rollout 的 token logprob。
- `k1` loss 作为 per-token distillation loss。
- `use_policy_gradient=True` 时，用 `-distillation_losses.detach()` 作为 advantage 传给 PPO policy loss。
- `use_task_rewards=False` 时，普通 PPO policy loss 被置零，只保留 distillation loss。

## LoRA 学生

学生不是完整 HF checkpoint，而是：

```text
base Qwen2.5-Math-1.5B + PEFT LoRA adapter
```

FSDP engine 加载 adapter 的路径：

```text
verl/workers/engine/fsdp/transformer_impl.py::_build_lora_module
```

需要配置：

```text
actor_rollout_ref.model.path=<base model path>
actor_rollout_ref.model.lora_adapter_path=<adapter path>
actor_rollout_ref.model.lora_rank=32
actor_rollout_ref.model.lora_alpha=64
```

vLLM rollout 也需要知道 LoRA rank，以启用 LoRA serving。

## 截断样本处理

已有 `response_mask` 表示 response 有效 token。OPD loss 使用该 mask 聚合。

当前缺口：

- 没有内置配置把“达到 max response length 的截断样本”整条 mask。
- vLLM async server 没保留 `finish_reason=length` 到 batch；`stop` 和 `length` 都变成 completed。

推荐判定：

```text
response_mask.sum(-1) == data.max_response_length
and response does not contain eos_token_id
```

推荐处理：

```text
对截断样本 response_mask 整行置 0
记录 opd/truncated_sample_rate
若 batch 全部被 mask，则跳过 actor update
```

这样比直接删除样本更稳，因为不破坏 batch size、teacher output 对齐和 Ray 分片。

## 算法魔改入口

只改 reward：

```text
reward.custom_reward_function.path
reward.custom_reward_function.name
```

只改 policy loss：

```text
verl/trainer/ppo/core_algos.py
@register_policy_loss(...)
```

只改 advantage：

```text
verl/trainer/ppo/core_algos.py
@register_adv_est(...)
```

改训练时序：

```text
verl/trainer/ppo/ray_trainer.py::fit
```

