# 在 verl 中从 DAPO/GRPO 改出自己的 XXPO 算法

这份文档记录一个实用的改法顺序：不要一开始就改 `RayPPOTrainer.fit()`，先从 reward、policy loss、advantage estimator 这些扩展点入手。只有当现有训练流程表达不了你的算法时，再改 trainer 主循环。

## 1. DAPO 在 verl 里是怎么存在的

verl 里 DAPO 不是一个单独的 `DAPOTrainer`。它更像是由 GRPO 主流程加一组配置和组件拼出来的算法 recipe。

相关文件：

- `docs/algo/dapo.md`：DAPO 文档。
- `verl/workers/reward_manager/dapo.py`：DAPO reward manager，包含 overlong buffer penalty。
- `verl/trainer/ppo/core_algos.py`：advantage estimator 和 policy loss 的主要实现位置。
- `verl/trainer/ppo/ray_trainer.py`：PPO/GRPO/DAPO 类训练流程的主循环。
- `verl/trainer/config/reward/reward.yaml`：reward manager 和 custom reward function 配置。
- `verl/trainer/config/actor/actor.yaml`：actor loss、clip ratio、KL loss 等配置。

DAPO 常见组成包括：

- `algorithm.adv_estimator=grpo`
- 多 response group sampling，例如 `actor_rollout_ref.rollout.n=8`
- asymmetric clipping，例如 `actor_rollout_ref.actor.clip_ratio_low` 和 `actor_rollout_ref.actor.clip_ratio_high`
- token-level loss aggregation，例如 `actor_rollout_ref.actor.loss_agg_mode=token-mean`
- dynamic sampling / filter groups
- overlong response penalty，通过 `reward.reward_manager.name=dapo`

## 2. 不要一开始就直接大改源码

推荐顺序是：

1. 先改 reward。
2. 再改 policy loss。
3. 再改 advantage / return 计算。
4. 最后才改 trainer 主循环。

原因很简单：verl 已经给 reward、loss、advantage 做了扩展点。如果你的 XXPO 只是改公式，直接改 `fit()` 会让后续对比、调参和回滚都变得很难。

做实验时可以在自己的 git branch 上改源码，但不要覆盖已有的 `vanilla`、`grpo`、`dapo` 实现。更好的做法是新增 `xxpo` 名字：

- `@register_policy_loss("xxpo")`
- `@register_adv_est("xxpo")`
- `examples/xxpo_trainer/run_xxpo_*.sh`

这样可以保留 baseline，方便和 GRPO/DAPO 对比。

## 3. 第一层：只改 reward

这是最推荐的起点，通常不需要改 verl 源码。

新建一个自己的 reward 文件，例如：

```python
# my_xxpo_reward.py

def compute_score(data_source, solution_str, ground_truth, extra_info=None):
    score = 0.0

    if "some_pattern" in solution_str:
        score += 0.2

    if solution_str.strip() == str(ground_truth).strip():
        score += 1.0

    return {
        "score": score,
        "format_score": 0.2,
    }
```

运行时通过 Hydra 配置接入：

```bash
reward.custom_reward_function.path=/path/to/my_xxpo_reward.py \
reward.custom_reward_function.name=compute_score
```

如果你想做类似 DAPO 的长度惩罚、额外 reward 日志、复杂 extra info，可以参考：

```text
verl/workers/reward_manager/dapo.py
```

DAPO reward manager 的典型配置：

```bash
reward.reward_manager.name=dapo \
+reward.reward_kwargs.overlong_buffer_cfg.enable=True \
+reward.reward_kwargs.overlong_buffer_cfg.len=4096 \
+reward.reward_kwargs.overlong_buffer_cfg.penalty_factor=1.0 \
+reward.reward_kwargs.overlong_buffer_cfg.log=False
```

适合只改 reward 的情况：

- 新任务。
- 新打分规则。
- 格式奖励。
- 长度奖励或长度惩罚。
- 多维 reward 记录。
- code / math / tool-use 任务的判分逻辑。

## 4. 第二层：改 policy loss

如果你的 XXPO 主要是改 policy gradient objective，比如换 clip 方式、换 ratio、换 token/sequence 聚合方式，看：

```text
verl/trainer/ppo/core_algos.py
```

里面已经有 policy loss registry：

```python
@register_policy_loss("vanilla")
def compute_policy_loss_vanilla(...):
    ...
```

新增一个 XXPO loss：

```python
@register_policy_loss("xxpo")
def compute_policy_loss_xxpo(
    old_log_prob,
    log_prob,
    advantages,
    response_mask,
    loss_agg_mode="token-mean",
    config=None,
    rollout_is_weights=None,
):
    # 例子：先从 PPO ratio 开始改
    negative_approx_kl = log_prob - old_log_prob
    ratio = negative_approx_kl.exp()

    # 这里替换成你的 XXPO objective
    pg_losses = -advantages * ratio

    pg_loss = agg_loss(
        loss_mat=pg_losses,
        loss_mask=response_mask,
        loss_agg_mode=loss_agg_mode,
        **config.global_batch_info,
    )

    pg_metrics = {
        "actor/xxpo_ratio_mean": ratio.detach().mean().item(),
    }
    return pg_loss, pg_metrics
```

运行时配置：

```bash
actor_rollout_ref.actor.policy_loss.loss_mode=xxpo
```

可以参考的已有 loss：

- `compute_policy_loss_vanilla`
- `compute_policy_loss_gspo`
- `compute_policy_loss_sapo`
- `compute_policy_loss_gpg`
- `compute_policy_loss_clip_cov`
- `compute_policy_loss_kl_cov`

适合改 policy loss 的情况：

- 改 PPO clip。
- 改 token-level / sequence-level ratio。
- 改正负 advantage 的处理方式。
- 加额外 KL 项。
- 加 token-level reweight。
- 改 loss aggregation。

## 5. 第三层：改 advantage / return

如果你的 XXPO 主要是改 baseline 或 advantage，比如新的 group baseline、新的 leave-one-out baseline、新的 reward normalization，看：

```text
verl/trainer/ppo/core_algos.py
```

里面有 advantage estimator registry：

```python
@register_adv_est("grpo")
def compute_grpo_outcome_advantage(...):
    ...
```

新增一个 XXPO advantage：

```python
@register_adv_est("xxpo")
def compute_xxpo_advantage(
    token_level_rewards,
    response_mask,
    index=None,
    config=None,
    **kwargs,
):
    # token_level_rewards: [batch, response_len]
    # response_mask: [batch, response_len]
    # index: group id，GRPO 类算法通常用它把同一个 prompt 的多条 response 分组

    scores = token_level_rewards.sum(dim=-1)

    # 这里替换成你的 baseline / normalization
    baseline = scores.mean()
    adv_scalar = scores - baseline

    advantages = adv_scalar.unsqueeze(-1) * response_mask
    returns = advantages
    return advantages, returns
```

运行时配置：

```bash
algorithm.adv_estimator=xxpo
```

可以参考的已有 estimator：

- `compute_grpo_outcome_advantage`
- `compute_rloo_outcome_advantage`
- `compute_reinforce_plus_plus_outcome_advantage`
- `compute_remax_outcome_advantage`
- `compute_gpg_outcome_advantage`
- `compute_gdpo_outcome_advantage`

适合改 advantage 的情况：

- 换 group baseline。
- 换 reward normalization。
- 关掉或替换 std normalization。
- 做 per-token baseline。
- 做 leave-one-out baseline。
- 引入额外 reward dimension。

## 6. 第四层：改 trainer 主流程

只有当前三层不够时，才改：

```text
verl/trainer/ppo/ray_trainer.py
```

重点函数：

- `RayPPOTrainer.fit()`
- `compute_advantage()`
- `_update_actor()`
- `_update_critic()`
- `_compute_old_log_prob()`
- `_compute_ref_log_prob()`
- `_compute_values()`

`fit()` 的主链路大致是：

```text
load batch
  -> rollout generate
  -> reward
  -> old_log_prob
  -> ref_log_prob
  -> values
  -> advantage
  -> critic update
  -> actor update
  -> validate / save
```

需要改 trainer 的情况：

- 你要多次 rollout。
- 你要根据 reward 动态重采样。
- 你要额外生成 baseline response。
- 你要插入新的模型角色。
- 你要改变 actor 和 critic 的更新顺序。
- 你要做 off-policy correction 或 replay buffer。
- 你要做特殊 batch filtering，而不是单纯改 reward 或 advantage。

如果只是“我的 loss 公式不一样”，不要先改 `fit()`。

## 7. 一个最小 XXPO 实验配置

可以先从 GRPO/DAPO 风格开始，只替换 reward 和 loss：

```bash
python3 -m verl.trainer.main_ppo \
  data.train_files=/path/to/train.parquet \
  data.val_files=/path/to/test.parquet \
  algorithm.adv_estimator=grpo \
  actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.actor.policy_loss.loss_mode=xxpo \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.001 \
  reward.custom_reward_function.path=/path/to/my_xxpo_reward.py \
  reward.custom_reward_function.name=compute_score \
  trainer.logger=console \
  trainer.val_before_train=False
```

如果你要从 DAPO reward manager 开始：

```bash
python3 -m verl.trainer.main_ppo \
  data.train_files=/path/to/train.parquet \
  data.val_files=/path/to/test.parquet \
  algorithm.adv_estimator=grpo \
  actor_rollout_ref.rollout.n=8 \
  actor_rollout_ref.actor.policy_loss.loss_mode=xxpo \
  reward.reward_manager.name=dapo \
  +reward.reward_kwargs.overlong_buffer_cfg.enable=True \
  +reward.reward_kwargs.overlong_buffer_cfg.len=4096 \
  +reward.reward_kwargs.overlong_buffer_cfg.penalty_factor=1.0 \
  trainer.logger=console
```

## 8. 推荐的文件组织

做本地研究时，建议这样组织：

```text
verl/trainer/ppo/core_algos.py
  - 注册 xxpo advantage
  - 注册 xxpo policy loss

my_rewards/
  - xxpo_reward.py

examples/xxpo_trainer/
  - run_xxpo_qwen_0_5b_gsm8k.sh
  - run_xxpo_qwen_7b_math.sh

cdocs/
  - xxpo_algorithm_extension_guide.md
```

如果后面要整理成可提交 PR，再考虑把实验代码拆得更干净，并补充测试。

## 9. 最小验证方式

改完后不要直接跑大模型长任务。先做三个小验证：

1. `trainer.total_epochs=1`，确认流程能跑通。
2. `trainer.test_freq=1`，确认 reward 和 metric 有输出。
3. 小 batch、小 rollout，例如 `data.train_batch_size=8`、`actor_rollout_ref.rollout.n=2`，确认 loss 不 NaN。

重点看日志：

- `critic/score/mean` 或 reward 相关 metric。
- `actor/pg_loss`
- `actor/ppo_kl`
- `actor/pg_clipfrac`
- 自己新增的 `actor/xxpo_*` metric。

如果 reward 没变化，先查 custom reward 是否真的被调用。

如果 loss 没变化，先查 `actor_rollout_ref.actor.policy_loss.loss_mode` 是否真的设置成 `xxpo`。

如果 advantage 没变化，先查 `algorithm.adv_estimator` 是否真的设置成 `xxpo`。

## 10. 一句话原则

只改任务：改 reward。

只改目标函数：改 policy loss。

只改 baseline / advantage：改 advantage estimator。

改训练时序或数据流：最后才改 `RayPPOTrainer.fit()`。
