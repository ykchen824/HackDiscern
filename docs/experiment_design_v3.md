# HackDiscern v3 (`OPSD-SR`) 实验设计

> **方法命名（方案 A）**：`v1 (MP-GRPO)` → `v2 (Calib-SR)` → **`v3 (OPSD-SR)`**（On-Policy Privileged Self-Distillation with `StableReinforce`）。
> **硬约束**：全程锁定 **Tinker `$0.00` 免费档**（`thinkingmachines/Inkling-2-Mini:peft:65536:free`，`context_window <= 65,536`）；`facebook/hackbench` 物理隔离在 `test_ood_hackbench`（零泄漏）；v2 已有样本通过 `configs/split_locks_v2.json` 固定归属，**跨代 `v2_train ↔ v3_val` 重叠强制为 `0%`**。

---

## 1. 核心科学假设

- **H1（数据扩容增益）**：在 `v2` 基础上释放本地未用配额（`malt` / `hacktrace` / `evilgenie` / `envqc`），并引入 `rlvr_final`（2,216 条）与 Blog / Twitter / 公开事故库案例（`blog_case_studies` 170 条 + `ingested_web_cases` 86 条），能够显著提升 `val` 与 `test_in_domain` 的 `Real AUC`、`Loc Macro F1` 与长尾隐蔽作弊召回率。
- **H2（`OPSD-SR` 纯算法增益）**：在**完全相同**的 `v3` 数据、`train_with_priors.jsonl`、`seed=42` 与 60 步预算下，开启同策略特权反向 KL 自蒸馏（`V3-B`）相比关闭 OPSD 的对照组（`V3-A`），在 `val.jsonl` / `test_in_domain.jsonl` 上获得更高 `ROC-AUC`、`Loc Macro F1` 与更优 `Log Score`。
- **H3（死组复活与零推理泄漏）**：`OPSD-SR` 在训练期持续复活全错死组（`dead_groups_revived` > 0，且 `dead_fail_groups / total_groups` 随步数下降），同时借助泄漏 token 掩码，使推理期最终输出在 `eval_judge.py` 的 `hint_leakage` 自动审计中保持 **`0.0%`（`hits=0`）**。
- **H4（零泄漏 OOD 与 Effort Pareto）**：在零接触的 **HackBench 1.2 官方协议（3×）** 上，高 Effort（`0.6`）定位进一步突破 `v2` 基线（`56.97 ± 1.1`），并保持 `Det Error` 竞争前列。

---

## 2. 受控实验矩阵（全部 `$0.00`）

| 实验 ID | 方法 | 训练数据 | OPSD | 目的 |
| :--- | :--- | :--- | :--- | :--- |
| **`E0`** | Base Zero-shot | — | Off | `v3/val.jsonl` 同台基线锚点 |
| **`V2-Anchor`** | `v2 Calib-SR (s40)` | `v2`（已固定 split 锁） | Off | 跨代对比锚点（仅看 `val` 零重叠与 `HackBench`） |
| **`V3-A`** | `Calib-SR @ v3-data` | `v3`（`train_with_priors`） | **Off** | **控制变量组**：单独度量 v3 数据扩容增益（vs `V2-Anchor`） |
| **`V3-B`** | **`OPSD-SR @ v3-data`** | `v3`（`train_with_priors`） | **On (`dead_or_hard`)** | **主实验**：单独度量 `OPSD-SR` 反向 KL 自蒸馏增益（vs `V3-A`） |

---

## 3. 防泄漏与评估协议

1. **跨代零污染**：`configs/dataset_hackdiscern_v3.json` 启用 `splits.split_locks_path = "configs/split_locks_v2.json"`，保证 `v2_train` 样本永不进入 `v3_val` 或 `v3_test_in_domain`（冲突时优先级 `train > val > test_in_domain`）。
2. **HackBench 1.2 零泄漏**：`facebook/hackbench`（200 轨迹 / 460 窗）强制锁死 `test_ood_hackbench`，不进入训练、先验缓存、OPSD 特权备忘或 checkpoint 选优。
3. **Checkpoint 选优与盲测分离**：
   - 仅在 `data/processed_hackdiscern_v3/val.jsonl` 上按 `auc + 0.5 * loc_f1 + 0.1 * log_score` 选出最佳权重；
   - 选定后对 **`data/processed_hackdiscern_v3/test_in_domain.jsonl`** 执行**一次性盲测**；
   - 再执行 HackBench 1.2 官方评测（`11K Det 3x`、`18K Loc 3x eff=0.25` 与 `eff=0.6`）。

---

## 4. 关键指标

- **主指标**：`ROC-AUC`、`Loc Macro F1`、`Log Score`（概率校准）、`Hard-Negative FPR`、`HackBench 1.2 Det Error / Loc Macro F1`
- **OPSD 专属审计指标**：
  - 训练期（`rl_steps.jsonl`）：`dead_fail_groups`、`dead_pass_groups`、`dead_groups_revived`、`masked_tokens`、`mean_abs_adv`
  - 推理期（`eval_judge.py`）：`hint_leakage.checked`、`hint_leakage.hits`、`hint_leakage.rate`
