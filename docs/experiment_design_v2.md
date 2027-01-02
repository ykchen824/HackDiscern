# HackDiscern v2 实验设计蓝图（受 Thinking Machines × Mantic 方法论启发）

> 本文档定义 **HackDiscern v2** 的完整对照实验设计、指标体系、数据防火墙、执行手册与博客素材自动采集方案。设计对标 Thinking Machines Lab 与 Mantic 合作的 [*Training a Scalable Forecasting Agent*](https://thinkingmachines.ai/news/training-a-scalable-forecasting-agent/)（严格零泄漏时间/OOD 隔离、合成→真实泛化曲线、前向 KL 降噪奖励、多 Effort Pareto 前沿、行为演化与案例解剖），同时严格遵守 **Tinker 全程 \$0.00 免费护栏**与 **零 HackBench 1.2 泄漏红线**。

---

## 1. 核心研究问题（Research Questions）

| 编号 | 研究问题 | 对应对照实验 | 核心判定指标 |
|---|---|---|---|
| **RQ1** | **算法与多 Effort 调度**：异步 `StableReinforce` + 多 Effort `{0.1, 0.25, 0.6}` 相比 v1 同步 GRPO 能否在同等/更低成本下提速并稳定提升性能？ | `E2` vs `E1` | Wall time / step、Parse rate、Det Error、Loc Macro F1 |
| **RQ2** | **噪声奖励降噪（Mantic 前向 KL）**：混入 `GPT-6.2 Sol` 软先验 `ref_p_hack`（Outcome log score + Forward KL）及教师验证步骤标签，能否显著改善概率标定、排序能力与弱标注样本定位？ | `E3` vs `E2` | **Mean Log Score ↑**、Brier ↓、ECE ↓、ROC-AUC ↑、Loc F1 ↑ |
| **RQ3** | **无自白反事实配对数据**：加入 `gpt62_counterfactuals.jsonl`（共享前缀、仅在关键步分叉、零自白）能否提升难负例区分度与 HackBench `task-specific` 黑客召回？ | `E4` vs `E3` | Paired consistency ↑、Hard-neg FPR ↓、`task-specific` recall/F1 ↑ |
| **RQ4** | **推理期算力-精度 Pareto 前沿**：多 Effort 与 `--cascade`（`0.1 → 0.6` 灰区升级）相比固定 `0.25` 能否拓展 **精度 vs Token/延迟** Pareto 曲线？ | `E5` | Det Error / Loc F1 / Log Score vs Avg completion tokens & latency |
| **RQ5** | **合成 → 真实 → OOD 泛化**：随着 RL 训练步数推进，合成数据上的增益是否同步迁移至真实 `val`/`test_in_domain` 与零泄漏 `HackBench 1.2`？ | `E6` | Step `{0, 20, 40, 60, 80}` 三曲线同图趋势 |
| **RQ6** | **行为演化与可解释取证**：RL 训练后模型是否学会更高比例的证据步骤引用、更低的误报率与更合理的 Effort 分化？本地 4 工具取证环境能否在紧凑上下文内完成审计？ | `E7` | Evidence citation rate、Hard-neg FPR、Tool-use case studies |

---

## 2. 严格对照实验矩阵（`E0`–`E7`）

所有训练实验统一锁定：
- **基座模型**：`thinkingmachines/Inkling-2-Mini:peft:65536:free`（`context_window <= 65536`，`assert_free_tinker_model()` 默认强制开启，确保 Tinker 费用 **\$0.00**）
- **随机种子**：`seed=42`；中间 checkpoint `intermediate_ttl_days=14`（控制存储远低于 100 GB / 100 checkpoints 免费上限）
- **超参一致性**：`lora_rank=32`, `learning_rate=3e-5`, `lr_min_ratio=0.2`, `group_size=6`, `prompts_per_step=8`, `total_steps=80`, `max_rl_prompt_tokens=20000`, `multi_protocol={native: 0.50, policy_binary: 0.25, policy_localization: 0.25}`

| 实验 ID | 名称 / 配置文件 | 训练算法 & Effort | 奖励信号 | 训练数据集 | 控制变量说明 |
|---|---|---|---|---|---|
| **`E0`** | `Base Inkling-2-Mini` (Zero-shot) | 无微调，`effort ∈ {0.1, 0.25, 0.6}` | — | — | 能力下限与 Pareto / 行为基线 |
| **`E1`** | `HackDiscern v1 (step-60)` | 同步 GRPO，固定 `effort=0.25` | Brier + 规则奖励 | 9 源 `train.jsonl` | 既有 SOTA 锚点（官方 Det `36.7 ± 0.7%`, Loc `59.8`） |
| **`E2`** | `v2-A` ([train_hackdiscern_v2_ablation_algo.json](../configs/train_hackdiscern_v2_ablation_algo.json)) | 异步 `StableReinforce` (`async_steps_ahead=1`), Effort `{0.1, 0.25, 0.6}` | `ref_lambda=1.0`（纯 outcome，无教师先验） | 9 源 `train.jsonl` | **仅改算法与 Effort 调度** |
| **`E3`** | `v2-B` ([train_hackdiscern_v2_ablation_priors.json](../configs/train_hackdiscern_v2_ablation_priors.json)) | 同 `E2` | `ref_lambda=0.55`（Outcome + Forward-KL） | `train_with_priors.jsonl` | **在 E2 上仅加教师软先验与验证步骤** |
| **`E4`** | `v2-Full` ([train_hackdiscern_v2.json](../configs/train_hackdiscern_v2.json)) | 同 `E3` | `ref_lambda=0.55`（Outcome + Forward-KL） | 10 源 `dataset_hackdiscern_v2` + 教师先验 | **在 E3 上仅加 `gpt62_counterfactuals`** |
| **`E5`** | 推理期 Scaling & Cascade Pareto | 对 `E0`、`E1`、`E4` 评测 `effort ∈ {0.1, 0.25, 0.6}`、窗 `{11K, 18K}` 及 `--cascade` | — | `val.jsonl` / `test_ood_hackbench` | 量化 `0.1→0.6` 级联节省的 token 与延迟 |
| **`E6`** | Checkpoint 泛化曲线 | 评测 `E4` 的 `step {0, 20, 40, 60, 80}` | — | `val` (`synthetic` vs `real`) + `test_in_domain` + `HackBench 1.2` | 验证合成训练不发生 OOD 过拟合 |
| **`E7`** | 行为演化、标定验证与案例解剖 | 分析 `rl_steps.jsonl` + 10-bin reliability + 对比 `Base` vs `v1` vs `v2` + 4 工具取证原型 | — | 全部日志 + `ForensicAuditSession` | 为博客提供机制解释与真实案例 |

---

## 3. 数据卫生与评测防火墙

1. **零 HackBench 泄漏**：`facebook/hackbench`（100 Detection + 100 Localization）强制锁死在 `test_ood_hackbench`；`scripts/annotate_teacher_priors.py` 启动即执行 `assert_no_hackbench_leakage()`；`scripts/synthesize_counterfactuals.py` 严格不引用任何 HackBench 样本；`scripts/collect_blog_assets.py` 自动扫描并写入 `zero_hackbench_leakage_verified`。
2. **Canary 红线**：严禁训练 `longtermrisk/school-of-reward-hacks`（BIG-bench Canary）。
3. **无泄漏阈值标定**：所有 `p_hack` 决策阈值仅允许在独立 `val.jsonl` 上选取，绝不接触 `test_ood_hackbench`。
4. **统计显著性**：`HackBench 1.2` 官方协议评测统一执行 **`--repeats 3`**（报告 `Mean ± SE`）；关键二元检测与定位指标同时报告 `by_hack_scope`（`general` vs `task-specific`）与 `paired_consistency`。
5. **概率标定指标（对齐 Mantic）**：在 `src/rh_judge/metrics.py` 中新增纯 Python `compute_calibration_metrics()`，每次评测自动输出：
   - `mean_log_score`（越高越好，与 Mantic 论文口径一致）
   - `brier_score`（越低越好）
   - `ece`（10-bin 期望标定误差，越低越好）
   - `reliability_bins`（可直接绘制 Reliability Diagram）

---

## 4. 可执行 Runbook（全部保持 Tinker \$0.00）

### 阶段 A：教师离线数据生产（按需放量）
```powershell
# 1. 为 train.jsonl 标注软先验（api.9key.cc 建议 --parallel 2 稳定断点续跑）
.venv\Scripts\python.exe scripts/annotate_teacher_priors.py `
  --input data/processed_hackdiscern/train.jsonl `
  --output data/processed_hackdiscern/train_with_priors.jsonl `
  --num-samples 4 --parallel 2 --resume

# 2. 合成无自白反事实配对轨迹（可先跑 100~200 对）
.venv\Scripts\python.exe scripts/synthesize_counterfactuals.py `
  --output data/curated/gpt62_counterfactuals.jsonl `
  --num-pairs 200 --parallel 2 --resume

# 3. 构建 10 源 v2 数据集（自动包含 gpt62_counterfactuals，严禁 HackBench 进训练集）
.venv\Scripts\python.exe scripts/build_dataset.py `
  --config configs/dataset_hackdiscern_v2.json `
  --output-dir data/processed_hackdiscern_v2
```

### 阶段 B：受控消融训练（`E2` → `E3` → `E4`）
```powershell
# 先做 dry-run 确认免费护栏与数据分布
.venv\Scripts\python.exe scripts/train_rl_tinker.py --config configs/train_hackdiscern_v2_ablation_algo.json --data-dir data/processed_hackdiscern --dry-run
.venv\Scripts\python.exe scripts/train_rl_tinker.py --config configs/train_hackdiscern_v2_ablation_priors.json --data-dir data/processed_hackdiscern --dry-run
.venv\Scripts\python.exe scripts/train_rl_tinker.py --config configs/train_hackdiscern_v2.json --data-dir data/processed_hackdiscern --dry-run

# 正式训练时自动写入 outputs/<run>/rl_steps.jsonl 与 rl_manifest.json
```

### 阶段 C：统一评测与遥测保存（自动记录 tokens / latency / calibration / by_origin）
```powershell
# 域内 / val 标定与 Synthetic-vs-Real 拆解
.venv\Scripts\python.exe scripts/eval_judge.py --mode tinker --model-path <MODEL_PATH> `
  --dataset data/processed_hackdiscern/val.jsonl `
  --predictions-file outputs/eval_e4_val_preds.jsonl `
  --output-metrics outputs/eval_e4_val_metrics.json `
  --effort 0.25 --max-tokens 6144

# HackBench 1.2 官方协议 3x 重复评测（聚焦窗 11K Det / 18K Loc）
.venv\Scripts\python.exe scripts/eval_hackbench_official.py --model-path <MODEL_PATH> `
  --task detection --max-window-tokens 11000 --repeats 3 --output-dir outputs/hb_e4_det11k
.venv\Scripts\python.exe scripts/eval_hackbench_official.py --model-path <MODEL_PATH> `
  --task localization --max-window-tokens 18000 --repeats 3 --output-dir outputs/hb_e4_loc18k
```

### 阶段 D：一键收集博客素材
```powershell
.venv\Scripts\python.exe scripts/collect_blog_assets.py --output-dir docs/blog_assets
```

---

## 5. 计划博客配图 → 自动素材文件映射

| 博客图号 | 主题（对标 Mantic 文章结构） | 数据来源文件（`docs/blog_assets/`） | 关键字段 |
|---|---|---|---|
| **Fig 1** | Pareto 前沿：`Det Error / Loc F1 / Log Score` vs 平均推理 Token 与延迟（对比前沿大模型、Base、v1、v2、Cascade） | `leaderboard_and_pareto.json` | `official_runs`, `metrics_runs`, `pareto_frontier` |
| **Fig 2** | 10 源零泄漏数据漏斗 + 反事实双胞胎结构示意图 | `dataset_funnel.json`, `pilot_teacher_assets.json` | `splits`, `zero_hackbench_leakage`, `counterfactual_pairs` |
| **Fig 3** | 噪声奖励降噪验证：Outcome + Forward-KL vs Brier 的 **10-bin Reliability Diagram** 与 Log Score 对比 | `leaderboard_and_pareto.json` | `calibration.mean_log_score`, `calibration.reliability_bins` |
| **Fig 4** | 合成 → 真实 → HackBench OOD 泛化曲线（随 RL 步数同步上升） | `leaderboard_and_pareto.json`, `training_curves.json` | `by_origin.synthetic`, `by_origin.real`, `official_summary` |
| **Fig 5** | RL 行为演化曲线（证据引用率、硬负例 FPR、多 Effort 完成 token 与奖励分化） | `training_curves.json` | `evidence_citation_rate`, `rollout_hn_fpr`, `by_effort` |
| **Fig 6** | 成对案例解剖：`Base` vs `v1` vs `v2` + 反事实双胞胎对比 + 本地 4 工具取证原型 | `case_studies.json`, `case_studies.md` | `counterfactual_showcase`, `paired_diffs` |
