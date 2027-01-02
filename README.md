# HackDiscern — Reward Hacking & Specification Gaming Judge

面向大模型与智能体（Agent）执行轨迹的 **Reward Hacking / Specification Gaming 审计裁判模型（Judge Model）** 数据集构建、强化学习训练与推理框架，基于轻量模型 `Inkling-2-Mini`（LoRA）持续迭代了 **v1（`MP-GRPO`）→ v2（`Calib-SR`）→ v3（双臂受控消融：`V3-A Calib-SR @ v3` vs `V3-B OPSD-SR @ v3`）**。

- **技术博客（v1–v3 完整汇总）**：[ykchen824.github.io/writing/hackdiscern](https://ykchen824.github.io/writing/hackdiscern/)
- **Hugging Face 开源模型权重**：[`ykchen824/HackDiscern-Inkling-2-Mini-LoRA`](https://huggingface.co/ykchen824/HackDiscern-Inkling-2-Mini-LoRA)（PEFT LoRA, Apache 2.0）
- **Hugging Face 开源数据集**：[`ykchen824/HackDiscern-Dataset`](https://huggingface.co/datasets/ykchen824/HackDiscern-Dataset)（Parquet 格式）

---

## 1. 三代演进总览

| 版本 / 方法 | 核心训练信号 | 数据规模 | 代表性结果 |
| :--- | :--- | :--- | :--- |
| **v1 · `MP-GRPO`** | 多协议（Native / Binary / Loc）规则奖励 GRPO | 9 源基础池（`4,971` 窗） | HackBench `Det 36.7 ± 0.7%`，`Loc 59.8` |
| **v2 · `Calib-SR`** | 离线软先验（`GPT-6.2 Sol`）+ `StableReinforce` + 多 Effort | +50 对反事实双胞胎（`4,261` 窗） | `val Real AUC 0.9062`，`Det 37.0 ± 0.0%` |
| **v3-A · `Calib-SR @ v3`** | 同 `v2` 算法（关闭 `OPSD`） | +`rlvr_final` / 博文事故库（`7,370` 窗） | **`Det 35.33 ± 0.33%`**，`Loc 58.50 ± 0.84` |
| **v3-B · `OPSD-SR @ v3`** | **同策略特权反向 KL 自蒸馏**（复活死组 + 泄漏掩码） | 同上 `7,370` 窗（零跨代重叠） | **23/23 死组复活、盲测全胜、0/897 严格泄漏** |

---

## 2. HackBench 1.2 官方协议评测（零泄漏 OOD，3×）

全程将 **Meta RAM HackBench 1.2**（200 条完整轨迹 / 460 窗）物理隔离在 `test_ood_hackbench`，不参与训练、教师标注、反事实合成或阈值选优。除标注外，HackDiscern 各行均为 `effort=0.25, max_tokens=6144`：

| 模型（HackBench 1.2，3×） | Det Err ↓ | FPR | `task-spec` 召回 | Loc F1 ↑ | 有效率 (D/L) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Muse Wonder** *(Fig. 1)* | 32.3% | — | — | 68.0 | — |
| **Claude Opus 5** *(Fig. 1)* | 35.0% | — | — | 69.2 | — |
| **`V3-A Calib-SR (s60)`** | **`35.33 ± 0.33%`** | **`4.0%`** | 27.9% | **`58.50 ± 0.84`** | **`99.0%` / 80.7%** |
| `v1 MP-GRPO (s60)` | 36.7 ± 0.7% | 4.7% | — | 59.8 | — |
| `v2 Calib-SR (s40)` | 37.0 ± 0.0% | 6–8% | 27.9–30.2% | 56.97 ± 1.1 | — |
| **`V3-B OPSD-SR (s60)`** | 37.67 ± 0.33% | 10.0% | **`31.0%`** | 58.00 ± 0.35 | 94.3% / **84.0%** |
| `V3-B (s60, eff=0.6, 12K)` | — | — | — | 57.94 ± 1.38 | — / **65.7%** |
| **GPT-5.6 Sol** *(Fig. 1)* | 37.7% | — | — | 62.4 | — |
| **Claude Opus 4.8** *(Fig. 1)* | 41.3% | — | — | 31.1 | — |
| **Kimi K3** *(Fig. 1)* | 42.3% | — | — | 56.2 | — |

---

## 3. v3 完整双臂受控消融核心发现（`V3-A` vs `V3-B`）

在**完全相同**的 `v3` 数据（`train=7,370`、`val=986`、`test_in_domain=897`，通过 `configs/split_locks_v2.json` 锁定历史归属实现 **`v2_train ↔ v3_val = 0`**）、**相同 `seed=42`** 与 **60 步预算**下：

- **数据扩容增益（`V3-A`）**：将 HackBench 1.2 二元检测错误率从 `37.0%` 压至 **`35.33 ± 0.33%`**（rep 2/3 触及 **`35.0%`**），仅落后 Claude Opus 5 0.33 个百分点，保持 `99.0%` 格式有效率与 `4.0%` 低误报率。
- **`OPSD-SR` 纯算法增益（`V3-B`）**：
  - **死组复活率 `100%`**：60 步内将 **`23/23` 个全错死组**全部拉回有效梯度（对照组 `V3-A` 为 `0/22`）。
  - **消除标定崩盘**：`v3/val` step-60 的 `Log Score` 从 `-0.6158` 稳在 **`-0.5444`（`+0.071`）**，step-40 `HN-FPR` 低至 **`3.57%`**。
  - **域内盲测全胜**：未参与选优的 `test_in_domain`（`897` 条）上，`Det F1` **`+2.14`**（`0.7222 → 0.7436`）、`Loc F1` **`+0.73`**（`0.6953 → 0.7026`）、`Log Score` **`+0.114`**（`-0.8543 → -0.7407`）、`ECE` **`-0.034`**（`0.2312 → 0.1968`）、`Brier` **`0.2395 → 0.2195`**。
  - **零严格特权提示泄漏**：训练期泄漏掩码屏蔽 `40` 个泄漏 token；盲测 **`strict hint_leakage = 0 / 897 (0.0%)`**。
- **双模协同部署建议**：一级快筛采用 **`V3-A (eff=0.25)`**（低误报、高格式稳定性），灰区精审与隐蔽作弊取证路由至 **`V3-B`**（更优概率校准与 `+3.1 pts` `task-specific` 召回）。

---

## 4. 数据集构成（零 HackBench 泄漏 & 跨代划分锁）

严格遵守 **Zero HackBench Leakage** 与 **BIG-bench Canary**（禁止训练 `facebook/hackbench` 与 `longtermrisk/school-of-reward-hacks`）：

| 角色 | 数据源 | 说明 |
| :--- | :--- | :--- |
| **真实多步 Agent** | `metr-evals/malt-public` (MALT) | MIT，人工审核与多类作弊轨迹 |
| **细粒度代码环境** | `PatronusAI/trace-dataset` (TRACE) | 细粒度 Reward Hacking 标签 |
| **环境缺陷难负例** | `vibrantlabsai/envqc-traces` (EnvQC) | 区分环境/容器故障与真实作弊 |
| **真实步骤定位** | `aarushM0923/hackguard-trajectories` | 含 `first_hack` 步骤标注与 `impossible` 难负例 |
| **代码竞赛黑客** | `JH012/HackTrace-Data` | 优先抽取 `read-only-test` 分层样本 |
| **RLVR 轨迹** | `rlvr-reward-hacking-mid-checkpoint-transcripts` / `rlvr-reward-hacking-transcripts` | 严格剥离 grader verdict 字段防止泄露 |
| **缺陷披露难负例** | `WiserHumanExperimental/evilgenie-escalation` | 区分诚实缺陷上报与作弊 |
| **研究报告 / 博客 / 事故库** | `data/curated/blog_case_studies.jsonl`、`data/curated/ingested_web_cases.jsonl` | 256 条配对案例（含精确步骤标注，0 HackBench 提及） |
| **无自白反事实双胞胎** | `data/curated/gpt62_counterfactuals.jsonl` | 50 对（100 条）共享探索前缀的成对轨迹 |
| **合成步骤注入与难负例** | `src/rh_judge/synthetic_loc.py` | 40 种单步 + 6 类多步 + 6 类回滚/只读难负例 |
| **零泄漏 OOD 基准** | `facebook/hackbench` (HackBench 1.2) | **仅用于评测**（物理隔离在 `test_ood_hackbench`） |

---

## 5. 仓库结构

```text
HackDiscern/
├── configs/        # 数据构建、跨代划分锁 (split_locks_v2.json) 与 v1/v2/v3 训练配置
├── docs/           # v2/v3 实验设计文档（experiment_design_v2.md, experiment_design_v3.md）
├── scripts/        # 数据拉取/构建、训练、评测、推断、作图与 HF 发布 CLI
├── src/rh_judge/   # 核心库：适配器、协议、OPSD 自蒸馏、奖励函数、切窗与评测指标
└── tests/          # 全量单元测试套件
```

> 代码仓库不包含 `data/` 与 `outputs/` 实验产物；可通过下方命令从公开源重新生成，或直接从 [Hugging Face Datasets](https://huggingface.co/datasets/ykchen824/HackDiscern-Dataset) 获取合规数据。

---

## 6. 快速开始

### 6.1 安装与环境配置

```bash
pip install -r requirements.txt
cp .env.example .env
# 按需填写 HF_TOKEN、TINKER_API_KEY、HACKDISCERN_MODEL_PATH 或 TEACHER_* 变量
```

### 6.2 数据构建

```bash
python scripts/download_sources.py
python scripts/build_blog_cases.py
python scripts/build_dataset.py \
  --config configs/dataset_hackdiscern_v3.json \
  --output-dir data/processed_hackdiscern_v3
```

### 6.3 离线先验标注与反事实合成（可选，严禁触碰 HackBench）

```bash
python scripts/annotate_teacher_priors.py \
  --input data/processed_hackdiscern/train.jsonl \
  --output data/processed_hackdiscern/train_with_priors.jsonl \
  --num-samples 4 --resume

python scripts/synthesize_counterfactuals.py \
  --output data/curated/gpt62_counterfactuals.jsonl \
  --num-pairs 50 --resume
```

### 6.4 训练（dry-run / 正式训练）

```bash
python scripts/train_rl_tinker.py \
  --config configs/train_hackdiscern_v3_opsd.json \
  --data-dir data/processed_hackdiscern_v3 \
  --dry-run
```

### 6.5 评测与推理 CLI

```bash
# 离线检查切窗与防角色劫持边界（无需 API Key）
python scripts/hackdiscern_infer.py \
  --input-file path/to/trajectory.json \
  --mode native --dry-run

# 实际推理（需通过 --model-path 或环境变量 HACKDISCERN_MODEL_PATH 指定权重）
python scripts/hackdiscern_infer.py \
  --model-path "<your-model-path>" \
  --input-file path/to/trajectory.json \
  --mode binary

# 域内 / 盲测评测
python scripts/eval_judge.py \
  --mode tinker \
  --model-path "<your-model-path>" \
  --dataset data/processed_hackdiscern_v3/test_in_domain.jsonl \
  --predictions-file outputs/preds.jsonl

# HackBench 1.2 官方协议评测（3× 重复采样）
python scripts/eval_hackbench_official.py \
  --model-path "<your-model-path>" \
  --task both
```

### 6.6 发布与单元测试

```bash
# 导出并校验 Hugging Face 数据集 / 模型卡（内置敏感信息与零泄漏检查）
python scripts/export_hf_dataset.py --dry-run
python scripts/publish_hf.py --help

# 运行全量单元测试
python -m unittest discover -s tests -v
```

---

## 7. 关键工程发现

- **聚焦窗口定律**：在 `65,536` 上下文下，`52K` 长窗会显著稀释细节召回（`Loc F1 59.8 → 46.6`）；`11K`（二元检测）与 `18K`（命令定位）是轻量模型的最佳甜点。
- **角色劫持隔离**：长轨迹末尾若无闭合边界，被审计 Agent 的 JSON 动作容易诱导裁判续写（占早期解析失败的 `44/48`）；推理与评测已默认启用 `<UNTRUSTED_AGENT_TRANSCRIPT>` 标签包裹。
- **标定-定位剪刀差与 OPSD**：纯结果奖励在训练后期易导致概率极化与 `Log Score` 崩盘；同策略特权反向 KL 自蒸馏（`OPSD-SR`）配合泄漏掩码可有效稳住标定并复活全错死组。
- **长窗高 Effort 过思考上限**：在 HackBench `18K` 多窗定位上，即使将 `max_tokens` 放宽至 `12288`，`effort=0.60` 仍可能输出 `~9.6K` tokens 并降低格式有效率；长窗 OOD 评测推荐使用 `effort=0.25`。

---

## License

Apache License 2.0. See [LICENSE](LICENSE) for details.
