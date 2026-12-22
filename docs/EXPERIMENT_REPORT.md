# 中间执行状态监督对 Transformer 组合泛化的受控实验报告

> **项目**：DATA 8014 (Fall 2026) — *When Do Intermediate Execution Steps Improve Compositional Generalization?*
> **实验状态**：24 / 24 组正式实验全部完成（`FP32` + 确定性算法 + `batch_size=128`，3 个随机种子 `11 / 22 / 33`，624 个结果组，无截断、无缺失种子）
> **路径约定**：本文档中所有相对路径均以项目根目录 `state-supervision-main/` 为基准（若从上级工作区访问，加前缀 `state-supervision-main/` 即可；文档内图片使用相对当前目录 `results/` 的路径 `figures/...` 以便直接渲染）。

---

## 1. 核心结论速览

本研究在“所有基础单操作均已见过”的合成字符串程序任务上，通过 24 组从零训练的 4.74M 参数 Transformer 受控实验，对 Proposal 提出的三个核心问题给出了清晰、可复现的实证回答：

1. **RQ1（泛化收益）：正确的中间执行状态显著提升未见操作组合（特别是全新函数）的泛化，且并非来自额外输出长度或额外算力。**
   - **主划分（`primary`，禁用 `ROT–END / END–ROT`）等样本（20 epochs）**：`Trace` 在 `combination/unseen` 上达到 **`100.00% ± 0.00%`**，分别领先 `Answer`（`65.23% ± 4.11%`）**`+34.77 pp`**、领先 `Filler`（`43.51% ± 0.44%`）**`+56.49 pp`**、领先 `Copy`（`42.17% ± 8.00%`）**`+57.83 pp`**。仅增加相同输出长度（`Filler`）或重复输入（`Copy`）不仅没有提升组合泛化，反而低于直接预测答案的 `Answer`。
   - **等算力控制（720T FLOPs）**：将 `Trace` 截断到与 `Answer` 相同的 20-epoch 解析 FLOP 预算（仅训练 3,695 步 vs `Answer` 7,820 步，墙钟耗时 `94.3s` 甚至短于 `Answer` 的 `108.4s`），`Trace` 在主划分仍达 **`100.00% ± 0.00%`**（`+34.77 pp`）；在复现划分（`secondary`，禁用 `ROT–PAIR / PAIR–ROT`）上达到 **`99.72% ± 0.14%`**，大幅领先 `Answer`（`33.36% ± 7.15%`）**`+66.36 pp`**。
2. **RQ2（错误定位与深度外推边界）：在训练深度内（d3–d4）`Trace` 几乎零误差；但在未见深度（d5–d8）上，`Trace`、`Filler`、`Copy` 全部归零（`0.00%`），而 `Answer` 仍保留 `12.44%–13.77%`（d5 达 `45.7%–49.9%`）。**
   - 诊断证明这**不是**基础操作能力退化：即便抽取 `depth (5–8)` 中的执行状态做深度 1 单操作探针，`Trace` 的准确率仍为 **`100.00%`**。
   - 真正原因是**轨迹输出格式与位置长度外推崩溃**：训练只见过深度 1–4，`Trace` 在深度 5–6 时大多仅输出 **3 个 `<state>` 块后就提前发出 `<answer>`**（沿用深度 4 模板，导致格式有效率跌至 `0%–10.6%`，尽管 d5 已解析步的局部转移有效率仍达 `52.84%`）；到深度 7–8 时，prompt 长度本身超出训练范围，连第一步转移也崩溃。
3. **RQ3（状态使用证据）：因果状态替换与成对修复联合证明，模型确实高度依赖展示的中间状态，但不同随机种子与训练时长会引入少量“原输入重算”差异。**
   - 在 `combination` 上，未修改的 `Sham` 对照延续成功率达 **`99.93%–100.00%`**；单符号状态替换的严格延续成功率（后续每步转移均有效且答案等于被干预后的新答案）三组均值分别为 **`94.33%`**（`primary/sample`）、**`97.66%`**（`primary/compute`）和 **`98.80%`**（`secondary/compute`）。
   - **逐种子发现**：Seed 11 与 Seed 22 在三组实验中几乎表现为纯马尔可夫状态跟随（替换成功率 **`99.30%–100.00%`**，`retained_original` 几乎为 0）；而 Seed 33 始终出现少量保留原答案行为，且训练更长时该倾向增强（`primary/compute` 64 例 → `primary/sample` 169 例，`retained_original` 从 `2.14%` 升至 `5.64%`）。
   - **成对修复（Repair）**：在 `secondary/compute` 的 `combination` 诊断中，3 个种子共出现 7 例可修复的首步错误（`s11`: 2、`s22`: 5、`s33`: 0），将错误中间状态替换为 gold 状态后 **7 / 7（`100.00%`）** 恢复正确最终答案。

---

## 2. 实验设计与软硬件环境

### 2.1 运行环境

| 项目 | 配置详情 |
|---|---|
| 操作系统 | Windows 11 专业版（64 位） |
| CPU / 内存 | AMD Ryzen 9 3900X（12 核 24 线程） / 15.93 GB RAM |
| GPU | NVIDIA GeForce RTX 5060 Ti（16 GB VRAM，Blackwell `sm_120`，驱动 `610.88`，CUDA UMD `13.3`） |
| Python 与环境隔离 | `CPython 3.12.13`（通过 `uv 0.11.25` 独立安装至 `.venv/`） |
| 核心依赖 | `torch==2.11.0+cu128`（CUDA 12.8，原生支持 `sm_120`）、`state-supervision==0.1.0`（可编辑安装）；绘图辅助依赖 `matplotlib==3.11.2`、`numpy==2.5.5` |

### 2.2 任务、模型与 24 组实验矩阵

- **任务与精确签名**（`state_supervision/ops.py`、`state_supervision/data.py`）：
  - 输入 $x \in \{0, \dots, 7\}^8$，程序 $p = (o_1, \dots, o_k)$ 由 6 个保长操作组成：`REV`、`ROT`、`PAIR`、`END`、`INC`、`REP`。
  - 通过精确的“位置排列 + 符号映射”函数签名判定程序等价性（常值符号映射规范化位置排列），严格区分 `seen` 与 `unseen` 函数。
  - 按固定种子 `2026` 生成两套冻结数据：
    - `data/primary`：禁用相邻对 `(ROT, END)`、`(END, ROT)`；
    - `data/secondary`：禁用相邻对 `(ROT, PAIR)`、`(PAIR, ROT)`。
  - 每套数据包含 `50,000` 条训练样本（深度 1–4 各 12,500 条，覆盖全部允许模板）及各 `5,000` 条 `id_val`、`id_test`（d3–d4）、`combination`（d3–d4，恰含 1 次禁用对，按深度/方向/seen-unseen 分 8 层各 625 条；每个方向在 d3/d4 分别有 4/16 个未见函数）和 `depth`（d5–d8 各 1,250 条，仅用训练可见相邻对）。所有集合之间无重复 `(x, p)`。
- **模型结构与条件**（`state_supervision/model.py`、`state_supervision/format.py`）：
  - 6 层 pre-LN decoder-only Transformer：宽度 256、4 头、RoPE、上下文 128、FFN 宽度 1024、GELU、共享输入/输出 embedding、无 dropout、词表 23 token、FP32，共 **4,738,816 参数**。
  - 4 种训练条件：`answer`（仅预测最终答案）、`trace`（预测正确中间状态 + 答案）、`filler`（中间全填 `<filler>`）、`copy`（中间每步重复输入 $x$）。后三者输出长度与分隔符完全一致（最大长度 $9k+1$）。
  - 优化器与损失：`AdamW`（`lr=3e-4`、`weight_decay=0.01`、`batch_size=128`、`grad_clip=1.0`、5% warmup + cosine decay）；prompt 不计 loss；每样本的 `final` 与 `aux` 各自按有效 token 平均后再在 batch 上平均并等权相加。
- **24 组正式实验**（`state_supervision/suite.py`，配对初始化种子 `11, 22, 33`，共用训练样本顺序 `data_seed=2026`）：
  1. `primary` / `sample`（20 epochs）：`answer`、`trace`、`filler`、`copy` × 3 种子 = **12 组**；
  2. `primary` / `compute`（统一预算 = primary Answer 20-epoch 解析 FLOPs `720.19T`）：`answer`、`trace` × 3 种子 = **6 组**；
  3. `secondary` / `compute`（沿用同一 `720.19T` FLOPs 预算）：`answer`、`trace` × 3 种子 = **6 组**。

---

## 3. 完整实验过程与工程优化

### 3.1 实施流程时间线

1. **环境搭建与 GPU 验收**：
   - 使用 `uv` 拉取 `CPython 3.12.13` 建立 `.venv`，通过南京大学镜像安装 `torch==2.11.0+cu128` 并可编辑安装本项目。
   - 在 `NVIDIA GeForce RTX 5060 Ti` 上验证 `sm_120` CUDA 前向/反向/AdamW 更新正常（峰值显存 < 1 GB），原有 **11 项单元测试全部通过**（`1.165s`）。
2. **数据生成与哈希校验**：
   - 13 秒完成 `data/primary` 与 `data/secondary` 的生成与 `--validate-only` 审计。
   - 校验核对：两套数据的 `training_functions`、`function_support` 与 10 个 `.jsonl` 文件的全部样本内容与 `verification/manifests/` 完全一致（仅因 Windows 文本默认写入 `CRLF` `\r\n` 导致原始字节 SHA256 不同；转为 `LF` `\n` 后 10/10 文件 SHA256 逐字节吻合）。
3. **基线性能剖析与无损 GPU 优化**：
   - 对未改动代码在 RTX 5060 Ti（`bs=128`、`FP32`、`deterministic=True`）上做分项剖析，发现单步耗时约 `45.7–48.9 ms`（20 epoch 约 6.4 分钟），瓶颈集中在四处：① `format.py` 的 `collate()` 每步创建 `4×128=512` 个小张量；② `losses()` 中 `if active.any()` 触发 GPU→CPU 同步；③ `model.py` 每层重建 4D `attn_mask`；④ Windows 版 PyTorch 未编译 FlashAttention，小模型（4.74M）eager 模式受 Python/WDDM kernel 启动开销主导。
   - 测试不同 `batch_size`（`128 / 256 / 512`）与精度（`FP32 / TF32 / BF16`）后确认：启用 CUDA Graph 后 `bs=128` 已吃满单卡吞吐（`bs=256/512` 在 `trace` 上吞吐持平或下降），**因此最优 `batch_size` 就是原定的 `128`**，完全无需修改任何超参数。
   - 在不改变 Proposal 协议（默认保持 `FP32 + deterministic + batch_size=128`）的前提下，实施 5 项等价工程优化：
     1. `state_supervision/model.py`：缓存 RoPE `cos/sin`（`persistent=False`，不改变权重字典）；新增 `right_padded=True` 路径走 `is_causal=True`（与原 4D 掩码数学等价：`max_logit_diff = 7.15e-7`，`max_grad_diff = 8.20e-8`）。
     2. `state_supervision/format.py`：重构 `collate()` 减少张量分配；新增 `pack_examples()` 一次性预打包数据到 GPU；`losses()` 改写为无分支等价表达式，消除同步并兼容 CUDA Graph。
     3. `state_supervision/train.py`：CUDA 自动启用 `AdamW(fused=True, capturable=True)`、GPU 预打包与整批 `CUDA Graph`（每 epoch 尾批走 eager），并在保存/恢复时清理张量 `lr` 且原地恢复参数与优化器缓冲区；修复了 Windows PyTorch 2.11 上未先 `torch.cuda.set_device(device)` 时 `reset_peak_memory_stats` 报错的问题；补充 `--precision {fp32,tf32,bf16}`、`--no-deterministic`、`--no-cuda-graph` 开关并在 `identity` 中记录。
     4. `state_supervision/suite.py` & `state_supervision/report.py`：支持 `--eval-batch-size 256`（推理实测提速 `1.57×`，且 greedy decoding 数学完全等价）；在 `report.py` 的 `cohort_fields` 中加入 `precision` 与 `deterministic` 防止不同精度混算。
   - **严格数值与恢复回归**：11/11 单元测试通过；60 步真实 `trace` 训练验证 **Eager vs. CUDA Graph 最大参数差 `0.000e+00`**，**连续训练 vs. 断点恢复最大参数差 `0.000e+00`**。

![Figure 6: GPU Training Speedup](../figures/fig6_perf_optimization.png)

4. **正式实验执行与诊断批处理 Bug 修复**：
   - 启动 `suite --execute`（默认 `FP32` + 确定性、`--eval-batch-size 256`、`--diagnostic-limit 1000`、`--hours 30`）。
   - 运行至第 2 组 `primary-sample-trace-s11/diagnostics-2`（`depth` 集）时捕获原代码 `state_supervision/evaluate.py` 中 `generate_tasks()` 的批处理越界 bug：混合深度 8 的长前缀短输出（`prefix=83, limit=10`）与短前缀长输出（`prefix=29, limit=64`）导致 `max_prefix + max_limit - 1 = 146 > 128` 触发越界（`bs=128` 同样触发）。
   - 将 `generate_tasks()` 修复为按 `(len(prefix), limit)` 排序并动态遵守 `<= model.config.context` 分批（输出顺序 100% 保持原样，且不影响 `source_sha256`），随即通过 `--resume` 从 `diagnostics-2` 无缝续跑完剩余全部阶段并自动执行 `report`。
   - **全流程总墙钟耗时**：首轮 `8m 05s` + 续跑 `1h 16m 33s` = **约 `1 小时 25 分钟`**（Proposal 原 26 小时计划的 ~5.5%）。

### 3.2 算力与资源记账（3 种子均值）

| 划分 / 模式 / 条件 | 实际更新数 | 呈现样本数 | 真实 Token 数 | 解析 FLOPs | 训练耗时 | 峰值显存 |
|---|---:|---:|---:|---:|---:|---:|
| `primary / sample / answer` | 7,820 | 1,000,000 | 23,500,000 | 720.19 T | `108.1 s` | `483.5 MB` |
| `primary / sample / trace` | 7,820 | 1,000,000 | 37,000,000 | 1,523.88 T | `199.5 s` | `916.7 MB` |
| `primary / sample / filler` | 7,820 | 1,000,000 | 37,000,000 | 1,523.88 T | `199.7 s` | `916.7 MB` |
| `primary / sample / copy` | 7,820 | 1,000,000 | 37,000,000 | 1,523.88 T | `199.5 s` | `916.7 MB` |
| `primary / compute / answer` | 7,820 | 1,000,000 | 23,500,000 | 720.19 T | `108.4 s` | `483.5 MB` |
| `primary / compute / trace` | 3,695 | 472,528 | 17,485,966 | 720.07 T | **`94.3 s`** | `916.7 MB` |
| `secondary / compute / answer` | 7,820 | 1,000,000 | 23,500,000 | 720.19 T | `108.5 s` | `483.5 MB` |
| `secondary / compute / trace` | 3,695 | 472,528 | 17,482,076 | 720.07 T | **`94.3 s`** | `916.7 MB` |

---

## 4. 详细实验结果与分析

### 4.1 主泛化结果：等样本与等算力对比

![Figure 1: Compositional Generalization](../figures/fig1_main_generalization.png)

**表 1：3 种子最终答案严格准确率（均值 ± 样本标准差）与函数级 95% Bootstrap 描述区间**

| 划分 / 模式 | 条件 | `id_test` | `comb seen` | **`comb unseen`（主指标）** | `unseen` 函数级 95% CI（s11 / s22 / s33） | `depth (5–8)` |
|---|---|---:|---:|---:|---|---:|
| `primary / sample` | `answer` | `99.21% ± 0.13%` | `89.96% ± 2.74%` | **`65.23% ± 4.11%`** | `[52.3,73.0]` / `[49.3,73.8]` / `[56.7,80.5]%` | `12.44% ± 0.87%` |
| `primary / sample` | `filler` | `98.38% ± 0.43%` | `80.96% ± 5.14%` | **`43.51% ± 0.44%`** | `[33.3,52.6]` / `[32.5,55.1]` / `[31.2,54.0]%` | `0.00% ± 0.00%` |
| `primary / sample` | `copy` | `99.01% ± 0.15%` | `83.04% ± 3.27%` | **`42.17% ± 8.00%`** | `[28.1,42.4]` / `[34.6,65.1]` / `[26.5,53.2]%` | `0.00% ± 0.00%` |
| `primary / sample` | **`trace`** | **`100.00% ± 0.00%`** | **`100.00% ± 0.00%`** | **`100.00% ± 0.00%`** | `[100.0,100.0]` × 3 | `0.00% ± 0.00%` |
| `primary / compute` | `answer` | `99.21% ± 0.13%` | `89.96% ± 2.74%` | **`65.23% ± 4.11%`** | `[52.3,73.0]` / `[49.3,73.8]` / `[56.7,80.5]%` | `12.44% ± 0.87%` |
| `primary / compute` | **`trace`** | **`99.99% ± 0.02%`** | **`100.00% ± 0.00%`** | **`100.00% ± 0.00%`** | `[100.0,100.0]` × 3 | `0.00% ± 0.00%` |
| `secondary / compute` | `answer` | `99.43% ± 0.08%` | `75.81% ± 2.72%` | **`33.36% ± 7.15%`** | `[16.3,45.5]` / `[13.5,40.4]` / `[26.2,54.5]%` | `13.77% ± 1.69%` |
| `secondary / compute` | **`trace`** | **`99.99% ± 0.01%`** | **`99.63% ± 0.27%`** | **`99.72% ± 0.14%`** | `[99.4,99.9]` / `[99.3,99.9]` / `[99.7,100.0]%` | `0.00% ± 0.00%` |

*(注：`primary` 组合测试含 35 个唯一未见函数签名，`secondary` 含 31 个；函数支持数有限，bootstrap 区间按设计仅作描述性参考。`combination` 上所有条件的格式有效率均达到 `99.99%–100.00%`，`Trace` 的完整轨迹准确率在 `primary` 上为 `100.00%`，在 `secondary/compute` 上为 `99.67%`。)*

**表 2：成对差值汇总（`Trace − Control`，百分点 pp）**

| 划分 / 模式 | 对比项 | `comb unseen` 均值 ± SD | `comb unseen` 逐种子（11 / 22 / 33） | `comb seen` 均值 | `id_test` 均值 | `depth` 均值 |
|---|---|---:|---|---:|---:|---:|
| `primary / sample` | `trace − answer` | **`+34.77 ± 4.11`** | `+36.92 / +37.36 / +30.04` | `+10.04` | `+0.79` | `-12.44` |
| `primary / sample` | `trace − filler` | **`+56.49 ± 0.44`** | `+56.92 / +56.04 / +56.52` | `+19.04` | `+1.62` | `+0.00` |
| `primary / sample` | `trace − copy` | **`+57.83 ± 8.00`** | `+64.40 / +48.92 / +60.16` | `+16.96` | `+0.99` | `+0.00` |
| `primary / compute` | `trace − answer` | **`+34.77 ± 4.11`** | `+36.92 / +37.36 / +30.04` | `+10.04` | `+0.77` | `-12.44` |
| `secondary / compute` | `trace − answer` | **`+66.36 ± 7.02`** | `+67.60 / +72.68 / +58.80` | `+23.81` | `+0.57` | `-13.77` |

**核心解读**：
- 所有 4 种条件在分布内 `id_test` 上都学得极好（`98.4%–100.0%`），排除了“基线欠拟合”的干扰。
- `Filler` 和 `Copy` 拥有与 `Trace` 完全一致的输出步数、分隔符与训练 FLOPs，但 `comb unseen` 分别只有 `43.51%` 和 `42.17%`，甚至显著低于 `Answer`（`65.23%`），说明**单纯增加解码计算步或结构化无关辅助任务无法诱导可组合表征，甚至因分散容量或引入更长序列模式记忆而削弱组合泛化**。
- 在严格匹配 `720T` FLOPs 预算下，`Trace` 只用了不到一半的更新步数和样本呈现数（`472.5k` vs `1,000k`），却在两套完全不同的禁用操作对上分别实现 **`+34.77 pp`** 与 **`+66.36 pp`** 的碾压式提升。

---

### 4.2 按程序深度（d3 vs d4）与禁用对方向分层

![Figure 2: Combination Strata](../figures/fig2_combination_strata.png)

**表 3：未见函数（`unseen`）在各深度与禁用对方向上的 3 种子准确率**

| 划分 / 模式 | 条件 | d3 方向 A（4 函数） | d3 方向 B（4 函数） | d4 方向 A（16 函数） | d4 方向 B（16 函数） |
|---|---|---:|---:|---:|---:|
| `primary / sample` | `answer` | `END–ROT`: `80.16% ± 15.07%` | `ROT–END`: `83.73% ± 8.50%` | `END–ROT`: `45.65% ± 12.13%` | `ROT–END`: `51.36% ± 2.10%` |
| `primary / sample` | `filler` | `END–ROT`: `53.81% ± 6.82%` | `ROT–END`: `58.67% ± 1.28%` | `END–ROT`: `30.40% ± 1.54%` | `ROT–END`: `31.15% ± 5.08%` |
| `primary / sample` | `copy` | `END–ROT`: `51.84% ± 9.01%` | `ROT–END`: `62.77% ± 25.08%` | `END–ROT`: `31.47% ± 2.41%` | `ROT–END`: `22.61% ± 5.53%` |
| `primary / sample` | **`trace`** | `END–ROT`: **`100.00% ± 0.00%`** | `ROT–END`: **`100.00% ± 0.00%`** | `END–ROT`: **`100.00% ± 0.00%`** | `ROT–END`: **`100.00% ± 0.00%`** |
| `primary / compute` | **`trace`** | `END–ROT`: **`100.00% ± 0.00%`** | `ROT–END`: **`100.00% ± 0.00%`** | `END–ROT`: **`100.00% ± 0.00%`** | `ROT–END`: **`100.00% ± 0.00%`** |
| `secondary / compute` | `answer` | `PAIR–ROT`: `58.56% ± 9.50%` | `ROT–PAIR`: `44.21% ± 11.04%` | `PAIR–ROT`: `18.93% ± 6.89%` | `ROT–PAIR`: `11.73% ± 7.76%` |
| `secondary / compute` | **`trace`** | `PAIR–ROT`: **`100.00% ± 0.00%`** | `ROT–PAIR`: **`99.73% ± 0.18%`** | `PAIR–ROT`: **`99.52% ± 0.55%`** | `ROT–PAIR`: **`99.63% ± 0.37%`** |

- 所有基线从深度 3 到深度 4 均出现断崖式下跌（例如 `secondary/answer` 从 `58.6%/44.2%` 暴跌至 `18.9%/11.7%`）；而 `Trace` 在所有 8 个未见分层中几乎无衰减（`99.52%–100.00%`）。

---

### 4.3 训练与验证收敛动态

![Figure 3: Validation Loss Dynamics](../figures/fig3_training_dynamics.png)

- 在 **epoch（样本）轴**上（图 3a），`Trace` 的 ID 验证最终答案损失在第 3 个 epoch 就低于 `5e-3`，第 10 个 epoch 降至 `< 5e-5`，最终稳定在 `~1.8e-5`（比 `Answer` / `Copy` / `Filler` 低约 **2 个数量级**）。
- 在 **FLOPs（算力）轴**上（图 3b），`Trace` 在两套划分上均以更低的累计 FLOPs 快速压低验证损失，到 `450T` FLOPs 时即比 `Answer` 满预算（`720T`）低约 1 个数量级，表明中间状态监督把多步复合映射分解成可复用的单步状态转移，极大降低了优化难度。

---

### 4.4 深度外推（d5–d8）失败机制诊断

![Figure 4: Depth Extrapolation Diagnosis](../figures/fig4_depth_extrapolation.png)

**表 4：深度 5–8 逐层准确率、格式有效率与 Trace 局部转移有效率（3 种子均值）**

| 条件 | 指标 | Depth 5 | Depth 6 | Depth 7 | Depth 8 |
|---|---|---:|---:|---:|---:|
| `primary/sample/answer` | 精确准确率 / 格式有效率 | `45.68%` / `97.95%` | `3.92%` / `92.35%` | `0.16%` / `79.31%` | `0.00%` / `70.27%` |
| `secondary/compute/answer` | 精确准确率 / 格式有效率 | `49.87%` / `98.27%` | `5.07%` / `90.85%` | `0.16%` / `85.12%` | `0.00%` / `63.87%` |
| `primary/sample/trace` | 格式有效率 / 全部期望步有效率 / 已解析步有效率 | `10.59%` / `33.17%` / **`52.84%`** | `0.00%` / `14.39%` / **`40.75%`** | `0.00%` / `0.31%` / `13.09%` | `0.00%` / `0.02%` / `2.78%` |
| `primary/compute/trace` | 格式有效率 / 全部期望步有效率 / 已解析步有效率 | `0.00%` / `26.97%` / `46.05%` | `0.00%` / `6.46%` / `22.75%` | `0.00%` / `1.23%` / `8.02%` | `0.00%` / `0.52%` / `3.23%` |

- **关键诊断拆解**：
  1. 在 `depth` 集抽样状态下，所有 9 个 Trace 模型的**单操作探针均为 `100.00%`**，说明单个操作语义完全没有退化。
  2. 检查 `primary-sample-trace-s11` 的原始生成样本（`runs/formal/primary-sample-trace-s11/evaluation/depth.jsonl`）发现：面对深度 5/6 程序，模型在生成 **3 个 `<state>` 块后便提前输出 `<answer>`**（总长 37 token，完全锁死在训练见过的最大深度 4 模板），因此 `d5` 的可解析转移占比恰为 `3750 / 6250 = 60%`，且这些已解析步在 s11 上仍有 `71.65%` 的局部转移有效率（3 种子均值 `52.84%`）。
  3. 面对深度 7–8，prompt 长度（19–20 token）超出训练期最大 prompt 长度（16 token），RoPE 相对位置与步数索引越界，连第一步（`first_deviation = 1` 占 4,808 / 5,000）也崩溃。
  4. `Answer` 只需始终输出固定 10-token 格式（`<answer> 8 digits <eos>`），因此在深度 5 仍有 `98%` 格式有效率和 `45.7%–49.9%` 的准确率。这清晰界定了**“同深度下的新组合泛化”**与**“跨长度/步数外推”**是两种截然不同的机制。

---

### 4.5 因果状态干预、Sham 与成对修复诊断

![Figure 5: Causal State Interventions](../figures/fig5_state_interventions.png)

**表 5：Trace 模型在 `combination` 诊断集上的探针与因果干预结果（每种子抽样 1,000 条）**

| 划分 / 模式 | 种子 | 单操作 / Gold / Gen 探针 | 有效替换数 | **状态替换成功率** | Sham 对照 | `alternate` | `retained_original` | `other_or_invalid` | 成对修复（Repair） |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `primary / sample` | s11 | `100.0 / 100.0 / 100.0%` | 999 | **`100.00%`** | `100.00%` | 999 | 0 | 0 | 0 可修错误 |
| `primary / sample` | s22 | `100.0 / 100.0 / 100.0%` | 999 | **`100.00%`** | `100.00%` | 999 | 0 | 0 | 0 可修错误 |
| `primary / sample` | s33 | `100.0 / 100.0 / 100.0%` | 999 | **`82.98%`** | `100.00%` | 829 | **169** | 1 | 0 可修错误 |
| `primary / compute` | s11 | `100.0 / 100.0 / 100.0%` | 999 | **`99.80%`** | `100.00%` | 997 | 0 | 2 | 0 可修错误 |
| `primary / compute` | s22 | `100.0 / 100.0 / 100.0%` | 999 | **`100.00%`** | `100.00%` | 999 | 0 | 0 | 0 可修错误 |
| `primary / compute` | s33 | `100.0 / 100.0 / 100.0%` | 999 | **`93.19%`** | `100.00%` | 931 | **64** | 4 | 0 可修错误 |
| `secondary / compute` | s11 | `100.0 / 100.0 / 100.0%` | 996 | **`99.30%`** | `99.90%` | 989 | 1 | 6 | `2/2 (100%)` |
| `secondary / compute` | s22 | `100.0 / 99.9 / 99.9%` | 996 | **`99.80%`** | `99.90%` | 994 | 0 | 2 | `5/5 (100%)` |
| `secondary / compute` | s33 | `100.0 / 100.0 / 100.0%` | 996 | **`97.29%`** | `100.00%` | 969 | **25** | 2 | 0 可修错误 |

- **联合证据结论**：
  1. **强因果状态使用**：9 个模型在约 9,000 次有效干预中，超过 **`94.3%–98.8%`** 严格沿着被篡改的新中间状态 $\tilde{s}_t$ 完成了后续每一步有效转移并输出新答案 $\tilde{y}$，无效/乱码输出（`other_or_invalid`）占比不足 `0.4%`；与此同时，`secondary/compute` 仅有的 7 例自然生成错误在成对修复后 **7 / 7 全部恢复**（`unedited = 0% → repaired = 100%`），直接验证了中间状态对最终输出的因果决定作用。
  2. **训练时长与初始化种子引发的“部分重算/纠错”效应**：`id_test` 上同样复现了这一模式（`primary/sample` s11/s22 均为 `100.00%`，s33 为 `88.41%`、`retained_original=112`）。可见在原始输入 $x$ 始终处于上下文窗口内时，个别初始化（Seed 33）在训练更久后会部分学会对照原输入 $x$ 或早期状态纠正被编辑的状态；这也印证了 Proposal 中必须联合解读 `substitution`、`sham` 与 `repair` 的方法论必要性。

---

### 4.6 完整 24 组逐种子实验明细

| 编号 | 运行目录（`runs/formal/` 下） | 训练耗时 | `id_test` | `comb seen` | `comb unseen` | `depth` | 状态 |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | `primary-sample-answer-s11` | `107.6s` | `99.36%` | `91.72%` | `63.08%` | `13.32%` | `complete` |
| 2 | `primary-sample-answer-s22` | `108.3s` | `99.10%` | `86.80%` | `62.64%` | `12.42%` | `complete` |
| 3 | `primary-sample-answer-s33` | `108.4s` | `99.18%` | `91.36%` | `69.96%` | `11.58%` | `complete` |
| 4 | `primary-sample-filler-s11` | `199.2s` | `98.66%` | `84.60%` | `43.08%` | `0.00%` | `complete` |
| 5 | `primary-sample-filler-s22` | `199.8s` | `97.88%` | `75.08%` | `43.96%` | `0.00%` | `complete` |
| 6 | `primary-sample-filler-s33` | `200.0s` | `98.60%` | `83.20%` | `43.48%` | `0.00%` | `complete` |
| 7 | `primary-sample-copy-s11` | `199.3s` | `98.94%` | `79.92%` | `35.60%` | `0.00%` | `complete` |
| 8 | `primary-sample-copy-s22` | `199.6s` | `99.18%` | `86.44%` | `51.08%` | `0.00%` | `complete` |
| 9 | `primary-sample-copy-s33` | `199.5s` | `98.90%` | `82.76%` | `39.84%` | `0.00%` | `complete` |
| 10 | `primary-sample-trace-s11` | `199.0s` | `100.00%` | `100.00%` | `100.00%` | `0.00%` | `complete` |
| 11 | `primary-sample-trace-s22` | `199.7s` | `100.00%` | `100.00%` | `100.00%` | `0.00%` | `complete` |
| 12 | `primary-sample-trace-s33` | `199.7s` | `100.00%` | `100.00%` | `100.00%` | `0.00%` | `complete` |
| 13 | `primary-compute-answer-s11` | `108.2s` | `99.36%` | `91.72%` | `63.08%` | `13.32%` | `complete` |
| 14 | `primary-compute-answer-s22` | `108.9s` | `99.10%` | `86.80%` | `62.64%` | `12.42%` | `complete` |
| 15 | `primary-compute-answer-s33` | `108.1s` | `99.18%` | `91.36%` | `69.96%` | `11.58%` | `complete` |
| 16 | `primary-compute-trace-s11` | `94.3s` | `100.00%` | `100.00%` | `100.00%` | `0.00%` | `complete` |
| 17 | `primary-compute-trace-s22` | `94.4s` | `100.00%` | `100.00%` | `100.00%` | `0.00%` | `complete` |
| 18 | `primary-compute-trace-s33` | `94.2s` | `99.96%` | `100.00%` | `100.00%` | `0.00%` | `complete` |
| 19 | `secondary-compute-answer-s11` | `108.3s` | `99.52%` | `78.32%` | `32.04%` | `14.24%` | `complete` |
| 20 | `secondary-compute-answer-s22` | `108.4s` | `99.40%` | `72.92%` | `26.96%` | `15.18%` | `complete` |
| 21 | `secondary-compute-answer-s33` | `108.7s` | `99.36%` | `76.20%` | `41.08%` | `11.90%` | `complete` |
| 22 | `secondary-compute-trace-s11` | `94.3s` | `100.00%` | `99.32%` | `99.64%` | `0.00%` | `complete` |
| 23 | `secondary-compute-trace-s22` | `94.2s` | `99.98%` | `99.80%` | `99.64%` | `0.00%` | `complete` |
| 24 | `secondary-compute-trace-s33` | `94.4s` | `99.98%` | `99.76%` | `99.88%` | `0.00%` | `complete` |

---

## 5. 解释边界与方法论备注

撰写最终论文时须明确保留以下实施边界（与 `PROJECT.md` 保持一致）：

1. **模板抽样策略**：组合测试各层内函数配额严格均衡，函数内部选模板采用贪心操作频次平衡策略，写入 `manifest.json`，不应表述为函数内独立均匀抽样。
2. **探针格式差异**：单操作探针将采样状态转为深度 1 任务（使用 `<answer> ... <eos>` 格式），而上下文探针保留原步骤格式（`<state>` 或 `<answer>`）。
3. **FLOPs 记账口径**：`720.19T` / `1,523.88T` 为统一稠密解析估计（包含 padding 与词表输出，反向按正向 2 倍计，不含 norm/softmax/激活/优化器），并非硬件性能计数器实测；实际墙钟耗时与峰值显存已在 `run.json` 另行记录。
4. **函数级 Bootstrap 性质**：主划分与复现划分的未见函数支持数分别为 35 和 31（每方向 d3 仅 4 个、d4 仅 16 个），95% bootstrap 区间仅作描述性展示。
5. **干预分布偏移**：单符号替换后的前缀可能偏离自然执行分布，且原输入 $x$ 与早期状态仍在上下文可见；因此 Seed 33 的 `retained_original` 需解释为“重算或纠错倾向”，并结合 `sham` 与 `repair` 联合论证。

---

## 6. 结论相关支撑文件索引（相对路径）

以下相对路径均以项目根目录 `state-supervision-main/` 为基准：

### 6.1 汇总结果与本报告图表
- 本报告：`results/EXPERIMENT_REPORT.md`
- 逐运行、逐分组汇总表（624 组）：`results/runs.csv`
- 三种子均值/标准差与成对差值汇总：`results/summary.json`
- 图表 1（主泛化与等算力对比）：`results/figures/fig1_main_generalization.png`
- 图表 2（未见函数按深度与方向分层）：`results/figures/fig2_combination_strata.png`
- 图表 3（训练验证损失收敛曲线）：`results/figures/fig3_training_dynamics.png`
- 图表 4（深度 5–8 外推失败与局部有效率诊断）：`results/figures/fig4_depth_extrapolation.png`
- 图表 5（逐种子状态替换、Sham 与干预结果分类）：`results/figures/fig5_state_interventions.png`
- 图表 6（RTX 5060 Ti 工程加速对比）：`results/figures/fig6_perf_optimization.png`

### 6.2 正式实验计划、会话与单次运行产物
- 24 组运行命令清单：`runs/formal/plan.json`
- 执行完成状态与持久化 deadline 记录（75/75 阶段完成）：`runs/formal/session.json`
- 每次子进程完整日志：`runs/formal/logs/<run_name>-<stage>.log`
- 各组训练身份、资源消耗、验证损失与完成状态：`runs/formal/<run_name>/run.json`
- 各组每步/每 epoch 训练与验证损失曲线：`runs/formal/<run_name>/train.jsonl`
- 各组模型最终权重与优化器状态：`runs/formal/<run_name>/final.pt`
- 各组 5,000 条无限制评估统计（含 `function_bootstrap`、`first_deviation`、`local_validity`）：`runs/formal/<run_name>/evaluation/summary.json`
- 各组逐样本生成明细：`runs/formal/<run_name>/evaluation/{id_test,combination,depth}.jsonl`
- 9 个 Trace 模型的探针、状态替换、Sham 与 Repair 诊断汇总与明细：
  - `runs/formal/primary-sample-trace-s{11,22,33}/diagnostics/{id_test,combination,depth}/{summary,details}.json`
  - `runs/formal/primary-compute-trace-s{11,22,33}/diagnostics/{id_test,combination,depth}/{summary,details}.json`
  - `runs/formal/secondary-compute-trace-s{11,22,33}/diagnostics/{id_test,combination,depth}/{summary,details}.json`

### 6.3 冻结数据与核心代码
- 主划分数据、哈希清单与频次审计：`data/primary/manifest.json`、`data/primary/audit.json`、`data/primary/{train,id_val,id_test,combination,depth}.jsonl`
- 复现划分数据、哈希清单与频次审计：`data/secondary/manifest.json`、`data/secondary/audit.json`、`data/secondary/{train,id_val,id_test,combination,depth}.jsonl`
- 原始参考清单与交付功能验证记录：`verification/manifests/{primary,secondary}/{manifest,audit}.json`、`verification/tests.log`
- 核心源码（含本次 GPU 优化与 `generate_tasks` 修复）：
  - `state_supervision/ops.py`、`state_supervision/data.py`、`state_supervision/format.py`、`state_supervision/model.py`、`state_supervision/train.py`、`state_supervision/evaluate.py`、`state_supervision/diagnostics.py`、`state_supervision/suite.py`、`state_supervision/report.py`
  - 单元测试：`tests/test_experiment.py`
