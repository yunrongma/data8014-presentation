# 组会汇报与可迁移项目资料索引（`group_meeting_presentation/`）

本目录及对应迁移压缩包 `group_meeting_presentation.zip` 打包了 **DATA 8014 (Fall 2026) Group 12（方向 4.6b）** 最终组会发言 PPT（13 页）及全部引用资料、完整实验报告、课题通俗解读、10 张 300 DPI 高清图表、24 组基础实验与 2 套补充机制/迁移实验的完整汇总产物、冻结数据审计清单，以及**可直接安装运行的完整项目代码库（`code/`，含全部 18 个模块与 18 项已通过单元测试）**，支持直接分发、归档与跨机器迁移复现。

> 所有路径均为相对于本目录 `group_meeting_presentation/` 的相对路径。

---

## 0. 快速入口与文档总览

- **`README.md`**：迁移包总说明、目录树与 **Linux GPU 服务器完整运行指南**（上传、建环境、跑测试、生数据、后台启动 24 组及补充实验、断点续跑与排障）
- **`INDEX.md`**：本文件，逐页对应 PPT 内容与全部归档文件索引

---

## 1. 组会演示文稿（主文件）

- **`DATA8014_Group_Meeting_13slides.pptx`**（最终采用版，13 页、16:9，页脚引用路径全部统一至本目录相对路径并 100% 校验存在；已打包进 `group_meeting_presentation.zip`）
  - Slide 1：封面与四项 “When” 核心发现预览
  - Slide 2：研究背景与三个核心问题解耦（RQ1 / RQ2 / RQ3）
  - Slide 3：实验设计（一）：6 种保长操作、贯穿样例 `52440002`、精确函数签名与两套冻结划分
  - Slide 4：实验设计（二）：4.74M 模型、四种等长受控条件与防深度偏置损失
  - Slide 5：实验流程、RTX 5060 Ti 无损优化（`0.000e+00` 等价）与 24 组算力/耗时全量记账（`fig6`）
  - Slide 6：RQ1（一）内容与算力条件：主划分四条件对比 + 720T 等算力跨划分复现（`fig1`）
  - Slide 7：RQ1（二）分层稳健性与收敛分析：d3→d4 分层衰减与验证损失轨迹（`fig2`、`fig3`）
  - Slide 8：RQ1（三）位置条件（补充实验 1）：4×3 单步切分热力图与“位置 > 数量”机制（`fig7`）
  - Slide 9：RQ1（四）推理时机条件（补充实验 2）：双任务迁移与同权重测试期显式外化（`fig8`）
  - Slide 10：RQ2（一）深度外推边界：d5–d8 归零与三层探针对照（`fig4`）
  - Slide 11：RQ2（二）长程序错误剖析：真实 5 步样本 `e46f4d36` 与 91.23% 首步偏离统计
  - Slide 12：RQ3 因果状态使用：状态替换、成对修复、Seed 33 分化与注意力遮蔽（`fig5`、`fig9`）
  - Slide 13：研究结论（含“新组合拆解为两个已见子组合”猜想及后续验证说明）、实验局限与后续计划

---

## 2. 引用文档与解读材料（`docs/`）

| 相对路径 | 说明 |
|---|---|
| `docs/ProjectGuidelines(1).pdf` | DATA 8014 课程项目指南（含方向 4.6b 命题与交付规范） |
| `docs/DATA_8014__Project_BiddingFall_2026.pdf` | Group 12 原始 Project Proposal（Yunrong Ma & Haoqi Hu） |
| `docs/EXPERIMENT_REPORT.md` | 24 组正式实验完整过程、表格、结论与 6 张内嵌图表报告（已适配 `../figures/` 相对路径） |
| `docs/TOPIC_EXPLANATION.md` | 课题通俗解读、方案直觉拆解与组会 1 分钟开场白及高频 Q&A 备答 |
| `docs/README.md` | 代码库安装、数据生成、训练、评估与诊断使用说明 |
| `docs/PROJECT.md` | 项目实现细节、功能验证记录与方法论解释边界 |
| `docs/STATUS.md` | 项目交付状态说明 |
| `docs/MECHANISMS.md` | 机制补充实验（单步切分位置与注意力遮蔽）设计、命令与结果说明 |
| `docs/TRANSFER.md` | 双任务迁移补充实验（同权重测试期外化）设计、命令与结果说明 |

---

## 3. 全部 10 张高清图表（`figures/`，均为 300 DPI PNG）

| 相对路径 | 对应 PPT 页面与说明 |
|---|---|
| `figures/fig0_design_overview.png` | 参考示意图：任务定义、四种受控条件与 24 组实验矩阵总览 |
| `figures/fig1_main_generalization.png` | Slide 6：主划分四条件与两套划分等算力（720T FLOPs）主泛化对比 |
| `figures/fig2_combination_strata.png` | Slide 7：`combination/unseen` 按深度（d3 vs d4）与禁用对方向分层 |
| `figures/fig3_training_dynamics.png` | Slide 7：ID 验证最终答案损失收敛曲线（Epoch 轴 & 累计 FLOPs 轴） |
| `figures/fig4_depth_extrapolation.png` | Slide 10：深度 5–8 外推失败与局部转移有效率 / 单操作探针拆解 |
| `figures/fig5_state_interventions.png` | Slide 12：逐种子状态替换 vs Sham 对比与干预答案分类统计（含 Seed 33 分化） |
| `figures/fig6_perf_optimization.png` | Slide 5：RTX 5060 Ti 工程优化加速对比（基线 vs 无损 FP32 CUDA Graph vs TF32/BF16） |
| `figures/fig7_placement_heatmap.png` | Slide 8（补充实验 1）：4×3 单步切分位置热力图与“位置 > 数量”对比 |
| `figures/fig8_dualtask_transfer.png` | Slide 9（补充实验 2）：双任务迁移（20 轮 & 720T 等算力同权重模式切换） |
| `figures/fig9_attention_masking.png` | Slide 12（补充实验 3）：5 种注意力遮蔽条件准确率与等 8 位遮蔽千倍反差 |

---

## 4. 正式实验数据、诊断摘要与审计清单（`data_and_results/`）

| 相对路径 | 说明 |
|---|---|
| `data_and_results/runs.csv` | 624 个结果组完整评估汇总表 |
| `data_and_results/summary.json` | 3 种子均值、标准差与 `Trace − Control` 成对差值汇总 |
| `data_and_results/all_24_runs_summary.json` | 全部 24 次独立运行的资源消耗、验证损失、4 集合准确率与 95% Bootstrap 区间摘要 |
| `data_and_results/diagnostics_27_summary.json` | 9 个 Trace 模型 × 3 测试集（共 27 份）探针、状态替换、Sham 与 Repair 诊断汇总 |
| `data_and_results/plan.json` | 24 组正式实验命令清单 |
| `data_and_results/session.json` | 75 / 75 阶段全部完成的状态与持久化 deadline 记录 |
| `data_and_results/primary_manifest.json` | 主划分（`ROT–END / END–ROT`）冻结数据清单、函数支持数与 SHA256 |
| `data_and_results/primary_audit.json` | 主划分各集合深度、操作与相邻对频次审计 |
| `data_and_results/secondary_manifest.json` | 复现划分（`ROT–PAIR / PAIR–ROT`）冻结数据清单、函数支持数与 SHA256 |
| `data_and_results/secondary_audit.json` | 复现划分各集合深度、操作与相邻对频次审计 |
| `data_and_results/tests.log` | 基础单元测试通过的原始验证日志 |
| `data_and_results/case_studies.json` | 案例样本 `9e5780ec`（组合测试）与 `e46f4d36`（深度测试与 s11 评估轨迹）原始记录 |
| `data_and_results/mechanisms/` | 机制补充实验完整产物（`REPORT.md`、`alignment.csv`、`masks.csv`、`means.csv`、`paired.csv`、`runs.csv`、`summary.json`、`tests.log`） |
| `data_and_results/transfer/` | 双任务迁移补充实验完整产物（`REPORT.md`、`contrasts.csv`、`means.csv`、`paired.csv`、`runs.csv`、`summary.json`、`tests.log`） |

---

## 5. 完整可运行代码库（`code/`）与源码快照（`code_snapshot/`）

### 5.1 完整可运行项目（`code/`）

`code/` 包含完整可独立安装与复现的 `state-supervision` 代码仓库（覆盖 24 组基础实验、机制补充实验与双任务迁移实验，以及全部无损 FP32 GPU/CUDA Graph 优化与诊断批处理修复）：

- 根配置与脚本：`code/pyproject.toml`、`code/setup.sh`、`code/run.sh`、`code/.gitignore`
- 工程文档：`code/README.md`、`code/PROJECT.md`、`code/STATUS.md`、`code/MECHANISMS.md`、`code/TRANSFER.md`
- 全部 18 个核心源码模块（`code/state_supervision/`）：
  - 基础实验：`__init__.py`、`ops.py`、`data.py`、`format.py`、`model.py`、`train.py`、`evaluate.py`、`diagnostics.py`、`suite.py`、`report.py`、`smoke.py`
  - 机制补充实验：`masking.py`、`step_aux.py`、`mechanism_suite.py`、`mechanism_report.py`
  - 双任务迁移实验：`transfer.py`、`transfer_suite.py`、`transfer_report.py`
- 全部 3 套测试套件（`code/tests/`，已在独立路径下实测 **18/18 全部通过**）：
  - `test_experiment.py`（11 项）、`test_mechanisms.py`（4 项）、`test_transfer.py`（3 项）
- 基线验证清单：`code/verification/`（含 `manifests/`、`integration-report/`、`full-model-smoke.json`）

#### 新机器快速迁移复现步骤

```bash
cd code

# 1. 创建环境并安装依赖（按目标机器 CUDA 版本安装 PyTorch 后以可编辑模式安装本项目）
pip install -e .

# 2. 运行全部 18 项单元测试校验环境与代码完整性
python -m unittest discover -s tests -v

# 3. 按固定随机种子 2026 确定性重新生成冻结数据集（仅需 Python 标准库，约 13 秒）
python -m state_supervision.data --output data/primary --split primary --seed 2026
python -m state_supervision.data --output data/secondary --split secondary --seed 2026
```

> **关于压缩包未包含的大体积目录**：为控制迁移包体积（约 5.2 MB），`group_meeting_presentation.zip` 未打包本地虚拟环境 `.venv/`、可确定性快速重建的原始数据集 `data/`、以及数 GB 的模型权重 `runs/`；所有评估指标、诊断结果与审计清单均已完整保存在 `data_and_results/` 中。

### 5.2 PPT 页脚源码快照（`code_snapshot/`）

同步保留 `code/state_supervision/` 下的全部 18 个最新 `.py` 模块副本，确保 `DATA8014_Group_Meeting_13slides.pptx` 页脚中指向 `code_snapshot/*.py` 的引用路径 100% 有效且与 `code/` 一致。
