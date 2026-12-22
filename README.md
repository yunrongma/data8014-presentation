# DATA 8014 Group 12 — 中间执行状态监督与组合泛化迁移包

本迁移包汇总了 **DATA 8014 (Fall 2026) Group 12（方向 4.6b）** 课题 *"When Do Intermediate Execution Steps Improve Compositional Generalization?"* 的**组会汇报 PPT、完整实验报告、高清图表、全部实验汇总数据与审计清单**，以及**可直接部署到 Linux/Windows GPU 服务器运行的完整项目代码库**。

> - 需要查阅 PPT 每页对应的文档、图表与数据溯源，请参见 [INDEX.md](INDEX.md)。
> - 完整实验分析与结论，请参见 [docs/EXPERIMENT_REPORT.md](docs/EXPERIMENT_REPORT.md) 与 [docs/TOPIC_EXPLANATION.md](docs/TOPIC_EXPLANATION.md)。

---

## 1. 文件目录说明

```text
group_meeting_presentation/
├── README.md                                 # 本文件：迁移包说明、目录结构与服务器运行指南
├── INDEX.md                                  # 组会 PPT 逐页索引与全部归档文件清单
├── DATA8014_Group_Meeting_13slides.pptx      # 最终版组会发言 PPT（13 页，16:9，相对路径已统一校验）
│
├── code/                                     # 完整可安装、可运行的项目源码仓库（服务器上运行请进入此目录）
│   ├── pyproject.toml                        # Python 包配置（Python >= 3.10, PyTorch >= 2.1）
│   ├── setup.sh                              # Linux 一键建 venv 并可编辑安装脚本
│   ├── run.sh                                # 统一命令行入口脚本（支持 SS_PYTHON 环境变量）
│   ├── README.md                             # 基础 24 组实验工程文档与命令说明
│   ├── MECHANISMS.md                         # 机制补充实验（单步切分位置 + 注意力遮蔽）说明
│   ├── TRANSFER.md                           # 双任务迁移补充实验（同权重测试期外化）说明
│   ├── PROJECT.md                            # 实现细节、功能检查与方法论解释边界
│   ├── STATUS.md                             # 交付状态说明
│   ├── state_supervision/                    # 全部 18 个核心 Python 模块
│   │   ├── ops.py                            # 6 种保长操作、解释器与精确函数签名
│   │   ├── data.py                           # 冻结数据集生成、SHA256 清单与防泄漏审计
│   │   ├── format.py                         # 词表、4 种条件目标构造、无分支损失与严格解析
│   │   ├── model.py                          # 4.74M Decoder-only Transformer（RoPE + FLOPs 记账）
│   │   ├── train.py                          # 等样本/等算力训练、无损 FP32 CUDA Graph 与断点恢复
│   │   ├── evaluate.py                       # 严格准确率、轨迹诊断、分层指标与函数级 Bootstrap
│   │   ├── diagnostics.py                    # 前缀探针、状态替换、Sham 与成对 Repair 干预
│   │   ├── suite.py                          # 24 组正式实验编排、顺序执行与持久化 deadline
│   │   ├── report.py                         # 汇总 24 组实验并生成 runs.csv / summary.json
│   │   ├── smoke.py                          # 端到端快速功能检查
│   │   ├── step_aux.py                       # 补充实验：独立单步辅助监督
│   │   ├── mechanism_suite.py                # 补充实验：单步切分位置与部分轨迹训练编排
│   │   ├── masking.py                        # 补充实验：5 种因果注意力遮蔽测试
│   │   ├── mechanism_report.py               # 补充实验：机制实验结果汇总
│   │   ├── transfer.py                       # 补充实验：双任务共享权重迁移模型与数据格式
│   │   ├── transfer_suite.py                 # 补充实验：双任务迁移 24 组训练编排
│   │   └── transfer_report.py                # 补充实验：双任务迁移结果汇总
│   ├── tests/                                # 全部 3 套单元测试（共 18 项，已实测 18/18 通过）
│   │   ├── test_experiment.py                # 基础实验 11 项测试
│   │   ├── test_mechanisms.py                # 机制实验 4 项测试
│   │   └── test_transfer.py                  # 双任务迁移 3 项测试
│   └── verification/                         # 原始数据清单哈希、smoke 验证记录与集成检查
│
├── code_snapshot/                            # 全部 18 个核心 .py 模块副本（供 PPT 页脚路径引用）
├── docs/                                     # 课程指南 PDF、Proposal PDF、实验报告、课题通俗解读与工程文档
├── figures/                                  # 全部 10 张 300 DPI 高清结果图（fig0 ~ fig9）
└── data_and_results/                         # 已完成的全部实验汇总产物（无需重跑即可查阅）
    ├── runs.csv / summary.json               # 24 组基础实验 624 个分组汇总与 3 种子统计
    ├── all_24_runs_summary.json              # 24 次运行资源消耗、耗时、损失与 95% Bootstrap 区间
    ├── diagnostics_27_summary.json           # 9 个 Trace 模型 × 3 测试集（共 27 份）因果诊断汇总
    ├── primary_* / secondary_*               # 两套冻结数据集的 manifest 与 audit 审计文件
    ├── plan.json / session.json              # 24 组正式实验命令清单与 75/75 完成状态记录
    ├── case_studies.json / tests.log         # 案例样本原始轨迹与单元测试日志
    ├── mechanisms/                           # 机制补充实验完整输出（REPORT.md, alignment.csv, masks.csv 等）
    └── transfer/                             # 双任务迁移补充实验完整输出（REPORT.md, contrasts.csv 等）
```

> **关于未打包的大体积目录**：为控制迁移压缩包体积（约 5.2 MB），本包**不包含**本地虚拟环境 `.venv/`、可通过固定种子 `2026` 在约 13 秒内确定性重建的原始数据集 `data/`、以及数 GB 规模的模型权重目录 `runs/`。所有已完成实验的统计指标、诊断结果与审计文件均已完整保留在 `data_and_results/` 中。

---

## 2. 在 Linux GPU 服务器上运行指南

本项目**完全离线可运行**：无需 Hugging Face、预训练权重、API Key 或外部下载数据，仅需 **Python 3.10+**（推荐 3.12）与匹配服务器 CUDA 的 **PyTorch 2.1+**。

### Step 1：上传并解压迁移包

在本地将压缩包传至服务器（或使用 SFTP/网盘工具）：

```bash
scp group_meeting_presentation.zip user@your-server:/path/to/workspace/
```

登录服务器后解压并进入代码目录：

```bash
cd /path/to/workspace
unzip group_meeting_presentation.zip
cd group_meeting_presentation/code

# 转换 shell 脚本换行符（防止 Windows 打包带入 CRLF 导致 bash 报错）
sed -i 's/\r$//' setup.sh run.sh
chmod +x setup.sh run.sh
```

### Step 2：配置 Python 与 PyTorch 环境

以下提供两种方式，任选其一即可：

#### 方式 A：使用 Conda / Venv 新建独立环境（推荐）

```bash
# 创建虚拟环境（以 venv 为例，也可用 conda create -n state-sup python=3.12）
python3 -m venv .venv
source .venv/bin/activate

# 1. 先按服务器 CUDA 版本安装 PyTorch（例如 CUDA 12.4，可根据 nvidia-smi 调整 cu121/cu124/cu128）
pip install torch --index-url https://download.pytorch.org/whl/cu124

# 2. 以可编辑模式安装本项目（无需重复下载 torch）
pip install -e . --no-deps
```

#### 方式 B：直接复用服务器已装好 PyTorch 的环境

```bash
# 假设服务器已有环境路径为 /opt/conda/envs/pt/bin/python
export SS_PYTHON=/opt/conda/envs/pt/bin/python
$SS_PYTHON -m pip install -e . --no-deps
```

#### 检查 GPU 与 PyTorch 是否就绪

```bash
nvidia-smi
python -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), 'gpu:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)"
```

### Step 3：运行单元测试与快速 Smoke 验证

在启动正式训练前，先确认环境与全部代码模块正常（约 2 秒完成单元测试）：

```bash
# 运行全部 18 项单元测试（基础 11 + 机制 4 + 迁移 3）
python -m unittest discover -s tests -v

# 可选：端到端完整模型快速功能验证（几秒钟验证训练、恢复、评估全流程）
python -m state_supervision.smoke --output runs/my-smoke --full-model
```

### Step 4：生成并校验冻结数据集（约 13 秒，无需 GPU）

使用与论文/报告完全一致的固定随机种子 `2026` 生成主划分（`primary`）与复现划分（`secondary`）：

```bash
python -m state_supervision.data --output data/primary --split primary --seed 2026
python -m state_supervision.data --output data/secondary --split secondary --seed 2026

# 校验数据哈希与防泄漏审计约束
python -m state_supervision.data --output data/primary --validate-only
python -m state_supervision.data --output data/secondary --validate-only
```

> 生成器默认拒绝覆盖非空目录；如需重生成，请先删除对应子目录。

### Step 5：运行正式实验（建议在 `tmux` / `screen` 中执行）

强烈建议在服务器上先开启 `tmux` 会话，防止 SSH 断开导致训练中断：

```bash
tmux new -s state_sup
cd /path/to/workspace/group_meeting_presentation/code
source .venv/bin/activate
```

#### 5.1 24 组基础正式实验（Primary + Secondary）

```bash
# 1. 先生成命令计划清单（不启动训练，便于检查）
python -m state_supervision.suite --data-root data --output runs/formal --device cuda:0

# 2. 启动全部 24 组训练 + 评估 + Trace 因果诊断（默认 FP32 + 确定性 + batch_size=128）
python -u -m state_supervision.suite \
  --data-root data \
  --output runs/formal \
  --device cuda:0 \
  --hours 30 \
  --diagnostic-limit 1000 \
  --execute 2>&1 | tee runs/formal.log

# 3. 若中途中断或超时，加 --resume 自动从断点继续（复用原计划与 deadline）
python -u -m state_supervision.suite \
  --data-root data \
  --output runs/formal \
  --device cuda:0 \
  --hours 30 \
  --diagnostic-limit 1000 \
  --execute --resume 2>&1 | tee -a runs/formal.log

# 4. 全部完成后汇总生成 results/runs.csv 与 results/summary.json
python -m state_supervision.report --runs runs/formal --output results
```

#### 5.2 机制补充实验（单步辅助、部分轨迹切分位置与注意力遮蔽）

> 注意：`masking.py` 与 `mechanism_report.py` 依赖 5.1 中已完成的 `runs/formal` 主划分模型。

```bash
python -u -m state_supervision.mechanism_suite --device cuda:0 2>&1 | tee runs/mechanisms.log
python -u -m state_supervision.masking --device cuda:0 2>&1 | tee runs/masking.log
python -m state_supervision.mechanism_report --output results/mechanisms
```

#### 5.3 双任务迁移补充实验（可独立运行，不依赖 5.1）

```bash
python -u -m state_supervision.transfer_suite --device cuda:0 2>&1 | tee runs/transfer.log
python -m state_supervision.transfer_report --output results/transfer
```

#### 5.4 单组训练 / 单独评估 / 单独诊断示例

如果只想快速复现某一组实验（例如主划分 Trace Seed 11）：

```bash
# 单组训练
python -m state_supervision.train \
  --data data/primary \
  --output runs/single-trace-s11 \
  --condition trace \
  --mode sample \
  --seed 11 \
  --device cuda:0

# 单独评估（会在输出目录下生成 evaluation/）
python -m state_supervision.evaluate \
  --data data/primary \
  --checkpoint runs/single-trace-s11/final.pt \
  --device cuda:0

# 单独因果诊断（状态替换 / Sham / Repair / 前缀探针）
python -m state_supervision.diagnostics \
  --data data/primary \
  --checkpoint runs/single-trace-s11/final.pt \
  --set combination \
  --limit 1000 \
  --device cuda:0
```

---

## 3. 服务器运行注意事项与常见问题

1. **多卡服务器指定空闲 GPU**：
   - 先用 `nvidia-smi` 查看空闲卡编号，通过 `--device cuda:0` 或 `CUDA_VISIBLE_DEVICES=2 python ... --device cuda:0` 绑定单张空闲卡。
   - 避免在同一张 GPU 上同时并发跑多组训练，否则计时和内存统计会受资源争抢干扰。
2. **显存与耗时参考**：
   - 模型参数量为 4.74M，默认 `batch_size=128`、FP32 训练峰值显存很低（约 1–2 GB），常见服务器 GPU（RTX 3090/4090/5060 Ti、A10、V100、A100、H100 等）均可流畅运行。
   - 在单张 RTX 5060 Ti 16 GB 上启用内置无损 FP32 CUDA Graph 优化后，**24 组基础实验（含全部评估与 27 份诊断）总计耗时约 1.5 小时**。
3. **精度与确定性选项**：
   - 正式复现请保持默认配置（`FP32` + 确定性模式，数学上与基线完全等价）。
   - 仅用于探索性快速实验时，可在 `suite.py` / `train.py` 中传入 `--precision bf16` 或 `--precision tf32`（`report.py` 会自动隔离不同精度配置，不与正式 FP32 结果混算）。
4. **国内服务器安装 PyTorch 加速**：
   - 若官方源较慢，可替换为国内镜像源，例如：
     `pip install torch --index-url https://mirrors.nju.edu.cn/pytorch/whl/cu124`
5. **中断续跑与校验机制**：
   - `suite.py`、`mechanism_suite.py`、`transfer_suite.py` 均支持断点续跑；已完成任务自动跳过，未完成任务从 `last.pt` 恢复。
   - 恢复时会严格校验数据哈希、源码哈希、配置与随机种子，确保结果可追溯、不混用。
6. **若仅需查阅成果、无需重跑**：
   - 所有已完成实验的表格、统计、图表与报告均已在 `data_and_results/`、`figures/` 和 `docs/` 中归档，直接打开 `DATA8014_Group_Meeting_13slides.pptx` 与 `docs/EXPERIMENT_REPORT.md` 即可查阅。
