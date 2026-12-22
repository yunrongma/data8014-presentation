# Intermediate-State Supervision for Compositional Generalization

这是一套按所给 proposal 实现的、从零训练小型 Transformer 的实验代码。研究目标是检验正确的中间执行状态是否帮助模型组合已知操作，并通过精确转移检查和状态干预解释模型行为。

已完成 [24 组原始实验](results/EXPERIMENT_REPORT.md)、[18 组机制对照与遮蔽测试](results/mechanisms/REPORT.md) 和 [24 组直接回答迁移实验](results/transfer/REPORT.md)。后两轮使用主划分，运行命令见 [MECHANISMS.md](MECHANISMS.md) 和 [TRANSFER.md](TRANSFER.md)。三轮记录分别存放在 runs/formal、runs/mechanisms、runs/transfer。功能检查见 verification/。

## 安装与入口

需要 Python 3.10+、PyTorch 2.1+。数据生成与数据审计只需 Python 标准库。代码无需 Hugging Face、预训练权重、API key 或外部数据。

```bash
cd state-supervision
bash setup.sh
bash run.sh test
bash run.sh smoke --output runs/my-smoke --full-model
```

`setup.sh` 在本项目 `.venv` 安装 PyTorch 和包；GPU 平台请先在该环境安装适合本机的 PyTorch。也可以直接指定已有环境，无需重复安装：

```bash
export SS_PYTHON=/path/to/environment/bin/python
bash run.sh test
```

本次交付验证使用 `/tmp/mlsys-p03-final-env/bin/python`，但项目不依赖这个路径。所有命令也可以写成 `python -m state_supervision.<模块名>`。

## 数据生成与冻结

当前工作区与离线 ZIP 中的 `data/primary`、`data/secondary` 已包含按种子 2026 生成的完整数据。Git 仓库仅跟踪生成代码和验证清单；从 Git clone 后，在空目录中运行：

```bash
bash run.sh data --output data/primary --split primary
bash run.sh data --output data/secondary --split secondary
bash run.sh data --output data/primary --validate-only
bash run.sh data --output data/secondary --validate-only
```

生成器拒绝覆盖非空目录。每套数据包含 50,000 条训练样本，以及各 5,000 条 `id_val`、`id_test`、`combination`、`depth` 样本。训练深度 1–4 各 12,500 条，覆盖所有允许模板，模板频次至多相差 1。ID 验证覆盖深度 1–4；ID 测试只含深度 3、4。深度测试在 5–8 之间均衡分配，并仅使用训练出现的相邻操作对。

主划分禁用 ROT–END、END–ROT；复现划分禁用 ROT–PAIR、PAIR–ROT。组合测试每个样本恰好包含一次对应的禁用相邻对，按深度、方向、函数 seen/unseen 分成八层，每层 625 条。函数配额至多相差 1；函数内部选模板时，以贪心方式尽量平衡操作频次。这是 proposal 中“尽可能平衡操作频次”的具体实现，**函数内部模板不是独立均匀抽样**。该选择写入 manifest，便于报告和复现。

函数等价性使用精确的位置排列与符号映射，不用随机输入近似判断。恒定符号映射规范化位置排列。两套划分的每个方向在深度 3、4 分别有 4、16 个 unseen 函数。`manifest.json` 保存函数支持数及每个数据文件的 SHA256；`audit.json` 保存深度、操作和相邻对频次。读入训练或测试集时会校验文件哈希。

所有集合之间禁止重复 `(x, program)`。执行状态由解释器在使用时计算，无人工标注或目标噪声。输入符号在 0–7 上均匀采样；各集合使用同一输入分布。

## 模型和四种训练条件

默认模型为六层 decoder-only Transformer，宽度 256、四个注意力头、RoPE、上下文 128、FFN 宽度 1024，pre-LayerNorm、GELU、共享输入和输出 embedding，无 dropout，FP32，共 **4,738,816 个参数**。

词表仅有 23 个 token。输入和目标示例：

```text
prompt: <bos> <input> 0 1 2 3 4 5 6 7 <program> ROT END INC <execute>
Trace:  1 2 3 4 5 6 7 0 <state>
        0 2 3 4 5 6 7 1 <state>
        <answer> 1 3 4 5 6 7 0 2 <eos>
```

| condition | 中间目标 | 最终目标 |
|---|---|---|
| `answer` | 无 | 正确最终状态 |
| `trace` | 正确的中间状态 | 正确最终状态 |
| `filler` | 每个符号均为 `<filler>` | 正确最终状态 |
| `copy` | 每一步重复原始输入 x | 正确最终状态 |

Trace、Filler、Copy 目标长度和分隔符完全相同。深度 k 的输出分别最多 10 或 `9k+1` token，包括标记和 EOS；无语法约束的 greedy decoding 会真实暴露格式错误。

训练使用 AdamW，lr `3e-4`、weight decay `0.01`、batch 128、梯度裁剪 1，5% warmup 加 cosine decay。prompt 不计 loss。每个样本的 final loss 和 auxiliary loss 各自按有效 token 求均值，再在 batch 上平均并以权重 1 相加；没有辅助目标的样本辅助 loss 为 0。这样深样本不会仅因输出更长而得到更大的 loss 权重。

```bash
bash run.sh train --data data/primary --output runs/primary-trace-s11 \
  --condition trace --mode sample --seed 11 --device cuda:0

bash run.sh train --data data/primary --output runs/primary-answer-compute-s11 \
  --condition answer --mode compute --seed 11 --device cuda:0
```

`sample` 模式训练 20 epochs。数据顺序只依赖 `data_seed=2026`，所有条件与初始化种子共用顺序；初始化种子为 11、22、33。固定使用训练末尾 checkpoint，ID validation 只用于监测，不根据测试集选 checkpoint。

`compute` 模式默认预算等于同一模型、批次和数据顺序下 Answer 的 20-epoch FLOPs；按完整 update 停止，绝不超过预算。学习率日程按实际计划 update 数缩放。suite 对两套 split、三个种子显式使用同一个 primary Answer 预算。由于不拆 batch，可能剩余不足一次更新的预算，`run.json` 会报告该差值。

FLOPs 使用固定稠密解析估计：乘加计 2 FLOPs，包括 attention/FFN 矩阵乘、词表输出和 padding，反向估计为正向的两倍；不含 LayerNorm、softmax、激活和优化器。这是统一的计算量记账约定，并非硬件 profiler 实测 FLOPs。GPU 时间、同步后的训练循环时间、真实 token、padding token、样本呈现数、峰值 CUDA 内存另行记录。推理没有 KV cache，结果可复现，但尚未优化吞吐。

断点恢复需要原命令加 `--resume`。检查数据哈希、核心源码哈希、配置、种子与预算；恢复 AdamW 状态和计划位置。模型不含 dropout，CPU 检查已验证恢复训练与连续训练的参数逐元素相同。未完成训练标记为 `truncated`，汇总器会排除。失败保留已提交的 `last.pt`，并写 `failure.json`。

## 全部 24 组实验

```bash
# 只生成命令清单，不启动训练
bash run.sh suite --data-root data --output runs/formal --device cuda:0

# 运行训练、评估和 Trace 诊断
bash run.sh suite --data-root data --output runs/formal --device cuda:0 \
  --hours 30 --diagnostic-limit 1000 --execute

# 中断后恢复，使用相同的开始时间和 deadline
bash run.sh suite --data-root data --output runs/formal --device cuda:0 \
  --hours 30 --diagnostic-limit 1000 --execute --resume
```

运行清单包含：主划分的 4 条件 × 3 种子 sample-matched 实验，主划分的 Answer/Trace × 3 种子 compute-matched 实验，以及复现划分的 Answer/Trace × 3 种子 compute-matched 实验，共 24 组。

suite 顺序执行，所有子进程共用持久化的 30 小时 wall-clock deadline。超时停止并保留已完成产物，恢复不会重置预算。每个 Trace 模型在 ID、组合、深度测试上各抽样最多 1,000 个样本做诊断；可用 `--diagnostic-limit 5000` 做完整集合。设备由 `--device` 指定，执行前应选择当前空闲的设备。

## 评估和干预

```bash
bash run.sh evaluate --data data/primary \
  --checkpoint runs/primary-trace-s11/final.pt --device cuda:0

bash run.sh diagnostics --data data/primary \
  --checkpoint runs/primary-trace-s11/final.pt \
  --set combination --limit 1000 --device cuda:0
```

评估保存每个样本的生成 token、格式有效性、最终答案、完整轨迹、第一次偏离和局部转移有效性。所有期望步骤作为分母的局部有效率与仅可解析步骤的条件有效率分别报告，避免格式错误被悄悄排除。结果按深度、pair 方向和函数 seen/unseen 分组，主指标为组合测试 unseen 函数的严格最终答案准确率。

每个分组提供以精确函数为重采样单位的 2,000 次 bootstrap 描述区间；函数支持小，区间不用于强显著性结论。三种子平均值与样本标准差由汇总器另外计算。

诊断包括：

1. **前缀探针**：每个样本均匀抽一个执行步骤，对比 gold prefix 和 generated prefix 下的下一状态。生成前缀须可解析，报告其 eligibility。单操作测试将同一 gold 执行状态和对应操作改写成深度一任务；它使用 `<answer> ... <eos>` 格式，contextual probe 保留原步骤格式。两者的格式差异写入结果，避免把差异误判为纯 composition 效应。
2. **状态替换**：均匀抽一个非末尾步骤，随机改一个符号；解释器重算剩余程序。若最终答案不变则排除，并按深度、步骤报告数量。成功必须满足之后每一个转移有效，且答案等于被干预后的答案。
3. **Sham**：在完全相同的样本和步骤提供未修改 gold prefix，测量正常继续执行的能力。
4. **Repair**：对自由生成中第一个可解析但错误的非最终状态，成对比较原状态与替换为 gold 状态后的继续执行。报告答案恢复、全程局部有效率、paired outcomes 和可用错误数。

changed/unchanged 状态分层分别报告。原始输入和早期状态始终可见，因此保留原答案可能是重算或纠错；代码不会把它自动解释为“完全不用状态”。状态替换后的前缀可能偏离训练分布，解释时需联合 sham 和 repair。

## 汇总与产物

```bash
bash run.sh report --runs runs/formal --output results
```

`results/runs.csv` 保存逐运行、逐分组结果，`results/summary.json` 保存三种子统计和 Trace 减各对照的成对差值。不同数据、模型、训练超参数或核心源码的结果不会混入同一比较。缺失种子数量会明确显示；有限样本评估、未完成训练以及 checkpoint 哈希不匹配的结果不会混用。

每次训练目录含：

```text
config.json          实验身份、数据/源码哈希与计算预算
train.jsonl          loss、梯度范数、学习率、验证 loss
last.pt / final.pt   模型、AdamW 状态与恢复位置
run.json             完成状态、样本/token/FLOPs/时间/内存
evaluation/          逐样本结果和分组统计
diagnostics/         干预、sham、repair、前缀探针的记录
```

`--max-updates`、`--skip-validation` 和评估 `--limit` 用于开发检查。正式命令不使用这些参数。功能检查中的零准确率仅表示几次更新尚未训练好，不能作为研究发现。

## 文件导航

| 文件 | 职责 |
|---|---|
| `state_supervision/ops.py` | 六个操作、解释器、精确函数签名 |
| `state_supervision/data.py` | 划分、冻结、SHA256 和不泄漏审计 |
| `state_supervision/format.py` | 共用词表、目标、掩码、严格解析 |
| `state_supervision/model.py` | Transformer、RoPE、greedy decoding、FLOPs |
| `state_supervision/train.py` | 配对训练、预算、验证、恢复 |
| `state_supervision/evaluate.py` | 准确率、轨迹诊断、函数 bootstrap |
| `state_supervision/diagnostics.py` | 前缀探针和状态干预 |
| `state_supervision/suite.py` | 24 组计划、顺序运行、持续 deadline |
| `state_supervision/report.py` | 从真实完成记录生成结果表 |
| `state_supervision/smoke.py` | 四条件、预算训练、恢复和评估检查 |
| `tests/test_experiment.py` | 语义、因果掩码、预算与干预对照测试 |
