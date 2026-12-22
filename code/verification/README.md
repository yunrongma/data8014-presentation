# 验证记录

这些是功能验证，不能当作正式研究实验。

- `tests.log`：11 项单元测试全部通过。
- `full-model-smoke.json`：真实 4,738,816 参数模型在 CPU 上的少量更新检查。四条件、FLOPs 模式、保存载入、评估、干预全部串通；恢复训练与连续训练参数逐元素相同。所有训练均标记为 truncated。
- `manifests/`：两套完整数据的 manifest 与 audit，可检查文件哈希、函数支持数与频次。数据文件本身不纳入 Git，可用固定种子重新生成。
- `integration-report/`：13,376 参数开发模型在 4,800 条数据上完成一个 epoch 后生成的真实结果表，用来验证 validation、完整集合评估与三种子/paired 汇总代码。这里只运行 seed 11，不能称为三种子正式结果。

本次环境为 Python 3.12.4、PyTorch 2.8.0+cu128，检查实际使用 CPU。GPU 计时与完整 24 组实验未执行。交付时工作区内保留 `runs/verified-full-model` 与 `runs/integration-small`，Git 仅保存体积较小的验证记录。
