# Singh、Norman 与 Schapiro（2022）部分复现

本项目曾在作者发布的模型上练习睡眠条件与记忆指标的复现。[原论文](https://doi.org/10.1073/pnas.2123432119)和[作者代码](https://github.com/schapirolab/SinghNormanSchapiro_PNAS22)提供任务和模型背景。

| 实验 | 本次按存档重算 |
| --- | --- |
| Sim 1 · NREM 前后卫星特征，27 次完整初始化 | 共有特征正确率 0.764 → 0.794，均值变化 +0.0304。独特特征 0.705 → 0.709，均值变化 +0.0041。对逐次变化做双侧单样本 t 检验，p 分别约为 0.000090 和 0.656。 |
| Sim 2 · 修补后交替 NREM/REM，第 1 至第 10 个区块，13 次完整初始化 | Env 1 正确率 1.000 → 0.931，Env 2 为 0.000 → 0.231。未修改振荡的对照仅有一次完整运行，末区块分别为 0.600 和 0.000。 |

Sim 1 使用 27 条同时包含睡前和睡后测试的运行，较早期报告的 21 条多 6 条。Sim 2 仅纳入有完整 10 个区块的运行用于作图，并保留提前结束的日志记录。Sim 2 修补后在每个睡眠循环启用抑制振荡，并调整了日志输出。未运行对照条件的完整批次，没有足够数据估计振荡改动的平均因果效应，图中的单次未修改对照仅用于展示。两项实验均为部分复现，未复现重放内容或脑表征结果。

![Sim 1 共有特征与独特特征的正确率](fig_sim1.png)

![Sim 2 交替条件正确率](fig_sim2.png)

## 来源与复算

[Sim 1 补丁](sim1.patch)以作者仓库 `simulation_1/simulation_1.go` 为基准（Git blob `a32be3f9700732fdbf0e3bb61d19f3e44ff29ab8`）。[Sim 2 补丁](sim2.patch)以 `dockerized_simulations/simulation_2/simulation_2.go` 为基准（`9f07a0a8379392ebc1b263d2075da3150b2184aa`）。两份补丁记录本地工作副本中的代码差异。上游源码与运行环境从作者仓库获取。

[日志目录](logs)保留本地日志的 TRAIN、TEST、RUNEND 数据行，文件名沿用运行归档。Sim 1 使用这些行生成 [逐运行汇总](summary.csv)。可在本仓库根目录复算两张图。

```powershell
python -B replication/singh2022/analyze_logs.py
python -B replication/singh2022/plot_results.py
python -B replication/singh2022/plot_sim2.py
```
