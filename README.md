# breath-gate

**仅供科研，不能用于治疗。** Research only. This project studies delayed gating on external respiratory signals. It neither controls a device nor estimates dose.

![合成留出集的照射效率与照偏比例权衡图](reports/synthetic/tradeoff.png)

*图中全部为合成数据。* 横轴为模拟开束时间占比，纵轴为开束期间体表位移在照射窗外的时间占比。每个面板固定一个覆盖目标，曲线上的点改变区间宽度上限。零开启时照偏比例无定义，图中不画该点。

## 研究问题和当前证据

同样的照射效率下，预测区间校准能否减少窗外开束？呼吸突变时，已校准的区间还覆盖得住吗？

**RespDB 真实患者实验未运行。** 官方文件通过了 MD5 校验，实库与目录的患者数和记录数存在差异。真实信号的呼气末方向仍待核实。[差异与停止条件](docs/respdb.md) · [研究方案](PLAN.md) · [合成验证报告](reports/synthetic/REPORT.md)

合成实验覆盖五个模型、三种历史长度、两个提前量、三个覆盖目标和五种开关策略。检验重点是时序、校准和决策。合成留出集只有 6 名模拟个体。相近效率下的配对比较既有改善，也有恶化，不能据此推断患者获益。10 秒输入、480 ms 提前量下，岭回归在该合成样本上的 RMSE 低于 Chronos-2 零样本预测。

## 从空环境开始

需要 [uv](https://docs.astral.sh/uv/) 和 Python 3.11 以上。仓库默认使用 Python 3.12，依赖版本锁定在 `uv.lock`。首次同步需要网络。

```sh
git clone https://github.com/tianzhaowuu/breath-gate.git
cd breath-gate
uv sync --locked
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
./scripts/reproduce.sh demo
```

快速版只使用三种基准模型、10 秒历史和本地生成的信号。浏览器直接打开 `work/synthetic-demo/report/demo.html`。可以更换匿名调参记录、覆盖率、提前量、窗口和校准方法，拖动宽度上限查看射线状态。页面包含完整本地回放，不向外传输信号。

### 复现首图和五模型报告

```sh
./scripts/reproduce.sh study
```

完整合成实验使用 [固定版本的 Chronos-2](https://huggingface.co/amazon/chronos-2/tree/915ec4364a8c2ad819c5cbfaf17fb092943969b0)。首次运行会下载公开权重。若已有该版本，可设置 `BREATH_CHRONOS_DIR` 指向含 `model.safetensors` 和 `config.json` 的目录。两者都会做 SHA-256 校验。长任务可放入 tmux。运行时间取决于硬件。默认按 CUDA、MPS、CPU 的顺序选择 Chronos-2 后端，GRU 使用 CPU。硬件计时和不同加速器的浮点输出可能变化。

| 路径（相对于 `work/synthetic-study/`） | 内容 |
|---|---|
| `report/REPORT.md`、`report/tradeoff.png` | 留出集结果、负面结果、分层、匹配和权衡图 |
| `report/demo.html` | 只用调参记录的交互回放 |
| `report/*.csv` | 点预测、区间、延迟开关、配对比较、压力测试和耗时明细 |
| `review/` | 固定种子随机抽取 50 段非测试记录的代理标签图，供人工检查 |
| `audit.json`、`patients.csv`、`records*.csv` | 划分和排除、患者记录数、采样与缺失诊断 |
| `frozen.json`、`test.started`、`complete.json` | 评估前指纹、一次性标志和完成记录 |

重画图表和演示只读取已有缓存。

```sh
uv run --locked breath-gate report --synthetic --work work/synthetic-study
```

### 单步操作

所有命令接受 `--config`、`--work`、`--db` 和 `--synthetic`。以下是完整合成流程的手动等价命令。每次独立验证使用新的工作目录，不要在同一运行中重复评估留出集。

```sh
uv sync --locked --extra neural
for step in audit prepare train calibrate evaluate gate; do
  uv run --locked --extra neural breath-gate "$step" --synthetic --work work/manual
done
uv run --locked --extra neural breath-gate evaluate --final --synthetic --work work/manual
uv run --locked --extra neural breath-gate report --synthetic --work work/manual
```

`evaluate` 默认只评估调参集。`gate` 用调参集选取操作点并冻结配置、代码、划分、评分分布和模型。`evaluate --final` 核对指纹后一次性处理留出集。开始后只开放 `report`，不得根据留出结果调整参数。测试在合成数据上运行，不需要下载 RespDB。神经网络测试需要 neural 依赖，实际权重测试还需要 `BREATH_CHRONOS_DIR`。

### RespDB 1.0.1

```sh
./scripts/download.sh
uv run --locked breath-gate audit
```

重复下载命令会从部分文件继续。默认数据库位于 `work/open_access_rpm_signals_master.db`。真实数据审查当前会在已知目录差异处停止。未经核实不能运行真实门控。[数据审查与因果预处理](docs/data.md) · [区间与代理标签](docs/calibration.md) · [门控与时延](docs/gating.md)

## 设计要点

- 25 Hz 决策。历史为 10、20、40 秒，预测 12 和 23 点。66 Hz 单向抗混叠滤波后只读最近可用值。目标保留原始位移，插值反馈须等右侧测量到达。
- 最后值、局部线性外推、岭回归、小型分位数 GRU、Chronos-2 零样本预测。先记录分位交叉率，再单调重排。可选微调未运行。
- 未校准、分割共形或 CQR、延迟更新的自适应共形。每位校准患者的总权重相同。窗口相关，不承诺逐人或逐时刻覆盖。
- 基线漂移、振幅突变、周期突变和疑似屏气只作事后分层。阈值只来自训练集。合成扰动单独报告。
- 初始 30 秒定义参考位置。设备延迟按 300 ms 假设，预热与单条稳态开销分开测量。开束按未来原始值评估。效率匹配容差为 1 个百分点。主指标按患者聚合，95% 区间来自配对患者自助法。

## 局限和引用

体表信号不等于肿瘤位置。RespDB 来自单中心，预训练语料可能与之重叠。模拟未计算实际剂量，也未验证真实治疗设备。请勿据此制定治疗决策。

1. Wimmert et al. [RespDB 1.0.1](https://doi.org/10.25592/uhhfdm.17691), 2024. [Official reader](https://github.com/IPMI-ICNS-UKE/respiratory-signal-database).
2. Wimmert et al. [Benchmarking machine learning-based real-time respiratory signal predictors in 4D SBRT](https://doi.org/10.1002/mp.17038), Medical Physics, 2024.
3. Kim et al. [Leveraging a fine-tuned time-series foundation model for respiratory signal prediction with a limited number of patients](https://arxiv.org/abs/2612.02886), 2026.
4. Cho et al. [Learning Phrase Representations using RNN Encoder–Decoder](https://aclanthology.org/D14-1179/), 2014. Ansari et al. [Chronos-2](https://arxiv.org/abs/2510.15821), 2025. [Model card](https://huggingface.co/amazon/chronos-2).
5. Romano, Patterson & Candès. [Conformalized Quantile Regression](https://arxiv.org/abs/1905.03222), 2019. Gibbs & Candès. [Adaptive Conformal Inference Under Distribution Shift](https://arxiv.org/abs/2106.00170), 2021.

本项目原创代码使用 [MIT](LICENSE)。RespDB 的数据页标 CC BY 4.0，随附 README 和读取仓库写 MIT。保留这一差异，不将本项目的代码许可延伸至数据、论文或第三方模型。
