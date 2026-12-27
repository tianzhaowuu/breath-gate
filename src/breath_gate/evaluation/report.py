"""Generate all report tables and figures from caches. No fitting or test inference."""

import pandas as pd

from breath_gate.config import Config, Run, write_json
from breath_gate.evaluation.demo import demo
from breath_gate.gating.figure import tradeoff

NAMES = {"raw": "未校准", "split": "分割共形", "adaptive": "在线自适应"}
EVENT_NAMES = {
    "regular": "平稳参照",
    "drift": "基线漂移",
    "amplitude": "振幅突变",
    "period": "周期突变",
    "hold": "疑似屏气",
    "control": "无扰动",
}
RULE_NAMES = {
    "current": "当前实测",
    "point": "点预测",
    "oracle": "未来真值上限",
    "interval": "整区间",
    "limited": "区间与宽度上限",
}


def pct(v: float | None) -> str:
    return "—" if v is None else f"{v:.2%}"


def num(v: float | None) -> str:
    return "—" if v is None else f"{v:.3f}"


def ci(d: Config, percent: bool = False) -> str:
    fmt = pct if percent else num
    if not d["n"]:
        return "—"
    if d["n"] == 1:
        return fmt(d["mean"]) + "（仅 1 人）"
    return f"{fmt(d['mean'])} [{fmt(d['lo'])}, {fmt(d['hi'])}]"


def comparison_table(rows: list[Config]) -> list[str]:
    ans = [
        "| 模型 | 提前量（点） | 窗宽 | 覆盖目标 | 校准 | 原效率 → 新效率 | 配对数 | 照偏变化（百分点） |",
        "|---|---:|---:|---:|---|---|---:|---|",
    ]
    for row in rows:
        stat = row["miss_difference"]
        if stat is None:
            value, n = "未匹配", "—"
        else:
            n = str(stat["n"])
            value = f"{100 * stat['mean']:+.2f}"
            if stat["n"] > 1:
                value += f" [{100 * stat['lo']:+.2f}, {100 * stat['hi']:+.2f}]"
        ans.append(
            f"| {row['model']} | {row['h']} | {row['fraction']:.0%} | {row['level']:.0%} | {NAMES[row['method']]} | {pct(row['raw_efficiency'])} → {pct(row['efficiency'])} | {n} | {value} |"
        )
    return ans


def report(run: Run) -> None:
    complete = run.require("complete")
    if run.require("frozen")["digest"] != complete["digest"]:
        raise ValueError("Mixed experiment caches")
    folder = run.root / "report"
    folder.mkdir(exist_ok=True)
    split = "test"
    tradeoff(run, split, folder / "tradeoff.png")
    demo(run, folder / "demo.html")
    gate = run.require("gate_test")
    points = run.require("points_test")["summary"]
    intervals = run.require("intervals_test")["summary"]
    stress = run.require("stress")["summary"]
    timing = run.require("timing")
    audit = run.require("audit")
    measured = run.require("prepared")
    comparisons = gate["comparisons"]
    for title, rows in [
        ("points", points),
        ("intervals", intervals),
        ("gate", gate["summary"]),
        ("paired", comparisons),
        ("synthetic-stress", stress),
        ("latency", [dict(model=k, **v) for k, v in timing["models"].items()]),
    ]:
        pd.json_normalize(rows).to_csv(folder / f"{title}.csv", index=False)
    write_json(folder / "settings.json", run.cfg)
    source = "合成数据流程验证" if run.synthetic else "RespDB 1.0.1"
    warning = (
        "**真实患者实验未运行。以下模拟个体仅用于验证软件，不能说明真实人群的表现。**"
        if run.synthetic
        else "体表标记块位移仅是外部替代信号。"
    )
    cfg = run.cfg
    h = cfg["signal"]["horizons"][0]
    sec = cfg["signal"]["history_s"][0]
    ahead = h * 1000 / cfg["signal"]["hz"]
    focus = (
        "chronos" if "chronos" in cfg["models"]["names"] else cfg["models"]["names"][-1]
    ) + f"-{sec}s"
    width = max(cfg["gate"]["widths"])
    matched = [c for c in comparisons if c["matched"]]
    better = sum(c["miss_difference"]["mean"] < 0 for c in matched)
    worse = sum(c["miss_difference"]["mean"] > 0 for c in matched)
    groups = audit["groups"]
    eligible = [r for r in intervals if r["model"] == focus and r["h"] == h and r["level"] == 0.9]
    by_method = {r["method"]: r for r in eligible if r["group"] == "all"}
    raw, adaptive = by_method["raw"], by_method["adaptive"]
    text = [
        f"# breath-gate · {source}",
        "",
        "> 仅供科研，不能用于治疗。",
        "",
        warning,
        "",
        "![效率与照偏比例的权衡](tradeoff.png)",
        "",
        f"在 {focus}、{ahead:.0f} ms 的示例中，90% 区间的患者平均覆盖率由 {pct(raw['coverage']['mean'])} 变为在线校准后的 {pct(adaptive['coverage']['mean'])}，平均宽度由 {num(raw['width']['mean'])} 变为 {num(adaptive['width']['mean'])} mm。覆盖率和开束表现分开评价。",
        "",
        f"调参阶段确定了 {len(comparisons)} 组可比较的候选操作点。留出集有 {len(matched)} 组满足效率差不超过 {100 * cfg['gate']['tolerance']:g} 个百分点 且有共同开启个体的条件。照偏比例下降 {better} 组，增加 {worse} 组，持平 {len(matched) - better - worse} 组。这些重复比较相互关联，不能按胜负次数推断总体效果。",
        "",
        "## 研究设计",
        "",
        f"训练、调参、校准、留出集分别有 {'、'.join(str(groups[g]['patients']) for g in ['train', 'tune', 'cal', 'test'])} 名个体。正式指标先在每人所有可评分时刻内计算，再按人平均。方括号为 {cfg['statistics']['bootstrap']} 次患者级自助抽样的 95% 区间。配对差使用双方都有定义的患者。未经多重比较校正，小样本的区间可能退化。",
        "",
        f"原始目标按 25 Hz 网格对齐。66 Hz 输入经单向 FIR 降采样，冲激峰延迟 {measured['impulse_peak_ms']:.1f} ms，12.5 Hz 以上最大频响 {measured['stopband_max_db']:.1f} dB。目标取原始信号相邻点内插，在线更新等待右侧原始点到达。",
        "",
        "## 点预测",
        "",
        "| 模型与历史 | 提前点数 | RMSE 与区间（mm） | MAE（mm） | 绝对误差 P99（mm） | 分位交叉 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in points:
        text.append(
            f"| {row['model']} | {row['h']} | {ci(row['rmse'])} | {num(row['mae']['mean'])} | {num(row['p99']['mean'])} | {pct(row['crossing_rate'])} |"
        )
    text += [
        "",
        f"## {sec} 秒历史、{ahead:.0f} ms、90% 区间",
        "",
        "| 模型 | 校准 | 逐人平均与区间 | 全部时刻 | 最低一成 | 宽度（mm） | 区间评分 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in intervals:
        if (
            row["h"] == h
            and row["level"] == 0.9
            and row["model"].endswith(f"-{sec}s")
            and row["group"] == "all"
        ):
            text.append(
                f"| {row['model']} | {NAMES[row['method']]} | {ci(row['coverage'], True)} | {pct(row['pooled'])} | {pct(row['worst_decile'])} | {num(row['width']['mean'])} | {num(row['score']['mean'])} |"
            )
    text += [
        "",
        "最低一成为按覆盖率升序取人数的 10% 向上取整。区间评分是宽度加上按未覆盖概率加权的越界惩罚，越小越好。不保证逐时刻或逐人覆盖。",
        "",
        f"## 事后分组 · {focus}，90%，{ahead:.0f} ms",
        "",
        "阈值只取自训练集，类别可能重叠。无可评估事件记为缺失。自动抽图不代表人工复核已完成。",
        "",
        "| 代理标签 | 未校准 | 分割共形 | 在线自适应 |",
        "|---|---:|---:|---:|",
    ]
    for event, name in EVENT_NAMES.items():
        if event == "control":
            continue
        cells = {
            r["method"]: f"{pct(r['coverage']['mean'])}（{r['patients']} 人）"
            for r in eligible
            if r["group"] == event
        }
        text.append("| " + name + " | " + " | ".join(cells.get(m, "—") for m in NAMES) + " |")
    text += [
        "",
        "## 独立合成扰动压力测试",
        "",
        f"同一条合成信号单独施加扰动。下表只统计扰动段，沿用 {focus}、{ahead:.0f} ms 和 90% 区间。",
        "",
        "| 合成条件 | 未校准 | 分割共形 | 在线自适应 |",
        "|---|---:|---:|---:|",
    ]
    for event, name in EVENT_NAMES.items():
        if event == "regular":
            continue
        cells = {
            r["method"]: pct(r["coverage"])
            for r in stress
            if r["case"] == event and r["model"] == focus and r["level"] == 0.9 and r["h"] == h
        }
        text.append("| " + name + " | " + " | ".join(cells.get(m, "—") for m in NAMES) + " |")
    text += [
        "",
        "## 延迟开关模拟",
        "",
        f"前 30 秒确定照射窗，开束决策在未来生效。以下为 {focus}、{ahead:.0f} ms、{width:.0%} 照射窗、90% 区间的描述性示例。零开启时照偏比例无定义，未越界时距离无定义。",
        "",
        "| 策略 | 校准 | 效率 | 照偏比例 | 零开启人数 | 越界均值 / P95（mm） | 切换/分 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in gate["summary"]:
        if (
            row["model"] != focus
            or row["h"] != h
            or row["fraction"] != width
            or row["level"] not in (0.0, 0.9)
        ):
            continue
        if row["rule"] == "limited" and row["cap"] != cfg["gate"]["caps"][-2]:
            continue
        title = RULE_NAMES[row["rule"]] + (
            f" {row['cap']:.0%}" if row["rule"] == "limited" else ""
        )
        if row["usable"] is False:
            title += "（超时不可用）"
        text.append(
            f"| {title} | {NAMES.get(row['method'], '—')} | {pct(row['efficiency']['mean'])} | {pct(row['miss']['mean'])} | {row['zero_on']} | {num(row['mean_mm']['mean'])} / {num(row['p95_mm']['mean'])} | {num(row['switches_min']['mean'])} |"
        )
    text += [
        "",
        "## 相近效率下的配对比较",
        "",
        "每行固定相同模型、窗口、提前量和目标覆盖。差值为校准后减去未校准，负值表示照偏更少。门限在调参集选定。留出集未满足条件时不重新寻找门限。",
        "",
    ]
    text += comparison_table(comparisons) if comparisons else ["没有符合预选条件的组合。"]
    text += [
        "",
        "## 实时开销",
        "",
        f"{timing['hardware']} · {timing['system']}。模拟设备延迟 {timing['device_ms']} ms。单窗口测量含 FIR 点积、推理、一次区间修正与判窗，未包含硬件采集、传输或模型加载。任一稳态样本超出提前量则判为不可用。",
        "",
        "| 模型 | 设备 | 预热中位（ms） | 稳态中位（ms） | P99（ms） | 超出 40 ms | 不可用提前点数 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for tag, v in timing["models"].items():
        failed = ", ".join(k for k, b in v["budgets"].items() if not b["usable"])
        text.append(
            f"| {tag} | {v['device']} | {num(v['warmup']['median_ms'])} | {num(v['steady']['median_ms'])} | {num(v['steady']['p99_ms'])} | {pct(v['exceeds_tick_fraction'])} | {failed or '无'} |"
        )
    text += [
        "",
        "## 局限与复核",
        "",
        "RespDB 来自单中心，体表位移不等于肿瘤位置。预训练语料可能包含 RespDB，无法排除重叠。未模拟真实剂量。若某条件下几乎无人开启，条件照偏比例不适合独立解读。",
        "",
        "完整表格含全部历史、提前量和覆盖目标，另列患者分布分位数、配对差以及稳态时延。交互回放使用调参记录。",
        "",
        "[本地演示](demo.html) · [点预测](points.csv) · [区间](intervals.csv) · [门控](gate.csv) · [配对](paired.csv) · [合成扰动](synthetic-stress.csv) · [时延](latency.csv) · [配置](settings.json)",
        "",
        "[RespDB 1.0.1](https://doi.org/10.25592/uhhfdm.17691) · [Wimmert 等](https://doi.org/10.1002/mp.17038) · [Kim 等](https://arxiv.org/abs/2612.02886) · [Chronos-2](https://arxiv.org/abs/2510.15821) · [CQR](https://arxiv.org/abs/1905.03222) · [自适应共形](https://arxiv.org/abs/2106.00170)",
        "",
        f"评估指纹 `{complete['digest']}`",
    ]
    (folder / "REPORT.md").write_text("\n".join(text) + "\n")
