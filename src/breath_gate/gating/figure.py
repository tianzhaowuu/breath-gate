"""Display the predeclared cap sweep without interpolating across missing risks."""

from pathlib import Path

import numpy as np

from breath_gate.config import Run


def tradeoff(run: Run, split: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    gate = run.require(f"gate_{split}")
    cfg = run.cfg
    h = cfg["signal"]["horizons"][0]
    seconds = cfg["signal"]["history_s"][0]
    fraction = max(cfg["gate"]["widths"])
    names = cfg["models"]["names"]
    model = "chronos" if "chronos" in names else names[-1]
    src = "SYNTHETIC" if run.synthetic else "RespDB"
    focus = f"{model}-{seconds}s"
    all_rows = [
        r
        for r in gate["summary"]
        if r["h"] == h and r["model"] == focus and r["fraction"] == fraction
    ]
    styles = {
        "raw": ("#DA6A43", "o", "Uncalibrated"),
        "split": ("#375FB2", "s", "Split conformal"),
        "adaptive": ("#00876C", "D", "Adaptive conformal"),
    }
    colors = {
        "current": ("#58667B", "^", "Current position"),
        "point": ("#633C8E", "X", "Point forecast"),
        "oracle": ("#101E35", "*", "Oracle"),
    }
    levels = cfg["calibration"]["levels"]
    fig, axes = plt.subplots(1, len(levels), figsize=(12, 5.6), sharey=True, squeeze=False)
    fig.subplots_adjust(left=0.085, right=0.97, top=0.72, bottom=0.26, wspace=0.10)
    fig.text(
        0.045,
        0.91,
        "How often is the signal outside the window while the beam is on?",
        weight="bold",
        size=15,
        color="#112B3C",
    )
    fig.text(
        0.046,
        0.845,
        f"{src}  /  {split.upper()}     •     {focus}     •     {1000 * h / cfg['signal']['hz']:.0f} ms ahead     •     {fraction:.0%} window     •     Patient means",
        size=10,
        color="#455870",
    )
    for ax, level in zip(axes[0], levels, strict=True):
        ax.set_title(f"{level:.0%} nominal coverage", size=11, loc="left", pad=12, color="#152F42")
        ax.spines[:].set_visible(False)
        ax.set_facecolor("#F4F7FA")
        ax.tick_params(length=0, pad=6, colors="#34495E")
        ax.grid(axis="y", color="#D2DAE0", lw=0.7)
        for key, (color, marker, _) in styles.items():
            series = sorted(
                [
                    r
                    for r in all_rows
                    if r["rule"] == "limited"
                    and r["level"] == level
                    and r["method"] == key
                    and r["usable"]
                ],
                key=lambda r: r["cap"],
            )
            x = [r["efficiency"]["mean"] for r in series]
            y = [r["miss"]["mean"] if r["miss"]["mean"] is not None else np.nan for r in series]
            ax.plot(x, y, marker=marker, lw=1.6, color=color, ms=6, mec="white", mew=0.7, zorder=3)
        for key, (color, marker, _) in colors.items():
            for r in all_rows:
                if r["rule"] == key and r["usable"] is not False and r["miss"]["mean"] is not None:
                    ax.scatter(
                        r["efficiency"]["mean"],
                        r["miss"]["mean"],
                        marker=marker,
                        s=72,
                        color=color,
                        edgecolor="white",
                        linewidth=0.65,
                        zorder=4,
                    )
        ax.set_xlim(left=-0.02)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel("Beam-on time / total", labelpad=9)
    axes[0, 0].set_ylabel("Outside / beam-on time", labelpad=10)
    fig.legend(
        handles=[
            Line2D([], [], color=c, marker=m, label=label, lw=0, ms=7)
            for c, m, label in (*styles.values(), *colors.values())
        ],
        loc="lower center",
        ncols=6,
        fontsize=9,
        frameon=False,
        bbox_to_anchor=(0.5, 0.075),
    )
    fig.text(
        0.5,
        0.04,
        "Width limits vary along each curve. Zero-on risks are undefined and omitted. Research only.",
        ha="center",
        size=9,
        color="#526376",
    )
    path.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
