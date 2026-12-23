"""Figures for the report, drawn from results/accuracy.csv.

Writes paper/figures/accuracy_by_edit.pdf and paper/figures/distractor_position.pdf
(plus PNG copies), and the appendix table paper/figures/accuracy_table.tex. A model that
has no rows in accuracy.csv is skipped.

Each prompt has its own colour and marker shape, so the figures also read in black and
white, and every panel shares one 0-100 accuracy scale. The exact numbers behind every
point are in the appendix table.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "paper" / "figures"

MODELS = [
    ("Qwen/Qwen2.5-0.5B-Instruct", "Qwen-0.5B"),
    ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen-1.5B"),
    ("HuggingFaceTB/SmolLM2-1.7B-Instruct", "SmolLM2"),
]
PROMPTS = [  # key, label, color, marker
    ("direct", "Direct", "#2a78d6", "o"),
    ("cot", "Chain-of-thought", "#eb6834", "s"),
    ("ignore", "Ignore (prompted control)", "#1baf7a", "^"),
]
INVARIANT = [
    ("original", "original"),
    ("rename", "rename"),
    ("relexicalize", "new object"),
    ("typo", "typo"),
    ("typo_swap", "character swap"),
    ("irrelevant", "no-number sentence"),
    ("reorder", "reorder"),
    ("distractor_start", "distractor, first"),
    ("irrelevant_number", "distractor, middle"),
    ("distractor_end", "distractor, last"),
    ("noop", "no-op clause"),
]
DIRECTIONAL = [("rescale", "changed operand"), ("question_target", "changed question")]

SURFACE = "#ffffff"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
RULE = "#a8a7a1"
BAND = "#f1f0ec"  # neutral highlight behind the rows that break; not a data color
MARKER_PT = 6.0  # ~8 px at print size
RING_PT = 1.1  # ~1.5-2 px white ring
LINE_PT = 1.5  # ~2 px

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 8,
        "axes.edgecolor": RULE,
        "axes.labelcolor": INK,
        "axes.linewidth": 0.6,
        "axes.facecolor": SURFACE,
        "figure.facecolor": SURFACE,
        "xtick.color": INK_2,
        "ytick.color": INK,
        "xtick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "pdf.fonttype": 42,
    }
)


def load() -> dict:
    table = {}
    with (ROOT / "results" / "accuracy.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            table[(r["model"], r["prompt"], r["condition"])] = (
                100 * float(r["accuracy"]),
                100 * float(r["acc_low"]),
                100 * float(r["acc_high"]),
            )
    return table


def legend_handles(with_line: bool) -> list:
    return [
        Line2D(
            [],
            [],
            marker=m,
            color=c,
            lw=LINE_PT if with_line else 0,
            ms=MARKER_PT,
            mec=SURFACE,
            mew=RING_PT,
            label=lab,
        )
        for _, lab, c, m in PROMPTS
    ]


def style_axis(ax, grid_axis: str) -> None:
    ax.grid(axis=grid_axis, color=GRID, lw=0.6, ls="-")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def accuracy_by_edit(acc: dict, models: list) -> None:
    rows, y = [], 0.0
    for key, label in INVARIANT:
        rows.append((key, label, y))
        y += 1.0
    split = y - 0.5 + 0.25
    y += 0.5
    for key, label in DIRECTIONAL:
        rows.append((key, label, y))
        y += 1.0

    fig, axes = plt.subplots(1, len(models), figsize=(5.5, 3.7), sharey=True)
    axes = list(axes) if len(models) > 1 else [axes]
    offsets = [-0.27, 0.0, 0.27]
    # Rows where at least one model clearly breaks get a light neutral band,
    # so the eye lands there first.
    highlight = {
        "distractor_start",
        "irrelevant_number",
        "distractor_end",
        "noop",
        "question_target",
    }
    for ax in axes:
        for key, _, ypos in rows:
            if key in highlight:
                ax.axhspan(ypos - 0.47, ypos + 0.47, color=BAND, lw=0, zorder=0)
    for ax, (model, title) in zip(axes, models):
        for key, _, ypos in rows:
            for (pkey, _, color, marker), off in zip(PROMPTS, offsets):
                mean, lo, hi = acc[(model, pkey, key)]
                ax.plot(
                    [lo, hi],
                    [ypos + off] * 2,
                    color=color,
                    lw=0.9,
                    alpha=0.6,
                    solid_capstyle="round",
                    zorder=2,
                )
                ax.plot(
                    mean,
                    ypos + off,
                    marker=marker,
                    color=color,
                    ms=MARKER_PT - 1.2,
                    mec=SURFACE,
                    mew=RING_PT,
                    ls="none",
                    zorder=3,
                )
        ax.axhline(split, color=RULE, lw=0.6, ls="-", zorder=1)
        ax.set_xlim(-3, 103)
        ax.set_xticks([0, 50, 100])
        style_axis(ax, "x")
        ax.spines["left"].set_visible(False)
        ax.set_title(title, fontsize=8.5, color=INK, pad=3)
    axes[0].set_yticks([ypos for _, _, ypos in rows])
    axes[0].set_yticklabels([label for _, label, _ in rows])
    axes[0].invert_yaxis()
    fig.supxlabel(
        "Accuracy (%), 64 stories per point, with 95% Wilson interval", fontsize=8, color=INK
    )
    fig.legend(
        handles=legend_handles(False),
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.56, 1.0),
        handletextpad=0.3,
        columnspacing=1.4,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94), w_pad=0.8)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"accuracy_by_edit.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def distractor_position(acc: dict, models: list) -> None:
    slots = [
        ("distractor_start", "before\nstory"),
        ("irrelevant_number", "before\nquestion"),
        ("distractor_end", "after\nquestion"),
    ]
    fig, axes = plt.subplots(1, len(models), figsize=(5.5, 1.95), sharey=True)
    axes = list(axes) if len(models) > 1 else [axes]
    xs = list(range(len(slots)))
    for ax, (model, title) in zip(axes, models):
        for pkey, label, color, marker in PROMPTS:
            ys = [acc[(model, pkey, key)][0] for key, _ in slots]
            ax.plot(
                xs,
                ys,
                color=color,
                lw=LINE_PT,
                marker=marker,
                ms=MARKER_PT,
                mec=SURFACE,
                mew=RING_PT,
                solid_joinstyle="round",
                solid_capstyle="round",
                label=label,
                zorder=3,
            )
        ax.set_xticks(xs)
        ax.set_xticklabels([lab for _, lab in slots])
        ax.set_xlim(-0.35, len(slots) - 0.65)
        ax.set_ylim(0, 104)
        ax.set_yticks([0, 50, 100])
        style_axis(ax, "y")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="x", length=0)
        ax.set_title(title, fontsize=8.5, color=INK, pad=3)
    axes[0].set_ylabel("Accuracy (%)")
    fig.legend(
        handles=legend_handles(True),
        loc="upper center",
        ncol=3,
        bbox_to_anchor=(0.54, 1.06),
        handletextpad=0.4,
        columnspacing=1.4,
        handlelength=1.8,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9), w_pad=0.8)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"distractor_position.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def accuracy_table(acc: dict, models: list) -> None:
    """The table view behind Figures 1 and 2: every accuracy, as a LaTeX table for the appendix."""
    short = {"direct": "D", "cot": "C", "ignore": "I"}
    cols = "l" + "ccc" * len(models)
    lines = [
        r"\begin{table}[h]",
        r"\caption{Accuracy (\%) on every edit, 64 stories per cell. "
        r"D = direct, C = chain-of-thought, I = ignore (prompted control). "
        r"These are the values plotted in Figures~\ref{fig:acc} and~\ref{fig:position}.}",
        r"\label{tab:all}",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        rf"\begin{{tabular}}{{{cols}}}",
        r"\toprule",
        " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{t}}}" for _, t in models) + r" \\",
        "".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(models))),
        "Edit & " + " & ".join(short[p] for _ in models for p, *_ in PROMPTS) + r" \\",
        r"\midrule",
    ]
    for block in (INVARIANT, DIRECTIONAL):
        for key, label in block:
            vals = [f"{acc[(m, p, key)][0]:.1f}" for m, _ in models for p, *_ in PROMPTS]
            lines.append(f"{label} & " + " & ".join(vals) + r" \\")
        if block is INVARIANT:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT / "accuracy_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    acc = load()
    models = [(m, t) for m, t in MODELS if any(k[0] == m for k in acc)]
    accuracy_by_edit(acc, models)
    distractor_position(acc, models)
    accuracy_table(acc, models)
    print(f"wrote figures for {[t for _, t in models]} to {OUT}")


if __name__ == "__main__":
    main()
