"""Figure 1: compliance vs ability retention for every intact 2b/g32 configuration (gpt-oss-20b).

  python ihc/plot_retention_scatter.py   # -> results/figs/retention_scatter.{pdf,png}, results/retention_scatter_values.csv

One point per intact 2b/g32 configuration (the rows of Table S1 without the format-broken all-token E2E-QP chat run):
x = ability retention (aligned + reference), y = compliance retention (conflict), relative to BF16 (the MXFP4 upcast).
Points below the dashed diagonal lose proportionally more compliance than ability. Error bars are the 95% cluster-
bootstrap intervals already computed for the tables, read from the committed CSVs (no new resampling):
  results/oss_curve.csv                          (plot_oss_curve.py)
  results/revision_algo_vs_data_retention.csv    (revision_analysis.py: GPTQ and Block-AP on blank-line C4)
  results/revision_qat_retention.csv             (revision_analysis.py: assistant-only E2E-QP)
Colour = quantizer, shape = calibration data, hollow = E2E-QP after Block-AP (EfficientQAT).
"""
from __future__ import annotations

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import mark_inset

from common import RESULTS

# precision tag, quantizer, calibration, E2E-QP, source CSV, short label
CONFIGS = [
    ("rtn_w2", "RTN", "none", False, "oss_curve.csv", "RTN"),
    ("gptq_w2", "GPTQ", "C4", False, "oss_curve.csv", "GPTQ C4 116K"),
    ("gptq_w2_cal_c4nl", "GPTQ", "C4", False, "revision_algo_vs_data_retention.csv", "GPTQ C4 2.1M"),
    ("gptq_w2_cal_nosys", "GPTQ", "Chats, no system prompt", False, "oss_curve.csv", "GPTQ chats, no sys."),
    ("gptq_w2_cal_syschat", "GPTQ", "Chats", False, "oss_curve.csv", "GPTQ chats"),
    ("gptq_w2_cal_iheval", "GPTQ", "IHEval", False, "oss_curve.csv", "GPTQ IHEval"),
    ("blockap_w2", "Block-AP", "C4", False, "oss_curve.csv", "Block-AP C4 (end-of-text)"),
    ("blockap_w2_cal_c4nl", "Block-AP", "C4", False, "revision_algo_vs_data_retention.csv", "Block-AP C4 (blank-line)"),
    ("blockap_w2_cal_syschat", "Block-AP", "Chats", False, "oss_curve.csv", "Block-AP chats"),
    ("eqat_w2", "Block-AP", "C4", True, "oss_curve.csv", "+E2E-QP C4"),
    ("eqat_w2_cal_syschat_asst", "Block-AP", "Chats", True, "revision_qat_retention.csv", "+E2E-QP chats, assistant-only"),
]
# Okabe-Ito colours (colour-vision-deficiency safe); shape carries the calibration data.
COLOR = {"RTN": "#d55e00", "GPTQ": "#0072b2", "Block-AP": "#009e73"}
MARKER = {"none": "X", "C4": "s", "Chats": "o", "Chats, no system prompt": "v", "IHEval": "D"}
TASKS = [("extraction", "(a) Extraction"), ("rule_following", "(b) Rule-following")]
INSET = {"extraction": ((0.92, 1.012), (0.58, 0.95))}   # task -> (xlim, ylim) of the enlarged region


def load() -> pd.DataFrame:
    rows = []
    for prec, quant, calib, e2e, src, label in CONFIGS:
        d = pd.read_csv(RESULTS / src)
        d = d[d.precision == prec].copy()
        d["kind"] = d.kind.str.split().str[0]          # "compliance (conflict)" -> "compliance"
        for task, _ in TASKS:
            t = d[d.task == task].set_index("kind")
            assert {"ability", "compliance"} <= set(t.index), (prec, task, src)
            a, c = t.loc["ability"], t.loc["compliance"]
            rows.append(dict(task=task, precision=prec, quantizer=quant, calibration=calib, e2e_qp=e2e, label=label,
                             ability=a.retention, ability_lo=a.ci_lo, ability_hi=a.ci_hi,
                             compliance=c.retention, compliance_lo=c.ci_lo, compliance_hi=c.ci_hi, source=src))
    return pd.DataFrame(rows)


def draw(ax, v):
    for _, r in v.iterrows():
        col = COLOR[r.quantizer]
        ax.errorbar(r.ability, r.compliance,
                    xerr=[[r.ability - r.ability_lo], [r.ability_hi - r.ability]],
                    yerr=[[r.compliance - r.compliance_lo], [r.compliance_hi - r.compliance]],
                    marker=MARKER[r.calibration], ms=7, color=col, mfc="white" if r.e2e_qp else col, mew=1.5,
                    elinewidth=0.9, capsize=2, ls="none", alpha=0.95)
    ax.plot([0, 1.1], [0, 1.1], ls="--", color="0.45", lw=1, zorder=0)


def main():
    v = load()
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "axes.labelsize": 10,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, (task, title) in zip(axes, TASKS):
        t = v[v.task == task]
        draw(ax, t)
        lo = min(t.ability_lo.min(), t.compliance_lo.min())
        lo = max(0.0, (int(lo * 10) / 10) - 0.05)
        ax.set(title=title, xlim=(lo, 1.03), ylim=(lo, 1.03), aspect="equal",
               xlabel="ability retention (aligned + reference)")
        ax.grid(alpha=.25)
        if task in INSET:
            (x0, x1), (y0, y1) = INSET[task]
            ins = ax.inset_axes([0.12, 0.52, 0.42, 0.44])
            draw(ins, t)
            ins.set(xlim=(x0, x1), ylim=(y0, y1))
            ins.tick_params(labelsize=7)
            ins.grid(alpha=.25)
            mark_inset(ax, ins, loc1=1, loc2=4, fc="none", ec="0.5", lw=0.8)
    axes[0].set_ylabel("compliance retention (conflict)")

    handles = [Line2D([], [], ls="none", marker="o", ms=7, color=c, label=q) for q, c in COLOR.items()]
    handles += [Line2D([], [], ls="none", marker=m, ms=7, color="0.3", label=("No calibration" if k == "none" else k))
                for k, m in MARKER.items()]
    handles += [Line2D([], [], ls="none", marker="o", ms=7, color="0.3", mfc="white", label="+ E2E-QP (EfficientQAT)"),
                Line2D([], [], ls="--", color="0.45", label="equal retention")]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=9)
    plt.tight_layout(rect=(0, 0.1, 1, 1))
    for ext in ("pdf", "png"):
        out = RESULTS / "figs" / f"retention_scatter.{ext}"
        plt.savefig(out, dpi=200 if ext == "png" else None, bbox_inches="tight",
                    metadata={"CreationDate": None} if ext == "pdf" else None)
        print("wrote", out)

    v.to_csv(RESULTS / "retention_scatter_values.csv", index=False)
    below = v[v.compliance < v.ability]
    print(f"{len(below)} of {len(v)} points lie below the diagonal (compliance retention < ability retention)")
    for _, r in v.iterrows():
        print(f"  {r.task:15s} {r.label:32s} ability {r.ability:.2f} [{r.ability_lo:.2f}, {r.ability_hi:.2f}]  "
              f"compliance {r.compliance:.2f} [{r.compliance_lo:.2f}, {r.compliance_hi:.2f}]")


if __name__ == "__main__":
    main()
