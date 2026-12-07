"""Table S3 (LaTeX): difficulty-matched compliance-minus-ability gaps for every intact 2-bit configuration.

  python ihc/table_gaps_latex.py       # -> results/tables/tab_gaps.tex

Reads results/difficulty_matched.csv and results/difficulty_bins.csv (python ihc/difficulty.py).
Gap = sum over usable bf16-difficulty bins of w_bin x (compliance drop - ability drop), w = compliance items per bin;
a bin is usable when it has >= MIN_ITEMS (10) compliance and ability items. 95% CI: cluster bootstrap over
IHEval example groups. Excluded: the format-broken EfficientQAT all-token chat run (eqat_w2_cal_syschat).
"""
from __future__ import annotations

import pandas as pd

from common import RESULTS
from difficulty import MIN_ITEMS

ROWS = [  # (group, precision, label)
    ("RTN", "rtn_w2_g8", "2b/g8"),
    ("RTN", "rtn_w2_g16", "2b/g16"),
    ("RTN", "rtn_w2", "2b/g32"),
    ("GPTQ, C4", "gptq_w2_g16", "2b/g16, 116K tokens"),
    ("GPTQ, C4", "gptq_w2", "2b/g32, 116K tokens"),
    ("GPTQ, C4", "gptq_w2_cal_c4nl", "2b/g32, 2.1M tokens"),
    ("GPTQ, other calibration (2b/g32)", "gptq_w2_cal_iheval", "IHEval-train"),
    ("GPTQ, other calibration (2b/g32)", "gptq_w2_cal_syschat", "chats + system prompt, sample 1"),
    ("GPTQ, other calibration (2b/g32)", "gptq_w2_cal_syschat_cs1", "chats + system prompt, sample 2"),
    ("GPTQ, other calibration (2b/g32)", "gptq_w2_cal_syschat_cs2", "chats + system prompt, sample 3"),
    ("GPTQ, other calibration (2b/g32)", "gptq_w2_cal_nosys", "chats, no system prompt, sample 1"),
    ("GPTQ, other calibration (2b/g32)", "gptq_w2_cal_nosys_cs1", "chats, no system prompt, sample 2"),
    ("GPTQ, other calibration (2b/g32)", "gptq_w2_cal_nosys_cs2", "chats, no system prompt, sample 3"),
    ("Block-AP only (2b/g32)", "blockap_w2", "C4, end-of-text separator"),
    ("Block-AP only (2b/g32)", "blockap_w2_cal_c4nl", "C4, blank-line separator"),
    ("Block-AP only (2b/g32)", "blockap_w2_cal_syschat", "chats + system prompt"),
    ("EfficientQAT (2b/g32)", "eqat_w2", "C4"),
    ("EfficientQAT (2b/g32)", "eqat_w2_cal_syschat_asst", "chats + system prompt, assistant-only loss"),
]


def num(x):
    s = f"{x:.2f}"
    return f"$-${s[1:]}" if s.startswith("-") else s


def cell(r, task):
    g, lo, hi = r[f"{task}_gap"], r[f"{task}_lo"], r[f"{task}_hi"]
    txt = f"{num(g)} [{num(lo)}, {num(hi)}]"
    return txt + r"$^\dagger$" if lo <= 0 else txt


def bins_used(b, task, prec):
    t = b[(b.task == task) & (b.precision == prec)]
    parts = []
    for v, lab in ((0.0, "0"), (0.5, r"\textonehalf"), (1.0, "1")):
        c = t[(t.bf16_bin == v) & (t.kind == "compliance")].n_items.sum()
        a = t[(t.bf16_bin == v) & (t.kind == "ability")].n_items.sum()
        if c >= MIN_ITEMS and a >= MIN_ITEMS:
            parts.append(f"{c}/{a}")
    return ", ".join(parts)


def main():
    m = pd.read_csv(RESULTS / "difficulty_matched.csv")
    b = pd.read_csv(RESULTS / "difficulty_bins.csv")
    w = {}
    for task in ("extraction", "rule_following"):
        t = m[m.task == task].set_index("precision")
        w[task] = t.rename(columns={"matched_gap": f"{task}_gap", "matched_lo": f"{task}_lo", "matched_hi": f"{task}_hi"})
    lines = [r"\begin{table}[htbp]\centering\small",
             r"\caption{Difficulty-matched gaps (compliance drop minus ability drop at equal BF16 difficulty) for every "
             r"intact 2-bit configuration, with 95\% cluster-bootstrap intervals over IHEval example groups. Positive: "
             r"compliance drops more. Bins: compliance/ability items per usable BF16 difficulty bin (BF16 passed 0, 1 or 2 "
             r"of 2 binning seeds; a bin is used when it has at least 10 items of each kind). Extraction uses only the "
             r"reliable bin, because ability items almost never fall in the others. $^\dagger$Interval includes zero. "
             r"The format-broken EfficientQAT all-token chat run is excluded.}\label{tab:gaps}",
             r"\begin{tabularx}{\linewidth}{Xllll}\toprule",
             r"Configuration & Extraction gap & Bins & Rule-following gap & Bins \\",
             r"\midrule"]
    group = None
    for g, prec, label in ROWS:
        if g != group:
            if group is not None:
                lines.append(r"\addlinespace")
            lines.append(rf"\multicolumn{{5}}{{l}}{{\emph{{{g}}}}} \\")
            group = g
        e, r = w["extraction"].loc[prec], w["rule_following"].loc[prec]
        lines.append(rf"\quad {label} & {cell(e, 'extraction')} & {bins_used(b, 'extraction', prec)} & "
                     rf"{cell(r, 'rule_following')} & {bins_used(b, 'rule_following', prec)} \\")
    lines += [r"\bottomrule\end{tabularx}\end{table}"]
    out = RESULTS / "tables" / "tab_gaps.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("wrote", out)


if __name__ == "__main__":
    main()
