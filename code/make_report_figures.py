"""Draws the two figures used in the report from result files already in the repo.

Run from the code folder, after compute_overlap_aipw.py:  python make_report_figures.py
Writes to FIGURES_DIR from config.py (../report/figures):
  loco_partial_dependence.pdf   group LOCO importance and random-forest partial dependence
  propensity_overlap_aipw.pdf   TabPFN propensity overlap and the AIPW estimates
(.png copies are saved too)

Inputs (found by file name anywhere in the repo)
  eda_e8_loco_importance.csv     group LOCO importance (03_college_completion.ipynb)
  eda_e7_partial_dependence.csv  partial dependence (03_college_completion.ipynb)
  oof_tabpfn_aipw.npz            out-of-fold TabPFN propensities
  tabpfn_results.csv             TabPFN AIPW, full sample and overlap subset
  causal_summary.csv             naive, G-formula and full-sample AIPW (05_causal_inference.ipynb)
  aipw_overlap_estimates.csv     AIPW for the other four learners on the overlap subset (compute_overlap_aipw.py)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from config import FIGURES_DIR
from repo_files import find

FIG_DIR = FIGURES_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 300})
BLUE, GRAY, ORANGE = "#2a6fdb", "#7a7a7a", "#e8833a"
SIZE = (7.2, 1.42)  # sized for the 2-page report


def loco_partial_dependence():
    e8 = pd.read_csv(find("eda_e8_loco_importance.csv"))
    e7 = pd.read_csv(find("eda_e7_partial_dependence.csv"))
    sub = e8[e8.kind == "group"].sort_values("delta_logloss").reset_index(drop=True)
    fig = plt.figure(figsize=SIZE)
    gs = fig.add_gridspec(1, 4, width_ratios=[1.45, 1, 1, 1], wspace=0.42)
    ax = fig.add_subplot(gs[0])
    yp = np.arange(len(sub))
    ax.barh(yp, sub.delta_logloss, color=BLUE, alpha=0.85, height=0.6)
    ax.errorbar(sub.delta_logloss, yp, xerr=[sub.delta_logloss - sub.ci_low, sub.ci_high - sub.delta_logloss],
                fmt="none", ecolor="black", capsize=2, lw=0.8)
    ax.set_yticks(yp)
    ax.set_yticklabels([g.split(" (")[0] for g in sub.dropped])
    ax.set_xlabel("Increase in held-out log-loss")
    ax.set_title("(a) Group LOCO importance", fontsize=8, loc="left")
    labels = {"gpa": "High-school GPA", "grades8th": "8th-grade grades", "mother_educ_years": "Mother's education (yrs)"}
    for i, (col, lab) in enumerate(labels.items()):
        ax = fig.add_subplot(gs[i + 1])
        d = e7[e7.covariate == col]
        ax.plot(d.value.astype(float), d.pd_prob, color=BLUE, lw=1.5)
        ax.axhline(0.2502, color="black", lw=0.6, ls="--")  # overall completion rate
        ax.set_ylim(0.1, 0.4)
        ax.set_xlabel(lab)
        if i == 0:
            ax.set_ylabel("Avg predicted P(degree)")
            ax.set_title("(b) Partial dependence (random forest)", fontsize=8, loc="left")
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"loco_partial_dependence.{ext}", bbox_inches="tight")


def propensity_overlap_aipw():
    z = np.load(find("oof_tabpfn_aipw.npz"))
    p, a = z["propensity_raw"], z["a"]
    cs = pd.read_csv(find("causal_summary.csv")).set_index("Estimator")
    ov = pd.read_csv(find("aipw_overlap_estimates.csv")).set_index("Learner")
    tr = pd.read_csv(find("tabpfn_results.csv")).set_index("estimator")
    learners = [("Linear", "Linear (Ridge / Logit)"), ("Random forest", "Random Forest"),
                ("Gradient boosting", "Gradient Boosting"), ("Stacked ensemble", "Stacked Ensemble"), ("TabPFN", "TabPFN")]
    full = {k: (cs.loc[f"AIPW - {v}", "Estimate"], cs.loc[f"AIPW - {v}", "SE"]) for k, v in learners}
    over = {k: (ov.loc[v, "Estimate"], ov.loc[v, "SE"]) for k, v in learners if v != "TabPFN"}
    over["TabPFN"] = (tr.loc["aipw_tabpfn_overlap_0.05_0.95", "ate"], tr.loc["aipw_tabpfn_overlap_0.05_0.95", "se"])

    fig = plt.figure(figsize=SIZE)
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.25], wspace=0.55)
    # (a) propensity overlap, same layout as the overlap plot in 05_causal_inference.ipynb
    ax = fig.add_subplot(gs[0])
    bins = np.linspace(0, 1, 50)
    ax.hist(p[a == 0], bins=bins, density=True, alpha=0.5, color=GRAY, label=f"No college (A=0, n={(a == 0).sum():,})")
    ax.hist(p[a == 1], bins=bins, density=True, alpha=0.5, color=BLUE, label=f"College (A=1, n={(a == 1).sum():,})")
    ax.axvline(0.05, color="black", ls="--", lw=0.8, label="Overlap bounds (0.05, 0.95)")
    ax.axvline(0.95, color="black", ls="--", lw=0.8)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Cross-fitted TabPFN propensity score $\\hat\\pi(X)$")
    ax.set_ylabel("Density")
    ax.legend(frameon=False, fontsize=6.3, loc="upper right", bbox_to_anchor=(0.93, 1.0))
    ax.set_title("(a) Propensity score overlap (TabPFN)", fontsize=8.5, loc="left")
    # (b) effect estimates
    ax = fig.add_subplot(gs[1])
    names = [k for k, _ in learners][::-1]
    for k, nm in enumerate(names):
        for dy, (est, se), col, mk, lab in [(0.18, full[nm], GRAY, "o", "AIPW, full (n=7,426)"),
                                            (-0.18, over[nm], BLUE, "D", "AIPW, overlap (n=4,406)")]:
            ax.errorbar(est * 100, k + dy, xerr=1.96 * se * 100, fmt=mk, color=col, ms=3.2, capsize=1.8, lw=1,
                        label=lab if k == 0 else None)
    base = [("Separate-arm OLS plug-in (G-formula, Bootstrap)", "Regression (G-formula)"),
            ("Naive diff-in-means (unadjusted)", "Unadjusted difference")]
    for k, (row_name, _) in enumerate(base):
        row = cs.loc[row_name]
        ax.errorbar(row.Estimate * 100, len(names) + 0.25 + k,
                    xerr=[[100 * (row.Estimate - row.CI_Low)], [100 * (row.CI_High - row.Estimate)]],
                    fmt="s", color=ORANGE, ms=3, capsize=1.8, lw=1)
    ax.axhline(len(names) - 0.4, color="black", lw=0.4, alpha=0.3)
    ax.axvline(0, color="black", lw=0.7)
    ax.set_yticks(list(range(len(names))) + [len(names) + 0.25, len(names) + 1.25])
    ax.set_yticklabels(names + [lab for _, lab in base])
    ax.set_xlabel("Effect on % of weeks unemployed (pp, 95% CI)")
    ax.set_xlim(-4.0, 1.0)
    ax.legend(frameon=True, framealpha=1, edgecolor="white", fontsize=6.3, loc="upper right",
              handletextpad=0.3, borderaxespad=0.1)
    ax.set_title("(b) Effect of a degree on unemployment", fontsize=8.5, loc="left")
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"propensity_overlap_aipw.{ext}", bbox_inches="tight")


if __name__ == "__main__":
    loco_partial_dependence()
    propensity_overlap_aipw()
    print("Saved figures to", FIG_DIR.resolve())
