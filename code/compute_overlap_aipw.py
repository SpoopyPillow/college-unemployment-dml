"""Cross-fitted AIPW on the overlap subset for the four standard learners.

The overlap subset keeps students whose out-of-fold TabPFN propensity is in [0.05, 0.95]
(n = 4,406). The learners, preprocessing, DoubleMLIRM settings and shared folds are the
same as in 05_causal_inference.ipynb. TabPFN's own overlap estimate is already in
tabpfn_results.csv, so it is not refit here.

Run from the code folder:  python compute_overlap_aipw.py   (about 3 minutes on a laptop)
Writes aipw_overlap_estimates.csv next to causal_summary.csv.
"""
import warnings

import doubleml as dml
import numpy as np
import pandas as pd
from doubleml.utils import PSProcessorConfig
from sklearn.base import clone
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor, StackingClassifier, StackingRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from config import CAT_COVS, CLEAN_DATA_PATH, COVARIATES, FOLD_COL, N_FOLDS, OUTCOME, SEED, TREATMENT
from repo_files import find

warnings.filterwarnings("ignore")
CLIP = 0.01
LOWER, UPPER = 0.05, 0.95


# Same learner definitions as 05_causal_inference.ipynb
def with_prep(prep, estimator):
    if prep is None:
        return clone(estimator)
    return Pipeline([("prep", clone(prep)), ("model", clone(estimator))])


def make_reg_base(seed=SEED):
    return {
        "ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25))),
        "rf": RandomForestRegressor(n_estimators=200, min_samples_leaf=10, n_jobs=-1, random_state=seed),
        "gbm": GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=3, min_samples_leaf=10,
                                         subsample=0.8, random_state=seed),
    }


def make_clf_base(seed=SEED):
    return {
        "logit": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "rf": RandomForestClassifier(n_estimators=200, min_samples_leaf=10, n_jobs=-1, random_state=seed),
        "gbm": GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, max_depth=3, min_samples_leaf=10,
                                          subsample=0.8, random_state=seed),
    }


def make_learner_specs(seed=SEED, prep=None):
    reg_base, clf_base = make_reg_base(seed), make_clf_base(seed)
    raw_specs = {
        "Linear (Ridge / Logit)": (reg_base["ridge"], clf_base["logit"]),
        "Random Forest": (reg_base["rf"], clf_base["rf"]),
        "Gradient Boosting": (reg_base["gbm"], clf_base["gbm"]),
        "Stacked Ensemble": (
            StackingRegressor(estimators=list(reg_base.items()), final_estimator=RidgeCV(), cv=3, n_jobs=-1),
            StackingClassifier(estimators=list(clf_base.items()), final_estimator=LogisticRegression(max_iter=1000),
                               cv=3, n_jobs=-1),
        ),
    }
    return {name: (with_prep(prep, reg), with_prep(prep, clf)) for name, (reg, clf) in raw_specs.items()}


def main():
    path = CLEAN_DATA_PATH if CLEAN_DATA_PATH.exists() else find("nlsy97_clean.pkl")
    df = pd.read_pickle(path)
    tab = np.load(find("oof_tabpfn_aipw.npz"))
    assert (tab["fold"] == df[FOLD_COL].to_numpy()).all(), "TabPFN file and clean data are not in the same row order"
    keep = (tab["propensity_raw"] >= LOWER) & (tab["propensity_raw"] <= UPPER)
    sub = df[keep].reset_index(drop=True)
    print(f"Overlap subset: n = {len(sub):,} ({int(sub[TREATMENT].sum()):,} graduates)")

    X = pd.get_dummies(sub[COVARIATES], columns=CAT_COVS, dummy_na=True, dtype=float)
    X[OUTCOME] = sub[OUTCOME].to_numpy()
    X[TREATMENT] = sub[TREATMENT].to_numpy()
    data = dml.DoubleMLData(X, y_col=OUTCOME, d_cols=TREATMENT, force_all_x_finite="allow-nan")
    folds = sub[FOLD_COL].to_numpy()
    smpls = [(np.where(folds != k)[0], np.where(folds == k)[0]) for k in range(N_FOLDS)]

    prep = SimpleImputer(strategy="constant", fill_value=0.0, add_indicator=True)
    rows = []
    for name, (ml_g, ml_m) in make_learner_specs(seed=SEED, prep=prep).items():
        fit = dml.DoubleMLIRM(data, ml_g=ml_g, ml_m=ml_m, score="ATE", draw_sample_splitting=False,
                              ps_processor_config=PSProcessorConfig(clipping_threshold=CLIP))
        fit.set_sample_splitting(smpls)
        fit.fit()
        ci = fit.confint(level=0.95)
        rows.append({"Learner": name, "Estimate": fit.coef[0], "SE": fit.se[0],
                     "CI_Low": ci.iloc[0, 0], "CI_High": ci.iloc[0, 1], "n": len(sub)})
        print(f"{name:25s} {fit.coef[0]:.5f} (SE {fit.se[0]:.5f})")

    out = find("causal_summary.csv").parent / "aipw_overlap_estimates.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("Saved", out)


if __name__ == "__main__":
    main()
