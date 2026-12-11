"""TabPFN inside cross-fitted AIPW for the college -> unemployment question.
"""

from __future__ import anntations

import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss, root_mean_squared_error
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import doubleml as dml
from doubleml.utils import PSProcessorConfig

from config import (
    CAT_COVS,
    CLEAN_DATA_PATH,
    COVARIATES,
    EXTRA_PROP_OUTCOMES,
    EXTRA_WEEKS_OUTCOMES,
    FOLD_COL,
    KEEP_COLS,
    N_FOLDS,
    NUM_COVS,
    OUTCOME,
    RAW_DATA_PATH,
    SEED,
    TREATMENT,
)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FIGURES_DIR = ROOT / "report" / "figures"
CLEAN_PATH = DATA_DIR / "nlsy97_clean.pkl"
RESULTS_PATH = DATA_DIR / "member3_aipw_results.csv"
INVALID_LABELS = ["Invalid Skip", "Non-interview", "Unknown", ""]
CLIP = 0.01
Z95 = float(norm.ppf(0.975))


def build_analysis_sample(seed: int = SEED, n_folds: int = N_FOLDS) -> pd.DataFrame:
    """Same cleaning and shared folds as ``01_preprocessing.ipynb``."""
    raw = pd.read_csv(DATA_DIR / RAW_DATA_PATH.name)
    clean = raw[KEEP_COLS].replace(INVALID_LABELS, np.nan)
    n_missing_y = int(clean[OUTCOME].isna().sum())
    dropped_rate = float(clean.loc[clean[OUTCOME].isna(), TREATMENT].mean())
    clean = clean.dropna(subset=[OUTCOME, TREATMENT]).copy().reset_index(drop=True)
    clean[TREATMENT] = clean[TREATMENT].astype(int)
    clean[OUTCOME] = clean[OUTCOME].astype(float)

    splitter = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    clean[FOLD_COL] = -1
    for fold_id, (_, test_idx) in enumerate(splitter.split(clean, clean[TREATMENT])):
        clean.loc[test_idx, FOLD_COL] = fold_id
    if (clean[FOLD_COL] < 0).any():
        raise RuntimeError("Shared fold assignment left some rows unassigned.")

    clean.attrs["n_missing_y"] = n_missing_y
    clean.attrs["college_rate_missing_y"] = dropped_rate
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    clean.to_pickle(CLEAN_PATH)
    return clean


def load_analysis_sample() -> pd.DataFrame:
    path = CLEAN_PATH if CLEAN_PATH.exists() else Path(CLEAN_DATA_PATH)
    if not path.exists():
        return build_analysis_sample()
    return pd.read_pickle(path)


def _category_codes(series: pd.Series) -> np.ndarray:
    levels = sorted(series.dropna().unique().tolist())
    mapping = {level: i for i, level in enumerate(levels)}
    return series.map(mapping).to_numpy(dtype=float)


def tabpfn_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[int]]:
    """Raw numeric columns plus integer codes for categoricals. No one-hot, no scaling."""
    columns = [df[name].to_numpy(dtype=float) for name in NUM_COVS]
    cat_idx = []
    for name in CAT_COVS:
        cat_idx.append(len(columns))
        columns.append(_category_codes(df[name]))
    return np.column_stack(columns), cat_idx


def linear_matrix(df: pd.DataFrame) -> np.ndarray:
    """One-hot categoricals, with a column for missing. Numeric NaNs are left for the imputer."""
    numeric = df[NUM_COVS].apply(pd.to_numeric, errors="coerce")
    categorical = pd.get_dummies(df[CAT_COVS].astype("object").fillna("Missing"), dtype=float)
    return np.column_stack([numeric.to_numpy(dtype=float), categorical.to_numpy(dtype=float)])


def shared_splits(fold_ids: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Train/test indices from the fold column written by preprocessing."""
    fold_ids = np.asarray(fold_ids)
    splits = []
    for fold_id in np.sort(np.unique(fold_ids)):
        test = np.flatnonzero(fold_ids == fold_id)
        train = np.flatnonzero(fold_ids != fold_id)
        if len(test) == 0 or len(train) == 0:
            continue
        splits.append((train, test))
    if len(splits) < 2:
        raise ValueError("Need at least two non-empty folds.")
    return splits


class TabPFNPropensity(ClassifierMixin, BaseEstimator):
    """Unfitted wrapper. DoubleML clones it and fits a fresh copy on each training fold."""

    def __init__(
        self,
        categorical_features_indices=None,
        device="cpu",
        random_state=SEED,
        n_estimators=4,
        model_version="v2",
    ):
        self.categorical_features_indices = categorical_features_indices
        self.device = device
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.model_version = model_version

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.model_ = _fit_tabpfn("classifier", self.get_params(), X, y)
        self.classes_ = np.asarray(self.model_.classes_)
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(np.asarray(X, dtype=float))

    def predict(self, X):
        return self.model_.predict(np.asarray(X, dtype=float))


class TabPFNOutcome(RegressorMixin, BaseEstimator):
    """Unfitted outcome wrapper. ``predict`` returns a continuous mean, not a probability."""

    def __init__(
        self,
        categorical_features_indices=None,
        device="cpu",
        random_state=SEED,
        n_estimators=4,
        model_version="v2",
        presets="zero_inflated",
    ):
        self.categorical_features_indices = categorical_features_indices
        self.device = device
        self.random_state = random_state
        self.n_estimators = n_estimators
        self.model_version = model_version
        # About 37% of prop_Unemployed is exactly zero. This preset keeps the
        # point mass at zero instead of spreading it through a plain squared-error fit.
        self.presets = presets

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.model_ = _fit_tabpfn("regressor", self.get_params(), X, y)
        return self

    def predict(self, X):
        return np.asarray(self.model_.predict(np.asarray(X, dtype=float)), dtype=float)


def _configure_ssl() -> None:
    """Python.org macOS installs often have no CA bundle until certifi is set."""
    try:
        import certifi
    except ImportError:
        return
    cafile = certifi.where()
    os.environ.setdefault("SSL_CERT_FILE", cafile)
    os.environ.setdefault("REQUESTS_CA_BUNDLE", cafile)
    os.environ.setdefault("CURL_CA_BUNDLE", cafile)


def _fit_tabpfn(kind: str, params: dict, X, y):
    """Fit TabPFN v2. Those weights are already cached on this machine."""
    _configure_ssl()
    model = _tabpfn_estimator(kind, params)
    model.fit(X, y)
    return model


def _tabpfn_estimator(kind: str, params: dict):
    if kind == "classifier":
        from tabpfn import TabPFNClassifier as Estimator
    else:
        from tabpfn import TabPFNRegressor as Estimator

    kwargs = {
        "device": params["device"],
        "random_state": params["random_state"],
        "n_estimators": params["n_estimators"],
        "categorical_features_indices": params["categorical_features_indices"],
    }
    if params.get("presets"):
        kwargs["presets"] = params["presets"]
    version_name = params["model_version"]
    if hasattr(Estimator, "create_default_for_version"):
        from tabpfn.constants import ModelVersion

        version = {"v2": ModelVersion.V2}.get(version_name, ModelVersion.V2)
        return Estimator.create_default_for_version(version, **kwargs)
    return Estimator(**kwargs)


def make_learners(
    kind: str,
    cat_idx=None,
    device="cpu",
    n_estimators=4,
    model_version="v2",
    presets="zero_inflated",
):
    if kind == "tabpfn":
        common = dict(
            categorical_features_indices=cat_idx,
            device=device,
            random_state=SEED,
            n_estimators=n_estimators,
            model_version=model_version,
        )
        return TabPFNOutcome(**common, presets=presets), TabPFNPropensity(**common)
    if kind == "linear":
        propensity = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=2000, random_state=SEED),
        )
        outcome = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            Ridge(alpha=1.0),
        )
        return outcome, propensity
    raise ValueError("kind must be 'tabpfn' or 'linear'.")


def _vector(values, n_rep=0, treat=0) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        return arr[:, n_rep]
    return arr[:, n_rep, treat]


def aipw_from_nuisance(y, a, g0, g1, propensity, clip: float = CLIP) -> dict:
    """Manual AIPW, same score as HW6 ``aipw_summary``, for a continuous outcome."""
    y = np.asarray(y, dtype=float)
    a = np.asarray(a, dtype=float)
    propensity = np.asarray(propensity, dtype=float)
    e = np.clip(propensity, clip, 1.0 - clip)
    score = (g1 - g0) + a * (y - g1) / e - (1.0 - a) * (y - g0) / (1.0 - e)
    estimate = float(score.mean())
    se = float(score.std(ddof=1) / np.sqrt(len(y)))
    return {
        "estimate": estimate,
        "se": se,
        "lower": estimate - Z95 * se,
        "upper": estimate + Z95 * se,
        "n_clipped": int(np.sum((propensity < clip) | (propensity > 1.0 - clip))),
        "score": score,
    }


def fit_doubleml(X, y, a, fold_ids, ml_g, ml_m, clip: float = CLIP):
    frame = pd.DataFrame(np.asarray(X, dtype=float), columns=[f"x{i}" for i in range(X.shape[1])])
    frame["y"] = np.asarray(y, dtype=float)
    frame["a"] = np.asarray(a, dtype=int)
    data = dml.DoubleMLData(frame, y_col="y", d_cols="a", force_all_x_finite="allow-nan")
    model = dml.DoubleMLIRM(
        data,
        ml_g=clone(ml_g),
        ml_m=clone(ml_m),
        n_folds=len(np.unique(fold_ids)),
        score="ATE",
        ps_processor_config=PSProcessorConfig(clipping_threshold=clip),
    )
    model.set_sample_splitting(shared_splits(fold_ids))
    model.fit()
    return model


def nuisance_arrays(model) -> dict[str, np.ndarray]:
    raw = _vector(model.raw_propensity)
    used = _vector(model.predictions["ml_m"])
    return {
        "g0": _vector(model.predictions["ml_g0"]),
        "g1": _vector(model.predictions["ml_g1"]),
        "propensity_raw": raw,
        "propensity_used": used,
    }


def _metric_finite(y_true, y_pred, fn) -> float:
    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    ok = np.isfinite(y_true) & np.isfinite(y_pred)
    if ok.sum() == 0:
        return np.nan
    return float(fn(y_true[ok], y_pred[ok]))


def nuisance_loss(model) -> dict[str, float]:
    """Held-out RMSE for the two outcome arms and log-loss for the propensity."""

    def rmse(y_true, y_pred):
        return _metric_finite(y_true, y_pred, root_mean_squared_error)

    def propensity_log_loss(y_true, y_pred):
        return _metric_finite(
            y_true,
            y_pred,
            lambda yt, yp: log_loss(yt, np.clip(yp, 1e-6, 1 - 1e-6), labels=[0, 1]),
        )

    g0 = model.evaluate_learners(learners=["ml_g0"], metric=rmse)["ml_g0"][0, 0]
    g1 = model.evaluate_learners(learners=["ml_g1"], metric=rmse)["ml_g1"][0, 0]
    propensity = model.evaluate_learners(learners=["ml_m"], metric=propensity_log_loss)["ml_m"][0, 0]
    return {"rmse_m0": float(g0), "rmse_m1": float(g1), "logloss_e": float(propensity)}


def summarize_fit(model, y, a, label: str, outcome: str) -> dict:
    ci = model.confint(level=0.95)
    nuis = nuisance_arrays(model)
    manual = aipw_from_nuisance(y, a, nuis["g0"], nuis["g1"], nuis["propensity_raw"])
    losses = nuisance_loss(model)
    row = {
        "estimator": label,
        "outcome": outcome,
        "n": int(len(y)),
        "n_treated": int(np.sum(np.asarray(a) == 1)),
        "ate": float(np.asarray(model.coef).ravel()[0]),
        "se": float(np.asarray(model.se).ravel()[0]),
        "lower": float(ci.iloc[0, 0]),
        "upper": float(ci.iloc[0, 1]),
        "manual_ate": manual["estimate"],
        "manual_se": manual["se"],
        "n_clipped": manual["n_clipped"],
        "gformula": float(np.mean(nuis["g1"] - nuis["g0"])),
        "ipw": float(
            np.mean(
                a * y / np.clip(nuis["propensity_raw"], CLIP, 1 - CLIP)
                - (1 - a) * y / (1 - np.clip(nuis["propensity_raw"], CLIP, 1 - CLIP))
            )
        ),
        **losses,
    }
    return row, nuis


def naive_difference(y, a) -> dict:
    y = np.asarray(y, dtype=float)
    a = np.asarray(a, dtype=int)
    y1, y0 = y[a == 1], y[a == 0]
    estimate = float(y1.mean() - y0.mean())
    se = float(np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0)))
    return {
        "estimator": "naive_difference",
        "ate": estimate,
        "se": se,
        "lower": estimate - Z95 * se,
        "upper": estimate + Z95 * se,
        "n": int(len(y)),
        "n_treated": int(a.sum()),
    }


def outcome_profile(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """H1: unemployment, the five labor-force shares, and weeks observed, by college."""
    y = df[OUTCOME]
    a = df[TREATMENT]
    rows = []
    for label, mask in (("overall", np.ones(len(df), dtype=bool)), ("A=0", a == 0), ("A=1", a == 1)):
        values = y[mask]
        rows.append(
            {
                "group": label,
                "n": int(mask.sum()),
                "mean": float(values.mean()),
                "median": float(values.median()),
                "iqr": float(values.quantile(0.75) - values.quantile(0.25)),
                "pct_zero": float((values == 0).mean()),
                "p90": float(values.quantile(0.90)),
                "max": float(values.max()),
            }
        )
    by_group = pd.DataFrame(rows).set_index("group")

    share_rows = []
    for label, mask in (("A=0", a == 0), ("A=1", a == 1)):
        row = {"group": label, "n": int(mask.sum())}
        for col in EXTRA_PROP_OUTCOMES:
            row[col] = float(df.loc[mask, col].mean())
        weeks = df.loc[mask, EXTRA_WEEKS_OUTCOMES].sum(axis=1)
        row["mean_total_weeks"] = float(weeks.mean())
        row["median_total_weeks"] = float(weeks.median())
        row["pct_zero_weeks"] = float((weeks == 0).mean())
        share_rows.append(row)
    shares = pd.DataFrame(share_rows).set_index("group")
    return {"unemployment": by_group, "labor_shares": shares}


def save_outcome_figure(df: pd.DataFrame, path: Path | None = None) -> Path:
    import matplotlib.pyplot as plt

    path = path or (FIGURES_DIR / "h1_unemployment_by_college.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    labels = {0: "No college", 1: "College"}
    colors = {0: "#BD6838", 1: "#28657A"}
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3))
    bins = np.linspace(0, min(0.4, float(df[OUTCOME].max())), 28)
    for arm in (0, 1):
        values = df.loc[df[TREATMENT] == arm, OUTCOME]
        axes[0].hist(
            values,
            bins=bins,
            density=True,
            histtype="step",
            linewidth=1.8,
            label=f"{labels[arm]} ({(values == 0).mean():.0%} zero)",
            color=colors[arm],
        )
    axes[0].set_xlabel("Proportion of weeks unemployed")
    axes[0].set_ylabel("Density")
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].set_title("Outcome by college completion")

    box_data = [df.loc[df[TREATMENT] == arm, OUTCOME] for arm in (0, 1)]
    bp = axes[1].boxplot(box_data, tick_labels=["No college", "College"], showfliers=False, patch_artist=True)
    for patch, arm in zip(bp["boxes"], (0, 1)):
        patch.set_facecolor(colors[arm])
        patch.set_alpha(0.7)
    axes[1].set_ylabel("Proportion of weeks unemployed")
    axes[1].set_title("Center and spread")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def participation_ratio(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Unemployed weeks / (unemployed + employed). Undefined when both are zero."""
    unemployed = df["weeks_Unemployed"]
    employed = df["weeks_Employed"]
    denom = unemployed + employed
    defined = denom.gt(0) & denom.notna()
    ratio = pd.Series(np.nan, index=df.index, dtype=float)
    ratio.loc[defined] = (unemployed.loc[defined] / denom.loc[defined]).to_numpy()
    return ratio, defined


def fit_outcome(df: pd.DataFrame, y: pd.Series, outcome_name: str, kind: str, **learner_kwargs) -> tuple[dict, dict]:
    mask = y.notna().to_numpy()
    sample = df.loc[mask].reset_index(drop=True)
    outcome = y.loc[mask].to_numpy(dtype=float)
    treatment = sample[TREATMENT].to_numpy(dtype=int)
    folds = sample[FOLD_COL].to_numpy()
    if kind == "tabpfn":
        X, cat_idx = tabpfn_matrix(sample)
        ml_g, ml_m = make_learners("tabpfn", cat_idx=cat_idx, **learner_kwargs)
    else:
        X = linear_matrix(sample)
        ml_g, ml_m = make_learners("linear")
    model = fit_doubleml(X, outcome, treatment, folds, ml_g, ml_m)
    row, nuis = summarize_fit(model, outcome, treatment, f"aipw_{kind}", outcome_name)
    row["n_dropped_undefined"] = int((~mask).sum())
    return row, nuis


def low_propensity_profile(df: pd.DataFrame, propensity: np.ndarray, threshold: float = 0.05) -> pd.DataFrame:
    """Who has almost no chance of college. This is the positivity problem."""
    low = np.asarray(propensity) < threshold
    columns = [
        "gpa",
        "asvab_mv_pct",
        "parinc",
        "grades8th",
        "father_educ_years",
        "mother_educ_years",
        "hsprog",
    ]
    rows = []
    for label, mask in ((f"e(X) < {threshold}", low), (f"e(X) >= {threshold}", ~low)):
        rows.append(
            {
                "group": label,
                "n": int(mask.sum()),
                "college_rate": float(df.loc[mask, TREATMENT].mean()),
                **{name: float(df.loc[mask, name].mean()) for name in columns},
            }
        )
    return pd.DataFrame(rows).set_index("group")


def overlap_table(propensity: np.ndarray, treatment: np.ndarray) -> pd.DataFrame:
    rows = []
    for arm, label in ((0, "A=0"), (1, "A=1")):
        values = propensity[np.asarray(treatment) == arm]
        qs = np.quantile(values, [0, 0.01, 0.05, 0.5, 0.95, 0.99, 1])
        rows.append(
            {
                "group": label,
                "n": int(len(values)),
                "min": qs[0],
                "p01": qs[1],
                "p05": qs[2],
                "p50": qs[3],
                "p95": qs[4],
                "p99": qs[5],
                "max": qs[6],
                "n_below_0.05": int(np.sum(values < 0.05)),
                "n_above_0.95": int(np.sum(values > 0.95)),
            }
        )
    return pd.DataFrame(rows).set_index("group")


def smoke_tabpfn(df: pd.DataFrame, n: int = 500, n_estimators: int = 2) -> dict:
    """S3: fit the pretrained network on about 500 rows and score a held-out slice."""
    rng = np.random.default_rng(SEED)
    parts = []
    for arm in (0, 1):
        pool = df.index[df[TREATMENT] == arm].to_numpy()
        take = min(len(pool), int(round(n * (df[TREATMENT] == arm).mean())))
        parts.append(rng.choice(pool, size=take, replace=False))
    sample = df.loc[np.concatenate(parts)].reset_index(drop=True)
    # A second split inside the smoke sample. This is only an install check.
    hold = sample.sample(frac=0.3, random_state=SEED)
    train = sample.drop(index=hold.index)
    X_all, cat_idx = tabpfn_matrix(sample)
    train_pos = train.index.to_numpy()
    hold_pos = hold.index.to_numpy()
    ml_g, ml_m = make_learners("tabpfn", cat_idx=cat_idx, n_estimators=n_estimators, device="cpu")
    ml_m.fit(X_all[train_pos], train[TREATMENT].to_numpy())
    proba = ml_m.predict_proba(X_all[hold_pos])[:, 1]
    propensity_loss = float(log_loss(hold[TREATMENT], np.clip(proba, 1e-6, 1 - 1e-6)))

    arm_rmse = {}
    for arm in (0, 1):
        tr = train[train[TREATMENT] == arm]
        te = hold  # predict the conditional mean for every held-out row
        reg = clone(ml_g)
        reg.fit(X_all[tr.index.to_numpy()], tr[OUTCOME].to_numpy(dtype=float))
        pred = reg.predict(X_all[te.index.to_numpy()])
        observed = te[TREATMENT].to_numpy() == arm
        arm_rmse[arm] = float(root_mean_squared_error(te[OUTCOME].to_numpy()[observed], pred[observed]))
    return {
        "n_train": int(len(train)),
        "n_holdout": int(len(hold)),
        "propensity_logloss": propensity_loss,
        "rmse_A0": arm_rmse[0],
        "rmse_A1": arm_rmse[1],
    }


def run_linear_benchmark(df: pd.DataFrame | None = None):
    """Full-sample linear AIPW, positivity trim, and the three secondary outcomes."""
    df = load_analysis_sample() if df is None else df
    rows = []
    naive = naive_difference(df[OUTCOME], df[TREATMENT])
    naive["outcome"] = OUTCOME
    rows.append(naive)

    primary, nuis = fit_outcome(df, df[OUTCOME], OUTCOME, "linear")
    rows.append(primary)
    treatment = df[TREATMENT].to_numpy()
    overlap = overlap_table(nuis["propensity_raw"], treatment)
    profile = low_propensity_profile(df, nuis["propensity_raw"])
    keep = (nuis["propensity_raw"] >= 0.05) & (nuis["propensity_raw"] <= 0.95)
    trimmed, _ = fit_outcome(df.loc[keep].reset_index(drop=True), df.loc[keep, OUTCOME], OUTCOME, "linear")
    trimmed["estimator"] = "aipw_linear_overlap_0.05_0.95"
    trimmed["n_dropped_undefined"] = int((~keep).sum())
    rows.append(trimmed)

    ratio, _ = participation_ratio(df)
    secondary = {
        "prop_Employed": df["prop_Employed"],
        "prop_Out of labor force": df["prop_Out of labor force"],
        "unemployed_share_of_labor_force": ratio,
    }
    for name, outcome in secondary.items():
        row, _ = fit_outcome(df, outcome, name, "linear")
        rows.append(row)

    results = pd.DataFrame(rows)
    results.to_csv(RESULTS_PATH, index=False)
    overlap.to_csv(DATA_DIR / "member3_propensity_overlap.csv")
    profile.to_csv(DATA_DIR / "member3_low_propensity.csv")
    np.savez(
        DATA_DIR / "oof_linear_aipw.npz",
        g0=nuis["g0"],
        g1=nuis["g1"],
        propensity_raw=nuis["propensity_raw"],
        propensity_used=nuis["propensity_used"],
        y=df[OUTCOME].to_numpy(dtype=float),
        a=treatment,
        fold=df[FOLD_COL].to_numpy(),
    )
    return results, overlap, profile


def _tabpfn_presets(y) -> str | None:
    """Use the zero-mass preset only when at least 20% of the observed outcome is exactly 0."""
    values = np.asarray(pd.Series(y).dropna(), dtype=float)
    if len(values) == 0 or float((values == 0).mean()) < 0.2:
        return None
    return "zero_inflated"


def run_tabpfn_benchmark(df: pd.DataFrame | None = None, device: str = "mps", n_estimators: int = 8):
    """Full-sample TabPFN AIPW, the overlap refit, and the three secondary outcomes."""
    import time

    df = load_analysis_sample() if df is None else df
    rows = []
    print(f"TabPFN v2 on {device}, n_estimators={n_estimators}, n={len(df)}", flush=True)

    started = time.perf_counter()
    primary, nuis = fit_outcome(
        df,
        df[OUTCOME],
        OUTCOME,
        "tabpfn",
        device=device,
        n_estimators=n_estimators,
        presets=_tabpfn_presets(df[OUTCOME]),
    )
    print(f"primary AIPW {primary['ate']:.4f} in {time.perf_counter() - started:.0f}s", flush=True)
    rows.append(primary)
    treatment = df[TREATMENT].to_numpy()
    overlap = overlap_table(nuis["propensity_raw"], treatment)
    profile = low_propensity_profile(df, nuis["propensity_raw"])
    np.savez(
        DATA_DIR / "oof_tabpfn_aipw.npz",
        g0=nuis["g0"],
        g1=nuis["g1"],
        propensity_raw=nuis["propensity_raw"],
        propensity_used=nuis["propensity_used"],
        y=df[OUTCOME].to_numpy(dtype=float),
        a=treatment,
        fold=df[FOLD_COL].to_numpy(),
        n_estimators=n_estimators,
    )

    keep = (nuis["propensity_raw"] >= 0.05) & (nuis["propensity_raw"] <= 0.95)
    overlap_df = df.loc[keep].reset_index(drop=True)
    started = time.perf_counter()
    trimmed, _ = fit_outcome(
        overlap_df,
        overlap_df[OUTCOME],
        OUTCOME,
        "tabpfn",
        device=device,
        n_estimators=n_estimators,
        presets=_tabpfn_presets(overlap_df[OUTCOME]),
    )
    trimmed["estimator"] = "aipw_tabpfn_overlap_0.05_0.95"
    trimmed["n_dropped_undefined"] = int((~keep).sum())
    print(f"overlap AIPW {trimmed['ate']:.4f} in {time.perf_counter() - started:.0f}s", flush=True)
    rows.append(trimmed)

    ratio, _ = participation_ratio(df)
    secondary = {
        "prop_Employed": df["prop_Employed"],
        "prop_Out of labor force": df["prop_Out of labor force"],
        "unemployed_share_of_labor_force": ratio,
    }
    for name, outcome in secondary.items():
        started = time.perf_counter()
        row, _ = fit_outcome(
            df,
            outcome,
            name,
            "tabpfn",
            device=device,
            n_estimators=n_estimators,
            presets=_tabpfn_presets(outcome),
        )
        print(f"{name} AIPW {row['ate']:.4f} in {time.perf_counter() - started:.0f}s", flush=True)
        rows.append(row)

    results = pd.DataFrame(rows)
    results.to_csv(DATA_DIR / "member3_tabpfn_results.csv", index=False)
    overlap.to_csv(DATA_DIR / "member3_tabpfn_overlap.csv")
    profile.to_csv(DATA_DIR / "member3_tabpfn_low_propensity.csv")
    if RESULTS_PATH.exists():
        linear = pd.read_csv(RESULTS_PATH)
        pd.concat([linear, results], ignore_index=True).to_csv(DATA_DIR / "member3_all_results.csv", index=False)
    return results, overlap, profile


if __name__ == "__main__":
    sample = build_analysis_sample()
    profile = outcome_profile(sample)
    print("Dropped rows missing Y:", sample.attrs.get("n_missing_y"))
    print("College rate among dropped Y:", round(sample.attrs.get("college_rate_missing_y", np.nan), 4))
    print(profile["unemployment"].round(4).to_string())
    print(profile["labor_shares"].round(4).to_string())
    print("Figure:", save_outcome_figure(sample))
    results, overlap, low_propensity = run_linear_benchmark(sample)
    print(low_propensity.round(3).to_string())
    show = ["estimator", "outcome", "n", "ate", "se", "lower", "upper", "n_clipped", "manual_ate"]
    print(results[show].round(4).to_string(index=False))
    print(overlap.round(4).to_string())
