"""E1: within-session target vs standard decoding.

Run: python e1_clean_direct.py --epochs p300pd_preprocessed/epochs --out e1_results
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from pyriemann.estimation import XdawnCovariances
from pyriemann.spatialfilters import Xdawn
from pyriemann.tangentspace import TangentSpace
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 0. Settings
E1_ONLY = dict(
    epoch=(-0.2, 0.8),                # full epoch (seconds)
    baseline=(-0.2, 0.0),             # baseline correction
    prestim=(-0.2, 0.0),              # negative-control window
    pz_window=(0.25, 0.50),           # model 1: mean Pz amplitude
    window_edges=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7),
    prestim_edges=(-0.2, -0.1, 0.0),  # model 2: pre-stimulus features
    lr_C=0.1,                        # models 2 and 4: L2 logistic regression
    n_xdawn=4,                       # xDAWN filters per class, models 3-4
    bin_s=0.05,                       # model 3: 50 ms bin means
    cov_estimator="oas",              # model 4: covariance estimator
    rank_tol=1e-6,                   # relative eigenvalue threshold
    min_targets=10,                  # minimum clean targets per session
    exclude=[],                      # optional (subject, session) pairs
    n_splits=5,
    n_repeats=5,
    n_perm=200,                      # model 3: single 5-fold permutation test
    n_boot=5000,
    seed=0,
    auc_goal=0.75,
    perm_goal=0.80,
    alpha=0.05,
    jobs=8,
)

MODELS = ("1_Pz_mean", "2_win_LR", "3_xDAWN_LDA", "4_xDAWN_TS_LR")
BASELINE_MODEL = "2_win_LR"
PERM_MODEL = "3_xDAWN_LDA"
COLORS = {"CTL": "#257de0", "PD-ON": "#f47230", "PD-OFF": "#00b894"}

# 1. Data preparation
def load_session(path):
    epochs = mne.read_epochs(path, preload=True, verbose="error")
    md = epochs.metadata.reset_index(drop=True)
    keep = md["type"].isin(["target", "standard"]) & ~md["reject"].astype(bool)
    X = epochs.get_data()[keep.to_numpy()] * 1e6  # volts -> microvolts
    y = (md.loc[keep, "type"] == "target").to_numpy(dtype=int)
    info = {k: md[k].iloc[0] for k in ("subject", "session", "condition")}
    info.update(n_target=int(y.sum()), n_standard=int((y == 0).sum()))
    return X, y, epochs.ch_names, epochs.times, info

def crop(X, times, window):
    keep = (times >= window[0] - 1e-9) & (times <= window[1] + 1e-9)
    return X[:, :, keep], times[keep]

def baseline_correct(X, times):
    a, b = E1_ONLY["baseline"]
    baseline = X[:, :, (times >= a) & (times <= b)].mean(axis=2, keepdims=True)
    return X - baseline

def window_means(X, times, edges):
    return np.concatenate([
        X[:, :, (times >= a) & (times < b)].mean(axis=2)
        for a, b in zip(edges[:-1], edges[1:])
    ], axis=1)

def prepare_inputs(X, times, channels, prestim=False):
    """Only trial-wise operations here; no fitting across trials."""
    s = E1_ONLY
    if prestim:
        return {
            "2_win_LR": window_means(X, times, s["prestim_edges"]),
            "3_xDAWN_LDA": X,
        }

    a, b = s["pz_window"]
    pz = X[:, channels.index("Pz"), (times >= a) & (times <= b)].mean(axis=1)
    post = X[:, :, times >= -1e-9]
    return {
        "1_Pz_mean": pz,
        "2_win_LR": window_means(X, times, s["window_edges"]),
        "3_xDAWN_LDA": post,
        "4_xDAWN_TS_LR": post,
    }

# 2. Models
def rank_reduce(X_train, X_test):
    """Estimate channel rank from training trials only, then project both sets."""
    Z = X_train.transpose(1, 0, 2).reshape(X_train.shape[1], -1)
    Z = Z - Z.mean(axis=1, keepdims=True)
    eigenvalues, eigenvectors = np.linalg.eigh(Z @ Z.T / Z.shape[1])
    basis = eigenvectors[:, eigenvalues > E1_ONLY["rank_tol"] * eigenvalues.max()][:, ::-1]
    return basis.T @ X_train, basis.T @ X_test

def bin_means(X, bin_samples):
    n = X.shape[2] // bin_samples * bin_samples
    bins = X[:, :, :n].reshape(len(X), X.shape[1], -1, bin_samples)
    return bins.mean(axis=3).reshape(len(X), -1)

def fit_predict(model, X_train, y_train, X_test, bin_samples):
    """Fit one model on one training fold; return test scores and predictions."""
    # Model 1: Pz amplitude, with a threshold estimated from the training fold.
    if model == "1_Pz_mean":
        threshold = (X_train[y_train == 1].mean() + X_train[y_train == 0].mean()) / 2
        scores = X_test - threshold
        return scores, (scores > 0).astype(int)

    # Model 2: temporal window means + standardized logistic regression.
    if model == "2_win_LR":
        estimator = make_pipeline(StandardScaler(), LogisticRegression(
            C=E1_ONLY["lr_C"], class_weight="balanced", max_iter=2000))

    # Models 3 and 4: xDAWN, after training-fold rank reduction.
    elif model in ("3_xDAWN_LDA", "4_xDAWN_TS_LR"):
        X_train, X_test = rank_reduce(X_train, X_test)
        n = E1_ONLY["n_xdawn"]

        if model == "3_xDAWN_LDA":
            xdawn = Xdawn(nfilter=n).fit(X_train, y_train)
            X_train = bin_means(xdawn.transform(X_train), bin_samples)
            X_test = bin_means(xdawn.transform(X_test), bin_samples)
            estimator = LinearDiscriminantAnalysis(
                solver="lsqr", shrinkage="auto", priors=[0.5, 0.5]
            )
        else:
            estimator = make_pipeline(
                XdawnCovariances(nfilter=n, estimator=E1_ONLY["cov_estimator"]),
                TangentSpace(metric="riemann"),
                LogisticRegression(C=E1_ONLY["lr_C"], class_weight="balanced", max_iter=2000),
            )
    else:
        raise ValueError(f"Unknown model: {model}")

    estimator.fit(X_train, y_train)
    return estimator.decision_function(X_test), estimator.predict(X_test)

# 3. Cross-validation
def cross_validate(model, X, y, cv, bin_samples):
    auc, bal_acc = [], []
    for train, test in cv.split(X, y):
        scores, predictions = fit_predict(model, X[train], y[train], X[test], bin_samples)
        auc.append(roc_auc_score(y[test], scores))
        bal_acc.append(balanced_accuracy_score(y[test], predictions))
    return dict(auc=float(np.mean(auc)), bal_acc=float(np.mean(bal_acc)))

def permutation_test(model, X, y, bin_samples, n_perm):
    s = E1_ONLY
    cv = StratifiedKFold(n_splits=s["n_splits"], shuffle=True, random_state=s["seed"])
    observed = cross_validate(model, X, y, cv, bin_samples)["auc"]
    rng = np.random.default_rng(s["seed"])
    null = []
    for _ in range(n_perm):
        try:
            null.append(cross_validate(model, X, rng.permutation(y), cv, bin_samples)["auc"])
        except (np.linalg.LinAlgError, ValueError):
            continue
    p = (1 + np.sum(np.asarray(null) >= observed)) / (1 + len(null))
    return dict(perm_auc=observed, perm_p=float(p), perm_failed=n_perm - len(null))

# 4. E1 experiment
def run_session(path, n_perm):
    s = E1_ONLY
    X, y, channels, times, info = load_session(path)
    reason = None
    if (info["subject"], info["session"]) in s["exclude"]:
        reason = "listed in exclude"
    elif info["n_target"] < s["min_targets"]:
        reason = "too few clean targets"
    elif min(info["n_target"], info["n_standard"]) < s["n_splits"]:
        reason = "too few trials for stratified CV"
    if reason:
        return {**info, "reason": reason}, [], []

    bin_samples = max(1, round(s["bin_s"] / np.median(np.diff(times))))
    cv = RepeatedStratifiedKFold(n_splits=s["n_splits"], n_repeats=s["n_repeats"],
                                 random_state=s["seed"])

    # Main decoding (baseline-corrected) and negative control (raw prestim).
    Xm, tm = crop(baseline_correct(X, times), times, s["epoch"])
    Xp, tp = crop(X, times, s["prestim"])
    results, prestim = [], []
    for model, features in prepare_inputs(Xm, tm, channels).items():
        row = {**info, "model": model, **cross_validate(model, features, y, cv, bin_samples)}
        if model == PERM_MODEL and n_perm > 0:
            row.update(permutation_test(model, features, y, bin_samples, n_perm))
        results.append(row)
    for model, features in prepare_inputs(Xp, tp, channels, prestim=True).items():
        prestim.append({**info, "model": model, **cross_validate(model, features, y, cv, bin_samples)})
    return None, results, prestim


# 5. Results
def bootstrap_ci(values, subjects):
    """Resample subjects, keeping all sessions of each sampled subject."""
    s = E1_ONLY
    values, subjects = np.asarray(values), np.asarray(subjects)
    unique = np.unique(subjects)
    groups = {subject: values[subjects == subject] for subject in unique}
    rng = np.random.default_rng(s["seed"])
    means = [np.concatenate([groups[i] for i in rng.choice(unique, len(unique))]).mean()
             for _ in range(s["n_boot"])]
    return np.percentile(means, [2.5, 97.5])

def group_table(df, metric):
    rows = []
    for (condition, model), g in df.groupby(["condition", "model"]):
        lo, hi = bootstrap_ci(g[metric], g["subject"])
        rows.append(dict(condition=condition, model=model, n=len(g), mean=g[metric].mean(),
                         sd=g[metric].std(), ci_low=lo, ci_high=hi))
    return pd.DataFrame(rows)

def statistical_tests(df):
    on_off, pd_ctl, vs_base = [], [], []
    for model in MODELS:
        g = df[df.model == model]
        paired = g.pivot_table(index="subject", columns="condition", values="auc")
        paired = paired.reindex(columns=["PD-ON", "PD-OFF"]).dropna()
        if len(paired):
            r = stats.wilcoxon(paired["PD-ON"], paired["PD-OFF"])
            on_off.append(dict(model=model, n_pairs=len(paired), ON=paired["PD-ON"].mean(),
                               OFF=paired["PD-OFF"].mean(), stat=r.statistic, p=r.pvalue))

        ctl = g.loc[g.condition == "CTL", "auc"]
        for condition in ("PD-ON", "PD-OFF"):
            pd_auc = g.loc[g.condition == condition, "auc"]
            if len(pd_auc) and len(ctl):
                r = stats.mannwhitneyu(pd_auc, ctl, alternative="two-sided")
                pd_ctl.append(dict(model=model, PD=condition, n_pd=len(pd_auc), n_ctl=len(ctl),
                                   mean_PD=pd_auc.mean(), mean_CTL=ctl.mean(), stat=r.statistic, p=r.pvalue))

        if model != BASELINE_MODEL:
            for condition in COLORS:
                paired = df[df.condition == condition].pivot_table(
                    index=["subject", "session"], columns="model", values="auc"
                ).reindex(columns=[BASELINE_MODEL, model]).dropna()
                if len(paired):
                    r = stats.wilcoxon(paired[model], paired[BASELINE_MODEL])
                    vs_base.append(dict(model=model, condition=condition, n_pairs=len(paired),
                                        mean_model=paired[model].mean(), mean_baseline=paired[BASELINE_MODEL].mean(),
                                        stat=r.statistic, p=r.pvalue))
    return [pd.DataFrame(rows) for rows in (on_off, pd_ctl, vs_base)]

def summarize(df, pre, excluded):
    s = E1_ONLY
    sections = ["E1 within-session decoding. Excluded sessions:\n" +
                (excluded.to_string(index=False) if len(excluded) else "none")]
    for metric in ("auc", "bal_acc"):
        sections.append(f"--- {metric}: mean, SD, subject-bootstrap 95% CI\n" +
                        group_table(df, metric).round(3).to_string(index=False))
    sections.append("--- Pre-stimulus negative control, AUC\n" +
                    group_table(pre, "auc").round(3).to_string(index=False))
    if "perm_p" in df:
        g = df[df.model == PERM_MODEL]
        ctl = g[g.condition == "CTL"]
        auc, frac = ctl.auc.mean(), (ctl.perm_p < s["alpha"]).mean()
        by_cond = g.groupby("condition").perm_p.apply(lambda p: f"{(p < s['alpha']).mean():.0%}")
        sections.append(f"--- Validity criterion (controls, xDAWN-LDA)\n"
                        f"mean AUC = {auc:.3f} (goal >= {s['auc_goal']}): {'MET' if auc >= s['auc_goal'] else 'NOT met'}\n"
                        f"significant sessions = {frac:.0%} (goal >= {s['perm_goal']:.0%}): "
                        f"{'MET' if frac >= s['perm_goal'] else 'NOT met'}\n"
                        f"permutation significance (p < {s['alpha']}) by condition:\n{by_cond}")
    titles = ("Wilcoxon ON vs OFF", "Mann-Whitney PD vs CTL", f"Wilcoxon model vs {BASELINE_MODEL}")
    for title, table in zip(titles, statistical_tests(df)):
        sections.append(f"--- {title} (AUC, uncorrected p)\n" + table.round(4).to_string(index=False))
    return "\n\n".join(sections)


def plot(df, out):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    rng = np.random.default_rng(E1_ONLY["seed"])
    for i, model in enumerate(MODELS):
        for j, (condition, color) in enumerate(COLORS.items()):
            values = df.loc[(df.model == model) & (df.condition == condition), "auc"].to_numpy()
            x = i + (j - 1) * 0.25
            ax.scatter(x + rng.uniform(-0.06, 0.06, len(values)), values,
                       s=14, color=color, alpha=0.55, lw=0)
            if len(values):
                ax.plot([x - 0.1, x + 0.1], [values.mean()] * 2, color="#191919", lw=2)
    ax.axhline(0.5, color="#999", lw=0.8, ls="--")
    ax.axhline(E1_ONLY["auc_goal"], color="#999", lw=0.8, ls=":")
    ax.set_xticks(range(len(MODELS)), MODELS)
    ax.set_ylabel("ROC AUC (target vs standard)")
    ax.set_ylim(0.3, 1.0)
    ax.spines[["top", "right"]].set_visible(False)
    for condition, color in COLORS.items():
        ax.scatter([], [], color=color, label=condition)
    ax.legend(frameon=False, ncol=3, loc="lower right")
    ax.set_title(f"E1 within-session decoding; black bar = mean, dashed = chance, dotted = {E1_ONLY['auc_goal']} target")
    fig.tight_layout()
    fig.savefig(out, dpi=130)
    plt.close(fig)

# 6. Run E1
parser = argparse.ArgumentParser()
parser.add_argument("--epochs", default="p300pd_preprocessed/epochs")
parser.add_argument("--out", default="e1_results")
parser.add_argument("--n-perm", type=int, default=E1_ONLY["n_perm"])
parser.add_argument("--jobs", type=int, default=E1_ONLY["jobs"])
args = parser.parse_args()
if args.n_perm < 0:
    parser.error("--n-perm must be nonnegative")
files = sorted(Path(args.epochs).glob("*-epo.fif"))
if not files:
    raise FileNotFoundError(f"No *-epo.fif files found in {args.epochs}")
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

results = Parallel(n_jobs=args.jobs, verbose=5)(delayed(run_session)(path, args.n_perm) for path in files)
excluded = pd.DataFrame([info for info, _, _ in results if info is not None])
df = pd.DataFrame([row for _, rows, _ in results for row in rows])
pre = pd.DataFrame([row for _, _, rows in results for row in rows])
if df.empty:
    raise ValueError("No eligible sessions:\n" + excluded.to_string(index=False))

df.to_csv(out / "e1_within.csv", index=False)
pre.to_csv(out / "e1_prestim.csv", index=False)
summary = summarize(df, pre, excluded)
(out / "e1_summary.txt").write_text(summary, encoding="utf-8")
print(summary)
plot(df, out / "e1_auc.png")
