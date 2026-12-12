"""E3: distractor false alarms (novel sounds) for within-session P300 decoders.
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
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 0. Settings (decoder settings identical to E1)
E3_ONLY = dict(
    epoch=(-0.2, 0.8),                # full epoch (seconds)
    baseline=(-0.2, 0.0),             # baseline correction
    pz_window=(0.25, 0.50),           # model 1: mean Pz amplitude
    window_edges=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7),
    lr_C=0.1,                         # models 2 and 4: L2 logistic regression
    n_xdawn=4,                        # xDAWN filters per class, models 3-4
    bin_s=0.05,                       # model 3: 50 ms bin means
    cov_estimator="oas",              # model 4: covariance estimator
    rank_tol=1e-6,                    # relative eigenvalue threshold
    min_targets=10,                   # minimum clean targets per session
    exclude=[],                       # optional (subject, session) pairs
    n_splits=5,
    n_repeats=5,
    inner_splits=5,                   # inner CV for the threshold
    hit_target=0.80,                  # threshold catches 80% of training targets
    isolated_gap_s=0.8,               # sensitivity: novels >= 0.8 s after the previous sound
    n_boot=5000,
    seed=0,
    jobs=8,
)

MODELS = ("1_Pz_mean", "2_win_LR", "3_xDAWN_LDA", "4_xDAWN_TS_LR")
CONDITIONS = ("CTL", "PD-OFF", "PD-ON")
COLORS = {"CTL": "#257de0", "PD-ON": "#f47230", "PD-OFF": "#00b894"}   # as in E1.py
MEASURES = ("hit_rate", "std_fa", "novel_fa", "novel_fa_isolated", "novel_margin", "novel_std_auc")


# 1. Data preparation
def load_session(path):
    """All three sound types (rejected epochs dropped), with block and time since previous sound."""
    epochs = mne.read_epochs(path, preload=True, verbose="error")
    md = epochs.metadata.reset_index(drop=True)
    gap_prev = md["onset_s"].diff().fillna(np.inf).to_numpy()   # uses every sound, rejected ones too
    keep = (md["type"].isin(["target", "standard", "novel"]) & ~md["reject"].astype(bool)).to_numpy()
    md = md[keep].reset_index(drop=True)
    X = epochs.get_data()[keep] * 1e6  # volts -> microvolts
    trials = pd.DataFrame(dict(type=md["type"], block=md["block"].astype(int), gap_prev=gap_prev[keep]))
    info = {k: md[k].iloc[0] for k in ("subject", "session", "condition")}
    info.update(n_target=int((trials.type == "target").sum()),
                n_standard=int((trials.type == "standard").sum()),
                n_novel=int((trials.type == "novel").sum()))
    return X, trials, epochs.ch_names, epochs.times, info

def crop(X, times, window):
    keep = (times >= window[0] - 1e-9) & (times <= window[1] + 1e-9)
    return X[:, :, keep], times[keep]

def baseline_correct(X, times):
    a, b = E3_ONLY["baseline"]
    baseline = X[:, :, (times >= a) & (times <= b)].mean(axis=2, keepdims=True)
    return X - baseline

def window_means(X, times, edges):
    return np.concatenate([
        X[:, :, (times >= a) & (times < b)].mean(axis=2)
        for a, b in zip(edges[:-1], edges[1:])
    ], axis=1)

def prepare_inputs(X, times, channels):
    """Only trial-wise operations here; no fitting across trials."""
    s = E3_ONLY
    a, b = s["pz_window"]
    pz = X[:, channels.index("Pz"), (times >= a) & (times <= b)].mean(axis=1)
    post = X[:, :, times >= -1e-9]
    return {
        "1_Pz_mean": pz,
        "2_win_LR": window_means(X, times, s["window_edges"]),
        "3_xDAWN_LDA": post,
        "4_xDAWN_TS_LR": post,
    }


# 2. Models (unchanged from E1)
def rank_reduce(X_train, X_test):
    """Estimate channel rank from training trials only, then project both sets."""
    Z = X_train.transpose(1, 0, 2).reshape(X_train.shape[1], -1)
    Z = Z - Z.mean(axis=1, keepdims=True)
    eigenvalues, eigenvectors = np.linalg.eigh(Z @ Z.T / Z.shape[1])
    basis = eigenvectors[:, eigenvalues > E3_ONLY["rank_tol"] * eigenvalues.max()][:, ::-1]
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
            C=E3_ONLY["lr_C"], class_weight="balanced", max_iter=2000))

    # Models 3 and 4: xDAWN, after training-fold rank reduction.
    elif model in ("3_xDAWN_LDA", "4_xDAWN_TS_LR"):
        X_train, X_test = rank_reduce(X_train, X_test)
        n = E3_ONLY["n_xdawn"]

        if model == "3_xDAWN_LDA":
            xdawn = Xdawn(nfilter=n).fit(X_train, y_train)
            X_train = bin_means(xdawn.transform(X_train), bin_samples)
            X_test = bin_means(xdawn.transform(X_test), bin_samples)
            estimator = LinearDiscriminantAnalysis(
                solver="lsqr", shrinkage="auto", priors=[0.5, 0.5]
            )
        else:
            estimator = make_pipeline(
                XdawnCovariances(nfilter=n, estimator=E3_ONLY["cov_estimator"]),
                TangentSpace(metric="riemann"),
                LogisticRegression(C=E3_ONLY["lr_C"], class_weight="balanced", max_iter=2000),
            )
    else:
        raise ValueError(f"Unknown model: {model}")

    estimator.fit(X_train, y_train)
    return estimator.decision_function(X_test), estimator.predict(X_test)


# 3. Threshold and novel scoring (new in E3)
def training_threshold(model, X_train, y_train, bin_samples, seed):
    """Score that `hit_target` of training targets exceed, from out-of-fold training scores."""
    s = E3_ONLY
    q = 100 * (1 - s["hit_target"])
    if model == "1_Pz_mean":                     # nothing is fit, so in-sample scores are honest
        scores, _ = fit_predict(model, X_train, y_train, X_train, bin_samples)
        return np.percentile(scores[y_train == 1], q), 0.0
    inner = StratifiedKFold(n_splits=s["inner_splits"], shuffle=True, random_state=seed)
    target_scores = []
    for tr, te in inner.split(X_train, y_train):
        scores, _ = fit_predict(model, X_train[tr], y_train[tr], X_train[te], bin_samples)
        target_scores.append(scores[y_train[te] == 1])
    return np.percentile(np.concatenate(target_scores), q), None


def score_with_novels(model, X, trials, bin_samples, seed):
    """Outer CV on target/standard trials; every fold also scores all novel sounds."""
    s = E3_ONLY
    tone = np.flatnonzero(trials.type.isin(["target", "standard"]).to_numpy())
    novel = np.flatnonzero((trials.type == "novel").to_numpy())
    y = (trials.type.to_numpy()[tone] == "target").astype(int)
    block = trials.block.to_numpy()
    strata = y * 10 + block[tone]                # stratify by class and block
    cv = RepeatedStratifiedKFold(n_splits=s["n_splits"], n_repeats=s["n_repeats"], random_state=seed)

    fold_rows = []
    for f, (train, test) in enumerate(cv.split(tone, strata)):
        tr, te = tone[train], tone[test]
        threshold, _ = training_threshold(model, X[tr], y[train], bin_samples, seed + f)
        scores, _ = fit_predict(model, X[tr], y[train], np.concatenate([X[te], X[novel]]), bin_samples)
        margin = scores - threshold
        m_test, m_novel = margin[:len(te)], margin[len(te):]
        for b in (1, 2):
            tgt = (y[test] == 1) & (block[te] == b)
            std = (y[test] == 0) & (block[te] == b)
            nov = block[novel] == b
            iso = nov & (trials.gap_prev.to_numpy()[novel] >= s["isolated_gap_s"])
            row = dict(fold=f, block=b,
                       hit_rate=np.mean(m_test[tgt] > 0) if tgt.any() else np.nan,
                       std_fa=np.mean(m_test[std] > 0) if std.any() else np.nan,
                       novel_fa=np.mean(m_novel[nov] > 0) if nov.any() else np.nan,
                       novel_fa_isolated=np.mean(m_novel[iso] > 0) if iso.any() else np.nan,
                       novel_margin=np.mean(m_novel[nov]) if nov.any() else np.nan,
                       novel_std_auc=(roc_auc_score(np.r_[np.ones(nov.sum()), np.zeros(std.sum())],
                                                    np.r_[m_novel[nov], m_test[std]])
                                      if nov.any() and std.any() else np.nan),
                       n_novel=int(nov.sum()), n_novel_isolated=int(iso.sum()))
            fold_rows.append(row)
    folds = pd.DataFrame(fold_rows)
    return (folds.groupby("block")[list(MEASURES)].mean()
            .join(folds.groupby("block")[["n_novel", "n_novel_isolated"]].first())
            .reset_index())


# 4. E3 experiment
def run_session(path):
    s = E3_ONLY
    X, trials, channels, times, info = load_session(path)
    reason = None
    if (info["subject"], info["session"]) in s["exclude"]:
        reason = "listed in exclude"
    elif info["n_target"] < s["min_targets"]:
        reason = "too few clean targets"
    elif min(info["n_target"], info["n_standard"]) < s["n_splits"] * 2:
        reason = "too few trials for CV stratified by block"
    if reason:
        return {**info, "reason": reason}, []

    bin_samples = max(1, round(s["bin_s"] / np.median(np.diff(times))))
    Xm, tm = crop(baseline_correct(X, times), times, s["epoch"])
    rows = []
    for model, features in prepare_inputs(Xm, tm, channels).items():
        per_block = score_with_novels(model, features, trials, bin_samples, s["seed"])
        for r in per_block.to_dict("records"):
            rows.append({**info, "model": model, **r})
    return None, rows


# 5. Results
def holm(pvals):
    """Holm-Bonferroni adjusted p-values within one family of tests."""
    p = np.asarray(pvals, float)
    adj, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj

def bootstrap_ci(values, subjects):
    """Resample subjects, keeping all sessions of each sampled subject."""
    s = E3_ONLY
    values, subjects = np.asarray(values), np.asarray(subjects)
    unique = np.unique(subjects)
    groups = {subject: values[subjects == subject] for subject in unique}
    rng = np.random.default_rng(s["seed"])
    means = [np.concatenate([groups[i] for i in rng.choice(unique, len(unique))]).mean()
             for _ in range(s["n_boot"])]
    return np.percentile(means, [2.5, 97.5])

def group_table(df):
    rows = []
    for (model, condition, block), g in df.groupby(["model", "condition", "block"]):
        row = dict(model=model, condition=condition, block=block, n=len(g))
        for m in ("hit_rate", "std_fa", "novel_fa", "novel_fa_isolated", "novel_margin", "novel_std_auc"):
            row[m] = g[m].mean()
        lo, hi = bootstrap_ci(g["novel_fa"].dropna(), g.loc[g["novel_fa"].notna(), "subject"])
        row.update(novel_fa_ci_low=lo, novel_fa_ci_high=hi)
        rows.append(row)
    return pd.DataFrame(rows)

def wilcoxon_p(d):
    d = pd.Series(d).dropna()
    return stats.wilcoxon(d).pvalue if len(d) and (d != 0).any() else np.nan

def statistical_tests(df):
    """Families (Holm within each): block effect, change by group, sensitivity checks."""
    tests = []
    wide = df.pivot_table(index=["subject", "session", "condition", "model"], columns="block",
                          values=["novel_fa", "novel_fa_isolated", "novel_margin"]).reset_index()
    for measure, family in (("novel_fa", "block"), ("novel_margin", "block_margin"),
                            ("novel_fa_isolated", "block_isolated")):
        change = wide[(measure, 2)] - wide[(measure, 1)]
        for model in MODELS:
            for condition in CONDITIONS:
                sel = (wide["model"] == model) & (wide["condition"] == condition)
                d = change[sel].dropna()
                tests.append(dict(family=family, test=f"{model} {condition}: block 2 - block 1",
                                  effect=d.mean(), n=len(d), p=wilcoxon_p(d)))
        if measure != "novel_fa":
            continue
        for model in MODELS:                       # does the change differ between groups?
            sel = wide["model"] == model
            ch = pd.DataFrame(dict(subject=wide.loc[sel, "subject"], condition=wide.loc[sel, "condition"],
                                   change=change[sel]))
            ctl = ch.loc[ch.condition == "CTL", "change"].dropna()
            for condition in ("PD-OFF", "PD-ON"):
                x = ch.loc[ch.condition == condition, "change"].dropna()
                if len(x) < 2 or len(ctl) < 2:
                    continue
                tests.append(dict(family="change_by_group", test=f"{model} change {condition} vs CTL",
                                  effect=x.mean() - ctl.mean(), n=f"{len(x)}/{len(ctl)}",
                                  p=stats.mannwhitneyu(x, ctl).pvalue))
            paired = ch[ch.condition.isin(["PD-OFF", "PD-ON"])].pivot_table(
                index="subject", columns="condition", values="change").dropna()
            if len(paired) < 2:
                continue
            tests.append(dict(family="change_by_group", test=f"{model} change OFF vs ON",
                              effect=(paired["PD-OFF"] - paired["PD-ON"]).mean(), n=len(paired),
                              p=wilcoxon_p(paired["PD-OFF"] - paired["PD-ON"])))
    # do novels cause more false alarms than standards? (both blocks pooled)
    pooled = df.groupby(["subject", "session", "condition", "model"])[["novel_fa", "std_fa"]].mean().reset_index()
    for model in MODELS:
        for condition in CONDITIONS:
            g = pooled[(pooled.model == model) & (pooled.condition == condition)]
            d = g["novel_fa"] - g["std_fa"]
            tests.append(dict(family="novel_vs_standard", test=f"{model} {condition}: novel FA - standard FA",
                              effect=d.mean(), n=len(d), p=wilcoxon_p(d)))
    T = pd.DataFrame(tests)
    T["p_holm"] = np.nan
    for family, idx in T.groupby("family").groups.items():
        ok = [i for i in idx if np.isfinite(T.loc[i, "p"])]
        if ok:
            T.loc[ok, "p_holm"] = holm(T.loc[ok, "p"])
    return T

FAMILY_TITLES = {
    "block": "Novel false alarms, block 2 - block 1 (paired Wilcoxon)",
    "change_by_group": "Is the block 1 -> 2 change different in PD? (Mann-Whitney vs CTL; paired Wilcoxon OFF vs ON)",
    "novel_vs_standard": "Do novels cause more false alarms than standards? (paired Wilcoxon)",
    "block_margin": "Sensitivity: novel margin (continuous), block 2 - block 1",
    "block_isolated": "Sensitivity: novels >= 0.8 s after the preceding sound, block 2 - block 1",
}

def summarize(df, excluded, tests):
    sections = ["E3 distractor false alarms. Threshold = 80% target hit rate, set on training folds.\n"
                "Excluded sessions:\n" + (excluded.to_string(index=False) if len(excluded) else "none")]
    sections.append("--- Group means by block (novel_fa CI: subject bootstrap 95%)\n"
                    + group_table(df).round(3).to_string(index=False))
    for family, title in FAMILY_TITLES.items():
        t = tests[tests.family == family]
        if len(t):
            sections.append(f"--- {title}  [Holm within this family of {len(t)} tests]\n"
                            + t.drop(columns="family").round(4).to_string(index=False))
    return "\n\n".join(sections)


def plot(df, out):
    """Per model: novel false alarms in block 1 -> block 2 per session; dashed = standard FA mean."""
    fig, axes = plt.subplots(1, len(MODELS), figsize=(12, 3.9), sharey=True)
    for ax, model in zip(axes, MODELS):
        ticks, labels = [], []
        for j, condition in enumerate(CONDITIONS):
            g = df[(df.model == model) & (df.condition == condition)]
            w = g.pivot_table(index=["subject", "session"], columns="block", values="novel_fa")
            s = g.groupby("block")["std_fa"].mean()
            xs = np.array([3 * j, 3 * j + 1])
            for row in w.to_numpy():
                ax.plot(xs, row, color=COLORS[condition], alpha=0.22, lw=0.7)
            ax.plot(xs, w.mean().to_numpy(), color=COLORS[condition], lw=2.4, marker="o", ms=5)
            ax.plot(xs, s.reindex([1, 2]).to_numpy(), color=COLORS[condition], lw=1.2, ls="--")
            ticks += list(xs); labels += ["B1", "B2"]
            ax.text(xs.mean(), -0.12, condition, transform=ax.get_xaxis_transform(), ha="center",
                    fontsize=9, fontweight="bold", color=COLORS[condition])
        ax.set_title(model.split("_", 1)[1].replace("_", " "), fontsize=10)
        ax.set_xticks(ticks, labels, fontsize=8, color="#555555")
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(0, 1)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Share of novels selected")
    fig.suptitle("E3: novel-sound false alarms by block at an 80% target hit rate", fontsize=10.5)
    fig.text(0.5, 0.01, "thin lines = sessions, thick = group mean; dashed = mean standard-tone false alarms "
             "(baseline); B1/B2 = block 1/2", ha="center", fontsize=7.5, color="#666666")
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(out, dpi=150)
    plt.close(fig)


# 6. Run E3
if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", default=str(here / "epochs"))
    parser.add_argument("--out", default=str(here / "e3_results"))
    parser.add_argument("--n-repeats", type=int, default=E3_ONLY["n_repeats"],
                        help="outer CV repeats (fewer = faster)")
    parser.add_argument("--jobs", type=int, default=E3_ONLY["jobs"])
    args = parser.parse_args()
    E3_ONLY["n_repeats"] = args.n_repeats
    files = sorted(Path(args.epochs).glob("*-epo.fif"))
    if not files:
        raise FileNotFoundError(f"No *-epo.fif files found in {args.epochs}")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    results = Parallel(n_jobs=args.jobs, verbose=5)(delayed(run_session)(path) for path in files)
    excluded = pd.DataFrame([info for info, _ in results if info is not None])
    df = pd.DataFrame([row for _, rows in results for row in rows])
    if df.empty:
        raise ValueError("No eligible sessions:\n" + excluded.to_string(index=False))

    df.to_csv(out / "e3_false_alarms.csv", index=False)
    tests = statistical_tests(df)
    tests.to_csv(out / "e3_tests.csv", index=False)
    summary = summarize(df, excluded, tests)
    (out / "e3_summary.txt").write_text(summary, encoding="utf-8")
    print(summary)
    plot(df, out / "e3_novel_fa.png")
