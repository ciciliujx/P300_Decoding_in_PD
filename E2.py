"""E2: calibration-free (cross-subject) transfer of P300 decoders, controls -> held-out control / PD.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

import mne
from pyriemann.estimation import XdawnCovariances
from pyriemann.spatialfilters import Xdawn
from pyriemann.tangentspace import TangentSpace
try:                                   # pyRiemann >= 0.12
    from pyriemann.geometry.base import invsqrtm
    from pyriemann.geometry.mean import mean_riemann
except ImportError:                    # older pyRiemann
    from pyriemann.utils.base import invsqrtm
    from pyriemann.utils.mean import mean_riemann

mne.set_log_level("ERROR")

# ---------------------------------------------------------------- settings
try:                                   # inside the project (pip install -e .)
    from p300pd import config
except ImportError:                    # standalone: config.py next to this script
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import config

E2_ONLY = dict(
    lr_C=0.1,                         # models 2 and 4: L2 logistic regression
    n_xdawn=4,                        # xDAWN filters per class, models 3-4
    bin_s=0.05,                       # model 3: 50 ms bin means
    cov_estimator="oas",              # model 4: xDAWN covariances
    min_targets=10,                   # sessions with fewer clean targets are excluded
    exclude=[("sub-009", "ses-01")],  # incomplete recording
    n_boot=5000,
)

CFG = dict(
    baseline=config.BASELINE,
    tmin=0.0, tmax=config.TMAX,       # decoding window: sound onset to end of analysis window
    sfreq=config.SFREQ_OUT,
    pz_channel=config.P3_CHANNEL,
    pz_window=config.P3_WINDOW,       # model 1
    lr_windows=list(zip(config.WINDOW_EDGES[:-1], config.WINDOW_EDGES[1:])),   # model 2
    seed=config.RANDOM_STATE,
    **E2_ONLY,
)
MODELS = ["1_Pz_mean", "2_win_LR", "3_xDAWN_LDA", "4_xDAWN_TS_LR"]
GROUP_ORDER = ["CTL", "PD-OFF", "PD-ON"]


# ---------------------------------------------------------------- data
def load_sessions(data_dir: Path) -> list[dict]:
    """Load target/standard epochs (uV), baseline-corrected and cropped to the decoding window."""
    summary = pd.read_csv(data_dir / "preprocessing_summary.csv")
    sessions = []
    for _, row in summary.iterrows():
        if (row.subject, row.session) in CFG["exclude"]:
            continue
        ep = mne.read_epochs(data_dir / "epochs" / f"{row.subject}_{row.session}-epo.fif", preload=True)
        md = ep.metadata
        keep = (~md["reject"].astype(bool)) & md["type"].isin(["target", "standard"])
        ep = ep[keep.to_numpy()]
        ep.apply_baseline(CFG["baseline"])
        ep.crop(CFG["tmin"], CFG["tmax"])
        y = (ep.metadata["type"] == "target").to_numpy().astype(int)
        if y.sum() < CFG["min_targets"]:
            print(f"  skip {row.subject} {row.session}: {y.sum()} clean targets")
            continue
        sessions.append(dict(
            subject=row.subject, session=row.session, group=row.group, condition=row.condition,
            too_many_bads=bool(row.too_many_bads), tremor_frac=row.tremor_frac,
            X=ep.get_data() * 1e6, y=y, times=ep.times.copy(), pz=ep.ch_names.index(CFG["pz_channel"]),
        ))
    return sessions


# ---------------------------------------------------------------- feature helpers
def in_window(times, a, b):
    """Samples with a <= t < b, rounded to 1 us so float error never moves an edge sample."""
    t = np.round(times, 6)
    return (t >= round(a, 6)) & (t < round(b, 6))


def window_means(X, times, windows):
    """(n, ch, t) -> (n, ch * n_windows) mean amplitude per window, windows half-open [a, b)."""
    cols = [X[:, :, in_window(times, a, b)].mean(axis=2) for a, b in windows]
    return np.concatenate(cols, axis=1)


def zscore_within(F):
    """Per-subject standardization: the alignment for models 2-3 (uses no labels)."""
    return (F - F.mean(axis=0)) / (F.std(axis=0) + 1e-12)


def recenter(C):
    """Re-centre one subject's covariances to the identity: the alignment for model 4."""
    W = invsqrtm(mean_riemann(C))
    return W @ C @ W


class RankPCA:
    """Project channels onto the components with non-negligible variance in the training data."""
    def fit(self, X, tol=1e-6):
        A = X.transpose(1, 0, 2).reshape(X.shape[1], -1)
        evals, evecs = np.linalg.eigh(np.cov(A))
        keep = evals > evals.max() * tol
        self.W = evecs[:, keep][:, ::-1] # (ch, rank), largest first
        return self

    def transform(self, X):
        return np.einsum("ck,nct->nkt", self.W, X)


def threshold_from_train(scores, y):
    """Midpoint of the two class means on training scores (the E1 rule for model 1, used for all)."""
    return 0.5 * (scores[y == 1].mean() + scores[y == 0].mean())


# ---------------------------------------------------------------- one LOSO fold
def run_fold(test_idx: int, sessions: list[dict], ctl_idx: list[int], pd_idx: list[int]) -> list[dict]:
    """Train on all controls except `test_idx`; score that control and every PD session."""
    train = [sessions[i] for i in ctl_idx if i != test_idx]
    targets = [test_idx] + pd_idx
    times = train[0]["times"]
    Xtr = np.concatenate([s["X"] for s in train])
    ytr = np.concatenate([s["y"] for s in train])
    out = []

    def emit(model, aligned, k, score, thr):
        out.append(dict(fold=sessions[test_idx]["subject"], test=k, model=model,
                        aligned=aligned, score=score, thr=thr))

    # ---- model 1: Pz mean (no training; threshold from training controls)
    pz_w = in_window(times, *CFG["pz_window"])
    pz = lambda s: s["X"][:, s["pz"], pz_w].mean(axis=1)
    s_tr = np.concatenate([pz(s) for s in train])
    thr = threshold_from_train(s_tr, ytr)
    thr_z = threshold_from_train(np.concatenate([zscore_within(pz(s)[:, None])[:, 0] for s in train]), ytr)
    for k in targets:
        emit("1_Pz_mean", False, k, pz(sessions[k]), thr)
        emit("1_Pz_mean", True, k, zscore_within(pz(sessions[k])[:, None])[:, 0], thr_z)

    # ---- model 2: windowed means + logistic regression
    feats2 = lambda s: window_means(s["X"], times, CFG["lr_windows"])
    for aligned in (False, True):
        F_tr = np.concatenate([zscore_within(feats2(s)) if aligned else feats2(s) for s in train])
        sc = StandardScaler().fit(F_tr)
        clf = LogisticRegression(C=CFG["lr_C"], max_iter=2000).fit(sc.transform(F_tr), ytr)
        thr = threshold_from_train(clf.decision_function(sc.transform(F_tr)), ytr)
        for k in targets:
            F = feats2(sessions[k])
            F = zscore_within(F) if aligned else F
            emit("2_win_LR", aligned, k, clf.decision_function(sc.transform(F)), thr)

    # ---- shared PCA basis for models 3-4
    pca = RankPCA().fit(Xtr)
    P = {i: pca.transform(sessions[i]["X"]) for i in ctl_idx + pd_idx}
    Ptr = np.concatenate([P[i] for i in ctl_idx if i != test_idx])

    # ---- model 3: xDAWN + 50 ms bin means + shrinkage LDA
    xd = Xdawn(nfilter=CFG["n_xdawn"]).fit(Ptr, ytr)
    n_bin = int(round(CFG["bin_s"] * CFG["sfreq"]))        # samples per bin
    def feats3(Pi):
        Z = xd.transform(Pi)
        nb = Z.shape[2] // n_bin
        return Z[:, :, :nb * n_bin].reshape(Z.shape[0], Z.shape[1], nb, n_bin).mean(-1).reshape(Z.shape[0], -1)
    for aligned in (False, True):
        F_tr = np.concatenate([zscore_within(feats3(P[i])) if aligned else feats3(P[i])
                               for i in ctl_idx if i != test_idx])
        lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto").fit(F_tr, ytr)
        thr = threshold_from_train(lda.decision_function(F_tr), ytr)
        for k in targets:
            F = feats3(P[k])
            F = zscore_within(F) if aligned else F
            emit("3_xDAWN_LDA", aligned, k, lda.decision_function(F), thr)

    # ---- model 4: xDAWN covariances -> (re-centring) -> tangent space -> LR
    xc = XdawnCovariances(nfilter=CFG["n_xdawn"], estimator=CFG["cov_estimator"]).fit(Ptr, ytr)
    C = {i: xc.transform(P[i]) for i in P}
    for aligned in (False, True):
        Ci = {i: recenter(C[i]) if aligned else C[i] for i in C}
        C_tr = np.concatenate([Ci[i] for i in ctl_idx if i != test_idx])
        ts = TangentSpace(metric="riemann").fit(C_tr)
        T_tr = ts.transform(C_tr)
        sc = StandardScaler().fit(T_tr)
        clf = LogisticRegression(C=CFG["lr_C"], max_iter=2000).fit(sc.transform(T_tr), ytr)
        thr = threshold_from_train(clf.decision_function(sc.transform(T_tr)), ytr)
        for k in targets:
            emit("4_xDAWN_TS_LR", aligned, k, clf.decision_function(sc.transform(ts.transform(Ci[k]))), thr)
    return out


# ---------------------------------------------------------------- statistics
def boot_ci(x, n_boot, rng):
    x = np.asarray(x, float)
    means = rng.choice(x, size=(n_boot, x.size), replace=True).mean(axis=1)
    return np.percentile(means, [2.5, 97.5])


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (controls the family-wise error rate)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


# Families for the Holm correction: each family is one question asked across models/groups.
FAMILIES = {
    "alignment":   "Effect of alignment (aligned - unaligned AUC), paired Wilcoxon",
    "group":       "Group contrasts on aligned transfer AUC",
    "sens_sub018": "Sensitivity: OFF vs ON without sub-018 (ON/OFF label conflict)",
    "gap":         "Transfer gap vs CTL (E1 within-subject AUC - aligned E2 AUC), Mann-Whitney",
}


def summarise(df: pd.DataFrame, e1: pd.DataFrame | None, path: Path):
    """Write the summary. p_holm = Holm-adjusted within each family of FAMILIES."""
    rng = np.random.default_rng(CFG["seed"])
    tests = []                                    # dict(family, label, effect, n, p)

    def add(family, label, effect, n, p):
        tests.append(dict(family=family, label=label, effect=effect, n=n, p=p))

    # -- alignment: aligned vs unaligned within each model x group
    for model in MODELS[1:]:
        for g in GROUP_ORDER:
            w = df.query("model == @model and condition == @g").pivot_table(
                index=["subject", "session"], columns="aligned", values="auc")
            d = w[True] - w[False]
            add("alignment", f"{model:14s} {g:7s}", f"mean diff {d.mean():+.3f}", len(d),
                stats.wilcoxon(d).pvalue if (d != 0).any() else np.nan)

    # -- group contrasts (aligned AUC): PD-OFF vs CTL, PD-ON vs CTL, OFF vs ON
    al = df[df.aligned]
    for model in MODELS[1:]:
        m = al[al.model == model]
        ctl = m[m.condition == "CTL"]["auc"]
        for g in ("PD-OFF", "PD-ON"):
            x = m[m.condition == g]["auc"]
            add("group", f"{model:14s} {g} vs CTL (Mann-Whitney)",
                f"mean diff {x.mean() - ctl.mean():+.3f}", f"{len(x)}/{len(ctl)}",
                stats.mannwhitneyu(x, ctl).pvalue)
        for fam, drop18 in (("group", False), ("sens_sub018", True)):
            pdm = m[m.group == "PD"]
            if drop18:
                pdm = pdm[pdm.subject != "sub-018"]
            w = pdm.pivot_table(index="subject", columns="condition", values="auc").dropna()
            d = w["PD-OFF"] - w["PD-ON"]
            add(fam, f"{model:14s} OFF vs ON (paired Wilcoxon)", f"mean OFF-ON {d.mean():+.3f}",
                len(d), stats.wilcoxon(d).pvalue)

    # -- transfer gap (needs E1)
    gap_lines = []
    if e1 is not None:
        mg = al.merge(e1, on=["subject", "session", "model"], how="inner", suffixes=("", "_e1"))
        mg["gap"] = mg["auc_e1"] - mg["auc"]
        for model in MODELS[1:]:
            for g in GROUP_ORDER:
                d = mg.query("model == @model and condition == @g")["gap"]
                if d.empty:
                    continue
                lo, hi = boot_ci(d, CFG["n_boot"], rng)
                flag = ("  C2 met" if d.mean() <= 0.05 else "  C2 not met") if g == "CTL" else ""
                gap_lines.append(f"  {model:14s} {g:7s} gap {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]{flag}")
            m = mg[mg.model == model]
            for g in ("PD-OFF", "PD-ON"):
                x, c = m[m.condition == g]["gap"], m[m.condition == "CTL"]["gap"]
                add("gap", f"{model:14s} gap {g} vs CTL", f"mean diff {x.mean() - c.mean():+.3f}",
                    f"{len(x)}/{len(c)}", stats.mannwhitneyu(x, c).pvalue)
        mg.to_csv(path.with_name("e2_vs_e1.csv"), index=False)

    T = pd.DataFrame(tests)
    T["p_holm"] = np.nan
    for fam, idx in T.groupby("family").groups.items():
        ok = T.loc[idx, "p"].notna()
        T.loc[ok[ok].index, "p_holm"] = holm(T.loc[ok[ok].index, "p"])
    T.to_csv(path.with_name("e2_tests.csv"), index=False)

    # -- write
    L = ["E2: cross-subject transfer (train on controls)", "=" * 60, "",
         "Mean AUC [95% bootstrap CI over sessions]"]
    for model in MODELS:
        L.append(f"\n{model}")
        for g in GROUP_ORDER:
            for alg in (False, True):
                a = df.query("model == @model and condition == @g and aligned == @alg")["auc"]
                lo, hi = boot_ci(a, CFG["n_boot"], rng)
                L.append(f"  {g:7s} {'aligned  ' if alg else 'unaligned'}  "
                         f"{a.mean():.3f} [{lo:.3f}, {hi:.3f}]  n={a.size}")
    if gap_lines:
        L += ["", "Transfer gap = E1 within-subject AUC - aligned E2 AUC [95% CI] (C2: CTL mean gap <= 0.05)"]
        L += gap_lines
    L += ["", "Tests: p = raw p-value; p_holm = Holm-Bonferroni adjusted within each family "
              "(* p_holm < .05)"]
    for fam, title in FAMILIES.items():
        sub = T[T.family == fam]
        if sub.empty:
            continue
        L += ["", f"{title}  [family of {len(sub)} tests]"]
        for r in sub.itertuples():
            star = " *" if r.p_holm < 0.05 else ""
            L.append(f"  {r.label}  {r.effect}  n={r.n}  p={r.p:.3g}  p_holm={r.p_holm:.3g}{star}")
    path.write_text("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- figure
def plot(df: pd.DataFrame, e1: pd.DataFrame | None, path: Path):
    """Per model: each session's AUC calibrated (E1, if given) -> transfer -> transfer + alignment."""
    import matplotlib.pyplot as plt
    colors = {"CTL": "#257de0", "PD-ON": "#f47230", "PD-OFF": "#00b894"}   # as in E1.py and E3.py
    models = MODELS[1:]
    fig, axes = plt.subplots(1, len(models), figsize=(10, 3.8), sharey=True)
    for ax, model in zip(axes, models):
        ticks, ticklabels = [], []
        for gi, g in enumerate(GROUP_ORDER):
            w = df.query("model == @model and condition == @g").pivot_table(
                index=["subject", "session"], columns="aligned", values="auc")
            cols, labels = [w[False], w[True]], ["none", "align"]
            if e1 is not None:
                e = e1[e1.model == model].set_index(["subject", "session"])["auc"]
                cols.insert(0, e.reindex(w.index)); labels.insert(0, "E1")
            xs = gi * (len(cols) + 1) + np.arange(len(cols))
            Y = np.column_stack(cols)
            for row in Y:
                ax.plot(xs, row, color=colors[g], alpha=0.22, lw=0.7)
            ax.plot(xs, np.nanmean(Y, axis=0), color=colors[g], lw=2.4, marker="o", ms=5)
            ticks += list(xs); ticklabels += labels
            ax.text(xs.mean(), -0.13, g, transform=ax.get_xaxis_transform(), ha="center",
                    fontsize=9, fontweight="bold", color=colors[g])
        ax.axhline(0.5, color="#999999", lw=0.8, ls=(0, (3, 3)))
        ax.set_title(model.split("_", 1)[1].replace("_", " "), fontsize=10)
        ax.set_xticks(ticks, ticklabels, fontsize=7.5, color="#555555")
        ax.tick_params(axis="x", length=0)
        ax.set_ylim(0.3, 1.0)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Target vs. standard AUC")
    if e1 is not None:
        title = ("Within-subject (E1) vs. cross-subject transfer from controls, "
                 "without and with alignment")
        note = "E1 = calibrated on the person's own labeled trials; none / align = trained on other controls only"
    else:
        title = "Cross-subject transfer from controls, without and with alignment"
        note = "none / align = trained on other controls only"
    fig.suptitle(title, fontsize=10.5, y=0.985)
    fig.text(0.5, 0.005, note + "; thin lines = sessions, thick = group mean; dashed = chance",
             ha="center", fontsize=7.5, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97), h_pad=0.2)
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="folder with epochs/ and preprocessing_summary.csv "
                         "(default: config.DERIV_DIR, else this script's folder)")
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="default: config.RESULTS_DIR, else results_e2/ next to this script")
    ap.add_argument("--e1-csv", type=Path, default=None,
                    help="E1 results with columns subject, session, model, auc "
                         "(default: e1_auc.csv or e1_within.csv next to this script, the data or the results)")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--drop-too-many-bads", action="store_true",
                    help="exclude sessions flagged too_many_bads in the summary")
    args = ap.parse_args()
    here = Path(__file__).resolve().parent
    if args.data_dir is None:
        args.data_dir = config.DERIV_DIR if (config.DERIV_DIR / "preprocessing_summary.csv").exists() else here
    if args.out_dir is None:
        args.out_dir = config.RESULTS_DIR if config.RESULTS_DIR.parent.exists() and args.data_dir != here \
            else here / "results_e2"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"data: {args.data_dir}\nresults: {args.out_dir}")
    t0 = time.time()

    sessions = load_sessions(args.data_dir.expanduser())
    if args.drop_too_many_bads:
        sessions = [s for s in sessions if not s["too_many_bads"]]
    ctl_idx = [i for i, s in enumerate(sessions) if s["group"] == "CTL"]
    pd_idx = [i for i, s in enumerate(sessions) if s["group"] == "PD"]
    print(f"loaded {len(sessions)} sessions: {len(ctl_idx)} CTL, {len(pd_idx)} PD  ({time.time() - t0:.0f} s)")

    folds = Parallel(n_jobs=args.jobs)(delayed(run_fold)(i, sessions, ctl_idx, pd_idx) for i in ctl_idx)
    raw = pd.DataFrame([r for f in folds for r in f])
    print(f"fitted {len(ctl_idx)} folds ({time.time() - t0:.0f} s)")

    # controls: their own fold; PD: average decision scores (minus each fold's threshold) over all folds
    rows = []
    for (k, model, aligned), grp in raw.groupby(["test", "model", "aligned"]):
        s = sessions[k]
        margins = np.mean([r.score - r.thr for r in grp.itertuples()], axis=0)
        rows.append(dict(subject=s["subject"], session=s["session"], group=s["group"],
                         condition=s["condition"], model=model, aligned=bool(aligned),
                         auc=roc_auc_score(s["y"], margins),
                         bal_acc=balanced_accuracy_score(s["y"], (margins > 0).astype(int)),
                         n_target=int(s["y"].sum()), n_standard=int((s["y"] == 0).sum()),
                         n_models=len(grp), too_many_bads=s["too_many_bads"],
                         tremor_frac=s["tremor_frac"]))
    df = pd.DataFrame(rows).sort_values(["model", "aligned", "condition", "subject"])
    df.to_csv(args.out_dir / "e2_transfer.csv", index=False)

    if args.e1_csv is None:                       # look for E1 results next to the data / results
        for folder in dict.fromkeys([here, args.data_dir, args.out_dir, config.RESULTS_DIR]):
            for name in ("e1_auc.csv", "e1_within.csv"):
                if (Path(folder) / name).exists():
                    args.e1_csv = Path(folder) / name
                    break
            if args.e1_csv is not None:
                break
    print(f"E1 results: {args.e1_csv if args.e1_csv else 'not found (no E1 comparison)'}")
    e1 = None
    if args.e1_csv is not None and args.e1_csv.exists():
        e1 = pd.read_csv(args.e1_csv)
        need = {"subject", "session", "model", "auc"}
        if not need <= set(e1.columns):
            print(f"E1 file lacks columns {need - set(e1.columns)}; skipping the C2 comparison")
            e1 = None
        else:
            e1 = e1.groupby(["subject", "session", "model"], as_index=False)["auc"].mean()
    summarise(df, e1, args.out_dir / "e2_summary.txt")
    plot(df, e1, args.out_dir / "e2_transfer")
    print(f"done in {time.time() - t0:.0f} s -> {args.out_dir}")


if __name__ == "__main__":
    main()
