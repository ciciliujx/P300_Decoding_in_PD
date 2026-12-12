# Preprocessing: continuous EEG to clean, onset-corrected epochs for every session.


import argparse
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.signal import welch

# 0. Settings
PREP = dict(
    event_ids={"target": "S200", "standard": "S201", "novel": "S202"},
    labels={"target": 1, "standard": 0, "novel": 2},
    onset_delay={"target": 0.450, "standard": 0.450, "novel": 0.0},  # tones reach the ear ~450 ms after the trigger
    drop_channels=["FT9", "FT10", "TP9", "TP10"],  # ear-adjacent channels, also dropped by the original authors
    ref_channel="CPz",                # online reference, added back as a real channel
    l_freq=0.1,
    h_freq=12.0,
    sfreq_out=100.0,
    store_window=(-0.5, 1.0),         # stored epoch span, no baseline
    window=(-0.2, 0.8),               # analysis window for the amplitude rule
    baseline=(-0.2, 0.0),
    reject_uv=100.0,
    eog_regression=True,
    bad_chan_z=3.5,                   # robust z of log-variance
    bad_chan_epoch_frac=0.30,         # a channel that alone breaks the amplitude rule this often is bad
    max_interp_frac=0.10,
    block_gap_s=10.0,                 # pause between the two blocks
    jobs=4,
)

# 1. Sessions
def list_sessions(raw_dir):
    """25 controls x 1 session and 25 PD x 2 sessions (ON and OFF)."""
    table = pd.read_csv(raw_dir / "participants.tsv", sep="\t")
    sessions = []
    for row in table.itertuples(index=False):
        if row.Group == "CTL":
            pairs = [("ses-01", "CTL")]
        else:
            pairs = [("ses-01", f"PD-{row.sess1_Med}"), ("ses-02", f"PD-{row.sess2_Med}")]
        for session, condition in pairs:
            key = f"{row.participant_id}_{session}"
            sessions.append({
                "subject": row.participant_id,
                "session": session,
                "group": "CTL" if row.Group == "CTL" else "PD",
                "condition": condition,
                "key": key,
                "raw_path": raw_dir / row.participant_id / session / "eeg" / f"{key}_task-Rest_eeg.set",
            })
    return sessions

# 2. Loading and events
def load_raw(path):
    raw = mne.io.read_raw_eeglab(path, preload=True)
    raw.set_channel_types({"VEOG": "eog", "X": "misc", "Y": "misc", "Z": "misc"})
    raw.drop_channels([ch for ch in PREP["drop_channels"] if ch in raw.ch_names])
    return raw

def sound_events(raw):
    """One row per sound, with the corrected onset, block and trial order."""
    code_to_type = {code: kind for kind, code in PREP["event_ids"].items()}
    rows = []
    for a in raw.annotations:
        if a["description"] in code_to_type:
            kind = code_to_type[a["description"]]
            rows.append({"trigger_s": a["onset"], "type": kind,
                         "onset_s": a["onset"] + PREP["onset_delay"][kind]})
    ev = pd.DataFrame(rows).sort_values("trigger_s").reset_index(drop=True)
    ev["trial"] = np.arange(len(ev))
    breaks = np.where(np.diff(ev["trigger_s"].to_numpy()) > PREP["block_gap_s"])[0]
    if len(breaks) >= 1:
        ev["block"] = 1 + np.searchsorted(breaks, ev["trial"].to_numpy(), side="left")
        ev["block_method"] = "gap"
    else:
        ev["block"] = np.where(ev["trial"] < len(ev) / 2, 1, 2)
        ev["block_method"] = "half"
    ev["prev_type"] = ev["type"].shift(1).fillna("none")
    ev["label"] = ev["type"].map(PREP["labels"])
    return ev

def task_span(raw, ev, pad=2.0):
    return max(ev["trigger_s"].min() - pad, 0), min(ev["trigger_s"].max() + pad, raw.times[-1])

def tremor_index(raw, tspan):
    """Share of accelerometer power in the 4-6 Hz tremor band (out of 1-20 Hz)."""
    d = raw.get_data(picks=["X", "Y", "Z"], tmin=tspan[0], tmax=tspan[1])
    f, p = welch(d - d.mean(axis=1, keepdims=True), fs=raw.info["sfreq"], nperseg=1024)
    p = p.sum(axis=0)
    band = p[(f >= 4) & (f <= 6)].sum()
    total = p[(f >= 1) & (f <= 20)].sum()
    return float(band / total), float(np.log10(band + 1e-30))

# 3. Bad channels and cleaning
def robust_z(x):
    med = np.median(x)
    mad = np.median(np.abs(x - med)) * 1.4826 + 1e-12
    return (x - med) / mad

def variance_bad_channels(raw, tspan):
    """Flat channels, or channels with extreme variance after average reference and VEOG removal."""
    picks = raw.copy().pick("eeg").ch_names
    d = raw.get_data(picks=picks, tmin=tspan[0], tmax=tspan[1])
    flat = d.std(axis=1) < 0.1e-6
    flat[picks.index(PREP["ref_channel"])] = False  # CPz is all zeros before re-referencing
    d = d - d.mean(axis=0, keepdims=True)
    eog = raw.get_data(picks="eog", tmin=tspan[0], tmax=tspan[1])
    eog = np.vstack([eog - eog.mean(axis=1, keepdims=True), np.ones(eog.shape[1])])
    beta, *_ = np.linalg.lstsq(eog.T, d.T, rcond=None)
    d = d - (eog.T @ beta).T
    z = robust_z(np.log(d.std(axis=1) + 1e-15))
    return [ch for ch, zi, fl in zip(picks, z, flat) if zi > PREP["bad_chan_z"] or fl]

def clean_raw(raw_filt, bads, eog_regression):
    raw = raw_filt.copy()
    raw.info["bads"] = list(bads)
    if bads:
        raw.interpolate_bads(reset_bads=True, mode="accurate")
    raw.set_eeg_reference("average", projection=False)
    if eog_regression:
        model = mne.preprocessing.EOGRegression(picks="eeg", picks_artifact="eog").fit(raw)
        raw = model.apply(raw)
    return raw

# 4. Epochs
def make_epochs(raw, ev):
    sf = raw.info["sfreq"]
    samples = raw.first_samp + np.round(ev["onset_s"].to_numpy() * sf).astype(int)
    events = np.c_[samples, np.zeros(len(ev), int), ev["label"].to_numpy()]
    return mne.Epochs(raw, events, event_id=PREP["labels"],
                      tmin=PREP["store_window"][0], tmax=PREP["store_window"][1], baseline=None,
                      picks="eeg", decim=int(round(sf / PREP["sfreq_out"])), preload=True,
                      reject=None, flat=None, reject_by_annotation=False, metadata=ev, on_missing="ignore")

def max_amplitude(epochs):
    """Max |amplitude| in uV per epoch and channel, after baseline, inside the analysis window."""
    t = epochs.times
    X = epochs.get_data() * 1e6
    base = X[:, :, (t >= PREP["baseline"][0]) & (t <= PREP["baseline"][1])].mean(axis=2, keepdims=True)
    win = (t >= PREP["window"][0]) & (t <= PREP["window"][1])
    return np.abs(X[:, :, win] - base).max(axis=2)

# 5. One session
def preprocess_session(s, epoch_dir):
    raw0 = load_raw(s["raw_path"])
    ev = sound_events(raw0)
    tspan = task_span(raw0, ev)
    tremor_frac, tremor_logpow = tremor_index(raw0, tspan)

    raw = mne.add_reference_channels(raw0.copy(), PREP["ref_channel"])
    raw.set_montage("standard_1005", on_missing="ignore")
    raw.filter(PREP["l_freq"], PREP["h_freq"], picks=["eeg", "eog"],
               skip_by_annotation=["edge", "boundary"], phase="zero")

    bads = variance_bad_channels(raw, tspan)
    epochs = make_epochs(clean_raw(raw, bads, eog_regression=False), ev)
    use_reg = False
    if PREP["eog_regression"]:
        # Keep VEOG regression only if it lowers amplitudes; a broken VEOG electrode adds noise
        ep_reg = make_epochs(clean_raw(raw, bads, eog_regression=True), ev)
        if np.median(max_amplitude(ep_reg).max(axis=1)) <= np.median(max_amplitude(epochs).max(axis=1)):
            epochs, use_reg = ep_reg, True

    # Second pass: one channel breaking the amplitude rule in many epochs is a bad channel
    frac = (max_amplitude(epochs) > PREP["reject_uv"]).mean(axis=0)
    extra = [ch for ch, fr in zip(epochs.ch_names, frac)
             if fr > PREP["bad_chan_epoch_frac"] and fr > 3 * np.median(frac) and ch not in bads]
    if extra:
        bads = bads + extra
        epochs = make_epochs(clean_raw(raw, bads, eog_regression=use_reg), ev)

    # Flag rejected epochs instead of deleting them
    md = epochs.metadata.copy()
    md["max_abs_uv"] = max_amplitude(epochs).max(axis=1)
    md["reject"] = md["max_abs_uv"] > PREP["reject_uv"]
    for k in ("subject", "session", "group", "condition"):
        md[k] = s[k]
    epochs.metadata = md
    epochs.save(epoch_dir / f"{s['key']}-epo.fif", overwrite=True, fmt="single")

    summary = {
        "subject": s["subject"], "session": s["session"], "group": s["group"], "condition": s["condition"],
        "n_channels": len(epochs.ch_names), "bad_channels": ",".join(bads), "n_bad": len(bads),
        "too_many_bads": len(bads) > PREP["max_interp_frac"] * len(epochs.ch_names),
        "n_internal_boundaries": sum(a["description"] == "boundary" and a["onset"] > 0 for a in raw0.annotations),
        "eog_regression": use_reg, "block_method": md["block_method"].iloc[0],
        "tremor_frac": tremor_frac, "tremor_logpow": tremor_logpow,
    }
    for kind in ("target", "standard", "novel"):
        is_kind = md["type"] == kind
        summary[f"n_{kind}"] = int(is_kind.sum())
        summary[f"kept_{kind}"] = int((is_kind & ~md["reject"]).sum())
    for b in (1, 2):
        summary[f"n_block{b}"] = int((md["block"] == b).sum())
    return summary

def run_one(s, epoch_dir):
    mne.set_log_level("ERROR")  # set here so each parallel worker is quiet
    try:
        return preprocess_session(s, epoch_dir)
    except Exception as e:
        return {"subject": s["subject"], "session": s["session"], "error": f"{type(e).__name__}: {e}"}

# 6. Run preprocessing
parser = argparse.ArgumentParser()
parser.add_argument("--raw", default="data/raw/ds003490")
parser.add_argument("--out", default="p300pd_preprocessed")
parser.add_argument("--subjects", nargs="*")
parser.add_argument("--jobs", type=int, default=PREP["jobs"])
args = parser.parse_args()

raw_dir, out = Path(args.raw), Path(args.out)
epoch_dir = out / "epochs"
epoch_dir.mkdir(parents=True, exist_ok=True)
todo = [s for s in list_sessions(raw_dir)
        if s["raw_path"].exists() and (args.subjects is None or s["subject"] in args.subjects)]
if not todo:
    raise FileNotFoundError(f"No raw sessions found in {raw_dir}")
print(f"preprocessing {len(todo)} sessions", flush=True)

rows = Parallel(n_jobs=args.jobs, verbose=5)(delayed(run_one)(s, epoch_dir) for s in todo)
df = pd.DataFrame(rows).sort_values(["subject", "session"]).reset_index(drop=True)
df.to_csv(out / "preprocessing_summary.csv", index=False)

if "error" in df and df["error"].notna().any():
    print(df.loc[df["error"].notna(), ["subject", "session", "error"]].to_string(index=False))
    df = df[df["error"].isna()]
cols = ["kept_target", "kept_standard", "kept_novel", "n_bad", "tremor_frac"]
print(df.groupby("condition")[cols].mean().round(2).to_string())
print(f"saved {out / 'preprocessing_summary.csv'}")
