"""Project-wide paths and analysis parameters (one place to change them)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "ds003490"
DERIV_DIR = ROOT / "data" / "derivatives"
EPOCH_DIR = DERIV_DIR / "epochs"
RESULTS_DIR = ROOT / "results"

# Trigger codes (see stimuli/Rest_With_3AOB.m: trigger = 200 + MEGA, 0=target, 1=standard, 2=novel)
EVENT_IDS = {"target": "S200", "standard": "S201", "novel": "S202"}
LABEL = {"target": 1, "standard": 0, "novel": 2}

# The 660/440 Hz tones reach the ear ~450 ms after their trigger (PsychPortAudio latency);
# the authors' own Step4 script shifts S200/S201 by +450 ms and leaves S202 (novel) at 0.
# scripts/02_check_timing.py re-estimates these from the data.
ONSET_DELAY_S = {"target": 0.450, "standard": 0.450, "novel": 0.0}

# Channels the authors removed (ear-adjacent, frequently contaminated): FT9, FT10, TP9, TP10.
DROP_CHANNELS = ["FT9", "FT10", "TP9", "TP10"]
REF_CHANNEL = "CPz"  # online reference, re-added as a real channel before average reference

# Preprocessing (proposal, section 2)
L_FREQ, H_FREQ = 0.1, 12.0
SFREQ_OUT = 100.0
STORE_TMIN, STORE_TMAX = -0.5, 1.0     # stored epoch span (unbaselined) relative to sound onset
TMIN, TMAX = -0.2, 0.8                 # analysis window
BASELINE = (-0.2, 0.0)
REJECT_UV = 100.0                      # drop epoch if any EEG channel exceeds +/-100 uV in TMIN..TMAX
EOG_REGRESSION = True                  # remove VEOG-correlated activity before rejection
BAD_CHAN_Z = 3.5                       # robust z of log-variance above which a channel is interpolated
BAD_CHAN_EPOCH_FRAC = 0.30             # ... or if it alone exceeds +/-100 uV in >30% of epochs
MAX_INTERP_FRAC = 0.10                 # flag session if more than 10% of channels need interpolation

# Decoding
P3_CHANNEL = "Pz"
P3_WINDOW = (0.25, 0.50)
WINDOW_EDGES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]  # six 100 ms windows
N_SPLITS, N_REPEATS = 5, 5
RANDOM_STATE = 0
