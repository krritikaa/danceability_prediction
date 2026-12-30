"""Extract Spotify-style audio features from an audio file with librosa.

MEASURED from the audio: duration_ms, tempo, loudness, key, mode.
ESTIMATED: energy (from loudness, using the fit on your tracks.csv), time_signature (assumed 4).
NOT measurable (Spotify-proprietary ML outputs): acousticness, instrumentalness,
speechiness, liveness, valence. They get dataset medians unless the user overrides them.
"""
import numpy as np
import librosa
import pyloudnorm as pyln

KEY_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

# Medians from tracks.csv for the features that cannot be extracted
DEFAULTS = {"speechiness": 0.044, "acousticness": 0.425, "instrumentalness": 0.00002,
            "liveness": 0.139, "valence": 0.566, "explicit": 0}
NOT_MEASURABLE = ["valence", "speechiness", "acousticness", "liveness", "instrumentalness"]


def _key_mode(y, sr):
    chroma = librosa.feature.chroma_cqt(y=librosa.effects.harmonic(y), sr=sr).mean(axis=1)
    best = (-2, 0, 1)
    for mode, prof in ((1, MAJOR), (0, MINOR)):
        for k in range(12):
            r = np.corrcoef(chroma, np.roll(prof, k))[0, 1]
            if r > best[0]:
                best = (r, k, mode)
    return best[1], best[2]


def extract(path):
    y, sr = librosa.load(path, sr=22050, mono=True)
    if len(y) < sr * 5:
        raise ValueError("Audio is shorter than 5 seconds.")
    duration_ms = len(y) / sr * 1000

    onset = librosa.onset.onset_strength(y=y, sr=sr)
    # prior centred on 120 BPM (typical of the dataset) reduces half/double-tempo errors
    tempo = float(np.ravel(librosa.feature.tempo(onset_envelope=onset, sr=sr, start_bpm=120))[0])
    while tempo >= 200: tempo /= 2          # fold octave errors
    while 0 < tempo < 70: tempo *= 2

    lufs = pyln.Meter(sr).integrated_loudness(y.astype(np.float64))
    loudness = float(np.clip(lufs, -60, 5)) if np.isfinite(lufs) else -60.0

    key, mode = _key_mode(y, sr)
    energy = float(np.clip(0.0379 * loudness + 0.930, 0, 1))   # linear fit on tracks.csv

    return {"duration_ms": duration_ms, "log_duration": float(np.log(duration_ms)),
            "tempo": tempo, "loudness": loudness, "key": key, "mode": mode,
            "energy": energy, "time_signature": 4}


def build_row(model, feats, overrides=None):
    """One-row DataFrame in the column order the trained model expects."""
    import pandas as pd
    vals = {**DEFAULTS, **feats, **(overrides or {})}
    cols = getattr(model, "feature_names_in_", None)
    if cols is None:
        raise ValueError("Model has no feature_names_in_. Train it on a DataFrame, or edit build_row.")
    missing = [c for c in cols if c not in vals]
    if missing:
        raise ValueError(f"Model needs columns this app doesn't produce: {missing}")
    return pd.DataFrame([[vals[c] for c in cols]], columns=list(cols))