import os
import tempfile

import joblib
import pandas as pd
import streamlit as st

from features import extract

# Load saved models
preprocessor = joblib.load('preprocessor.pkl')
model = joblib.load('random_forest_model.pkl')

st.set_page_config(page_title="Song Danceability Predictor", page_icon="🎵", layout="centered")

st.title("Song Danceability Predictor")
st.write("Upload a song to auto-fill its audio features, or enter them by hand, "
         "then predict whether it is danceable.")
st.info("This model uses a danceability threshold of 0.50 to classify songs.")

# ---------- Audio upload: fills the form fields below ----------
song = st.file_uploader("Upload a song (optional)", type=["mp3", "wav", "flac", "ogg", "m4a"])
if song is not None:
    sig = (song.name, song.size)
    if st.session_state.get("_song_sig") != sig:      # analyse each new file once
        with st.spinner("Analysing audio…"):
            suffix = os.path.splitext(song.name)[1]
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
                f.write(song.getbuffer())
                tmp = f.name
            try:
                feats = extract(tmp)
                st.session_state.update(
                    energy=float(round(feats["energy"], 2)),
                    loudness=float(round(feats["loudness"], 1)),
                    tempo=float(min(max(round(feats["tempo"], 1), 1.0), 250.0)),
                    duration_seconds=int(max(1, round(feats["duration_ms"] / 1000))),
                    key=int(feats["key"]),
                    mode=int(feats["mode"]),
                    time_signature=int(feats["time_signature"]),
                    _song_sig=sig,
                )
            except Exception as e:
                st.error(f"Could not analyse this file: {e}")
            finally:
                os.remove(tmp)
    if st.session_state.get("_song_sig") == sig:
        st.audio(song)
        st.success("Filled in: energy (estimate), loudness, tempo, duration, key, mode, "
                   "time signature (assumed 4/4). You can still edit any value below.")
        st.caption("Popularity, release year, speechiness, acousticness, instrumentalness, "
                   "liveness and valence can't be measured reliably from audio. Set them yourself.")

# ---------- Input form ----------
with st.form("prediction_form"):

    st.subheader("Song Information")
    popularity = st.slider("Popularity", 0, 100, 50)
    release_year = st.number_input("Release Year", min_value=1900, max_value=2026, value=2020)
    duration_seconds = st.number_input("Duration (seconds)", min_value=1, max_value=10000,
                                       value=210, key="duration_seconds")

    st.subheader("Audio Features")
    energy = st.slider("Energy", 0.0, 1.0, 0.5, key="energy")
    loudness = st.slider("Loudness (dB)", -60.0, 5.0, -10.0, key="loudness")
    speechiness = st.slider("Speechiness", 0.0, 1.0, 0.05)
    acousticness = st.slider("Acousticness", 0.0, 1.0, 0.5)
    instrumentalness = st.slider("Instrumentalness", 0.0, 1.0, 0.0)
    liveness = st.slider("Liveness", 0.0, 1.0, 0.15)
    valence = st.slider("Valence", 0.0, 1.0, 0.5)
    tempo = st.slider("Tempo (BPM)", 1.0, 250.0, 120.0, key="tempo")

    st.subheader("Musical Characteristics")
    explicit = st.selectbox("Explicit Content", options=[0, 1],
                            format_func=lambda x: "Yes" if x == 1 else "No")
    key = st.selectbox("Musical Key", options=list(range(12)), key="key",
                       format_func=lambda x: ["C", "C#/Db", "D", "D#/Eb", "E", "F",
                                              "F#/Gb", "G", "G#/Ab", "A", "A#/Bb", "B"][x])
    mode = st.selectbox("Mode", options=[0, 1], key="mode",
                        format_func=lambda x: "Minor" if x == 0 else "Major")
    time_signature = st.selectbox("Time Signature", options=[1, 3, 4, 5], index=2,
                                  key="time_signature")

    submitted = st.form_submit_button("Predict Danceability")

# ---------- Prediction ----------
if submitted:
    input_data = pd.DataFrame([{
        'popularity': popularity,
        'duration_ms': duration_seconds * 1000,
        'energy': energy,
        'loudness': loudness,
        'speechiness': speechiness,
        'acousticness': acousticness,
        'instrumentalness': instrumentalness,
        'liveness': liveness,
        'valence': valence,
        'tempo': tempo,
        'release_year': release_year,
        'explicit': explicit,
        'key': key,
        'mode': mode,
        'time_signature': time_signature
    }])

    processed_data = preprocessor.transform(input_data)
    prediction = model.predict(processed_data)[0]
    probabilities = model.predict_proba(processed_data)[0]

    st.divider()
    st.subheader("Prediction Result")
    if prediction == 1:
        st.success("🎉 This song is predicted to be DANCEABLE!")
    else:
        st.warning("This song is predicted to be NOT DANCEABLE.")

    st.write(f"Prediction confidence: {probabilities[prediction] * 100:.2f}%")
    st.caption("Confidence represents the model's predicted probability "
               "for the selected class, not a guarantee of correctness.")