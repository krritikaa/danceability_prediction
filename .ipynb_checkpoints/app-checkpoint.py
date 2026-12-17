
import streamlit as st
import pandas as pd
import joblib

# Load saved models
preprocessor = joblib.load('preprocessor.pkl')
model = joblib.load('random_forest_model.pkl')

# Page configuration
st.set_page_config(
    page_title="Song Danceability Predictor",
    page_icon="🎵",
    layout="centered"
)

st.title("Song Danceability Predictor")
st.write(
    "Enter the audio characteristics of a song "
    "to predict whether it is danceable."
)

st.info(
    "This model uses a danceability threshold of 0.50 "
    "to classify songs."
)

# Input form
with st.form("prediction_form"):

    st.subheader("Song Information")

    popularity = st.slider("Popularity", 0, 100, 50)

    release_year = st.number_input(
        "Release Year", min_value=1900,
        max_value=2026, value=2020
    )

    duration_seconds = st.number_input(
        "Duration (seconds)",
        min_value=1,
        max_value=10000,
        value=210
    )

    st.subheader("Audio Features")

    energy = st.slider("Energy", 0.0, 1.0, 0.5)
    loudness = st.slider("Loudness (dB)", -60.0, 5.0, -10.0)
    speechiness = st.slider("Speechiness", 0.0, 1.0, 0.05)
    acousticness = st.slider("Acousticness", 0.0, 1.0, 0.5)
    instrumentalness = st.slider("Instrumentalness", 0.0, 1.0, 0.0)
    liveness = st.slider("Liveness", 0.0, 1.0, 0.15)
    valence = st.slider("Valence", 0.0, 1.0, 0.5)
    tempo = st.slider("Tempo (BPM)", 1.0, 250.0, 120.0)

    st.subheader("Musical Characteristics")

    explicit = st.selectbox(
        "Explicit Content",
        options=[0, 1],
        format_func=lambda x: "Yes" if x == 1 else "No"
    )

    key = st.selectbox(
        "Musical Key",
        options=list(range(12)),
        format_func=lambda x: [
            "C", "C#/Db", "D", "D#/Eb",
            "E", "F", "F#/Gb", "G",
            "G#/Ab", "A", "A#/Bb", "B"
        ][x]
    )

    mode = st.selectbox(
        "Mode",
        options=[0, 1],
        format_func=lambda x: "Minor" if x == 0 else "Major"
    )

    time_signature = st.selectbox(
        "Time Signature",
        options=[1, 3, 4, 5]
    )

    submitted = st.form_submit_button(
        "Predict Danceability"
    )

# Prediction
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

    # Apply preprocessing
    processed_data = preprocessor.transform(input_data)

    # Predict
    prediction = model.predict(processed_data)[0]

    probabilities = model.predict_proba(processed_data)[0]

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("🎉 This song is predicted to be DANCEABLE!")
    else:
        st.warning("This song is predicted to be NOT DANCEABLE.")

    st.write(
        f"Prediction confidence: "
        f"{probabilities[prediction] * 100:.2f}%"
    )

    st.caption(
        "Confidence represents the model's predicted probability "
        "for the selected class, not a guarantee of correctness."
    )
