
from audio_features import extract_features

features = extract_features("bensound-cozycoffeehouse.mp3")

for feature, value in features.items():
    print(f"{feature}: {value}")
