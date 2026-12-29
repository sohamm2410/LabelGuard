import librosa
import numpy as np

def extract_mfcc(file_path):

    # 1. Load audio
    audio, sr = librosa.load(
        file_path,
        sr=22050,
        mono=True
    )

    # 2. Peak normalization
    max_amplitude = np.max(np.abs(audio))

    if max_amplitude > 0:
        audio = audio / max_amplitude

    # 3. Standardize duration to 5 seconds
    required_samples = 22050 * 5

    if len(audio) > required_samples:

        audio = audio[:required_samples]

    elif len(audio) < required_samples:

        audio = np.pad(
            audio,
            (0, required_samples - len(audio))
        )

    # 4. Extract MFCC
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=22050,
        n_mfcc=20
    )

    # 5. Calculate mean and standard deviation
    mfcc_mean = np.mean(mfcc, axis=1)

    mfcc_std = np.std(mfcc, axis=1)

    # 6. Combine features
    features = np.concatenate([
        mfcc_mean,
        mfcc_std
    ])

    return features