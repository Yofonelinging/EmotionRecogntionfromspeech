import librosa
import numpy as np
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout

# --- 1. Feature Extraction (MFCCs) ---
def extract_mfcc(file_path):
    # Load audio file
    audio, sample_rate = librosa.load(file_path, duration=2.5, offset=0.5)
    # Extract MFCCs (Mel-Frequency Cepstral Coefficients)
    mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
    # Average over time to get a single vector per audio file
    mfccs_scaled = np.mean(mfccs.T, axis=0)
    return mfccs_scaled

# --- 2. Load Data (Placeholder Logic) ---
# Replace 'path_to_dataset' with your actual folder path
# specific logic depends on if you use TESS, RAVDESS, or EMO-DB
def load_data(data_path):
    x, y = [], []
    for file in os.listdir(data_path):
        # Example: parsing RAVDESS filename (03-01-01-01-01-01-01.wav)
        # 3rd part represents emotion
        if file.endswith(".wav"):
            path = os.path.join(data_path, file)
            emotion = file.split("-")[2] # Adjust index based on dataset
            feature = extract_mfcc(path)
            x.append(feature)
            y.append(emotion)
    return np.array(x), np.array(y)

X, y = load_data("path_to_dataset")
lb = LabelEncoder()
y = lb.fit_transform(y)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Reshape for LSTM (samples, time_steps, features)
X_train = np.expand_dims(X_train, axis=2)
X_test = np.expand_dims(X_test, axis=2)

# --- 3. Build LSTM Model ---
model = Sequential([
    # LSTM layer as requested in "Key Features"
    LSTM(128, return_sequences=False, input_shape=(40, 1)), 
    Dropout(0.2),
    Dense(64, activation='relu'),
    Dropout(0.2),
    Dense(8, activation='softmax') # Assuming 8 emotions in RAVDESS
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

model.fit(X_train, y_train, batch_size=32, epochs=50, validation_data=(X_test, y_test))
print("Task 2 Model Architecture Ready.")
model.summary()