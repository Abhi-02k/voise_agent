import os
import glob
import numpy as np
import librosa
import tensorflow as tf

def predict_audio(file_path, model):
    # Same preprocessing parameters used in training
    sr = 22050
    n_mels = 128
    max_frames = 128
    hop_length = 512
    target_length = max_frames * hop_length
    
    # Load audio
    y, sr = librosa.load(file_path, sr=sr)
    
    # Pad or truncate audio signal to match training size exactly
    if len(y) > target_length:
        y = y[:target_length]
    else:
        y = np.pad(y, (0, max(0, target_length - len(y))))
        
    # Generate Mel-spectrogram
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, hop_length=hop_length)
    
    # Convert to log scale (dB)
    S_db = librosa.power_to_db(S, ref=np.max)
    
    # Normalize to [0, 1] so the model focuses on patterns, not volume
    S_db = (S_db - np.min(S_db)) / (np.max(S_db) - np.min(S_db) + 1e-9)
    
    # Ensure shape is exactly 128x128
    if S_db.shape[1] > max_frames:
        S_db = S_db[:, :max_frames]
    elif S_db.shape[1] < max_frames:
        S_db = np.pad(S_db, ((0,0), (0, max(0, max_frames - S_db.shape[1]))))
        
    # Reshape for model input: (batch_size, height, width, channels)
    # The CNN model expects a shape of (1, 128, 128, 1)
    input_data = np.expand_dims(S_db, axis=0)      # Add the batch dimension
    input_data = np.expand_dims(input_data, axis=-1) # Add the channel dimension
    
    # Run the prediction
    # model.predict returns an array of shape (batch_size, num_classes), so we take [0][0]
    score = model.predict(input_data, verbose=0)[0][0]
    return score

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "deepfake_detector.h5")
    
    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        print("Please run train_model.py first.")
        return
        
    print("Loading the trained model...")
    model = tf.keras.models.load_model(model_path)
    
    real_dir = os.path.join(base_dir, "data", "real")
    fake_dir = os.path.join(base_dir, "data", "fake")
    
    # Get one file from each directory
    real_files = glob.glob(os.path.join(real_dir, "*.wav"))
    fake_files = glob.glob(os.path.join(fake_dir, "*.wav"))
    
    if not real_files or not fake_files:
        print("Error: Could not find audio files to test in both folders.")
        return
        
    test_real_file = real_files[0]
    test_fake_file = fake_files[0]
    
    print("\n----------------------------------------")
    print("--- Testing 'Real' Audio Sample ---")
    print(f"File: {os.path.basename(test_real_file)}")
    score_real = predict_audio(test_real_file, model)
    # A score closer to 0 means Real, closer to 1 means Fake
    label_real = "FAKE" if score_real > 0.5 else "REAL"
    print(f"Score: {score_real:.4f} -> Prediction: {label_real}")
    
    print("\n----------------------------------------")
    print("--- Testing 'Fake' Audio Sample ---")
    print(f"File: {os.path.basename(test_fake_file)}")
    score_fake = predict_audio(test_fake_file, model)
    label_fake = "FAKE" if score_fake > 0.5 else "REAL"
    print(f"Score: {score_fake:.4f} -> Prediction: {label_fake}")
    print("----------------------------------------\n")

if __name__ == "__main__":
    main()
