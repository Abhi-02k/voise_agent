import os
import glob
import numpy as np
import librosa

def get_audio_files(directory, max_files=2500):
    files = glob.glob(os.path.join(directory, "*.wav"))
    return files[:max_files]

def process_audio(file_path, sr=22050, n_mels=128, max_frames=128):
    try:
        # Load audio
        y, sr = librosa.load(file_path, sr=sr)
        
        # Calculate target length in samples
        hop_length = 512
        target_length = max_frames * hop_length
        
        # Pad or truncate audio signal to achieve uniform spectrogram size
        if len(y) > target_length:
            y = y[:target_length]
        else:
            y = np.pad(y, (0, max(0, target_length - len(y))))
            
        # Generate Mel-spectrogram
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, hop_length=hop_length)
        
        # Convert to log scale (dB) - Power-to-DB scaling
        S_db = librosa.power_to_db(S, ref=np.max)
        
        # Normalize to [0, 1] so the model focuses on patterns, not volume
        diff = np.max(S_db) - np.min(S_db)
        if diff == 0:
            diff = 1e-9
        S_db = (S_db - np.min(S_db)) / diff
        
        # Ensure shape is exactly 128x128
        if S_db.shape[1] > max_frames:
            S_db = S_db[:, :max_frames]
        elif S_db.shape[1] < max_frames:
            S_db = np.pad(S_db, ((0,0), (0, max(0, max_frames - S_db.shape[1]))))
            
        return S_db
    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Target directories provided by the user
    real_dir = r"D:\8gdata\for-2sec\for-2seconds\training\real"
    fake_dir = r"D:\8gdata\for-2sec\for-2seconds\training\fake"
    
    print(f"Scanning Real directory: {real_dir}")
    real_files = get_audio_files(real_dir, 2500)
    print(f"Found {len(real_files)} Real files.")
    
    print(f"Scanning Fake directory: {fake_dir}")
    fake_files = get_audio_files(fake_dir, 2500)
    print(f"Found {len(fake_files)} Fake files.")
    
    if not real_files and not fake_files:
        print("Error: No .wav files found in the specified directories!")
        print("Please check the paths and ensure .wav files exist.")
        return
        
    processed_data = []
    labels = []
    
    print(f"Processing Real files...")
    for i, f in enumerate(real_files):
        if i > 0 and i % 500 == 0:
            print(f"  Processed {i}/{len(real_files)} Real files...")
        spec = process_audio(f)
        if spec is not None:
            processed_data.append(spec)
            labels.append(0) # 0 for Real
            
    print(f"Processing Fake files...")
    for i, f in enumerate(fake_files):
        if i > 0 and i % 500 == 0:
            print(f"  Processed {i}/{len(fake_files)} Fake files...")
        spec = process_audio(f)
        if spec is not None:
            processed_data.append(spec)
            labels.append(1) # 1 for Fake
            
    if processed_data:
        processed_data = np.array(processed_data)
        labels = np.array(labels)
        
        # Save NumPy arrays to the project folder
        out_data_path = os.path.join(base_dir, "X_train_final.npy")
        out_labels_path = os.path.join(base_dir, "y_train_final.npy")
        
        np.save(out_data_path, processed_data)
        np.save(out_labels_path, labels)
        print("\n---------------------------------------------------------")
        print(f"Successfully saved data to {out_data_path} with shape {processed_data.shape}")
        print(f"Successfully saved labels to {out_labels_path} with shape {labels.shape}")
        print("---------------------------------------------------------")

if __name__ == "__main__":
    main()
