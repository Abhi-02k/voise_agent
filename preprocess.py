import os
import glob
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt

def get_audio_files(directory):
    return glob.glob(os.path.join(directory, "*.wav"))

def process_audio(file_path, sr=22050, n_mels=128, max_frames=128):
    # Load audio
    y, sr = librosa.load(file_path, sr=sr)
    
    # Calculate target length in samples to get exactly max_frames
    # hop_length is 512 by default
    hop_length = 512
    target_length = max_frames * hop_length
    
    # Pad or truncate audio signal to achieve uniform spectrogram size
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
    
    # Ensure shape is exactly 128x128 (in case of tiny rounding differences)
    if S_db.shape[1] > max_frames:
        S_db = S_db[:, :max_frames]
    elif S_db.shape[1] < max_frames:
        S_db = np.pad(S_db, ((0,0), (0, max(0, max_frames - S_db.shape[1]))))
        
    return S_db

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    real_dir = os.path.join(base_dir, "data", "real")
    fake_dir = os.path.join(base_dir, "data", "fake")
    
    real_files = get_audio_files(real_dir)
    fake_files = get_audio_files(fake_dir)
    
    if not real_files and not fake_files:
        print(f"No .wav files found in {real_dir} or {fake_dir}!")
        print("Please ensure you have audio data before running preprocessing.")
        return
        
    processed_data = []
    labels = []
    
    print(f"Processing {len(real_files)} Real files...")
    for f in real_files:
        spec = process_audio(f)
        processed_data.append(spec)
        labels.append(0) # 0 for Real
        
    print(f"Processing {len(fake_files)} Fake files...")
    for f in fake_files:
        spec = process_audio(f)
        processed_data.append(spec)
        labels.append(1) # 1 for Fake
        
    if processed_data:
        processed_data = np.array(processed_data)
        labels = np.array(labels)
        
        # Save NumPy arrays
        np.save(os.path.join(base_dir, "processed_data.npy"), processed_data)
        np.save(os.path.join(base_dir, "labels.npy"), labels)
        print(f"Saved processed_data.npy with shape {processed_data.shape}")
        print(f"Saved labels.npy with shape {labels.shape}")
        
        # Plot one real and one fake spectrogram for comparison
        if real_files and fake_files:
            plt.figure(figsize=(12, 5))
            
            # Plot Real
            plt.subplot(1, 2, 1)
            real_idx = labels.tolist().index(0)
            librosa.display.specshow(processed_data[real_idx], x_axis='time', y_axis='mel', sr=22050)
            plt.colorbar(format='%+2.0f dB')
            plt.title('Mel-spectrogram (Real)')
            
            # Plot Fake
            plt.subplot(1, 2, 2)
            fake_idx = labels.tolist().index(1)
            librosa.display.specshow(processed_data[fake_idx], x_axis='time', y_axis='mel', sr=22050)
            plt.colorbar(format='%+2.0f dB')
            plt.title('Mel-spectrogram (Fake)')
            
            plt.tight_layout()
            
            # Save the plot to the conversation artifacts directory
            artifacts_dir = r"C:\Users\ABHAY\.gemini\antigravity\brain\7c34a90e-21b9-49af-bdf5-0cdd4522649f\artifacts"
            os.makedirs(artifacts_dir, exist_ok=True)
            plot_path = os.path.join(artifacts_dir, "spectrogram_comparison.png")
            plt.savefig(plot_path)
            print(f"Saved comparison plot to {plot_path}")

if __name__ == "__main__":
    main()
