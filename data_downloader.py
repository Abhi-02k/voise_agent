import os
from datasets import load_dataset
import soundfile as sf

def main():
    print("Streaming dataset 'dima806/deepfake_audio_detection'...")
    # Stream the dataset so we don't download everything
    dataset = load_dataset("dima806/deepfake_audio_detection", split="train", streaming=True)
    
    # Create output directories
    base_dir = os.path.dirname(os.path.abspath(__file__))
    real_dir = os.path.join(base_dir, "data", "real")
    fake_dir = os.path.join(base_dir, "data", "fake")
    os.makedirs(real_dir, exist_ok=True)
    os.makedirs(fake_dir, exist_ok=True)
    
    real_count = 0
    fake_count = 0
    max_samples = 1000
    
    print(f"Downloading {max_samples} Real and {max_samples} Fake audio samples...")
    
    for item in dataset:
        if real_count >= max_samples and fake_count >= max_samples:
            break
            
        label = item['label']
        audio_data = item['audio']['array']
        sample_rate = item['audio']['sampling_rate']
        
        # label 0 is Real, label 1 is Fake
        if label == 0 and real_count < max_samples:
            filename = os.path.join(real_dir, f"real_sample_{real_count}.wav")
            sf.write(filename, audio_data, sample_rate)
            print(f"Saved {filename}")
            real_count += 1
        elif label == 1 and fake_count < max_samples:
            filename = os.path.join(fake_dir, f"fake_sample_{fake_count}.wav")
            sf.write(filename, audio_data, sample_rate)
            print(f"Saved {filename}")
            fake_count += 1

    print("Download completed successfully!")

if __name__ == "__main__":
    main()
