# fuse_two_whisper.py
import torch
import numpy as np
from transformers import pipeline
import soundfile as sf
import os

# ────────────────────────────────────────────────
#  Change these two paths to YOUR models
# ────────────────────────────────────────────────

# Update this path to your actual Sinhala model location
SINHALA_MODEL_PATH = "openai/whisper-small"  # Replace with your fine-tuned Sinhala model path
# example: "/Users/dananjayaariyasena/Desktop/my_models/whisper-small-sinhala-finetuned"

ENGLISH_MODEL_PATH = "openai/whisper-large-v3"
# you can also use "openai/whisper-large-v3-turbo" (faster)

# ────────────────────────────────────────────────

def load_models():
    """Load both Whisper models with GPU support if available"""
    device = 0 if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    
    print(f"Using device: {'GPU' if torch.cuda.is_available() else 'CPU'}")
    
    print("Loading Sinhala model ... (can take 30–90 seconds)")
    try:
        pipe_si = pipeline(
            "automatic-speech-recognition",
            model=SINHALA_MODEL_PATH,
            torch_dtype=torch_dtype,
            device=device
        )
        print("✅ Sinhala model loaded successfully")
    except Exception as e:
        print(f"❌ Error loading Sinhala model: {e}")
        print("💡 Using default Whisper model instead")
        pipe_si = pipeline(
            "automatic-speech-recognition",
            model="openai/whisper-small",
            torch_dtype=torch_dtype,
            device=device
        )

    print("Loading English/multilingual model ...")
    try:
        pipe_en = pipeline(
            "automatic-speech-recognition",
            model=ENGLISH_MODEL_PATH,
            torch_dtype=torch_dtype,
            device=device
        )
        print("✅ English model loaded successfully")
    except Exception as e:
        print(f"❌ Error loading English model: {e}")
        return None, None
    
    return pipe_si, pipe_en

def detect_sinhala_content(text):
    """Detect if text contains Sinhala characters"""
    sinhala_chars = ['අ', 'ආ', 'ඇ', 'ඈ', 'ඉ', 'ඊ', 'උ', 'ඌ', 'ඍ', 'ඎ', 'ඏ', 'ඐ', 'එ', 'ඒ', 'ඓ', 'ඔ', 'ඕ', 'ඖ',
                     'ක', 'ග', 'ඟ', 'ච', 'ජ', 'ඤ', 'ට', 'ඩ', 'ණ', 'ත', 'ද', 'න', 'ප', 'බ', 'ම', 'ය', 'ර', 'ල',
                     'ව', 'ස', 'හ', 'ළ', 'ෆ', '්', 'ා', 'ි', 'ී', 'ු', 'ූ', 'ෘ', 'ෙ', 'ේ', 'ො', 'ෝ', 'ෞ', 'ං', 'ඃ']
    return any(char in text for char in sinhala_chars)


def prepare_audio(audio):
    """Convert audio to a mono float32 waveform for Whisper."""
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    audio = audio.astype(np.float32)
    peak = np.max(np.abs(audio)) if len(audio) else 0.0
    if peak > 0:
        audio = audio / peak

    return audio

def fuse_transcribe(audio_file, pipe_si, pipe_en):
    """Transcribe audio using both models and return the better result"""
    
    # Check if audio file exists
    if not os.path.exists(audio_file):
        return f"❌ Error: Audio file '{audio_file}' not found!"
    
    # Read audio (supports .wav, .mp3, .m4a, etc.)
    try:
        audio, sr = sf.read(audio_file)
        audio = prepare_audio(audio)
        print(f"📁 Loaded audio: {audio_file} (sample rate: {sr}Hz, duration: {len(audio)/sr:.2f}s)")
    except Exception as e:
        return f"❌ Error reading audio file: {e}"
    
    print("\n🎯 Running Sinhala model...")
    try:
        result_si = pipe_si(
            {"array": audio, "sampling_rate": sr},
            generate_kwargs={"language": "si", "task": "transcribe"},
            return_timestamps=False
        )
        text_si = result_si["text"].strip()
        print(f"   Sinhala result: {text_si[:100]}...")
    except Exception as e:
        print(f"❌ Sinhala model error: {e}")
        text_si = ""

    print("\n🎯 Running English/multilingual model...")
    try:
        result_en = pipe_en(
            {"array": audio, "sampling_rate": sr},
            generate_kwargs={"language": "en", "task": "transcribe"},
            return_timestamps=False
        )
        text_en = result_en["text"].strip()
        print(f"   English result: {text_en[:100]}...")
    except Exception as e:
        print(f"❌ English model error: {e}")
        text_en = ""

    # ── Fusion logic ───────────────────────────────────────────
    # Improved logic with multiple criteria
    # ────────────────────────────────────────────────────────────
    
    len_si = len(text_si.split())
    len_en = len(text_en.split())
    has_sinhala = detect_sinhala_content(text_si)
    
    print(f"\n📊 Analysis:")
    print(f"   Sinhala words: {len_si}, Contains Sinhala chars: {has_sinhala}")
    print(f"   English words: {len_en}")
    
    # Decision logic
    if has_sinhala and len_si > 2:  # Strong Sinhala signal
        chosen = "Sinhala"
        result = text_si
    elif len_si > len_en + 5:  # Sinhala model produced significantly more words
        chosen = "Sinhala"
        result = text_si
    elif len_en > len_si + 3:  # English model produced more words
        chosen = "English"
        result = text_en
    elif len_en > 0:  # Default to English if it has content
        chosen = "English"
        result = text_en
    else:  # Fallback to Sinhala
        chosen = "Sinhala"
        result = text_si
    
    print(f"🎯 → Chose {chosen} model")
    
    # Optional: return both for debugging
    debug_mode = False
    if debug_mode:
        return f"[SINHALA] {text_si}\n[ENGLISH] {text_en}\n[CHOSEN] {result}"
    
    return result

def main():
    """Main function to test the fusion system"""
    print("🚀 Smart Classroom STT - Two Whisper Model Fusion")
    print("=" * 60)
    
    # Load models
    pipe_si, pipe_en = load_models()
    if pipe_si is None or pipe_en is None:
        print("❌ Failed to load models. Exiting.")
        return
    
    # List available audio files in current directory
    audio_extensions = ['.wav', '.mp3', '.m4a', '.flac', '.ogg']
    audio_files = [f for f in os.listdir('.') if any(f.lower().endswith(ext) for ext in audio_extensions)]
    
    if audio_files:
        print(f"\n📂 Found {len(audio_files)} audio file(s):")
        for i, file in enumerate(audio_files, 1):
            print(f"   {i}. {file}")
        
        # Test with second audio file for variety
        test_audio = audio_files[1] if len(audio_files) > 1 else audio_files[0]
        print(f"\n🎵 Testing with: {test_audio}")
    else:
        # Create a test audio filename (you can change this)
        test_audio = "classroom_lecture_1.wav"
        print(f"\n💡 No audio files found. Looking for: {test_audio}")
        print("   Please add an audio file to the project folder and update the filename below.")
    
    print("\n" + "=" * 60)
    print("🎯 FINAL TRANSCRIPTION:")
    print("=" * 60)
    
    result = fuse_transcribe(test_audio, pipe_si, pipe_en)
    print(f"\n{result}")
    
    print("\n" + "=" * 60)
    print("✅ Transcription complete!")

# ── How to run ───────────────────────────────────────────────
if __name__ == "__main__":
    main()
