# test_setup.py
"""
Quick test to verify your two-Whisper setup is working
"""
import torch
import sys
import os

def test_setup():
    print("🧪 Testing Smart Classroom STT Setup")
    print("=" * 50)
    
    # Test Python version
    python_version = sys.version_info
    print(f"✅ Python: {python_version.major}.{python_version.minor}.{python_version.micro}")
    
    # Test PyTorch
    try:
        print(f"✅ PyTorch: {torch.__version__}")
        if torch.cuda.is_available():
            print(f"🚀 GPU Available: {torch.cuda.get_device_name(0)}")
        else:
            print("💻 Using CPU (no GPU detected)")
    except Exception as e:
        print(f"❌ PyTorch error: {e}")
    
    # Test transformers
    try:
        import transformers
        print(f"✅ Transformers: {transformers.__version__}")
    except Exception as e:
        print(f"❌ Transformers error: {e}")
    
    # Test soundfile
    try:
        import soundfile as sf
        print(f"✅ Soundfile: Available")
    except Exception as e:
        print(f"❌ Soundfile error: {e}")
    
    # Check for audio files
    audio_extensions = ['.wav', '.mp3', '.m4a', '.flac', '.ogg']
    audio_files = [f for f in os.listdir('.') if any(f.lower().endswith(ext) for ext in audio_extensions)]
    
    print(f"\n📂 Audio files found: {len(audio_files)}")
    for file in audio_files[:5]:  # Show first 5
        file_size = os.path.getsize(file) / 1024 / 1024  # MB
        print(f"   📄 {file} ({file_size:.1f} MB)")
    
    print("\n🎯 System Status:")
    if len(audio_files) > 0:
        print("✅ Ready to test! Run: python fuse_two_whisper.py")
    else:
        print("⚠️  Add an audio file (.wav, .mp3, etc.) to test transcription")
    
    print("\n💡 Quick test command:")
    print("   python fuse_two_whisper.py")

if __name__ == "__main__":
    test_setup()
