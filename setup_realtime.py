#!/usr/bin/env python3
"""
Setup script for Real-time Speech-to-Text system
This will help you install dependencies and test the microphone setup
"""

import subprocess
import sys
import os

def run_command(command, description):
    """Run a command and print the result"""
    print(f"\n🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        if result.returncode == 0:
            print(f"✅ {description} - Success")
            return True
        else:
            print(f"❌ {description} - Failed")
            print(f"Error: {result.stderr}")
            return False
    except Exception as e:
        print(f"❌ {description} - Error: {e}")
        return False

def check_microphone():
    """Test microphone access"""
    print("\n🎤 Testing microphone access...")
    try:
        import sounddevice as sd
        
        # List available devices
        devices = sd.query_devices()
        print("📱 Available audio devices:")
        for i, device in enumerate(devices):
            device_type = "🎤" if device['max_input_channels'] > 0 else "🔊"
            print(f"   {device_type} {i}: {device['name']} (max_in: {device['max_input_channels']})")
        
        # Test default input device
        default_device = sd.query_devices(kind='input')
        print(f"\n🎯 Default input device: {default_device['name']}")
        
        # Quick audio test
        print("🧪 Testing audio recording (2 seconds)...")
        duration = 2  # seconds
        sample_rate = 16000
        
        print("   Recording... (speak now!)")
        audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1, dtype='float32')
        sd.wait()  # Wait until recording is finished
        
        # Check if audio was recorded
        import numpy as np
        max_amplitude = np.max(np.abs(audio))
        print(f"   Max amplitude: {max_amplitude:.4f}")
        
        if max_amplitude > 0.01:
            print("✅ Microphone is working! Audio detected.")
        else:
            print("⚠️ Microphone may not be working. Very low audio level detected.")
            print("   Please check your microphone settings.")
        
        return True
        
    except ImportError:
        print("❌ sounddevice not installed. Please install requirements first.")
        return False
    except Exception as e:
        print(f"❌ Microphone test failed: {e}")
        return False

def main():
    """Main setup function"""
    print("🚀 Smart Classroom STT - Real-time Setup")
    print("=" * 50)
    
    # Check Python version
    python_version = sys.version_info
    print(f"🐍 Python version: {python_version.major}.{python_version.minor}.{python_version.micro}")
    
    if python_version.major < 3 or (python_version.major == 3 and python_version.minor < 8):
        print("❌ Python 3.8+ required for best compatibility")
        return
    
    # Check if virtual environment is active
    if hasattr(sys, 'real_prefix') or (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix):
        print("✅ Virtual environment detected")
    else:
        print("⚠️ No virtual environment detected. Consider using one:")
        print("   python -m venv venv")
        print("   source venv/bin/activate  # On macOS/Linux")
        print("   venv\\Scripts\\activate     # On Windows")
    
    # Install requirements
    answer = input("\n❓ Install/update required packages? (y/n): ").lower()
    if answer in ['y', 'yes']:
        success = run_command(
            "pip install -r requirements_realtime.txt",
            "Installing required packages"
        )
        if not success:
            print("❌ Package installation failed. Please check your internet connection.")
            return
    
    # Test imports
    print("\n🧪 Testing package imports...")
    
    packages = [
        ("torch", "PyTorch"),
        ("transformers", "Transformers"),
        ("soundfile", "SoundFile"),
        ("sounddevice", "SoundDevice"),
        ("numpy", "NumPy"),
        ("tkinter", "Tkinter (GUI)")
    ]
    
    all_imports_ok = True
    for package, name in packages:
        try:
            __import__(package)
            print(f"   ✅ {name}")
        except ImportError:
            print(f"   ❌ {name} - Not available")
            all_imports_ok = False
    
    if not all_imports_ok:
        print("\n❌ Some packages are missing. Please install them:")
        print("   pip install -r requirements_realtime.txt")
        return
    
    # Test microphone
    answer = input("\n❓ Test microphone access? (y/n): ").lower()
    if answer in ['y', 'yes']:
        check_microphone()
    
    # Check for model files
    print("\n📁 Checking model availability...")
    print("   Note: Models will be downloaded automatically on first run")
    print("   Sinhala model: openai/whisper-small")
    print("   English model: openai/whisper-large-v3")
    
    # Final instructions
    print("\n" + "=" * 50)
    print("🎯 Setup Complete!")
    print("=" * 50)
    print("\n📋 Next steps:")
    print("1. Run the real-time system:")
    print("   python realtime_stt.py")
    print("\n2. Or test the original file-based system:")
    print("   python fuse_two_whisper.py")
    print("\n💡 Tips:")
    print("• Make sure your microphone is working and allowed in system settings")
    print("• The first run will download models (may take a few minutes)")
    print("• Use a quiet environment for best results")
    print("• Both Sinhala and English are supported simultaneously")
    
    # Ask if user wants to run now
    answer = input("\n❓ Run the real-time system now? (y/n): ").lower()
    if answer in ['y', 'yes']:
        print("\n🚀 Starting real-time system...")
        os.system("python realtime_stt.py")

if __name__ == "__main__":
    main()