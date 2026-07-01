#!/usr/bin/env python3
"""
Speech-to-Text Demo Script
Demonstrates both file-based and real-time speech recognition
"""

import os
import sys
from datetime import datetime

def print_header():
    """Print application header"""
    print("🎯 Smart Classroom STT Demo")
    print("=" * 50)
    print("Multilingual Speech Recognition (Sinhala + English)")
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 50)

def show_menu():
    """Display main menu"""
    print("\n📋 Choose an option:")
    print("1. 🎤 Real-time Speech Recognition (Microphone)")
    print("2. 📁 File-based Speech Recognition")
    print("3. ⚙️  Setup and Test System")
    print("4. 📊 System Information")
    print("5. 🚪 Exit")
    print("-" * 30)

def run_realtime():
    """Run real-time speech recognition"""
    print("\n🎤 Starting Real-time Speech Recognition...")
    print("This will open a GUI window for microphone input")
    
    if not os.path.exists("realtime_stt.py"):
        print("❌ realtime_stt.py not found!")
        return
    
    try:
        import subprocess
        subprocess.run([sys.executable, "realtime_stt.py"])
    except KeyboardInterrupt:
        print("\n⏹️ Real-time recognition stopped")
    except Exception as e:
        print(f"❌ Error running real-time system: {e}")

def run_file_based():
    """Run file-based speech recognition"""
    print("\n📁 Starting File-based Speech Recognition...")
    
    if not os.path.exists("fuse_two_whisper.py"):
        print("❌ fuse_two_whisper.py not found!")
        return
    
    # List audio files
    audio_extensions = ['.wav', '.mp3', '.m4a', '.flac', '.ogg']
    audio_files = [f for f in os.listdir('.') if any(f.lower().endswith(ext) for ext in audio_extensions)]
    
    if not audio_files:
        print("❌ No audio files found in current directory")
        print("💡 Please add an audio file (.wav, .mp3, .m4a, .flac, .ogg)")
        return
    
    print(f"📂 Found {len(audio_files)} audio file(s):")
    for i, file in enumerate(audio_files, 1):
        size_mb = os.path.getsize(file) / 1024 / 1024
        print(f"   {i}. {file} ({size_mb:.1f} MB)")
    
    try:
        import subprocess
        subprocess.run([sys.executable, "fuse_two_whisper.py"])
    except Exception as e:
        print(f"❌ Error running file-based system: {e}")

def run_setup():
    """Run setup and testing"""
    print("\n⚙️ Running Setup and Testing...")
    
    if not os.path.exists("setup_realtime.py"):
        print("❌ setup_realtime.py not found!")
        return
    
    try:
        import subprocess
        subprocess.run([sys.executable, "setup_realtime.py"])
    except Exception as e:
        print(f"❌ Error running setup: {e}")

def show_system_info():
    """Display system information"""
    print("\n📊 System Information:")
    print("-" * 30)
    
    # Python version
    python_version = sys.version_info
    print(f"🐍 Python: {python_version.major}.{python_version.minor}.{python_version.micro}")
    
    # Check key packages
    packages = [
        ("torch", "PyTorch"),
        ("transformers", "Transformers"),  
        ("soundfile", "SoundFile"),
        ("sounddevice", "SoundDevice"),
        ("numpy", "NumPy")
    ]
    
    print("\n📦 Package Status:")
    for package, name in packages:
        try:
            module = __import__(package)
            version = getattr(module, '__version__', 'Unknown')
            print(f"   ✅ {name}: {version}")
        except ImportError:
            print(f"   ❌ {name}: Not installed")
    
    # GPU availability
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            print(f"\n🚀 GPU: {gpu_name}")
        else:
            print("\n💻 GPU: Not available (using CPU)")
    except ImportError:
        print("\n❓ GPU: Cannot check (PyTorch not installed)")
    
    # Audio devices
    try:
        import sounddevice as sd
        devices = sd.query_devices()
        input_devices = [d for d in devices if d['max_input_channels'] > 0]
        print(f"\n🎤 Audio Input Devices: {len(input_devices)}")
        for device in input_devices[:3]:  # Show first 3
            print(f"   • {device['name']}")
    except ImportError:
        print("\n🎤 Audio: Cannot check (sounddevice not installed)")
    
    # Files status
    print(f"\n📁 Project Files:")
    required_files = [
        "realtime_stt.py",
        "fuse_two_whisper.py", 
        "setup_realtime.py",
        "requirements_realtime.txt"
    ]
    
    for file in required_files:
        if os.path.exists(file):
            size_kb = os.path.getsize(file) / 1024
            print(f"   ✅ {file} ({size_kb:.1f} KB)")
        else:
            print(f"   ❌ {file} - Missing")

def main():
    """Main demo function"""
    print_header()
    
    while True:
        show_menu()
        
        try:
            choice = input("Enter your choice (1-5): ").strip()
            
            if choice == '1':
                run_realtime()
            elif choice == '2':
                run_file_based()
            elif choice == '3':
                run_setup()
            elif choice == '4':
                show_system_info()
            elif choice == '5':
                print("\n👋 Goodbye!")
                break
            else:
                print("❌ Invalid choice. Please enter 1-5.")
                
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")
            
        input("\n⏸️ Press Enter to continue...")

if __name__ == "__main__":
    main()