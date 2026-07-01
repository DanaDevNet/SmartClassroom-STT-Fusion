#!/usr/bin/env python3
"""
Quick Speech Test - Verify everything is working
"""

import sounddevice as sd
import numpy as np
import time

def quick_audio_test():
    """Quick 5-second audio test with visual feedback"""
    print("🎤 Quick Audio Test")
    print("=" * 30)
    print("Speak for 5 seconds...")
    print("You should see bars move when you talk:")
    print()
    
    duration = 5
    sample_rate = 16000
    max_level = 0
    
    def callback(indata, frames, time_info, status):
        nonlocal max_level
        
        # Convert to mono and get level
        audio = np.mean(indata, axis=1) if len(indata.shape) > 1 else indata.flatten()
        level = np.sqrt(np.mean(audio**2))
        max_level = max(max_level, level)
        
        # Visual bar (0-50 chars)
        bar_length = min(int(level * 500), 50)  # Scale up for visibility
        bar = "█" * bar_length + "░" * (50 - bar_length)
        
        # Status indicator
        status_icon = "🔊" if level > 0.001 else "🔇"
        
        print(f"\\r{status_icon} [{bar}] {level:.4f}", end="", flush=True)
    
    try:
        with sd.InputStream(
            samplerate=sample_rate,
            channels=1, 
            callback=callback,
            dtype='float32'
        ):
            time.sleep(duration)
            
        print(f"\\n\\n📊 Max level recorded: {max_level:.4f}")
        
        if max_level > 0.01:
            print("✅ Excellent! Microphone working perfectly")
            return True
        elif max_level > 0.001:
            print("⚠️ Microphone working but low levels - try speaking louder")
            return True
        else:
            print("❌ No audio detected - check permissions or microphone")
            return False
            
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def main():
    print("🚀 Audio Verification Test")
    print("=" * 40)
    
    # Show default device
    try:
        device = sd.query_devices(kind='input')
        print(f"🎯 Using: {device['name']}")
        print(f"📊 Sample rate: {device['default_samplerate']} Hz")
        print()
    except Exception as e:
        print(f"❌ Cannot detect microphone: {e}")
        return
    
    # Run test
    if quick_audio_test():
        print("\\n🎉 Your microphone is working!")
        print("\\n💡 Now try running:")
        print("   python simple_realtime_stt.py")
        print("\\n   You should see:")
        print("   🎵 Audio level bars")
        print("   🎤 'Speech detected!' messages")
        print("   🎯 Transcription results")
    else:
        print("\\n🔧 Troubleshooting steps:")
        print("1. Check System Preferences → Security & Privacy → Microphone")
        print("2. Enable Terminal app for microphone access")
        print("3. Try speaking louder or closer to microphone")
        print("4. Restart Terminal after enabling permissions")

if __name__ == "__main__":
    main()