#!/usr/bin/env python3
"""
Microphone Test Script
This will help debug audio input issues
"""

import sounddevice as sd
import numpy as np
import time

def list_audio_devices():
    """List all available audio devices"""
    print("🎤 Available Audio Devices:")
    print("=" * 50)
    
    devices = sd.query_devices()
    for i, device in enumerate(devices):
        device_type = "🎤 INPUT" if device['max_input_channels'] > 0 else "🔊 OUTPUT"
        status = "✅" if device['max_input_channels'] > 0 else "❌"
        print(f"{status} {i}: {device['name']}")
        print(f"    Type: {device_type}")
        print(f"    Channels: {device['max_input_channels']} input, {device['max_output_channels']} output")
        print(f"    Sample Rate: {device['default_samplerate']} Hz")
        print("-" * 30)
    
    # Show default devices
    try:
        default_input = sd.query_devices(kind='input')
        print(f"🎯 Default INPUT device: {default_input['name']}")
    except Exception as e:
        print(f"❌ No default input device: {e}")
    
    try:
        default_output = sd.query_devices(kind='output')
        print(f"🔊 Default OUTPUT device: {default_output['name']}")
    except Exception as e:
        print(f"❌ No default output device: {e}")

def test_microphone_levels():
    """Test microphone input levels"""
    print("\n🧪 Testing Microphone Levels")
    print("=" * 50)
    print("Speak into your microphone for 10 seconds...")
    print("You should see audio level bars if your mic is working")
    print("\nPress Ctrl+C to stop early\n")
    
    try:
        duration = 10  # seconds
        sample_rate = 16000
        block_size = 1024
        
        max_level = 0
        start_time = time.time()
        
        def audio_callback(indata, frames, time, status):
            nonlocal max_level
            
            if status:
                print(f"⚠️ Audio Status: {status}")
            
            # Calculate audio level
            audio_data = np.mean(indata, axis=1) if indata.shape[1] > 1 else indata[:, 0]
            level = np.sqrt(np.mean(audio_data**2))
            max_level = max(max_level, level)
            
            # Create visual level indicator
            bar_length = int(level * 50)  # Scale to 50 characters
            bar = "█" * bar_length + "░" * (50 - bar_length)
            print(f"\r🎵 Level: [{bar}] {level:.4f}", end="", flush=True)
        
        with sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            callback=audio_callback,
            blocksize=block_size,
            dtype='float32'
        ):
            time.sleep(duration)
        
        print(f"\n\n📊 Results:")
        print(f"   Max audio level: {max_level:.4f}")
        
        if max_level > 0.01:
            print("   ✅ Microphone working! Good audio levels detected.")
        elif max_level > 0.001:
            print("   ⚠️ Microphone working but levels are low. Try speaking louder.")
        else:
            print("   ❌ No audio detected. Check microphone permissions and settings.")
            
    except KeyboardInterrupt:
        print("\n\n🛑 Test stopped by user")
    except Exception as e:
        print(f"\n❌ Error testing microphone: {e}")

def test_silence_detection():
    """Test silence detection parameters"""
    print("\n🔇 Testing Silence Detection")
    print("=" * 50)
    print("This will record for 5 seconds and analyze silence gaps")
    print("Speak a few words with pauses...\n")
    
    try:
        duration = 5
        sample_rate = 16000
        silence_threshold = 0.01
        
        audio_buffer = []
        
        def callback(indata, frames, time, status):
            audio_chunk = np.mean(indata, axis=1) if indata.shape[1] > 1 else indata[:, 0]
            audio_buffer.extend(audio_chunk)
        
        with sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            callback=callback,
            dtype='float32'
        ):
            time.sleep(duration)
        
        # Analyze the recorded audio
        audio_data = np.array(audio_buffer)
        
        # Calculate silence periods
        window_size = int(0.1 * sample_rate)  # 100ms windows
        silence_periods = []
        speech_periods = []
        
        for i in range(0, len(audio_data) - window_size, window_size):
            window = audio_data[i:i + window_size]
            level = np.sqrt(np.mean(window**2))
            
            if level > silence_threshold:
                speech_periods.append((i/sample_rate, (i+window_size)/sample_rate, level))
            else:
                silence_periods.append((i/sample_rate, (i+window_size)/sample_rate))
        
        print(f"📊 Analysis Results:")
        print(f"   Silence threshold: {silence_threshold}")
        print(f"   Speech segments detected: {len(speech_periods)}")
        print(f"   Silence segments: {len(silence_periods)}")
        
        if speech_periods:
            avg_speech_level = np.mean([level for _, _, level in speech_periods])
            print(f"   Average speech level: {avg_speech_level:.4f}")
            
            if avg_speech_level > silence_threshold * 2:
                print("   ✅ Good speech detection parameters")
            else:
                print("   ⚠️ Speech levels may be too low for reliable detection")
                print(f"   💡 Consider lowering silence_threshold to {avg_speech_level/2:.4f}")
        else:
            print("   ❌ No speech detected - check microphone or speak louder")
            
    except Exception as e:
        print(f"❌ Error in silence detection test: {e}")

def main():
    """Main test function"""
    print("🎤 Microphone Diagnostic Tool")
    print("=" * 60)
    
    # Test 1: List devices
    list_audio_devices()
    
    # Test 2: Test microphone levels
    input("\n⏸️ Press Enter to test microphone levels...")
    test_microphone_levels()
    
    # Test 3: Test silence detection
    input("\n⏸️ Press Enter to test silence detection...")
    test_silence_detection()
    
    print("\n" + "=" * 60)
    print("🎯 Diagnostic Complete!")
    print("\n💡 Tips for fixing issues:")
    print("• Make sure microphone permissions are enabled in System Preferences")
    print("• Try different input devices if multiple are available")
    print("• Adjust silence threshold if needed")
    print("• Use a headset or external microphone for better quality")

if __name__ == "__main__":
    main()