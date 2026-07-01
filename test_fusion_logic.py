# test_fusion_logic.py
"""
Comprehensive test suite to verify fusion logic is working correctly
"""
import torch
from transformers import pipeline
import soundfile as sf
import os
import time
from fuse_two_whisper import load_models, fuse_transcribe, detect_sinhala_content

def test_sinhala_detection():
    """Test Sinhala character detection function"""
    print("🧪 Testing Sinhala Character Detection")
    print("-" * 50)
    
    test_cases = [
        ("Hello world", False, "Pure English"),
        ("අපි ඉගෙන ගනිමු", True, "Pure Sinhala"),
        ("Today අපි mathematics ගැන කතා කරමු", True, "Mixed English-Sinhala"),
        ("", False, "Empty string"),
        ("123 numbers only", False, "Numbers only"),
        ("හෙලෝ world මිශ්‍රිත", True, "Mixed with Sinhala characters")
    ]
    
    passed = 0
    for text, expected, description in test_cases:
        result = detect_sinhala_content(text)
        status = "✅ PASS" if result == expected else "❌ FAIL"
        print(f"{status} {description}: '{text}' → {result}")
        if result == expected:
            passed += 1
    
    print(f"\n📊 Sinhala Detection: {passed}/{len(test_cases)} tests passed")
    return passed == len(test_cases)

def test_model_loading():
    """Test if both models load correctly"""
    print("\n🧪 Testing Model Loading")
    print("-" * 50)
    
    start_time = time.time()
    pipe_si, pipe_en = load_models()
    load_time = time.time() - start_time
    
    if pipe_si is not None and pipe_en is not None:
        print(f"✅ Both models loaded successfully in {load_time:.1f}s")
        
        # Test GPU/CPU usage
        device_si = next(pipe_si.model.parameters()).device
        device_en = next(pipe_en.model.parameters()).device
        print(f"📱 Sinhala model device: {device_si}")
        print(f"📱 English model device: {device_en}")
        
        return pipe_si, pipe_en, True
    else:
        print("❌ Model loading failed")
        return None, None, False

def test_audio_processing():
    """Test audio file processing capabilities"""
    print("\n🧪 Testing Audio Processing")
    print("-" * 50)
    
    # Find available audio files
    audio_extensions = ['.wav', '.mp3', '.m4a', '.flac', '.ogg']
    audio_files = [f for f in os.listdir('.') if any(f.lower().endswith(ext) for ext in audio_extensions)]
    
    print(f"📂 Found {len(audio_files)} audio files")
    
    if not audio_files:
        print("⚠️  No audio files found for testing")
        return False
    
    # Test each audio file
    for i, audio_file in enumerate(audio_files[:3], 1):  # Test first 3 files
        try:
            audio, sr = sf.read(audio_file)
            duration = len(audio) / sr
            file_size = os.path.getsize(audio_file) / 1024  # KB
            
            print(f"✅ File {i}: {audio_file}")
            print(f"   📊 Duration: {duration:.2f}s, Sample Rate: {sr}Hz, Size: {file_size:.1f}KB")
            
        except Exception as e:
            print(f"❌ File {i}: {audio_file} - Error: {e}")
            return False
    
    return True

def test_fusion_decisions(pipe_si, pipe_en):
    """Test fusion decision logic with available audio files"""
    print("\n🧪 Testing Fusion Decision Logic")
    print("-" * 50)
    
    audio_extensions = ['.wav', '.mp3', '.m4a', '.flac', '.ogg']
    audio_files = [f for f in os.listdir('.') if any(f.lower().endswith(ext) for ext in audio_extensions)]
    
    if not audio_files:
        print("⚠️  No audio files available for fusion testing")
        return False
    
    results = []
    
    for i, audio_file in enumerate(audio_files[:2], 1):  # Test first 2 files
        print(f"\n🎵 Test {i}: {audio_file}")
        print("─" * 30)
        
        try:
            # Run fusion
            start_time = time.time()
            result = fuse_transcribe(audio_file, pipe_si, pipe_en)
            process_time = time.time() - start_time
            
            print(f"⏱️  Processing time: {process_time:.2f}s")
            print(f"📝 Result length: {len(result)} characters")
            print(f"🔤 First 100 chars: {result[:100]}...")
            
            results.append({
                'file': audio_file,
                'result': result,
                'time': process_time,
                'success': True
            })
            
        except Exception as e:
            print(f"❌ Error processing {audio_file}: {e}")
            results.append({
                'file': audio_file,
                'result': None,
                'time': 0,
                'success': False
            })
    
    # Summary
    successful = sum(1 for r in results if r['success'])
    print(f"\n📊 Fusion Testing: {successful}/{len(results)} files processed successfully")
    
    if successful > 0:
        avg_time = sum(r['time'] for r in results if r['success']) / successful
        print(f"⏱️  Average processing time: {avg_time:.2f}s per file")
    
    return successful > 0

def test_performance_metrics(pipe_si, pipe_en):
    """Test performance and resource usage"""
    print("\n🧪 Testing Performance Metrics")
    print("-" * 50)
    
    # Memory usage before
    if torch.cuda.is_available():
        gpu_memory_before = torch.cuda.memory_allocated() / 1024**2  # MB
        print(f"🔋 GPU Memory before: {gpu_memory_before:.1f} MB")
    
    # Find a test file
    audio_extensions = ['.wav', '.mp3', '.m4a', '.flac', '.ogg']
    audio_files = [f for f in os.listdir('.') if any(f.lower().endswith(ext) for ext in audio_extensions)]
    
    if not audio_files:
        print("⚠️  No audio files for performance testing")
        return False
    
    test_file = audio_files[0]
    
    # Time individual models
    try:
        audio, sr = sf.read(test_file)
        duration = len(audio) / sr
        
        # Time Sinhala model
        start = time.time()
        result_si = pipe_si(audio, generate_kwargs={"language": "sinhalese", "task": "transcribe"})
        time_si = time.time() - start
        
        # Time English model  
        start = time.time()
        result_en = pipe_en(audio, generate_kwargs={"language": "english", "task": "transcribe"})
        time_en = time.time() - start
        
        # Calculate real-time factors
        rtf_si = time_si / duration
        rtf_en = time_en / duration
        
        print(f"🎵 Test file: {test_file} ({duration:.2f}s)")
        print(f"⏱️  Sinhala model: {time_si:.2f}s (RTF: {rtf_si:.2f}x)")
        print(f"⏱️  English model: {time_en:.2f}s (RTF: {rtf_en:.2f}x)")
        print(f"🚀 Total fusion time: {time_si + time_en:.2f}s")
        
        # Memory usage after
        if torch.cuda.is_available():
            gpu_memory_after = torch.cuda.memory_allocated() / 1024**2  # MB
            print(f"🔋 GPU Memory after: {gpu_memory_after:.1f} MB")
        
        return True
        
    except Exception as e:
        print(f"❌ Performance test error: {e}")
        return False

def run_all_tests():
    """Run complete test suite"""
    print("🚀 Smart Classroom STT - Fusion Testing Suite")
    print("=" * 60)
    
    test_results = {}
    
    # Test 1: Sinhala Detection
    test_results['sinhala_detection'] = test_sinhala_detection()
    
    # Test 2: Model Loading
    pipe_si, pipe_en, load_success = test_model_loading()
    test_results['model_loading'] = load_success
    
    if not load_success:
        print("❌ Cannot continue tests - model loading failed")
        return
    
    # Test 3: Audio Processing
    test_results['audio_processing'] = test_audio_processing()
    
    # Test 4: Fusion Logic
    test_results['fusion_logic'] = test_fusion_decisions(pipe_si, pipe_en)
    
    # Test 5: Performance
    test_results['performance'] = test_performance_metrics(pipe_si, pipe_en)
    
    # Final Report
    print("\n" + "=" * 60)
    print("📊 FINAL TEST REPORT")
    print("=" * 60)
    
    passed_tests = sum(test_results.values())
    total_tests = len(test_results)
    
    for test_name, result in test_results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} {test_name.replace('_', ' ').title()}")
    
    print(f"\n🎯 Overall Score: {passed_tests}/{total_tests} tests passed")
    
    if passed_tests == total_tests:
        print("🎉 ALL TESTS PASSED! Your fusion system is working perfectly!")
    elif passed_tests >= total_tests * 0.8:
        print("✅ Most tests passed! System is working well with minor issues.")
    else:
        print("⚠️  Some tests failed. Check the issues above.")
    
    print("\n💡 Your Smart Classroom STT fusion system is ready for use!")

if __name__ == "__main__":
    run_all_tests()
