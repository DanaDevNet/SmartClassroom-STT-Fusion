# quick_fusion_test.py
"""
Quick test commands to run in VS Code terminal
"""

def quick_tests():
    """Run these individual tests in VS Code terminal"""
    
    # Test 1: Import test
    print("Test 1: Testing imports...")
    try:
        from fuse_two_whisper import detect_sinhala_content, load_models
        print("✅ All imports successful")
    except Exception as e:
        print(f"❌ Import error: {e}")
    
    # Test 2: Sinhala detection
    print("\nTest 2: Testing Sinhala detection...")
    test_cases = [
        "Hello world",
        "අපි ඉගෙන ගනිමු", 
        "Today අපි math ගැන කතා කරමු"
    ]
    
    for text in test_cases:
        result = detect_sinhala_content(text)
        print(f"'{text}' → Sinhala detected: {result}")
    
    # Test 3: Audio file check
    print("\nTest 3: Checking audio files...")
    import os
    audio_files = [f for f in os.listdir('.') if f.endswith(('.mp3', '.wav', '.m4a'))]
    print(f"Found {len(audio_files)} audio files: {audio_files}")
    
    # Test 4: Quick model test (just loading)
    print("\nTest 4: Quick model loading test...")
    try:
        from transformers import pipeline
        pipe = pipeline("automatic-speech-recognition", model="openai/whisper-tiny")
        print("✅ Model loading works")
    except Exception as e:
        print(f"❌ Model loading error: {e}")

if __name__ == "__main__":
    quick_tests()
