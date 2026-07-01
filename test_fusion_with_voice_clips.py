# test_fusion_with_voice_clips.py
"""
Interactive fusion testing with your voice clips
This will test each audio file and show detailed fusion decision process
"""
import torch
from transformers import pipeline
import soundfile as sf
import os
import time
from fuse_two_whisper import load_models, detect_sinhala_content

def test_single_clip(audio_file, pipe_si, pipe_en, clip_number, total_clips):
    """Test fusion with a single audio clip"""
    print(f"\n{'='*80}")
    print(f"🎵 TESTING CLIP {clip_number}/{total_clips}: {audio_file}")
    print(f"{'='*80}")
    
    # File information
    try:
        file_size = os.path.getsize(audio_file) / 1024  # KB
        audio_data, sr = sf.read(audio_file)
        duration = len(audio_data) / sr
        
        print(f"📊 File Info:")
        print(f"   📁 Name: {audio_file}")
        print(f"   💾 Size: {file_size:.1f} KB")
        print(f"   ⏱️  Duration: {duration:.2f} seconds")
        print(f"   🎚️  Sample Rate: {sr:,} Hz")
        
    except Exception as e:
        print(f"❌ Error reading file info: {e}")
        return None
    
    print(f"\n🔄 Processing with both models...")
    
    # Time the entire process
    start_time = time.time()
    
    # Test Sinhala model
    print(f"\n🇱🇰 Running Sinhala Model...")
    si_start = time.time()
    try:
        result_si = pipe_si(
            audio_data,
            generate_kwargs={"language": "sinhalese", "task": "transcribe"},
            return_timestamps=False
        )
        text_si = result_si["text"].strip()
        si_time = time.time() - si_start
        print(f"   ✅ Completed in {si_time:.2f}s")
        print(f"   📝 Result: {text_si[:150]}{'...' if len(text_si) > 150 else ''}")
        
    except Exception as e:
        print(f"   ❌ Sinhala model failed: {e}")
        text_si = ""
        si_time = 0
    
    # Test English model
    print(f"\n🇺🇸 Running English Model...")
    en_start = time.time()
    try:
        result_en = pipe_en(
            audio_data,
            generate_kwargs={"language": "english", "task": "transcribe"},
            return_timestamps=False
        )
        text_en = result_en["text"].strip()
        en_time = time.time() - en_start
        print(f"   ✅ Completed in {en_time:.2f}s")
        print(f"   📝 Result: {text_en[:150]}{'...' if len(text_en) > 150 else ''}")
        
    except Exception as e:
        print(f"   ❌ English model failed: {e}")
        text_en = ""
        en_time = 0
    
    total_time = time.time() - start_time
    
    # Analyze results
    print(f"\n🧠 FUSION ANALYSIS:")
    print(f"{'─'*50}")
    
    len_si = len(text_si.split())
    len_en = len(text_en.split())
    has_sinhala = detect_sinhala_content(text_si)
    has_sinhala_en = detect_sinhala_content(text_en)
    
    print(f"📊 Sinhala Model:")
    print(f"   Word count: {len_si}")
    print(f"   Contains Sinhala chars: {has_sinhala}")
    print(f"   Processing time: {si_time:.2f}s (RTF: {si_time/duration:.2f}x)")
    
    print(f"\n📊 English Model:")
    print(f"   Word count: {len_en}")
    print(f"   Contains Sinhala chars: {has_sinhala_en}")
    print(f"   Processing time: {en_time:.2f}s (RTF: {en_time/duration:.2f}x)")
    
    # Decision logic (same as in main fusion function)
    print(f"\n🎯 DECISION PROCESS:")
    
    if has_sinhala and len_si > 2:
        chosen = "Sinhala"
        result = text_si
        reason = "Strong Sinhala signal detected"
    elif len_si > len_en + 5:
        chosen = "Sinhala"
        result = text_si
        reason = f"Sinhala model produced significantly more words ({len_si} vs {len_en})"
    elif len_en > len_si + 3:
        chosen = "English"
        result = text_en
        reason = f"English model produced more words ({len_en} vs {len_si})"
    elif len_en > 0:
        chosen = "English"
        result = text_en
        reason = "Default to English (has content)"
    else:
        chosen = "Sinhala"
        result = text_si
        reason = "Fallback to Sinhala"
    
    print(f"🏆 WINNER: {chosen} Model")
    print(f"💡 Reason: {reason}")
    
    print(f"\n📋 FINAL TRANSCRIPTION:")
    print(f"{'─'*50}")
    print(f"{result}")
    
    print(f"\n⏱️  PERFORMANCE SUMMARY:")
    print(f"   Total processing: {total_time:.2f}s")
    print(f"   Speed factor: {total_time/duration:.2f}x real-time")
    
    return {
        'file': audio_file,
        'duration': duration,
        'sinhala_time': si_time,
        'english_time': en_time,
        'total_time': total_time,
        'chosen_model': chosen,
        'result': result,
        'sinhala_words': len_si,
        'english_words': len_en,
        'has_sinhala': has_sinhala
    }

def run_voice_clip_tests():
    """Run comprehensive tests with all your voice clips"""
    print("🎙️  SMART CLASSROOM STT - VOICE CLIP FUSION TESTING")
    print("="*80)
    
    # Find all audio files
    audio_extensions = ['.wav', '.mp3', '.m4a', '.flac', '.ogg']
    audio_files = [f for f in os.listdir('.') if any(f.lower().endswith(ext) for ext in audio_extensions)]
    audio_files.sort()  # Sort for consistent order
    
    if not audio_files:
        print("❌ No audio files found!")
        print("💡 Add some .mp3, .wav, or .m4a files to test the fusion system")
        return
    
    print(f"📂 Found {len(audio_files)} voice clips to test:")
    for i, file in enumerate(audio_files, 1):
        file_size = os.path.getsize(file) / 1024
        print(f"   {i:2d}. {file} ({file_size:.1f} KB)")
    
    # Load models
    print(f"\n🤖 Loading AI models...")
    pipe_si, pipe_en = load_models()
    
    if not pipe_si or not pipe_en:
        print("❌ Failed to load models!")
        return
    
    # Test each clip
    test_results = []
    
    for i, audio_file in enumerate(audio_files, 1):
        try:
            result = test_single_clip(audio_file, pipe_si, pipe_en, i, len(audio_files))
            if result:
                test_results.append(result)
                
            # Pause between tests (except last one)
            if i < len(audio_files):
                print(f"\n⏳ Pausing 2 seconds before next test...")
                time.sleep(2)
                
        except KeyboardInterrupt:
            print(f"\n⏹️  Testing stopped by user")
            break
        except Exception as e:
            print(f"\n❌ Error testing {audio_file}: {e}")
    
    # Final summary
    if test_results:
        print_test_summary(test_results)
    
    print(f"\n✅ Voice clip testing complete!")

def print_test_summary(results):
    """Print summary of all test results"""
    print(f"\n{'='*80}")
    print(f"📊 FUSION TESTING SUMMARY")
    print(f"{'='*80}")
    
    total_clips = len(results)
    sinhala_chosen = sum(1 for r in results if r['chosen_model'] == 'Sinhala')
    english_chosen = sum(1 for r in results if r['chosen_model'] == 'English')
    
    total_duration = sum(r['duration'] for r in results)
    total_processing = sum(r['total_time'] for r in results)
    avg_speed_factor = total_processing / total_duration if total_duration > 0 else 0
    
    print(f"📈 Overall Statistics:")
    print(f"   🎵 Total clips tested: {total_clips}")
    print(f"   🇱🇰 Sinhala model chosen: {sinhala_chosen} times ({sinhala_chosen/total_clips*100:.1f}%)")
    print(f"   🇺🇸 English model chosen: {english_chosen} times ({english_chosen/total_clips*100:.1f}%)")
    print(f"   ⏱️  Total audio duration: {total_duration:.1f}s")
    print(f"   🔄 Total processing time: {total_processing:.1f}s")
    print(f"   🚀 Average speed factor: {avg_speed_factor:.2f}x real-time")
    
    print(f"\n📋 Individual Results:")
    print(f"{'File':<20} {'Duration':<10} {'Model':<8} {'Words':<6} {'Sinhala?':<8}")
    print(f"{'-'*58}")
    
    for r in results:
        chosen_words = r['sinhala_words'] if r['chosen_model'] == 'Sinhala' else r['english_words']
        sinhala_indicator = "Yes" if r['has_sinhala'] else "No"
        
        print(f"{r['file']:<20} {r['duration']:<10.1f} {r['chosen_model']:<8} {chosen_words:<6} {sinhala_indicator:<8}")
    
    # Performance insights
    print(f"\n💡 Fusion System Insights:")
    if sinhala_chosen > 0:
        print(f"   ✅ System detected Sinhala content in {sinhala_chosen} clips")
    if english_chosen > 0:
        print(f"   ✅ System chose English model for {english_chosen} clips")
    if avg_speed_factor < 5:
        print(f"   🚀 Good performance: {avg_speed_factor:.1f}x real-time processing")
    elif avg_speed_factor < 10:
        print(f"   ⚠️  Moderate performance: {avg_speed_factor:.1f}x real-time processing")
    else:
        print(f"   🐌 Slow performance: {avg_speed_factor:.1f}x real-time processing")

if __name__ == "__main__":
    try:
        run_voice_clip_tests()
    except KeyboardInterrupt:
        print(f"\n\n⏹️  Testing stopped by user (Ctrl+C)")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
    
    print(f"\n🎯 Test your fusion system anytime by running:")
    print(f"   python test_fusion_with_voice_clips.py")
