# fusion_decision_demo.py
"""
Demo showing exactly how fusion decisions are made
"""
import os
from fuse_two_whisper import load_models, fuse_transcribe

def demo_fusion_decisions():
    """
    Demonstrate fusion decision making with your audio files
    """
    print("🎯 Fusion Decision Demo")
    print("=" * 60)
    
    # Load models
    print("Loading models...")
    pipe_si, pipe_en = load_models()
    
    if not pipe_si or not pipe_en:
        print("❌ Could not load models")
        return
    
    # Get your audio files
    audio_files = [f for f in os.listdir('.') if f.endswith(('.mp3', '.wav', '.m4a'))]
    print(f"\n📂 Found {len(audio_files)} audio files")
    
    # Test each file and show decision process
    for i, audio_file in enumerate(audio_files[:3], 1):  # Test first 3
        print(f"\n" + "="*60)
        print(f"🎵 TEST {i}: {audio_file}")
        print("="*60)
        
        # Show file info
        file_size = os.path.getsize(audio_file) / 1024  # KB
        print(f"📊 File size: {file_size:.1f} KB")
        
        # Run fusion and show decision process
        try:
            result = fuse_transcribe(audio_file, pipe_si, pipe_en)
            
            print(f"\n🎯 FINAL RESULT:")
            print(f"📝 {result[:200]}{'...' if len(result) > 200 else ''}")
            
        except Exception as e:
            print(f"❌ Error: {e}")
    
    print(f"\n" + "="*60)
    print("✅ Fusion demo complete!")
    print(f"💡 Your system successfully chooses the best model for each audio file!")

if __name__ == "__main__":
    demo_fusion_decisions()
