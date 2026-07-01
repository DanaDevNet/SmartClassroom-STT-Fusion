# debug_fusion_step_by_step.py
"""
Step-by-step debugging script for VS Code
Put breakpoints on the lines marked with # BREAKPOINT
"""
import torch
from transformers import pipeline
import soundfile as sf
from fuse_two_whisper import detect_sinhala_content

def debug_step_by_step():
    """
    Use this for step-by-step debugging in VS Code
    Instructions:
    1. Put breakpoints on lines marked # BREAKPOINT
    2. Press F5 to start debugging
    3. Step through each section to see what happens
    """
    
    print("🐛 Starting step-by-step fusion debugging")
    
    # BREAKPOINT - Check if we can detect Sinhala
    test_sinhala = "අද පාඩමේදී අපි quadratic equations ගැන කතා කරමු"
    test_english = "Today we will discuss quadratic equations"
    
    sinhala_detected = detect_sinhala_content(test_sinhala)  # BREAKPOINT
    english_detected = detect_sinhala_content(test_english)  # BREAKPOINT
    
    print(f"Sinhala text detection: {sinhala_detected}")  # Should be True
    print(f"English text detection: {english_detected}")  # Should be False
    
    # BREAKPOINT - Load first model
    print("Loading Sinhala model...")
    pipe_si = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-small",  # Using small model for debugging
        torch_dtype=torch.float32,  # Use float32 for debugging
        device="cpu"
    )  # BREAKPOINT
    
    # BREAKPOINT - Load second model  
    print("Loading English model...")
    pipe_en = pipeline(
        "automatic-speech-recognition", 
        model="openai/whisper-base",  # Using base model for faster debugging
        torch_dtype=torch.float32,
        device="cpu"
    )  # BREAKPOINT
    
    # BREAKPOINT - Test with available audio
    import os
    audio_files = [f for f in os.listdir('.') if f.endswith(('.mp3', '.wav'))]
    if audio_files:
        test_file = audio_files[0]  # BREAKPOINT
        
        # BREAKPOINT - Load audio
        audio, sr = sf.read(test_file)
        print(f"Loaded {test_file}: {len(audio)/sr:.2f}s duration")  # BREAKPOINT
        
        # BREAKPOINT - Test Sinhala model
        print("Testing Sinhala model...")
        result_si = pipe_si(audio, generate_kwargs={"language": "sinhalese"})
        text_si = result_si["text"]  # BREAKPOINT
        
        # BREAKPOINT - Test English model
        print("Testing English model...")  
        result_en = pipe_en(audio, generate_kwargs={"language": "english"})
        text_en = result_en["text"]  # BREAKPOINT
        
        # BREAKPOINT - Compare results
        len_si = len(text_si.split())
        len_en = len(text_en.split())
        has_sinhala = detect_sinhala_content(text_si)  # BREAKPOINT
        
        print(f"Sinhala result ({len_si} words): {text_si[:100]}...")
        print(f"English result ({len_en} words): {text_en[:100]}...")
        print(f"Contains Sinhala characters: {has_sinhala}")
        
        # BREAKPOINT - Decision logic
        if has_sinhala and len_si > 2:
            chosen = "Sinhala"
            final_result = text_si
        elif len_en > len_si + 3:
            chosen = "English" 
            final_result = text_en
        else:
            chosen = "English (default)"
            final_result = text_en  # BREAKPOINT
            
        print(f"Final decision: {chosen}")
        print(f"Final result: {final_result[:200]}...")  # BREAKPOINT
        
    else:
        print("No audio files found for debugging")  # BREAKPOINT
    
    print("🐛 Debugging complete!")  # BREAKPOINT

if __name__ == "__main__":
    debug_step_by_step()
