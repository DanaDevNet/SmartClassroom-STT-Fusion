#!/usr/bin/env python3
"""
Advanced Sinhala STT Fusion System
Integrates your custom trained checkpoint with quality filtering
"""

import torch
import numpy as np
import sounddevice as sd
import librosa
import os
from transformers import (
    WhisperForConditionalGeneration,
    WhisperProcessor,
    pipeline
)
import warnings
warnings.filterwarnings("ignore")

class AdvancedSinhalaSTTFusion:
    def __init__(self):
        # Paths and settings
        self.checkpoint_dir = "/Users/dananjayaariyasena/Desktop/SInhala STT checkpoint-500"
        self.fallback_model = "openai/whisper-small"
        self.sample_rate = 16000
        
        # Models
        self.custom_model = None
        self.custom_processor = None
        self.fallback_pipe = None
        
        # State
        self.custom_model_loaded = False
        
    def load_models(self):
        """Load both custom trained model and fallback model"""
        print("🚀 Loading Advanced Sinhala STT Fusion System...")
        
        # Try to load your custom trained model first
        self._load_custom_model()
        
        # Load fallback model (always works)
        self._load_fallback_model()
        
        print("✅ Fusion system ready!")
    
    def _load_custom_model(self):
        """Try to load your custom trained Sinhala model"""
        try:
            print("🎯 Attempting to load custom Sinhala model...")
            
            # Check if checkpoint directory exists
            if not os.path.exists(self.checkpoint_dir):
                print(f"   ❌ Checkpoint directory not found: {self.checkpoint_dir}")
                return False
                
            # Check for essential files
            config_path = os.path.join(self.checkpoint_dir, "config.json")
            model_file_patterns = [
                "pytorch_model.bin",
                "model.safetensors", 
                "pytorch_model.safetensors"
            ]
            
            if not os.path.exists(config_path):
                print("   ❌ config.json not found")
                return False
                
            # Check for model weights
            model_file = None
            for pattern in model_file_patterns:
                potential_path = os.path.join(self.checkpoint_dir, pattern)
                if os.path.exists(potential_path):
                    model_file = potential_path
                    break
            
            if model_file is None:
                print("   ⚠️ Model weights file not found (pytorch_model.bin, etc.)")
                print("   💡 Will use fallback model for now")
                return False
            
            # Load the custom model
            print(f"   📁 Loading from: {model_file}")
            
            device = "cpu"  # Use CPU for compatibility
            
            self.custom_model = WhisperForConditionalGeneration.from_pretrained(
                self.checkpoint_dir,
                local_files_only=True,
                torch_dtype=torch.float32
            )
            
            self.custom_processor = WhisperProcessor.from_pretrained(
                self.checkpoint_dir,
                local_files_only=True
            )
            
            self.custom_model.eval()
            self.custom_model_loaded = True
            
            print("   ✅ Custom Sinhala model loaded successfully!")
            return True
            
        except Exception as e:
            print(f"   ❌ Error loading custom model: {e}")
            print("   💡 Will use fallback model")
            return False
    
    def _load_fallback_model(self):
        """Load the fallback Whisper model"""
        try:
            print("🔄 Loading fallback Whisper model...")
            device = 0 if torch.cuda.is_available() else "cpu"
            torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            
            self.fallback_pipe = pipeline(
                "automatic-speech-recognition",
                model=self.fallback_model,
                torch_dtype=torch_dtype,
                device=device
            )
            
            print("   ✅ Fallback model ready")
            
        except Exception as e:
            print(f"   ❌ Error loading fallback model: {e}")
            raise
    
    def transcribe_with_custom_model(self, audio):
        """Transcribe using your custom trained model"""
        if not self.custom_model_loaded:
            return None, 0
            
        try:
            # Process audio for custom model
            input_features = self.custom_processor(
                audio,
                sampling_rate=self.sample_rate,
                return_tensors="pt"
            ).input_features
            
            # Generate transcription
            with torch.no_grad():
                predicted_ids = self.custom_model.generate(
                    input_features,
                    max_length=448,
                    num_beams=3,
                    early_stopping=True,
                    language="si",  # Sinhala
                    task="transcribe"
                )
            
            # Decode
            transcription = self.custom_processor.batch_decode(
                predicted_ids,
                skip_special_tokens=True
            )[0].strip()
            
            # Score the quality
            quality_score = self.score_transcription_quality(transcription)
            
            return transcription, quality_score
            
        except Exception as e:
            print(f"Custom model transcription failed: {e}")
            return None, 0
    
    def transcribe_with_fallback(self, audio):
        """Transcribe using fallback Whisper models"""
        results = []
        
        # Method 1: Auto-detect language
        try:
            result = self.fallback_pipe(audio, generate_kwargs={"task": "transcribe"})
            text = result["text"].strip()
            score = self.score_transcription_quality(text)
            results.append((text, "Auto-detect", score))
        except Exception as e:
            print(f"Auto-detect failed: {e}")
        
        # Method 2: Force English
        try:
            result = self.fallback_pipe(audio, generate_kwargs={"language": "en", "task": "transcribe"})
            text = result["text"].strip()
            score = self.score_transcription_quality(text)
            results.append((text, "English", score))
        except Exception as e:
            print(f"English transcription failed: {e}")
        
        # Method 3: Force Sinhala (if different from auto)
        try:
            result = self.fallback_pipe(audio, generate_kwargs={"language": "si", "task": "transcribe"})  
            text = result["text"].strip()
            score = self.score_transcription_quality(text)
            results.append((text, "Sinhala", score))
        except Exception as e:
            print(f"Sinhala transcription failed: {e}")
        
        return results
    
    def is_repetitive_garbage(self, text):
        """Detect repetitive garbage patterns"""
        if not text or len(text.strip()) < 3:
            return True
            
        # Clean text for analysis
        clean = text.replace(' ', '').replace('.', '').replace(',', '').replace('!', '').replace('?', '')
        
        if len(clean) < 3:
            return False
            
        # Character repetition check
        char_counts = {}
        for char in clean:
            char_counts[char] = char_counts.get(char, 0) + 1
        
        if char_counts:
            max_count = max(char_counts.values())
            repetition_ratio = max_count / len(clean)
            # If one character appears >40% of the time, it's garbage
            if repetition_ratio > 0.4:
                return True
        
        # Word repetition check  
        words = text.split()
        if len(words) >= 3:
            unique_words = set(words)
            diversity = len(unique_words) / len(words)
            # If <50% unique words, probably repetitive
            if diversity < 0.5:
                return True
                
        # Common garbage patterns
        garbage_patterns = [
            "න්න්න්න්",
            "ම්ම්ම්ම්", 
            "ල්ල්ල්ල්",
            "ක්ක්ক්ක්",
        ]
        
        for pattern in garbage_patterns:
            if pattern in clean:
                return True
                
        return False
    
    def has_sinhala_script(self, text):
        """Check if text contains Sinhala unicode characters"""
        if not text:
            return False
        # Sinhala Unicode range: U+0D80–U+0DFF
        return any(0x0D80 <= ord(char) <= 0x0DFF for char in text)
    
    def score_transcription_quality(self, text):
        """Score transcription quality from 0-100"""
        if self.is_repetitive_garbage(text):
            return 0  # Garbage gets zero
        
        score = 50  # Base score
        words = text.split()
        
        # Length bonus (sweet spot 2-10 words)
        word_count = len(words)
        if 2 <= word_count <= 10:
            score += 25
        elif word_count == 1 and 3 <= len(text) <= 20:
            score += 15  # Single meaningful word
        elif word_count > 10:
            score += 10  # Long text penalty
        
        # Word diversity bonus
        if word_count >= 2:
            unique_words = len(set(words))
            diversity_ratio = unique_words / word_count
            score += int(diversity_ratio * 20)
        
        # Sinhala script bonus (if it contains actual Sinhala)
        if self.has_sinhala_script(text) and not self.is_repetitive_garbage(text):
            score += 15  # Bonus for good Sinhala text
            
        return min(score, 100)
    
    def choose_best_transcription(self, candidates):
        """Select the best transcription from multiple candidates"""
        if not candidates:
            return "No speech detected", "Failed", 0
        
        # Filter out garbage (score 0)
        good_candidates = [(text, method, score) for text, method, score in candidates if score > 0]
        
        if not good_candidates:
            # All are garbage - return the least bad one with warning
            text, method, score = candidates[0] if candidates else ("", "", 0)
            return text, f"{method} (Poor Quality)", score
        
        # Sort by score (highest first)
        good_candidates.sort(key=lambda x: x[2], reverse=True)
        
        # Return the best result
        best_text, best_method, best_score = good_candidates[0]
        
        # Determine language and quality label
        is_sinhala = self.has_sinhala_script(best_text)
        lang_flag = "🇱🇰 Sinhala" if is_sinhala else "🇺🇸 English"
        
        if best_score >= 85:
            quality = "Excellent"
        elif best_score >= 70:
            quality = "Good" 
        elif best_score >= 50:
            quality = "Fair"
        else:
            quality = "Poor"
        
        info = f"{lang_flag} ({best_method}, {quality})"
        
        return best_text, info, best_score
    
    def transcribe_audio_fusion(self, audio):
        """Main fusion transcription method"""
        print("\\n🎯 Running fusion transcription...")
        candidates = []
        
        # Method 1: Try custom trained model first (highest priority)
        if self.custom_model_loaded:
            print("   🏆 Testing custom trained Sinhala model...")
            custom_text, custom_score = self.transcribe_with_custom_model(audio)
            if custom_text:
                candidates.append((custom_text, "Custom-Sinhala", custom_score))
                print(f"      Result: {custom_score}/100 - \"{custom_text[:40]}{'...' if len(custom_text) > 40 else ''}\"")
        
        # Method 2: Fallback models
        print("   🔄 Testing fallback models...")
        fallback_results = self.transcribe_with_fallback(audio)
        for text, method, score in fallback_results:
            candidates.append((text, f"Fallback-{method}", score))
            print(f"      {method}: {score}/100 - \"{text[:40]}{'...' if len(text) > 40 else ''}\"")
        
        # Choose the best result
        print("\\n📊 Selecting best transcription...")
        best_text, info, score = self.choose_best_transcription(candidates)
        
        print(f"🏆 Selected: {info} (Score: {score}/100)")
        
        return best_text, info, score
    
    def record_and_transcribe(self, duration=3):
        """Record audio and transcribe using fusion system"""
        print(f"\\n🔴 Recording {duration} seconds... speak now!")
        
        # Record audio
        audio = sd.rec(int(duration * self.sample_rate), 
                      samplerate=self.sample_rate, 
                      channels=1, 
                      dtype='float32')
        sd.wait()
        
        # Check audio level
        audio_flat = audio.flatten()
        level = np.max(np.abs(audio_flat))
        
        print(f"📊 Audio level: {level:.4f}")
        
        if level < 0.01:
            print("⚠️ Too quiet - try speaking louder!")
            return None
        
        # Normalize audio
        if level > 0:
            audio_flat = audio_flat / level * 0.8
        
        # Transcribe using fusion
        text, info, score = self.transcribe_audio_fusion(audio_flat)
        
        return text, info, score
    
    def run_interactive(self):
        """Interactive fusion STT system"""
        print("🎯 Advanced Sinhala STT Fusion System")
        print("="*50)
        
        # Load models
        self.load_models()
        
        if self.custom_model_loaded:
            print("\\n🏆 Custom trained Sinhala model: LOADED")
        else:
            print("\\n⚠️ Custom trained model: NOT AVAILABLE")
            print("💡 Using fallback models only")
            
        print("\\n💡 Instructions:")
        print("• Press ENTER to record 3 seconds")
        print("• Speak in Sinhala or English") 
        print("• System uses quality-first selection")
        print("• Type 'quit' to exit\\n")
        
        while True:
            try:
                cmd = input("🎤 Press ENTER to record (or 'quit'): ").strip()
                
                if cmd.lower() in ['quit', 'q', 'exit']:
                    break
                
                result = self.record_and_transcribe()
                if result:
                    text, info, score = result
                    
                    print("\\n" + "="*60)
                    print(f"🎤 RESULT: {info}")
                    print(f"💬 \"{text}\"")
                    print(f"📊 Quality Score: {score}/100")
                    print("="*60 + "\\n")
                    
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"❌ Error: {e}")
        
        print("\\n👋 Goodbye!")

if __name__ == "__main__":
    fusion_stt = AdvancedSinhalaSTTFusion()
    fusion_stt.run_interactive()