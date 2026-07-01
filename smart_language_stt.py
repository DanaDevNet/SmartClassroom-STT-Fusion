#!/usr/bin/env python3
"""
Smart Language Detection STT - Fixes Sinhala repetition issues
Prioritizes quality over language detection to avoid garbage transcriptions
"""

import torch
import numpy as np
import sounddevice as sd
import time
from transformers import pipeline
import warnings
warnings.filterwarnings("ignore")

MODEL_NAME = "openai/whisper-small"
SAMPLE_RATE = 16000
RECORD_SECONDS = 4
SILENCE_THRESHOLD = 0.003

class SmartLanguageSTT:
    def __init__(self):
        self.pipe = None
        
    def load_model(self):
        """Load Whisper model"""
        print("🚀 Loading Whisper model...")
        
        try:
            device = 0 if torch.cuda.is_available() else "cpu"
            torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
            
            self.pipe = pipeline(
                "automatic-speech-recognition", 
                model=MODEL_NAME,
                torch_dtype=torch_dtype,
                device=device
            )
            print("✅ Model ready!")
            return True
        except Exception as e:
            print(f"❌ Error: {e}")
            return False
    
    def has_sinhala_chars(self, text):
        """Check if text contains Sinhala characters"""
        if not text:
            return False
        sinhala_range = range(0x0D80, 0x0DFF)  # Sinhala Unicode block
        return any(ord(char) in sinhala_range for char in text)
    
    def is_repetitive_garbage(self, text):
        """Detect repetitive garbage patterns common in failed Sinhala transcriptions"""
        if not text or len(text.strip()) < 5:
            return True
            
        text = text.strip()
        
        # Check 1: Excessive character repetition
        if len(text) > 20:
            # Find most common character
            char_freq = {}
            for char in text.replace(' ', ''):
                char_freq[char] = char_freq.get(char, 0) + 1
            
            if char_freq:
                max_freq = max(char_freq.values())
                total_chars = len(text.replace(' ', ''))
                if max_freq / total_chars > 0.3:  # More than 30% same character
                    return True
        
        # Check 2: Very long single "word" 
        words = text.split()
        if len(words) == 1 and len(words[0]) > 30:
            return True
            
        # Check 3: Repetitive word patterns
        if len(words) >= 4:
            # Check if same word repeated many times
            word_counts = {}
            for word in words:
                word_counts[word] = word_counts.get(word, 0) + 1
            
            if word_counts:
                max_word_freq = max(word_counts.values())
                if max_word_freq / len(words) > 0.5:  # More than 50% same word
                    return True
        
        return False
    
    def calculate_quality_score(self, text):
        """Calculate transcription quality score (0-100)"""
        if not text or len(text.strip()) < 2:
            return 0
            
        text = text.strip()
        
        if self.is_repetitive_garbage(text):
            return 0  # Garbage gets 0 score
            
        score = 50  # Base score
        
        # Length bonus (reasonable length)
        words = text.split()
        if 2 <= len(words) <= 8:
            score += 20
        elif len(words) == 1 and 3 <= len(text) <= 15:
            score += 15  # Single reasonable word
        
        # Diversity bonus
        if len(words) >= 2:
            unique_words = set(words)
            diversity = len(unique_words) / len(words)
            score += int(diversity * 20)
        
        # Readability bonus
        if text.replace(' ', '').isalnum() or any(c.isalpha() for c in text):
            score += 10
            
        return min(score, 100)
    
    def transcribe_with_fallbacks(self, audio_data):
        """Try multiple transcription approaches with quality scoring"""
        results = []
        
        # Method 1: Auto-detect (no language specified)
        try:
            print("   🎯 Auto-detection...")
            result = self.pipe(audio_data, generate_kwargs={"task": "transcribe"})
            text = result["text"].strip()
            score = self.calculate_quality_score(text)
            has_sinhala = self.has_sinhala_chars(text)
            results.append({
                'text': text,
                'method': 'Auto',
                'score': score,
                'has_sinhala': has_sinhala
            })
            print(f"      → \"{text[:50]}{'...' if len(text) > 50 else ''}\" (Score: {score})")
        except Exception as e:
            print(f"   ❌ Auto failed: {e}")\n        # Method 2: Explicit English\n        try:\n            print(\"   🇺🇸 English mode...\")\n            result = self.pipe(audio_data, generate_kwargs={\"language\": \"en\", \"task\": \"transcribe\"})\n            text = result[\"text\"].strip()\n            score = self.calculate_quality_score(text)\n            results.append({\n                'text': text,\n                'method': 'English',\n                'score': score,\n                'has_sinhala': False  # Forced English\n            })\n            print(f\"      → \\\"{text[:50]}{'...' if len(text) > 50 else ''}\\\" (Score: {score})\")\n        except Exception as e:\n            print(f\"   ❌ English failed: {e}\")\n            \n        # Method 3: Explicit Sinhala (only if other methods failed)\n        if all(r['score'] < 30 for r in results):  # Only try if others are poor\n            try:\n                print(\"   🇱🇰 Sinhala mode (backup)...\")\n                result = self.pipe(audio_data, generate_kwargs={\"language\": \"si\", \"task\": \"transcribe\"})\n                text = result[\"text\"].strip()\n                score = self.calculate_quality_score(text)\n                results.append({\n                    'text': text,\n                    'method': 'Sinhala',\n                    'score': score,\n                    'has_sinhala': True\n                })\n                print(f\"      → \\\"{text[:50]}{'...' if len(text) > 50 else ''}\\\" (Score: {score})\")\n            except Exception as e:\n                print(f\"   ❌ Sinhala failed: {e}\")\n                \n        return results\n    \n    def choose_best_transcription(self, results):\n        \"\"\"Choose best result prioritizing quality over language detection\"\"\"\n        if not results:\n            return \"No transcription available\", \"Unknown\"\n            \n        # Filter out garbage (score = 0)\n        good_results = [r for r in results if r['score'] > 0]\n        \n        if not good_results:\n            # All results are garbage, return the \"least bad\" one\n            if results:\n                best = max(results, key=lambda x: len(x['text'].split()))\n                return best['text'], f\"{best['method']} (Low Quality)\"\n            return \"No speech detected\", \"Unknown\"\n        \n        # Sort by score (quality first)\n        good_results.sort(key=lambda x: x['score'], reverse=True)\n        \n        # Show decision process\n        print(\"\\n📊 Quality Analysis:\")\n        for r in good_results:\n            lang = \"🇱🇰 Sinhala\" if r['has_sinhala'] else \"🇺🇸 English\"\n            quality = \"🟢 Good\" if r['score'] >= 70 else \"🟡 OK\" if r['score'] >= 40 else \"🔴 Poor\"\n            print(f\"   {lang} ({r['method']}): {r['score']}/100 {quality}\")\n        \n        # Choose the highest quality result\n        best = good_results[0]\n        \n        # Determine final language\n        if best['has_sinhala']:\n            language = \"Sinhala 🇱🇰\"\n        else:\n            language = \"English 🇺🇸\"\n            \n        confidence = \"High\" if best['score'] >= 70 else \"Medium\" if best['score'] >= 40 else \"Low\"\n        \n        return best['text'], f\"{language} ({best['method']}, {confidence})\")\n    \n    def record_and_process(self):\n        \"\"\"Record and process speech with smart quality control\"\"\"\n        print(f\"\\n🔴 Recording for {RECORD_SECONDS} seconds...\")\n        print(\"   Speak clearly in Sinhala or English!\")\n        \n        # Countdown\n        for i in range(3, 0, -1):\n            print(f\"   {i}...\", end=\"\", flush=True)\n            time.sleep(0.7)\n        print(\" 🎤 RECORDING!\")\n        \n        # Record\n        audio = sd.rec(\n            int(RECORD_SECONDS * SAMPLE_RATE), \n            samplerate=SAMPLE_RATE, \n            channels=1, \n            dtype='float32'\n        )\n        sd.wait()\n        \n        audio_flat = audio.flatten()\n        max_level = np.max(np.abs(audio_flat))\n        \n        print(f\"\\n📊 Recorded - Audio level: {max_level:.4f}\")\n        \n        if max_level < 0.005:\n            print(\"⚠️ Very quiet audio - please speak louder!\")\n            return\n        \n        # Trim silence\n        mask = np.abs(audio_flat) > SILENCE_THRESHOLD\n        if np.any(mask):\n            indices = np.where(mask)[0]\n            start = max(0, indices[0] - int(0.2 * SAMPLE_RATE))\n            end = min(len(audio_flat), indices[-1] + int(0.3 * SAMPLE_RATE))\n            \n            trimmed = audio_flat[start:end]\n            duration = len(trimmed) / SAMPLE_RATE\n            \n            if duration < 0.8:\n                print(\"⚠️ Too short - please speak longer!\")\n                return\n                \n            print(f\"🎯 Processing {duration:.1f}s of speech...\")\n            \n            # Normalize\n            if np.max(np.abs(trimmed)) > 0:\n                trimmed = trimmed / np.max(np.abs(trimmed)) * 0.9\n            \n            # Transcribe with multiple methods\n            results = self.transcribe_with_fallbacks(trimmed)\n            \n            if results:\n                text, method = self.choose_best_transcription(results)\n                \n                # Display result\n                print(\"\\n\" + \"=\"*80)\n                print(f\"🎤 FINAL RESULT ({method})\")\n                print(f\"💬 \\\"{text}\\\"\")\n                print(\"=\"*80)\n            else:\n                print(\"❌ No results - please try again\")\n        else:\n            print(\"❌ No speech detected - check microphone\")\n    \n    def run(self):\n        \"\"\"Main loop\"\"\"\n        print(\"🧠 Smart Language Detection STT\")\n        print(\"=\"*60)\n        print(\"🎯 Prioritizes quality to avoid Sinhala repetition issues\")\n        \n        if not self.load_model():\n            return\n        \n        print(\"\\n💡 Instructions:\")\n        print(\"• Press ENTER to record for 4 seconds\")\n        print(\"• Quality-first approach prevents garbage results\")\n        print(\"• Supports both Sinhala and English\")\n        print(\"• Type 'quit' to exit\\n\")\n        \n        while True:\n            try:\n                cmd = input(\"🎤 Press ENTER to record (or 'quit'): \").strip().lower()\n                \n                if cmd in ['quit', 'exit', 'q']:\n                    print(\"👋 Goodbye!\")\n                    break\n                \n                self.record_and_process()\n                \n            except KeyboardInterrupt:\n                print(\"\\n👋 Goodbye!\")\n                break\n\nif __name__ == \"__main__\":\n    stt = SmartLanguageSTT()\n    stt.run()