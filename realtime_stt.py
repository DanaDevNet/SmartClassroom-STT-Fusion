#!/usr/bin/env python3
"""
Real-time Speech-to-Text with Microphone Input
Supports both Sinhala and English using Whisper model fusion
"""

import torch
import numpy as np
import sounddevice as sd
import queue
import threading
import time
from transformers import pipeline
import tkinter as tk
from tkinter import scrolledtext, messagebox, ttk
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")

# ────────────────────────────────────────────────
#  Model Configuration
# ────────────────────────────────────────────────

SINHALA_MODEL_PATH = "openai/whisper-small"  # Replace with your fine-tuned Sinhala model
ENGLISH_MODEL_PATH = "openai/whisper-large-v3"

# Audio configuration
SAMPLE_RATE = 16000  # Whisper expects 16kHz
CHANNELS = 1
CHUNK_DURATION = 3.0  # seconds of audio to process at once
SILENCE_THRESHOLD = 0.001  # Lower threshold for better sensitivity
MIN_AUDIO_LENGTH = 0.8  # Minimum speech length
MAX_AUDIO_LENGTH = 15.0  # Maximum to prevent overflow
SILENCE_CHUNKS_LIMIT = 15  # Process after this many silent chunks

class RealTimeSTT:
    def __init__(self):
        self.pipe_si = None
        self.pipe_en = None
        self.audio_queue = queue.Queue()
        self.is_recording = False
        self.is_processing = False
        
        # Audio buffer
        self.audio_buffer = []
        self.silence_counter = 0
        self.max_silence_chunks = int(1.0 * SAMPLE_RATE / (CHUNK_DURATION * SAMPLE_RATE))
        
        # GUI elements
        self.root = None
        self.text_display = None
        self.status_label = None
        self.caption_label = None
        self.record_button = None

    def prepare_audio(self, audio_data):
        """Normalize audio and convert to mono float32."""
        if len(audio_data.shape) > 1:
            audio_data = np.mean(audio_data, axis=1)

        audio_data = audio_data.astype(np.float32)
        audio_data = audio_data - np.mean(audio_data)

        peak = np.max(np.abs(audio_data)) if len(audio_data) else 0.0
        if peak > 0:
            audio_data = audio_data / peak

        return audio_data

    def update_caption(self, text, model_name):
        """Show the latest caption prominently."""
        if self.caption_label is None:
            return

        display_text = text.strip() if text else ""
        if not display_text:
            display_text = "..."

        self.caption_label.config(text=f"{model_name}: {display_text}")
        
    def load_models(self):
        """Load both Whisper models"""
        device = 0 if torch.cuda.is_available() else "cpu"
        torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        
        print(f"Loading models on: {'GPU' if torch.cuda.is_available() else 'CPU'}")
        
        try:
            print("Loading Sinhala model...")
            self.pipe_si = pipeline(
                "automatic-speech-recognition",
                model=SINHALA_MODEL_PATH,
                torch_dtype=torch_dtype,
                device=device,
            )
            print("✅ Sinhala model loaded")
        except Exception as e:
            print(f"❌ Sinhala model error: {e}")
            return False
            
        try:
            print("Loading English model...")
            self.pipe_en = pipeline(
                "automatic-speech-recognition",
                model=ENGLISH_MODEL_PATH,
                torch_dtype=torch_dtype,
                device=device,
            )
            print("✅ English model loaded")
        except Exception as e:
            print(f"❌ English model error: {e}")
            return False
            
        return True
    
    def detect_sinhala_content(self, text):
        """Detect if text contains Sinhala characters"""
        sinhala_chars = ['අ', 'ආ', 'ඇ', 'ඈ', 'ඉ', 'ඊ', 'උ', 'ඌ', 'ඍ', 'ඎ', 'ඏ', 'ඐ', 'එ', 'ඒ', 'ඓ', 'ඔ', 'ඕ', 'ඖ',
                         'ක', 'ග', 'ඟ', 'ච', 'ජ', 'ඤ', 'ට', 'ඩ', 'ණ', 'ත', 'ද', 'න', 'ප', 'බ', 'ම', 'ය', 'ර', 'ල',
                         'ව', 'ස', 'හ', 'ළ', 'ෆ', '්', 'ා', 'ි', 'ී', 'ු', 'ූ', 'ෘ', 'ෙ', 'ේ', 'ො', 'ෝ', 'ෞ', 'ං', 'ඃ']
        return any(char in text for char in sinhala_chars)
    
    def fuse_transcribe_realtime(self, audio_data):
        """Transcribe audio using both models and return the better result"""
        if len(audio_data) < int(MIN_AUDIO_LENGTH * SAMPLE_RATE):
            return ""
            
        # Check length and normalize before processing
        duration = len(audio_data) / SAMPLE_RATE
        if duration > 30.0:  # Whisper's limit
            print(f"⚠️ Audio too long ({duration:.1f}s), truncating to 30s")
            audio_data = audio_data[:30 * SAMPLE_RATE]
            
        audio_data = self.prepare_audio(audio_data)
        
        text_si = ""
        text_en = ""
        
        # Try Sinhala model
        try:
            result_si = self.pipe_si(
                {"array": audio_data, "sampling_rate": SAMPLE_RATE},
                generate_kwargs={"language": "si", "task": "transcribe"}
            )
            text_si = result_si["text"].strip()
        except Exception as e:
            print(f"Sinhala model error: {e}")
        
        # Try English model
        try:
            result_en = self.pipe_en(
                {"array": audio_data, "sampling_rate": SAMPLE_RATE},
                generate_kwargs={"language": "en", "task": "transcribe"}
            )
            text_en = result_en["text"].strip()
        except Exception as e:
            print(f"English model error: {e}")
        
        # Fusion logic
        len_si = len(text_si.split())
        len_en = len(text_en.split())
        has_sinhala = self.detect_sinhala_content(text_si)
        
        # Decision logic
        if has_sinhala and len_si > 2:
            chosen = "Sinhala"
            result = text_si
        elif len_si > len_en + 3:
            chosen = "Sinhala"
            result = text_si
        elif len_en > len_si + 2:
            chosen = "English"
            result = text_en
        elif len_en > 0:
            chosen = "English"
            result = text_en
        else:
            chosen = "Sinhala"
            result = text_si
        
        self.root.after(0, lambda: self.update_caption(result, chosen))

        return result, chosen, text_si, text_en
    
    def audio_callback(self, indata, frames, time, status):
        """Callback function for audio input"""
        if status:
            print(f"Audio status: {status}")
        
        if self.is_recording:
            # Convert to mono if stereo
            if len(indata.shape) > 1 and indata.shape[1] > 1:
                audio_chunk = np.mean(indata, axis=1)
            else:
                audio_chunk = indata.flatten()
            
            # Check if there's actual speech (not just silence)
            audio_level = np.sqrt(np.mean(audio_chunk**2))
            
            # Debug: Print audio levels occasionally
            if hasattr(self, 'debug_counter'):
                self.debug_counter += 1
            else:
                self.debug_counter = 0
            
            if self.debug_counter % 100 == 0:  # Print every ~3 seconds
                print(f"🎵 Audio level: {audio_level:.4f} (threshold: {SILENCE_THRESHOLD})")
            
            if audio_level > SILENCE_THRESHOLD:
                self.audio_buffer.extend(audio_chunk)
                self.silence_counter = 0
                if len(self.audio_buffer) == len(audio_chunk):  # First chunk with speech
                    print(f"🎤 Speech detected! Level: {audio_level:.4f}")
            else:
                # Add chunk to buffer even during silence (helps with speech boundaries)
                if len(self.audio_buffer) > 0:
                    self.audio_buffer.extend(audio_chunk)
                self.silence_counter += 1
            
            # Check if we should process the audio
            buffer_length = len(self.audio_buffer) / SAMPLE_RATE if self.audio_buffer else 0
            
            should_process = False
            
            # Process if we have minimum length and enough silence
            if buffer_length >= MIN_AUDIO_LENGTH and self.silence_counter >= SILENCE_CHUNKS_LIMIT:
                should_process = True
                
            # Process if buffer is getting too long (prevent overflow)
            elif buffer_length >= MAX_AUDIO_LENGTH:
                should_process = True
            
            if should_process and len(self.audio_buffer) > 0:
                if not self.is_processing:
                    audio_data = np.array(self.audio_buffer.copy())
                    self.audio_buffer.clear()
                    self.silence_counter = 0
                    print(f"🎯 Processing {len(audio_data)/SAMPLE_RATE:.1f}s of audio...")
                    self.audio_queue.put(audio_data)
    
    def processing_thread(self):
        """Thread for processing audio data"""
        while self.is_recording:
            try:
                if not self.audio_queue.empty():
                    audio_data = self.audio_queue.get(timeout=1)
                    self.is_processing = True
                    
                    # Update status
                    self.root.after(0, lambda: self.status_label.config(text="🎯 Processing...", foreground="orange"))
                    
                    # Transcribe
                    result = self.fuse_transcribe_realtime(audio_data)
                    
                    if result and len(result) > 0:
                        if isinstance(result, tuple):
                            final_text, chosen_model, sinhala_text, english_text = result
                            timestamp = datetime.now().strftime("%H:%M:%S")
                            
                            display_text = f"[{timestamp}] ({chosen_model})\n{final_text}\n"
                            if len(sinhala_text) > 0 and len(english_text) > 0:
                                display_text += f"    └─ SI: {sinhala_text}\n    └─ EN: {english_text}\n"
                            display_text += "\n"
                        else:
                            timestamp = datetime.now().strftime("%H:%M:%S")
                            display_text = f"[{timestamp}]: {result}\n\n"
                        
                        # Update GUI
                        self.root.after(0, lambda: self.add_transcription(display_text))
                    
                    self.is_processing = False
                    self.root.after(0, lambda: self.status_label.config(text="🎤 Listening...", foreground="green"))
                    
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Processing error: {e}")
                self.is_processing = False
    
    def add_transcription(self, text):
        """Add transcription to the display"""
        self.text_display.insert(tk.END, text)
        self.text_display.see(tk.END)
    
    def toggle_recording(self):
        """Start/stop recording"""
        if not self.is_recording:
            self.start_recording()
        else:
            self.stop_recording()
    
    def start_recording(self):
        """Start recording from microphone"""
        if self.pipe_si is None or self.pipe_en is None:
            messagebox.showerror("Error", "Models not loaded!")
            return
            
        try:
            self.is_recording = True
            self.audio_buffer.clear()
            
            # Start audio stream
            self.stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=CHANNELS,
                callback=self.audio_callback,
                blocksize=int(CHUNK_DURATION * SAMPLE_RATE / 10),  # Smaller blocks for responsiveness
                dtype='float32'
            )
            self.stream.start()
            
            # Start processing thread
            self.processing_thread_obj = threading.Thread(target=self.processing_thread, daemon=True)
            self.processing_thread_obj.start()
            
            # Update GUI
            self.record_button.config(text="🛑 Stop Recording", style="Stop.TButton")
            self.status_label.config(text="🎤 Listening...", foreground="green")
            self.update_caption("Listening for Sinhala or English speech...", "Live Caption")
            
            print("🎤 Recording started...")
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to start recording: {e}")
            self.is_recording = False
    
    def stop_recording(self):
        """Stop recording"""
        self.is_recording = False
        
        if hasattr(self, 'stream'):
            self.stream.stop()
            self.stream.close()
        
        # Update GUI
        self.record_button.config(text="🎤 Start Recording", style="Start.TButton")
        self.status_label.config(text="⏹️ Stopped", foreground="red")
        self.update_caption("Recording stopped", "Live Caption")
        
        print("🛑 Recording stopped")
    
    def create_gui(self):
        """Create the GUI interface"""
        self.root = tk.Tk()
        self.root.title("Smart Classroom STT - Real-time Speech Recognition")
        self.root.geometry("800x600")
        
        # Configure style
        style = ttk.Style()
        style.configure("Start.TButton", foreground="green")
        style.configure("Stop.TButton", foreground="red")
        
        # Main frame
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Title
        title_label = ttk.Label(main_frame, text="🎯 Smart Classroom STT", font=("Arial", 16, "bold"))
        title_label.grid(row=0, column=0, columnspan=2, pady=(0, 10))

        self.caption_label = ttk.Label(
            main_frame,
            text="Live Caption: Waiting to start...",
            font=("Arial", 18, "bold"),
            wraplength=720,
            justify="center"
        )
        self.caption_label.grid(row=1, column=0, columnspan=2, pady=(0, 8))
        
        # Status
        self.status_label = ttk.Label(main_frame, text="⏹️ Ready to start", font=("Arial", 12))
        self.status_label.grid(row=2, column=0, columnspan=2, pady=(0, 10))
        
        # Record button
        self.record_button = ttk.Button(
            main_frame, 
            text="🎤 Start Recording", 
            command=self.toggle_recording,
            style="Start.TButton"
        )
        self.record_button.grid(row=3, column=0, pady=(0, 10), padx=(0, 5), sticky=tk.W)
        
        # Clear button
        clear_button = ttk.Button(
            main_frame, 
            text="🗑️ Clear", 
            command=lambda: self.text_display.delete(1.0, tk.END)
        )
        clear_button.grid(row=3, column=1, pady=(0, 10), padx=(5, 0), sticky=tk.W)
        
        # Transcription display
        text_frame = ttk.LabelFrame(main_frame, text="Transcriptions", padding="5")
        text_frame.grid(row=4, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), pady=(10, 0))
        
        self.text_display = scrolledtext.ScrolledText(
            text_frame, 
            width=80, 
            height=25, 
            wrap=tk.WORD,
            font=("Arial", 11)
        )
        self.text_display.pack(fill=tk.BOTH, expand=True)
        
        # Configure grid weights
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(0, weight=1)
        main_frame.rowconfigure(4, weight=1)
        
        # Add instructions
        instructions = """
Instructions:
1. Click 'Start Recording' to begin listening
2. Speak clearly into your microphone
3. The system will automatically detect Sinhala and English
4. Live captions will appear at the top and detailed transcriptions below
5. Click 'Stop Recording' when finished

Tips:
• Speak clearly and avoid background noise
• Wait a moment after speaking for processing
• Both Sinhala and English are supported simultaneously
        """
        
        self.text_display.insert(tk.END, instructions + "\n" + "="*60 + "\n\n")
    
    def run(self):
        """Main run method"""
        print("🚀 Starting Real-time Speech-to-Text System...")
        print("Loading models...")
        
        if not self.load_models():
            print("❌ Failed to load models")
            return
            
        print("✅ Models loaded successfully!")
        print("🎯 Starting GUI...")
        
        # Create and run GUI
        self.create_gui()
        
        # Handle window closing
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        
        print("✅ GUI started! You can now start recording.")
        self.root.mainloop()
    
    def on_closing(self):
        """Handle window closing"""
        if self.is_recording:
            self.stop_recording()
        self.root.destroy()

def main():
    """Main function"""
    print("🎯 Smart Classroom STT - Real-time Voice Recognition")
    print("=" * 60)
    
    # Check dependencies
    try:
        import sounddevice as sd
        print("✅ sounddevice imported successfully")
    except ImportError:
        print("❌ sounddevice not found. Please install it:")
        print("   pip install sounddevice")
        return
    
    # Create and run the STT system
    stt = RealTimeSTT()
    stt.run()

if __name__ == "__main__":
    main()