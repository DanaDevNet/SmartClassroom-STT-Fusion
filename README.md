<![CDATA[<div align="center">

# 🎯 SmartClassroom-STT Fusion

### Real-time Bilingual Speech-to-Text System for Smart Classrooms

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Whisper](https://img.shields.io/badge/OpenAI-Whisper-412991?style=for-the-badge&logo=openai&logoColor=white)](https://github.com/openai/whisper)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/docs/transformers)
[![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)](LICENSE)

**A multi-model STT fusion system that combines custom-trained Sinhala (සිංහල) and English Whisper models with intelligent quality-based selection for accurate classroom transcription.**

[Features](#-features) · [Architecture](#-architecture) · [Quick Start](#-quick-start) · [Usage](#-usage) · [Web Dashboard](#-web-dashboard) · [Project Structure](#-project-structure)

</div>

---

## 📋 Overview

SmartClassroom-STT Fusion is a research project that addresses the challenge of accurate speech-to-text transcription in **bilingual classroom environments** where teachers and students frequently switch between **Sinhala (සිංහල)** and **English**. 

The system runs multiple Whisper models in parallel — including a custom fine-tuned Sinhala model — and uses a **quality-first fusion algorithm** to automatically select the best transcription, while filtering out repetitive garbage output common in low-resource language ASR.

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🔀 **Multi-Model Fusion** | Runs Sinhala and English Whisper models in parallel and fuses results |
| 🇱🇰 **Sinhala Support** | Custom-trained Whisper checkpoint for accurate Sinhala transcription |
| 🇺🇸 **English Support** | OpenAI Whisper (small/large-v3) for English transcription |
| 🧠 **Quality Scoring** | Intelligent 0–100 quality scoring with word diversity, length, and script analysis |
| 🚫 **Garbage Filtering** | Detects and filters repetitive character/word patterns common in Sinhala ASR |
| 🎙️ **Real-time STT** | Live microphone capture with voice activity detection and continuous transcription |
| 🖥️ **Desktop GUI** | Tkinter-based GUI with live captions, color-coded quality analysis, and session timer |
| 🌐 **Web Dashboard** | Responsive web interface for monitoring classroom transcription sessions |
| 🔄 **Auto Language Detection** | Automatically detects Sinhala Unicode characters (U+0D80–U+0DFF) in output |
| ⚡ **Fallback System** | Gracefully falls back to general Whisper models when the custom model isn't available |

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Audio Input (16kHz)                   │
│              Microphone / Audio File (.mp3)              │
└──────────────────────┬──────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────┐
│              Audio Preprocessing Pipeline               │
│  • Mono conversion  • Normalization  • Level check      │
│  • Silence detection  • Voice activity detection        │
└──────────────────────┬──────────────────────────────────┘
                       │
          ┌────────────┼────────────┐
          ▼            ▼            ▼
┌──────────────┐ ┌──────────┐ ┌──────────────┐
│   Custom     │ │ Whisper  │ │   Whisper    │
│   Sinhala    │ │  Auto    │ │   English    │
│  Checkpoint  │ │ Detect   │ │  (small /    │
│  (fine-tuned)│ │          │ │  large-v3)   │
└──────┬───────┘ └────┬─────┘ └──────┬───────┘
       │              │              │
       ▼              ▼              ▼
┌─────────────────────────────────────────────────────────┐
│                Quality Scoring Engine                    │
│  • Garbage detection (repetition ratio > 40%)           │
│  • Word diversity analysis (unique/total ratio)         │
│  • Sinhala script detection bonus                       │
│  • Length sweet-spot scoring (2-10 words optimal)       │
└──────────────────────┬──────────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────────┐
│              Fusion Decision Engine                      │
│  • Rank candidates by quality score (0-100)             │
│  • Filter garbage (score = 0)                           │
│  • Select best transcription                            │
│  • Classify: Excellent / Good / Fair / Poor             │
└──────────────────────┬──────────────────────────────────┘
                       │
          ┌────────────┼────────────┐
          ▼            ▼            ▼
   ┌───────────┐ ┌──────────┐ ┌──────────┐
   │  Desktop  │ │   Web    │ │ Terminal │
   │    GUI    │ │Dashboard │ │  Output  │
   └───────────┘ └──────────┘ └──────────┘
```

## 🚀 Quick Start

### Prerequisites

- **Python** 3.9 or higher
- **macOS / Linux / Windows** (tested on macOS with Apple Silicon)
- A working **microphone** for real-time transcription
- ~2 GB disk space for Whisper models (downloaded automatically)

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/DanaDevNet/SmartClassroom-STT-Fusion.git
cd SmartClassroom-STT-Fusion

# 2. Create a virtual environment
python3 -m venv .venv
source .venv/bin/activate   # macOS/Linux
# .venv\Scripts\activate    # Windows

# 3. Install dependencies
pip install -r requirements_realtime.txt
```

### Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `torch` | ≥ 2.0.0 | Deep learning framework |
| `transformers` | ≥ 4.30.0 | Hugging Face model loading & inference |
| `numpy` | ≥ 1.21.0 | Numerical computation |
| `soundfile` | ≥ 0.12.1 | Audio file I/O |
| `sounddevice` | ≥ 0.4.6 | Real-time microphone input |
| `librosa` | ≥ 0.10.0 | Audio processing utilities |
| `scipy` | ≥ 1.9.0 | Signal processing |

> **Note:** `tkinter` is included with standard Python installations and is required for the desktop GUI.

## 💻 Usage

### 1. Real-time STT with GUI (Recommended)

Launch the full-featured desktop application with live captions and model comparison:

```bash
python realtime_stt.py
```

**Features:**
- 🎤 Click **Start Recording** to begin listening
- 🔄 Automatic Sinhala/English detection
- 📊 Side-by-side model output comparison (SI vs EN)
- ⏱️ Timestamped transcription log

### 2. Advanced Fusion System (CLI)

Run the quality-first fusion engine from the terminal:

```bash
python advanced_sinhala_fusion.py
```

Press **Enter** to record 3-second audio clips. The system will:
1. Transcribe with the custom Sinhala model (if available)
2. Transcribe with fallback models (Auto, English, Sinhala modes)
3. Score each result (0–100)
4. Select the highest quality transcription

### 3. Complete GUI with Quality Analysis

Full GUI with color-coded quality analysis and model status indicators:

```bash
python complete_sinhala_stt_gui.py
```

### 4. Optimized Fusion (CLI)

Lightweight version with automatic model discovery:

```bash
python optimized_fusion.py
```

### 5. Other Variants

| Script | Description |
|--------|-------------|
| `fast_realtime_stt.py` | Optimized for low-latency real-time transcription |
| `language_aware_stt.py` | Language-aware transcription with smart routing |
| `smart_language_stt.py` | Intelligent language detection and switching |
| `simple_realtime_stt.py` | Simplified real-time STT for quick demos |
| `single_model_stt.py` | Single-model mode for resource-constrained setups |
| `ultra_fast_stt.py` | Ultra low-latency mode with reduced accuracy |
| `demo.py` / `stt_demo.py` | Quick demonstration scripts |

## 🌐 Web Dashboard

A responsive web-based dashboard for monitoring classroom STT sessions:

```bash
# Start the web server
./start_webapp.sh

# Or manually:
cd webapp && python3 -m http.server 8080
```

Then open **http://localhost:8080** in your browser.

**Dashboard features:**
- 📊 Final fused transcript display
- 🔀 Side-by-side model comparison view
- 🌐 Detected language indicator (Mixed SI + EN)
- 📈 Confidence percentage display
- ⏱️ Session timer
- 🟢 System status panel (Microphone, Sinhala Model, English Model, Fusion Engine)
- 📱 Fully responsive layout

## 🔬 Testing

Run the test suite to verify your setup:

```bash
# Test system setup and dependencies
python test_setup.py

# Test PyTorch installation
python test_torch.py

# Test fusion logic with sample audio
python test_fusion_logic.py

# Test fusion with voice clips (.mp3 files)
python test_fusion_with_voice_clips.py

# Quick fusion test
python quick_fusion_test.py

# Microphone test
python mic_test.py
```

## 📁 Project Structure

```
SmartClassroom-STT-Fusion/
│
├── 🎯 Core Fusion Systems
│   ├── advanced_sinhala_fusion.py    # Advanced fusion with quality filtering
│   ├── optimized_fusion.py           # Optimized fusion with auto model discovery
│   ├── fuse_two_whisper.py           # Two-model Whisper fusion logic
│   └── fusion_decision_demo.py       # Fusion decision logic demonstration
│
├── 🎙️ Real-time STT
│   ├── realtime_stt.py               # Full real-time STT with GUI
│   ├── fast_realtime_stt.py          # Low-latency real-time variant
│   ├── simple_realtime_stt.py        # Simplified real-time STT
│   └── ultra_fast_stt.py             # Ultra low-latency mode
│
├── 🖥️ GUI Applications
│   ├── complete_sinhala_stt_gui.py   # Complete GUI with quality analysis
│   ├── fixed_stt_gui.py             # Fixed/stable GUI version
│   └── fixed_stt.py                 # Fixed STT backend
│
├── 🌐 Language-aware Systems
│   ├── language_aware_stt.py         # Language-aware transcription
│   ├── smart_language_stt.py         # Smart language switching
│   ├── simple_language_stt.py        # Simple language detection
│   ├── improved_sinhala_stt.py       # Improved Sinhala transcription
│   └── quality_first_stt.py         # Quality-prioritized STT
│
├── 🌐 Web Interface
│   ├── webapp/
│   │   └── index.html                # Responsive web dashboard
│   └── start_webapp.sh               # Web server startup script
│
├── 🧪 Tests & Demos
│   ├── test_setup.py                 # Setup verification
│   ├── test_torch.py                 # PyTorch test
│   ├── test_fusion_logic.py          # Fusion logic tests
│   ├── test_fusion_with_voice_clips.py  # Voice clip tests
│   ├── test_fusion_quick.sh          # Quick test script
│   ├── quick_fusion_test.py          # Quick fusion test
│   ├── quick_test.py                 # Quick verification
│   ├── minimal_test.py              # Minimal test case
│   ├── mic_test.py                  # Microphone test
│   ├── demo.py                      # Demo script
│   └── stt_demo.py                  # STT demonstration
│
├── 🔧 Setup & Config
│   ├── setup_realtime.py            # Real-time setup script
│   ├── requirements_realtime.txt    # Python dependencies
│   ├── recover_checkpoint.py        # Model checkpoint recovery
│   ├── find_sinhala_model.py        # Model file discovery
│   └── single_model_stt.py         # Single model configuration
│
├── 🎵 Sample Audio Files
│   ├── 1.1.mp3, 2.1.mp3, 3.1.mp3   # Test audio clips
│   ├── 3.mp3, 23.mp3, 30.mp3       # Additional test clips
│   └── 14112.mp3                    # Test clip
│
├── debug_fusion_step_by_step.py     # Step-by-step fusion debugger
├── .gitignore                       # Git ignore rules
└── README.md                        # This file
```

## 🧠 How Fusion Works

The core innovation of this project is the **quality-first fusion algorithm**:

### 1. Multi-Model Transcription
Each audio segment is transcribed by multiple models simultaneously:
- **Custom fine-tuned Sinhala model** (highest priority when available)
- **Whisper Auto-detect** mode
- **Whisper English-forced** mode
- **Whisper Sinhala-forced** mode

### 2. Quality Scoring (0–100)

Each transcription is scored based on:

| Criterion | Points | Description |
|-----------|--------|-------------|
| Base score | 40–50 | Starting score for non-garbage text |
| Word count sweet spot | +25 | 2–10 words (optimal classroom utterance) |
| Word diversity | +20–25 | `unique_words / total_words` ratio |
| Sinhala script detected | +15–20 | Bonus for valid Sinhala Unicode content |
| Single word penalty | -20 | Very short single words are penalized |

### 3. Garbage Detection

The system filters common ASR failure modes:
- **Character repetition:** If any character > 40% of total → garbage
- **Word repetition:** If < 50% unique words → garbage
- **Known patterns:** Specific Sinhala repetitive patterns (e.g., `න්න්න්න්`)
- Garbage outputs receive a score of **0** and are excluded

### 4. Best Selection

The highest-scoring transcription is selected and labeled with:
- Language flag (🇱🇰 Sinhala / 🇺🇸 English)
- Source model (Custom-Trained / Fallback-Auto / etc.)
- Quality tier (Excellent ≥ 85 / Good ≥ 70 / Fair ≥ 50 / Poor)

## 🤝 Contributing

Contributions are welcome! Here are some areas where help would be appreciated:

- 🎯 Improving Sinhala model accuracy with more training data
- 🔧 Adding support for additional languages (Tamil, etc.)
- 📊 Implementing confidence calibration
- 🌐 Enhancing the web dashboard with WebSocket real-time updates
- 📱 Building a mobile-friendly interface

## 📄 License

This project is part of academic research. Please contact the author for licensing information.

## 👤 Author

**Dananjaya Ariyasena**  
GitHub: [@DanaDevNet](https://github.com/DanaDevNet)

---

<div align="center">

**Built with ❤️ for smarter classrooms in Sri Lanka 🇱🇰**

</div>
]]>
