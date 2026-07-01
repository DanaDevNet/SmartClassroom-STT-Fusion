# 🎙️ SmartClassroom-STT Fusion

An easy-to-use Speech-to-Text (STT) system built for classrooms. It listens to spoken audio and automatically transcribes it, whether you speak in **Sinhala (සිංහල)** or **English**.

---

## 🌟 What does this do?

In bilingual classrooms, teachers and students often mix Sinhala and English. This project uses two AI speech models (Whisper) at the same time to:
1. **Detect Language:** Auto-detect if the speaker is talking in Sinhala or English.
2. **Select Best Result:** Pick the cleanest transcription.
3. **Filter Out Noise:** Automatically block repetitive words/errors common in speech-to-text tools.

---

## 🚀 How to Get Started (3 Easy Steps)

### Step 1: Install Python and Dependencies
Make sure you have **Python 3.9+** installed on your computer. Open your terminal/command prompt and run:

```bash
# Clone the project code
git clone https://github.com/DanaDevNet/SmartClassroom-STT-Fusion.git
cd SmartClassroom-STT-Fusion

# Install the required libraries
pip install -r requirements_realtime.txt
```

### Step 2: Test your Microphone
Before running the system, test if your microphone and setup are working:
```bash
python test_setup.py
```

### Step 3: Run the App!
Launch the main application with a user-friendly interface:
```bash
python realtime_stt.py
```

---

## 📱 Ways to Use This App

This project comes with different interfaces depending on how you want to use it:

### 1. The Main Desktop App (GUI)
* **Command:** `python realtime_stt.py`
* **What it is:** A desktop window where you click **Start Recording**, speak into your mic, and see live captions in real-time.

### 2. The Detailed Quality App (GUI)
* **Command:** `python complete_sinhala_stt_gui.py`
* **What it is:** A desktop window that shows you exactly how the AI scores and filters the quality of your speech.

### 3. The Web Dashboard
* **Command:** `./start_webapp.sh`
* **What it is:** A beautiful web browser dashboard (open http://localhost:8080) to monitor active classroom sessions.

---

## 🛠️ Main Tech Stack
- **Python** (The programming language)
- **PyTorch & HuggingFace** (To run the AI models)
- **OpenAI Whisper** (The Speech-to-Text AI)
- **Tkinter** (For the desktop windows)

---

## 👤 Author
Created by **Dananjaya Ariyasena**  
GitHub: [@DanaDevNet](https://github.com/DanaDevNet)
