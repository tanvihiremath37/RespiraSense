# 🫁 RespiraSense – Real-Time Lung Health Monitoring System

RespiraSense is a real-time respiratory monitoring system that captures lung sounds, processes them using DSP algorithms, and displays a live medical-style dashboard using Flask + HTML.

Developed for the **Healthcare Innovation Hackathon** (15 Nov 2025).

---

## 🔥 Key Features

### 🎤 **Lung Sound Acquisition (Arduino)**
- LM393 analog microphone module  
- DHT11 temperature sensor  
- 8 kHz sampling using Arduino Timer1  
- Serial streaming of 256-sample frames + temperature  

### 🧠 **Digital Signal Processing (Python)**
- **FIR Band-Pass Filter** (100–1500 Hz)  
- **IIR Notch Filter** (50 Hz)  
- **FFT-based wheeze detection**  
- **Goertzel DFT** at 500 Hz (for wheeze monitoring)  
- **Crackle detection** via kurtosis  
- **Cough detection** via envelope + temporal burst pattern  
- **Breathing rate estimation** from 2-second rolling window  

### 🌡 **Vital Monitoring**
- Live temperature monitoring  
- Fever indicator (temperature + wheeze correlation)

### 📊 **Live HTML Dashboard**
Rendered directly from Flask using HTML + CSS:
- 2s waveform  
- 4s spectrogram  
- Breathing rate  
- RMS (signal strength)  
- Wheeze index & frequency  
- Cough detection  
- Simple anomaly alerts  
- Fever warnings  

### 🌍 **Remote Access**
- Flask backend exposes `/data` for all metrics  
- `/waveform.png` and `/spectrogram.png` for live plots  
- Ngrok used to expose dashboard online 
