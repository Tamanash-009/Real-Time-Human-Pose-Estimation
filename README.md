# Real-Time Human Pose Estimation

A production-grade, real-time advanced human pose estimation system built utilizing **Python**, **OpenCV**, and **MediaPipe**. This application captures live webcam feeds, identifies 33 unique human body landmarks, and evaluates human posture dynamically (such as determining the phase of an arm curl based on internal skeletal angles).

## Features
- **Real-Time Landmark Detection:** Identifies and securely tracks all 33 major body points up to 30+ FPS.
- **Skeletal Visualization:** Dynamic drawing connects key joints seamlessly to form a structural human skeleton.
- **Key Joint Highlighting:** Shoulders, elbows, knees, and hips are prominently tracked with highlighted styling.
- **Dynamic Posture Analytics:** Built-in geometric capability to calculate the internal angles between specified tracking nodes. Tracks a live "Arm Curl" evaluation immediately upon starting.
- **Multi-display Modes:** Provides an interactive way to switch visualization outputs cleanly.

## Installation

1. Ensure **Python 3** is installed on your device.
2. Clone this repository (or download it directly).
3. Install the dependencies using pip:
   ```bash
   pip install -r requirements.txt
   ```
   *Note: This project relies explicitly on `mediapipe==0.10.14` for legacy solutions module compatibility.*

## Usage

You can start the application directly using the pre-configured batch file:
1. Double-click `run.bat`

Alternatively you can run via terminal:
```bash
python main.py
```

### Controls:
- **`m`** : Cycle through display modes `[Skeleton + Angles, full Skeleton, Landmarks Only]`
- **`q`** : Quit the application window

## File Structure
- `main.py` - Core entry point handling webcam tracking and visualization display cycles.
- `pose_detector.py` - The heavy lifting wrapper containing the Object-Oriented `PoseDetector` class built on MediaPipe.
- `requirements.txt` - Python module dependencies.
- `run.bat` - 1-Click Autostart executable batch script.

## Disclaimer
Please ensure sufficient lighting and an unobstructed camera angle for the best real-time accuracy and performance limits.
