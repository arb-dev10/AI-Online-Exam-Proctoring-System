# AI-Based Online Exam Proctoring System

An AI-powered online exam proctoring system that monitors students in real time using Computer Vision and Deep Learning. The system automatically detects suspicious activities such as prohibited electronic devices, multiple persons, face absence, looking away from the screen, and speaking during an online examination.

---

## Project Overview

This project was developed during my internship to automate online examination monitoring using a webcam and microphone. The system uses state-of-the-art object detection and facial analysis techniques to identify potential cheating behaviors and automatically logs violations with screenshots and timestamps.

---

## Features

### Object Detection (YOLOv8)

- Mobile Phone Detection
- Laptop Detection
- Book Detection
- Multiple Person Detection

### Face Analysis (MediaPipe Face Mesh)

- Face Missing Detection
- Looking Away Detection (Head Pose Estimation)
- Lip Movement Detection

### Audio Analysis

- Voice Activity Detection
- Speaking Detection (Voice + Lip Movement)

### Automatic Violation Logging

- Saves violation screenshots
- Stores violation history in CSV format
- Displays real-time alerts

---

## Technologies Used

| Technology | Purpose |
|------------|---------|
| Python | Programming Language |
| YOLOv8 | Real-time Object Detection |
| OpenCV | Webcam Processing |
| MediaPipe Face Mesh | Face Landmark Detection |
| NumPy | Audio Processing |
| SoundDevice | Voice Activity Detection |
| CSV | Violation Logging |

---

## System Workflow

1. Capture webcam frames.
2. Detect prohibited objects using YOLOv8.
3. Detect face landmarks using MediaPipe Face Mesh.
4. Monitor head direction.
5. Monitor face visibility.
6. Detect lip movement.
7. Detect voice activity through microphone.
8. Combine lip movement and voice to identify speaking.
9. Detect multiple persons.
10. Generate alerts.
11. Save screenshots.
12. Store violation details in CSV.

---

## Project Structure

```
AI-Online-Exam-Proctoring-System
│
├── main.py
├── requirements.txt
├── README.md
├── .gitignore
├── yolov8n.pt
├── assets/
│   ├── architecture.png
│   ├── phone_detection.png
│   ├── book_detection.png
│   ├── multiple_person.png
│   ├── looking_away.png
│   ├── speaking_detection.png
│   └── face_missing.png
├── violations/
└── violations.csv
```

---

## Detection Pipeline

```
Webcam
    │
    ▼
OpenCV
    │
    ▼
YOLOv8 Object Detection
    │
    ├───────────────┐
    ▼               ▼
Objects        MediaPipe Face Mesh
                    │
                    ▼
             Face Analysis
                    │
                    ▼
             Voice Detection
                    │
                    ▼
            Violation Detection
                    │
         ┌──────────┴──────────┐
         ▼                     ▼
 Screenshot Saved        CSV Updated
```

---

## Detected Violations

- Mobile Phone Detected
- Laptop Detected
- Book Detected
- Multiple Persons Detected
- Face Not Visible
- Looking Away
- Speaking Detected

---

## Installation

Clone the repository

```bash
git clone https://github.com/arb-dev10/AI-Online-Exam-Proctoring-System.git
```

Move into the project directory

```bash
cd AI-Online-Exam-Proctoring-System
```

Create a virtual environment

```bash
python -m venv venv
```

Activate the virtual environment

Windows

```bash
venv\Scripts\activate
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the project

```bash
python main.py
```

---

## Dependencies

- ultralytics
- opencv-python
- mediapipe
- numpy
- sounddevice

---

## Screenshots

### Phone Detection

(Add Screenshot)

---

### Book Detection

(Add Screenshot)

---

### Multiple Person Detection

(Add Screenshot)

---

### Looking Away Detection

(Add Screenshot)

---

### Speaking Detection

(Add Screenshot)

---

### Face Missing Detection

(Add Screenshot)

---

## Sample Violation Log

| Timestamp | Violation |
|------------|-----------|
| 2026-07-20 11:05:18 | cell phone |
| 2026-07-20 11:06:44 | multiple_person |
| 2026-07-20 11:07:32 | speaking_detected |
| 2026-07-20 11:08:19 | looking_away |

---

## Future Enhancements

- Earbud Detection
- Headphone Detection
- Eye Gaze Tracking
- Face Recognition
- Browser Tab Switching Detection
- Cloud Dashboard
- Live Exam Monitoring
- Automatic PDF Reports

---

## Learning Outcomes

During this project, I gained practical experience in

- Computer Vision
- Object Detection using YOLOv8
- Face Landmark Detection using MediaPipe
- OpenCV
- Audio Processing
- Real-time AI Systems
- Python Development
- Debugging and Performance Optimization

---

## Acknowledgements

- Ultralytics YOLOv8
- OpenCV
- Google MediaPipe
- Python Community

---

## Author

**Arnab Banerjee**

GitHub: https://github.com/arb-dev10

LinkedIn: https://www.linkedin.com/in/arnabbanerjee2005/

Email: bnj.arb1@gmail.com
