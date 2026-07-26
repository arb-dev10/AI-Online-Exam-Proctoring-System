from ultralytics import YOLO
import cv2
import csv
import os
import time
from datetime import datetime
import mediapipe as mp
import sounddevice as sd
import numpy as np

# -----------------------------
# YOLO MODEL
# -----------------------------

model = YOLO("yolov8n.pt")

# -----------------------------
# MEDIAPIPE FACE MESH
# -----------------------------

mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# -----------------------------
# CONFIGURATION
# -----------------------------

PROHIBITED = [
    "cell phone",
    "laptop",
    "book"
]

FACE_MISSING_THRESHOLD = 5
LOOKING_AWAY_THRESHOLD = 10
VOICE_THRESHOLD = 20
SPEAKING_THRESHOLD = 5

voice_detected = False
voice_volume = 0

speaking_start = None

# -----------------------------
# FOLDERS
# -----------------------------

os.makedirs("violations", exist_ok=True)

csv_file = "violations.csv"

if not os.path.exists(csv_file):
    with open(csv_file, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Timestamp", "Violation"])

# -----------------------------
# TIMERS
# -----------------------------

last_capture = {}

for item in PROHIBITED:
    last_capture[item] = 0

last_capture["multiple_person"] = 0
last_capture["face_missing"] = 0
last_capture["looking_away"] = 0
last_capture["speaking"] = 0

face_missing_start = None
looking_away_start = None

# -----------------------------
# HELPER FUNCTION
# -----------------------------

def log_violation(violation, frame):

    current_time = datetime.now()

    filename = (
        f"violations/"
        f"{violation.replace(' ','_')}_"
        f"{current_time.strftime('%Y%m%d_%H%M%S')}.jpg"
    )

    cv2.imwrite(filename, frame)

    with open(csv_file, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                current_time.strftime("%Y-%m-%d %H:%M:%S"),
                violation
            ]
        )


def audio_callback(indata, frames, time_info, status):
    global voice_detected
    global voice_volume

    volume = np.linalg.norm(indata) * 100

    voice_volume = volume

    if volume > VOICE_THRESHOLD:
        voice_detected = True
    else:
        voice_detected = False


stream = sd.InputStream(
    callback=audio_callback,
    channels=1,
    samplerate=44100
)

stream.start()
# -----------------------------
# WEBCAM
# -----------------------------

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    person_count = 0

    # --------------------------------
    # YOLO DETECTION
    # --------------------------------

    results = model(
        frame, 
        classes=[0, 67, 63, 73],
        verbose=False)

    annotated_frame = frame.copy()

    for box in results[0].boxes:

        cls = int(box.cls[0])
        conf = float(box.conf[0])

        class_name = model.names[cls]
        if class_name not in [
            "person",
            "cell phone",
            "laptop",
            "book"
        ]:
            continue
        x1, y1, x2, y2 = map(
            int,
            box.xyxy[0]
        )

        label = f"{class_name} {conf:.2f}"

        cv2.rectangle(
            annotated_frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            annotated_frame,
            label,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        if class_name == "person":
            person_count += 1

        if class_name in PROHIBITED and conf > 0.5:

            current_time = time.time()

            if current_time - last_capture[class_name] > 5:

                print(
                    f"ALERT: {class_name.upper()} DETECTED "
                    f"({conf:.2f})"
                )

                log_violation(class_name, frame)

                last_capture[class_name] = current_time

    # --------------------------------
    # MULTIPLE PERSON DETECTION
    # --------------------------------

    if person_count > 1:

        current_time = time.time()

        if current_time - last_capture["multiple_person"] > 5:

            print(
                f"ALERT: MULTIPLE PERSONS DETECTED "
                f"({person_count} persons)"
            )

            log_violation(
                f"multiple_persons_{person_count}",
                frame
            )

            last_capture["multiple_person"] = current_time

    # --------------------------------
    # FACE MESH
    # --------------------------------

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    face_results = face_mesh.process(rgb)

    # --------------------------------
    # FACE MISSING
    # --------------------------------

    if not face_results.multi_face_landmarks:
        speaking_start = None

        if face_missing_start is None:
            face_missing_start = time.time()

        elif (
            time.time() - face_missing_start
            > FACE_MISSING_THRESHOLD
        ):

            cv2.putText(
                annotated_frame,
                "ALERT: FACE NOT VISIBLE",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                2
            )

            if (
                time.time()
                - last_capture["face_missing"]
                > 5
            ):

                print("ALERT: FACE NOT VISIBLE")

                log_violation(
                    "face_not_visible",
                    frame
                )

                last_capture["face_missing"] = time.time()

    else:

        face_missing_start = None

        # --------------------------------
        # LOOKING AWAY
        # --------------------------------

        face = face_results.multi_face_landmarks[0]
        upper_lip = face.landmark[13]
        lower_lip = face.landmark[14]

        mouth_gap = abs(
            upper_lip.y -
            lower_lip.y
        )

        lip_movement = mouth_gap > 0.02

        cv2.putText(
            annotated_frame,
            f"Mouth:{mouth_gap:.3f}",
            (20, 200),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 0),
            2
        )

        cv2.putText(
            annotated_frame,
            f"Volume:{voice_volume:.1f}",
            (20, 250),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )
        cv2.putText(
            annotated_frame,
            f"Voice: {'YES' if voice_detected else 'NO'}",
            (20, 280),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        nose_x = face.landmark[1].x

        left_face = face.landmark[234].x
        right_face = face.landmark[454].x

        face_center = (left_face + right_face) / 2

        offset = nose_x - face_center

        direction = "CENTER"

        if offset < -0.03:
            direction = "LEFT"

        elif offset > 0.03:
            direction = "RIGHT"

        cv2.putText(
            annotated_frame,
            f"LOOKING: {direction}",
            (20, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 0, 0),
            2
        )

        if direction != "CENTER":

            if looking_away_start is None:
                looking_away_start = time.time()

            elif (
                time.time() - looking_away_start
                > LOOKING_AWAY_THRESHOLD
            ):

                cv2.putText(
                    annotated_frame,
                    "ALERT: LOOKING AWAY",
                    (20, 150),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2
                )

                if (
                    time.time()
                    - last_capture["looking_away"]
                    > 5
                ):

                    print("ALERT: LOOKING AWAY")

                    log_violation(
                        "looking_away",
                        frame
                    )

                    last_capture["looking_away"] = time.time()

        else:

            looking_away_start = None
        # --------------------------------
        # SPEAKING DETECTION
        # --------------------------------

        if lip_movement and voice_detected:

            if speaking_start is None:
                speaking_start = time.time()

            elif (
                time.time() - speaking_start
                > SPEAKING_THRESHOLD
            ):

                cv2.putText(
                    annotated_frame,
                    "ALERT: SPEAKING DETECTED",
                    (20, 300),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2
                )

                if (
                    time.time()
                    - last_capture["speaking"]
                     > 5
                ):

                    print(
                        "ALERT: SPEAKING DETECTED"
                    )

                    log_violation(
                        "speaking_detected",
                        frame
                    )

                    last_capture["speaking"] = (
                        time.time()
                    )

        else:

                speaking_start = None

    # --------------------------------
    # DISPLAY
    # --------------------------------

    cv2.imshow(
        "Online Exam Proctoring",
        annotated_frame
    )

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# -----------------------------
# CLEANUP
# -----------------------------
stream.stop()
stream.close()
cap.release()
cv2.destroyAllWindows()