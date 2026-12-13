
import os
import time
from datetime import datetime

import cv2
from ultralytics import YOLO

os.makedirs("evidence", exist_ok=True)

print("SUSPICIOUS CCTV ACTIVITY DETECTOR")
print("1. Upload a recorded video")
print("2. Use live webcam")

choice = input("Select video source (1 or 2): ").strip()

if choice == "1":
    video_path = input("Enter the video file path: ").strip().strip('"')
    cap = cv2.VideoCapture(video_path)
elif choice == "2":
    cap = cv2.VideoCapture(0)
else:
    print("Invalid choice.")
    raise SystemExit

if not cap.isOpened():
    print("Could not open the video source.")
    raise SystemExit

model = YOLO("yolov8n.pt")

fps = cap.get(cv2.CAP_PROP_FPS)
if not fps or fps <= 0:
    fps = 25.0

success, first_frame = cap.read()

if not success:
    print("Could not read the video.")
    cap.release()
    raise SystemExit

print("Select the restricted area using your mouse.")
print("Drag a rectangle and press ENTER or SPACE to confirm.")

zone = cv2.selectROI(
    "Select Restricted Area",
    first_frame,
    showCrosshair=True,
    fromCenter=False
)
cv2.destroyWindow("Select Restricted Area")

zx, zy, zw, zh = map(int, zone)

if zw == 0 or zh == 0:
    print("No area selected.")
    cap.release()
    raise SystemExit

if choice == "1":
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

delay = float(input(
    "Seconds before the area becomes restricted: "
))

displacement_threshold = 60
missing_limit = 15

start_time = time.monotonic()
frame_number = 0

baseline = {}
missing_counts = {}
moved_counts = {}
alerted = set()
previous_person_inside = False

print("Monitoring started. Press Q to quit.")

def save_incident(message, frame, video_time):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    filename = f"evidence/incident_{timestamp}.jpg"

    cv2.imwrite(filename, frame)

    print(
        f"ALERT: {message} | "
        f"Video time: {video_time:.2f}s | "
        f"Evidence: {filename}"
    )

while cap.isOpened():
    success, frame = cap.read()

    if not success:
        break

    height, width = frame.shape[:2]
    frame_number += 1

    if choice == "1":
        video_time = frame_number / fps
        restricted = video_time >= delay
    else:
        video_time = time.monotonic() - start_time
        restricted = video_time >= delay

    # Track detected people and objects across frames.
    result = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        conf=0.35,
        verbose=False
    )[0]

    person_inside = False
    current_objects = {}

    if result.boxes is not None:
        for box in result.boxes:
            class_id = int(box.cls[0])
            class_name = model.names[class_id]

            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2

            track_id = None

            if box.id is not None:
                track_id = int(box.id[0])

            inside = (
                zx <= cx <= zx + zw
                and zy <= cy <= zy + zh
            )

            color = (0, 255, 0)

            if class_name == "person":
                if inside:
                    color = (0, 0, 255)

                    if restricted:
                        person_inside = True
            elif inside and track_id is not None:
                current_objects[track_id] = {
                    "class": class_name,
                    "center": (cx, cy)
                }

            cv2.rectangle(
                frame, (x1, y1), (x2, y2), color, 2
            )

            label = class_name

            if track_id is not None:
                label += f" ID:{track_id}"

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

    # Record a baseline before restriction begins.
    if not restricted:
        for track_id, obj in current_objects.items():
            if track_id not in baseline:
                baseline[track_id] = obj.copy()

    else:
        # Detect unauthorized entry.
        if person_inside and not previous_person_inside:
            save_incident(
                "Unauthorized entry detected",
                frame,
                video_time
            )

        # Check whether baseline objects disappear or move.
        for track_id, old_obj in list(baseline.items()):
            old_class = old_obj["class"]
            old_center = old_obj["center"]

            if track_id not in current_objects:
                missing_counts[track_id] = (
                    missing_counts.get(track_id, 0) + 1
                )

                if (
                    missing_counts[track_id] >= missing_limit
                    and track_id not in alerted
                ):
                    save_incident(
                        f"Possible removal of {old_class}",
                        frame,
                        video_time
                    )
                    alerted.add(track_id)

                continue

            missing_counts[track_id] = 0

            new_obj = current_objects[track_id]

            if new_obj["class"] != old_class:
                continue

            nx, ny = new_obj["center"]
            ox, oy = old_center

            distance = ((nx - ox) ** 2 + (ny - oy) ** 2) ** 0.5

            if distance > displacement_threshold:
                moved_counts[track_id] = (
                    moved_counts.get(track_id, 0) + 1
                )
            else:
                moved_counts[track_id] = 0

            moved_key = f"moved_{track_id}"

            if (
                moved_counts[track_id] >= missing_limit
                and moved_key not in alerted
            ):
                save_incident(
                    f"Possible displacement of {old_class}",
                    frame,
                    video_time
                )
                alerted.add(moved_key)

        # Keep entry alerts edge-triggered.
        previous_person_inside = person_inside

    # Draw the restricted zone and status.
    zone_color = (0, 0, 255) if restricted else (255, 200, 0)

    cv2.rectangle(
        frame,
        (zx, zy),
        (zx + zw, zy + zh),
        zone_color,
        3
    )

    status = "RESTRICTED" if restricted else "NOT RESTRICTED"

    cv2.putText(
        frame,
        status,
        (zx, max(zy - 10, 25)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        zone_color,
        2
    )

    cv2.putText(
        frame,
        f"Time: {video_time:.1f}s",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.imshow("Suspicious CCTV Activity Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("Monitoring stopped.")
