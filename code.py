import cv2
from ultralytics import YOLO

# 1. Load the AI brain
model = YOLO("yolov8n.pt") 

# Open the video file
video_path = "Moving_cars.mp4" # UPDATE THIS to your video name
cap = cv2.VideoCapture(video_path)

# Video Setup & Properties
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = cap.get(cv2.CAP_PROP_FPS) # We need the frames per second for our stopwatch!

# Video Writer Setup
fourcc = cv2.VideoWriter_fourcc(*'avc1')

# Save as an .mp4 file instead of .avi
out = cv2.VideoWriter('speed_dashboard.mp4', fourcc, 20.0, (frame_width, frame_height))

# --- NEW: Speed Calibration Setup ---
# We place two lines on the screen. 
LINE_1 = int(frame_height * 0.4) # Start line at 40% down the screen
LINE_2 = int(frame_height * 0.7) # End line at 70% down the screen

# We assume the real-world distance between these two lines is 15 meters
KNOWN_DISTANCE_METERS = 15 

# Memory systems
entry_frames = {}   # Remembers when a car hit the first line
tracked_speeds = {} # Stores the final calculated speed
traffic_count = 0
current_frame_number = 0
last_recorded_speed = 0

while True:
    success, frame = cap.read()
    if not success:
        print("Video finished! Check for speed_dashboard.avi")
        break

    current_frame_number += 1

    # 2. The Tracker 
    results = model.track(frame, persist=True, classes=[2, 3, 5, 7], conf=0.5)
    annotated_frame = results[0].plot()

    # 3. Draw the Start and End lines
    cv2.line(annotated_frame, (0, LINE_1), (frame_width, LINE_1), (255, 255, 0), 2) # Cyan Start Line
    cv2.line(annotated_frame, (0, LINE_2), (frame_width, LINE_2), (0, 0, 255), 3)   # Red End Line

    # 4. The Speed Logic
    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        track_ids = results[0].boxes.id.cpu().numpy()

        for box, track_id in zip(boxes, track_ids):
            x1, y1, x2, y2 = box
            center_y = int((y1 + y2) / 2)

            # Did the car cross the START line? (Moving downwards)
            if LINE_1 - 15 < center_y < LINE_1 + 15:
                if track_id not in entry_frames:
                    entry_frames[track_id] = current_frame_number # Start the stopwatch!

            # Did the car cross the END line?
            if LINE_2 - 15 < center_y < LINE_2 + 15:
                # Check if we saw it cross the start line first
                if track_id in entry_frames and track_id not in tracked_speeds:
                    # Calculate Time
                    frames_elapsed = current_frame_number - entry_frames[track_id]
                    time_in_seconds = frames_elapsed / fps
                    
                    # Calculate Speed (Meters per Second, then convert to Km/h)
                    speed_mps = KNOWN_DISTANCE_METERS / time_in_seconds
                    speed_kmh = int(speed_mps * 3.6)
                    
                    # Save it and update dashboard
                    tracked_speeds[track_id] = speed_kmh
                    last_recorded_speed = speed_kmh
                    traffic_count += 1

            # If we know the speed of this car, draw it right above the bounding box!
            if track_id in tracked_speeds:
                cv2.putText(annotated_frame, f"{tracked_speeds[track_id]} km/h", 
                            (int(x1), int(y1) - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)

    # 5. Build the Dashboard UI
    cv2.rectangle(annotated_frame, (10, 10), (450, 130), (0, 0, 0), -1)
    cv2.putText(annotated_frame, "Live Traffic & Speed", (20, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(annotated_frame, f"Total Vehicles: {traffic_count}", (20, 80), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)
    cv2.putText(annotated_frame, f"Last Speed: {last_recorded_speed} km/h", (20, 115), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    # Save and Show
    out.write(annotated_frame)
    cv2.imshow("Smart Traffic Dashboard", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Processing stopped early.")
        break

cap.release()
out.release()
cv2.destroyAllWindows()
