import cv2
from ultralytics import YOLO

# 1. Load the AI brain
model = YOLO("yolov8n.pt") 

# --- NEW: Use a Video File Instead of Webcam ---
# Replace 'my_street_video.mp4' with the actual name of your video file!
video_path = "Moving_cars.mp4"
cap = cv2.VideoCapture(video_path)

# --- NEW: Video Saving Setup ---
# Get the exact width and height of your video file
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Set up the video writer to save an 'avi' file (using XVID, which worked for you earlier)
# Video Writer Setup
fourcc = cv2.VideoWriter_fourcc(*'avc1')

# Save as an .mp4 file instead of .avi
out = cv2.VideoWriter('dashboard.mp4', fourcc, 20.0, (frame_width, frame_height))

# Make the counting line dynamic (exactly in the middle of whatever video you use)
LINE_Y = int(frame_height / 2) 

# Memory system
crossed_vehicles = {}
traffic_count = 0

while True:
    success, frame = cap.read()
    
    # If the video ends (no more frames), break the loop automatically
    if not success:
        print("Video finished processing! Check your folder for dashboard_output.avi")
        break

    # 2. The Tracker 
    results = model.track(frame, persist=True, classes=[2, 3, 5, 7], conf=0.5)
    annotated_frame = results[0].plot()

    # 3. Draw the red "finish line"
    cv2.line(annotated_frame, (0, LINE_Y), (frame_width, LINE_Y), (0, 0, 255), 3)

    # 4. The Counting Logic
    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        track_ids = results[0].boxes.id.cpu().numpy()

        for box, track_id in zip(boxes, track_ids):
            x1, y1, x2, y2 = box
            center_y = int((y1 + y2) / 2)

            # If the center of the car touches our line (within a 15-pixel margin)
            if LINE_Y - 15 < center_y < LINE_Y + 15:
                if track_id not in crossed_vehicles:
                    crossed_vehicles[track_id] = True 
                    traffic_count += 1                

    # 5. Build the Dashboard UI
    cv2.rectangle(annotated_frame, (10, 10), (350, 100), (0, 0, 0), -1)
    cv2.putText(annotated_frame, "Live Traffic Dashboard", (20, 40), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(annotated_frame, f"Total Vehicles: {traffic_count}", (20, 80), 
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 3)

    # --- NEW: Save the Frame ---
    out.write(annotated_frame)

    # Show the live processing
    cv2.imshow("Smart Traffic Dashboard", annotated_frame)

    # Press 'q' to quit early
    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Processing stopped early. Saving video...")
        break

# Clean everything up and finalize the saved video
cap.release()
out.release() 
cv2.destroyAllWindows()