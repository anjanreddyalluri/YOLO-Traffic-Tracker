# Real-Time Traffic Analysis Dashboard

An end-to-end computer vision script that uses YOLOv8 and OpenCV to detect, track, and count vehicles in a video stream. 

## Features
* **YOLOv8 Object Detection:** Accurately identifies vehicles (classes: car, motorcycle, bus, truck).
* **Persistent Tracking:** Uses track IDs to ensure vehicles are only counted once as they pass.
* **Dynamic Counting Line:** Automatically calculates the vertical center of any input video to draw the detection boundary.
* **Live Dashboard:** Renders a real-time Heads-Up Display (HUD) showing the current traffic count.
* **Automated Export:** Encodes and saves the annotated output as an MP4 file.

## Demonstration

[Results](https://github.com/user-attachments/assets/fbe6cf13-7188-4859-9d29-7268aa62a036)


## How to Run
1. Install dependencies: `pip install ultralytics opencv-python`
2. Place your input video in the same folder and update the `video_path` variable.
3. Run the script: `python detector.py`
