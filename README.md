# Real-Time Traffic & Speed Analysis Dashboard

An advanced computer vision script utilizing YOLOv8 and OpenCV to detect, track, count, and estimate the speed of vehicles in a video stream.

## Features

* **YOLOv8 Object Detection & Tracking:** Accurately identifies vehicles (classes: car, motorcycle, bus, truck) and assigns unique IDs to track them across frames.


* **Speed Estimation:** Uses dual start and end lines (positioned at 40% and 70% of the frame height) and maps frame elapsed time against a known real-world distance (15 meters) to calculate speed in km/h.


* **Persistent State Management:** Stores entry frames and tracked speeds in dictionary data structures to ensure accurate time calculation and prevent duplicate counting.


* **Live Dashboard & Overlays:** Renders a real-time Heads-Up Display (HUD) showing the total vehicle count and the last recorded speed, while also overlaying individual calculated speeds directly above vehicle bounding boxes.


* **Automated Export:** Encodes and saves the processed, annotated video output as an MP4 file (`speed_dashboard.mp4`).



## How to Run

1. Install dependencies: `pip install ultralytics opencv-python numpy`
2. Place your input video in the same folder and update the `video_path` variable inside the script.


3. Run the script: `python code.py`
