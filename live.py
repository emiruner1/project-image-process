"""Run on a live camera, a drone stream or a video file. Press Q to quit, T to switch tiles on or off.

python live.py                                  computer camera
python live.py rtmp://192.168.1.20/live/drone   drone stream
python live.py samples/drone_approach.mp4 --tiles --save result.mp4
"""

import argparse
import time
from pathlib import Path

import cv2

from face_pipeline import FaceRecognizer, draw_faces, load_image

parser = argparse.ArgumentParser()
parser.add_argument("source", nargs="?", default="0", help="camera number, stream address or video file")
parser.add_argument("--people", default="samples/enrolled", help="folder with one photo per person (file name = name)")
parser.add_argument("--tiles", action="store_true", help="find small faces, but slower")
parser.add_argument("--save", help="write the result to this video file instead of showing a window")
args = parser.parse_args()

system = FaceRecognizer()
for path in sorted(Path(args.people).iterdir()):
    if path.suffix.lower() in (".png", ".jpg", ".jpeg"):
        system.enroll(path.stem, load_image(path.read_bytes()))
print("Enrolled:", ", ".join(system.people) or "nobody")

video = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
if not video.isOpened():
    raise SystemExit(f"Could not open {args.source}")
writer = None
tiles = args.tiles
while True:
    ok, frame = video.read()
    if not ok:
        break
    start = time.perf_counter()
    result = draw_faces(frame, system.recognize(frame, tiled=tiles))
    fps = 1 / (time.perf_counter() - start)
    if args.save:
        if writer is None:
            size = frame.shape[1], frame.shape[0]
            writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), video.get(cv2.CAP_PROP_FPS) or 25, size)
        writer.write(result)
        continue
    cv2.putText(result, f"{fps:.1f} FPS  tiles {'on' if tiles else 'off'}", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imshow("Drone face recognition (Q = quit)", result)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord("t"):
        tiles = not tiles
video.release()
if writer:
    writer.release()
