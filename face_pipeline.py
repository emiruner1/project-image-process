"""Image-processing pipeline: drone frame -> preprocess -> YOLO -> align -> face vector -> decision."""

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime

onnxruntime.set_default_logger_severity(3)  # show errors only, not warnings

MODEL_DIR = Path(__file__).parent / "models"
MODELS = {
    "yolov8n-face.onnx": (
        "https://github.com/yakhyo/yolov8-face-onnx-inference/releases/download/weights/yolov8n-face.onnx",
        "33f3951af7fc0c4d9b321b29cdcd8c9a59d0a29a8d4bdc01fcb5507d5c714809",
    ),
    "face_recognition_sface_2021dec.onnx": (
        "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
        "face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
    ),
}

YOLO_SIZE = 640          # the YOLO model accepts exactly 640x640 pixels
TILE_OVERLAP = 128       # tiles overlap so a face on a tile border is still complete in one of them
DETECT_THRESHOLD = 0.5   # minimum YOLO confidence
NMS_THRESHOLD = 0.45     # boxes overlapping more than this are the same face
# Cosine similarity limit. OpenCV recommends 0.363 for comparing two photos, but against 20 enrolled
# people it accepted 12.5% of strangers in our test. 0.45 accepts about 1% (see evaluate.py).
MATCH_THRESHOLD = 0.45
MIN_FACE_WIDTH = 20      # below this (pixels) we do not decide: too little detail

FACE_SIZE = 112
# Where the eyes, nose and mouth corners must be in the 112x112 face that SFace was trained on.
TEMPLATE = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32,
)

GREEN, RED, GRAY = (80, 175, 0), (40, 40, 230), (150, 150, 150)  # BGR


@dataclass
class Face:
    box: np.ndarray        # x1, y1, x2, y2
    confidence: float      # YOLO confidence, 0..1
    landmarks: np.ndarray  # 5 points: eyes, nose, mouth corners
    name: str | None = None
    similarity: float = 0.0
    status: str = "unknown"  # verified / unknown / too small

    @property
    def width(self) -> float:
        return float(self.box[2] - self.box[0])


def model_path(name: str) -> str:
    """Return the path of a model file; download it the first time and check that it is intact."""
    url, sha256 = MODELS[name]
    path = MODEL_DIR / name
    if not path.exists():
        MODEL_DIR.mkdir(exist_ok=True)
        print(f"Downloading {name} ...")
        with urllib.request.urlopen(url, timeout=120) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != sha256:
            raise RuntimeError(f"{name} was not downloaded correctly, please try again.")
        path.write_bytes(data)
    return str(path)


def load_image(data: bytes) -> np.ndarray:
    """Decode an image file's bytes into a BGR array (height, width, 3)."""
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if data else None
    if image is None:
        raise ValueError("The file could not be read as an image.")
    return image


def preprocess(frame: np.ndarray) -> np.ndarray:
    """Improve local contrast (CLAHE), then reduce noise but keep edges (bilateral filter).

    Only the lightness channel is changed, so the colors the neural networks expect are kept.
    """
    lightness, a, b = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2LAB))
    lightness = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lightness)
    lightness = cv2.bilateralFilter(lightness, d=5, sigmaColor=20, sigmaSpace=5)
    return cv2.cvtColor(cv2.merge([lightness, a, b]), cv2.COLOR_LAB2BGR)


def tile_starts(length: int) -> list[int]:
    """Start positions of 640-pixel tiles that cover `length` pixels with overlap."""
    if length <= YOLO_SIZE:
        return [0]
    count = int(np.ceil((length - TILE_OVERLAP) / (YOLO_SIZE - TILE_OVERLAP)))
    return [round(i * (length - YOLO_SIZE) / (count - 1)) for i in range(count)]


class FaceDetector:
    """YOLOv8n trained on faces. Gives a box, a confidence and 5 landmarks for each face."""

    def __init__(self):
        self.net = onnxruntime.InferenceSession(
            model_path("yolov8n-face.onnx"), providers=["CPUExecutionProvider"]
        )

    def _run_yolo(self, image: np.ndarray) -> np.ndarray:
        """Run YOLO on one image (made to fit 640x640). Rows: x1 y1 x2 y2 confidence + 10 landmark values."""
        scale = min(YOLO_SIZE / image.shape[0], YOLO_SIZE / image.shape[1], 1.0)
        if scale < 1.0:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        canvas = np.full((YOLO_SIZE, YOLO_SIZE, 3), 114, np.uint8)
        canvas[: image.shape[0], : image.shape[1]] = image
        blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, swapRB=True)

        rows = []
        # Three output grids: cells of 8, 16 and 32 pixels, for small, medium and large faces.
        for output in self.net.run(None, {self.net.get_inputs()[0].name: blob}):
            channels, grid_h, grid_w = output.shape[1:]
            stride = YOLO_SIZE // grid_h
            cells = output[0].reshape(channels, -1).T
            confidence = 1 / (1 + np.exp(-np.clip(cells[:, 64], -50, 50)))
            keep = np.flatnonzero(confidence >= DETECT_THRESHOLD)
            if len(keep) == 0:
                continue
            cells, confidence = cells[keep], confidence[keep]
            grid = np.stack([keep % grid_w, keep // grid_w], axis=1).astype(np.float32)
            # Each box side is a probability over 16 distances; the expected value is the distance.
            sides = cells[:, :64].reshape(-1, 4, 16)
            sides = np.exp(sides - sides.max(axis=2, keepdims=True))
            distances = (sides / sides.sum(axis=2, keepdims=True)) @ np.arange(16)
            top_left = (grid + 0.5 - distances[:, :2]) * stride
            bottom_right = (grid + 0.5 + distances[:, 2:]) * stride
            points = cells[:, 65:].reshape(-1, 5, 3)[:, :, :2] * 2.0 + grid[:, None]
            rows.append(np.hstack([top_left, bottom_right, confidence[:, None],
                                   (points * stride).reshape(-1, 10)]))
        if not rows:
            return np.empty((0, 15))
        result = np.vstack(rows)
        result[:, :4] /= scale
        result[:, 5:] /= scale
        return result

    @staticmethod
    def _cut_by_tile(rows: np.ndarray, x: int, y: int, shape: tuple, margin: int = 8) -> np.ndarray:
        """True for boxes that touch an inner tile border: half a face. The next tile has the full face."""
        return (
            ((rows[:, 0] < margin) & (x > 0))
            | ((rows[:, 1] < margin) & (y > 0))
            | ((rows[:, 2] > YOLO_SIZE - margin) & (x + YOLO_SIZE < shape[1]))
            | ((rows[:, 3] > YOLO_SIZE - margin) & (y + YOLO_SIZE < shape[0]))
        )

    def detect(self, frame: np.ndarray, tiled: bool = True) -> list[Face]:
        """Find faces. With `tiled`, the frame is cut into 640x640 parts so small faces keep their pixels."""
        found = [self._run_yolo(frame)]  # the whole frame, for large faces
        if tiled and max(frame.shape[:2]) > YOLO_SIZE:
            for y in tile_starts(frame.shape[0]):
                for x in tile_starts(frame.shape[1]):
                    rows = self._run_yolo(frame[y : y + YOLO_SIZE, x : x + YOLO_SIZE])
                    rows = rows[~self._cut_by_tile(rows, x, y, frame.shape)]
                    rows[:, [0, 2]] += x
                    rows[:, [1, 3]] += y
                    rows[:, 5::2] += x
                    rows[:, 6::2] += y
                    found.append(rows)
        rows = np.vstack(found)
        if len(rows) == 0:
            return []
        # Non-maximum suppression: keep the most confident of the boxes that show the same face.
        xywh = np.hstack([rows[:, :2], rows[:, 2:4] - rows[:, :2]])
        keep = cv2.dnn.NMSBoxes(xywh.tolist(), rows[:, 4].tolist(), DETECT_THRESHOLD, NMS_THRESHOLD)
        faces = [Face(rows[i, :4], float(rows[i, 4]), rows[i, 5:].reshape(5, 2)) for i in np.ravel(keep)]
        return sorted(faces, key=lambda face: face.box[0])


def align_face(frame: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
    """Rotate, scale and move the face so the eyes, nose and mouth are at fixed places in 112x112."""
    matrix, _ = cv2.estimateAffinePartial2D(landmarks.astype(np.float32), TEMPLATE, method=cv2.LMEDS)
    if matrix is None:
        raise ValueError("The face could not be aligned.")
    return cv2.warpAffine(frame, matrix, (FACE_SIZE, FACE_SIZE))


def crop_face(frame: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Plain crop and resize, without alignment. Only used to compare with align_face."""
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = np.round(box).astype(int)
    crop = frame[max(y1, 0) : min(y2, height), max(x1, 0) : min(x2, width)]
    return cv2.resize(crop, (FACE_SIZE, FACE_SIZE))


class FaceEncoder:
    """SFace: turns a 112x112 face into 128 numbers. Similar faces get similar numbers."""

    def __init__(self):
        self.net = onnxruntime.InferenceSession(
            model_path("face_recognition_sface_2021dec.onnx"), providers=["CPUExecutionProvider"]
        )

    def encode(self, face: np.ndarray) -> np.ndarray:
        blob = cv2.dnn.blobFromImage(face, swapRB=True)
        vector = self.net.run(None, {self.net.get_inputs()[0].name: blob})[0][0]
        return vector / np.linalg.norm(vector)  # length 1: dot product = cosine similarity


class FaceRecognizer:
    """The full system: enroll people, then check every face in a frame."""

    def __init__(self):
        self.detector = FaceDetector()
        self.encoder = FaceEncoder()
        self.people: dict[str, np.ndarray] = {}

    def enroll(self, name: str, photo: np.ndarray) -> None:
        """Register a person from one clear photo. Only the face vector is kept, not the photo."""
        faces = self.detector.detect(photo)
        if not faces:
            raise ValueError(f"No face found in the photo of {name}.")
        largest = max(faces, key=lambda face: face.width)
        self.people[name] = self.encoder.encode(align_face(photo, largest.landmarks))

    def recognize(self, frame: np.ndarray, use_preprocess: bool = False, tiled: bool = True,
                  threshold: float = MATCH_THRESHOLD) -> list[Face]:
        """Detect every face and compare it with the enrolled people."""
        if use_preprocess:
            frame = preprocess(frame)
        faces = self.detector.detect(frame, tiled)
        for face in faces:
            if face.width < MIN_FACE_WIDTH:
                face.status = "too small"
                continue
            if not self.people:
                continue
            vector = self.encoder.encode(align_face(frame, face.landmarks))
            scores = {name: float(vector @ enrolled) for name, enrolled in self.people.items()}
            best = max(scores, key=scores.get)
            face.similarity = scores[best]
            if face.similarity >= threshold:
                face.name, face.status = best, "verified"
        return faces


def draw_faces(frame: np.ndarray, faces: list[Face]) -> np.ndarray:
    """Green = verified, red = unknown, gray = too small to decide."""
    result = frame.copy()
    for face in faces:
        x1, y1, x2, y2 = np.round(face.box).astype(int)
        if face.status == "verified":
            color, text = GREEN, f"{face.name} {face.similarity:.2f}"
        elif face.status == "unknown":
            color, text = RED, f"Unknown {face.similarity:.2f}"
        else:
            color, text = GRAY, f"{face.width:.0f} px"
        cv2.rectangle(result, (x1, y1), (x2, y2), color, 2)
        (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        top = y1 - text_h - 10 if y1 > text_h + 10 else y2
        cv2.rectangle(result, (x1 - 1, top), (x1 + text_w + 7, top + text_h + 10), color, -1)
        cv2.putText(result, text, (x1 + 3, top + text_h + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)
    return result


def face_width_pixels(distance_m: float, image_width: int = 1920, fov_deg: float = 84.0,
                      face_width_m: float = 0.16) -> float:
    """Expected face width in pixels at a distance (pinhole camera model)."""
    scene_width_m = 2 * distance_m * np.tan(np.radians(fov_deg / 2))
    return image_width * face_width_m / scene_width_m
