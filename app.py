"""Streamlit interface: enroll people, upload a drone photo or video and see who is verified."""

import tempfile
from pathlib import Path

import cv2
import streamlit as st

from face_pipeline import MATCH_THRESHOLD, FaceRecognizer, draw_faces, load_image

SAMPLES = Path(__file__).parent / "samples"


@st.cache_resource(show_spinner="Loading the models (they are downloaded the first time) ...")
def load_system():
    return FaceRecognizer()


def to_rgb(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # OpenCV uses BGR, Streamlit uses RGB


def summary(faces):
    count = lambda status: sum(face.status == status for face in faces)
    return (f"{len(faces)} face(s): {count('verified')} verified, {count('unknown')} unknown, "
            f"{count('too small')} too small to decide.")


st.set_page_config(page_title="Face Recognition from Drone Imagery", layout="wide")
st.title("Face Recognition from Drone Imagery")
st.write("Green = verified, red = unknown, gray = face too small to decide.")
system = load_system()

with st.sidebar:
    st.header("1. Enrolled people")
    use_samples = st.checkbox("Use the sample people", value=True)
    uploads = st.file_uploader("Add photos (file name = person's name)", type=["png", "jpg", "jpeg"],
                               accept_multiple_files=True)
    st.header("2. Settings")
    threshold = st.slider("Match threshold", 0.20, 0.80, MATCH_THRESHOLD, 0.01)
    tiled = st.checkbox("Search in tiles (finds small faces, slower)", value=True)
    use_preprocess = st.checkbox("CLAHE + bilateral filter", value=False)

photos = [(path.stem, path.read_bytes()) for path in sorted((SAMPLES / "enrolled").glob("*.png"))] if use_samples else []
photos += [(Path(file.name).stem, file.getvalue()) for file in uploads]
system.people = {}
for name, data in photos:
    try:
        photo = load_image(data)
        system.enroll(name, photo)
        st.sidebar.image(to_rgb(photo), caption=name, width=90)
    except ValueError as error:
        st.sidebar.error(f"{name}: {error}")

source = st.file_uploader("Drone photo or video (empty = sample frame)", type=["png", "jpg", "jpeg", "mp4", "mov", "avi"])
options = {"use_preprocess": use_preprocess, "tiled": tiled, "threshold": threshold}

if source is None or not source.name.lower().endswith((".mp4", ".mov", ".avi")):
    try:
        frame = load_image(source.getvalue() if source else (SAMPLES / "drone_frame.jpg").read_bytes())
    except ValueError as error:
        st.error(str(error))
        st.stop()
    faces = system.recognize(frame, **options)
    st.success(summary(faces))
    st.image(to_rgb(draw_faces(frame, faces)), width="stretch")
    st.dataframe([{"result": face.status, "person": face.name or "-", "similarity": round(face.similarity, 2),
                   "face width (px)": round(face.width), "YOLO confidence": round(face.confidence, 2)}
                  for face in faces], width="stretch")
else:
    with tempfile.NamedTemporaryFile(suffix=Path(source.name).suffix, delete=False) as file:
        file.write(source.getvalue())
    video = cv2.VideoCapture(file.name)
    step = max(1, round((video.get(cv2.CAP_PROP_FPS) or 25) / 2))  # two frames per second are enough to follow
    message, picture = st.empty(), st.empty()
    number = 0
    while video.grab():
        if number % step == 0:
            frame = video.retrieve()[1]
            faces = system.recognize(frame, **options)
            message.success(f"Frame {number}. {summary(faces)}")
            picture.image(to_rgb(draw_faces(frame, faces)), width="stretch")
        number += 1
    video.release()
    Path(file.name).unlink()
    if number == 0:
        st.error("The file could not be read as a video.")
