"""Measure the pipeline on the AT&T (ORL) Database of Faces: 40 people, 10 photos each.

Usage: python evaluate.py path/to/att_faces      (folder with s1 ... s40)

20 people are enrolled with ONE photo each and the other 20 are strangers; then the groups swap.
Each remaining photo is shrunk to a given face width, which imitates a camera that is further away.
"""

import sys
from pathlib import Path

import cv2
import numpy as np

from face_pipeline import (MATCH_THRESHOLD, FaceRecognizer, align_face, crop_face, face_width_pixels, preprocess)

WIDTHS = [60, 40, 30, 25, 20, 17, 14, 11]


def place(photo, scale):
    """Shrink a photo and put it in the middle of an empty 640x640 frame."""
    small = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    frame = np.full((640, 640, 3), 114, np.uint8)
    y, x = (640 - small.shape[0]) // 2, (640 - small.shape[1]) // 2
    frame[y : y + small.shape[0], x : x + small.shape[1]] = small
    return frame


def darken(frame, rng):
    """Imitate a badly lit frame: a quarter of the light plus sensor noise."""
    return np.clip(frame * 0.25 + rng.normal(0, 4, frame.shape), 0, 255).astype(np.uint8)


def vector_of(system, frame, aligned=True):
    faces = system.detector.detect(frame)
    if not faces:
        return None
    face = max(faces, key=lambda f: f.confidence)
    crop = align_face(frame, face.landmarks) if aligned else crop_face(frame, face.box)
    return system.encoder.encode(crop)


def score(enrolled, probes, threshold=MATCH_THRESHOLD):
    """Return (detected %, enrolled people identified correctly %, strangers wrongly accepted %)."""
    people = sorted(enrolled)
    groups = [people[:20], people[20:]]
    detected = np.mean([v is not None for _, v in probes])
    correct, accepted = [], []
    for group in groups:
        gallery = np.array([enrolled[p] for p in group])
        for person, vector in probes:
            similarity = gallery @ vector if vector is not None else np.zeros(len(group))
            best = int(similarity.argmax())
            match = similarity[best] >= threshold
            if person in group:
                correct.append(match and group[best] == person)
            else:
                accepted.append(match)
    return 100 * detected, 100 * np.mean(correct), 100 * np.mean(accepted)


def main():
    root = Path(sys.argv[1])
    system = FaceRecognizer()
    photos = {(s, n): cv2.imread(str(root / f"s{s}" / f"{n}.pgm")) for s in range(1, 41) for n in range(1, 11)}
    native = {}
    for key, photo in photos.items():
        faces = system.detector.detect(place(photo, 1.0))
        if faces:
            native[key] = max(faces, key=lambda f: f.confidence).width
    print(f"{len(native)}/400 faces detected at full size, median width {np.median(list(native.values())):.0f} px")
    probe_keys = [k for k in photos if k[1] > 1]
    typical = np.median(list(native.values()))

    def run(width, aligned=True, change=None):
        enrolled = {s: vector_of(system, place(photos[s, 1], 1.0), aligned) for s in range(1, 41)}
        probes = []
        for key in probe_keys:
            frame = place(photos[key], width / native.get(key, typical))
            frame = change(frame) if change else frame
            probes.append((key[0], vector_of(system, frame, aligned)))
        return enrolled, probes

    print("\nface px  distance   detected  identified  strangers accepted")
    for width in WIDTHS:
        result = run(width)
        distance = face_width_pixels(1.0) / width
        print(f"{width:5d}    {distance:4.1f} m   {'%7.1f%%  %8.1f%%  %8.1f%%' % score(*result)}")
        if width == 60:
            full = result

    print("\nAlignment, 60 px faces")
    print("  aligned      detected %.1f%%  identified %.1f%%  strangers accepted %.1f%%" % score(*full))
    print("  plain crop   detected %.1f%%  identified %.1f%%  strangers accepted %.1f%%" % score(*run(60, aligned=False)))

    print("\nThreshold, 60 px faces")
    for threshold in (0.25, 0.30, 0.363, 0.40, 0.45, 0.50, 0.55):
        print("  %.3f        detected %.1f%%  identified %.1f%%  strangers accepted %.1f%%"
              % (threshold, *score(*full, threshold)))

    print("\nPreprocessing (CLAHE + bilateral filter)")
    for width in (60, 25):
        for light in ("normal", "dark"):
            for cleaned in (False, True):
                rng = np.random.default_rng(0)

                def change(frame):
                    frame = darken(frame, rng) if light == "dark" else frame
                    return preprocess(frame) if cleaned else frame

                if width == 60 and light == "normal" and not cleaned:
                    result = full
                else:
                    result = run(width, change=change)
                print("  %d px, %-6s preprocess=%-5s detected %.1f%%  identified %.1f%%  strangers accepted %.1f%%"
                      % (width, light, cleaned, *score(*result)))


if __name__ == "__main__":
    main()
