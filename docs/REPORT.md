# Face Recognition from Drone Imagery: Project Report

Emir Üner · Image Processing course project

## 1. Aim

The system finds faces in a drone frame and decides whether each one belongs to a registered person. The main
difficulty is distance. A camera with an 84° horizontal view sees 18 m of the scene at a distance of 10 m, so in a
1920-pixel frame a 16 cm wide face covers only 17 pixels.

## 2. Method

1. **Capture.** OpenCV reads a photo, a video or a live stream.
2. **Preprocess (optional).** CLAHE is applied to the lightness channel in LAB color space, followed by a bilateral
   filter. Colors stay unchanged because the networks expect color images.
3. **Detect.** YOLOv8n-face returns a box, a confidence and five landmarks per face. Its input is 640×640, so larger
   frames are also searched in overlapping tiles. Boxes cut by a tile border are discarded because the next tile
   contains the full face. Non-maximum suppression removes duplicates.
4. **Align.** A similarity transform (rotation, scale, shift) moves the five landmarks to fixed positions in a
   112×112 image.
5. **Extract.** SFace converts the aligned face into a vector of 128 numbers, which is scaled to length 1.
6. **Decide.** The vector is compared with each registered person by cosine similarity. The best match is accepted at
   0.45 or more. Faces narrower than 20 pixels are not given a name.

![Detection](images/step3_detect.jpg)

## 3. Experiments

**Data.** AT&T Database of Faces: 40 people, 10 photos each. One photo per person is used for registration, the other
nine for testing. Twenty people are registered and twenty are strangers; then the groups swap. Photos are shrunk to
simulate distance. The full output is in [evaluation.txt](evaluation.txt).

| Face width | Distance | Detected | Identified | Strangers accepted |
|---|---|---|---|---|
| 60 px | 2.8 m | 100% | 99.7% | 1.1% |
| 30 px | 5.7 m | 100% | 98.1% | 0.0% |
| 25 px | 6.8 m | 99.2% | 96.4% | 0.0% |
| 20 px | 8.5 m | 91.9% | 86.7% | 0.3% |
| 17 px | 10.0 m | 82.8% | 73.6% | 0.0% |
| 14 px | 12.2 m | 56.9% | 37.8% | 0.0% |

**Tiles.** In the 1920×1080 demo frame, the whole-frame search found 5 of 7 faces and the tiled search 7 of 7. The time
rose from about 0.2 s to 0.75 s per frame on a 2-core CPU.

**Alignment (60 px).** With a plain crop, 92.2% were identified and 19.7% of strangers were accepted. With alignment
the values were 99.7% and 1.1%.

**Threshold (60 px).**

| Threshold | Identified | Strangers accepted |
|---|---|---|
| 0.363 (OpenCV recommendation) | 100% | 12.5% |
| 0.40 | 100% | 5.6% |
| **0.45 (used)** | **99.7%** | **1.1%** |
| 0.55 | 97.8% | 0.0% |

**Preprocessing (25 px).** It raised detection slightly but lowered identification: from 96.4% to 93.1% in normal light
and from 72.5% to 51.7% in simulated darkness. A likely reason is that the filter removes fine detail that small
faces need. It is therefore off by default.

## 4. Limitations

- Distance and darkness were simulated. Motion blur, steep view angles and video compression were not tested.
- The threshold was chosen and measured on the same database, so new data may give different values.
- In the demo frame, the registered photo and the face in the scene come from the same image. The demo shows how the
  system works; the accuracy figures come only from the AT&T data.
- There is no liveness check: a printed photo could be accepted.
- With tiles, a CPU is too slow for smooth live video.

## 5. Conclusion

With one photo per person, the system identified over 96% of registered people correctly down to 25-pixel faces, about
7 m with the assumed camera. Alignment and the choice of threshold mattered more than image filtering. Next steps are
tests on real drone video with consent, tracking over several frames, and GPU processing.
