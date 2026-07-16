import cv2
import numpy as np

import face_auth  # reuse the same robust cascade-loading logic

MIN_VALID_FRAMES = 5       # need at least this many frames where a face was found
EYE_MIN_NEIGHBORS = 8      # stricter than default to reduce false "eyes detected" noise

_eye_cascade = face_auth._load_cascade("haarcascade_eye.xml")
_face_cascade = face_auth._face_cascade  # reuse the already-loaded, verified face cascade


def _face_bbox(gray: np.ndarray):
    faces = _face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
    if len(faces) == 0:
        return None
    return max(faces, key=lambda f: f[2] * f[3])


def _eyes_detected_in_bbox(gray: np.ndarray, bbox) -> bool:
    x, y, w, h = bbox
    # eyes are in the upper ~60% of the face box -- restricting the search
    # region cuts down false positives from mouth/nose textures
    face_region = gray[y:y + int(h * 0.6), x:x + w]
    eyes = _eye_cascade.detectMultiScale(
        face_region, scaleFactor=1.1, minNeighbors=EYE_MIN_NEIGHBORS, minSize=(20, 20)
    )
    return len(eyes) >= 2


def analyze_frame(image: np.ndarray):
    """
    Returns (has_face: bool, eyes_open: bool | None, bbox | None) for one frame.
    eyes_open is None if no face was found in the frame.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    bbox = _face_bbox(gray)
    if bbox is None:
        return False, None, None

    eyes_open = _eyes_detected_in_bbox(gray, bbox)
    return True, eyes_open, bbox


def check_liveness(frames: list) -> tuple[bool, str, int]:
    """
    Runs the blink check across a burst of frames.
    Returns (is_live, message, best_frame_index) where best_frame_index
    points to a good frame (face found, eyes open) to use for the actual
    face-match step in face_auth.verify_face().
    """
    eye_states = []       # True=open, False=closed, per frame (skips frames with no face)
    frame_has_face = []
    best_frame_index = None

    for i, frame in enumerate(frames):
        has_face, eyes_open, bbox = analyze_frame(frame)
        frame_has_face.append(has_face)

        if has_face:
            eye_states.append(eyes_open)
            if eyes_open and best_frame_index is None:
                best_frame_index = i
        else:
            eye_states.append(None)

    valid_states = [s for s in eye_states if s is not None]

    if len(valid_states) < MIN_VALID_FRAMES:
        return False, "Could not detect your face clearly enough during the scan. Try again with better lighting.", -1

    saw_open = any(s is True for s in valid_states)
    saw_closed = any(s is False for s in valid_states)

    if saw_open and saw_closed:
        # blink transition detected somewhere in the sequence
        if best_frame_index is None:
            best_frame_index = next(i for i, s in enumerate(eye_states) if s is True)
        return True, "Liveness confirmed (blink detected).", best_frame_index

    if saw_open and not saw_closed:
        return False, "No blink detected -- eyes stayed open the whole time. Please blink naturally and try again.", -1

    return False, "Could not confirm liveness. Please try again with your eyes clearly visible.", -1