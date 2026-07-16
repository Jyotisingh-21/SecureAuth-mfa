import os
import base64
import json

import cv2
import numpy as np

FACE_DATA_DIR = "face_data"
MODEL_PATH = "face_model.yml"
LABELS_PATH = "face_labels.json"
FACE_SIZE = (200, 200)          # all face crops are normalized to this size
SAMPLES_REQUIRED = 20           # number of face images collected per user
CONFIDENCE_THRESHOLD = 65.0     # LBPH distance: LOWER = more confident match.
                                 # Above this threshold, we reject the match.

import os

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_LOCAL_CASCADE_DIR = os.path.join(_THIS_DIR, "cascades")


def _load_cascade(filename: str) -> cv2.CascadeClassifier:
    local_path = os.path.join(_LOCAL_CASCADE_DIR, filename)
    if os.path.exists(local_path):
        cascade = cv2.CascadeClassifier(local_path)
        if not cascade.empty():
            return cascade

    # fall back to cv2's own bundled copy, if it happens to work
    fallback_path = cv2.data.haarcascades + filename
    cascade = cv2.CascadeClassifier(fallback_path)
    if not cascade.empty():
        return cascade

    raise RuntimeError(
        f"\n\nCould not load Haar Cascade '{filename}' from either:\n"
        f"  {local_path}\n  {fallback_path}\n\n"
        f"Make sure the cascades/ folder (shipped with this project) sits "
        f"directly next to face_auth.py, and that {filename} inside it is "
        f"not empty/corrupted.\n"
    )


_cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
_face_cascade = _load_cascade("haarcascade_frontalface_default.xml")


def _user_dir(username: str) -> str:
    path = os.path.join(FACE_DATA_DIR, username)
    os.makedirs(path, exist_ok=True)
    return path


def decode_base64_image(data_url: str) -> np.ndarray:
    """
    Convert a base64 data URL (from the browser's <canvas>.toDataURL())
    into an OpenCV BGR image array.
    """
    header, encoded = data_url.split(",", 1)
    img_bytes = base64.b64decode(encoded)
    np_arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    return img


def detect_face(image: np.ndarray):
    """
    Detect the largest face in a BGR image.
    Returns a normalized, grayscale, cropped face image, or None if no
    face is found.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)  # improves consistency across lighting conditions

    faces = _face_cascade.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80)
    )

    if len(faces) == 0:
        return None

    # if multiple faces are detected, use the largest one (closest to camera)
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    face_crop = gray[y:y + h, x:x + w]
    face_crop = cv2.resize(face_crop, FACE_SIZE)
    return face_crop


def save_face_sample(username: str, image: np.ndarray) -> tuple[bool, str]:
    """
    Detect a face in the given image and save it as the next numbered
    training sample for this user.
    Returns (success, message).
    """
    face = detect_face(image)
    if face is None:
        return False, "No face detected. Make sure your face is clearly visible."

    user_dir = _user_dir(username)
    existing = [f for f in os.listdir(user_dir) if f.endswith(".jpg")]
    sample_index = len(existing) + 1

    if sample_index > SAMPLES_REQUIRED:
        return True, "Already have enough samples."

    filepath = os.path.join(user_dir, f"{sample_index}.jpg")
    cv2.imwrite(filepath, face)

    return True, f"Captured sample {sample_index}/{SAMPLES_REQUIRED}"


def sample_count(username: str) -> int:
    user_dir = _user_dir(username)
    return len([f for f in os.listdir(user_dir) if f.endswith(".jpg")])


def train_model() -> tuple[bool, str]:
    """
    Trains the LBPH recognizer on ALL users' collected face samples.
    Must be re-run whenever a new user registers their face, since LBPH
    needs to be retrained on the full label set (this is a known
    limitation of LBPH vs. embedding-based approaches - noted in the
    report's Future Work section as an area for improvement).
    """
    if not os.path.isdir(FACE_DATA_DIR):
        return False, "No face data found."

    usernames = sorted([
        d for d in os.listdir(FACE_DATA_DIR)
        if os.path.isdir(os.path.join(FACE_DATA_DIR, d))
    ])

    faces, labels = [], []
    label_map = {}

    for label_id, username in enumerate(usernames):
        user_dir = os.path.join(FACE_DATA_DIR, username)
        image_files = [f for f in os.listdir(user_dir) if f.endswith(".jpg")]

        if len(image_files) < 5:
            continue  # not enough samples yet to include this user

        label_map[label_id] = username
        for filename in image_files:
            img = cv2.imread(os.path.join(user_dir, filename), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                faces.append(img)
                labels.append(label_id)

    if len(faces) == 0:
        return False, "No users have enough face samples yet."

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels))
    recognizer.save(MODEL_PATH)

    with open(LABELS_PATH, "w") as f:
        json.dump(label_map, f)

    return True, f"Model trained on {len(label_map)} user(s), {len(faces)} samples."


def verify_face(username: str, image: np.ndarray) -> tuple[bool, float, str]:
    """
    Checks whether the face in `image` matches the trained model's
    entry for `username`.
    Returns (is_match, confidence, message).
    Note: LBPH confidence is a DISTANCE score -- lower means more similar.
    """
    if not os.path.exists(MODEL_PATH) or not os.path.exists(LABELS_PATH):
        return False, 999.0, "Face model not trained yet."

    face = detect_face(image)
    if face is None:
        return False, 999.0, "No face detected."

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_PATH)

    with open(LABELS_PATH, "r") as f:
        label_map = json.load(f)  # {"0": "alice", "1": "bob", ...}

    predicted_label, confidence = recognizer.predict(face)
    predicted_username = label_map.get(str(predicted_label))

    if predicted_username != username:
        return False, confidence, "Face does not match the account on file."

    if confidence > CONFIDENCE_THRESHOLD:
        return False, confidence, "Face match confidence too low."

    return True, confidence, "Face verified successfully."