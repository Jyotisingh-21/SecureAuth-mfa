# SecureAuth — AI-Powered Multi-Factor Authentication System

An internship project (upSkill Campus / UniConverge Technologies) that combines
password security, face recognition, liveness detection, and login analytics
into a single Flask web application.

## Features

- **Password security** — bcrypt hashing (salted, adaptive cost) + a NumPy-based
  entropy scoring system for password strength, with live feedback during registration.
- **Face recognition (2nd factor)** — OpenCV Haar Cascade for face detection +
  LBPH (Local Binary Patterns Histogram) for recognition. Users register their
  face after signup and must pass a face scan on every login.
- **Liveness detection** — a short webcam burst checks for a genuine blink
  (eyes open → closed → open) before accepting a face match, so a static photo
  held up to the camera can't spoof the login.
- **Security analytics dashboard** — pandas reads the login history and
  matplotlib renders charts (success/fail breakdown, attempts per day,
  per-user success rate), with simple anomaly flagging for repeated failures.

## Tech Stack

Python, Flask, OpenCV (opencv-contrib-python), NumPy, pandas, matplotlib, bcrypt, SQLite

## Project Structure

```
├── app.py                 # Flask routes & app logic
├── face_auth.py            # Face detection / LBPH training & recognition
├── liveness.py              # Blink-based liveness detection
├── analytics.py             # pandas/matplotlib analytics dashboard
├── cascades/                # Bundled Haar Cascade XML files
├── templates/                # Jinja2 HTML templates
├── static/                   # CSS + JS
├── common_passwords.txt      # Weak-password wordlist
└── requirements.txt
```

## Setup & Run

```bash
git clone <your-repo-url>
cd <repo-folder>
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000` in your browser and allow webcam access.

## How It Works

1. **Register** → password is hashed and strength-checked → redirected to face setup
2. **Face Setup** → ~20 webcam samples captured and used to train an LBPH model
3. **Login** → password verified first (factor 1)
4. **Face Verify** → 3-second webcam burst checks for a blink (liveness) and
   matches the face against the trained model (factor 2)
5. **Dashboard** → shows recent login history
6. **Analytics** → aggregate login statistics and charts

## Limitations & Future Work

- LBPH requires retraining on the full dataset whenever a new user registers
  their face (unlike embedding-based approaches such as FaceNet).
- Liveness detection uses classical eye-cascade blink detection rather than
  landmark-based Eye Aspect Ratio (EAR) or deep-learning anti-spoofing, so it
  is not robust against video-replay attacks.
- Planned improvements: EAR-based liveness, deep-learning face embeddings,
  rolling time-window anomaly detection for brute-force alerts.

## Author

Built as part of an upSkill Campus / UniConverge Technologies internship project.