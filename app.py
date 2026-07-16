import sqlite3
import math
import re
from datetime import datetime

import bcrypt
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify

import face_auth
import liveness
import analytics

app = Flask(__name__)
app.secret_key = "dev-secret-key-change-this-in-production"  # replace before deployment

DB_PATH = "users.db"
COMMON_PASSWORDS_PATH = "common_passwords.txt"


# ---------------------------------------------------------------------------
# Database setup
# ---------------------------------------------------------------------------

def init_db():
    """Create the users and login_logs tables if they don't already exist."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS login_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            success INTEGER NOT NULL,
            timestamp TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# ---------------------------------------------------------------------------
# Password hashing (Week 1 core upgrade: bcrypt instead of plain hashing)
# ---------------------------------------------------------------------------

def hash_password(plain_password: str) -> str:
    """Hash a password with bcrypt (auto-generates a random salt)."""
    salt = bcrypt.gensalt(rounds=12)
    hashed = bcrypt.hashpw(plain_password.encode("utf-8"), salt)
    return hashed.decode("utf-8")


def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Check a plain password against its stored bcrypt hash."""
    return bcrypt.checkpw(plain_password.encode("utf-8"), hashed_password.encode("utf-8"))


# ---------------------------------------------------------------------------
# Password strength analysis (NumPy-based entropy calculation)
# ---------------------------------------------------------------------------

def load_common_passwords():
    try:
        with open(COMMON_PASSWORDS_PATH, "r") as f:
            return set(line.strip().lower() for line in f if line.strip())
    except FileNotFoundError:
        return set()


COMMON_PASSWORDS = load_common_passwords()


def calculate_entropy(password: str) -> float:
    """
    Estimate password entropy in bits: entropy = log2(pool_size ^ length)
    pool_size is the size of the character set the password draws from.
    Higher entropy = harder to brute-force.
    """
    pool_size = 0
    if re.search(r"[a-z]", password):
        pool_size += 26
    if re.search(r"[A-Z]", password):
        pool_size += 26
    if re.search(r"[0-9]", password):
        pool_size += 10
    if re.search(r"[^a-zA-Z0-9]", password):
        pool_size += 32  # approx count of common special characters

    if pool_size == 0 or len(password) == 0:
        return 0.0

    # entropy bits = length * log2(pool_size), computed with NumPy
    entropy = len(password) * np.log2(pool_size)
    return float(entropy)


def analyze_password_strength(password: str) -> dict:
    """
    Returns a dict with entropy score, a strength label, and a list of
    specific weaknesses found -- used both for live UI feedback and later
    for the Week 4 analytics dashboard (strength distribution chart).
    """
    issues = []

    if len(password) < 8:
        issues.append("Password is shorter than 8 characters")
    if password.lower() in COMMON_PASSWORDS:
        issues.append("Password appears in common/breached password list")
    if not re.search(r"[A-Z]", password):
        issues.append("No uppercase letters")
    if not re.search(r"[0-9]", password):
        issues.append("No digits")
    if not re.search(r"[^a-zA-Z0-9]", password):
        issues.append("No special characters")

    entropy = calculate_entropy(password)

    if password.lower() in COMMON_PASSWORDS:
        label = "Very Weak"
    elif entropy < 28:
        label = "Weak"
    elif entropy < 45:
        label = "Moderate"
    elif entropy < 60:
        label = "Strong"
    else:
        label = "Very Strong"

    return {
        "entropy": round(entropy, 2),
        "label": label,
        "issues": issues,
    }


# ---------------------------------------------------------------------------
# Login attempt logging (feeds the Week 4 pandas/matplotlib dashboard)
# ---------------------------------------------------------------------------

def log_login_attempt(username: str, success: bool):
    conn = get_db()
    conn.execute(
        "INSERT INTO login_logs (username, success, timestamp) VALUES (?, ?, ?)",
        (username, int(success), datetime.now().isoformat()),
    )
    conn.commit()
    conn.close()


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def home():
    if "username" in session:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/register", methods=["GET", "POST"])
def register():
    strength_result = None

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        strength_result = analyze_password_strength(password)

        if not username or not password:
            flash("Username and password are required.", "error")
        elif strength_result["label"] in ("Very Weak", "Weak"):
            flash("Password too weak. Please choose a stronger password.", "error")
        else:
            conn = get_db()
            existing = conn.execute(
                "SELECT id FROM users WHERE username = ?", (username,)
            ).fetchone()

            if existing:
                flash("Username already taken.", "error")
                conn.close()
            else:
                password_hash = hash_password(password)
                conn.execute(
                    "INSERT INTO users (username, password_hash, created_at) VALUES (?, ?, ?)",
                    (username, password_hash, datetime.now().isoformat()),
                )
                conn.commit()
                conn.close()
                session["setup_user"] = username
                flash("Account created! Now let's register your face for two-factor login.", "success")
                return redirect(url_for("face_setup"))

    return render_template("register.html", strength_result=strength_result)


@app.route("/check_strength", methods=["POST"])
def check_strength():
    """AJAX endpoint for live password strength feedback on the register page."""
    password = request.json.get("password", "")
    result = analyze_password_strength(password)
    return result


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        conn = get_db()
        user = conn.execute(
            "SELECT * FROM users WHERE username = ?", (username,)
        ).fetchone()
        conn.close()

        if user and verify_password(password, user["password_hash"]):
            # Password correct -- this is only Factor 1. Don't grant a full
            # session yet; require face verification (Factor 2) before login
            # completes. log_login_attempt() is called again after the face
            # step resolves, so the log reflects the FINAL outcome.
            if face_auth.sample_count(username) >= 5:
                session["pending_user"] = username
                return redirect(url_for("face_verify"))
            else:
                # user never completed face setup -- fall back to
                # password-only login (also logged as success)
                log_login_attempt(username, success=True)
                session["username"] = username
                flash("Login successful (face verification not set up for this account).", "success")
                return redirect(url_for("dashboard"))
        else:
            log_login_attempt(username, success=False)
            flash("Invalid username or password.", "error")

    return render_template("login.html")


@app.route("/face_setup")
def face_setup():
    """Shown right after registration -- captures face samples via the browser webcam."""
    username = session.get("setup_user")
    if not username:
        flash("Please register or log in first.", "error")
        return redirect(url_for("register"))

    return render_template(
        "face_setup.html",
        username=username,
        samples_required=face_auth.SAMPLES_REQUIRED,
        current_count=face_auth.sample_count(username),
    )


@app.route("/face_setup/capture", methods=["POST"])
def face_setup_capture():
    """AJAX endpoint: receives one webcam frame, tries to extract + save a face sample."""
    username = session.get("setup_user")
    if not username:
        return jsonify({"success": False, "message": "Session expired."}), 401

    data_url = request.json.get("image", "")
    image = face_auth.decode_base64_image(data_url)
    success, message = face_auth.save_face_sample(username, image)
    count = face_auth.sample_count(username)

    return jsonify({
        "success": success,
        "message": message,
        "count": count,
        "required": face_auth.SAMPLES_REQUIRED,
        "done": count >= face_auth.SAMPLES_REQUIRED,
    })


@app.route("/face_setup/finish", methods=["POST"])
def face_setup_finish():
    """Called once enough samples are collected -- (re)trains the LBPH model."""
    username = session.get("setup_user")
    if not username:
        return jsonify({"success": False, "message": "Session expired."}), 401

    success, message = face_auth.train_model()
    session.pop("setup_user", None)
    return jsonify({"success": success, "message": message})


@app.route("/face_verify")
def face_verify():
    """Shown as Factor 2 during login -- captures a live frame to match against the account."""
    username = session.get("pending_user")
    if not username:
        flash("Please log in with your password first.", "error")
        return redirect(url_for("login"))

    return render_template("face_verify.html", username=username)


@app.route("/face_verify/check", methods=["POST"])
def face_verify_check():
    """
    AJAX endpoint: receives a BURST of webcam frames (captured over ~3
    seconds by the frontend). First runs the Week 3 liveness/blink check
    across the burst; only if that passes does it run face matching
    (Week 2) on the best frame from the burst. This is what stops someone
    from holding up a photo of the account owner to log in.
    """
    username = session.get("pending_user")
    if not username:
        return jsonify({"success": False, "message": "Session expired."}), 401

    data_urls = request.json.get("images", [])
    if not data_urls:
        return jsonify({"success": False, "message": "No frames received."}), 400

    frames = [face_auth.decode_base64_image(url) for url in data_urls]

    is_live, live_message, best_index = liveness.check_liveness(frames)

    if not is_live:
        return jsonify({
            "success": False,
            "stage": "liveness",
            "message": live_message,
            "confidence": None,
        })

    best_frame = frames[best_index]
    is_match, confidence, match_message = face_auth.verify_face(username, best_frame)

    if is_match:
        log_login_attempt(username, success=True)
        session.pop("pending_user", None)
        session["username"] = username
        return jsonify({
            "success": True,
            "stage": "complete",
            "message": f"{live_message} {match_message}",
            "confidence": round(float(confidence), 2),
        })

    return jsonify({
        "success": False,
        "stage": "face_match",
        "message": match_message,
        "confidence": round(float(confidence), 2),
    })


@app.route("/face_verify/fail", methods=["POST"])
def face_verify_fail():
    """Called if the user gives up / too many failed attempts -- logs the failed login."""
    username = session.get("pending_user")
    if username:
        log_login_attempt(username, success=False)
        session.pop("pending_user", None)
    flash("Face verification failed. Please try logging in again.", "error")
    return jsonify({"success": True})


@app.route("/dashboard")
def dashboard():
    if "username" not in session:
        return redirect(url_for("login"))

    conn = get_db()
    recent_logs = conn.execute(
        "SELECT * FROM login_logs WHERE username = ? ORDER BY timestamp DESC LIMIT 10",
        (session["username"],),
    ).fetchall()
    conn.close()

    return render_template("dashboard.html", username=session["username"], logs=recent_logs)


@app.route("/analytics")
def analytics_page():
    """Week 4 - security analytics dashboard (pandas + matplotlib)."""
    if "username" not in session:
        return redirect(url_for("login"))

    data = analytics.generate_dashboard_data()
    return render_template("analytics.html", data=data)


@app.route("/logout")
def logout():
    session.pop("username", None)
    flash("You have been logged out.", "success")
    return redirect(url_for("login"))


if __name__ == "__main__":
    init_db()
    app.run(debug=True, port=5000)