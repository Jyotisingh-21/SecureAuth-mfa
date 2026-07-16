import os
import sqlite3

import matplotlib
matplotlib.use("Agg")  # headless rendering -- no GUI backend needed on a server
import matplotlib.pyplot as plt
import pandas as pd

DB_PATH = "users.db"
CHARTS_DIR = os.path.join("static", "charts")

# --- theme colours, matched to the app's dark UI ---
COLOR_SUCCESS = "#4dd68a"
COLOR_FAIL = "#e5484d"
COLOR_ACCENT = "#4dd6c7"
COLOR_TEXT = "#d7dee6"
COLOR_BG = "#131a24"


def _style_axes(ax):
    ax.set_facecolor(COLOR_BG)
    ax.figure.set_facecolor(COLOR_BG)
    ax.tick_params(colors=COLOR_TEXT, labelsize=9)
    ax.xaxis.label.set_color(COLOR_TEXT)
    ax.yaxis.label.set_color(COLOR_TEXT)
    ax.title.set_color(COLOR_TEXT)
    for spine in ax.spines.values():
        spine.set_color("#2a3644")


def generate_dashboard_data():
    """
    Reads login_logs, computes summary stats, and writes three chart
    PNGs to static/charts/. Returns a dict of stats for the template,
    or None if there's no login data yet.
    """
    if not os.path.exists(DB_PATH):
        return None

    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query("SELECT * FROM login_logs", conn)
    conn.close()

    if df.empty:
        return None

    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["date"] = df["timestamp"].dt.date
    df["result"] = df["success"].map({1: "Success", 0: "Failed"})

    os.makedirs(CHARTS_DIR, exist_ok=True)

    total = len(df)
    success_count = int(df["success"].sum())
    fail_count = total - success_count
    success_rate = round(success_count / total * 100, 1) if total else 0.0

    # ---- Chart 1: success vs failed attempts ----
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    ax.bar(["Success", "Failed"], [success_count, fail_count],
           color=[COLOR_SUCCESS, COLOR_FAIL])
    ax.set_title("Login Attempts: Success vs Failed")
    ax.set_ylabel("Count")
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "success_fail.png"), dpi=130, facecolor=COLOR_BG)
    plt.close(fig)

    # ---- Chart 2: attempts per day ----
    daily = df.groupby("date").size()
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(daily.index.astype(str), daily.values, color=COLOR_ACCENT)
    ax.set_title("Login Attempts per Day")
    ax.set_xlabel("Date")
    ax.set_ylabel("Attempts")
    plt.setp(ax.get_xticklabels(), rotation=40, ha="right")
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "attempts_per_day.png"), dpi=130, facecolor=COLOR_BG)
    plt.close(fig)

    # ---- Chart 3: success rate by user ----
    per_user = df.groupby("username")["success"].agg(["count", "sum"]).reset_index()
    per_user["fail"] = per_user["count"] - per_user["sum"]
    per_user["success_rate"] = round(per_user["sum"] / per_user["count"] * 100, 1)
    per_user = per_user.rename(columns={"count": "total_attempts", "sum": "success_count"})

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(per_user["username"], per_user["success_rate"], color=COLOR_ACCENT)
    ax.set_title("Success Rate by User")
    ax.set_ylabel("Success Rate (%)")
    ax.set_ylim(0, 100)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    _style_axes(ax)
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "success_rate_by_user.png"), dpi=130, facecolor=COLOR_BG)
    plt.close(fig)

    # ---- Simple anomaly flag: users with 3+ failed attempts in the data ----
    # (In a production system this would use a rolling time window; here we
    #  keep it simple and explainable for the report's "Performance Test" section.)
    flagged_users = per_user[per_user["fail"] >= 3]["username"].tolist()

    return {
        "total_attempts": total,
        "success_count": success_count,
        "fail_count": fail_count,
        "success_rate": success_rate,
        "per_user": per_user.to_dict("records"),
        "flagged_users": flagged_users,
        "charts": {
            "success_fail": "charts/success_fail.png",
            "attempts_per_day": "charts/attempts_per_day.png",
            "success_rate_by_user": "charts/success_rate_by_user.png",
        },
    }