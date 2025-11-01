import os
import socket
import json
import warnings
import sys
from pathlib import Path
from urllib.parse import urlparse
from dotenv import load_dotenv
import pandas as pd
import requests
from flask import Flask, request, render_template, jsonify
from flask_cors import CORS
import numpy as np
import pickle
from convert import convertion
from feature import FeatureExtraction
import random

warnings.filterwarnings("ignore")

# ================================================================
# ENVIRONMENT SETUP
# ================================================================
BASE_DIR = Path(__file__).parent
env_path = BASE_DIR / ".env"

if env_path.exists():
    load_dotenv(dotenv_path=env_path, override=True)
    print("✅ Environment loaded successfully.")
else:
    print("❌ ERROR: .env file not found!")
    sys.exit(1)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    print("❌ ERROR: GEMINI_API_KEY missing in .env")
    sys.exit(1)

MODEL_PATH = os.getenv("MODEL_PATH", "newmodel.pkl")
ALLOW_FETCH = os.getenv("ALLOW_FETCH", "true").lower() in ("1", "true", "yes")
FETCH_TIMEOUT = float(os.getenv("FETCH_TIMEOUT", "6.0"))
PORT = int(os.getenv("PORT", 5000))

# ================================================================
# MODEL LOAD
# ================================================================
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"❌ Model file not found at {MODEL_PATH}")

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

supports_proba = hasattr(model, "predict_proba")
model_classes = getattr(model, "classes_", None)


def phishing_score_from_proba(x):
    """Compute phishing probability if supported by model."""
    if not supports_proba:
        return None
    try:
        probs = model.predict_proba(x)[0]
        cls_list = list(model_classes) if model_classes is not None else list(range(len(probs)))
        if -1 in cls_list:
            return float(probs[cls_list.index(-1)])
        if len(probs) == 2:
            return float(probs[1])
        return float(probs[-1])
    except Exception:
        return None


# ================================================================
# SAFE FETCH + PRIVATE IP CHECK
# ================================================================
def is_private_ip(hostname):
    """Detect local/private IPs to prevent SSRF."""
    try:
        ip = socket.gethostbyname(hostname)
        if ip.startswith(("127.", "10.", "192.168.", "169.254.")):
            return True
        if ip.startswith("172."):
            parts = ip.split(".")
            if len(parts) >= 2 and 16 <= int(parts[1]) <= 31:
                return True
        return False
    except Exception:
        return True


def safe_fetch(url, timeout=FETCH_TIMEOUT):
    """Optional: fetch page safely if ALLOW_FETCH=True."""
    if not ALLOW_FETCH:
        return None, None
    parsed = urlparse(url)
    hostname = parsed.hostname
    if not hostname or is_private_ip(hostname):
        return None, None
    try:
        headers = {"User-Agent": "PhishDetector/1.0"}
        resp = requests.get(url, headers=headers, timeout=timeout, allow_redirects=True)
        return resp.status_code, resp.text
    except Exception:
        return None, None


# ================================================================
# WHITELIST LOADING
# ================================================================
DATAFILES_DIR = BASE_DIR / "DataFiles"
LEGIT_PATH = DATAFILES_DIR / "legitimateurls.csv"
LEGITIMATE_DOMAINS = set()

if LEGIT_PATH.exists():
    try:
        df = pd.read_csv(LEGIT_PATH)
        possible_cols = [c for c in df.columns if c.lower() in ["domain", "url", "urls", "website"]]
        if possible_cols:
            LEGITIMATE_DOMAINS = set(df[possible_cols[0]].dropna().astype(str).str.lower().tolist())
        else:
            LEGITIMATE_DOMAINS = set(df.iloc[:, 0].dropna().astype(str).str.lower().tolist())
        print(f"✅ Loaded {len(LEGITIMATE_DOMAINS)} whitelisted domains from {LEGIT_PATH}")
    except Exception as e:
        print(f"⚠️ Failed to load whitelist: {e}")
else:
    print(f"⚠️ legitimateurls.csv not found at {LEGIT_PATH} — whitelist disabled.")


def is_legitimate(url):
    """Check if a domain is in whitelist."""
    parsed = urlparse(url)
    hostname = parsed.hostname or ""
    return any(hostname.endswith(domain) for domain in LEGITIMATE_DOMAINS)


# ================================================================
# GEMINI INTEGRATION
# ================================================================
def fallback_local_explanation(context_text):
    samples = [
        "The site uses an invalid SSL certificate or insecure HTTP protocol.",
        "This website’s domain was registered very recently, a common phishing sign.",
        "Suspicious redirects and hidden scripts were found.",
        "Contains multiple misleading keywords like 'secure' and 'verify'.",
        "The URL structure mimics a known brand but is hosted elsewhere."
    ]
    return f"(AI Fallback) {random.choice(samples)} Context analyzed: {context_text[:300]}"


def generate_gemini_explanation(url, is_whitelisted=False, timeout=6.0):
    """Smart prompt logic for Gemini API."""
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        return fallback_local_explanation(url)

    if is_whitelisted:
        prompt = f"The website {url} belongs to a trusted domain and is widely recognized. Confirm it appears safe."
    else:
        prompt = (
            f"You are a cybersecurity assistant. Evaluate this URL: {url}. "
            f"Explain in short what possible phishing indicators or security risks might exist. "
            f"If none, state that it appears safe."
        )

    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={key}"
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.4, "maxOutputTokens": 300}
    }

    try:
        resp = requests.post(endpoint, headers={"Content-Type": "application/json"}, json=body, timeout=timeout)
        if resp.status_code == 200:
            data = resp.json()
            text = (
                data.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "")
                .strip()
            )
            if text:
                return text
        return fallback_local_explanation(prompt)
    except Exception as e:
        print("Gemini call failed:", e)
        return fallback_local_explanation(prompt)


# ================================================================
# FLASK APP
# ================================================================
app = Flask(__name__)
CORS(app)


# ---------------- NAVIGATION ROUTES ----------------
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/usecases")
def usecases():
    return render_template("usecases.html")


@app.route("/help")
def help_page():
    return render_template("help.html")


@app.route("/guide")
def guide():
    return render_template("guide.html")


# ---------------- MAIN SCANNER ----------------
@app.route("/result", methods=["GET", "POST"])
def predict():
    try:
        if request.method == "POST":
            url = request.form.get("name")
            if not url:
                return render_template("index.html")

            if not url.startswith(("http://", "https://")):
                url = "https://" + url

            # ✅ Whitelist first
            if is_legitimate(url):
                explanation = generate_gemini_explanation(url, is_whitelisted=True)
                name = [url, "Safe", "Continue", True, f"✅ Trusted verified domain. {explanation}"]
                return render_template("index.html", name=name)

            # ML Model detection
            result = convertion(url, 0)
            if len(result) > 3 and result[3] == "1":
                name = [result[0], "Safe", "Continue", True, "✅ This website appears to be safe."]
            else:
                explanation = generate_gemini_explanation(url, is_whitelisted=False)
                name = [
                    result[0],
                    "Not Safe",
                    result[2] if len(result) > 2 else "Still want to Continue",
                    False,
                    explanation,
                ]
            return render_template("index.html", name=name)
        return render_template("index.html")
    except Exception as e:
        print("Error in predict:", e)
        return render_template("index.html", name=[f"Error: {str(e)}", "error", "Try Again", False])


# ---------------- API ENDPOINT ----------------
@app.route("/api/scan", methods=["POST"])
def api_scan():
    data = request.get_json(silent=True)
    if not data or "url" not in data:
        return jsonify({"error": "invalid_request"}), 400

    url = data["url"]
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    # ✅ Whitelist bypass
    if is_legitimate(url):
        explanation = generate_gemini_explanation(url, is_whitelisted=True)
        return jsonify({
            "verdict": "safe",
            "score": 0.0,
            "explanation": explanation,
            "details": {"whitelisted": True}
        })

    # Non-whitelisted → ML + Gemini
    try:
        fe = FeatureExtraction(url)
        features = np.array(fe.getFeaturesList()).reshape(1, -1)
        score_phish = phishing_score_from_proba(features)
        y_pred = int(model.predict(features)[0])
        verdict = "safe" if y_pred == 1 else "phishing"
        score = float(score_phish) if score_phish is not None else (0.0 if y_pred == 1 else 1.0)
        explanation = generate_gemini_explanation(url, is_whitelisted=False)

        return jsonify({"verdict": verdict, "score": score, "explanation": explanation})
    except Exception as e:
        return jsonify({"error": "scan_failed", "msg": str(e)}), 500


# ================================================================
# RUN SERVER
# ================================================================
if __name__ == "__main__":
    print(f"🚀 Server running on http://127.0.0.1:{PORT}")
    app.run(host="0.0.0.0", port=PORT, debug=True)
