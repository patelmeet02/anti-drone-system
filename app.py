import os
import time
import json
import threading
import numpy as np
from datetime import datetime
from flask import Flask, render_template_string, send_from_directory
from flask_sock import Sock
from feature_utils import iq_to_complex, extract_basic_psd_features
import joblib
import subprocess

# ============= CONFIG =============
OFFLINE = True                     # Set False for real HackRF
IQ_FILE_PATH = "sample_drone.iq"
TEMP_IQ = "temp.iq"
SAMPLE_RATE = 2_000_000            # Hz
CHUNK_DURATION = 2.0               # seconds
STEP_FREQ_HZ = 5_000_000
START_FREQ = 2400e6
STOP_FREQ = 2480e6
MODEL_PATH = "model/drone_detector_model.pkl"
# =================================

app = Flask(__name__, static_folder="static")
sock = Sock(app)

# WebSocket clients list
clients = set()

# Load ML model
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
    print(f"✅ Model loaded: {MODEL_PATH}")
else:
    model = None
    print("⚠️ No model found, using simple threshold heuristic.")

# --------- Feature + Predict -------------
def predict_from_features(features):
    if model is not None:
        X = np.array(features).reshape(1, -1)
        try:
            proba = model.predict_proba(X)[0]
            idx = int(np.argmax(proba))
            label = model.classes_[idx]
            score = float(proba[idx])
            return label, score
        except Exception:
            y = model.predict(X)
            return str(y[0]), 1.0
    else:
        max_psd = features[2]
        if max_psd > -40:
            return "drone", (max_psd + 100) / 100.0
        return "noise", 0.0

# --------- Capture Logic -----------------
def run_hackrf_capture(freq, filename):
    n = int(SAMPLE_RATE * CHUNK_DURATION)
    cmd = [
        "hackrf_transfer", "-f", str(int(freq)),
        "-s", str(int(SAMPLE_RATE)),
        "-n", str(n), "-r", filename
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return True
    except Exception as e:
        print("HackRF capture failed:", e)
        return False

def load_iq_file(path):
    return np.fromfile(path, dtype=np.int8)

def process_iq_data(iq_data):
    iq_complex = iq_to_complex(iq_data)
    features = extract_basic_psd_features(iq_complex, SAMPLE_RATE)
    return features

# --------- Background Detection ----------
def detection_loop():
    print("🚀 Drone Detection Loop Started (Flask)")
    scan_freqs = [START_FREQ + i * STEP_FREQ_HZ for i in range(int((STOP_FREQ - START_FREQ)//STEP_FREQ_HZ)+1)]
    
    while True:
        if OFFLINE:
            if not os.path.exists(IQ_FILE_PATH):
                print("❌ No IQ file found.")
                time.sleep(5)
                continue
            iq_data = load_iq_file(IQ_FILE_PATH)
            features = process_iq_data(iq_data)
            label, score = predict_from_features(features)
            message = {
                "timestamp": datetime.utcnow().isoformat(),
                "label": label,
                "score": score,
                "frequency_mhz": None
            }
            broadcast(message)
            time.sleep(1)
        else:
            for freq in scan_freqs:
                ok = run_hackrf_capture(freq, TEMP_IQ)
                if not ok:
                    continue
                iq_data = load_iq_file(TEMP_IQ)
                os.remove(TEMP_IQ)
                features = process_iq_data(iq_data)
                label, score = predict_from_features(features)
                message = {
                    "timestamp": datetime.utcnow().isoformat(),
                    "label": label,
                    "score": score,
                    "frequency_mhz": freq / 1e6
                }
                broadcast(message)
                time.sleep(0.5)

def broadcast(message):
    data = json.dumps(message)
    for ws in list(clients):
        try:
            ws.send(data)
        except Exception:
            clients.remove(ws)

# --------- Flask Web Routes --------------
@app.route("/")
def index():
    return send_from_directory("static", "index.html")

@sock.route("/ws")
def websocket(ws):
    clients.add(ws)
    print("🟢 WebSocket client connected")
    try:
        while True:
            ws.receive()
    except:
        print("🔴 WebSocket client disconnected")
        clients.remove(ws)

# Start background thread
threading.Thread(target=detection_loop, daemon=True).start()

if __name__ == "__main__":
    import eventlet
    eventlet.monkey_patch()
    app.run(host="0.0.0.0", port=8000, debug=False)
