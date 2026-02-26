"""
NeuroScan AI - EEG Schizophrenia Detection Backend
Flask REST API
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import numpy as np
import json
import time
import random
import os
from datetime import datetime

app = Flask(__name__)
CORS(app)

# ─── Simulated ML Model (Replace with real model) ──────────────────────────────
# In production: load actual trained model
# from tensorflow.keras.models import load_model
# model = load_model('eeg_schizophrenia_model.h5')

def simulate_eeg_analysis(eeg_data: list) -> dict:
    """
    Simulates EEG signal analysis for schizophrenia risk detection.
    Replace this function with your actual ML model inference.
    
    Real approach:
    1. Extract features: alpha/beta/gamma/theta/delta band power
    2. Compute coherence between channels
    3. Run CNN/LSTM model on raw signal
    4. Apply SHAP/LIME for explainability
    """
    np.random.seed(int(time.time()) % 1000)
    
    # Simulate band power analysis
    bands = {
        "delta": round(random.uniform(15, 45), 2),   # 0.5–4 Hz
        "theta": round(random.uniform(10, 35), 2),   # 4–8 Hz
        "alpha": round(random.uniform(8, 30), 2),    # 8–13 Hz
        "beta":  round(random.uniform(5, 25), 2),    # 13–30 Hz
        "gamma": round(random.uniform(2, 15), 2),    # 30–100 Hz
    }
    
    # Risk score 0–100
    risk_score = round(random.uniform(20, 95), 1)
    
    # Channel anomaly map (19 standard 10-20 channels)
    channels = ["Fp1","Fp2","F3","F4","C3","C4","P3","P4",
                "O1","O2","F7","F8","T3","T4","T5","T6","Fz","Cz","Pz"]
    channel_anomalies = {ch: round(random.uniform(0, 1), 3) for ch in channels}
    
    # Key biomarkers associated with schizophrenia
    biomarkers = {
        "p300_amplitude_reduction": round(random.uniform(0.3, 0.9), 2),
        "mismatch_negativity_deficit": round(random.uniform(0.1, 0.8), 2),
        "gamma_band_dysregulation": round(random.uniform(0.2, 0.95), 2),
        "alpha_coherence_disruption": round(random.uniform(0.1, 0.85), 2),
        "delta_wave_excess": round(random.uniform(0.05, 0.7), 2),
    }
    
    # Explainability factors
    explanations = []
    if biomarkers["gamma_band_dysregulation"] > 0.6:
        explanations.append("High gamma dysregulation detected in frontal lobe — linked to cognitive disruption")
    if biomarkers["p300_amplitude_reduction"] > 0.5:
        explanations.append("P300 amplitude significantly reduced — indicates auditory processing anomaly")
    if biomarkers["mismatch_negativity_deficit"] > 0.5:
        explanations.append("Mismatch negativity deficit present — predictive coding impairment detected")
    if not explanations:
        explanations.append("No critical biomarker threshold exceeded")
    
    risk_level = "Low" if risk_score < 35 else "Moderate" if risk_score < 65 else "High"
    
    return {
        "risk_score": risk_score,
        "risk_level": risk_level,
        "band_power": bands,
        "channel_anomalies": channel_anomalies,
        "biomarkers": biomarkers,
        "explanations": explanations,
        "analysis_timestamp": datetime.utcnow().isoformat(),
        "channels_analyzed": len(channels),
        "model_version": "NeuroScan-v1.2.0"
    }


# ─── Routes ────────────────────────────────────────────────────────────────────

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "NeuroScan AI", "version": "1.2.0"})


@app.route("/api/analyze", methods=["POST"])
def analyze_eeg():
    """
    POST /api/analyze
    Body: { "eeg_data": [[...]], "patient_id": "string", "sampling_rate": 256 }
    Returns: risk score, band analysis, channel map, biomarkers, explanations
    """
    data = request.get_json()
    
    if not data:
        return jsonify({"error": "No data provided"}), 400
    
    eeg_data = data.get("eeg_data", [])
    patient_id = data.get("patient_id", "anonymous")
    sampling_rate = data.get("sampling_rate", 256)
    
    # Simulate processing time
    time.sleep(0.5)
    
    result = simulate_eeg_analysis(eeg_data)
    result["patient_id"] = patient_id
    result["sampling_rate"] = sampling_rate
    
    return jsonify(result)


@app.route("/api/demo-analysis", methods=["GET"])
def demo_analysis():
    """Returns a demo analysis result without requiring EEG data"""
    result = simulate_eeg_analysis([])
    result["patient_id"] = "DEMO-001"
    result["sampling_rate"] = 256
    result["demo"] = True
    return jsonify(result)


@app.route("/api/datasets", methods=["GET"])
def list_datasets():
    """List available research datasets"""
    datasets = [
        {
            "id": "bonn-eeg",
            "name": "Bonn EEG Dataset",
            "description": "5 classes of EEG signals including epileptic & normal",
            "samples": 500,
            "url": "https://www.upf.edu/web/mtg/home"
        },
        {
            "id": "schizophrenia-phys",
            "name": "PhysioNet Schizophrenia",
            "description": "EEG recordings from schizophrenia patients vs controls",
            "samples": 84,
            "url": "https://physionet.org/content/eeg-schizophrenia/"
        },
        {
            "id": "openneuro-sz",
            "name": "OpenNeuro SZ Dataset",
            "description": "Resting-state EEG from first-episode psychosis patients",
            "samples": 120,
            "url": "https://openneuro.org"
        }
    ]
    return jsonify({"datasets": datasets, "count": len(datasets)})


@app.route("/api/upload-eeg", methods=["POST"])
def upload_eeg():
    """Handle EDF/CSV EEG file upload"""
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files["file"]
    filename = file.filename
    
    # In production: parse EDF file using MNE-Python
    # import mne
    # raw = mne.io.read_raw_edf(file_path)
    
    return jsonify({
        "message": f"File '{filename}' received and queued for analysis",
        "file_id": f"eeg-{int(time.time())}",
        "status": "processing"
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
