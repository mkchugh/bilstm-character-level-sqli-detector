"""
AI-Based SQL Injection Detection System
Using Character-Level BiLSTM with Forensic Evidence Logging

Author: Mokshita Chugh

Usage: streamlit run sqli_detector_app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import json
import hashlib
import datetime
import pickle
import os
import re
import io
from urllib.parse import unquote

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ============================================================
# HARDCODED EVALUATION METRICS (from your actual training run)
# ============================================================
TEST_METRICS = {
    "accuracy": 0.9134,
    "precision_sqli": 0.7926,
    "recall_sqli": 0.9914,
    "f1_sqli": 0.8810,
    "roc_auc": 0.9870,
    "tn": 5145, "fp": 727, "fn": 24, "tp": 2779,
}
TEST_METRICS["fpr"] = TEST_METRICS["fp"] / (TEST_METRICS["fp"] + TEST_METRICS["tn"])
TEST_METRICS["fnr"] = TEST_METRICS["fn"] / (TEST_METRICS["fn"] + TEST_METRICS["tp"])
TEST_METRICS["tpr"] = TEST_METRICS["tp"] / (TEST_METRICS["tp"] + TEST_METRICS["fn"])
TEST_METRICS["tnr"] = TEST_METRICS["tn"] / (TEST_METRICS["tn"] + TEST_METRICS["fp"])

OBF_METRICS = {
    "accuracy": 0.8933,
    "precision_sqli": 0.8450,
    "recall_sqli": 0.8927,
    "f1_sqli": 0.8682,
    "roc_auc": 0.9685,
    "tn": 4198, "fp": 499, "fn": 327, "tp": 2720,
}
OBF_METRICS["fpr"] = OBF_METRICS["fp"] / (OBF_METRICS["fp"] + OBF_METRICS["tn"])
OBF_METRICS["fnr"] = OBF_METRICS["fn"] / (OBF_METRICS["fn"] + OBF_METRICS["tp"])
OBF_METRICS["tpr"] = OBF_METRICS["tp"] / (OBF_METRICS["tp"] + OBF_METRICS["fn"])
OBF_METRICS["tnr"] = OBF_METRICS["tn"] / (OBF_METRICS["tn"] + OBF_METRICS["fp"])

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="SQLi Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CUSTOM CSS
# ============================================================
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
        border-bottom: 2px solid #1a1a2e;
        margin-bottom: 1.5rem;
    }
    .main-header h1 {
        color: #0f3460;
        font-size: 2rem;
        margin-bottom: 0.2rem;
    }
    .main-header p {
        color: #666;
        font-size: 0.95rem;
    }
    .result-safe {
        background: linear-gradient(135deg, #d4edda, #c3e6cb);
        border-left: 5px solid #28a745;
        padding: 1.2rem;
        border-radius: 8px;
        margin: 0.8rem 0;
    }
    .result-danger {
        background: linear-gradient(135deg, #f8d7da, #f5c6cb);
        border-left: 5px solid #dc3545;
        padding: 1.2rem;
        border-radius: 8px;
        margin: 0.8rem 0;
    }
    .result-safe h3, .result-danger h3 {
        margin: 0 0 0.3rem 0;
    }
    .attack-badge {
        display: inline-block;
        background: #dc3545;
        color: white;
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 0.8rem;
        font-weight: 600;
        margin: 2px;
    }
    .attack-badge-obf { background: #fd7e14; }
    .attack-badge-union { background: #6f42c1; }
    .attack-badge-time { background: #20c997; }
    .attack-badge-stacked { background: #e83e8c; }
    .confidence-container {
        background: #e9ecef;
        border-radius: 10px;
        height: 25px;
        margin: 0.5rem 0;
        overflow: hidden;
    }
    .confidence-fill-safe {
        background: linear-gradient(90deg, #28a745, #20c997);
        height: 100%;
        border-radius: 10px;
    }
    .confidence-fill-danger {
        background: linear-gradient(90deg, #dc3545, #e74c3c);
        height: 100%;
        border-radius: 10px;
    }
    .sidebar-info {
        background: #e8f4f8;
        border-radius: 8px;
        padding: 0.8rem;
        margin: 0.5rem 0;
        font-size: 0.85rem;
    }
    .differentiator-box {
        background: linear-gradient(135deg, #0f3460, #1a1a2e);
        color: white;
        padding: 1rem 1.3rem;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 5px solid #28a745;
    }
    .differentiator-box h4 {
        margin: 0 0 0.5rem 0;
        color: #7fffd4;
    }
    .differentiator-box p {
        margin: 0;
        font-size: 0.9rem;
        line-height: 1.5;
    }
    .fnr-highlight {
        background: linear-gradient(135deg, #28a745, #20c997);
        color: white;
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
    }
    .fnr-highlight h2 {
        margin: 0;
        color: white;
        font-size: 2rem;
    }
    .fnr-highlight p {
        margin: 0.3rem 0 0 0;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .fpr-highlight {
        background: linear-gradient(135deg, #fd7e14, #ffc107);
        color: white;
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
    }
    .fpr-highlight h2 {
        margin: 0;
        color: white;
        font-size: 2rem;
    }
    .fpr-highlight p {
        margin: 0.3rem 0 0 0;
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# ATTACK TYPE CLASSIFIER
# ============================================================
def classify_attack(payload):
    """Classify SQL injection attack type using pattern matching."""
    categories = []
    payload_lower = payload.lower()

    decoded = payload
    try:
        decoded = unquote(payload)
    except Exception:
        pass
    decoded_lower = decoded.lower()
    cleaned = re.sub(r"/\*.*?\*/", "", decoded_lower)

    if re.search(r"\bunion\b\s+(all\s+)?\bselect\b", cleaned):
        categories.append(("UNION-based", "union"))

    if re.search(r";\s*(drop|exec|insert|update|delete|create|alter|truncate)", cleaned):
        categories.append(("Stacked Query", "stacked"))

    if re.search(r"\b(sleep|benchmark|waitfor\s+delay|pg_sleep)\b", cleaned):
        categories.append(("Time-based Blind", "time"))

    tautology_patterns = [
        r"'\s*or\s*'?\d*'?\s*=\s*'?\d*",
        r"'\s*or\s+\d+\s*=\s*\d+",
        r"\bor\s+1\s*=\s*1\b",
        r"'\s*or\s*'[a-z]'\s*=\s*'[a-z]",
        r"\bor\s+true\b",
        r"'\s*=\s*'",
    ]
    for pattern in tautology_patterns:
        if re.search(pattern, cleaned):
            categories.append(("Tautology / Boolean-based", "tautology"))
            break

    if re.search(r"\b(convert|cast|extractvalue|updatexml|floor|exp)\s*\(", cleaned):
        if "select" in cleaned or "information_schema" in cleaned:
            categories.append(("Error-based", "error"))

    if "information_schema" in cleaned or re.search(r"\btable_name\b|\bcolumn_name\b", cleaned):
        categories.append(("Schema Enumeration", "schema"))

    if re.search(r"\b(xp_cmdshell|sp_configure|exec\s*\()", cleaned):
        categories.append(("OS Command Execution", "cmd"))

    has_comment = bool(re.search(r"(--|#|/\*)", payload))
    if has_comment and not categories:
        categories.append(("Comment Injection", "comment"))

    obfuscation_signals = []
    if re.search(r"%[0-9a-fA-F]{2}", payload):
        obfuscation_signals.append("URL encoding")
    if re.search(r"/\*.*?\*/", payload):
        obfuscation_signals.append("inline comments")
    if re.search(r"0x[0-9a-fA-F]+", payload):
        obfuscation_signals.append("hex encoding")
    if re.search(r"\b(char|concat|chr)\s*\(", payload_lower):
        obfuscation_signals.append("char/concat functions")
    sql_keywords = re.findall(r"\b(select|union|from|where|or|and|insert|update|delete|drop)\b",
                              payload, re.IGNORECASE)
    case_mixed = any(kw != kw.lower() and kw != kw.upper() for kw in sql_keywords)
    if case_mixed:
        obfuscation_signals.append("case mixing")

    if obfuscation_signals:
        categories.append((f"Obfuscated ({', '.join(obfuscation_signals)})", "obf"))

    if not categories:
        if re.search(r"[\"'].*(--|#|or|and)", payload_lower):
            categories.append(("Quote Manipulation", "quote"))
        else:
            categories.append(("Generic SQLi Pattern", "generic"))

    return categories


def get_severity(categories):
    high_risk = {"stacked", "cmd", "union", "schema"}
    medium_risk = {"time", "error", "tautology", "obf"}
    cats = [c[1] for c in categories]
    if any(c in high_risk for c in cats):
        return ("CRITICAL", "#dc3545")
    elif any(c in medium_risk for c in cats):
        return ("HIGH", "#fd7e14")
    else:
        return ("MEDIUM", "#ffc107")


# ============================================================
# FORENSIC LOGGER
# ============================================================
class ForensicLogger:
    def __init__(self, analyst="Mokshita Chugh", model_version="BiLSTM-CharLevel-v1.0"):
        self.analyst = analyst
        self.model_version = model_version
        self.records = []
        self.previous_hash = "0" * 64

    def _compute_hash(self, data_string):
        return hashlib.sha256(data_string.encode("utf-8")).hexdigest()

    def log_detection(self, payload, prediction, confidence, source="GUI Input",
                      attack_types=None, severity=None):
        timestamp = datetime.datetime.utcnow().isoformat() + "Z"
        payload_hash = self._compute_hash(str(payload))

        record = {
            "evidence_id": f"EVD-{len(self.records) + 1:06d}",
            "timestamp_utc": timestamp,
            "analyst": self.analyst,
            "model_version": self.model_version,
            "payload": str(payload)[:500],
            "payload_sha256": payload_hash,
            "prediction": int(prediction),
            "prediction_label": "SQLi" if prediction == 1 else "Normal",
            "confidence": round(float(confidence), 6),
            "attack_types": attack_types or [],
            "severity": severity,
            "source": source,
            "previous_record_hash": self.previous_hash
        }

        record_string = json.dumps(record, sort_keys=True)
        record["record_sha256"] = self._compute_hash(record_string)
        self.previous_hash = record["record_sha256"]
        self.records.append(record)
        return record

    def export_log(self):
        log_data = {
            "log_metadata": {
                "created_utc": datetime.datetime.utcnow().isoformat() + "Z",
                "total_records": len(self.records),
                "analyst": self.analyst,
                "model_version": self.model_version,
                "standard": "ISO/IEC 27037:2012",
                "hash_algorithm": "SHA-256",
                "hashing_scheme": "Dual-layer (payload + chained record)"
            },
            "evidence_records": self.records
        }
        log_string = json.dumps(log_data, sort_keys=True)
        log_data["log_integrity_sha256"] = self._compute_hash(log_string)
        return log_data

    def verify_chain(self):
        expected_prev = "0" * 64
        for record in self.records:
            if record["previous_record_hash"] != expected_prev:
                return False
            rec_copy = {k: v for k, v in record.items() if k != "record_sha256"}
            rec_string = json.dumps(rec_copy, sort_keys=True)
            if record["record_sha256"] != self._compute_hash(rec_string):
                return False
            expected_prev = record["record_sha256"]
        return True


# ============================================================
# HTML REPORT GENERATORS
# ============================================================
def html_escape(s):
    return (str(s).replace("&", "&amp;").replace("<", "&lt;")
            .replace(">", "&gt;").replace('"', "&quot;").replace("'", "&#39;"))


def generate_single_report(record, config):
    is_sqli = record["prediction"] == 1
    result_color = "#dc3545" if is_sqli else "#28a745"
    result_text = "SQL INJECTION DETECTED" if is_sqli else "NORMAL QUERY"
    result_icon = "⚠️" if is_sqli else "✅"

    attack_types_html = ""
    if is_sqli and record.get("attack_types"):
        badges = "".join([
            f'<span style="display:inline-block;background:#dc3545;color:white;padding:4px 12px;border-radius:12px;font-size:0.85rem;margin:3px;">{html_escape(cat[0])}</span>'
            for cat in record["attack_types"]
        ])
        attack_types_html = f'<div style="margin:15px 0;"><strong>Attack Classification:</strong><br>{badges}</div>'

    severity_html = ""
    if is_sqli and record.get("severity"):
        sev, sev_color = record["severity"]
        severity_html = f'<div style="margin:15px 0;"><strong>Severity:</strong> <span style="display:inline-block;background:{sev_color};color:white;padding:4px 12px;border-radius:4px;font-weight:600;">{sev}</span></div>'

    report_id = f"RPT-{datetime.datetime.utcnow().strftime('%Y%m%d%H%M%S')}"

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8">
<title>SQLi Detection Report - {record['evidence_id']}</title>
<style>
    * {{ box-sizing: border-box; }}
    body {{ font-family: -apple-system, 'Segoe UI', Roboto, Arial, sans-serif; margin: 0; padding: 30px; background: #f5f5f5; color: #333; }}
    .container {{ max-width: 900px; margin: 0 auto; background: white; border-radius: 12px; box-shadow: 0 4px 20px rgba(0,0,0,0.08); overflow: hidden; }}
    .header {{ background: linear-gradient(135deg, #0f3460, #1a1a2e); color: white; padding: 30px; text-align: center; }}
    .header h1 {{ margin: 0 0 8px 0; font-size: 1.6rem; }}
    .header p {{ margin: 0; opacity: 0.85; font-size: 0.9rem; }}
    .section {{ padding: 25px 30px; border-bottom: 1px solid #eee; }}
    .section:last-child {{ border-bottom: none; }}
    .section h2 {{ color: #0f3460; margin: 0 0 15px 0; font-size: 1.1rem; border-bottom: 2px solid #0f3460; padding-bottom: 6px; display: inline-block; }}
    .result-banner {{ background: {result_color}; color: white; padding: 20px; border-radius: 8px; text-align: center; margin: 15px 0; }}
    .result-banner h2 {{ margin: 0; color: white; border: none; font-size: 1.5rem; }}
    table {{ width: 100%; border-collapse: collapse; margin: 10px 0; }}
    td {{ padding: 10px 12px; border-bottom: 1px solid #eee; vertical-align: top; }}
    td.label {{ font-weight: 600; color: #555; width: 35%; background: #fafafa; }}
    .payload-box {{ background: #f8f9fa; border: 1px solid #dee2e6; border-radius: 6px; padding: 15px; font-family: 'Courier New', monospace; font-size: 0.9rem; word-break: break-all; color: #c7254e; }}
    .hash {{ font-family: 'Courier New', monospace; font-size: 0.8rem; word-break: break-all; color: #666; }}
    .footer {{ background: #f8f9fa; padding: 20px 30px; text-align: center; font-size: 0.8rem; color: #999; }}
    .meta-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin: 10px 0; }}
    .meta-item {{ padding: 10px; background: #f8f9fa; border-radius: 6px; border-left: 3px solid #0f3460; }}
    .meta-item strong {{ display: block; color: #555; font-size: 0.8rem; }}
    .meta-item span {{ font-size: 1rem; color: #0f3460; }}
    @media print {{ body {{ background: white; padding: 0; }} .container {{ box-shadow: none; }} }}
</style></head>
<body>
<div class="container">
    <div class="header">
        <h1>🛡️ SQL Injection Detection Report</h1>
        <p>AI-Based Detection System with Forensic Evidence Logging</p>
        <p style="margin-top:10px;font-size:0.8rem;">Report ID: {report_id}</p>
    </div>
    <div class="section">
        <h2>Detection Result</h2>
        <div class="result-banner">
            <h2>{result_icon} {result_text}</h2>
            <p style="margin:10px 0 0 0;font-size:1.2rem;">Confidence: {record['confidence']:.4f} ({record['confidence']*100:.2f}%)</p>
        </div>
        {attack_types_html}
        {severity_html}
    </div>
    <div class="section">
        <h2>Analysed Payload</h2>
        <div class="payload-box">{html_escape(record['payload'])}</div>
    </div>
    <div class="section">
        <h2>Forensic Evidence Metadata</h2>
        <div class="meta-grid">
            <div class="meta-item"><strong>EVIDENCE ID</strong><span>{record['evidence_id']}</span></div>
            <div class="meta-item"><strong>TIMESTAMP (UTC)</strong><span>{record['timestamp_utc']}</span></div>
            <div class="meta-item"><strong>ANALYST</strong><span>{record['analyst']}</span></div>
            <div class="meta-item"><strong>MODEL VERSION</strong><span>{record['model_version']}</span></div>
        </div>
    </div>
    <div class="section">
        <h2>Cryptographic Integrity</h2>
        <table>
            <tr><td class="label">Algorithm</td><td>SHA-256 (Dual-layer)</td></tr>
            <tr><td class="label">Payload Hash</td><td class="hash">{record['payload_sha256']}</td></tr>
            <tr><td class="label">Record Hash</td><td class="hash">{record['record_sha256']}</td></tr>
            <tr><td class="label">Previous Record Hash</td><td class="hash">{record['previous_record_hash']}</td></tr>
            <tr><td class="label">Standard</td><td>ISO/IEC 27037:2012 : Guidelines for Identification, Collection, Acquisition &amp; Preservation of Digital Evidence</td></tr>
        </table>
    </div>
    <div class="section">
        <h2>Detection Model Performance</h2>
        <table>
            <tr><td class="label">Architecture</td><td>Bidirectional LSTM (BiLSTM)</td></tr>
            <tr><td class="label">Input Representation</td><td>Character-level tokenisation</td></tr>
            <tr><td class="label">Test Set ROC-AUC</td><td>{TEST_METRICS['roc_auc']:.4f}</td></tr>
            <tr><td class="label">Test Set Accuracy</td><td>{TEST_METRICS['accuracy']*100:.2f}%</td></tr>
            <tr><td class="label" style="color:#28a745;">False Negative Rate (FNR)</td><td style="color:#28a745;font-weight:600;">{TEST_METRICS['fnr']*100:.2f}% : Attacks missed</td></tr>
            <tr><td class="label" style="color:#fd7e14;">False Positive Rate (FPR)</td><td style="color:#fd7e14;font-weight:600;">{TEST_METRICS['fpr']*100:.2f}% : Normal queries flagged</td></tr>
            <tr><td class="label">Detection Threshold</td><td>0.50 (default)</td></tr>
        </table>
    </div>
    <div class="footer">
        <p><strong>AI-Based SQL Injection Detection System</strong></p>
        <p>Mokshita Chugh</p>
        <p style="margin-top:10px;">Report generated on {datetime.datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC</p>
    </div>
</div>
</body></html>"""
    return html


def generate_batch_report(records, config, source_file="Batch Upload"):
    total = len(records)
    sqli_records = [r for r in records if r["prediction"] == 1]
    normal_records = [r for r in records if r["prediction"] == 0]

    attack_counter = {}
    severity_counter = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0}
    for r in sqli_records:
        for cat in r.get("attack_types", []):
            attack_counter[cat[0]] = attack_counter.get(cat[0], 0) + 1
        if r.get("severity"):
            sev = r["severity"][0]
            severity_counter[sev] = severity_counter.get(sev, 0) + 1

    attack_rows = ""
    max_attack = max(attack_counter.values()) if attack_counter else 1
    for attack, count in sorted(attack_counter.items(), key=lambda x: -x[1]):
        pct = (count / max_attack) * 100
        attack_rows += f'<tr><td style="width:40%;">{html_escape(attack)}</td><td style="width:50%;"><div style="background:#e9ecef;border-radius:4px;height:20px;"><div style="background:#dc3545;width:{pct}%;height:100%;border-radius:4px;"></div></div></td><td style="width:10%;text-align:right;"><strong>{count}</strong></td></tr>'

    detection_rows = ""
    for i, r in enumerate(sqli_records[:200]):
        attacks = ", ".join([c[0] for c in r.get("attack_types", [])]) or "-"
        sev = r["severity"][0] if r.get("severity") else "-"
        sev_color = r["severity"][1] if r.get("severity") else "#6c757d"
        payload_disp = html_escape(r['payload'][:100]) + ('...' if len(r['payload']) > 100 else '')
        detection_rows += f'<tr><td>{i+1}</td><td style="font-family:monospace;font-size:0.75rem;">{r["evidence_id"]}</td><td style="font-family:monospace;font-size:0.75rem;word-break:break-all;max-width:300px;">{payload_disp}</td><td style="font-size:0.75rem;">{html_escape(attacks)}</td><td><span style="background:{sev_color};color:white;padding:2px 8px;border-radius:3px;font-size:0.7rem;">{sev}</span></td><td style="text-align:right;"><strong>{r["confidence"]:.4f}</strong></td></tr>'

    report_id = f"RPT-{datetime.datetime.utcnow().strftime('%Y%m%d%H%M%S')}"
    detection_rate = (len(sqli_records) / total * 100) if total > 0 else 0

    truncation_note = ""
    if len(sqli_records) > 200:
        truncation_note = f"<p style='color:#666;font-style:italic;'>Showing first 200 of {len(sqli_records)} detections. Full log available in the exported JSON file.</p>"

    attack_table_html = '<p>No attacks detected.</p>' if not attack_rows else f'<table><thead><tr><th>Attack Type</th><th>Frequency</th><th style="text-align:right;">Count</th></tr></thead><tbody>{attack_rows}</tbody></table>'
    detection_table_html = '<p>No SQL injection attempts detected in this batch.</p>' if not detection_rows else f'<table><thead><tr><th>#</th><th>Evidence ID</th><th>Payload (truncated)</th><th>Attack Type</th><th>Severity</th><th style="text-align:right;">Confidence</th></tr></thead><tbody>{detection_rows}</tbody></table>'

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8">
<title>SQLi Batch Detection Report</title>
<style>
    * {{ box-sizing: border-box; }}
    body {{ font-family: -apple-system, 'Segoe UI', Roboto, Arial, sans-serif; margin: 0; padding: 30px; background: #f5f5f5; color: #333; }}
    .container {{ max-width: 1100px; margin: 0 auto; background: white; border-radius: 12px; box-shadow: 0 4px 20px rgba(0,0,0,0.08); overflow: hidden; }}
    .header {{ background: linear-gradient(135deg, #0f3460, #1a1a2e); color: white; padding: 30px; text-align: center; }}
    .header h1 {{ margin: 0 0 8px 0; font-size: 1.6rem; }}
    .header p {{ margin: 0; opacity: 0.85; font-size: 0.9rem; }}
    .section {{ padding: 25px 30px; border-bottom: 1px solid #eee; }}
    .section:last-child {{ border-bottom: none; }}
    .section h2 {{ color: #0f3460; margin: 0 0 15px 0; font-size: 1.15rem; border-bottom: 2px solid #0f3460; padding-bottom: 6px; display: inline-block; }}
    .stats-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 15px; margin: 15px 0; }}
    .stat-card {{ background: #f8f9fa; border-radius: 8px; padding: 20px; text-align: center; border-top: 4px solid #0f3460; }}
    .stat-card.danger {{ border-top-color: #dc3545; }}
    .stat-card.success {{ border-top-color: #28a745; }}
    .stat-card.warning {{ border-top-color: #fd7e14; }}
    .stat-card h3 {{ margin: 0 0 8px 0; font-size: 2rem; color: #0f3460; }}
    .stat-card.danger h3 {{ color: #dc3545; }}
    .stat-card.success h3 {{ color: #28a745; }}
    .stat-card.warning h3 {{ color: #fd7e14; }}
    .stat-card p {{ margin: 0; color: #666; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.5px; }}
    table {{ width: 100%; border-collapse: collapse; margin: 10px 0; }}
    th {{ background: #0f3460; color: white; padding: 10px; text-align: left; font-size: 0.85rem; }}
    td {{ padding: 8px 10px; border-bottom: 1px solid #eee; font-size: 0.85rem; }}
    tr:hover {{ background: #f8f9fa; }}
    .footer {{ background: #f8f9fa; padding: 20px 30px; text-align: center; font-size: 0.8rem; color: #999; }}
    .summary-box {{ background: #e8f4f8; border-left: 4px solid #0f3460; padding: 15px 20px; margin: 15px 0; border-radius: 4px; }}
    @media print {{ body {{ background: white; padding: 0; }} .container {{ box-shadow: none; }} }}
</style></head>
<body>
<div class="container">
    <div class="header">
        <h1>🛡️ SQL Injection Batch Detection Report</h1>
        <p>AI-Based Detection System with Forensic Evidence Logging</p>
        <p style="margin-top:10px;font-size:0.8rem;">Report ID: {report_id}</p>
    </div>
    <div class="section">
        <h2>Executive Summary</h2>
        <div class="summary-box">
            <p style="margin:0;">A total of <strong>{total} payloads</strong> were analysed in this batch scan. The detection system identified <strong>{len(sqli_records)} SQL injection attempts</strong> ({detection_rate:.1f}% of submitted payloads) and classified <strong>{len(normal_records)}</strong> as normal queries. Each detection was forensically logged with SHA-256 dual-layer cryptographic hashing in accordance with ISO/IEC 27037:2012 guidelines.</p>
        </div>
        <div class="stats-grid">
            <div class="stat-card"><h3>{total}</h3><p>Total Scanned</p></div>
            <div class="stat-card danger"><h3>{len(sqli_records)}</h3><p>SQLi Detected</p></div>
            <div class="stat-card success"><h3>{len(normal_records)}</h3><p>Normal Queries</p></div>
            <div class="stat-card warning"><h3>{detection_rate:.1f}%</h3><p>Detection Rate</p></div>
        </div>
    </div>
    <div class="section">
        <h2>Model Error Rate Profile (Test Set Benchmark)</h2>
        <div class="summary-box" style="background:#e8f5e9;border-left-color:#28a745;">
            <p style="margin:0;"><strong>False Negative Rate (FNR) : attacks that slip through: {TEST_METRICS['fnr']*100:.2f}%</strong></p>
            <p style="margin:5px 0 0 0;">This is the primary strength of this model. The extremely low FNR means that only {TEST_METRICS['fn']} out of {TEST_METRICS['fn']+TEST_METRICS['tp']} SQLi attempts were missed during benchmark testing, prioritising attack containment over alert volume.</p>
        </div>
        <div class="stats-grid">
            <div class="stat-card success"><h3>{TEST_METRICS['fnr']*100:.2f}%</h3><p>False Negative Rate</p></div>
            <div class="stat-card warning"><h3>{TEST_METRICS['fpr']*100:.2f}%</h3><p>False Positive Rate</p></div>
            <div class="stat-card"><h3>{TEST_METRICS['tpr']*100:.2f}%</h3><p>True Positive Rate</p></div>
            <div class="stat-card"><h3>{TEST_METRICS['tnr']*100:.2f}%</h3><p>True Negative Rate</p></div>
        </div>
    </div>
    <div class="section">
        <h2>Severity Distribution (Current Batch)</h2>
        <div class="stats-grid" style="grid-template-columns: repeat(3, 1fr);">
            <div class="stat-card danger"><h3>{severity_counter.get('CRITICAL', 0)}</h3><p>Critical</p></div>
            <div class="stat-card warning"><h3>{severity_counter.get('HIGH', 0)}</h3><p>High</p></div>
            <div class="stat-card" style="border-top-color:#ffc107;"><h3 style="color:#ffc107;">{severity_counter.get('MEDIUM', 0)}</h3><p>Medium</p></div>
        </div>
    </div>
    <div class="section">
        <h2>Attack Type Distribution</h2>
        {attack_table_html}
    </div>
    <div class="section">
        <h2>Detailed Detections</h2>
        {truncation_note}
        {detection_table_html}
    </div>
    <div class="section">
        <h2>Scan Metadata</h2>
        <table>
            <tr><td style="font-weight:600;background:#fafafa;width:35%;">Scan Timestamp (UTC)</td><td>{datetime.datetime.utcnow().isoformat()}</td></tr>
            <tr><td style="font-weight:600;background:#fafafa;">Source</td><td>{html_escape(source_file)}</td></tr>
            <tr><td style="font-weight:600;background:#fafafa;">Analyst</td><td>Mokshita Chugh</td></tr>
            <tr><td style="font-weight:600;background:#fafafa;">Model Version</td><td>BiLSTM-CharLevel-v1.0</td></tr>
            <tr><td style="font-weight:600;background:#fafafa;">Test Set ROC-AUC</td><td>{TEST_METRICS['roc_auc']:.4f}</td></tr>
            <tr><td style="font-weight:600;background:#fafafa;">Obfuscation Set ROC-AUC</td><td>{OBF_METRICS['roc_auc']:.4f}</td></tr>
            <tr><td style="font-weight:600;background:#fafafa;">Hashing</td><td>SHA-256 (Dual-layer, chained)</td></tr>
            <tr><td style="font-weight:600;background:#fafafa;">Standard</td><td>ISO/IEC 27037:2012</td></tr>
        </table>
    </div>
    <div class="footer">
        <p><strong>AI-Based SQL Injection Detection System</strong></p>
        <p>Mokshita Chugh</p>
        <p style="margin-top:10px;">Report generated on {datetime.datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S')} UTC</p>
    </div>
</div>
</body></html>"""
    return html


# ============================================================
# MODEL LOADING
# ============================================================
@st.cache_resource
def load_detection_model():
    model_path = "../models/sqli_bilstm_final.keras"
    tokenizer_path = "../models/char_tokenizer.pkl"
    config_path = "../models/training_config.json"

    if not os.path.exists(model_path):
        st.error(f"Model file not found: `{model_path}`")
        st.stop()
    if not os.path.exists(tokenizer_path):
        st.error(f"Tokenizer file not found: `{tokenizer_path}`")
        st.stop()

    model = load_model(model_path)
    with open(tokenizer_path, "rb") as f:
        tokenizer = pickle.load(f)
    config = {}
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            config = json.load(f)
    return model, tokenizer, config


def predict_payload(payload, model, tokenizer, max_len=300, threshold=0.5):
    chars = " ".join(list(str(payload)[:max_len]))
    seq = pad_sequences(
        tokenizer.texts_to_sequences([chars]),
        maxlen=max_len, padding="post"
    )
    prob = model.predict(seq, verbose=0).flatten()[0]
    prediction = 1 if prob >= threshold else 0
    label = "SQLi" if prediction == 1 else "Normal"
    return label, float(prob), prediction


# ============================================================
# SESSION STATE
# ============================================================
if "logger" not in st.session_state:
    st.session_state.logger = ForensicLogger()
if "scan_history" not in st.session_state:
    st.session_state.scan_history = []
if "total_scans" not in st.session_state:
    st.session_state.total_scans = 0
if "total_threats" not in st.session_state:
    st.session_state.total_threats = 0
if "last_single_record" not in st.session_state:
    st.session_state.last_single_record = None
if "last_batch_records" not in st.session_state:
    st.session_state.last_batch_records = None
if "last_batch_source" not in st.session_state:
    st.session_state.last_batch_source = None

# ============================================================
# LOAD MODEL
# ============================================================
model, tokenizer, config = load_detection_model()
MAX_LEN = config.get("max_len", 300)
THRESHOLD = 0.5

# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.image("https://img.icons8.com/color/96/shield--v1.png", width=60)
    st.title("SQLi Detector")
    st.caption("Character-Level BiLSTM")
    st.divider()

    THRESHOLD = st.slider(
        "Detection Threshold",
        min_value=0.1, max_value=0.9, value=0.5, step=0.05,
        help="Payloads with confidence above this threshold are flagged as SQLi."
    )
    st.divider()

    st.subheader("Model Info")
    st.markdown(f"""
    <div class="sidebar-info">
        <strong>Architecture:</strong> BiLSTM<br>
        <strong>Input:</strong> Character-level<br>
        <strong>Max Length:</strong> {MAX_LEN} chars<br>
        <strong>Vocab Size:</strong> {config.get('vocab_size', 'N/A')}<br>
        <strong>LSTM Units:</strong> {config.get('lstm_units', 'N/A')}<br>
        <strong>Test AUC:</strong> {TEST_METRICS['roc_auc']:.4f}<br>
        <strong>Obf. AUC:</strong> {OBF_METRICS['roc_auc']:.4f}<br>
        <strong style="color:#28a745;">FNR:</strong> {TEST_METRICS['fnr']*100:.2f}%<br>
        <strong style="color:#fd7e14;">FPR:</strong> {TEST_METRICS['fpr']*100:.2f}%
    </div>
    """, unsafe_allow_html=True)
    st.divider()

    st.subheader("Session Stats")
    col1, col2 = st.columns(2)
    col1.metric("Scanned", st.session_state.total_scans)
    col2.metric("Threats", st.session_state.total_threats)

    if st.session_state.logger.records:
        chain_ok = st.session_state.logger.verify_chain()
        if chain_ok:
            st.success("🔗 Evidence chain: INTACT")
        else:
            st.error("🔗 Evidence chain: BROKEN")

    st.divider()
    st.markdown("""
    <div class="sidebar-info">
        <strong>Standard:</strong> ISO/IEC 27037:2012<br>
        <strong>Hashing:</strong> SHA-256 Dual-layer<br>
        <strong>Analyst:</strong> Mokshita Chugh
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# MAIN
# ============================================================
st.markdown("""
<div class="main-header">
    <h1>🛡️ AI-Based SQL Injection Detection System</h1>
    <p>Character-Level BiLSTM with Forensic Evidence Logging | ISO/IEC 27037:2012</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs([
    "🔍 Single Scan", "📁 Batch Scan", "📋 Forensic Log", "📊 Dashboard"
])


# ── TAB 1: SINGLE SCAN ──
with tab1:
    st.subheader("Analyse a Single Payload")
    st.caption("Enter a query or payload below to check if it's a SQL injection attempt.")

    payload_input = st.text_area(
        "Enter payload:",
        height=100,
        placeholder="e.g., ' OR '1'='1' --",
        key="single_input"
    )

    col1, col2 = st.columns([1, 4])
    with col1:
        scan_btn = st.button("🔍 Scan", type="primary", use_container_width=True)
    with col2:
        st.caption(f"Threshold: {THRESHOLD}")

    if scan_btn and payload_input.strip():
        with st.spinner("Analysing payload..."):
            label, confidence, prediction = predict_payload(
                payload_input, model, tokenizer, MAX_LEN, THRESHOLD
            )
            attack_types = []
            severity = None
            if prediction == 1:
                attack_types = classify_attack(payload_input)
                severity = get_severity(attack_types)

            record = st.session_state.logger.log_detection(
                payload=payload_input, prediction=prediction,
                confidence=confidence, source="Single Scan",
                attack_types=attack_types, severity=severity
            )
            st.session_state.total_scans += 1
            if prediction == 1:
                st.session_state.total_threats += 1
            st.session_state.scan_history.append({
                "payload": payload_input[:80],
                "prediction": label,
                "confidence": confidence,
                "timestamp": record["timestamp_utc"],
                "evidence_id": record["evidence_id"],
                "attack_types": [c[0] for c in attack_types] if attack_types else []
            })
            st.session_state.last_single_record = record

    record = st.session_state.last_single_record
    if record and record.get("source") == "Single Scan":
        is_sqli = record["prediction"] == 1

        if is_sqli:
            st.markdown(f"""
            <div class="result-danger">
                <h3>⚠️ SQL INJECTION DETECTED</h3>
                <p><strong>Confidence:</strong> {record['confidence']:.1%}</p>
                <div class="confidence-container">
                    <div class="confidence-fill-danger" style="width: {record['confidence']*100:.1f}%"></div>
                </div>
                <p style="font-size: 0.85rem; color: #666; margin-top:10px;">
                    Evidence ID: {record['evidence_id']} | Payload Hash: {record['payload_sha256'][:16]}...
                </p>
            </div>
            """, unsafe_allow_html=True)

            if record.get("attack_types"):
                st.markdown("**🎯 Attack Classification:**")
                badges_html = ""
                for cat_name, cat_class in record["attack_types"]:
                    badge_class = f"attack-badge attack-badge-{cat_class}" if cat_class in ["obf", "union", "time", "stacked"] else "attack-badge"
                    badges_html += f'<span class="{badge_class}">{cat_name}</span>'
                st.markdown(badges_html, unsafe_allow_html=True)

            if record.get("severity"):
                sev, sev_color = record["severity"]
                st.markdown(f"""
                **⚡ Severity:** <span style="background:{sev_color};color:white;padding:3px 10px;border-radius:4px;font-weight:600;">{sev}</span>
                """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="result-safe">
                <h3>✅ NORMAL QUERY</h3>
                <p><strong>SQLi Confidence:</strong> {record['confidence']:.1%}</p>
                <div class="confidence-container">
                    <div class="confidence-fill-safe" style="width: {(1-record['confidence'])*100:.1f}%"></div>
                </div>
                <p style="font-size: 0.85rem; color: #666; margin-top:10px;">
                    Evidence ID: {record['evidence_id']} | Payload Hash: {record['payload_sha256'][:16]}...
                </p>
            </div>
            """, unsafe_allow_html=True)

        st.divider()
        col_rep, col_json = st.columns(2)
        with col_rep:
            report_html = generate_single_report(record, config)
            st.download_button(
                "📄 Download HTML Report",
                report_html,
                f"sqli_report_{record['evidence_id']}.html",
                "text/html",
                use_container_width=True,
                type="primary"
            )
        with col_json:
            st.download_button(
                "📥 Download Evidence JSON",
                json.dumps(record, indent=2),
                f"evidence_{record['evidence_id']}.json",
                "application/json",
                use_container_width=True
            )

        with st.expander("📄 View Full Forensic Evidence Record"):
            st.json(record)

    elif scan_btn:
        st.warning("Please enter a payload to scan.")

    st.divider()
    st.subheader("Quick Test Examples")
    st.caption("Copy any of these into the input above:")

    examples = {
        "Normal SELECT": "SELECT name, email FROM users WHERE id = 42",
        "Normal INSERT": "INSERT INTO orders (product, qty) VALUES ('laptop', 1)",
        "Classic SQLi": "' OR '1'='1' --",
        "UNION Attack": "admin' UNION SELECT username, password FROM users --",
        "Stacked Query": "1; DROP TABLE users; --",
        "URL Encoded": "1'%20OR%20'1'%3D'1",
        "Comment Obfuscated": "1'/**/oR/**/1=1--",
        "Time-based": "1' AND SLEEP(5) --",
    }
    for name, payload in examples.items():
        st.code(f"{name}:  {payload}", language=None)


# ── TAB 2: BATCH SCAN ──
with tab2:
    st.subheader("Batch Payload Analysis")
    st.caption("Upload a text file (one payload per line) or CSV file (with a 'payload' column).")

    uploaded_file = st.file_uploader(
        "Upload payloads file",
        type=["txt", "csv"],
    )

    if uploaded_file is not None:
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
            if "payload" not in df.columns:
                st.error("CSV must have a 'payload' column.")
                st.stop()
            payloads = df["payload"].dropna().astype(str).tolist()
        else:
            content = uploaded_file.read().decode("utf-8", errors="ignore")
            payloads = [line.strip() for line in content.split("\n") if line.strip()]

        st.info(f"Found **{len(payloads)}** payloads to scan.")

        if st.button("🚀 Scan All", type="primary"):
            progress_bar = st.progress(0)
            batch_records = []

            for i, payload in enumerate(payloads):
                label, confidence, prediction = predict_payload(
                    payload, model, tokenizer, MAX_LEN, THRESHOLD
                )
                attack_types = []
                severity = None
                if prediction == 1:
                    attack_types = classify_attack(payload)
                    severity = get_severity(attack_types)

                record = st.session_state.logger.log_detection(
                    payload=payload, prediction=prediction,
                    confidence=confidence, source=f"Batch: {uploaded_file.name}",
                    attack_types=attack_types, severity=severity
                )
                st.session_state.total_scans += 1
                if prediction == 1:
                    st.session_state.total_threats += 1
                batch_records.append(record)
                progress_bar.progress((i + 1) / len(payloads))

            st.session_state.last_batch_records = batch_records
            st.session_state.last_batch_source = uploaded_file.name

    if st.session_state.last_batch_records:
        batch_records = st.session_state.last_batch_records
        source_file = st.session_state.last_batch_source or "Batch"

        sqli_count = sum(1 for r in batch_records if r["prediction"] == 1)
        normal_count = len(batch_records) - sqli_count

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Scanned", len(batch_records))
        col2.metric("SQLi Detected", sqli_count)
        col3.metric("Normal", normal_count)
        rate = (sqli_count / len(batch_records) * 100) if batch_records else 0
        col4.metric("Detection Rate", f"{rate:.1f}%")

        attack_counter = {}
        for r in batch_records:
            if r["prediction"] == 1:
                for cat in r.get("attack_types", []):
                    attack_counter[cat[0]] = attack_counter.get(cat[0], 0) + 1

        if attack_counter:
            st.markdown("### 🎯 Attack Type Distribution")
            attack_df = pd.DataFrame(
                sorted(attack_counter.items(), key=lambda x: -x[1]),
                columns=["Attack Type", "Count"]
            )
            st.bar_chart(attack_df.set_index("Attack Type"))

        st.markdown("### Detailed Results")
        display_data = []
        for r in batch_records:
            attacks = ", ".join([c[0] for c in r.get("attack_types", [])]) or "-"
            sev = r["severity"][0] if r.get("severity") else "-"
            display_data.append({
                "Evidence ID": r["evidence_id"],
                "Payload": r["payload"][:80] + ("..." if len(r["payload"]) > 80 else ""),
                "Prediction": r["prediction_label"],
                "Attack Type": attacks,
                "Severity": sev,
                "Confidence": f"{r['confidence']:.4f}"
            })
        results_df = pd.DataFrame(display_data)
        st.dataframe(results_df, use_container_width=True, hide_index=True)

        st.divider()
        col_rep, col_csv, col_json = st.columns(3)
        with col_rep:
            report_html = generate_batch_report(batch_records, config, source_file)
            st.download_button(
                "📄 Download HTML Report",
                report_html,
                f"sqli_batch_report_{datetime.datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.html",
                "text/html",
                use_container_width=True,
                type="primary"
            )
        with col_csv:
            st.download_button(
                "📥 Download Results CSV",
                results_df.to_csv(index=False),
                "batch_scan_results.csv",
                "text/csv",
                use_container_width=True
            )
        with col_json:
            st.download_button(
                "📥 Download Evidence JSON",
                json.dumps(batch_records, indent=2),
                "batch_evidence.json",
                "application/json",
                use_container_width=True
            )


# ── TAB 3: FORENSIC LOG ──
with tab3:
    st.subheader("Forensic Evidence Log")
    st.caption("ISO/IEC 27037:2012 aligned evidence records with SHA-256 dual-layer hashing.")

    logger = st.session_state.logger

    if not logger.records:
        st.info("No evidence records yet. Scan some payloads to generate forensic logs.")
    else:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Records", len(logger.records))
        sqli_records = sum(1 for r in logger.records if r["prediction"] == 1)
        col2.metric("SQLi Detections", sqli_records)
        col3.metric("Normal", len(logger.records) - sqli_records)
        chain_ok = logger.verify_chain()
        col4.metric("Chain Integrity", "✅ INTACT" if chain_ok else "❌ BROKEN")

        st.divider()
        filter_option = st.radio(
            "Filter records:",
            ["All", "SQLi Only", "Normal Only"],
            horizontal=True
        )

        filtered = logger.records
        if filter_option == "SQLi Only":
            filtered = [r for r in logger.records if r["prediction"] == 1]
        elif filter_option == "Normal Only":
            filtered = [r for r in logger.records if r["prediction"] == 0]

        st.caption(f"Showing last 50 of {len(filtered)} records")

        for record in reversed(filtered[-50:]):
            status_icon = "🔴" if record["prediction"] == 1 else "🟢"
            attacks = ", ".join([c[0] for c in record.get("attack_types", [])]) if record.get("attack_types") else ""
            with st.expander(
                f"{status_icon} {record['evidence_id']} | "
                f"{record['prediction_label']} | "
                f"Conf: {record['confidence']:.4f} | "
                f"{record['timestamp_utc'][:19]}"
                f"{' | ' + attacks if attacks else ''}"
            ):
                col1, col2 = st.columns([2, 1])
                with col1:
                    st.markdown(f"**Payload:**")
                    st.code(record["payload"], language=None)
                    if record.get("attack_types"):
                        st.markdown("**Attack Types:** " + ", ".join([c[0] for c in record["attack_types"]]))
                    if record.get("severity"):
                        st.markdown(f"**Severity:** {record['severity'][0]}")
                with col2:
                    st.markdown(f"""
                    **Evidence ID:** `{record['evidence_id']}`  
                    **Timestamp:** `{record['timestamp_utc']}`  
                    **Prediction:** `{record['prediction_label']}`  
                    **Confidence:** `{record['confidence']:.6f}`  
                    **Source:** `{record['source']}`
                    """)
                st.markdown(f"""
                **Payload SHA-256:** `{record['payload_sha256']}`  
                **Record SHA-256:** `{record['record_sha256']}`  
                **Previous Hash:** `{record['previous_record_hash'][:32]}...`
                """)

        st.divider()
        col1, col2 = st.columns(2)
        with col1:
            log_data = logger.export_log()
            st.download_button(
                "📥 Export Forensic Log (JSON)",
                json.dumps(log_data, indent=2),
                "forensic_evidence_log.json",
                "application/json",
                use_container_width=True
            )
        with col2:
            if logger.records:
                log_df = pd.DataFrame(logger.records)
                st.download_button(
                    "📥 Export as CSV",
                    log_df.to_csv(index=False),
                    "forensic_evidence_log.csv",
                    "text/csv",
                    use_container_width=True
                )


# ── TAB 4: DASHBOARD ──
with tab4:
    st.subheader("Model Performance Dashboard")

    # Key differentiator box
    st.markdown(f"""
    <div class="differentiator-box">
        <h4>🎯 KEY DIFFERENTIATORS FROM EXISTING MODELS</h4>
        <p><strong>1. Low False Negative Rate ({TEST_METRICS['fnr']*100:.2f}%):</strong> Only {TEST_METRICS['fn']} out of {TEST_METRICS['fn']+TEST_METRICS['tp']} attacks were missed in benchmark testing. The model is tuned for attack containment, prioritising recall over false alarm reduction.</p>
        <p style="margin-top:8px;"><strong>2. Integrated Forensic Logging:</strong> Every detection generates an ISO/IEC 27037:2012 aligned evidence record with SHA-256 dual-layer cryptographic hashing : tamper-evident chain-of-custody built into the detection pipeline.</p>
    </div>
    """, unsafe_allow_html=True)

    # FNR/FPR highlighted
    st.markdown("### Error Rate Profile : Test Set")
    col_fnr, col_fpr = st.columns(2)
    with col_fnr:
        st.markdown(f"""
        <div class="fnr-highlight">
            <h2>{TEST_METRICS['fnr']*100:.2f}%</h2>
            <p>False Negative Rate</p>
            <p style="font-size:0.75rem;text-transform:none;letter-spacing:0;margin-top:8px;opacity:0.9;">
                Attacks that slipped through: {TEST_METRICS['fn']} / {TEST_METRICS['fn']+TEST_METRICS['tp']}
            </p>
        </div>
        """, unsafe_allow_html=True)
    with col_fpr:
        st.markdown(f"""
        <div class="fpr-highlight">
            <h2>{TEST_METRICS['fpr']*100:.2f}%</h2>
            <p>False Positive Rate</p>
            <p style="font-size:0.75rem;text-transform:none;letter-spacing:0;margin-top:8px;opacity:0.9;">
                Normal queries flagged: {TEST_METRICS['fp']} / {TEST_METRICS['fp']+TEST_METRICS['tn']}
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")

    # Full metrics grid
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", f"{TEST_METRICS['accuracy']*100:.2f}%")
    col2.metric("Precision (SQLi)", f"{TEST_METRICS['precision_sqli']*100:.2f}%")
    col3.metric("Recall (SQLi)", f"{TEST_METRICS['recall_sqli']*100:.2f}%")
    col4.metric("ROC-AUC", f"{TEST_METRICS['roc_auc']:.4f}")

    # Confusion matrix display
    st.markdown("### Confusion Matrix : Test Set")
    cm_df = pd.DataFrame({
        "Predicted Normal": [TEST_METRICS['tn'], TEST_METRICS['fn']],
        "Predicted SQLi": [TEST_METRICS['fp'], TEST_METRICS['tp']]
    }, index=["Actual Normal", "Actual SQLi"])
    st.dataframe(cm_df, use_container_width=True)

    st.divider()

    # Obfuscation set
    st.markdown("### Error Rate Profile : Obfuscation Set (Held-out)")
    col_fnr2, col_fpr2 = st.columns(2)
    with col_fnr2:
        st.markdown(f"""
        <div class="fnr-highlight" style="background:linear-gradient(135deg,#198754,#6c9a76);">
            <h2>{OBF_METRICS['fnr']*100:.2f}%</h2>
            <p>False Negative Rate</p>
            <p style="font-size:0.75rem;text-transform:none;letter-spacing:0;margin-top:8px;opacity:0.9;">
                Obfuscated attacks missed: {OBF_METRICS['fn']} / {OBF_METRICS['fn']+OBF_METRICS['tp']}
            </p>
        </div>
        """, unsafe_allow_html=True)
    with col_fpr2:
        st.markdown(f"""
        <div class="fpr-highlight" style="background:linear-gradient(135deg,#dc8a34,#e9b56a);">
            <h2>{OBF_METRICS['fpr']*100:.2f}%</h2>
            <p>False Positive Rate</p>
            <p style="font-size:0.75rem;text-transform:none;letter-spacing:0;margin-top:8px;opacity:0.9;">
                Normal queries flagged: {OBF_METRICS['fp']} / {OBF_METRICS['fp']+OBF_METRICS['tn']}
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Accuracy", f"{OBF_METRICS['accuracy']*100:.2f}%")
    col2.metric("Precision (SQLi)", f"{OBF_METRICS['precision_sqli']*100:.2f}%")
    col3.metric("Recall (SQLi)", f"{OBF_METRICS['recall_sqli']*100:.2f}%")
    col4.metric("ROC-AUC", f"{OBF_METRICS['roc_auc']:.4f}")

    st.markdown("### Confusion Matrix : Obfuscation Set")
    cm_obf_df = pd.DataFrame({
        "Predicted Normal": [OBF_METRICS['tn'], OBF_METRICS['fn']],
        "Predicted SQLi": [OBF_METRICS['fp'], OBF_METRICS['tp']]
    }, index=["Actual Normal", "Actual SQLi"])
    st.dataframe(cm_obf_df, use_container_width=True)

    st.divider()

    # Model config
    if config:
        st.markdown("### Model Configuration")
        conf_col1, conf_col2 = st.columns(2)
        with conf_col1:
            st.markdown(f"""
            | Parameter | Value |
            |---|---|
            | Max Sequence Length | {config.get('max_len', 'N/A')} |
            | Vocabulary Size | {config.get('vocab_size', 'N/A')} |
            | Embedding Dimension | {config.get('embedding_dim', 'N/A')} |
            | LSTM Units | {config.get('lstm_units', 'N/A')} |
            """)
        with conf_col2:
            st.markdown(f"""
            | Parameter | Value |
            |---|---|
            | Dropout Rate | {config.get('dropout_rate', 'N/A')} |
            | Learning Rate | {config.get('learning_rate', 'N/A')} |
            | Batch Size | {config.get('batch_size', 'N/A')} |
            | Epochs Trained | {config.get('epochs_trained', 'N/A')} |
            """)

    st.divider()
    st.markdown("### Current Session Analysis")

    if st.session_state.scan_history:
        history_df = pd.DataFrame(st.session_state.scan_history)
        col1, col2, col3 = st.columns(3)
        total = len(history_df)
        threats = sum(1 for _, r in history_df.iterrows() if r["prediction"] == "SQLi")
        col1.metric("Total Scans", total)
        col2.metric("Threats Detected", threats)
        col3.metric("Detection Rate", f"{threats/total*100:.1f}%" if total > 0 else "0%")

        all_attacks = []
        for row in st.session_state.scan_history:
            all_attacks.extend(row.get("attack_types", []))
        if all_attacks:
            st.markdown("### Attack Type Distribution (Session)")
            attack_series = pd.Series(all_attacks).value_counts()
            st.bar_chart(attack_series)

        st.markdown("### Scan History")
        display_df = history_df[["evidence_id", "payload", "prediction", "confidence", "timestamp"]].copy()
        display_df.columns = ["Evidence ID", "Payload", "Prediction", "Confidence", "Timestamp"]
        display_df = display_df.iloc[::-1]
        st.dataframe(display_df, use_container_width=True, hide_index=True)
    else:
        st.info("No scans performed in this session yet.")


# ============================================================
# FOOTER
# ============================================================
st.divider()
st.markdown("""
<div style="text-align: center; color: #999; font-size: 0.8rem; padding: 0.5rem 0;">
    AI-Based SQL Injection Detection System<br>
    Mokshita Chugh<br>
    ISO/IEC 27037:2012 Compliant Forensic Evidence Logging
</div>
""", unsafe_allow_html=True)
