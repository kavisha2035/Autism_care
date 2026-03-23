"""
agents/orchestrator.py

Coordinates all four agents:
  1. ScreeningAgent      — runs ML fusion model, produces risk score
  2. ClinicalSupportAgent — generates evidence summary for clinician
  3. TherapyPlannerAgent  — creates personalised therapy goals
  4. MonitorAgent         — checks for regressions, raises alerts

Each agent can use the LLM for language generation and the ML
models for numeric inference. They communicate via a shared
context dict that is built up sequentially.
"""

import os
import json
import numpy as np
import torch
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional
from loguru import logger
from dotenv import load_dotenv

load_dotenv()

# ── ML model loader (lazy singleton) ──────────────────────────

_fusion_model = None

def _get_fusion_model():
    global _fusion_model
    if _fusion_model is not None:
        return _fusion_model

    from src.models.fusion_model import build_fusion_model
    from src.utils.helpers import load_config
    cfg = load_config("config.yaml")
    model = build_fusion_model(cfg)
    model_path = Path(cfg["paths"]["models"]) / "fusion_best.pt"
    if model_path.exists():
        ckpt = torch.load(str(model_path), map_location="cpu")
        model.load_state_dict(ckpt["model_state_dict"])
        logger.info("Fusion model loaded for inference.")
    else:
        logger.warning("No trained fusion model found — using random weights.")
    model.eval()
    _fusion_model = model
    return model


# ── LLM helper ────────────────────────────────────────────────

async def _llm_complete(system_prompt: str, user_prompt: str) -> str:
    """
    Call the configured LLM. Falls back to a rule-based response
    if no API key is set (so the app still works without OpenAI).
    """
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key or api_key == "your-openai-api-key-here":
        return _rule_based_fallback(user_prompt)

    try:
        from openai import AsyncOpenAI
        client = AsyncOpenAI(api_key=api_key)
        model  = os.getenv("LLM_MODEL", "gpt-4o-mini")
        resp   = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_prompt},
            ],
            max_tokens=800,
            temperature=0.3,
            response_format={"type": "json_object"},
        )
        return resp.choices[0].message.content
    except Exception as e:
        logger.error(f"LLM call failed: {e}")
        return _rule_based_fallback(user_prompt)


def _rule_based_fallback(prompt: str) -> str:
    """Simple rule-based fallback when no LLM is available."""
    return json.dumps({
        "summary": "AI language model unavailable. Showing rule-based output.",
        "details": "Please set OPENAI_API_KEY in .env for full AI-generated narratives.",
        "goals": [],
        "evidence": [],
        "next_steps": ["Configure LLM API key for detailed recommendations."]
    })


# ─────────────────────────────────────────────────────────────
# AGENT 1: SCREENING AGENT
# ─────────────────────────────────────────────────────────────

async def screening_agent(
    patient_id: str,
    gaze_feat: np.ndarray,
    eeg_feat: np.ndarray,
    caregiver_feat: np.ndarray,
    gaze_available: bool,
    eeg_available: bool,
) -> Dict[str, Any]:
    """
    Runs ML inference and produces a structured risk score.
    Applies modality dropout correction when modalities are missing.
    """
    model = _get_fusion_model()

    gaze_t      = torch.tensor(gaze_feat,      dtype=torch.float32).unsqueeze(0)
    eeg_t       = torch.tensor(eeg_feat,       dtype=torch.float32).unsqueeze(0)
    caregiver_t = torch.tensor(caregiver_feat, dtype=torch.float32).unsqueeze(0)

    gaze_mask      = torch.tensor([gaze_available])
    eeg_mask       = torch.tensor([eeg_available])
    caregiver_mask = torch.tensor([True])

    with torch.no_grad():
        proba      = model.predict_proba(gaze_t, eeg_t, caregiver_t,
                                         gaze_mask=gaze_mask,
                                         eeg_mask=eeg_mask,
                                         caregiver_mask=caregiver_mask)
        risk_score = float(proba[0, 1])
        explanation = model.get_explanation()

    # Determine risk level
    if risk_score >= 0.7:
        risk_level = "HIGH"
        confidence = "HIGH"
    elif risk_score >= 0.3:
        risk_level = "MEDIUM"
        confidence = "MEDIUM" if gaze_available and eeg_available else "REVIEW RECOMMENDED"
    else:
        risk_level = "LOW"
        confidence = "HIGH"

    logger.info(f"[ScreeningAgent] {patient_id}: score={risk_score:.4f} level={risk_level}")

    return {
        "risk_score":      risk_score,
        "risk_level":      risk_level,
        "confidence":      confidence,
        "modality_weights": explanation,
        "modalities_used": {
            "gaze":      gaze_available,
            "eeg":       eeg_available,
            "caregiver": True,
        }
    }


# ─────────────────────────────────────────────────────────────
# AGENT 2: CLINICAL SUPPORT AGENT
# ─────────────────────────────────────────────────────────────

async def clinical_support_agent(
    patient_id: str,
    screening_result: Dict,
    caregiver_feat: np.ndarray,
    patient_age_months: int = 24,
) -> Dict[str, Any]:
    """
    Generates an evidence-based clinical summary for the neurologist.
    Highlights key behavioral flags and differential considerations.
    """
    risk_score = screening_result["risk_score"]
    risk_level = screening_result["risk_level"]
    mchat_mean = float(caregiver_feat[:20].mean())
    sensory_mean = float(caregiver_feat[20:34].mean())
    behavior_mean = float(caregiver_feat[34:].mean())

    system_prompt = """You are a clinical decision support AI for autism spectrum disorder (ASD).
Your role is to summarise screening findings for a developmental pediatrician.
You do NOT make diagnoses. You present evidence and suggest next steps.
Always respond in JSON with keys: summary, evidence (list), differential (list),
recommended_assessments (list), next_steps (list)."""

    user_prompt = f"""Patient ID: {patient_id}
Age: {patient_age_months} months
ASD Risk Score: {risk_score:.3f} ({risk_level})
M-CHAT-R concern mean: {mchat_mean:.2f}/1.0
Sensory processing concern mean: {sensory_mean:.2f}/1.0
Repetitive behavior concern mean: {behavior_mean:.2f}/1.0
Gaze analysis available: {screening_result['modalities_used']['gaze']}
EEG analysis available: {screening_result['modalities_used']['eeg']}

Provide a clinical summary with:
1. A 2-3 sentence summary for the clinician
2. 3-5 key evidence points from the screening data
3. 2-3 differential conditions to consider
4. Recommended formal assessments (e.g. ADOS-2, ADI-R)
5. Immediate next steps"""

    raw = await _llm_complete(system_prompt, user_prompt)
    try:
        parsed = json.loads(raw)
    except Exception:
        parsed = {"summary": raw, "evidence": [], "differential": [],
                  "recommended_assessments": [], "next_steps": []}

    logger.info(f"[ClinicalSupportAgent] Summary generated for {patient_id}")
    return parsed


# ─────────────────────────────────────────────────────────────
# AGENT 3: THERAPY PLANNER AGENT
# ─────────────────────────────────────────────────────────────

async def therapy_planner_agent(
    patient_id: str,
    risk_level: str,
    patient_age_months: int,
    caregiver_feat: np.ndarray,
) -> Dict[str, Any]:
    """
    Generates a personalised therapy plan with SMART goals.
    Plans are grounded in ESDM and evidence-based intervention models.
    """
    mchat_mean   = float(caregiver_feat[:20].mean())
    sensory_mean = float(caregiver_feat[20:34].mean())
    behavior_mean = float(caregiver_feat[34:].mean())

    # Determine priority domains from feature means
    domains = []
    if mchat_mean > 0.5:
        domains.append("social communication")
    if sensory_mean > 0.5:
        domains.append("sensory processing")
    if behavior_mean > 0.5:
        domains.append("behavior regulation")
    if not domains:
        domains = ["general developmental support"]

    system_prompt = """You are an autism therapy planning specialist.
Create evidence-based, personalised therapy plans following the Early Start Denver Model (ESDM).
Respond in JSON with keys: plan_summary (string), goals (list of objects with:
  goal_id, domain, description, target, frequency, duration, priority 1-5),
schedule (object with weekly_hours and session_breakdown),
resources (list of recommended resources/tools)."""

    user_prompt = f"""Patient ID: {patient_id}
Age: {patient_age_months} months
Risk level: {risk_level}
Priority domains identified: {', '.join(domains)}
M-CHAT concern: {mchat_mean:.2f}, Sensory: {sensory_mean:.2f}, Behavior: {behavior_mean:.2f}

Create a 3-month therapy plan with:
- 4-6 SMART therapy goals covering the priority domains
- Recommended therapy frequency and duration
- A weekly schedule breakdown
- Parent/caregiver home activities
- Recommended tools and resources"""

    raw = await _llm_complete(system_prompt, user_prompt)
    try:
        parsed = json.loads(raw)
    except Exception:
        parsed = {
            "plan_summary": raw,
            "goals": [],
            "schedule": {"weekly_hours": 10, "session_breakdown": {}},
            "resources": []
        }

    logger.info(f"[TherapyPlannerAgent] Plan created for {patient_id}")
    return parsed


# ─────────────────────────────────────────────────────────────
# AGENT 4: MONITOR AGENT
# ─────────────────────────────────────────────────────────────

async def monitor_agent(
    patient_id: str,
    current_risk_score: float,
    db=None
) -> Dict[str, Any]:
    """
    Checks for regression by comparing current risk score to historical sessions.
    Returns an alert if deterioration detected.
    """
    alert_level = "INFO"
    message     = "No significant change detected."
    regression_areas = []

    if db is not None:
        try:
            from src.db.database import sessions as sessions_col
            prev_sessions = await sessions_col().find(
                {"patient_id": patient_id}
            ).sort("created_at", -1).skip(1).limit(5).to_list(5)

            if prev_sessions:
                prev_scores = [s.get("risk_score", 0.5) for s in prev_sessions]
                avg_prev    = sum(prev_scores) / len(prev_scores)
                delta       = current_risk_score - avg_prev

                if delta > 0.15:
                    alert_level = "WARNING"
                    message = f"Risk score increased by {delta:.2f} since last sessions. Review therapy plan."
                    regression_areas = ["risk_trajectory"]
                elif delta > 0.30:
                    alert_level = "CRITICAL"
                    message = f"Significant risk increase ({delta:.2f}). Urgent clinical review recommended."
                    regression_areas = ["risk_trajectory", "urgent_review"]
                elif delta < -0.15:
                    alert_level = "INFO"
                    message = f"Positive progress: risk score reduced by {abs(delta):.2f}."
        except Exception as e:
            logger.error(f"MonitorAgent DB error: {e}")

    logger.info(f"[MonitorAgent] {patient_id}: {alert_level} — {message}")
    return {
        "alert_level":       alert_level,
        "message":           message,
        "regression_areas":  regression_areas,
        "recommended_action": "No action required." if alert_level == "INFO"
                              else "Review with clinical team at next session."
    }


# ─────────────────────────────────────────────────────────────
# ORCHESTRATOR
# ─────────────────────────────────────────────────────────────

async def run_screening_agents(
    patient_id: str,
    gaze_feat: np.ndarray,
    eeg_feat: np.ndarray,
    caregiver_feat: np.ndarray,
    gaze_available: bool = False,
    eeg_available: bool = False,
    patient_age_months: int = 24,
    db=None,
) -> Dict[str, Any]:
    """
    Run all four agents in sequence and return a unified context dict.
    """
    logger.info(f"Orchestrator: starting agent pipeline for {patient_id}")
    context = {"patient_id": patient_id, "started_at": datetime.utcnow().isoformat()}

    # Agent 1: Screening
    screening = await screening_agent(
        patient_id, gaze_feat, eeg_feat, caregiver_feat,
        gaze_available, eeg_available
    )
    context.update(screening)

    # Agent 2: Clinical support (run async)
    clinical = await clinical_support_agent(
        patient_id, screening, caregiver_feat, patient_age_months
    )
    context["clinical_summary"] = clinical

    # Agent 3: Therapy plan
    therapy = await therapy_planner_agent(
        patient_id, screening["risk_level"], patient_age_months, caregiver_feat
    )
    context["therapy_plan"] = therapy

    # Agent 4: Monitor
    monitor = await monitor_agent(patient_id, screening["risk_score"], db)
    context["monitor"] = monitor

    context["completed_at"] = datetime.utcnow().isoformat()
    logger.info(f"Orchestrator: all agents complete for {patient_id}")
    return context