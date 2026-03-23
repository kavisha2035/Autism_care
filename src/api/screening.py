"""
api/screening.py
Screening endpoint — orchestrates all four agents and returns
a complete clinical risk report with therapy plan.
"""

import uuid
import numpy as np
from datetime import datetime
from fastapi import APIRouter, HTTPException, Depends
from loguru import logger

from src.schemas.models import (
    ScreeningRequest, RiskReport, RiskLevel, UserRole
)
from src.api.auth import get_current_user, require_role
from src.db.database import patients, sessions, reports

router = APIRouter(prefix="/screening", tags=["Screening"])


def _build_caregiver_features(caregiver_input) -> np.ndarray:
    feat = (
        caregiver_input.mchat_scores
        + caregiver_input.sensory_scores
        + caregiver_input.behavior_scores
    )
    arr = np.array(feat, dtype=np.float32)
    arr = np.pad(arr, (0, max(0, 50 - len(arr))))[:50]
    return np.clip(arr, 0.0, 1.0)


def _build_flags(risk_score: float, gaze: np.ndarray,
                 eeg: np.ndarray, caregiver: np.ndarray) -> list:
    flags = []
    if caregiver[:20].mean() > 0.6:
        flags.append("Elevated M-CHAT-R concern score")
    if caregiver[20:34].mean() > 0.6:
        flags.append("Significant sensory processing differences reported")
    if caregiver[34:].mean() > 0.6:
        flags.append("High repetitive behavior frequency reported")
    if gaze is not None and gaze[:6].mean() < 0.35:
        flags.append("Reduced gaze duration detected in video analysis")
    if eeg is not None and eeg[19:38].mean() > 0.65:
        flags.append("Elevated theta power detected in EEG (frontal channels)")
    if risk_score > 0.85:
        flags.append("Multiple high-confidence risk indicators present")
    return flags if flags else ["No specific flags — continue routine monitoring"]


@router.post("/screen", response_model=RiskReport)
async def run_screening(
    req: ScreeningRequest,
    current_user: dict = Depends(require_role(UserRole.CLINICIAN, UserRole.ADMIN))
):
    """
    Run the full screening pipeline for a patient.
    Accepts caregiver input (required) + optional gaze/EEG features.
    Returns a complete risk report from the fusion model.
    """
    # Verify patient exists
    patient = await patients().find_one({"patient_id": req.patient_id})
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")

    # ── Build feature vectors ──────────────────────────────────
    caregiver_feat = _build_caregiver_features(req.caregiver_input)

    if req.gaze_features:
        gaze_feat = np.array(req.gaze_features, dtype=np.float32)
        gaze_feat = np.pad(gaze_feat, (0, max(0, 30 - len(gaze_feat))))[:30]
        gaze_available = True
    else:
        gaze_feat = np.zeros(30, dtype=np.float32)
        gaze_available = False

    if req.eeg_features:
        eeg_feat = np.array(req.eeg_features, dtype=np.float32)
        eeg_feat = np.pad(eeg_feat, (0, max(0, 114 - len(eeg_feat))))[:114]
        eeg_available = True
    else:
        eeg_feat = np.zeros(114, dtype=np.float32)
        eeg_available = False

    # ── Run inference via agent orchestrator ──────────────────
    from src.agents.orchestrator import run_screening_agents
    agent_result = await run_screening_agents(
        patient_id=req.patient_id,
        gaze_feat=gaze_feat,
        eeg_feat=eeg_feat,
        caregiver_feat=caregiver_feat,
        gaze_available=gaze_available,
        eeg_available=eeg_available,
    )

    # ── Build risk report ─────────────────────────────────────
    session_id = f"SS-{uuid.uuid4().hex[:8].upper()}"
    risk_score  = agent_result["risk_score"]
    risk_level  = agent_result["risk_level"]
    flags       = _build_flags(risk_score, gaze_feat, eeg_feat, caregiver_feat)

    if risk_level == "HIGH":
        recommendation = "Urgent referral to developmental pediatrician. Initiate early intervention pathway."
    elif risk_level == "MEDIUM":
        recommendation = "Refer for specialist developmental assessment within 4–6 weeks."
    else:
        recommendation = "Routine developmental monitoring. Re-screen at next scheduled visit."

    report_doc = {
        "session_id":       session_id,
        "patient_id":       req.patient_id,
        "risk_score":       risk_score,
        "risk_level":       risk_level,
        "confidence":       agent_result.get("confidence", "HIGH"),
        "recommendation":   recommendation,
        "modality_weights": agent_result.get("modality_weights", {}),
        "flags":            flags,
        "caregiver_notes":  req.caregiver_input.additional_notes,
        "clinician_id":     current_user["email"],
        "created_at":       datetime.utcnow(),
        "note": "Decision-support tool only. Final diagnosis requires specialist evaluation."
    }

    # Persist to DB
    await reports().insert_one(report_doc.copy())
    await sessions().insert_one({
        "session_id":   session_id,
        "patient_id":   req.patient_id,
        "risk_level":   risk_level,
        "risk_score":   risk_score,
        "created_at":   datetime.utcnow(),
        "clinician_id": current_user["email"],
    })
    # Update patient risk level
    await patients().update_one(
        {"patient_id": req.patient_id},
        {"$set": {"risk_level": risk_level, "last_screened": datetime.utcnow()}}
    )

    logger.info(f"Screening complete: {req.patient_id} → {risk_level} ({risk_score:.4f})")

    return RiskReport(
        patient_id=req.patient_id,
        session_id=session_id,
        risk_score=round(risk_score, 4),
        risk_level=RiskLevel(risk_level),
        confidence=report_doc["confidence"],
        recommendation=recommendation,
        modality_weights=agent_result.get("modality_weights", {}),
        flags=flags,
        created_at=report_doc["created_at"],
        note=report_doc["note"]
    )


@router.get("/reports/{patient_id}")
async def get_patient_reports(
    patient_id: str,
    current_user: dict = Depends(get_current_user)
):
    cursor = reports().find(
        {"patient_id": patient_id}, sort=[("created_at", -1)]
    ).limit(20)
    docs = await cursor.to_list(20)
    return [
        {k: str(v) if k == "_id" else v for k, v in doc.items()}
        for doc in docs
    ]