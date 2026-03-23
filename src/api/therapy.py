"""
api/therapy.py
Therapy plan and progress log endpoints.
"""

import uuid
from datetime import datetime
from fastapi import APIRouter, HTTPException, Depends
from loguru import logger

from src.schemas.models import (
    TherapyPlanCreate, TherapyPlanOut, ProgressLogCreate, ProgressLogOut, UserRole
)
from src.api.auth import get_current_user, require_role
from src.db.database import therapy_plans, progress_logs, patients

router = APIRouter(prefix="/therapy", tags=["Therapy"])


@router.post("/plans", response_model=TherapyPlanOut, status_code=201)
async def create_therapy_plan(
    data: TherapyPlanCreate,
    current_user: dict = Depends(require_role(UserRole.CLINICIAN, UserRole.THERAPIST, UserRole.ADMIN))
):
    patient = await patients().find_one({"patient_id": data.patient_id})
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")

    plan_id = f"TP-{uuid.uuid4().hex[:8].upper()}"
    doc = {
        "plan_id":    plan_id,
        "patient_id": data.patient_id,
        "goals":      [g.model_dump() for g in data.goals],
        "start_date": data.start_date,
        "review_date": data.review_date,
        "notes":      data.notes,
        "created_at": datetime.utcnow(),
        "created_by": current_user["email"],
    }
    await therapy_plans().insert_one(doc)
    logger.info(f"Therapy plan created: {plan_id} for {data.patient_id}")
    return TherapyPlanOut(**{k: v for k, v in doc.items() if k != "_id"})


@router.get("/plans/{patient_id}")
async def get_therapy_plans(
    patient_id: str,
    current_user: dict = Depends(get_current_user)
):
    cursor = therapy_plans().find({"patient_id": patient_id}).sort("created_at", -1)
    docs   = await cursor.to_list(10)
    return [{k: str(v) if k == "_id" else v for k, v in d.items()} for d in docs]


@router.post("/progress", response_model=ProgressLogOut, status_code=201)
async def log_progress(
    data: ProgressLogCreate,
    current_user: dict = Depends(require_role(UserRole.THERAPIST, UserRole.CLINICIAN, UserRole.ADMIN))
):
    log_id = f"PL-{uuid.uuid4().hex[:8].upper()}"
    doc = {
        "log_id":     log_id,
        "patient_id": data.patient_id,
        "date":       data.date,
        "entries":    [e.model_dump() for e in data.entries],
        "session_duration_mins": data.session_duration_mins,
        "therapist_notes": data.therapist_notes,
        "logged_by":  current_user["email"],
        "created_at": datetime.utcnow(),
    }
    await progress_logs().insert_one(doc)
    return ProgressLogOut(**{k: v for k, v in doc.items() if k != "_id"})


@router.get("/progress/{patient_id}")
async def get_progress(
    patient_id: str,
    limit: int = 20,
    current_user: dict = Depends(get_current_user)
):
    cursor = progress_logs().find({"patient_id": patient_id}).sort("date", -1).limit(limit)
    docs   = await cursor.to_list(limit)
    return [{k: str(v) if k == "_id" else v for k, v in d.items()} for d in docs]


@router.get("/agent/plan/{patient_id}")
async def get_ai_therapy_plan(
    patient_id: str,
    current_user: dict = Depends(require_role(UserRole.CLINICIAN, UserRole.THERAPIST, UserRole.ADMIN))
):
    """Generate a fresh AI therapy plan for a patient using the TherapyPlannerAgent."""
    from src.agents.orchestrator import therapy_planner_agent
    from src.db.database import patients as patients_col, reports as reports_col
    import numpy as np

    patient = await patients_col().find_one({"patient_id": patient_id})
    if not patient:
        raise HTTPException(status_code=404, detail="Patient not found")

    # Get latest report for features
    latest_report = await reports_col().find_one(
        {"patient_id": patient_id}, sort=[("created_at", -1)]
    )
    risk_level = latest_report.get("risk_level", "MEDIUM") if latest_report else "MEDIUM"

    # Approximate age
    from src.api.patients import _calc_age_months
    age_months = _calc_age_months(patient.get("date_of_birth", "2022-01-01"))

    # Use neutral caregiver features if no real ones available
    caregiver_feat = np.full(50, 0.5, dtype=np.float32)

    plan = await therapy_planner_agent(patient_id, risk_level, age_months, caregiver_feat)
    return {"patient_id": patient_id, "generated_at": datetime.utcnow().isoformat(), "plan": plan}