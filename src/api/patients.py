"""
api/patients.py
Patient management endpoints: create, list, get, update.
"""

import uuid
from datetime import datetime
from fastapi import APIRouter, HTTPException, Depends
from loguru import logger

from src.schemas.models import PatientCreate, PatientOut, PatientList, UserRole
from src.api.auth import get_current_user, require_role
from src.db.database import patients, sessions, therapy_plans, progress_logs

router = APIRouter(prefix="/patients", tags=["Patients"])


def _calc_age_months(dob_str: str) -> int:
    try:
        dob   = datetime.strptime(dob_str, "%Y-%m-%d")
        today = datetime.utcnow()
        return (today.year - dob.year) * 12 + (today.month - dob.month)
    except Exception:
        return 0


@router.post("/", response_model=PatientOut, status_code=201)
async def create_patient(
    data: PatientCreate,
    current_user: dict = Depends(require_role(UserRole.CLINICIAN, UserRole.ADMIN))
):
    patient_id = f"PT-{uuid.uuid4().hex[:8].upper()}"
    doc = {
        "patient_id":    patient_id,
        "first_name":    data.first_name,
        "last_name":     data.last_name,
        "date_of_birth": data.date_of_birth,
        "gender":        data.gender,
        "guardian_name": data.guardian_name,
        "guardian_email": data.guardian_email,
        "guardian_phone": data.guardian_phone,
        "notes":         data.notes,
        "risk_level":    None,
        "created_at":    datetime.utcnow(),
        "created_by":    current_user["email"],
    }
    await patients().insert_one(doc)
    logger.info(f"Patient created: {patient_id}")
    return PatientOut(
        patient_id=patient_id,
        first_name=data.first_name,
        last_name=data.last_name,
        date_of_birth=data.date_of_birth,
        gender=data.gender,
        guardian_name=data.guardian_name,
        age_months=_calc_age_months(data.date_of_birth),
        risk_level=None,
        created_at=doc["created_at"]
    )


@router.get("/", response_model=PatientList)
async def list_patients(
    skip: int = 0,
    limit: int = 50,
    current_user: dict = Depends(get_current_user)
):
    cursor = patients().find({}).skip(skip).limit(limit).sort("created_at", -1)
    docs   = await cursor.to_list(length=limit)
    total  = await patients().count_documents({})
    result = []
    for d in docs:
        result.append(PatientOut(
            patient_id=d["patient_id"],
            first_name=d["first_name"],
            last_name=d["last_name"],
            date_of_birth=d["date_of_birth"],
            gender=d.get("gender"),
            guardian_name=d["guardian_name"],
            age_months=_calc_age_months(d["date_of_birth"]),
            risk_level=d.get("risk_level"),
            created_at=d["created_at"]
        ))
    return PatientList(patients=result, total=total)


@router.get("/{patient_id}", response_model=PatientOut)
async def get_patient(
    patient_id: str,
    current_user: dict = Depends(get_current_user)
):
    doc = await patients().find_one({"patient_id": patient_id})
    if not doc:
        raise HTTPException(status_code=404, detail="Patient not found")
    return PatientOut(
        patient_id=doc["patient_id"],
        first_name=doc["first_name"],
        last_name=doc["last_name"],
        date_of_birth=doc["date_of_birth"],
        gender=doc.get("gender"),
        guardian_name=doc["guardian_name"],
        age_months=_calc_age_months(doc["date_of_birth"]),
        risk_level=doc.get("risk_level"),
        created_at=doc["created_at"]
    )


@router.get("/{patient_id}/summary")
async def get_patient_summary(
    patient_id: str,
    current_user: dict = Depends(get_current_user)
):
    """Full patient summary: patient info + latest session + therapy plan + recent progress."""
    doc = await patients().find_one({"patient_id": patient_id})
    if not doc:
        raise HTTPException(status_code=404, detail="Patient not found")

    latest_session = await sessions().find_one(
        {"patient_id": patient_id}, sort=[("created_at", -1)]
    )
    latest_plan = await therapy_plans().find_one(
        {"patient_id": patient_id}, sort=[("created_at", -1)]
    )
    recent_logs = await progress_logs().find(
        {"patient_id": patient_id}
    ).sort("date", -1).limit(5).to_list(5)

    return {
        "patient": {k: str(v) if k == "_id" else v for k, v in doc.items()},
        "latest_session": {k: str(v) if k in ("_id",) else v
                          for k, v in (latest_session or {}).items()},
        "therapy_plan":   {k: str(v) if k in ("_id",) else v
                          for k, v in (latest_plan or {}).items()},
        "recent_progress": [
            {k: str(v) if k in ("_id",) else v for k, v in log.items()}
            for log in recent_logs
        ]
    }