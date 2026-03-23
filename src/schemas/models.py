"""
schemas/models.py
All Pydantic request/response schemas used across the API.
"""

from pydantic import BaseModel, EmailStr, Field
from typing import Optional, List, Dict, Any
from datetime import datetime
from enum import Enum


# ─────────────────────────────────────────────────────────────
# ENUMS
# ─────────────────────────────────────────────────────────────

class RiskLevel(str, Enum):
    LOW    = "LOW"
    MEDIUM = "MEDIUM"
    HIGH   = "HIGH"

class UserRole(str, Enum):
    CLINICIAN  = "clinician"
    THERAPIST  = "therapist"
    PARENT     = "parent"
    ADMIN      = "admin"

class TherapyType(str, Enum):
    SPEECH         = "speech"
    OCCUPATIONAL   = "occupational"
    PHYSIOTHERAPY  = "physiotherapy"
    BEHAVIORAL     = "behavioral"
    SOCIAL         = "social"


# ─────────────────────────────────────────────────────────────
# AUTH
# ─────────────────────────────────────────────────────────────

class UserCreate(BaseModel):
    email:    EmailStr
    password: str = Field(min_length=8)
    name:     str
    role:     UserRole

class UserLogin(BaseModel):
    email:    EmailStr
    password: str

class Token(BaseModel):
    access_token: str
    token_type:   str = "bearer"
    role:         UserRole
    name:         str

class UserOut(BaseModel):
    id:    str
    email: EmailStr
    name:  str
    role:  UserRole


# ─────────────────────────────────────────────────────────────
# PATIENT
# ─────────────────────────────────────────────────────────────

class PatientCreate(BaseModel):
    first_name:   str
    last_name:    str
    date_of_birth: str            # ISO date string YYYY-MM-DD
    gender:       Optional[str]
    guardian_name: str
    guardian_email: Optional[EmailStr]
    guardian_phone: Optional[str]
    notes:        Optional[str]

class PatientOut(BaseModel):
    patient_id:    str
    first_name:    str
    last_name:     str
    date_of_birth: str
    gender:        Optional[str]
    guardian_name: str
    age_months:    Optional[int]
    risk_level:    Optional[RiskLevel]
    created_at:    datetime

class PatientList(BaseModel):
    patients: List[PatientOut]
    total:    int


# ─────────────────────────────────────────────────────────────
# SCREENING SESSION
# ─────────────────────────────────────────────────────────────

class CaregiverInput(BaseModel):
    """M-CHAT-R/F style questionnaire inputs (0–1 normalised)."""
    mchat_scores:   List[float] = Field(default_factory=lambda: [0.0]*20)
    sensory_scores: List[float] = Field(default_factory=lambda: [0.0]*14)
    behavior_scores: List[float] = Field(default_factory=lambda: [0.0]*16)
    additional_notes: Optional[str]

class ScreeningRequest(BaseModel):
    patient_id:     str
    caregiver_input: CaregiverInput
    # Feature vectors (optional — populated by pipeline, not by UI directly)
    gaze_features:  Optional[List[float]]       # 30-dim
    eeg_features:   Optional[List[float]]        # 114-dim

class RiskReport(BaseModel):
    patient_id:        str
    session_id:        str
    risk_score:        float
    risk_level:        RiskLevel
    confidence:        str
    recommendation:    str
    modality_weights:  Dict[str, float]
    flags:             List[str]             # specific behavioral flags
    created_at:        datetime
    note:              str

class SessionOut(BaseModel):
    session_id:   str
    patient_id:   str
    risk_level:   Optional[RiskLevel]
    risk_score:   Optional[float]
    created_at:   datetime
    clinician_id: Optional[str]


# ─────────────────────────────────────────────────────────────
# THERAPY PLAN
# ─────────────────────────────────────────────────────────────

class TherapyGoal(BaseModel):
    goal_id:     str
    domain:      TherapyType
    description: str
    target:      str                  # measurable target
    frequency:   str                  # e.g. "3x per week"
    duration:    str                  # e.g. "20 mins per session"
    priority:    int = Field(ge=1, le=5)

class TherapyPlanCreate(BaseModel):
    patient_id:   str
    goals:        List[TherapyGoal]
    start_date:   str
    review_date:  str
    notes:        Optional[str]

class TherapyPlanOut(BaseModel):
    plan_id:      str
    patient_id:   str
    goals:        List[TherapyGoal]
    start_date:   str
    review_date:  str
    created_at:   datetime
    created_by:   str


# ─────────────────────────────────────────────────────────────
# PROGRESS LOG
# ─────────────────────────────────────────────────────────────

class ProgressEntry(BaseModel):
    goal_id:     str
    score:       float = Field(ge=0.0, le=1.0)    # 0=no progress, 1=achieved
    notes:       Optional[str]
    observed_by: str

class ProgressLogCreate(BaseModel):
    patient_id: str
    date:       str
    entries:    List[ProgressEntry]
    session_duration_mins: Optional[int]
    therapist_notes: Optional[str]

class ProgressLogOut(BaseModel):
    log_id:     str
    patient_id: str
    date:       str
    entries:    List[ProgressEntry]
    created_at: datetime


# ─────────────────────────────────────────────────────────────
# AGENT RESPONSES
# ─────────────────────────────────────────────────────────────

class AgentResponse(BaseModel):
    agent:      str
    status:     str
    summary:    str
    details:    Optional[Dict[str, Any]]
    actions:    Optional[List[str]]
    created_at: datetime

class ClinicalSupportResponse(BaseModel):
    patient_id:   str
    risk_summary: str
    evidence:     List[str]
    differential: List[str]       # other conditions to consider
    recommended_assessments: List[str]
    next_steps:   List[str]

class TherapyPlanResponse(BaseModel):
    patient_id:   str
    plan_summary: str
    goals:        List[Dict[str, Any]]
    schedule:     Dict[str, Any]
    resources:    List[str]

class MonitorAlertResponse(BaseModel):
    patient_id:     str
    alert_level:    str            # INFO | WARNING | CRITICAL
    message:        str
    regression_areas: List[str]
    recommended_action: str