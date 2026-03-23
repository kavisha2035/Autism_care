"""
main.py
FastAPI application entry point.

Run with:
  uvicorn main:app --reload --port 8000
"""

import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger
from dotenv import load_dotenv

from src.db.database import connect_db, disconnect_db
from src.api.auth import router as auth_router
from src.api.patients import router as patients_router
from src.api.screening import router as screening_router
from src.api.therapy import router as therapy_router

load_dotenv()

# ── App factory ───────────────────────────────────────────────

app = FastAPI(
    title="Autism Care Platform API",
    description="AI-enabled early autism screening, diagnosis support & care management",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# ── CORS ──────────────────────────────────────────────────────
origins = os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Startup / Shutdown ────────────────────────────────────────

@app.on_event("startup")
async def startup():
    logger.info("Starting Autism Care Platform API...")
    await connect_db()
    logger.info("API ready.")

@app.on_event("shutdown")
async def shutdown():
    await disconnect_db()

# ── Routers ───────────────────────────────────────────────────

app.include_router(auth_router)
app.include_router(patients_router)
app.include_router(screening_router)
app.include_router(therapy_router)

# ── Health check ──────────────────────────────────────────────

@app.get("/health", tags=["System"])
async def health():
    return {
        "status": "ok",
        "version": "1.0.0",
        "phase": "Phase 2 — Backend + Agents"
    }


@app.get("/", tags=["System"])
async def root():
    return {
        "message": "Autism Care Platform API",
        "docs": "/docs",
        "health": "/health"
    }