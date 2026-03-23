"""
db/database.py
Async MongoDB connection using Motor.
All collections are accessed via helper functions so the
connection is always initialised before use.
"""

import os
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from loguru import logger
from dotenv import load_dotenv

load_dotenv()

_client: AsyncIOMotorClient = None
_db: AsyncIOMotorDatabase = None


async def connect_db():
    global _client, _db
    url  = os.getenv("MONGODB_URL", "mongodb://localhost:27017")
    name = os.getenv("MONGODB_DB_NAME", "autism_care_db")
    _client = AsyncIOMotorClient(url)
    _db = _client[name]
    # Create indexes
    await _db.patients.create_index("patient_id", unique=True)
    await _db.sessions.create_index("patient_id")
    await _db.sessions.create_index("created_at")
    await _db.users.create_index("email", unique=True)
    await _db.therapy_plans.create_index("patient_id")
    await _db.progress_logs.create_index([("patient_id", 1), ("date", -1)])
    logger.info(f"MongoDB connected → {name}")


async def disconnect_db():
    global _client
    if _client:
        _client.close()
        logger.info("MongoDB disconnected")


def get_db() -> AsyncIOMotorDatabase:
    return _db

# ── Collection shortcuts ───────────────────────────────────────

def patients():
    return _db.patients

def sessions():
    return _db.sessions

def users():
    return _db.users

def therapy_plans():
    return _db.therapy_plans

def progress_logs():
    return _db.progress_logs

def reports():
    return _db.reports