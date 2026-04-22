import json
import os
import sqlite3
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from pydantic import BaseModel

from agents.supervisor import run_supervisor
from agents.patient_agent import _compute_slots
from database_setup import setup_database


# ── Constants ─────────────────────────────────────────────────────────────────

DB_PATH      = Path(__file__).with_name("database.db")
HTML_PATH    = Path(__file__).with_name("index.html")
LANDING_PATH = Path(__file__).with_name("landing.html")
DOCTOR_PATH  = Path(__file__).with_name("doctor.html")
PATIENT_PATH = Path(__file__).with_name("patient.html")
ENV_PATH     = Path(__file__).with_name(".env")


# ── Custom exceptions ─────────────────────────────────────────────────────────

class AgentError(Exception):
    pass


class DatabaseOperationError(Exception):
    pass


# ── Utilities ─────────────────────────────────────────────────────────────────

def load_env_file() -> None:
    if not ENV_PATH.exists():
        return
    for raw_line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def get_connection() -> sqlite3.Connection:
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        return conn
    except sqlite3.Error as exc:
        raise DatabaseOperationError("Database connection failed") from exc


def normalize_patient_name(value: str) -> str:
    return " ".join(value.strip().split())


def normalize_severity(value: str) -> str:
    value = value.strip().lower()
    if value in {"low", "medium", "high"}:
        return value
    if "high" in value or "severe" in value or "critical" in value:
        return "high"
    if "medium" in value or "moderate" in value:
        return "medium"
    return "low"


def persist_interaction(
    patient_id: int,
    patient_message: str,
    extracted_symptom: str,
    severity: str,
    risk: str,
    decision: str,
    agent_response: str,
    memory_snapshot: str,
    appointment_id: Optional[int] = None,
) -> int:
    try:
        conn = get_connection()
        conn.execute(
            """
            INSERT INTO patient_interactions (
                patient_id, patient_message, extracted_symptom, severity, risk,
                decision, agent_response, memory_snapshot, appointment_id, review_status
            ) VALUES (?,?,?,?,?,?,?,?,?,'new')
            """,
            (patient_id, patient_message, extracted_symptom, severity, risk,
             decision, agent_response, memory_snapshot, appointment_id),
        )
        interaction_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        conn.commit()
        conn.close()
        return interaction_id
    except sqlite3.Error as exc:
        raise DatabaseOperationError(f"Failed to persist interaction: {exc}") from exc


# ── FastAPI app ───────────────────────────────────────────────────────────────

load_env_file()


@asynccontextmanager
async def lifespan(_: FastAPI):
    setup_database()
    yield


app = FastAPI(
    title="Health Agent API",
    description="Dual-agent health system: PatientAgent + HospitalAgent via LangGraph Supervisor",
    lifespan=lifespan,
)


# ── Static pages ──────────────────────────────────────────────────────────────

@app.get("/")
def read_landing():
    return FileResponse(LANDING_PATH)


@app.get("/index.html")
def read_index():
    return FileResponse(HTML_PATH)


@app.get("/doctor.html")
def read_doctor():
    return FileResponse(DOCTOR_PATH)


@app.get("/patient.html")
def read_patient():
    return FileResponse(PATIENT_PATH)


# ── Patient chat ──────────────────────────────────────────────────────────────

class PatientChatRequest(BaseModel):
    message: str


class PatientChatResponse(BaseModel):
    agent_response: str
    symptom: str
    severity: str
    risk: str
    decision: str
    assigned_doctor_name: Optional[str]
    assigned_doctor_designation: Optional[str]
    booked_slot: Optional[str]
    appointment_id: Optional[int]


@app.post("/api/patient/{patient_id}/chat", response_model=PatientChatResponse)
def patient_chat(patient_id: int, request: PatientChatRequest):
    """Patient sends a symptom message; supervisor routes to PatientAgent."""
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    # Verify patient exists
    try:
        conn = get_connection()
        patient_row = conn.execute(
            "SELECT id, name FROM patients WHERE id = ?", (patient_id,)
        ).fetchone()
        conn.close()
    except DatabaseOperationError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    if patient_row is None:
        raise HTTPException(status_code=404, detail="Patient not found")

    patient_name = patient_row["name"]

    try:
        final_state = run_supervisor(
            message=message,
            patient_id=patient_id,
            patient_name=patient_name,
        )
    except ValueError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent error: {exc}") from exc

    triage = final_state.get("triage_result") or {}

    severity = normalize_severity(triage.get("severity", "low"))
    risk     = triage.get("risk") or ("high" if severity == "high" else severity)

    # Persist interaction (best-effort)
    try:
        persist_interaction(
            patient_id=patient_id,
            patient_message=message,
            extracted_symptom=triage.get("symptom", ""),
            severity=severity,
            risk=risk,
            decision=triage.get("decision", "info"),
            agent_response=triage.get("agent_response", ""),
            memory_snapshot=triage.get("memory_snapshot_json", "{}"),
            appointment_id=triage.get("appointment_id"),
        )
    except DatabaseOperationError:
        pass  # Don't fail the response if logging fails

    return PatientChatResponse(
        agent_response=triage.get("agent_response", ""),
        symptom=triage.get("symptom", ""),
        severity=severity,
        risk=risk,
        decision=triage.get("decision", "info"),
        assigned_doctor_name=triage.get("assigned_doctor_name"),
        assigned_doctor_designation=triage.get("assigned_doctor_designation"),
        booked_slot=triage.get("booked_slot"),
        appointment_id=triage.get("appointment_id"),
    )


# ── Patient portal ────────────────────────────────────────────────────────────

@app.get("/api/patient/{patient_id}/portal")
def get_patient_portal(patient_id: int):
    """Return patient medical summary: doctor, surgeries, medications, appointments, interactions."""
    try:
        conn = get_connection()

        patient_row = conn.execute(
            "SELECT id, name, primary_doctor_id FROM patients WHERE id = ?", (patient_id,)
        ).fetchone()
        if not patient_row:
            conn.close()
            raise HTTPException(status_code=404, detail="Patient not found")

        doctor_row = conn.execute(
            "SELECT id, name, specialty, designation FROM physicians WHERE id = ?",
            (patient_row["primary_doctor_id"],),
        ).fetchone()

        surgeries = [
            {"id": r["id"], "surgery_name": r["surgery_name"],
             "surgery_date": r["surgery_date"], "notes": r["notes"]}
            for r in conn.execute(
                "SELECT id, surgery_name, surgery_date, notes FROM surgeries "
                "WHERE patient_id = ? ORDER BY surgery_date DESC", (patient_id,)
            ).fetchall()
        ]

        medications = [
            {"id": r["id"], "medication_name": r["medication_name"], "dosage": r["dosage"],
             "frequency": r["frequency"], "usage_status": r["usage_status"], "notes": r["notes"]}
            for r in conn.execute(
                "SELECT id, medication_name, dosage, frequency, usage_status, notes "
                "FROM medications WHERE patient_id = ? ORDER BY id", (patient_id,)
            ).fetchall()
        ]

        next_appt_row = conn.execute(
            "SELECT id, scheduled_for, status, kind FROM appointments "
            "WHERE patient_id = ? AND status='booked' ORDER BY scheduled_for ASC LIMIT 1",
            (patient_id,),
        ).fetchone()
        next_appointment = (
            {"id": next_appt_row["id"], "scheduled_for": next_appt_row["scheduled_for"],
             "status": next_appt_row["status"], "kind": next_appt_row["kind"]}
            if next_appt_row else None
        )

        interactions = [
            {"id": r["id"], "patient_message": r["patient_message"],
             "agent_response": r["agent_response"], "extracted_symptom": r["extracted_symptom"],
             "severity": r["severity"], "risk": r["risk"], "created_at": r["created_at"]}
            for r in conn.execute(
                "SELECT id, patient_message, agent_response, extracted_symptom, severity, risk, created_at "
                "FROM patient_interactions WHERE patient_id = ? ORDER BY created_at DESC LIMIT 10",
                (patient_id,),
            ).fetchall()
        ]

        conn.close()

        return {
            "patient": {"id": patient_row["id"], "name": patient_row["name"]},
            "doctor": (
                {"id": doctor_row["id"], "name": doctor_row["name"],
                 "specialty": doctor_row["specialty"], "designation": doctor_row["designation"]}
                if doctor_row else None
            ),
            "surgeries": surgeries,
            "medications": medications,
            "next_appointment": next_appointment,
            "interactions": interactions,
        }
    except HTTPException:
        raise
    except sqlite3.Error as exc:
        raise HTTPException(status_code=500, detail=f"Database error: {exc}") from exc


# ── Hospital admin — chat ─────────────────────────────────────────────────────

class HospitalChatRequest(BaseModel):
    message: str


class HospitalChatResponse(BaseModel):
    response: str


@app.post("/api/hospital/chat", response_model=HospitalChatResponse)
def hospital_chat(request: HospitalChatRequest):
    """Hospital admin sends a query; supervisor routes to HospitalAgent."""
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    try:
        final_state = run_supervisor(message=message)
    except ValueError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent error: {exc}") from exc

    hospital = final_state.get("hospital_result") or {}
    return HospitalChatResponse(response=hospital.get("response", "No response from hospital agent."))


# ── Hospital admin — direct data endpoints ────────────────────────────────────

@app.get("/api/hospital/overview")
def hospital_overview():
    """Aggregate hospital statistics."""
    try:
        conn = get_connection()
        total_patients  = conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0]
        total_doctors   = conn.execute("SELECT COUNT(*) FROM physicians").fetchone()[0]
        total_booked    = conn.execute("SELECT COUNT(*) FROM appointments WHERE status='booked'").fetchone()[0]
        total_completed = conn.execute("SELECT COUNT(*) FROM appointments WHERE status='completed'").fetchone()[0]
        total_cancelled = conn.execute("SELECT COUNT(*) FROM appointments WHERE status='cancelled'").fetchone()[0]
        unreviewed      = conn.execute("SELECT COUNT(*) FROM patient_interactions WHERE review_status='new'").fetchone()[0]
        high_severity   = conn.execute("SELECT COUNT(*) FROM patient_interactions WHERE severity='high'").fetchone()[0]
        today_appts     = conn.execute("SELECT COUNT(*) FROM appointments WHERE date(scheduled_for)=date('now')").fetchone()[0]
        desig_rows      = conn.execute("SELECT designation, COUNT(*) as cnt FROM physicians GROUP BY designation").fetchall()
        conn.close()
        return {
            "total_patients": total_patients,
            "total_doctors": total_doctors,
            "designations": {r["designation"]: r["cnt"] for r in desig_rows},
            "appointments": {"booked": total_booked, "completed": total_completed,
                             "cancelled": total_cancelled, "today": today_appts},
            "interactions": {"unreviewed": unreviewed, "high_severity": high_severity},
        }
    except sqlite3.Error as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/hospital/doctors")
def hospital_get_doctors():
    """All doctors with designation, department, specialty, supervisor info."""
    try:
        conn = get_connection()
        rows = conn.execute(
            """
            SELECT p.id, p.name, p.specialty, p.designation, p.department,
                   p.rating, p.available, s.name AS supervisor_name
            FROM physicians p
            LEFT JOIN physicians s ON s.id = p.supervisor_id
            ORDER BY p.department, p.designation, p.name
            """
        ).fetchall()
        conn.close()
        return [
            {"id": r["id"], "name": r["name"], "specialty": r["specialty"],
             "designation": r["designation"], "department": r["department"],
             "rating": r["rating"], "available": bool(r["available"]),
             "supervisor": r["supervisor_name"]}
            for r in rows
        ]
    except sqlite3.Error as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/hospital/doctors/{doctor_id}/schedule")
def hospital_doctor_schedule(doctor_id: int):
    """Weekly schedule for a specific doctor."""
    day_names = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
    try:
        conn = get_connection()
        doc = conn.execute(
            "SELECT name, designation, specialty FROM physicians WHERE id = ?", (doctor_id,)
        ).fetchone()
        if not doc:
            conn.close()
            raise HTTPException(status_code=404, detail="Doctor not found")
        rows = conn.execute(
            "SELECT day_of_week, start_time, end_time, slot_duration_minutes "
            "FROM doctor_schedules WHERE doctor_id = ? ORDER BY day_of_week",
            (doctor_id,),
        ).fetchall()
        conn.close()
        return {
            "doctor_id": doctor_id,
            "doctor_name": doc["name"],
            "designation": doc["designation"],
            "specialty": doc["specialty"],
            "schedule": [
                {"day": day_names[r["day_of_week"]], "start": r["start_time"],
                 "end": r["end_time"], "slot_minutes": r["slot_duration_minutes"]}
                for r in rows
            ],
        }
    except HTTPException:
        raise
    except sqlite3.Error as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/hospital/doctors/{doctor_id}/slots")
def hospital_doctor_slots(doctor_id: int, num_slots: int = Query(default=5, ge=1, le=20)):
    """Next available appointment slots for a doctor."""
    try:
        conn = get_connection()
        doc = conn.execute("SELECT name, designation FROM physicians WHERE id = ?", (doctor_id,)).fetchone()
        conn.close()
        if not doc:
            raise HTTPException(status_code=404, detail="Doctor not found")
    except sqlite3.Error as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    slots = _compute_slots(doctor_id, num_slots)
    return {
        "doctor_id": doctor_id,
        "doctor_name": doc["name"],
        "designation": doc["designation"],
        "available_slots": slots,
    }


@app.get("/api/hospital/appointments")
def hospital_get_appointments(date: Optional[str] = Query(default=None, description="YYYY-MM-DD")):
    """All appointments, optionally filtered by date."""
    try:
        conn = get_connection()
        if date:
            rows = conn.execute(
                """
                SELECT a.id, a.scheduled_for, a.status, a.kind,
                       pt.name AS patient_name, ph.name AS doctor_name,
                       ph.designation, ph.specialty
                FROM appointments a
                LEFT JOIN patients  pt ON pt.id = a.patient_id
                LEFT JOIN physicians ph ON ph.id = a.doctor_id
                WHERE date(a.scheduled_for) = ? ORDER BY a.scheduled_for
                """, (date,)
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT a.id, a.scheduled_for, a.status, a.kind,
                       pt.name AS patient_name, ph.name AS doctor_name,
                       ph.designation, ph.specialty
                FROM appointments a
                LEFT JOIN patients  pt ON pt.id = a.patient_id
                LEFT JOIN physicians ph ON ph.id = a.doctor_id
                ORDER BY a.scheduled_for DESC LIMIT 50
                """
            ).fetchall()
        conn.close()
        return [
            {"id": r["id"], "scheduled_for": r["scheduled_for"], "status": r["status"],
             "kind": r["kind"], "patient_name": r["patient_name"],
             "doctor_name": r["doctor_name"], "designation": r["designation"],
             "specialty": r["specialty"]}
            for r in rows
        ]
    except sqlite3.Error as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


# ── Doctor portal (existing, kept intact) ─────────────────────────────────────

@app.get("/api/doctors")
def get_doctors():
    try:
        conn = get_connection()
        rows = conn.execute(
            "SELECT id, name, specialty, designation, department, location, rating FROM physicians ORDER BY id"
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except sqlite3.Error as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/patients")
def get_patients():
    try:
        conn = get_connection()
        rows = conn.execute("SELECT id, name, primary_doctor_id FROM patients ORDER BY id").fetchall()
        conn.close()
        return [dict(r) for r in rows]
    except sqlite3.Error as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


class CreatePatientRequest(BaseModel):
    name: str
    primary_doctor_id: int


@app.post("/api/patients", status_code=201)
def create_patient(request: CreatePatientRequest):
    """Create a new patient and assign a primary doctor."""
    name = " ".join(request.name.strip().split())
    if not name:
        raise HTTPException(status_code=400, detail="Patient name cannot be empty")
    try:
        conn = get_connection()
        # Verify doctor exists
        doc = conn.execute(
            "SELECT id, name, specialty, designation FROM physicians WHERE id = ?",
            (request.primary_doctor_id,),
        ).fetchone()
        if not doc:
            conn.close()
            raise HTTPException(status_code=404, detail="Doctor not found")
        conn.execute(
            "INSERT INTO patients (name, primary_doctor_id) VALUES (?, ?)",
            (name, request.primary_doctor_id),
        )
        patient_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        conn.commit()
        conn.close()
        return {
            "id": patient_id,
            "name": name,
            "primary_doctor_id": request.primary_doctor_id,
            "primary_doctor_name": doc["name"],
            "primary_doctor_specialty": doc["specialty"],
            "primary_doctor_designation": doc["designation"],
        }
    except HTTPException:
        raise
    except sqlite3.Error as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/doctor/{doctor_id}/portal")
def get_doctor_portal(doctor_id: int):
    try:
        conn = get_connection()
        doc_row = conn.execute(
            "SELECT id, name, specialty, designation FROM physicians WHERE id = ?", (doctor_id,)
        ).fetchone()
        if not doc_row:
            conn.close()
            raise HTTPException(status_code=404, detail="Doctor not found")

        patient_rows = conn.execute(
            "SELECT id, name FROM patients WHERE primary_doctor_id = ? ORDER BY id", (doctor_id,)
        ).fetchall()

        patients = []
        for p in patient_rows:
            pid = p["id"]
            latest_surgery = conn.execute(
                "SELECT surgery_name, surgery_date FROM surgeries WHERE patient_id = ? "
                "ORDER BY surgery_date DESC LIMIT 1", (pid,)
            ).fetchone()
            latest_interaction = conn.execute(
                "SELECT severity, risk FROM patient_interactions WHERE patient_id = ? "
                "ORDER BY created_at DESC LIMIT 1", (pid,)
            ).fetchone()
            next_appointment = conn.execute(
                "SELECT scheduled_for FROM appointments WHERE patient_id = ? AND status='booked' "
                "ORDER BY scheduled_for ASC LIMIT 1", (pid,)
            ).fetchone()
            unread = conn.execute(
                "SELECT COUNT(*) FROM patient_interactions WHERE patient_id = ? AND review_status='new'", (pid,)
            ).fetchone()[0]
            patients.append({
                "patient_id": pid, "patient_name": p["name"],
                "latest_surgery": latest_surgery["surgery_name"] if latest_surgery else None,
                "latest_surgery_date": latest_surgery["surgery_date"] if latest_surgery else None,
                "latest_severity": latest_interaction["severity"] if latest_interaction else None,
                "latest_risk": latest_interaction["risk"] if latest_interaction else None,
                "next_appointment": next_appointment["scheduled_for"] if next_appointment else None,
                "unread_count": unread, "new_activity": unread > 0,
            })
        conn.close()
        return {"doctor": dict(doc_row), "patients": patients}
    except HTTPException:
        raise
    except sqlite3.Error as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/doctor/{doctor_id}/patients/{patient_id}")
def get_doctor_patient_detail(doctor_id: int, patient_id: int):
    try:
        conn = get_connection()
        patient_row = conn.execute(
            "SELECT id, name, primary_doctor_id FROM patients WHERE id = ?", (patient_id,)
        ).fetchone()
        if not patient_row:
            conn.close()
            raise HTTPException(status_code=404, detail="Patient not found")
        if patient_row["primary_doctor_id"] != doctor_id:
            conn.close()
            raise HTTPException(status_code=403, detail="Patient not assigned to this doctor")

        surgeries = [dict(r) for r in conn.execute(
            "SELECT id, surgery_name, surgery_date, notes FROM surgeries "
            "WHERE patient_id = ? ORDER BY surgery_date DESC", (patient_id,)
        ).fetchall()]
        medications = [dict(r) for r in conn.execute(
            "SELECT id, medication_name, dosage, frequency, usage_status, notes "
            "FROM medications WHERE patient_id = ? AND usage_status='active' ORDER BY id", (patient_id,)
        ).fetchall()]
        next_appt_row = conn.execute(
            "SELECT id, scheduled_for, status, kind FROM appointments "
            "WHERE patient_id = ? AND status='booked' ORDER BY scheduled_for ASC LIMIT 1", (patient_id,)
        ).fetchone()
        interactions = [dict(r) for r in conn.execute(
            "SELECT id, patient_message, agent_response, extracted_symptom, severity, risk, "
            "decision, review_status, created_at FROM patient_interactions "
            "WHERE patient_id = ? ORDER BY created_at DESC", (patient_id,)
        ).fetchall()]
        conn.close()
        return {
            "patient": dict(patient_row),
            "surgeries": surgeries, "medications": medications,
            "next_appointment": dict(next_appt_row) if next_appt_row else None,
            "interactions": interactions,
        }
    except HTTPException:
        raise
    except sqlite3.Error as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/doctor/{doctor_id}/patients/{patient_id}/review")
def mark_patient_reviewed(doctor_id: int, patient_id: int):
    from datetime import datetime
    try:
        conn = get_connection()
        patient_row = conn.execute(
            "SELECT primary_doctor_id FROM patients WHERE id = ?", (patient_id,)
        ).fetchone()
        if not patient_row:
            conn.close()
            raise HTTPException(status_code=404, detail="Patient not found")
        if patient_row["primary_doctor_id"] != doctor_id:
            conn.close()
            raise HTTPException(status_code=403, detail="Patient not assigned to this doctor")
        cursor = conn.execute(
            "UPDATE patient_interactions SET review_status='reviewed', reviewed_at=? "
            "WHERE patient_id=? AND review_status='new'",
            (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), patient_id),
        )
        conn.commit()
        conn.close()
        return {"success": True, "reviewed_count": cursor.rowcount}
    except HTTPException:
        raise
    except sqlite3.Error as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
