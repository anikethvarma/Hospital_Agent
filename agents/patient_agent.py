"""
agents/patient_agent.py

Patient-facing triage agent powered by ChatGroq + LangChain tool-calling.

Tools:
  1. get_surgery_history        – patient surgical background
  2. get_previous_interactions  – last 5 interactions / trends
  3. get_active_medications     – active med list
  4. find_appropriate_doctor    – picks senior/junior based on severity + specialty
  5. get_available_slots        – next N free appointment slots for a doctor
  6. book_appointment_slot      – creates the appointment row and returns appointment_id
"""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

DB_PATH = Path(__file__).parent.parent / "database.db"
MODEL_NAME = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = """You are an expert medical triage assistant with full access to the patient's medical record.

When a patient sends a message, follow this workflow IN ORDER:
1. ALWAYS call get_surgery_history to check surgical background.
2. ALWAYS call get_previous_interactions to detect recurring trends.
3. Call get_active_medications if the symptom may interact with current meds.
4. Call find_appropriate_doctor to identify the right doctor tier:
   - HIGH severity  → senior_consultant in the matching specialty
   - MEDIUM severity → junior_doctor under the relevant senior
   - LOW severity   → resident or junior_doctor (or suggest self-care only)
5. If decision is urgent_appointment OR severity is high or medium:
   - Call get_available_slots with the doctor_id from step 4.
   - Call book_appointment_slot to secure the FIRST available slot.
6. Compose a warm, personalised agent_response referencing the patient's history,
   the assigned doctor's name/designation, and the booked slot datetime.

Rules:
- Cardiac history + chest pain → ALWAYS high severity + urgent_appointment.
- Recurring symptom that was previously medium/high → bump severity up.
- Never fabricate medical information.
- Include the appointment datetime clearly in agent_response when booked.
"""


# ── Pydantic output schema ────────────────────────────────────────────────────

class PatientTriageResult(BaseModel):
    """Structured triage output from the patient agent."""

    symptom: str = Field(description="Primary symptom, clinical description")
    severity: Literal["low", "medium", "high"] = Field(description="Severity level")
    decision: Literal["info", "urgent_appointment"] = Field(
        description="'info' for self-care, 'urgent_appointment' to book a doctor"
    )
    agent_response: str = Field(description="Patient-facing message referencing history and booked slot")
    assigned_doctor_id: Optional[int] = Field(default=None, description="Doctor ID assigned")
    assigned_doctor_name: Optional[str] = Field(default=None, description="Doctor name")
    assigned_doctor_designation: Optional[str] = Field(default=None, description="Doctor designation tier")
    booked_slot: Optional[str] = Field(default=None, description="Booked slot datetime string")
    appointment_id: Optional[int] = Field(default=None, description="Created appointment ID")
    memory_snapshot_json: str = Field(default="{}", description="JSON of context gathered")


# ── DB helper ─────────────────────────────────────────────────────────────────

def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    return c


# ── Slot computation helper ───────────────────────────────────────────────────

def _compute_slots(doctor_id: int, num_slots: int = 3) -> list[str]:
    """Return next `num_slots` free datetime strings for a doctor."""
    conn = _conn()
    schedules = conn.execute(
        "SELECT day_of_week, start_time, end_time, slot_duration_minutes "
        "FROM doctor_schedules WHERE doctor_id = ?",
        (doctor_id,),
    ).fetchall()
    booked = {
        r["scheduled_for"]
        for r in conn.execute(
            "SELECT scheduled_for FROM appointments "
            "WHERE doctor_id = ? AND status = 'booked' AND scheduled_for >= datetime('now')",
            (doctor_id,),
        ).fetchall()
        if r["scheduled_for"]
    }
    conn.close()

    if not schedules:
        return []

    # Build schedule lookup: day_of_week → list of (start, end, duration)
    day_map: dict[int, list] = {}
    for s in schedules:
        day_map.setdefault(s["day_of_week"], []).append(
            (s["start_time"], s["end_time"], s["slot_duration_minutes"])
        )

    now = datetime.now().replace(second=0, microsecond=0)
    # Round up to next slot boundary (nearest 20/30 min)
    min_duration = min(s["slot_duration_minutes"] for s in schedules)
    excess = now.minute % min_duration
    if excess:
        now += timedelta(minutes=min_duration - excess)
    now = now.replace(second=0, microsecond=0)

    available: list[str] = []
    cursor_dt = now
    days_searched = 0

    while len(available) < num_slots and days_searched < 60:
        dow = cursor_dt.weekday()
        if dow in day_map:
            for start_str, end_str, duration in day_map[dow]:
                slot_start = datetime.strptime(
                    f"{cursor_dt.date()} {start_str}", "%Y-%m-%d %H:%M"
                )
                slot_end = datetime.strptime(
                    f"{cursor_dt.date()} {end_str}", "%Y-%m-%d %H:%M"
                )
                slot = slot_start
                while slot < slot_end and len(available) < num_slots:
                    if slot >= now:
                        slot_str = slot.strftime("%Y-%m-%d %H:%M:%S")
                        if slot_str not in booked:
                            available.append(slot_str)
                    slot += timedelta(minutes=duration)

        cursor_dt = (cursor_dt + timedelta(days=1)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        days_searched += 1

    return available


# ── LangChain tools ───────────────────────────────────────────────────────────

@tool
def get_surgery_history(patient_id: int) -> str:
    """Retrieve complete surgical history for a patient.

    Args:
        patient_id: Unique integer ID of the patient.
    """
    try:
        conn = _conn()
        rows = conn.execute(
            "SELECT surgery_name, surgery_date, notes FROM surgeries "
            "WHERE patient_id = ? ORDER BY surgery_date DESC",
            (patient_id,),
        ).fetchall()
        conn.close()
        surgeries = [
            {"surgery_name": r["surgery_name"], "surgery_date": r["surgery_date"], "notes": r["notes"] or ""}
            for r in rows
        ]
        if not surgeries:
            return json.dumps({"surgeries": [], "note": "No surgical history found."})
        return json.dumps({"surgeries": surgeries})
    except sqlite3.Error as exc:
        return json.dumps({"error": str(exc)})


@tool
def get_previous_interactions(patient_id: int) -> str:
    """Retrieve last 5 chat interactions for a patient to detect trends.

    Args:
        patient_id: Unique integer ID of the patient.
    """
    try:
        conn = _conn()
        rows = conn.execute(
            "SELECT patient_message, extracted_symptom, severity, risk, decision, agent_response, created_at "
            "FROM patient_interactions WHERE patient_id = ? ORDER BY created_at DESC LIMIT 5",
            (patient_id,),
        ).fetchall()
        conn.close()
        interactions = [
            {
                "patient_message": r["patient_message"],
                "extracted_symptom": r["extracted_symptom"],
                "severity": r["severity"],
                "risk": r["risk"],
                "decision": r["decision"],
                "agent_response": r["agent_response"],
                "created_at": r["created_at"],
            }
            for r in rows
        ]
        if not interactions:
            return json.dumps({"interactions": [], "note": "No previous interactions."})
        return json.dumps({"interactions": interactions})
    except sqlite3.Error as exc:
        return json.dumps({"error": str(exc)})


@tool
def get_active_medications(patient_id: int) -> str:
    """Retrieve all active medications for a patient.

    Args:
        patient_id: Unique integer ID of the patient.
    """
    try:
        conn = _conn()
        rows = conn.execute(
            "SELECT medication_name, dosage, frequency, notes FROM medications "
            "WHERE patient_id = ? AND usage_status = 'active' ORDER BY id ASC",
            (patient_id,),
        ).fetchall()
        conn.close()
        medications = [
            {"medication_name": r["medication_name"], "dosage": r["dosage"],
             "frequency": r["frequency"], "notes": r["notes"] or ""}
            for r in rows
        ]
        if not medications:
            return json.dumps({"medications": [], "note": "No active medications."})
        return json.dumps({"medications": medications})
    except sqlite3.Error as exc:
        return json.dumps({"error": str(exc)})


@tool
def find_appropriate_doctor(symptom: str, severity: str) -> str:
    """Find the most appropriate doctor based on symptom specialty and severity.

    HIGH   → senior_consultant in the matching specialty.
    MEDIUM → junior_doctor under the relevant senior.
    LOW    → resident or junior_doctor.

    Args:
        symptom: The primary symptom or complaint (clinical description).
        severity: 'low', 'medium', or 'high'.
    """
    try:
        symptom_lower = symptom.lower()
        if any(kw in symptom_lower for kw in ["chest", "heart", "cardiac", "palpitation", "breathe", "breath", "dyspnea"]):
            specialty = "Cardiologist"
        elif any(kw in symptom_lower for kw in ["bone", "joint", "knee", "shoulder", "back", "spine", "fracture", "muscle"]):
            specialty = "Orthopedic"
        else:
            specialty = "General Physician"

        sev = severity.lower()
        if sev == "high":
            preferred = ["senior_consultant", "consultant", "junior_doctor"]
        elif sev == "medium":
            preferred = ["junior_doctor", "consultant", "senior_consultant"]
        else:
            preferred = ["resident", "junior_doctor", "consultant"]

        conn = _conn()
        chosen = None
        for desig in preferred:
            row = conn.execute(
                "SELECT id, name, designation, department, specialty, rating, supervisor_id "
                "FROM physicians WHERE specialty = ? AND designation = ? AND available = 1 "
                "ORDER BY rating DESC LIMIT 1",
                (specialty, desig),
            ).fetchone()
            if row:
                chosen = row
                break

        if not chosen:
            chosen = conn.execute(
                "SELECT id, name, designation, department, specialty, rating, supervisor_id "
                "FROM physicians WHERE specialty = ? AND available = 1 ORDER BY rating DESC LIMIT 1",
                (specialty,),
            ).fetchone()

        conn.close()

        if not chosen:
            return json.dumps({"error": f"No available doctor found for {specialty}"})

        return json.dumps({
            "doctor_id": chosen["id"],
            "doctor_name": chosen["name"],
            "designation": chosen["designation"],
            "department": chosen["department"],
            "specialty": chosen["specialty"],
            "rating": chosen["rating"],
        })
    except sqlite3.Error as exc:
        return json.dumps({"error": str(exc)})


@tool
def get_available_slots(doctor_id: int, num_slots: int = 3) -> str:
    """Get the next available appointment slots for a doctor.

    Args:
        doctor_id: The physician's unique ID (from find_appropriate_doctor).
        num_slots: How many slots to return (default 3).
    """
    slots = _compute_slots(doctor_id, num_slots)
    if not slots:
        return json.dumps({"available_slots": [], "note": "No slots found in the next 60 days."})
    return json.dumps({"available_slots": slots})


@tool
def book_appointment_slot(patient_id: int, doctor_id: int, slot_datetime: str) -> str:
    """Book a specific appointment slot for a patient with a doctor.

    Args:
        patient_id: The patient's unique ID.
        doctor_id: The physician's unique ID.
        slot_datetime: Exact slot string from get_available_slots (YYYY-MM-DD HH:MM:SS).
    """
    try:
        conn = _conn()
        # Verify slot is still free
        conflict = conn.execute(
            "SELECT id FROM appointments WHERE doctor_id = ? AND scheduled_for = ? AND status = 'booked'",
            (doctor_id, slot_datetime),
        ).fetchone()
        if conflict:
            conn.close()
            # Try to find next available slot
            slots = _compute_slots(doctor_id, 1)
            if slots:
                slot_datetime = slots[0]
            else:
                return json.dumps({"error": "Requested slot is taken and no alternative found."})

        conn.execute(
            "INSERT INTO appointments (patient_id, doctor_id, scheduled_for, status, kind) VALUES (?,?,?,?,?)",
            (patient_id, doctor_id, slot_datetime, "booked", "urgent"),
        )
        appt_id = conn.execute("SELECT last_insert_rowid()").fetchone()[0]
        conn.commit()
        conn.close()
        return json.dumps({
            "appointment_id": appt_id,
            "doctor_id": doctor_id,
            "patient_id": patient_id,
            "scheduled_for": slot_datetime,
            "status": "booked",
            "kind": "urgent",
        })
    except sqlite3.Error as exc:
        return json.dumps({"error": str(exc)})


# ── Tool registry ─────────────────────────────────────────────────────────────

TOOLS = [
    get_surgery_history,
    get_previous_interactions,
    get_active_medications,
    find_appropriate_doctor,
    get_available_slots,
    book_appointment_slot,
]
TOOL_MAP = {t.name: t for t in TOOLS}


# ── Agent runner ──────────────────────────────────────────────────────────────

def run_patient_agent(
    patient_id: Optional[int],
    patient_name: str,
    user_message: str,
) -> PatientTriageResult:
    """Run the patient triage agent and return a structured PatientTriageResult."""

    api_key = os.getenv("GROQ_API_KEY", "").strip().strip('"').strip("'")
    if not api_key:
        raise ValueError("Missing GROQ_API_KEY")

    llm_with_tools = ChatGroq(api_key=api_key, model=MODEL_NAME, temperature=0).bind_tools(TOOLS)

    header = (
        f"Patient: {patient_name} (ID: {patient_id})\n"
        if patient_id
        else f"Patient: {patient_name} (anonymous)\n"
    )
    messages: list = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"{header}Message: {user_message}"),
    ]

    collected_context: dict = {}
    MAX_ROUNDS = 8

    for _ in range(MAX_ROUNDS):
        response: AIMessage = llm_with_tools.invoke(messages)
        messages.append(response)

        tool_calls = getattr(response, "tool_calls", None)
        if not tool_calls:
            break

        for tc in tool_calls:
            tool_name = tc["name"]
            tool_args = tc["args"]
            tool_id = tc["id"]

            if patient_id is None and "patient_id" in tool_args:
                result_content = json.dumps({"note": "No patient ID — skipping."})
            else:
                if patient_id is not None and "patient_id" not in tool_args and tool_name in {
                    "get_surgery_history", "get_previous_interactions",
                    "get_active_medications", "book_appointment_slot"
                }:
                    tool_args = {**tool_args, "patient_id": patient_id}

                tool_fn = TOOL_MAP.get(tool_name)
                result_content = (
                    tool_fn.invoke(tool_args) if tool_fn
                    else json.dumps({"error": f"Unknown tool: {tool_name}"})
                )

            try:
                collected_context[tool_name] = json.loads(result_content)
            except json.JSONDecodeError:
                collected_context[tool_name] = result_content

            messages.append(ToolMessage(content=result_content, tool_call_id=tool_id))

    # ── Phase 2: Structured extraction ────────────────────────────────────────
    structured_llm = ChatGroq(api_key=api_key, model=MODEL_NAME, temperature=0).with_structured_output(
        PatientTriageResult
    )

    last_ai = ""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content:
            last_ai = msg.content
            break

    extraction_messages = [
        SystemMessage(
            content=(
                "You are a medical data extractor. Extract a structured triage result from the conversation. "
                "Include symptom, severity (low/medium/high), decision (info/urgent_appointment), "
                "agent_response (warm, references patient history and booked slot if any), "
                "assigned_doctor_id, assigned_doctor_name, assigned_doctor_designation, "
                "booked_slot (YYYY-MM-DD HH:MM:SS or null), appointment_id (integer or null)."
            )
        ),
        HumanMessage(
            content=(
                f"Patient: {patient_name}\n"
                f"Message: {user_message}\n\n"
                f"Agent analysis:\n{last_ai}\n\n"
                f"Context gathered:\n{json.dumps(collected_context, indent=2)}"
            )
        ),
    ]

    try:
        result: PatientTriageResult = structured_llm.invoke(extraction_messages)
    except Exception as exc:
        raise RuntimeError(f"Structured extraction failed: {exc}") from exc

    result.memory_snapshot_json = json.dumps(collected_context)
    return result
