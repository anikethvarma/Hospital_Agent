"""
agents/hospital_agent.py

Hospital administration agent powered by ChatGroq + LangChain tool-calling.

Tools:
  1. get_all_doctors          – all physicians with hierarchy info
  2. get_doctor_schedule      – weekly schedule for a specific doctor
  3. get_all_appointments     – all appointments (optionally filtered by date)
  4. get_doctor_workload      – appointment counts per status for a doctor
  5. get_hospital_overview    – aggregate dashboard stats
  6. set_doctor_availability  – upsert a doctor_schedules row
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq

DB_PATH = Path(__file__).parent.parent / "database.db"
MODEL_NAME = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = """You are a hospital operations assistant with full visibility into the hospital's data.

You can answer questions about:
- All doctors, their designations (senior_consultant / consultant / junior_doctor / resident),
  departments, specialties, and supervisor relationships.
- Doctor weekly schedules and available appointment slots.
- All patient appointments (status, timing, doctor assignment).
- Workload distribution across doctors.
- Hospital-wide statistics (patients, interactions, appointment counts).
- Updating a doctor's availability schedule.

Always use the available tools to fetch real data. Never fabricate figures.
Provide clear, structured summaries. If asked for a list, format it neatly.
"""

DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# ── DB helper ─────────────────────────────────────────────────────────────────

def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    return c


# ── Tools ─────────────────────────────────────────────────────────────────────

@tool
def get_all_doctors() -> str:
    """Return all physicians with id, name, specialty, designation, department,
    supervisor name, rating, and availability status.
    """
    try:
        conn = _conn()
        rows = conn.execute(
            """
            SELECT p.id, p.name, p.specialty, p.designation, p.department,
                   p.rating, p.available,
                   s.name AS supervisor_name
            FROM physicians p
            LEFT JOIN physicians s ON s.id = p.supervisor_id
            ORDER BY p.department, p.designation, p.name
            """
        ).fetchall()
        conn.close()
        doctors = [
            {
                "id": r["id"],
                "name": r["name"],
                "specialty": r["specialty"],
                "designation": r["designation"],
                "department": r["department"],
                "rating": r["rating"],
                "available": bool(r["available"]),
                "supervisor": r["supervisor_name"],
            }
            for r in rows
        ]
        return json.dumps({"doctors": doctors, "total": len(doctors)})
    except sqlite3.Error as exc:
        return json.dumps({"error": str(exc)})


@tool
def get_doctor_schedule(doctor_id: int) -> str:
    """Return the full weekly schedule for a specific doctor.

    Args:
        doctor_id: The physician's unique ID.
    """
    try:
        conn = _conn()
        doc = conn.execute(
            "SELECT name, designation, specialty FROM physicians WHERE id = ?", (doctor_id,)
        ).fetchone()
        if not doc:
            conn.close()
            return json.dumps({"error": f"Doctor {doctor_id} not found."})

        rows = conn.execute(
            "SELECT day_of_week, start_time, end_time, slot_duration_minutes "
            "FROM doctor_schedules WHERE doctor_id = ? ORDER BY day_of_week",
            (doctor_id,),
        ).fetchall()
        conn.close()

        schedule = [
            {
                "day": DAY_NAMES[r["day_of_week"]],
                "start": r["start_time"],
                "end": r["end_time"],
                "slot_minutes": r["slot_duration_minutes"],
            }
            for r in rows
        ]
        return json.dumps({
            "doctor_id": doctor_id,
            "doctor_name": doc["name"],
            "designation": doc["designation"],
            "specialty": doc["specialty"],
            "weekly_schedule": schedule,
        })
    except sqlite3.Error as exc:
        return json.dumps({"error": str(exc)})


@tool
def get_all_appointments(date_filter: Optional[str] = None) -> str:
    """Return all appointments. Optionally filter by date (YYYY-MM-DD).

    Args:
        date_filter: Optional date string 'YYYY-MM-DD' to filter appointments.
    """
    try:
        conn = _conn()
        if date_filter:
            rows = conn.execute(
                """
                SELECT a.id, a.scheduled_for, a.status, a.kind,
                       pt.name AS patient_name, ph.name AS doctor_name,
                       ph.designation, ph.specialty
                FROM appointments a
                LEFT JOIN patients  pt ON pt.id = a.patient_id
                LEFT JOIN physicians ph ON ph.id = a.doctor_id
                WHERE date(a.scheduled_for) = ?
                ORDER BY a.scheduled_for
                """,
                (date_filter,),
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
                ORDER BY a.scheduled_for DESC
                LIMIT 50
                """
            ).fetchall()
        conn.close()

        appointments = [
            {
                "id": r["id"],
                "scheduled_for": r["scheduled_for"],
                "status": r["status"],
                "kind": r["kind"],
                "patient_name": r["patient_name"],
                "doctor_name": r["doctor_name"],
                "designation": r["designation"],
                "specialty": r["specialty"],
            }
            for r in rows
        ]
        return json.dumps({"appointments": appointments, "count": len(appointments)})
    except sqlite3.Error as exc:
        return json.dumps({"error": str(exc)})


@tool
def get_doctor_workload(doctor_id: int) -> str:
    """Return appointment counts by status for a specific doctor.

    Args:
        doctor_id: The physician's unique ID.
    """
    try:
        conn = _conn()
        doc = conn.execute(
            "SELECT name, designation, specialty FROM physicians WHERE id = ?", (doctor_id,)
        ).fetchone()
        if not doc:
            conn.close()
            return json.dumps({"error": f"Doctor {doctor_id} not found."})

        counts = conn.execute(
            "SELECT status, COUNT(*) as cnt FROM appointments WHERE doctor_id = ? GROUP BY status",
            (doctor_id,),
        ).fetchall()
        conn.close()

        workload = {r["status"]: r["cnt"] for r in counts}
        return json.dumps({
            "doctor_id": doctor_id,
            "doctor_name": doc["name"],
            "designation": doc["designation"],
            "specialty": doc["specialty"],
            "workload": {
                "booked": workload.get("booked", 0),
                "completed": workload.get("completed", 0),
                "cancelled": workload.get("cancelled", 0),
                "total": sum(workload.values()),
            },
        })
    except sqlite3.Error as exc:
        return json.dumps({"error": str(exc)})


@tool
def get_hospital_overview() -> str:
    """Return aggregate hospital statistics for the admin dashboard."""
    try:
        conn = _conn()
        total_patients    = conn.execute("SELECT COUNT(*) FROM patients").fetchone()[0]
        total_doctors     = conn.execute("SELECT COUNT(*) FROM physicians").fetchone()[0]
        total_booked      = conn.execute("SELECT COUNT(*) FROM appointments WHERE status='booked'").fetchone()[0]
        total_completed   = conn.execute("SELECT COUNT(*) FROM appointments WHERE status='completed'").fetchone()[0]
        total_cancelled   = conn.execute("SELECT COUNT(*) FROM appointments WHERE status='cancelled'").fetchone()[0]
        unreviewed        = conn.execute(
            "SELECT COUNT(*) FROM patient_interactions WHERE review_status='new'"
        ).fetchone()[0]
        high_severity     = conn.execute(
            "SELECT COUNT(*) FROM patient_interactions WHERE severity='high'"
        ).fetchone()[0]
        today_appts       = conn.execute(
            "SELECT COUNT(*) FROM appointments WHERE date(scheduled_for) = date('now')"
        ).fetchone()[0]

        # Designation breakdown
        desig_rows = conn.execute(
            "SELECT designation, COUNT(*) as cnt FROM physicians GROUP BY designation"
        ).fetchall()
        conn.close()

        return json.dumps({
            "total_patients": total_patients,
            "total_doctors": total_doctors,
            "designations": {r["designation"]: r["cnt"] for r in desig_rows},
            "appointments": {
                "booked": total_booked,
                "completed": total_completed,
                "cancelled": total_cancelled,
                "today": today_appts,
            },
            "interactions": {
                "unreviewed": unreviewed,
                "high_severity": high_severity,
            },
        })
    except sqlite3.Error as exc:
        return json.dumps({"error": str(exc)})


@tool
def set_doctor_availability(
    doctor_id: int,
    day_of_week: int,
    start_time: str,
    end_time: str,
    slot_duration_minutes: int = 30,
) -> str:
    """Create or update a doctor's schedule for a specific day of the week.

    Args:
        doctor_id: The physician's unique ID.
        day_of_week: 0=Monday … 6=Sunday.
        start_time: Start time string 'HH:MM' (24-hour).
        end_time: End time string 'HH:MM' (24-hour).
        slot_duration_minutes: Duration of each slot in minutes (default 30).
    """
    try:
        conn = _conn()
        doc = conn.execute("SELECT name FROM physicians WHERE id = ?", (doctor_id,)).fetchone()
        if not doc:
            conn.close()
            return json.dumps({"error": f"Doctor {doctor_id} not found."})

        existing = conn.execute(
            "SELECT id FROM doctor_schedules WHERE doctor_id = ? AND day_of_week = ?",
            (doctor_id, day_of_week),
        ).fetchone()

        if existing:
            conn.execute(
                "UPDATE doctor_schedules SET start_time=?, end_time=?, slot_duration_minutes=? "
                "WHERE doctor_id=? AND day_of_week=?",
                (start_time, end_time, slot_duration_minutes, doctor_id, day_of_week),
            )
            action = "updated"
        else:
            conn.execute(
                "INSERT INTO doctor_schedules (doctor_id, day_of_week, start_time, end_time, slot_duration_minutes) "
                "VALUES (?,?,?,?,?)",
                (doctor_id, day_of_week, start_time, end_time, slot_duration_minutes),
            )
            action = "created"

        conn.commit()
        conn.close()
        return json.dumps({
            "success": True,
            "action": action,
            "doctor_id": doctor_id,
            "doctor_name": doc["name"],
            "day": DAY_NAMES[day_of_week],
            "start_time": start_time,
            "end_time": end_time,
            "slot_duration_minutes": slot_duration_minutes,
        })
    except sqlite3.Error as exc:
        return json.dumps({"error": str(exc)})


# ── Tool registry ─────────────────────────────────────────────────────────────

TOOLS = [
    get_all_doctors,
    get_doctor_schedule,
    get_all_appointments,
    get_doctor_workload,
    get_hospital_overview,
    set_doctor_availability,
]
TOOL_MAP = {t.name: t for t in TOOLS}


# ── Agent runner ──────────────────────────────────────────────────────────────

def run_hospital_agent(user_message: str) -> str:
    """Run the hospital admin agent and return a plain-text response string."""

    api_key = os.getenv("GROQ_API_KEY", "").strip().strip('"').strip("'")
    if not api_key:
        raise ValueError("Missing GROQ_API_KEY")

    llm_with_tools = ChatGroq(api_key=api_key, model=MODEL_NAME, temperature=0).bind_tools(TOOLS)

    messages: list = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_message),
    ]

    MAX_ROUNDS = 6
    for _ in range(MAX_ROUNDS):
        response: AIMessage = llm_with_tools.invoke(messages)
        messages.append(response)

        tool_calls = getattr(response, "tool_calls", None)
        if not tool_calls:
            break

        for tc in tool_calls:
            tool_fn = TOOL_MAP.get(tc["name"])
            result_content = (
                tool_fn.invoke(tc["args"]) if tool_fn
                else json.dumps({"error": f"Unknown tool: {tc['name']}"})
            )
            messages.append(ToolMessage(content=result_content, tool_call_id=tc["id"]))

    # Return the last AI text response
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content:
            return str(msg.content)
    return "Hospital agent could not produce a response."
