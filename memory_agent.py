"""
memory_agent.py

LangChain tool-calling memory agent powered by ChatGroq.

The agent receives a patient message and can dynamically call three tools:
  - get_surgery_history      → retrieves all surgeries for the patient
  - get_previous_interactions → retrieves last 5 chat interactions
  - get_active_medications   → retrieves active medications

After gathering context via tools, it returns a structured TriageResult.
"""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Literal, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

# ── Constants ────────────────────────────────────────────────────────────────

DB_PATH = Path(__file__).with_name("database.db")
MODEL_NAME = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = """You are an expert medical triage assistant with access to the patient's full medical record.

When a patient sends a message:
1. ALWAYS call get_surgery_history to check their surgical background.
2. ALWAYS call get_previous_interactions to understand past complaints and trends.
3. Call get_active_medications if the current symptom may interact with their medications.
4. Use all retrieved context to provide an accurate, personalised triage response.

After gathering context, respond with:
- symptom: the primary symptom or complaint (concise, clinical description)
- severity: one of "low", "medium", or "high"
- decision: "urgent_appointment" if the patient needs to see a doctor soon, otherwise "info"
- agent_response: a warm, clear message to the patient that references their specific history

Rules:
- If the patient has cardiac surgery history and reports chest pain → always HIGH severity + urgent_appointment
- If the patient references a recurring symptom that was previously medium/high → bump severity up
- Always reference specific surgeries or medications when relevant to the current complaint
- Never fabricate medical information
"""

# ── Pydantic output schema ────────────────────────────────────────────────────


class TriageResult(BaseModel):
    """Structured triage output returned by the memory agent."""

    symptom: str = Field(description="Primary symptom or complaint, clinical description")
    severity: Literal["low", "medium", "high"] = Field(
        description="Severity level: low, medium, or high"
    )
    decision: Literal["info", "urgent_appointment"] = Field(
        description="Action: 'info' for self-care guidance, 'urgent_appointment' to book a doctor"
    )
    agent_response: str = Field(
        description="Patient-facing response referencing their medical history"
    )
    memory_snapshot_json: str = Field(
        default="{}",
        description="JSON string summarising the context the agent used",
    )


# ── DB helper ────────────────────────────────────────────────────────────────


def _get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# ── LangChain tools ──────────────────────────────────────────────────────────


@tool
def get_surgery_history(patient_id: int) -> str:
    """
    Retrieve the complete surgical history for a patient.

    Returns a JSON string listing all surgeries with surgery_name, surgery_date, and notes.
    Use this to understand a patient's surgical background before assessing their current complaint.

    Args:
        patient_id: The unique integer ID of the patient.
    """
    try:
        conn = _get_connection()
        rows = conn.execute(
            """
            SELECT surgery_name, surgery_date, notes
            FROM surgeries
            WHERE patient_id = ?
            ORDER BY surgery_date DESC
            """,
            (patient_id,),
        ).fetchall()
        conn.close()

        surgeries = [
            {
                "surgery_name": row["surgery_name"],
                "surgery_date": row["surgery_date"],
                "notes": row["notes"] or "",
            }
            for row in rows
        ]

        if not surgeries:
            return json.dumps({"surgeries": [], "note": "No surgical history found."})
        return json.dumps({"surgeries": surgeries})

    except sqlite3.Error as exc:
        return json.dumps({"error": f"Database error: {exc}"})


@tool
def get_previous_interactions(patient_id: int) -> str:
    """
    Retrieve the last 5 chat interactions for a patient.

    Returns a JSON string with each interaction's patient_message, extracted_symptom,
    severity, risk, decision, agent_response, and created_at timestamp.
    Use this to detect recurring symptoms, worsening trends, or prior decisions.

    Args:
        patient_id: The unique integer ID of the patient.
    """
    try:
        conn = _get_connection()
        rows = conn.execute(
            """
            SELECT patient_message, extracted_symptom, severity, risk,
                   decision, agent_response, created_at
            FROM patient_interactions
            WHERE patient_id = ?
            ORDER BY created_at DESC
            LIMIT 5
            """,
            (patient_id,),
        ).fetchall()
        conn.close()

        interactions = [
            {
                "patient_message": row["patient_message"],
                "extracted_symptom": row["extracted_symptom"],
                "severity": row["severity"],
                "risk": row["risk"],
                "decision": row["decision"],
                "agent_response": row["agent_response"],
                "created_at": row["created_at"],
            }
            for row in rows
        ]

        if not interactions:
            return json.dumps(
                {"interactions": [], "note": "No previous interactions found."}
            )
        return json.dumps({"interactions": interactions})

    except sqlite3.Error as exc:
        return json.dumps({"error": f"Database error: {exc}"})


@tool
def get_active_medications(patient_id: int) -> str:
    """
    Retrieve all currently active medications for a patient.

    Returns a JSON string with each active medication's name, dosage, frequency, and notes.
    Use this when the current symptom may be related to or affected by their medication regimen.

    Args:
        patient_id: The unique integer ID of the patient.
    """
    try:
        conn = _get_connection()
        rows = conn.execute(
            """
            SELECT medication_name, dosage, frequency, notes
            FROM medications
            WHERE patient_id = ? AND usage_status = 'active'
            ORDER BY id ASC
            """,
            (patient_id,),
        ).fetchall()
        conn.close()

        medications = [
            {
                "medication_name": row["medication_name"],
                "dosage": row["dosage"],
                "frequency": row["frequency"],
                "notes": row["notes"] or "",
            }
            for row in rows
        ]

        if not medications:
            return json.dumps(
                {"medications": [], "note": "No active medications found."}
            )
        return json.dumps({"medications": medications})

    except sqlite3.Error as exc:
        return json.dumps({"error": f"Database error: {exc}"})


# ── Tool registry ─────────────────────────────────────────────────────────────

TOOLS = [get_surgery_history, get_previous_interactions, get_active_medications]

TOOL_MAP = {t.name: t for t in TOOLS}


# ── Agent runner ──────────────────────────────────────────────────────────────


def _get_groq_api_key() -> str:
    api_key = os.getenv("GROQ_API_KEY", "").strip().strip('"').strip("'")
    if not api_key:
        raise ValueError("Missing GROQ_API_KEY. Set it in the environment or .env file.")
    return api_key


def run_memory_agent(
    patient_id: Optional[int],
    patient_name: str,
    user_message: str,
) -> TriageResult:
    """
    Run the LangChain memory agent for a patient message.

    The agent:
      1. Sends the patient message to ChatGroq with tool-calling enabled.
      2. Executes any tools the LLM requests (surgery history, interactions, medications).
      3. Feeds tool results back to the LLM.
      4. Extracts a structured TriageResult from the final answer.

    Args:
        patient_id: Patient DB ID (may be None for anonymous users).
        patient_name: Patient's display name.
        user_message: The raw message sent by the patient.

    Returns:
        TriageResult with symptom, severity, decision, agent_response, memory_snapshot_json.

    Raises:
        ValueError: If GROQ_API_KEY is missing.
        RuntimeError: If the agent fails to produce a valid triage result.
    """
    api_key = _get_groq_api_key()

    # ── Phase 1: Tool-calling agent loop ──────────────────────────────────────
    llm_with_tools = ChatGroq(
        api_key=api_key,
        model=MODEL_NAME,
        temperature=0,
    ).bind_tools(TOOLS)

    patient_context_header = (
        f"Patient: {patient_name} (ID: {patient_id})\n"
        if patient_id
        else f"Patient: {patient_name} (no ID — anonymous session)\n"
    )

    messages: list = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"{patient_context_header}Message: {user_message}"),
    ]

    # Agentic tool-calling loop (max 5 rounds to prevent runaway loops)
    collected_context: dict = {}
    MAX_ROUNDS = 5

    for _ in range(MAX_ROUNDS):
        response: AIMessage = llm_with_tools.invoke(messages)
        messages.append(response)

        tool_calls = getattr(response, "tool_calls", None)
        if not tool_calls:
            # LLM is done calling tools — proceed to structured extraction
            break

        # Execute each requested tool and collect results
        for tc in tool_calls:
            tool_name = tc["name"]
            tool_args = tc["args"]
            tool_id = tc["id"]

            # If patient_id is None and tool needs it, skip gracefully
            if patient_id is None and "patient_id" in tool_args:
                result_content = json.dumps(
                    {"note": "No patient ID available — skipping tool call."}
                )
            else:
                # Inject patient_id automatically if not explicitly passed
                if patient_id is not None and "patient_id" not in tool_args:
                    tool_args = {**tool_args, "patient_id": patient_id}

                tool_fn = TOOL_MAP.get(tool_name)
                if tool_fn is None:
                    result_content = json.dumps({"error": f"Unknown tool: {tool_name}"})
                else:
                    result_content = tool_fn.invoke(tool_args)

            # Accumulate context for the memory snapshot
            try:
                parsed = json.loads(result_content)
                collected_context[tool_name] = parsed
            except json.JSONDecodeError:
                collected_context[tool_name] = result_content

            messages.append(
                ToolMessage(content=result_content, tool_call_id=tool_id)
            )

    # ── Phase 2: Structured extraction ────────────────────────────────────────
    # Use a separate LLM call with structured output to extract TriageResult
    structured_llm = ChatGroq(
        api_key=api_key,
        model=MODEL_NAME,
        temperature=0,
    ).with_structured_output(TriageResult)

    # Build a concise extraction prompt from the full conversation
    # Pull the last AI message content if available
    last_ai_content = ""
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and msg.content:
            last_ai_content = msg.content
            break

    extraction_messages = [
        SystemMessage(
            content=(
                "You are a medical data extractor. Given the conversation below, "
                "extract a structured triage result with: symptom, severity (low/medium/high), "
                "decision (info/urgent_appointment), and agent_response (patient-facing message). "
                "The agent_response must reference the patient's actual medical history if available."
            )
        ),
        HumanMessage(
            content=(
                f"Patient: {patient_name}\n"
                f"Patient message: {user_message}\n\n"
                f"Agent analysis:\n{last_ai_content}\n\n"
                f"Context gathered:\n{json.dumps(collected_context, indent=2)}"
            )
        ),
    ]

    try:
        triage: TriageResult = structured_llm.invoke(extraction_messages)
    except Exception as exc:
        raise RuntimeError(f"Structured extraction failed: {exc}") from exc

    # Attach the memory snapshot (what context was gathered)
    triage.memory_snapshot_json = json.dumps(collected_context)

    return triage
