"""
agents/supervisor.py

LangGraph Supervisor that routes between PatientAgent and HospitalAgent.

Graph topology:
  START → supervisor_node
  supervisor_node → patient_agent_node  (patient triage / booking queries)
  supervisor_node → hospital_agent_node (hospital admin / operations queries)
  supervisor_node → END                 (once the task is complete)
  patient_agent_node  → supervisor_node
  hospital_agent_node → supervisor_node
"""

from __future__ import annotations

import os
from typing import Annotated, Literal, Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Command
from pydantic import BaseModel
from typing_extensions import TypedDict

from agents.patient_agent import PatientTriageResult, run_patient_agent
from agents.hospital_agent import run_hospital_agent

MODEL_NAME = "llama-3.3-70b-versatile"

SUPERVISOR_PROMPT = """You are a medical system supervisor that routes incoming requests to the correct specialist agent.

You have two agents:

1. patient_agent  — handles everything patient-facing:
   - Symptom triage and severity assessment
   - Booking appointments for patients
   - Checking a patient's medical history, medications, past interactions
   - Any message that starts from or is about a specific patient's health complaint

2. hospital_agent — handles hospital operations and administration:
   - Listing all doctors and their designations / hierarchies
   - Viewing or updating doctor schedules and availability
   - Viewing all appointments across the hospital
   - Hospital-wide statistics and workload reports
   - Any administrative or operational hospital query

Rules:
- If the last message is from a specialist agent (name="patient_agent" or name="hospital_agent")
  AND the agent has produced a complete response, return next="FINISH".
- Otherwise route to the most appropriate agent.
- Never route to the same agent twice in a row unless the first response was clearly incomplete.
"""


# ── Shared state ──────────────────────────────────────────────────────────────

class SupervisorState(TypedDict):
    messages: Annotated[list, add_messages]
    next: str
    patient_id: Optional[int]
    patient_name: Optional[str]
    triage_result: Optional[dict]    # filled by patient_agent_node
    hospital_result: Optional[dict]  # filled by hospital_agent_node


# ── Routing schema ────────────────────────────────────────────────────────────

class RouteDecision(BaseModel):
    next: Literal["patient_agent", "hospital_agent", "FINISH"]
    reasoning: str


# ── Supervisor node ───────────────────────────────────────────────────────────

def supervisor_node(state: SupervisorState) -> Command[Literal["patient_agent", "hospital_agent", "__end__"]]:
    api_key = os.getenv("GROQ_API_KEY", "").strip().strip('"').strip("'")
    if not api_key:
        raise ValueError("Missing GROQ_API_KEY")

    llm = ChatGroq(api_key=api_key, model=MODEL_NAME, temperature=0)
    structured_llm = llm.with_structured_output(RouteDecision)

    decision: RouteDecision = structured_llm.invoke(
        [SystemMessage(content=SUPERVISOR_PROMPT)] + list(state["messages"])
    )

    if decision.next == "FINISH":
        return Command(goto=END)

    return Command(goto=decision.next, update={"next": decision.next})


# ── Patient agent node ────────────────────────────────────────────────────────

def patient_agent_node(state: SupervisorState) -> Command[Literal["supervisor"]]:
    # Find the last HumanMessage
    human_messages = [m for m in state["messages"] if isinstance(m, HumanMessage)]
    user_message = human_messages[-1].content if human_messages else ""

    patient_id   = state.get("patient_id")
    patient_name = state.get("patient_name") or "Patient"

    result: PatientTriageResult = run_patient_agent(
        patient_id=patient_id,
        patient_name=patient_name,
        user_message=user_message,
    )

    triage_dict = result.model_dump()

    return Command(
        goto="supervisor",
        update={
            "triage_result": triage_dict,
            "messages": [
                AIMessage(
                    content=result.agent_response,
                    name="patient_agent",
                )
            ],
        },
    )


# ── Hospital agent node ───────────────────────────────────────────────────────

def hospital_agent_node(state: SupervisorState) -> Command[Literal["supervisor"]]:
    human_messages = [m for m in state["messages"] if isinstance(m, HumanMessage)]
    user_message = human_messages[-1].content if human_messages else ""

    response_text = run_hospital_agent(user_message=user_message)

    return Command(
        goto="supervisor",
        update={
            "hospital_result": {"response": response_text},
            "messages": [
                AIMessage(
                    content=response_text,
                    name="hospital_agent",
                )
            ],
        },
    )


# ── Build graph ───────────────────────────────────────────────────────────────

def _build_supervisor_graph():
    builder = StateGraph(SupervisorState)

    builder.add_node("supervisor",      supervisor_node)
    builder.add_node("patient_agent",   patient_agent_node)
    builder.add_node("hospital_agent",  hospital_agent_node)

    builder.add_edge(START, "supervisor")
    # Command handles routing from supervisor → agents and back;
    # explicit edges are not required when using Command's goto.

    return builder.compile()


_graph = _build_supervisor_graph()


# ── Public entry point ────────────────────────────────────────────────────────

def run_supervisor(
    message: str,
    patient_id: Optional[int] = None,
    patient_name: Optional[str] = None,
) -> SupervisorState:
    """
    Invoke the supervisor graph with a user message.

    Args:
        message:      The incoming user message text.
        patient_id:   Patient DB ID (if known; None for anonymous / hospital admin).
        patient_name: Patient display name (optional).

    Returns:
        Final SupervisorState containing triage_result or hospital_result.
    """
    initial_state: SupervisorState = {
        "messages":       [HumanMessage(content=message)],
        "next":           "",
        "patient_id":     patient_id,
        "patient_name":   patient_name or "Unknown",
        "triage_result":  None,
        "hospital_result": None,
    }
    final_state: SupervisorState = _graph.invoke(initial_state)
    return final_state
