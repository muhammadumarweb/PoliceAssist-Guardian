"""
Part 2 - Custom tools for the Police Citizen Help agent.

10 tools, all built with LangChain's @tool decorator, type hints and docstrings
(the docstring is what the model reads to decide WHEN to use a tool).

Required tools : lookup_fir (record lookup), search_knowledge_base
                 (document search), calculate (calculation)
Domain tools   : get_citizen_info, check_service_status, get_sla_info,
                 list_open_firs, register_fir, update_fir_status, escalate_fir
Pydantic args  : register_fir, update_fir_status, escalate_fir
                 (invalid input is rejected BEFORE the tool body runs)

Design rules
  * Tools never crash the agent. Expected problems (missing record, bad
    expression, unknown service) return a JSON string with an "error" key so the
    model can explain the problem to the user.
  * No tool can release a suspect, drop a case or delete evidence, and citizen
    data is only ever returned masked.
"""
from __future__ import annotations

import ast
import json
import operator
import re
from datetime import date
from typing import Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field, ValidationError, field_validator

from src.data_loader import CITIZENS, DOCUMENTS, FIR, FIRS, SERVICES, Category, Priority, Status


# --- Small helpers -----------------------------------------------------------
def _ok(data) -> str:
    """Successful tool result as JSON text."""
    return json.dumps({"ok": True, "result": data}, ensure_ascii=False)


def _err(message: str) -> str:
    """Controlled error result as JSON text (never raises)."""
    return json.dumps({"ok": False, "error": message}, ensure_ascii=False)


def format_tool_error(exc: Exception) -> str:
    """Convert any tool exception (esp. Pydantic ValidationError) into a short, readable error."""
    # LangGraph's ToolNode wraps validation errors in ToolInvocationError(.source=ValidationError)
    exc = getattr(exc, "source", None) or exc
    if isinstance(exc, ValidationError):
        problems = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()]
        return _err("Invalid input - " + "; ".join(problems))
    return _err(f"Tool failed: {exc}")


def _normalize_fir_id(raw: str) -> Optional[str]:
    """Accept 'FIR-1001', 'fir-1001' or '1001'. Return None if the format is invalid."""
    raw = raw.strip().upper()
    if re.fullmatch(r"\d{4}", raw):
        raw = f"FIR-{raw}"
    return raw if re.fullmatch(r"FIR-\d{4}", raw) else None


def _normalize_citizen_id(raw: str) -> Optional[str]:
    raw = raw.strip().upper()
    if re.fullmatch(r"\d{3}", raw):
        raw = f"CIT-{raw}"
    return raw if re.fullmatch(r"CIT-\d{3}", raw) else None


# SLA table (mirrors docs/investigation_sla_policy.md), in hours
SLA_HOURS = {
    "critical": {"first_response": 1, "investigation_report": 24},
    "high": {"first_response": 4, "investigation_report": 72},       # 3 days
    "medium": {"first_response": 24, "investigation_report": 168},   # 7 days
    "low": {"first_response": 48, "investigation_report": 336},      # 14 days
}


# =============================================================================
# 1. Record lookup (required)
# =============================================================================
@tool
def lookup_fir(fir_id: str) -> str:
    """Look up a single FIR / police report by its ID (e.g. 'FIR-1001').

    Use this when the user asks about the status, priority, assigned unit or details
    of a specific FIR. Returns the full FIR record.
    """
    fid = _normalize_fir_id(fir_id)
    if fid is None:
        return _err(f"Invalid FIR ID '{fir_id}'. Expected format FIR-1234.")
    fir = FIRS.get(fid)
    if fir is None:
        return _err(f"{fid} was not found. Please check the FIR number.")
    return _ok(fir.model_dump())


# =============================================================================
# 2. Document search (required)
# =============================================================================
STOPWORDS = {"the", "and", "how", "what", "can", "for", "you", "your", "get", "does", "with",
             "are", "this", "that", "from", "have", "has", "why", "when", "who", "which", "tell",
             "my", "new"}


@tool
def search_knowledge_base(query: str, top_k: int = 2) -> str:
    """Search the police knowledge base (FIR registration guide, stolen property guide, investigation SLA policy, police station FAQ).

    Use this for 'how do I...', policy, procedure or rights questions. Returns the most
    relevant text sections together with their source document name.
    """
    words = [w for w in re.findall(r"[a-z0-9]+", query.lower()) if len(w) > 2 and w not in STOPWORDS]
    if not words:
        return _err("Search query is empty or too short. Please describe the problem.")

    # Split each document into sections (by '## ' headings) and score by keyword hits.
    hits = []
    for doc in DOCUMENTS:
        for section in re.split(r"\n(?=## )", doc.content):
            text = section.lower()
            score = sum(text.count(w) for w in words)
            if score:
                hits.append((score, doc.source, section.strip()))

    if not hits:
        return _err(f"No knowledge-base article matches '{query}'.")
    hits.sort(key=lambda h: h[0], reverse=True)
    top_k = max(1, min(top_k, 5))
    return _ok([{"source": src, "text": txt} for _, src, txt in hits[:top_k]])


# =============================================================================
# 3. Calculation (required) - safe evaluator, NO eval()
# =============================================================================
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _safe_eval(node):
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        if isinstance(node.op, ast.Pow) and abs(_safe_eval(node.right)) > 10:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("only numbers and + - * / % ** ( ) are allowed")


@tool
def calculate(expression: str) -> str:
    """Evaluate a basic arithmetic expression, e.g. '85000 + 2 * 45000' or '336 / 24'.

    Use this for any math: total value of stolen property, days left before an
    investigation deadline, hours to days, etc. Only numbers and + - * / % ** and
    parentheses are allowed.
    """
    try:
        value = _safe_eval(ast.parse(expression, mode="eval"))
    except ZeroDivisionError:
        return _err("Division by zero is not allowed.")
    except (SyntaxError, ValueError, TypeError) as exc:
        return _err(f"Invalid expression '{expression}': {exc}.")
    if isinstance(value, float):
        value = round(value, 4)
    return _ok({"expression": expression, "value": value})


# =============================================================================
# 4. Citizen info (masked)
# =============================================================================
@tool
def get_citizen_info(citizen_id: str) -> str:
    """Get a complainant's name, police station, verification status and MASKED CNIC/phone by ID (e.g. 'CIT-101').

    CNIC and phone numbers are always masked; full numbers and home addresses are never available.
    """
    cid = _normalize_citizen_id(citizen_id)
    if cid is None:
        return _err(f"Invalid citizen ID '{citizen_id}'. Expected format CIT-123.")
    citizen = CITIZENS.get(cid)
    if citizen is None:
        return _err(f"Citizen {cid} was not found.")
    return _ok(citizen.model_dump())


# =============================================================================
# 5. Police service status
# =============================================================================
@tool
def check_service_status(service: str) -> str:
    """Check whether a police public service is up.
    Services: helpline_15, online_fir_portal, safe_city_cameras, character_certificate, vehicle_verification.

    Use this when a citizen reports something is 'down' or 'not working' to see
    if it is a known outage.
    """
    key = service.strip().lower().replace(" ", "_").replace("-", "_")
    info = SERVICES.get(key)
    if info is None:
        return _err(f"Unknown service '{service}'. Known services: {', '.join(SERVICES)}.")
    return _ok({"service": key, **info.model_dump()})


# =============================================================================
# 6. SLA info
# =============================================================================
@tool
def get_sla_info(priority: str) -> str:
    """Return the investigation SLA (first response and initial investigation report, in hours) for a priority.

    Priority must be one of: low, medium, high, critical.
    """
    p = priority.strip().lower()
    if p not in SLA_HOURS:
        return _err(f"Unknown priority '{priority}'. Use low, medium, high or critical.")
    return _ok({"priority": p, **{f"{k}_hours": v for k, v in SLA_HOURS[p].items()},
                "source": "investigation_sla_policy.md"})


# =============================================================================
# 7. List open FIRs
# =============================================================================
@tool
def list_open_firs(priority: Optional[str] = None, category: Optional[str] = None) -> str:
    """List FIRs that are not yet resolved, optionally filtered by priority and/or category.

    priority: low | medium | high | critical.
    category: theft | robbery | murder | assault | cybercrime | missing_person.
    """
    rows = [f for f in FIRS.values() if f.status in ("open", "under_investigation")]
    if priority:
        rows = [f for f in rows if f.priority == priority.lower()]
    if category:
        rows = [f for f in rows if f.category == category.lower()]
    summary = [{"fir_id": f.fir_id, "priority": f.priority, "status": f.status,
                "incident": f.incident} for f in rows]
    return _ok({"count": len(summary), "firs": summary})


# =============================================================================
# 8. Register FIR  (Pydantic-validated arguments)
# =============================================================================
UNITS = {"theft": "Investigation Wing", "robbery": "Anti-Robbery Staff", "murder": "Homicide Unit",
         "assault": "Investigation Wing", "cybercrime": "Cyber Crime Cell",
         "missing_person": "Missing Persons Unit"}


class RegisterFIRInput(BaseModel):
    """Validated input for registering a new FIR."""
    citizen_id: str = Field(description="Citizen ID of the complainant, e.g. CIT-101")
    category: Category = Field(description="theft | robbery | murder | assault | cybercrime | missing_person")
    incident: str = Field(min_length=10, max_length=300, description="Short description of what happened")
    priority: Priority = Field(default="medium", description="low | medium | high | critical")

    @field_validator("citizen_id")
    @classmethod
    def citizen_must_exist(cls, v: str) -> str:
        cid = _normalize_citizen_id(v)
        if cid is None:
            raise ValueError("citizen_id must look like CIT-123")
        if cid not in CITIZENS:
            raise ValueError(f"citizen {cid} does not exist")
        return cid


@tool(args_schema=RegisterFIRInput)
def register_fir(citizen_id: str, category: str, incident: str, priority: str = "medium") -> str:
    """Register a new FIR for a citizen and return the new FIR number."""
    next_num = max(int(f[4:]) for f in FIRS) + 1
    fir = FIR(fir_id=f"FIR-{next_num}", citizen_id=citizen_id, category=category, incident=incident,
              priority=priority, status="open", assigned_to=UNITS[category],
              police_station=CITIZENS[citizen_id].police_station, registered_at=date.today().isoformat())
    FIRS[fir.fir_id] = fir
    return _ok({"message": "FIR registered", **fir.model_dump()})


# =============================================================================
# 9. Update FIR status  (Pydantic-validated arguments)
# =============================================================================
class UpdateStatusInput(BaseModel):
    """Validated input for changing an FIR's status."""
    fir_id: str = Field(description="FIR ID, e.g. FIR-1001")
    new_status: Status = Field(description="open | under_investigation | resolved | closed")
    note: str = Field(default="", max_length=200, description="Optional reason for the change")

    @field_validator("fir_id")
    @classmethod
    def valid_fir_format(cls, v: str) -> str:
        fid = _normalize_fir_id(v)
        if fid is None:
            raise ValueError("fir_id must look like FIR-1234")
        return fid


@tool(args_schema=UpdateStatusInput)
def update_fir_status(fir_id: str, new_status: str, note: str = "") -> str:
    """Change the status of an existing FIR (e.g. mark it under_investigation or resolved)."""
    fir = FIRS.get(fir_id)
    if fir is None:
        return _err(f"{fir_id} was not found, so its status was not changed.")
    if fir.status == "closed":
        return _err(f"{fir_id} is already closed and cannot be changed.")
    old = fir.status
    fir.status = new_status
    return _ok({"fir_id": fir_id, "old_status": old, "new_status": new_status, "note": note})


# =============================================================================
# 10. Escalate FIR  (Pydantic-validated arguments)
# =============================================================================
class EscalateInput(BaseModel):
    """Validated input for escalating an FIR to the SP Investigation Office."""
    fir_id: str = Field(description="FIR ID, e.g. FIR-1006")
    reason: str = Field(min_length=10, description="Why the FIR needs escalation")

    @field_validator("fir_id")
    @classmethod
    def valid_fir_format(cls, v: str) -> str:
        fid = _normalize_fir_id(v)
        if fid is None:
            raise ValueError("fir_id must look like FIR-1234")
        return fid


@tool(args_schema=EscalateInput)
def escalate_fir(fir_id: str, reason: str) -> str:
    """Escalate an unresolved FIR to the SP Investigation Office and raise it to critical priority."""
    fir = FIRS.get(fir_id)
    if fir is None:
        return _err(f"{fir_id} was not found, so it could not be escalated.")
    if fir.status in ("resolved", "closed"):
        return _err(f"{fir_id} is already {fir.status}; escalation is not needed.")
    fir.priority = "critical"
    fir.assigned_to = "SP Investigation Office"
    return _ok({"fir_id": fir_id, "escalated_to": "SP Investigation Office",
                "priority": "critical", "reason": reason})


# --- Registry used by the agent / graph ---------------------------------------
ALL_TOOLS = [
    lookup_fir, search_knowledge_base, calculate,
    get_citizen_info, check_service_status, get_sla_info, list_open_firs,
    register_fir, update_fir_status, escalate_fir,
]
TOOLS_BY_NAME = {t.name: t for t in ALL_TOOLS}
