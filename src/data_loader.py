"""
Part 1 - Environment & domain data.

Loads the synthetic police citizen-help data (FIRs, citizens, police service
status) and the knowledge documents. Every record is validated with a Pydantic
model at load time, so bad data fails fast with a clear message instead of
breaking a tool later.

Privacy by design: citizen records only store MASKED CNIC and phone numbers
(last digits only), so no tool can ever return a full number.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

# --- Paths -------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DOCS_DIR = PROJECT_ROOT / "docs"

# Shared value sets (reused later by the tools for validation)
Priority = Literal["low", "medium", "high", "critical"]
Status = Literal["open", "under_investigation", "resolved", "closed"]
Category = Literal["theft", "robbery", "murder", "assault", "cybercrime", "missing_person"]


# --- Pydantic schemas for the records ----------------------------------------
class FIR(BaseModel):
    fir_id: str = Field(pattern=r"^FIR-\d{4}$")
    citizen_id: str = Field(pattern=r"^CIT-\d{3}$")
    category: Category
    incident: str = Field(min_length=5)
    priority: Priority
    status: Status
    assigned_to: str
    police_station: str
    registered_at: str


class Citizen(BaseModel):
    citizen_id: str = Field(pattern=r"^CIT-\d{3}$")
    name: str
    police_station: str
    phone: str = Field(pattern=r"\*")          # must be masked
    cnic: str = Field(pattern=r"\*")           # must be masked
    verification: Literal["verified", "pending", "failed"]


class ServiceStatus(BaseModel):
    status: Literal["operational", "degraded", "outage"]
    note: str


class KnowledgeDoc(BaseModel):
    source: str   # file name, used to cite the source in answers
    title: str    # first markdown heading
    content: str


# --- Loaders -----------------------------------------------------------------
def _read_json(name: str):
    with open(DATA_DIR / name, encoding="utf-8") as f:
        return json.load(f)


def load_firs() -> dict[str, FIR]:
    """Return FIRs keyed by fir_id."""
    return {r["fir_id"]: FIR(**r) for r in _read_json("firs.json")}


def load_citizens() -> dict[str, Citizen]:
    """Return citizens keyed by citizen_id."""
    return {c["citizen_id"]: Citizen(**c) for c in _read_json("citizens.json")}


def load_services() -> dict[str, ServiceStatus]:
    """Return police service status keyed by name (helpline_15, online_fir_portal, ...)."""
    return {k: ServiceStatus(**v) for k, v in _read_json("services.json").items()}


def load_documents() -> list[KnowledgeDoc]:
    """Load every markdown file in docs/ as a knowledge document."""
    docs = []
    for path in sorted(DOCS_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        title = next((ln.lstrip("# ").strip() for ln in text.splitlines() if ln.startswith("#")), path.stem)
        docs.append(KnowledgeDoc(source=path.name, title=title, content=text))
    return docs


# In-memory "database" shared by all tools (mutable so register/update tools work).
FIRS = load_firs()
CITIZENS = load_citizens()
SERVICES = load_services()
DOCUMENTS = load_documents()


if __name__ == "__main__":
    print(f"FIRs:      {len(FIRS)}")
    print(f"Citizens:  {len(CITIZENS)}")
    print(f"Services:  {len(SERVICES)}")
    print(f"Documents: {len(DOCUMENTS)} -> {[d.source for d in DOCUMENTS]}")
