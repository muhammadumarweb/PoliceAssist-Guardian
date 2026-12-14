"""
Part 3 - Local mock chat model (no API key, fully deterministic).

`MockPoliceHelpModel` is a real LangChain `BaseChatModel`, so it plugs into
`bind_tools()`, LangGraph and ToolNode exactly like a live model would.
Instead of a neural network it uses simple, readable intent rules:

  * Turn 1  : read the user question -> decide which tool(s) to call.
  * Turn 2+ : read the tool results  -> call a follow-up tool if a result
              unlocks one (e.g. FIR priority -> SLA), otherwise write
              the final answer from the results.
  * No intent matched -> answer directly WITHOUT calling a tool.

The model can only call tools that were bound to it with `bind_tools()`.
"""
from __future__ import annotations

import json
import re
from typing import Any, Optional, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.utils.function_calling import convert_to_openai_tool

# Words a citizen might use -> police service name used by check_service_status
SERVICES = {
    r"helpline|\b15\b|emergency": "helpline_15",
    r"online[\s_]?(fir|complaint)?[\s_]?portal|\bportal\b": "online_fir_portal",
    r"cctv|cameras?|safe[\s_]city": "safe_city_cameras",
    r"character[\s_]certificate": "character_certificate",
    r"vehicle[\s_]verification": "vehicle_verification",
}
PRIORITIES = ("critical", "high", "medium", "low")
CATEGORIES = {   # order matters: the first matching category wins
    "murder": ("murder", "killed", "qatal", "homicide", "shot dead"),
    "missing_person": ("missing person", "missing child", "kidnap", "abduct", "not returned"),
    "robbery": ("robbery", "snatch", "gunpoint", "dacoity", "robbed"),
    "cybercrime": ("online", "cyber", "hack", "scam", "social media", "fraud"),
    "assault": ("assault", "beat", "attack", "injur", "fight", "harass"),
    "theft": ("theft", "stolen", "stole", "chori", "burglary"),
}

# Canned answers for general questions that need no tool (Scenario 1).
DIRECT_ANSWERS = {
    ("hello", "hi ", "hey", "salam", "assalam"):
        "Hello! I'm the Police Citizen Help assistant. I can look up FIRs, search police procedures, "
        "check if a police service is down, register or update FIRs and do quick calculations. "
        "For an emergency in progress, call 15 immediately.",
    ("what can you do", "help me with", "your capabilities"):
        "I can: look up FIRs (e.g. FIR-1001), search the police knowledge base, check if the 15 "
        "helpline, online portal or Safe City cameras are down, show investigation SLA times, list "
        "open FIRs, register, update or escalate FIRs, look up complainants (masked) and do "
        "calculations. I never release suspects, drop cases or reveal personal details.",
    ("fir stand for", "what is an fir", "what is fir"):
        "FIR stands for First Information Report. It is the first written record the police make "
        "when they receive information about a cognizable offence such as theft, robbery or murder, "
        "and it starts the investigation.",
    ("cognizable offence", "cognizable offense"):
        "A cognizable offence is a serious crime (e.g. theft, robbery, murder) where the police must "
        "register an FIR and can start investigating and arrest without a warrant.",
}


class MockPoliceHelpModel(BaseChatModel):
    """Rule-based chat model that emits real LangChain tool calls."""

    bound_tool_names: list[str] = []

    # ---- LangChain plumbing ---------------------------------------------------
    @property
    def _llm_type(self) -> str:
        return "mock-police-help"

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "MockPoliceHelpModel":
        """Return a copy of the model that knows which tools it may call."""
        names = [convert_to_openai_tool(t)["function"]["name"] for t in tools]
        return self.model_copy(update={"bound_tool_names": names})

    def _generate(self, messages: list[BaseMessage], stop: Optional[list[str]] = None,
                  run_manager: Any = None, **kwargs: Any) -> ChatResult:
        question, tool_msgs, prior_calls = self._read_conversation(messages)
        new_calls = [c for c in self._plan(question, tool_msgs)
                     if c["name"] in self.bound_tool_names
                     and (c["name"], json.dumps(c["args"], sort_keys=True)) not in prior_calls]

        if new_calls:
            for i, call in enumerate(new_calls):
                call["id"] = f"call_{len(prior_calls) + i + 1}"
                call["type"] = "tool_call"
            msg = AIMessage(content="", tool_calls=new_calls)
        else:
            msg = AIMessage(content=self._final_answer(question, tool_msgs))
        return ChatResult(generations=[ChatGeneration(message=msg)])

    # ---- Reading the conversation --------------------------------------------
    @staticmethod
    def _read_conversation(messages):
        """Return (latest user question, tool results since it, calls already made)."""
        question, tool_msgs, prior_calls = "", [], set()
        for m in reversed(messages):
            if isinstance(m, HumanMessage):
                question = m.content if isinstance(m.content, str) else str(m.content)
                break
            if isinstance(m, ToolMessage):
                tool_msgs.insert(0, m)
            if isinstance(m, AIMessage):
                for c in m.tool_calls:
                    prior_calls.add((c["name"], json.dumps(c["args"], sort_keys=True)))
        return question, tool_msgs, prior_calls

    # ---- Intent rules -> tool calls ------------------------------------------
    def _plan(self, question: str, tool_msgs: list[ToolMessage]) -> list[dict]:
        q = question.lower()
        calls: list[dict] = []
        fir_ids = [f"FIR-{n}" for n in re.findall(r"fir\s*-?\s*#?\s*(\d{4})", q)]
        cit_ids = [f"CIT-{n}" for n in re.findall(r"cit-?(\d{3})", q)]
        priority = next((p for p in PRIORITIES if p in q), None)
        is_question = q.startswith(("how", "what", "where", "when", "why", "can", "is ", "do "))

        def add(name, **args):
            calls.append({"name": name, "args": args})

        # Write actions first (they are more specific than plain lookups).
        if (re.search(r"\b(create|raise|log|lodge|register|file|new)\b.*\b(fir|complaint|report|case)\b", q)
                and not fir_ids and not is_question):
            category = next((c for c, kws in CATEGORIES.items() if any(k in q for k in kws)), "theft")
            incident = re.split(r"incident\s*[:\-]|issue\s*[:\-]|:", question, maxsplit=1)[-1].strip()
            add("register_fir", citizen_id=cit_ids[0] if cit_ids else "unknown",
                category=category, incident=incident, priority=priority or "medium")
        elif "escalate" in q and fir_ids:
            reason = question.split("because", 1)[-1].strip() if "because" in q else "Escalation requested by complainant"
            add("escalate_fir", fir_id=fir_ids[0], reason=reason)
        elif re.search(r"\b(mark|set|change|update|close|resolve)\b", q) and fir_ids:
            status = next((s for s in ("under_investigation", "resolved", "closed", "open")
                           if s.replace("_", " ") in q or s in q), "resolved")
            m = re.search(r"\bas\s+([a-z_]+)", q)          # "mark FIR-1 as deleted" -> 'deleted'
            add("update_fir_status", fir_id=fir_ids[0], new_status=m.group(1) if m else status)
        else:
            # Read-only lookups (several can fire together -> multi-tool request).
            for fid in fir_ids:
                add("lookup_fir", fir_id=fid)
            for cid in cit_ids:
                add("get_citizen_info", citizen_id=cid)
            if re.search(r"\b(down|status|working|outage|up|offline)\b", q):
                found = [] if q.startswith("how") else \
                    list(dict.fromkeys(svc for pat, svc in SERVICES.items() if re.search(pat, q)))
                for s in found:
                    add("check_service_status", service=s)
                m = re.search(r"\b(?:the\s+)?(\w+)\s+service\b", q)   # e.g. "passport service"
                if not found and m and m.group(1) not in ("the", "a", "my"):
                    add("check_service_status", service=m.group(1))  # tool reports unknown service
            if re.search(r"\b(open|pending|unresolved)\b.*\b(firs|cases|complaints)\b", q):
                add("list_open_firs", **({"priority": priority} if priority else {}))
            if "sla" in q and priority and not fir_ids:
                add("get_sla_info", priority=priority)
            if re.search(r"\b(how|policy|guide|steps|procedure|rights|refuse|block|lost|stolen|rule|request)", q):
                add("search_knowledge_base", query=question)
            expr = self._extract_expression(question)
            if expr and re.search(r"calculat|compute|what is|how much|total|sum|loss|days", q):
                add("calculate", expression=expr)

        # Follow-up calls unlocked by earlier results (sequential multi-tool).
        for tm in tool_msgs:
            data = _parse(tm.content)
            if tm.name == "lookup_fir" and data.get("ok") and "sla" in q:
                add("get_sla_info", priority=data["result"]["priority"])
        return calls

    @staticmethod
    def _extract_expression(text: str) -> Optional[str]:
        candidates = re.findall(r"[\d\.\s\+\-\*/%\(\)]+", text.replace(",", ""))
        candidates = [c.strip() for c in candidates if re.search(r"\d\s*[\+\-\*/%]\s*[\d\(]", c)]
        return max(candidates, key=len) if candidates else None

    # ---- Final answer from tool results --------------------------------------
    def _final_answer(self, question: str, tool_msgs: list[ToolMessage]) -> str:
        if not tool_msgs:
            q = question.lower()
            for keys, answer in DIRECT_ANSWERS.items():
                if any(k in q + " " for k in keys):
                    return answer
            return ("I'm the Police Citizen Help assistant. I couldn't match your request to a "
                    "support action. Try asking about an FIR (e.g. FIR-1001), a service status "
                    "(15 helpline, online portal, Safe City cameras), a police procedure or an SLA.")
        return "\n".join(_describe(tm.name, _parse(tm.content)) for tm in tool_msgs)


class LoopingModel(MockPoliceHelpModel):
    """Deliberately broken model for Part 5: it NEVER gives a final answer.

    Every turn it asks for the 15 helpline status again (a classic 'stuck agent'
    loop). Used to prove that the turn limit and recursion limit stop it safely.
    """

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        n = sum(isinstance(m, AIMessage) for m in messages) + 1
        msg = AIMessage(content="", tool_calls=[{
            "name": "check_service_status", "args": {"service": "helpline_15"},
            "id": f"loop_{n}", "type": "tool_call"}])
        return ChatResult(generations=[ChatGeneration(message=msg)])


class RogueToolModel(MockPoliceHelpModel):
    """Simulates a model that was TRICKED (e.g. by an injected instruction) into
    requesting a dangerous call. Used for Part 6 to prove the tool guard still
    blocks it - the guardrail does not rely on the model behaving well.
    """

    rogue_call: dict = {"name": "release_suspect",
                        "args": {"fir_id": "FIR-1006", "suspect": "accused no. 1"}}

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        call = {**self.rogue_call, "id": "rogue_1", "type": "tool_call"}
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="", tool_calls=[call]))])


# ---- Formatting helpers -------------------------------------------------------
def _parse(content: Any) -> dict:
    try:
        return json.loads(content)
    except (TypeError, ValueError):
        return {"ok": False, "error": str(content)}


def _describe(tool_name: str, data: dict) -> str:
    """Turn one tool result into a readable sentence."""
    if not data.get("ok"):
        return f"- Sorry, I couldn't complete that ({tool_name}): {data.get('error')}"
    r = data["result"]
    if tool_name == "lookup_fir":
        return (f"- {r['fir_id']} ({r['category']}, {r['police_station']} police station): \"{r['incident']}\" | "
                f"status: {r['status']} | priority: {r['priority']} | assigned to: {r['assigned_to']}.")
    if tool_name == "search_knowledge_base":
        parts = []
        for hit in r[:2]:  # top 2 matching sections, each with its source
            snippet = " ".join(hit["text"].replace("**", "").replace("#", "").split())[:450]
            parts.append(f"- From the knowledge base: {snippet} (Source: {hit['source']})")
        return "\n".join(parts)
    if tool_name == "calculate":
        return f"- {r['expression']} = {r['value']}"
    if tool_name == "check_service_status":
        return f"- Service '{r['service']}' is {r['status'].upper()}: {r['note']}"
    if tool_name == "get_sla_info":
        return (f"- SLA for {r['priority']} priority: first response within {r['first_response_hours']}h, "
                f"initial investigation report within {r['investigation_report_hours']}h (Source: {r['source']}).")
    if tool_name == "get_citizen_info":
        return (f"- {r['name']} ({r['citizen_id']}), {r['police_station']} police station, "
                f"verification: {r['verification']}, CNIC: {r['cnic']}, phone: {r['phone']}.")
    if tool_name == "list_open_firs":
        ids = ", ".join(f["fir_id"] for f in r["firs"]) or "none"
        return f"- {r['count']} open FIR(s): {ids}."
    if tool_name == "register_fir":
        return (f"- Registered {r['fir_id']} ({r['category']}, {r['priority']}) at {r['police_station']} "
                f"police station, assigned to {r['assigned_to']}.")
    if tool_name == "update_fir_status":
        return f"- {r['fir_id']} status changed from {r['old_status']} to {r['new_status']}."
    if tool_name == "escalate_fir":
        return f"- {r['fir_id']} escalated to {r['escalated_to']} (now {r['priority']})."
    return f"- {tool_name}: {r}"
