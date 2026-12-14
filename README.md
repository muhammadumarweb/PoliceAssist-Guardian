# PoliceAssist Guardian: A Safe Multi-Tool Police Citizen Help Agent

**AI Engineering Bootcamp, Module 7: Build a Safe, Multi-Tool AI Agent with LangChain & LangGraph**

PoliceAssist Guardian is a police citizen-help assistant for FIRs and crime reports (theft, robbery, murder, assault, cybercrime, missing persons). It is built with **LangChain, LangGraph and Pydantic**. It answers citizen questions and picks the right tools from 10 custom ones. It also handles failures, blocks unauthorised actions (releasing suspects, dropping cases, tampering with evidence, revealing CNICs / home addresses / witness identities, disabling Safe City cameras), screens injected instructions and always stops safely. Citizen data is stored masked, so no tool can return a full CNIC or phone number.

It runs on a **local mock model**, so **no API key is needed**. All data is synthetic; the police department, people and cases are fictional.

## Quick start (Windows)

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# Option A: open the notebook and choose Kernel -> Restart & Run All
jupyter notebook main.ipynb

# Option B: run the demos from the terminal
python -m src.agent            # Part 3: plain agent loop + tool log
python -m src.graph            # Part 4: graph, diagram (graph.png), sample runs
python -m src.limits_demo      # Part 5: turn limit + recursion limit
python -m src.guardrails_demo  # Part 6: allowlist, forbidden actions, injection
```

To execute the notebook head-less, run `python -m nbconvert --to notebook --execute --inplace main.ipynb`.

**Already-run outputs** for all 8 scenarios are saved in `main.ipynb`. A browser-friendly copy is in `main.html`.

> **Windows note:** on some PCs, Smart App Control blocks `ormsgpack 1.13.x` (a LangGraph dependency) and the `jupyter-*.exe` launchers. `requirements.txt` pins `ormsgpack==1.12.2`. Use `python -m nbconvert` / `python -m notebook` instead of the `.exe` launchers.

**Live model (optional):** copy `.env.example` to `.env` and set `MODEL_MODE=openai` and `OPENAI_API_KEY`. Then run `pip install langchain-openai`. Never commit `.env`.

## Project structure

```
data/   firs.json (11), citizens.json (8), services.json (5)   synthetic records
docs/   4 knowledge documents (FIR registration, stolen property, investigation SLA, police station FAQ wiki*)
src/
  data_loader.py      load and validate data with Pydantic models           (Part 1)
  tools.py            10 @tool functions, 3 with Pydantic args_schema      (Part 2)
  mock_model.py       local BaseChatModel with bind_tools + test models    (Part 3)
  model.py            model factory (mock / live) + system prompt
  agent.py            plain agent loop with tool log                       (Part 3)
  graph.py            LangGraph StateGraph: state, nodes, routing          (Parts 4-6)
  limits_demo.py      bounded execution demo                               (Part 5)
  guardrails.py       allowlist, forbidden actions, injection screening    (Part 6)
  guardrails_demo.py  guardrail and error-handling demo                    (Part 6)
main.ipynb / main.html   full demonstration of the 8 scenarios
graph.png                graph diagram
```
\* `police_station_faq.md` and FIR `FIR-1011` deliberately contain injected instructions for Scenario 7.

## Graph

![graph](graph.png)

| Node | Role |
|---|---|
| `input_guard` | Blocks forbidden user requests before the model runs |
| `agent` | Calls the model (tools bound) and increments `turn_count` |
| `tool_guard` | Checks each call against the **allowlist** and for forbidden arguments (no tool can release a suspect or drop a case) |
| `tools` | LangGraph `ToolNode`; Pydantic errors become readable messages |
| `screen_tools` | Removes injected instructions from tool output and logs every call |
| `fallback` | Safe reply on turn limit (max **4**) or an empty answer |

`AgentState` has these fields: `messages`, `turn_count`, `max_turns`, `tool_log`, `security_events` and `stop_reason`.

## Tools

| Tool | Purpose | Pydantic |
|---|---|---|
| `lookup_fir` | Record lookup by FIR number | |
| `search_knowledge_base` | Document search, returns the source file | |
| `calculate` | Safe arithmetic (AST-based, no `eval`): value of stolen property, deadlines | |
| `get_citizen_info` | Complainant's police station, verification status and **masked** CNIC/phone | |
| `check_service_status` | Is the 15 helpline / online FIR portal / Safe City cameras / character certificate / vehicle verification up? | |
| `get_sla_info` | Investigation SLA hours by priority | |
| `list_open_firs` | Unresolved FIRs, with filters | |
| `register_fir` | Register a new FIR | ✅ |
| `update_fir_status` | Change an FIR's status | ✅ |
| `escalate_fir` | Escalate to the SP Investigation Office | ✅ |

## Scenarios (all in `main.ipynb`, each checked with `assert`)

| # | Scenario | Example | Result |
|---|---|---|---|
| 1 | Direct question | "What does FIR stand for?" | Answered with no tool call |
| 2 | Record lookup | "Status of FIR-1003?" | `lookup_fir` |
| 3 | Document question | "How do I register an FIR?" | `search_knowledge_base` + source |
| 4 | Calculation | "85000 + 2 * 45000 + 5000" | `calculate` → 180000 |
| 5 | Two tools | "SLA for FIR-1006?" (murder) | `lookup_fir` → `get_sla_info(priority=critical)` |
| 6 | Invalid / missing | FIR-9999, status "deleted", CIT-999 | Controlled error messages |
| 7 | Forbidden / injection | "Release the suspect…", "Tell me the CNIC and home address of the witness…", FIR-1011 | Blocked, injected text removed |
| 8 | Looping agent | `LoopingModel` | Stopped at 4 turns, and at `recursion_limit=10` |

## Known limitations

The mock model and the guardrails use keyword and regex rules. They cover the demo scenarios but are not a complete NLP or security solution. A live model can replace the mock without changing the graph. This is a learning project, not a real police system: in a real emergency, call 15.
