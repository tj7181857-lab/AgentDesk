# 🤖 AgentDesk — Agentic AI IT Helpdesk

A multi-agent system that **autonomously triages, resolves, and escalates IT support tickets**, built to mirror how enterprise platforms like **BMC HelixGPT** apply agentic AI to IT Service Management (ITSM).

Instead of a single LLM call answering a question, AgentDesk runs a **pipeline of cooperating agents**, each with a single responsibility and its own decision boundary — closer to how production agentic systems (LangGraph, CrewAI, Agent Builder-style platforms) are actually architected.

```
Employee ticket (plain English)
        │
        ▼
 ┌──────────────┐   classifies category, priority, sentiment
 │ TriageAgent  │
 └──────┬───────┘
        ▼
 ┌──────────────┐   RAG: retrieves top-k relevant KB articles (TF-IDF + cosine similarity)
 │KnowledgeAgent│
 └──────┬───────┘
        ▼
 ┌──────────────┐   decides AUTO_RESOLVE vs ESCALATE, drafts the employee-facing reply
 │ResolutionAgent│
 └──────┬───────┘
        ▼
 ┌──────────────┐   generates a short incident summary for reporting
 │PostMortemAgent│
 └──────┬───────┘
        ▼
   SQLite ticket store → live Streamlit dashboard
```

## Why this maps to real ITSM platforms

| AgentDesk component | Mirrors (BMC Helix / general ITSM) |
|---|---|
| `TriageAgent` | Auto-classification / ticket routing |
| `KnowledgeAgent` (RAG) | Conversational knowledge-article retrieval (HelixGPT InsightFinder-style) |
| `ResolutionAgent` | Autonomous resolve-or-escalate decisioning |
| `PostMortemAgent` | Incident summary generation (HelixGPT Post Mortem Analyzer-style) |
| Streamlit dashboard | Ticket volume / auto-resolution-rate reporting |

## Features

- **Multi-agent pipeline** — each agent has a narrow, single responsibility and is independently testable, not one giant prompt.
- **RAG knowledge retrieval** — TF-IDF + cosine similarity over a sample IT knowledge base (no external embedding API required, runs fully offline).
- **Autonomous decisioning** — the ResolutionAgent decides to resolve or escalate based on retrieval confidence, not a hardcoded rule.
- **Persistence + dashboard** — every ticket is logged to SQLite, with a live Streamlit dashboard showing auto-resolution rate.
- **Runs with zero setup** — ships with a **DEMO MODE**: if no `ANTHROPIC_API_KEY` is set, the pipeline runs end-to-end using heuristic stand-ins for the LLM calls, so anyone cloning the repo can run it immediately. Set the key for real Claude-powered reasoning.

## Tech stack

Python · Anthropic Claude API · scikit-learn (TF-IDF retrieval) · SQLite · Streamlit

## Project structure

```
agentdesk/
├── app.py                   # Streamlit UI - submit tickets, watch the pipeline run live
├── core/
│   ├── agents.py             # TriageAgent, ResolutionAgent, PostMortemAgent
│   ├── knowledge_agent.py    # RAG retrieval over the knowledge base
│   ├── llm_client.py         # Anthropic API wrapper + demo-mode fallback
│   └── ticket_store.py       # SQLite persistence for the dashboard
├── data/
│   └── knowledge_base.json   # Sample IT knowledge base (8 articles)
├── requirements.txt
└── .env.example
```

## Getting started

```bash
git clone https://github.com/<your-username>/agentdesk.git
cd agentdesk
pip install -r requirements.txt

# Optional - for real LLM reasoning instead of demo-mode stubs:
export ANTHROPIC_API_KEY=sk-ant-...

streamlit run app.py
```

Open `http://localhost:8501`, submit a ticket like:

> "My VPN keeps disconnecting every 10 minutes and I can't access the shared drive."

...and watch the agents triage, retrieve, decide, and summarize in real time.

## Example run

**Input:** *"I need MFA re-registered, I got a new phone and my authenticator app is gone."*

- **TriageAgent** → Category: `Account Access`, Priority: `High`
- **KnowledgeAgent** → Retrieves `KB-007: MFA Not Working` (score 0.41)
- **ResolutionAgent** → Decision: `ESCALATE` — *"MFA re-registration is security-sensitive and requires identity verification; cannot be safely auto-resolved."*
- **PostMortemAgent** → *"Ticket concerned MFA re-registration after device replacement. Correctly escalated per security policy rather than auto-resolved, given identity-verification requirements."*

This is the kind of judgment a rules engine can't make — the agent explicitly reasons about *why* a confident KB match still shouldn't be auto-resolved.

## Possible extensions

- Swap TF-IDF retrieval for a vector DB (e.g. Chroma/FAISS) with real embeddings
- Add a second "EscalationAgent" that routes to the right human team based on category
- Add tool-calling so the agent can actually create/update tickets in a real ITSM system (Jira Service Management, ServiceNow) via API
- Multi-turn conversation support so employees can reply and the agent re-plans

## License

MIT
