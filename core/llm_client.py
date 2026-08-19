"""
llm_client.py
-------------
Thin wrapper around the Anthropic API used by every agent in this project.

Runs in two modes:
  * LIVE MODE  - if ANTHROPIC_API_KEY is set, calls Claude for real reasoning.
  * DEMO MODE  - if no key is set, returns clearly-labelled rule-based stub
    responses so the whole pipeline (and the Streamlit UI) still runs
    end-to-end for demos/interviews without requiring an API key.
"""

import json
import os

DEMO_MODE = os.environ.get("ANTHROPIC_API_KEY") is None

if not DEMO_MODE:
    import anthropic
    _client = anthropic.Anthropic()

MODEL = "claude-sonnet-4-6"


def call_llm(system_prompt: str, user_prompt: str, max_tokens: int = 500) -> str:
    """Send a prompt to Claude and return plain text. Falls back to a demo
    stub if no API key is configured, so the project is runnable out of the box."""
    if DEMO_MODE:
        return _demo_stub(system_prompt, user_prompt)

    response = _client.messages.create(
        model=MODEL,
        max_tokens=max_tokens,
        system=system_prompt,
        messages=[{"role": "user", "content": user_prompt}],
    )
    return response.content[0].text


def _demo_stub(system_prompt: str, user_prompt: str) -> str:
    """Very small heuristic stand-in for Claude, used only when no API key
    is present, so `streamlit run app.py` works immediately after clone."""
    text = user_prompt.lower()

    if "classify" in system_prompt.lower():
        if any(w in text for w in ["vpn", "network", "wifi", "connection"]):
            category, priority = "Network", "High"
        elif any(w in text for w in ["password", "login", "locked", "mfa", "2fa"]):
            category, priority = "Account Access", "High"
        elif any(w in text for w in ["slow", "printer", "laptop", "hardware"]):
            category, priority = "Hardware", "Medium"
        else:
            category, priority = "Software", "Medium"
        return json.dumps({
            "category": category,
            "priority": priority,
            "sentiment": "Neutral",
            "summary": "[DEMO MODE - set ANTHROPIC_API_KEY for real LLM reasoning] "
                       "Auto-classified using keyword heuristics."
        })

    if "resolution agent" in system_prompt.lower():
        confident = "kb_score_high" in user_prompt
        decision = "AUTO_RESOLVE" if confident else "ESCALATE"
        if decision == "AUTO_RESOLVE":
            reasoning = "[DEMO MODE] High-confidence KB match found; safe to auto-resolve."
            draft = ("[DEMO MODE] Hi, based on our knowledge base this looks like a known issue. "
                     "Please follow the troubleshooting steps in the linked KB article. "
                     "Let us know if it isn't resolved and we'll escalate.")
        else:
            reasoning = "[DEMO MODE] Escalated because retrieved knowledge confidence was below threshold."
            draft = ("[DEMO MODE] Hi, we've logged your ticket and routed it to a specialist "
                     "since it needs manual review. You'll hear back shortly.")
        return json.dumps({
            "decision": decision,
            "reasoning": reasoning,
            "draft_response": draft,
        })

    if "post-mortem" in system_prompt.lower() or "summary" in system_prompt.lower():
        return ("[DEMO MODE] Incident summary: ticket was triaged, matched against the "
                "knowledge base, and resolved/escalated by the agent pipeline. "
                "Set ANTHROPIC_API_KEY to generate a real narrative summary via Claude.")

    return "[DEMO MODE - no ANTHROPIC_API_KEY set] Draft response would appear here."
