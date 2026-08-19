"""
agents.py
---------
Three cooperating agents that mirror BMC HelixGPT's agentic workflow:

  1. TriageAgent      - classifies an incoming ticket (category, priority, sentiment)
  2. ResolutionAgent  - decides AUTO_RESOLVE vs ESCALATE using retrieved KB context,
                         and drafts the response to the employee
  3. PostMortemAgent  - after resolution, generates a short incident summary
                         (mirrors BMC HelixGPT's Post Mortem Analyzer)

Each agent is a thin, single-responsibility wrapper around llm_client.call_llm,
so the reasoning step is swappable / independently testable - the same
pattern used by real agent frameworks (LangGraph, CrewAI, Agent Builder).
"""

import json
from dataclasses import dataclass, field
from typing import List

from core.llm_client import call_llm
from core.knowledge_agent import RetrievedArticle


@dataclass
class TriageResult:
    category: str
    priority: str
    sentiment: str
    summary: str


@dataclass
class ResolutionResult:
    decision: str          # AUTO_RESOLVE | ESCALATE
    reasoning: str
    draft_response: str


class TriageAgent:
    """Classifies a raw ticket into category / priority / sentiment."""

    SYSTEM_PROMPT = (
        "You are a Triage Agent for an IT service desk. Classify the ticket. "
        "Respond ONLY with JSON: "
        '{"category": "...", "priority": "Low|Medium|High", "sentiment": "...", "summary": "..."}. '
        "Valid categories: Network, Account Access, Software, Hardware, Access Management, Other."
    )

    def run(self, ticket_text: str) -> TriageResult:
        raw = call_llm(self.SYSTEM_PROMPT, f"Ticket: {ticket_text}")
        data = _safe_json(raw, fallback={
            "category": "Other", "priority": "Medium",
            "sentiment": "Neutral", "summary": ticket_text[:120],
        })
        return TriageResult(**data)


class ResolutionAgent:
    """Decides whether to auto-resolve using KB context, or escalate to a human,
    and drafts the employee-facing response either way."""

    SYSTEM_PROMPT = (
        "You are a Resolution Agent for an IT service desk. Given a ticket and "
        "retrieved knowledge-base articles, decide whether to AUTO_RESOLVE "
        "(clear, well-matched KB solution exists) or ESCALATE (no confident match, "
        "sensitive access change, or security-related). "
        'Respond ONLY with JSON: {"decision": "AUTO_RESOLVE|ESCALATE", "reasoning": "...", '
        '"draft_response": "..."}. draft_response should be written directly to the employee.'
    )

    def run(self, ticket_text: str, kb_hits: List[RetrievedArticle]) -> ResolutionResult:
        best_score = max([a.score for a in kb_hits], default=0.0)
        confidence_flag = "kb_score_high" if best_score >= 0.25 else "kb_score_low"

        context = "\n\n".join(
            f"[{a.id}] {a.title} (score={a.score})\n{a.content}" for a in kb_hits
        ) or "No relevant knowledge base articles found."

        user_prompt = (
            f"Ticket: {ticket_text}\n\n"
            f"Retrieved KB context ({confidence_flag}):\n{context}"
        )
        raw = call_llm(self.SYSTEM_PROMPT, user_prompt)
        data = _safe_json(raw, fallback={
            "decision": "ESCALATE",
            "reasoning": "Could not confidently parse a resolution; routed to human agent.",
            "draft_response": "Your ticket has been escalated to our support team.",
        })
        return ResolutionResult(**data)


class PostMortemAgent:
    """Generates a short incident summary after a ticket is closed -
    mirrors BMC HelixGPT's Post Mortem Analyzer."""

    SYSTEM_PROMPT = (
        "You are a Post-Mortem Summary Agent. Given the full ticket lifecycle "
        "(triage, KB context, decision), write a concise 3-4 sentence incident "
        "summary suitable for a service-desk report."
    )

    def run(self, ticket_text: str, triage: TriageResult, resolution: ResolutionResult) -> str:
        user_prompt = (
            f"Ticket: {ticket_text}\n"
            f"Category/Priority: {triage.category} / {triage.priority}\n"
            f"Decision: {resolution.decision}\n"
            f"Reasoning: {resolution.reasoning}"
        )
        return call_llm(self.SYSTEM_PROMPT, user_prompt)


def _safe_json(raw: str, fallback: dict) -> dict:
    """Extract JSON from an LLM response even if it's wrapped in prose or code fences."""
    try:
        start, end = raw.index("{"), raw.rindex("}") + 1
        return json.loads(raw[start:end])
    except (ValueError, json.JSONDecodeError):
        return fallback
