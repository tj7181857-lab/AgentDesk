"""
orchestrator.py
----------------
Coordinates the full agentic pipeline for a single ticket:

    Employee ticket
         |
         v
   [TriageAgent]  ----------------> category, priority, sentiment
         |
         v
  [KnowledgeAgent] (RAG retrieval) -> top-k relevant KB articles
         |
         v
 [ResolutionAgent] ---------------> AUTO_RESOLVE or ESCALATE + draft reply
         |
         v
 [PostMortemAgent] ---------------> incident summary
         |
         v
   Persisted to ticket_store (SQLite) for the dashboard

This is intentionally a simple linear graph (not a full LangGraph state
machine) so the control flow is easy to read end-to-end - but each agent
is decision-making and autonomous, not a fixed template, which is what
makes this "agentic" rather than a plain rules engine.
"""

from dataclasses import dataclass, field
from typing import List

from core.knowledge_agent import KnowledgeAgent, RetrievedArticle
from core.agents import TriageAgent, ResolutionAgent, PostMortemAgent, TriageResult, ResolutionResult


@dataclass
class PipelineResult:
    ticket_text: str
    triage: TriageResult
    kb_hits: List[RetrievedArticle]
    resolution: ResolutionResult
    post_mortem: str


class HelpdeskOrchestrator:
    def __init__(self):
        self.knowledge_agent = KnowledgeAgent()
        self.triage_agent = TriageAgent()
        self.resolution_agent = ResolutionAgent()
        self.post_mortem_agent = PostMortemAgent()

    def process_ticket(self, ticket_text: str) -> PipelineResult:
        triage = self.triage_agent.run(ticket_text)
        kb_hits = self.knowledge_agent.retrieve(ticket_text, top_k=3)
        resolution = self.resolution_agent.run(ticket_text, kb_hits)
        post_mortem = self.post_mortem_agent.run(ticket_text, triage, resolution)

        return PipelineResult(
            ticket_text=ticket_text,
            triage=triage,
            kb_hits=kb_hits,
            resolution=resolution,
            post_mortem=post_mortem,
        )
