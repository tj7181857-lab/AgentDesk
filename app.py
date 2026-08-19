"""
AgentDesk - Agentic AI Helpdesk
--------------------------------
Streamlit demo UI. Submit an IT ticket in plain English and watch the
multi-agent pipeline triage it, retrieve knowledge, decide to resolve or
escalate, and generate a post-mortem summary - live, step by step.

Run:  streamlit run app.py
"""

import streamlit as st
from core.orchestrator import HelpdeskOrchestrator
from core.ticket_store import init_db, save_ticket, fetch_all_tickets
from core.llm_client import DEMO_MODE

st.set_page_config(page_title="AgentDesk - Agentic IT Helpdesk", page_icon="🤖", layout="wide")

init_db()

if "orchestrator" not in st.session_state:
    st.session_state.orchestrator = HelpdeskOrchestrator()

st.title("🤖 AgentDesk — Agentic AI IT Helpdesk")
st.caption("A multi-agent system that triages, resolves, and escalates IT tickets autonomously.")

if DEMO_MODE:
    st.warning(
        "Running in **DEMO MODE** (no `ANTHROPIC_API_KEY` set). "
        "The pipeline still runs end-to-end using heuristic stand-ins. "
        "Set the key in your environment for real Claude-powered reasoning.",
        icon="⚠️",
    )

tab_submit, tab_dashboard = st.tabs(["📩 Submit Ticket", "📊 Ticket Dashboard"])

with tab_submit:
    st.subheader("Submit a new IT ticket")
    example = "My VPN keeps disconnecting every 10 minutes and I can't access the shared drive."
    ticket_text = st.text_area("Describe the issue in plain English", value="", placeholder=example, height=100)

    if st.button("Run Agent Pipeline", type="primary", disabled=not ticket_text.strip()):
        with st.status("Running multi-agent pipeline...", expanded=True) as status:
            st.write("🔎 **TriageAgent** classifying ticket...")
            orchestrator = st.session_state.orchestrator
            result = orchestrator.process_ticket(ticket_text)
            st.write(f"→ Category: **{result.triage.category}** | Priority: **{result.triage.priority}** | Sentiment: {result.triage.sentiment}")

            st.write("📚 **KnowledgeAgent** retrieving relevant KB articles (RAG)...")
            if result.kb_hits:
                for hit in result.kb_hits:
                    st.write(f"→ `{hit.id}` {hit.title} (relevance: {hit.score})")
            else:
                st.write("→ No confident KB match found.")

            st.write("🧭 **ResolutionAgent** deciding: auto-resolve vs escalate...")
            st.write(f"→ Decision: **{result.resolution.decision}**")

            st.write("📝 **PostMortemAgent** generating incident summary...")
            status.update(label="Pipeline complete ✅", state="complete")

            save_ticket(
                ticket_text, result.triage, result.resolution, result.post_mortem,
                ", ".join(h.id for h in result.kb_hits),
            )

        st.divider()
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### 🧭 Decision")
            badge = "🟢 AUTO-RESOLVED" if result.resolution.decision == "AUTO_RESOLVE" else "🔴 ESCALATED TO HUMAN AGENT"
            st.markdown(f"**{badge}**")
            st.markdown(f"**Reasoning:** {result.resolution.reasoning}")
            st.markdown("**Draft response to employee:**")
            st.info(result.resolution.draft_response)
        with col2:
            st.markdown("### 📝 Post-Mortem Summary")
            st.markdown(result.post_mortem)

with tab_dashboard:
    st.subheader("Ticket history")
    tickets = fetch_all_tickets()
    if not tickets:
        st.info("No tickets processed yet — submit one in the first tab.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Total tickets", len(tickets))
        c2.metric("Auto-resolved", sum(1 for t in tickets if t["decision"] == "AUTO_RESOLVE"))
        c3.metric("Escalated", sum(1 for t in tickets if t["decision"] == "ESCALATE"))
        st.dataframe(
            [
                {
                    "Time": t["created_at"],
                    "Ticket": t["ticket_text"][:60] + ("..." if len(t["ticket_text"]) > 60 else ""),
                    "Category": t["category"],
                    "Priority": t["priority"],
                    "Decision": t["decision"],
                    "KB Matches": t["kb_matches"],
                }
                for t in tickets
            ],
            use_container_width=True,
        )
