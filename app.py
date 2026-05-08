"""
EventFinder — NLP Assignment
A natural-language event discovery app powered by LLM tag extraction + web scraping.

Run:
    streamlit run app.py
"""

import streamlit as st
from llm import generate_tags
from search import search_events
from rerank import rerank_events

# ─── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="EventFinder",
    page_icon="🔍",
    layout="wide",
)

st.title("🔍 EventFinder")
st.caption("Describe the kind of event you're looking for — in plain English.")

# ─── Sidebar: API key + settings ────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")
    api_key = st.text_input("Groq API key", type="password",
                            help="Get one at https://console.groq.com/")
    st.markdown("---")
    max_results = st.slider("Max results per source", 3, 20, 10)
    st.markdown("**Sources searched**")
    use_eventbrite = st.checkbox("Eventbrite", value=True)
    use_meetup     = st.checkbox("Meetup", value=True)
    use_luma       = st.checkbox("Luma", value=True)
    st.markdown("---")
    use_reranking = st.checkbox("🎯 Re-rank by semantic similarity", value=True,
                               help="Uses Groq embeddings to reorder results by how well they match your prompt")

# ─── Step 1: User prompt ────────────────────────────────────────────────────
st.subheader("1. What kind of event are you looking for?")
user_prompt = st.text_area(
    label="Describe your event",
    placeholder=(
        "e.g. 'A hands-on machine learning workshop for beginners in Amsterdam, "
        "preferably free and happening this month'"
    ),
    height=100,
    label_visibility="collapsed",
)

generate_btn = st.button("✨ Generate tags", disabled=not (user_prompt and api_key))

# ─── Step 2: Tag editing ─────────────────────────────────────────────────────
if generate_btn:
    with st.spinner("Asking the LLM to extract tags…"):
        tags, rationale = generate_tags(user_prompt, api_key)
    st.session_state["tags"] = tags
    st.session_state["rationale"] = rationale
    st.session_state["events"] = None   # reset any old results

if "tags" in st.session_state:
    st.subheader("2. Review & edit tags")
    st.caption(f"*LLM rationale: {st.session_state['rationale']}*")

    # Render tags as deletable chips + allow adding new ones
    col_tags, col_add = st.columns([3, 1])
    with col_tags:
        # Use multiselect pre-filled with generated tags so user can remove any
        edited_tags = st.multiselect(
            "Active tags (remove any you don't want)",
            options=st.session_state["tags"],
            default=st.session_state["tags"],
        )
    with col_add:
        new_tag = st.text_input("Add a tag", placeholder="e.g. 'hybrid'")
        if st.button("➕ Add") and new_tag:
            if new_tag not in st.session_state["tags"]:
                st.session_state["tags"].append(new_tag)
            st.rerun()

    # ─── Step 3: Search ──────────────────────────────────────────────────────
    st.subheader("3. Find events")
    sources = []
    if use_eventbrite: sources.append("eventbrite")
    if use_meetup:     sources.append("meetup")
    if use_luma:       sources.append("luma")

    search_btn = st.button(
        "🔎 Search events",
        disabled=not (edited_tags and sources),
    )

    if search_btn:
        with st.spinner(f"Searching {', '.join(sources)}…"):
            results = search_events(
                prompt=user_prompt,
                tags=edited_tags,
                sources=sources,
                max_results=max_results,
            )
        if use_reranking and results:
            with st.spinner("Re-ranking by semantic similarity…"):
                results = rerank_events(user_prompt, results, api_key)
        st.session_state["events"] = results

# ─── Results ────────────────────────────────────────────────────────────────
if st.session_state.get("events") is not None:
    events = st.session_state["events"]

    if not events:
        st.warning("No events found. Try broader tags or add more sources.")
    else:
        st.success(f"Found **{len(events)}** events.")
        st.markdown("---")
        for ev in events:
            with st.container():
                c1, c2 = st.columns([4, 1])
                with c1:
                    score_badge = f" &nbsp; 🎯 {ev['score']:.0%} match" if ev.get("score") else ""
                    st.markdown(f"### [{ev['title']}]({ev['url']}){score_badge}")
                    st.markdown(
                        f"📅 {ev.get('date', 'Date TBD')}  &nbsp;|&nbsp;  "
                        f"📍 {ev.get('location', 'Location TBD')}  &nbsp;|&nbsp;  "
                        f"🏷️ *{ev.get('source', '')}*"
                    )
                    if ev.get("description"):
                        st.caption(ev["description"][:300] + "…")
                with c2:
                    if ev.get("price"):
                        st.metric("Price", ev["price"])
                st.markdown("---")