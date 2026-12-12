import streamlit as st

from scholar_rag.agent import ask, get_runtime
from scholar_rag.ingest import add_from_arxiv

st.set_page_config(page_title="ScholarRAG", layout="wide")
st.title("ScholarRAG")
st.caption("Ask questions across arXiv papers. Answers cite the paper, section and page.")

store, _ = get_runtime()
DEMO_IDS = "2005.11401, 2004.04906, 2310.11511, 2312.10997"
if not store.chunks:
    with st.spinner("First start: downloading and indexing 4 demo papers (about a minute)..."):
        try:
            add_from_arxiv(store, DEMO_IDS)
        except Exception as e:
            st.error(f"Could not fetch the demo papers: {e}")
            st.stop()
    st.rerun()

with st.sidebar:
    st.header("Papers")
    topic = st.text_input("Find papers on arXiv", placeholder="e.g. retrieval augmented generation")
    n = st.slider("How many", 1, 8, 3)
    if st.button("Fetch and index") and topic:
        with st.spinner("Downloading and indexing..."):
            added = add_from_arxiv(store, topic, n=n)
        if added:
            st.success(f"Added {len(added)} paper(s)")
        else:
            st.warning("Nothing new found for that topic")

    papers = store.papers()
    selected = st.multiselect(
        "Limit to papers (pick 2 or more to compare)",
        options=list(papers),
        format_func=lambda pid: f"{papers[pid][:55]} ({pid})",
    )
    allow_fetch = st.checkbox("Fetch new papers if the index can't answer", value=False)
    st.caption(f"{len(papers)} paper(s), {len(store.chunks)} chunks indexed")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()


def show_sources(sources):
    if not sources:
        return
    with st.expander("Sources"):
        for s in sources:
            st.markdown(f"**[{s['n']}]** {s['title']} — {s['section']}, p.{s['page']}")
            st.caption(s["text"])


if "messages" not in st.session_state:
    st.session_state.messages = []

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        show_sources(m.get("sources"))

MAX_QUESTIONS = 15
asked = sum(1 for m in st.session_state.messages if m["role"] == "user")
if asked >= MAX_QUESTIONS:
    st.warning("Demo limit reached for this session. Click Clear chat to continue.")
    st.stop()
question = st.chat_input("Ask about the indexed papers")
if question:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[-6:]]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                res = ask(question, history=history, paper_ids=selected, allow_fetch=allow_fetch)
        except Exception as e:
            st.error(str(e))
            st.stop()
        if res["fetched"]:
            st.info("Indexed new papers: " + "; ".join(p["title"] for p in res["fetched"]))
        st.markdown(res["answer"])
        show_sources(res["sources"])
    st.session_state.messages.append(
        {"role": "assistant", "content": res["answer"], "sources": res["sources"]})
