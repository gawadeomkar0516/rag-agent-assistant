import pandas as pd
import streamlit as st

from app.agent import run_agent
from app.config import CHAT_MODEL, DATA_DIR, EMBEDDING_MODEL, LOG_PATH
from app.logging_utils import read_log
from app.rag import RAGIndex
from eval.evaluate import evaluate
import streamlit as st
import os
from pathlib import Path


st.set_page_config(page_title="RAG Agent Assistant", layout="wide", page_icon="🤖")

st.markdown("""
<style>
    .stApp { background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%); }
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%); }
    h1 { background: linear-gradient(90deg, #f857a6, #ff5858); -webkit-background-clip: text;
         -webkit-text-fill-color: transparent; font-weight: 800 !important; }
    .metric-card { background: linear-gradient(135deg, rgba(248,87,166,.15), rgba(255,88,88,.10));
        border: 1px solid rgba(248,87,166,.35); border-radius: 14px; padding: 16px 20px; text-align: center; }
    .metric-card .value { font-size: 2.1rem; font-weight: 800; color: #ff85b3; }
    .metric-card .label { font-size: .85rem; color: rgba(255,255,255,.65); text-transform: uppercase; letter-spacing: .06em; }
    div.stButton > button { background: linear-gradient(90deg, #f857a6, #ff5858); color: white; border: none;
        border-radius: 10px; padding: 10px 24px; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Building index…")
def get_index() -> RAGIndex:
    return RAGIndex.build(DATA_DIR)


index = get_index()


def metric(value, label) -> str:
    return f'<div class="metric-card"><div class="value">{value}</div><div class="label">{label}</div></div>'


st.title("🤖 RAG Agent Assistant")

with st.sidebar:
    st.markdown("### ⚙️ System Stats")
    st.markdown(metric(len(index), "Chunks Indexed"), unsafe_allow_html=True)
    st.write("")
    st.markdown(metric(len(read_log(LOG_PATH)), "Queries Logged"), unsafe_allow_html=True)
    st.markdown("---")
    st.caption(f"🧬 Embedding: {EMBEDDING_MODEL}")
    st.caption(f"🧠 Chat model: {CHAT_MODEL} (Groq)")
    st.caption("🔍 Vector store: FAISS (cosine sim)")

tab1, tab2, tab3, tab4 = st.tabs(["💬 Ask", "📜 Query Log", "📊 Evaluation", "📁 Documents"])

with tab1:
    question = st.text_input("Your question", placeholder="e.g. What is 15% of 240, and what is RAG?")
    if st.button("Ask →") and question.strip():
        try:
            with st.spinner("Thinking…"):
                res = run_agent(question.strip(), index)
            st.markdown(res["answer"])           # plain markdown: no raw HTML injection
            if res["sources"]:
                st.caption("Sources: " + ", ".join(res["sources"]))
            if res["tool_calls"]:
                with st.expander("🛠 Tool calls"):
                    st.json(res["tool_calls"])
        except RuntimeError as e:
            st.error(str(e))

with tab2:
    entries = read_log(LOG_PATH)
    if not entries:
        st.info("No queries logged yet.")
    else:
        st.caption(f"Showing {min(20, len(entries))} most recent of {len(entries)}")
        for e in reversed(entries[-20:]):
            with st.expander(f"🕐 {e['timestamp']} — {e['question']}"):
                st.markdown(e["answer"])
                if e.get("tool_calls"):
                    st.caption("Tools: " + ", ".join(t["tool"] for t in e["tool_calls"]))

with tab3:
    if st.button("▶ Run Evaluation"):
        results, accuracy = evaluate("eval/eval_set.json", index)   # reuses cached index
        c1, c2, c3 = st.columns(3)
        c1.markdown(metric(f"{accuracy:.0%}", "Accuracy"), unsafe_allow_html=True)
        c2.markdown(metric(sum(r["hit"] for r in results), "Passed"), unsafe_allow_html=True)
        c3.markdown(metric(len(results), "Total"), unsafe_allow_html=True)
        st.dataframe(pd.DataFrame([{
            "Question": r["question"],
            "Status": "✅ PASS" if r["hit"] else "❌ FAIL",
            "Keywords Found": ", ".join(r["keywords_found"]) or "(none)",
        } for r in results]), use_container_width=True)
    else:
        st.info("Click **Run Evaluation** to test retrieval accuracy.")


with tab4:
    st.subheader("Upload knowledge-base documents")
    st.write("Upload PDF or TXT files. After processing, their content will be available in the Ask tab.")
    uploaded_files = st.file_uploader(
        "Choose PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        help="You can select multiple PDF or TXT files at once.",
    )

    if st.button("📥 Add documents to knowledge base", disabled=not uploaded_files):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        saved_files = []
        for uploaded_file in uploaded_files or []:
            # Use only the filename, never a client-supplied directory path.
            safe_name = Path(uploaded_file.name).name
            suffix = Path(safe_name).suffix.lower()
            if suffix not in {".pdf", ".txt"}:
                continue
            destination = DATA_DIR / safe_name
            destination.write_bytes(uploaded_file.getvalue())
            saved_files.append(safe_name)

        if saved_files:
            try:
                with st.spinner("Reading documents and rebuilding the search index…"):
                    get_index.clear()
                    index = get_index()
                st.success(
                    f"Added {len(saved_files)} file(s). The knowledge base now contains "
                    f"{len(index)} searchable chunks."
                )
                st.write("Processed files: " + ", ".join(saved_files))
                st.rerun()
            except Exception as exc:
                st.error(f"Could not rebuild the index: {exc}")

    st.markdown("---")
    st.subheader("Documents currently in the knowledge base")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    documents = sorted(
        path.name for path in DATA_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in {".pdf", ".txt"}
    )
    if documents:
        for document in documents:
            st.write(f"📄 {document}")
        st.caption(f"{len(documents)} document(s) stored in {DATA_DIR}")
    else:
        st.info("No PDF or TXT documents found yet. Upload one above to get started.")
