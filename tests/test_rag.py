from app.rag import RAGIndex, chunk_text, split_into_sections


def test_chunk_overlap_and_end():
    text = "a" * 1000
    chunks = chunk_text(text, size=300, overlap=100)
    assert all(len(c) <= 300 for c in chunks)
    assert chunks[-1] == "a" * len(chunks[-1]) and len(chunks) == 5   # no trailing duplicate chunk


def test_sections_split_on_uppercase_headers():
    secs = split_into_sections("SKILLS\nPython SQL\nPROJECTS\nRAG app\nUber analysis")
    assert [s["section"] for s in secs] == ["SKILLS", "PROJECTS"]
    assert "Python" in secs[0]["text"] and "RAG" in secs[1]["text"]


def test_retrieval_numpy_fallback(embed):
    chunks = ["PyTorch and TensorFlow build neural networks",
              "FastAPI wraps a model in a REST API",
              "Backpropagation adjusts the weights"]
    meta = [{"source": "d.txt", "section": "S", "chunk_index": i} for i in range(3)]
    idx = RAGIndex.from_chunks(chunks, meta, embed)
    top = idx.retrieve("which framework gives a REST API with FastAPI", top_k=1)[0]
    assert "FastAPI" in top["text"] and top["source"] == "d.txt"


def test_build_from_txt_dir(tmp_path, embed):
    (tmp_path / "a.txt").write_text("INTRO\nRAG retrieves documents for an LLM.\nTOOLS\nFunction calling lets models call tools.")
    idx = RAGIndex.build(tmp_path, embed=embed)
    assert len(idx) == 2
