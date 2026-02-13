
import streamlit as st
import time
import csv
import os
from datetime import datetime
from typing import List, Dict

# =========================
# Backend (RAG Pipeline)
# =========================

def retrieve(query: str, mode: str = "vector") -> List[Dict]:
    '''
    Replace this with your Lab-3 retrieval logic.
    '''
    docs = [
        {"id": "doc1", "content": "Multimodal RAG improves retrieval grounding.", "source": "Paper Section 1"},
        {"id": "doc2", "content": "Hybrid retrieval combines vector and keyword search.", "source": "Figure 2"}
    ]
    return docs


def generate_answer(query: str, docs: List[Dict]) -> str:
    '''
    Replace this with your LLM generation logic.
    '''
    context = " ".join([d["content"] for d in docs])
    return f"Answer generated using context: {context}"


def run_pipeline(query: str, mode: str):
    start = time.time()
    docs = retrieve(query, mode)
    answer = generate_answer(query, docs)
    latency = round(time.time() - start, 3)

    return {
        "answer": answer,
        "docs": docs,
        "latency": latency
    }


# =========================
# Evaluation + Logging
# =========================

LOG_PATH = "logs/query_metrics.csv"


def compute_precision_at_k(retrieved_ids, relevant_ids, k=5):
    retrieved_k = retrieved_ids[:k]
    correct = len(set(retrieved_k) & set(relevant_ids))
    return correct / k


def compute_recall_at_k(retrieved_ids, relevant_ids, k=10):
    retrieved_k = retrieved_ids[:k]
    correct = len(set(retrieved_k) & set(relevant_ids))
    return correct / len(relevant_ids) if relevant_ids else 0


def log_query(
    retrieval_mode,
    latency,
    precision,
    recall,
    evidence_ids,
    faithfulness,
    missing_behavior
):
    os.makedirs("logs", exist_ok=True)

    file_exists = os.path.isfile(LOG_PATH)

    with open(LOG_PATH, "a", newline="") as f:
        writer = csv.writer(f)

        # Write header if file does not exist
        if not file_exists:
            writer.writerow([
                "timestamp",
                "retrieval_mode",
                "latency",
                "precision_at_5",
                "recall_at_10",
                "evidence_ids",
                "faithfulness",
                "missing_behavior"
            ])

        writer.writerow([
            datetime.now(),
            retrieval_mode,
            latency,
            precision,
            recall,
            evidence_ids,
            faithfulness,
            missing_behavior
        ])


# =========================
# Streamlit UI
# =========================

st.set_page_config(layout="wide")
st.title("CS5542 Lab 4 – Multimodal RAG Application")

st.markdown("### Query Input")
query = st.text_input("Enter your query")

retrieval_mode = st.selectbox(
    "Retrieval Mode",
    ["vector", "hybrid"]
)

if st.button("Run Query") and query:

    result = run_pipeline(query, retrieval_mode)

    answer = result["answer"]
    docs = result["docs"]
    latency = result["latency"]

    retrieved_ids = [d["id"] for d in docs]

    # Replace with real ground truth per query
    relevant_ids = ["doc1"]

    precision = compute_precision_at_k(retrieved_ids, relevant_ids)
    recall = compute_recall_at_k(retrieved_ids, relevant_ids)

    faithfulness = "Yes" if relevant_ids[0] in retrieved_ids else "No"
    missing_behavior = "Handled gracefully" if docs else "No evidence found"

    log_query(
        retrieval_mode=retrieval_mode,
        latency=latency,
        precision=precision,
        recall=recall,
        evidence_ids=retrieved_ids,
        faithfulness=faithfulness,
        missing_behavior=missing_behavior
    )

    st.markdown("## Generated Answer")
    st.write(answer)

    st.markdown("## Evidence")
    for d in docs:
        st.write(f"**ID:** {d['id']} | **Source:** {d['source']}")
        st.write(d["content"])
        st.markdown("---")

    st.markdown("## Metrics Panel")
    st.write(f"Latency: {latency} seconds")
    st.write(f"Precision@5: {precision}")
    st.write(f"Recall@10: {recall}")
    st.write(f"Faithfulness: {faithfulness}")
    st.write(f"Missing Evidence Behavior: {missing_behavior}")
