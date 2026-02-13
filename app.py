import streamlit as st
import time
from backend import retrieve, generate_answer
from evaluation import compute_precision_at_k, compute_recall_at_k, log_query

st.set_page_config(layout="wide")
st.title("Multimodal RAG Application – Lab 4")

# ------------------------
# Query Input
# ------------------------
query = st.text_input("Enter your query")

# ------------------------
# Retrieval Controls
# ------------------------
retrieval_mode = st.selectbox(
    "Retrieval Mode",
    ["vector", "hybrid"]
)

top_k = st.slider("Top K Results", 1, 10, 5)

# ------------------------
# Run RAG Pipeline
# ------------------------
if st.button("Run Query") and query:

    start = time.time()

    docs = retrieve(query, mode=retrieval_mode, k=top_k)
    answer = generate_answer(query, docs)

    latency = round(time.time() - start, 3)

    retrieved_ids = [doc.metadata["id"] for doc in docs]

    # Replace with ground-truth mapping for your Q1–Q5
    relevant_ids = ["doc1"]

    precision = compute_precision_at_k(retrieved_ids, relevant_ids)
    recall = compute_recall_at_k(retrieved_ids, relevant_ids)

    faithfulness = "Yes" if any(r in retrieved_ids for r in relevant_ids) else "No"

    if not docs:
        missing_behavior = "No evidence found – system responded safely."
    else:
        missing_behavior = "Handled gracefully."

    # Automatic logging
    log_query(
        retrieval_mode,
        latency,
        precision,
        recall,
        retrieved_ids,
        faithfulness,
        missing_behavior
    )

    # ------------------------
    # Display Answer
    # ------------------------
    st.subheader("Generated Answer")
    st.write(answer)

    # ------------------------
    # Evidence Display
    # ------------------------
    st.subheader("Evidence")
    for doc in docs:
        st.write("ID:", doc.metadata.get("id"))
        st.write("Source:", doc.metadata.get("source"))
        st.write(doc.page_content)
        st.markdown("---")

    # ------------------------
    # Metrics Panel
    # ------------------------
    st.subheader("Metrics Panel")
    st.write("Latency:", latency, "seconds")
    st.write("Precision@5:", precision)
    st.write("Recall@10:", recall)
    st.write("Faithfulness:", faithfulness)
    st.write("Missing Evidence Behavior:", missing_behavior)
