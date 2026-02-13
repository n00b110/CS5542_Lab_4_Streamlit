import csv
import os
from datetime import datetime

LOG_PATH = "logs/query_metrics.csv"

def compute_precision_at_k(retrieved_ids, relevant_ids, k=5):
    retrieved_k = retrieved_ids[:k]
    correct = len(set(retrieved_k) & set(relevant_ids))
    return correct / k if k > 0 else 0

def compute_recall_at_k(retrieved_ids, relevant_ids, k=10):
    retrieved_k = retrieved_ids[:k]
    correct = len(set(retrieved_k) & set(relevant_ids))
    return correct / len(relevant_ids) if relevant_ids else 0

def log_query(mode, latency, precision, recall, evidence_ids, faithfulness, missing_behavior):
    os.makedirs("logs", exist_ok=True)

    file_exists = os.path.isfile(LOG_PATH)

    with open(LOG_PATH, "a", newline="") as f:
        writer = csv.writer(f)

        if not file_exists:
            writer.writerow([
                "timestamp",
                "retrieval_mode",
                "latency",
                "precision@5",
                "recall@10",
                "evidence_ids",
                "faithfulness",
                "missing_evidence_behavior"
            ])

        writer.writerow([
            datetime.now(),
            mode,
            latency,
            precision,
            recall,
            evidence_ids,
            faithfulness,
            missing_behavior
        ])
