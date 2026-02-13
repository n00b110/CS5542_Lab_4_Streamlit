# Multimodal RAG – Lab 4

## Dataset
2–6 documents and 5–15 multimodal assets from Lab-3 project.

## Evaluation Queries
Q1–Q3: Typical project queries  
Q4: Multimodal evidence query  
Q5: Missing-evidence case  

## Deployment
Streamlit Cloud link: (insert link)

## Failure Analysis

### Retrieval Failure
Relevant figure ranked below top-5.
Root cause: embedding bias toward text.
Fix: hybrid retrieval.

### Grounding Failure
Model hallucinated unsupported claim.
Root cause: weak prompt constraint.
Fix: stricter prompt requiring citation.
