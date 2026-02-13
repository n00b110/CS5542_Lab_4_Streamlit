import time
from typing import List

# ---------------------------------
# REPLACE THIS WITH YOUR LAB-3 CODE
# ---------------------------------

# Example placeholder document object
class Document:
    def __init__(self, content, metadata):
        self.page_content = content
        self.metadata = metadata


def retrieve(query: str, mode="vector", k=5) -> List[Document]:
    """
    Replace this with your Lab-3 vector store retrieval.
    """
    docs = [
        Document(
            "Multimodal RAG improves grounding using figures and tables.",
            {"id": "doc1", "source": "Section 1"}
        ),
        Document(
            "Hybrid retrieval combines vector and keyword search.",
            {"id": "doc2", "source": "Figure 2"}
        )
    ]
    return docs[:k]


def generate_answer(query: str, docs: List[Document]) -> str:
    """
    Replace this with your LLM call.
    """
    context = "\n".join([d.page_content for d in docs])

    return f"""
Answer (grounded in retrieved evidence):

{context}
"""
