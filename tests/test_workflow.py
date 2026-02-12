"""Tests for the ChatApplicationWorkflow citation extraction logic."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.workflow.chat_setup import ChatApplicationWorkflow


def test_extract_citations_empty():
    assert ChatApplicationWorkflow.extract_citations({}) == []
    assert ChatApplicationWorkflow.extract_citations({"reference": {}}) == []
    assert ChatApplicationWorkflow.extract_citations({"reference": None}) == []


def test_extract_citations_with_chunks():
    response = {
        "reference": {
            "chunks": [
                {
                    "doc_id": "doc1",
                    "docnm_kwd": "Report.pdf",
                    "content_ltks": "RAGFlow is an open-source RAG engine.",
                    "chunk_id": "chunk_abc",
                    "similarity": 0.85,
                },
                {
                    "doc_id": "doc2",
                    "docnm_kwd": "Guide.pdf",
                    "content_ltks": "Installation requires Docker.",
                    "chunk_id": "chunk_def",
                    "similarity": 0.72,
                },
            ]
        }
    }
    citations = ChatApplicationWorkflow.extract_citations(response)
    assert len(citations) == 2
    assert citations[0]["doc_name"] == "Report.pdf"
    assert citations[0]["similarity"] == 0.85
    assert citations[1]["doc_id"] == "doc2"


def test_format_doc_summary_empty():
    assert ChatApplicationWorkflow.format_doc_summary({}) == []


def test_format_doc_summary_with_data():
    response = {
        "reference": {
            "doc_aggs": [
                {"doc_id": "d1", "doc_name": "Report.pdf", "count": 3},
                {"doc_id": "d2", "doc_name": "Guide.pdf", "count": 1},
            ]
        }
    }
    summaries = ChatApplicationWorkflow.format_doc_summary(response)
    assert len(summaries) == 2
    assert summaries[0]["doc_name"] == "Report.pdf"
    assert summaries[0]["chunk_count"] == 3


if __name__ == "__main__":
    test_extract_citations_empty()
    test_extract_citations_with_chunks()
    test_format_doc_summary_empty()
    test_format_doc_summary_with_data()
    print("All tests passed!")
