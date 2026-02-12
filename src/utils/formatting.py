"""
Output formatting utilities for chat responses and citations.

Provides human-readable formatting of streamed responses and citation data
for terminal output.
"""

import sys
from typing import Any, Iterator


def print_streaming_response(chunks: Iterator[dict[str, Any]]) -> dict[str, Any]:
    """Print streamed chat response chunks to stdout in real time.

    Writes each incremental answer chunk as it arrives, providing a
    typewriter-like streaming effect. Returns the final response data
    for citation processing.

    Args:
        chunks: Iterator of response dicts from
            :meth:`~src.workflow.chat_setup.ChatApplicationWorkflow.chat`.

    Returns:
        The last response chunk (containing the full answer and references).
    """
    last_answer = ""
    last_chunk: dict[str, Any] = {}

    for chunk in chunks:
        answer = chunk.get("answer", "")
        # Print only the new portion of the answer
        if len(answer) > len(last_answer):
            new_text = answer[len(last_answer) :]
            sys.stdout.write(new_text)
            sys.stdout.flush()
            last_answer = answer
        last_chunk = chunk

    sys.stdout.write("\n")
    sys.stdout.flush()
    return last_chunk


def format_citations(citations: list[dict[str, Any]]) -> str:
    """Format citation data into a readable string.

    Args:
        citations: List of citation dicts from
            :meth:`~src.workflow.chat_setup.ChatApplicationWorkflow.extract_citations`.

    Returns:
        Formatted multi-line string listing each citation with its source
        document, similarity score, and a content preview.
    """
    if not citations:
        return "  (no citations)"

    lines = []
    for i, cite in enumerate(citations, 1):
        doc_name = cite.get("doc_name", "Unknown")
        similarity = cite.get("similarity", 0.0)
        content = cite.get("content", "")
        # Truncate content for display
        preview = content[:120].replace("\n", " ")
        if len(content) > 120:
            preview += "..."
        lines.append(f"  [{i}] {doc_name} (similarity: {similarity:.3f})")
        lines.append(f"      {preview}")
    return "\n".join(lines)


def format_doc_summary(doc_summaries: list[dict[str, Any]]) -> str:
    """Format document contribution summary.

    Args:
        doc_summaries: List of document summary dicts from
            :meth:`~src.workflow.chat_setup.ChatApplicationWorkflow.format_doc_summary`.

    Returns:
        Formatted string listing contributing documents and their chunk counts.
    """
    if not doc_summaries:
        return "  (no documents)"

    lines = []
    for doc in doc_summaries:
        name = doc.get("doc_name", "Unknown")
        count = doc.get("chunk_count", 0)
        lines.append(f"  - {name}: {count} chunk(s) cited")
    return "\n".join(lines)
