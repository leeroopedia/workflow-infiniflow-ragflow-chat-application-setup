"""
End-to-end workflow for creating and running a RAGFlow chat application.

Orchestrates the six-step process:
  1. Create a chat application (dialog)
  2. Select and link knowledge bases
  3. Configure LLM settings
  4. Configure retrieval settings
  5. Create a conversation and send messages
  6. Review citations from responses

Steps 1-4 are combined into a single dialog creation/update call where
possible, since the RAGFlow API supports setting all fields at once.
"""

import logging
from typing import Any, Iterator

from src.client.ragflow_client import RAGFlowClient
from src.models.dialog import DialogConfig

logger = logging.getLogger(__name__)


class ChatApplicationWorkflow:
    """Orchestrates the chat application setup and interaction workflow.

    Args:
        client: An authenticated :class:`RAGFlowClient` instance.

    Example::

        from src.client import RAGFlowClient
        from src.models import DialogConfig
        from src.workflow import ChatApplicationWorkflow

        client = RAGFlowClient(base_url="http://localhost:9380", api_key="your-key")
        workflow = ChatApplicationWorkflow(client)

        dialog_id = workflow.create_chat_application(DialogConfig(
            name="Support Bot",
            kb_ids=["kb_abc123"],
        ))

        conv_id = workflow.create_conversation(dialog_id)

        for chunk in workflow.chat(conv_id, "What is RAGFlow?"):
            print(chunk["answer"], end="", flush=True)
    """

    def __init__(self, client: RAGFlowClient) -> None:
        self.client = client
        self._dialog_id: str | None = None
        self._conversation_id: str | None = None

    # -- Step 1: Create Chat Application --

    def create_chat_application(self, config: DialogConfig) -> str:
        """Create a new chat application with the given configuration.

        This combines Steps 1-4 of the workflow: it creates the dialog
        and sets knowledge bases, LLM settings, retrieval settings, and
        prompt configuration in a single API call.

        Args:
            config: Full dialog configuration.

        Returns:
            The created dialog's ID.
        """
        if not config.kb_ids:
            logger.warning(
                "No knowledge bases specified. The chat application will not "
                "have any knowledge to retrieve from."
            )

        payload = config.to_api_payload()
        result = self.client.create_dialog(payload)
        dialog_id = result.get("data", {}).get("kb_id") or result.get("data", {}).get("id", "")

        if not dialog_id:
            # Fallback: try to extract from nested response structures
            data = result.get("data", result)
            if isinstance(data, dict):
                dialog_id = data.get("id", "")

        self._dialog_id = dialog_id
        logger.info("Created chat application '%s' with ID: %s", config.name, dialog_id)
        return dialog_id

    # -- Step 2: Select Knowledge Bases (can also be done via create) --

    def update_knowledge_bases(self, dialog_id: str, kb_ids: list[str]) -> None:
        """Update the knowledge bases linked to a dialog.

        Args:
            dialog_id: The dialog to update.
            kb_ids: New list of knowledge base IDs.
        """
        if not kb_ids:
            raise ValueError("At least one knowledge base ID is required.")

        self.client.update_dialog(dialog_id, {"kb_ids": kb_ids})
        logger.info("Updated dialog %s with %d knowledge base(s)", dialog_id, len(kb_ids))

    # -- Step 3: Configure LLM Settings --

    def update_llm_settings(
        self,
        dialog_id: str,
        model_id: str = "",
        temperature: float | None = None,
        top_p: float | None = None,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        max_tokens: int | None = None,
    ) -> None:
        """Update LLM configuration for a dialog.

        Only non-None parameters are included in the update.

        Args:
            dialog_id: The dialog to update.
            model_id: LLM model identifier.
            temperature: Sampling temperature.
            top_p: Nucleus sampling threshold.
            frequency_penalty: Frequency penalty.
            presence_penalty: Presence penalty.
            max_tokens: Max response tokens.
        """
        payload: dict[str, Any] = {}
        if model_id:
            payload["llm_id"] = model_id

        llm_setting: dict[str, Any] = {}
        if temperature is not None:
            llm_setting["temperature"] = temperature
        if top_p is not None:
            llm_setting["top_p"] = top_p
        if frequency_penalty is not None:
            llm_setting["frequency_penalty"] = frequency_penalty
        if presence_penalty is not None:
            llm_setting["presence_penalty"] = presence_penalty
        if max_tokens is not None:
            llm_setting["max_tokens"] = max_tokens

        if llm_setting:
            payload["llm_setting"] = llm_setting

        if payload:
            self.client.update_dialog(dialog_id, payload)
            logger.info("Updated LLM settings for dialog %s", dialog_id)

    # -- Step 4: Configure Retrieval Settings --

    def update_retrieval_settings(
        self,
        dialog_id: str,
        similarity_threshold: float | None = None,
        vector_similarity_weight: float | None = None,
        top_n: int | None = None,
        top_k: int | None = None,
        rerank_id: str | None = None,
    ) -> None:
        """Update retrieval configuration for a dialog.

        Only non-None parameters are included in the update.

        Args:
            dialog_id: The dialog to update.
            similarity_threshold: Minimum similarity score.
            vector_similarity_weight: Vector vs keyword weight.
            top_n: Number of chunks to retrieve.
            top_k: Initial retrieval pool size.
            rerank_id: Optional reranking model ID.
        """
        payload: dict[str, Any] = {}
        if similarity_threshold is not None:
            payload["similarity_threshold"] = similarity_threshold
        if vector_similarity_weight is not None:
            payload["vector_similarity_weight"] = vector_similarity_weight
        if top_n is not None:
            payload["top_n"] = top_n
        if top_k is not None:
            payload["top_k"] = top_k
        if rerank_id is not None:
            payload["rerank_id"] = rerank_id

        if payload:
            self.client.update_dialog(dialog_id, payload)
            logger.info("Updated retrieval settings for dialog %s", dialog_id)

    # -- Step 5: Create Conversation and Chat --

    def create_conversation(
        self, dialog_id: str, name: str = "New conversation"
    ) -> str:
        """Start a new conversation within a dialog.

        Args:
            dialog_id: Parent dialog ID.
            name: Display name for the conversation.

        Returns:
            The new conversation ID.
        """
        result = self.client.create_conversation(dialog_id, name=name)
        data = result.get("data", {})
        conv_id = data.get("id", "")
        self._conversation_id = conv_id
        logger.info("Created conversation %s in dialog %s", conv_id, dialog_id)
        return conv_id

    def chat(
        self, conversation_id: str, message: str, stream: bool = True
    ) -> Iterator[dict[str, Any]]:
        """Send a message and stream the response.

        Yields response chunks as they arrive via SSE. Each chunk contains
        the answer text accumulated so far and any citation references.

        Args:
            conversation_id: Target conversation ID.
            message: User question or message.
            stream: Whether to use SSE streaming.

        Yields:
            Dicts with keys:
                - ``answer`` (str): Response text so far.
                - ``reference`` (dict): Citation data with ``chunks`` and ``doc_aggs``.
                - ``final`` (bool): Whether this is the final chunk.
        """
        yield from self.client.send_message(
            conversation_id=conversation_id,
            message=message,
            stream=stream,
        )

    # -- Step 6: Review Citations --

    @staticmethod
    def extract_citations(response_data: dict[str, Any]) -> list[dict[str, Any]]:
        """Extract citation information from a chat response.

        Args:
            response_data: A response chunk dict from :meth:`chat`
                (typically the final chunk where ``final=True``).

        Returns:
            List of citation dicts, each containing:
                - ``doc_id``: Source document ID
                - ``doc_name``: Source document name
                - ``content``: Cited chunk text
                - ``chunk_id``: Chunk identifier
                - ``similarity``: Retrieval similarity score
        """
        reference = response_data.get("reference", {})
        if not reference:
            return []

        chunks = reference.get("chunks", [])
        citations = []
        for chunk in chunks:
            citations.append(
                {
                    "doc_id": chunk.get("doc_id", ""),
                    "doc_name": chunk.get("docnm_kwd", chunk.get("doc_name", "")),
                    "content": chunk.get("content_ltks", chunk.get("content", "")),
                    "chunk_id": chunk.get("chunk_id", ""),
                    "similarity": chunk.get("similarity", 0.0),
                }
            )
        return citations

    @staticmethod
    def format_doc_summary(response_data: dict[str, Any]) -> list[dict[str, Any]]:
        """Summarize which documents contributed to the response.

        Args:
            response_data: A response chunk dict from :meth:`chat`.

        Returns:
            List of document summaries with ``doc_id``, ``doc_name``, and
            ``chunk_count`` indicating how many chunks were cited.
        """
        reference = response_data.get("reference", {})
        if not reference:
            return []

        doc_aggs = reference.get("doc_aggs", [])
        return [
            {
                "doc_id": doc.get("doc_id", ""),
                "doc_name": doc.get("doc_name", ""),
                "chunk_count": doc.get("count", 0),
            }
            for doc in doc_aggs
        ]
