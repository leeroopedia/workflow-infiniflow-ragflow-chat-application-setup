"""
Low-level HTTP client for the RAGFlow REST API.

Handles authentication, request formatting, error handling, and SSE streaming
for all RAGFlow API endpoints used in the chat application workflow.
"""

import json
import logging
from typing import Any, AsyncIterator, Iterator

import httpx

logger = logging.getLogger(__name__)


class RAGFlowError(Exception):
    """Raised when a RAGFlow API call returns an error."""

    def __init__(self, code: int, message: str):
        self.code = code
        self.message = message
        super().__init__(f"RAGFlow API error (code={code}): {message}")


class RAGFlowClient:
    """HTTP client for the RAGFlow REST API.

    Args:
        base_url: RAGFlow server URL (e.g. ``http://localhost:9380``).
        api_key: API key for authentication. Obtain from RAGFlow user settings.
        timeout: Request timeout in seconds.
    """

    def __init__(self, base_url: str, api_key: str, timeout: int = 60) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self._client = httpx.Client(
            base_url=self.base_url,
            headers=self._build_headers(),
            timeout=timeout,
        )

    def _build_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _handle_response(self, response: httpx.Response) -> dict[str, Any]:
        """Parse a JSON response and raise on API-level errors."""
        response.raise_for_status()
        data = response.json()
        code = data.get("code", data.get("retcode", 0))
        if code != 0:
            message = data.get("message", data.get("retmsg", "Unknown error"))
            raise RAGFlowError(code=code, message=message)
        return data

    # -- Dialog (Chat Application) endpoints --

    def create_dialog(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Create a new chat application (dialog).

        Args:
            payload: Dialog configuration including ``name``, ``kb_ids``,
                ``llm_id``, ``llm_setting``, ``prompt_config``, etc.

        Returns:
            Response dict containing the created dialog data.
        """
        logger.info("Creating dialog: %s", payload.get("name", "unnamed"))
        resp = self._client.post("/v1/dialog/set", json=payload)
        return self._handle_response(resp)

    def update_dialog(self, dialog_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Update an existing dialog's configuration.

        Args:
            dialog_id: ID of the dialog to update.
            payload: Fields to update (merged with existing config).

        Returns:
            Response dict with update result.
        """
        payload["dialog_id"] = dialog_id
        logger.info("Updating dialog %s", dialog_id)
        resp = self._client.post("/v1/dialog/set", json=payload)
        return self._handle_response(resp)

    def get_dialog(self, dialog_id: str) -> dict[str, Any]:
        """Retrieve a dialog by ID.

        Args:
            dialog_id: The dialog ID.

        Returns:
            Dialog configuration dict.
        """
        resp = self._client.get("/v1/dialog/get", params={"dialog_id": dialog_id})
        return self._handle_response(resp)

    def list_dialogs(self) -> dict[str, Any]:
        """List all dialogs for the current user.

        Returns:
            Response dict with a list of dialog summaries.
        """
        resp = self._client.get("/v1/dialog/list")
        return self._handle_response(resp)

    def delete_dialog(self, dialog_id: str) -> dict[str, Any]:
        """Delete a dialog.

        Args:
            dialog_id: The dialog ID to delete.

        Returns:
            Response dict confirming deletion.
        """
        resp = self._client.post("/v1/dialog/rm", json={"dialog_id": dialog_id})
        return self._handle_response(resp)

    # -- Conversation endpoints --

    def create_conversation(self, dialog_id: str, name: str = "New conversation") -> dict[str, Any]:
        """Create a new conversation within a dialog.

        Args:
            dialog_id: Parent dialog ID.
            name: Conversation display name.

        Returns:
            Response dict with the new conversation data including its ID
            and the dialog's prologue message.
        """
        logger.info("Creating conversation in dialog %s", dialog_id)
        resp = self._client.post(
            "/v1/conversation/set",
            json={"dialog_id": dialog_id, "name": name, "is_new": True},
        )
        return self._handle_response(resp)

    def get_conversation(self, conversation_id: str) -> dict[str, Any]:
        """Retrieve a conversation by ID.

        Args:
            conversation_id: The conversation ID.

        Returns:
            Conversation dict including message history and references.
        """
        resp = self._client.get(
            "/v1/conversation/get", params={"conversation_id": conversation_id}
        )
        return self._handle_response(resp)

    def list_conversations(self, dialog_id: str) -> dict[str, Any]:
        """List all conversations for a dialog.

        Args:
            dialog_id: The dialog ID.

        Returns:
            Response dict with conversation list.
        """
        resp = self._client.get(
            "/v1/conversation/list", params={"dialog_id": dialog_id}
        )
        return self._handle_response(resp)

    def send_message(
        self, conversation_id: str, message: str, stream: bool = True
    ) -> Iterator[dict[str, Any]]:
        """Send a message and iterate over streamed response chunks.

        Uses Server-Sent Events (SSE) to stream the LLM's response in
        real time. Each yielded dict contains an ``answer`` field with the
        current text chunk and a ``reference`` field with citation data.

        Args:
            conversation_id: Target conversation ID.
            message: User message text.
            stream: Whether to use SSE streaming (default ``True``).

        Yields:
            Dicts with ``answer``, ``reference``, and ``final`` fields.
        """
        payload = {
            "conversation_id": conversation_id,
            "messages": [{"role": "user", "content": message}],
            "stream": stream,
        }
        logger.info("Sending message to conversation %s", conversation_id)

        with self._client.stream(
            "POST", "/v1/conversation/completion", json=payload, timeout=self.timeout
        ) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[len("data:") :]
                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    logger.warning("Failed to parse SSE data: %s", data_str)
                    continue

                if event.get("code", 0) != 0:
                    raise RAGFlowError(
                        code=event["code"],
                        message=event.get("message", "Stream error"),
                    )

                data = event.get("data", {})
                # Terminal event: data is True
                if data is True:
                    return
                yield data

    # -- Knowledge base helper --

    def list_knowledge_bases(self) -> dict[str, Any]:
        """List all knowledge bases for the current user.

        Returns:
            Response dict with knowledge base summaries.
        """
        resp = self._client.get("/v1/kb/list")
        return self._handle_response(resp)

    def close(self) -> None:
        """Close the underlying HTTP client."""
        self._client.close()

    def __enter__(self) -> "RAGFlowClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
