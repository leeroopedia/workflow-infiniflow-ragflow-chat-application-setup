"""
Pydantic models for RAGFlow chat application (dialog) configuration.

These models validate and structure the configuration parameters used when
creating or updating a chat application, matching the RAGFlow Dialog schema.
"""

from typing import Optional

from pydantic import BaseModel, Field


class LLMSettings(BaseModel):
    """LLM generation parameters.

    These control the language model's response behavior including randomness,
    sampling strategy, and length limits.
    """

    model_id: str = Field(
        default="",
        description="LLM model ID (e.g. 'gpt-4-turbo'). Leave empty to use the tenant's default model.",
    )
    temperature: float = Field(
        default=0.1,
        ge=0.0,
        le=2.0,
        description="Controls randomness. Lower values produce more deterministic responses.",
    )
    top_p: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Nucleus sampling threshold. Only tokens with cumulative probability <= top_p are considered.",
    )
    frequency_penalty: float = Field(
        default=0.7,
        ge=0.0,
        le=2.0,
        description="Penalizes tokens based on their frequency in the text so far.",
    )
    presence_penalty: float = Field(
        default=0.4,
        ge=0.0,
        le=2.0,
        description="Penalizes tokens that have already appeared in the text.",
    )
    max_tokens: int = Field(
        default=512,
        ge=1,
        description="Maximum number of tokens in the generated response.",
    )


class RetrievalSettings(BaseModel):
    """Retrieval pipeline parameters.

    These control how chunks are found and ranked from the linked knowledge bases
    during the RAG retrieval step.
    """

    similarity_threshold: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description="Minimum similarity score for a chunk to be included. Higher = more precise, less recall.",
    )
    vector_similarity_weight: float = Field(
        default=0.3,
        ge=0.0,
        le=1.0,
        description="Weight given to vector similarity vs keyword matching. 0.3 = 30% vector, 70% keyword.",
    )
    top_n: int = Field(
        default=6,
        ge=1,
        description="Number of top-ranked chunks to include in the LLM context.",
    )
    top_k: int = Field(
        default=1024,
        ge=1,
        description="Size of the initial retrieval pool before ranking.",
    )
    rerank_id: str = Field(
        default="",
        description="Optional reranking model ID. When set, retrieved chunks are re-scored for better ordering.",
    )


class PromptConfig(BaseModel):
    """System prompt and response templates.

    The system prompt should include a ``{knowledge}`` placeholder where
    retrieved knowledge base content will be injected at query time.
    """

    system: str = Field(
        default=(
            "You are an intelligent assistant. Please summarize the content of the "
            "knowledge base to answer the question. Please list the data in the "
            "knowledge base and answer in detail. When all knowledge base content is "
            "irrelevant to the question, your answer must include the sentence "
            "'The answer you are looking for is not found in the knowledge base!' "
            "Answers need to consider chat history.\n"
            " Here is the knowledge base:\n {knowledge}\n The above is the knowledge base."
        ),
        description="System prompt template. Must contain {knowledge} placeholder.",
    )
    prologue: str = Field(
        default="Hi! I'm your assistant. What can I do for you?",
        description="Initial greeting message shown when a new conversation starts.",
    )
    empty_response: str = Field(
        default="Sorry! No relevant content was found in the knowledge base!",
        description="Response returned when no relevant chunks are found during retrieval.",
    )


class DialogConfig(BaseModel):
    """Complete chat application (dialog) configuration.

    Combines all settings needed to create or update a RAGFlow dialog:
    identity, knowledge base linkage, LLM behavior, retrieval strategy,
    and prompt templates.
    """

    name: str = Field(
        default="My RAG Chat",
        min_length=1,
        max_length=255,
        description="Display name for the chat application.",
    )
    description: str = Field(
        default="A RAG-powered chat application",
        description="Description of the chat application's purpose.",
    )
    language: str = Field(
        default="English",
        description="Primary language for the chat application.",
    )
    kb_ids: list[str] = Field(
        default_factory=list,
        description="List of knowledge base IDs to link for retrieval.",
    )
    llm: LLMSettings = Field(default_factory=LLMSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    prompt: PromptConfig = Field(default_factory=PromptConfig)

    def to_api_payload(self) -> dict:
        """Convert to the JSON payload format expected by the RAGFlow API.

        Returns:
            Dict matching the ``POST /v1/dialog/set`` request body.
        """
        payload: dict = {
            "name": self.name,
            "description": self.description,
            "language": self.language,
            "kb_ids": self.kb_ids,
            "llm_setting": {
                "temperature": self.llm.temperature,
                "top_p": self.llm.top_p,
                "frequency_penalty": self.llm.frequency_penalty,
                "presence_penalty": self.llm.presence_penalty,
                "max_tokens": self.llm.max_tokens,
            },
            "similarity_threshold": self.retrieval.similarity_threshold,
            "vector_similarity_weight": self.retrieval.vector_similarity_weight,
            "top_n": self.retrieval.top_n,
            "top_k": self.retrieval.top_k,
            "prompt_config": {
                "system": self.prompt.system,
                "prologue": self.prompt.prologue,
                "parameters": [{"key": "knowledge", "optional": False}],
                "empty_response": self.prompt.empty_response,
            },
        }
        if self.llm.model_id:
            payload["llm_id"] = self.llm.model_id
        if self.retrieval.rerank_id:
            payload["rerank_id"] = self.retrieval.rerank_id
        return payload
