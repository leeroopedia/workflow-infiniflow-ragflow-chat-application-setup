# RAGFlow Chat Application Setup

> Create, configure, and interact with RAG-powered chat applications on a RAGFlow server using a simple Python client.

## Overview

### What is this?

This project provides a Python client and CLI tools for setting up chat applications on [RAGFlow](https://github.com/infiniflow/ragflow), an open-source Retrieval-Augmented Generation engine. It automates the end-to-end process of creating a chat application, linking it to knowledge bases full of your documents, configuring the language model and retrieval strategy, and running interactive conversations that produce answers grounded in your data with traceable citations.

### Why use this?

Setting up a RAG chat application in RAGFlow involves multiple configuration steps across dialogs, knowledge bases, LLM parameters, and retrieval settings. This project wraps those steps into a clean, scriptable workflow so you can:

- **Automate setup** instead of clicking through the web UI
- **Version-control configuration** using YAML files
- **Run chat sessions from the terminal** with real-time streamed responses
- **Integrate RAGFlow chat** into your own Python applications

### When to use this?

Use this workflow when you have a running RAGFlow instance with at least one knowledge base populated with processed documents and you want to:

- Create a new chat application linked to those knowledge bases
- Script repeatable chat application configurations
- Build CLI-based or programmatic chat interfaces against RAGFlow
- Test and iterate on RAG retrieval and LLM settings

**Example use cases:**
- Internal Q&A bot backed by company documentation
- Research assistant over a corpus of academic papers
- Customer support chatbot grounded in product manuals
- Developer tool for testing different RAG configurations

---

## Quick Start

### Prerequisites

- Python 3.10+
- A running RAGFlow server (see [RAGFlow deployment docs](https://ragflow.io/docs/dev/))
- At least one knowledge base with processed documents in RAGFlow
- A RAGFlow API key (obtain from **User Settings** in the RAGFlow web UI)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-infiniflow-ragflow-chat-application-setup.git
cd workflow-infiniflow-ragflow-chat-application-setup
pip install -r requirements.txt
```

### Basic Usage

**1. Create a chat application:**

```bash
python scripts/setup_chat.py \
  --base-url http://localhost:9380 \
  --api-key YOUR_API_KEY \
  --name "My Support Bot" \
  --kb-ids KB_ID_1 KB_ID_2
```

**2. Start an interactive chat session:**

```bash
python scripts/chat.py \
  --dialog-id DIALOG_ID_FROM_STEP_1 \
  --base-url http://localhost:9380 \
  --api-key YOUR_API_KEY \
  --show-citations
```

**3. List available resources:**

```bash
# List knowledge bases to find their IDs
python scripts/list_resources.py --type kb --base-url http://localhost:9380 --api-key YOUR_KEY

# List existing chat applications
python scripts/list_resources.py --type dialogs --base-url http://localhost:9380 --api-key YOUR_KEY
```

---

## Project Structure

```
workflow-infiniflow-ragflow-chat-application-setup/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default configuration (copy to local.yaml to customize)
├── src/
│   ├── __init__.py
│   ├── client/
│   │   ├── __init__.py
│   │   └── ragflow_client.py     # HTTP client for RAGFlow REST API with SSE streaming
│   ├── models/
│   │   ├── __init__.py
│   │   └── dialog.py             # Pydantic models for dialog/LLM/retrieval configuration
│   ├── workflow/
│   │   ├── __init__.py
│   │   └── chat_setup.py         # 6-step workflow orchestration
│   └── utils/
│       ├── __init__.py
│       ├── config_loader.py      # YAML config loading and merging
│       └── formatting.py         # Terminal output formatting for responses and citations
├── scripts/
│   ├── setup_chat.py             # Create and configure a chat application
│   ├── chat.py                   # Interactive chat session
│   └── list_resources.py         # List knowledge bases, dialogs, conversations
└── tests/
    ├── __init__.py
    ├── test_models.py            # Model validation tests
    └── test_workflow.py          # Citation extraction tests
```

**Why this structure?** This workflow is an API client that orchestrates calls to a running RAGFlow server. The structure separates the HTTP transport layer (`client/`), validated data models (`models/`), business logic (`workflow/`), and user-facing entry points (`scripts/`). This makes it straightforward to use the client programmatically in your own code or run the CLI scripts directly.

---

## Configuration

Copy `config/default.yaml` to `config/local.yaml` and customize:

```bash
cp config/default.yaml config/local.yaml
# Edit config/local.yaml with your settings
```

Then use it:

```bash
python scripts/setup_chat.py --config config/local.yaml
```

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `server.base_url` | RAGFlow server URL | `http://localhost:9380` |
| `server.api_key` | API key from RAGFlow user settings | (required) |
| `dialog.name` | Chat application display name | `My RAG Chat` |
| `knowledge_bases` | List of KB IDs to link | `[]` |
| `llm.model_id` | LLM model (empty = tenant default) | `""` |
| `llm.temperature` | Sampling temperature (0.0-2.0) | `0.1` |
| `llm.max_tokens` | Max response tokens | `512` |
| `retrieval.similarity_threshold` | Min similarity score (0.0-1.0) | `0.2` |
| `retrieval.vector_similarity_weight` | Vector vs keyword weight (0.0-1.0) | `0.3` |
| `retrieval.top_n` | Number of chunks retrieved | `6` |
| `retrieval.top_k` | Initial retrieval pool size | `1024` |
| `retrieval.rerank_id` | Reranking model ID (optional) | `""` |

---

## Detailed Usage

### Step-by-Step Guide

This workflow follows 6 steps matching the RAGFlow chat application lifecycle:

**Step 1 - Create Chat Application:** A "dialog" is created in RAGFlow to serve as the configuration container.

**Step 2 - Select Knowledge Bases:** One or more knowledge bases are linked, defining where retrieval searches for relevant content.

**Step 3 - Configure LLM Settings:** Choose the language model and set generation parameters (temperature, top-p, penalties, token limit).

**Step 4 - Configure Retrieval Settings:** Tune hybrid search with similarity thresholds, vector/keyword weighting, chunk limits, and optional reranking.

**Step 5 - Create Conversation and Chat:** Start a conversation and send messages. Responses are streamed via Server-Sent Events (SSE).

**Step 6 - Review Citations:** Each response includes inline `[ID:N]` citation markers mapped to specific document chunks for verification.

### Programmatic Usage

```python
from src.client import RAGFlowClient
from src.models import DialogConfig, LLMSettings, RetrievalSettings
from src.workflow import ChatApplicationWorkflow

# Connect to RAGFlow
client = RAGFlowClient(
    base_url="http://localhost:9380",
    api_key="your-api-key",
)
workflow = ChatApplicationWorkflow(client)

# Create a configured chat application (Steps 1-4)
dialog_id = workflow.create_chat_application(DialogConfig(
    name="Research Assistant",
    kb_ids=["kb_abc123", "kb_def456"],
    llm=LLMSettings(temperature=0.2, max_tokens=1024),
    retrieval=RetrievalSettings(top_n=8, similarity_threshold=0.3),
))

# Start a conversation (Step 5)
conv_id = workflow.create_conversation(dialog_id)

# Chat with streaming (Step 5)
for chunk in workflow.chat(conv_id, "What are the main findings?"):
    print(chunk.get("answer", ""), end="", flush=True)

# Review citations (Step 6)
# (use the last chunk from the stream)
citations = workflow.extract_citations(chunk)
for cite in citations:
    print(f"Source: {cite['doc_name']} (similarity: {cite['similarity']:.2f})")

client.close()
```

### Advanced Options

**Override LLM settings after creation:**

```python
workflow.update_llm_settings(
    dialog_id,
    model_id="gpt-4-turbo",
    temperature=0.05,
    max_tokens=2048,
)
```

**Adjust retrieval settings:**

```python
workflow.update_retrieval_settings(
    dialog_id,
    similarity_threshold=0.4,
    top_n=10,
    rerank_id="bce-reranker-base_v1",
)
```

---

## Development

### Running Tests

```bash
# Using pytest
pip install pytest
pytest tests/

# Or run directly
python tests/test_models.py
python tests/test_workflow.py
```

### Code Style

This project uses type hints throughout and follows standard Python conventions. Models are validated with Pydantic v2.

---

## References

- [RAGFlow Repository](https://github.com/infiniflow/ragflow) - Source RAG engine
- [RAGFlow Documentation](https://ragflow.io/docs/dev/) - Official documentation
- [RAGFlow API Reference](https://ragflow.io/docs/dev/http_api_reference) - REST API details

---

## License

This project is provided as a workflow reference implementation. See [RAGFlow's license](https://github.com/infiniflow/ragflow/blob/main/LICENSE) for the upstream project.
