#!/usr/bin/env python3
"""
Interactive chat session with a RAGFlow chat application.

Connects to an existing dialog, creates a new conversation, and enters
an interactive loop where you can ask questions and receive streamed
responses with citations.

Usage:
    python scripts/chat.py --dialog-id DIALOG_ID --base-url http://localhost:9380 --api-key YOUR_KEY
    python scripts/chat.py --config config/local.yaml --dialog-id DIALOG_ID
    python scripts/chat.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client.ragflow_client import RAGFlowClient, RAGFlowError
from src.utils.config_loader import load_config
from src.utils.formatting import format_citations, format_doc_summary, print_streaming_response
from src.workflow.chat_setup import ChatApplicationWorkflow

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dialog-id",
        type=str,
        required=True,
        help="ID of the chat application (dialog) to connect to",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file for server connection settings",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="RAGFlow server URL (overrides config)",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="RAGFlow API key (overrides config)",
    )
    parser.add_argument(
        "--show-citations",
        action="store_true",
        default=False,
        help="Show citation details after each response",
    )
    parser.add_argument(
        "--conversation-name",
        type=str,
        default="CLI Chat Session",
        help="Name for the new conversation",
    )
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)
    server_config = config.get("server", {})

    base_url = args.base_url or server_config.get("base_url", "http://localhost:9380")
    api_key = args.api_key or server_config.get("api_key", "")
    timeout = server_config.get("timeout", 60)

    if not api_key:
        logger.error(
            "No API key provided. Set 'server.api_key' in your config file "
            "or use --api-key."
        )
        sys.exit(1)

    try:
        with RAGFlowClient(base_url=base_url, api_key=api_key, timeout=timeout) as client:
            workflow = ChatApplicationWorkflow(client)

            # Create a new conversation
            logger.info("Creating conversation in dialog %s", args.dialog_id)
            conv_id = workflow.create_conversation(
                args.dialog_id, name=args.conversation_name
            )
            print(f"\nConversation started (ID: {conv_id})")
            print("Type your questions below. Enter 'quit' or 'exit' to end.\n")

            while True:
                try:
                    user_input = input("You: ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\nGoodbye!")
                    break

                if not user_input:
                    continue
                if user_input.lower() in ("quit", "exit", "q"):
                    print("Goodbye!")
                    break

                print("\nAssistant: ", end="")
                try:
                    chunks = workflow.chat(conv_id, user_input, stream=True)
                    last_chunk = print_streaming_response(chunks)

                    if args.show_citations and last_chunk:
                        citations = workflow.extract_citations(last_chunk)
                        doc_summaries = workflow.format_doc_summary(last_chunk)

                        if citations:
                            print("\n--- Citations ---")
                            print(format_citations(citations))

                        if doc_summaries:
                            print("\n--- Source Documents ---")
                            print(format_doc_summary(doc_summaries))

                    print()

                except RAGFlowError as e:
                    print(f"\n[Error] {e.message}")
                    logger.error("Chat error: %s", e)

    except RAGFlowError as e:
        logger.error("RAGFlow API error: %s", e.message)
        sys.exit(1)
    except Exception as e:
        logger.error("Unexpected error: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
