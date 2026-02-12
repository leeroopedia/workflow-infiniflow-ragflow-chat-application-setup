#!/usr/bin/env python3
"""
Create and configure a RAGFlow chat application.

Reads configuration from a YAML file and creates a fully configured
chat application (dialog) with linked knowledge bases, LLM settings,
and retrieval parameters.

Usage:
    python scripts/setup_chat.py --config config/default.yaml
    python scripts/setup_chat.py --base-url http://localhost:9380 --api-key YOUR_KEY
    python scripts/setup_chat.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client.ragflow_client import RAGFlowClient, RAGFlowError
from src.models.dialog import DialogConfig
from src.utils.config_loader import config_to_dialog, load_config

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
        "--config",
        type=str,
        default=None,
        help="Path to YAML config file (default: config/default.yaml)",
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
        "--name",
        type=str,
        default=None,
        help="Chat application name (overrides config)",
    )
    parser.add_argument(
        "--kb-ids",
        nargs="+",
        default=None,
        help="Knowledge base IDs to link (overrides config)",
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
            "or use --api-key. Obtain your key from RAGFlow user settings."
        )
        sys.exit(1)

    # Build dialog config from YAML + CLI overrides
    dialog_config = config_to_dialog(config)
    if args.name:
        dialog_config.name = args.name
    if args.kb_ids:
        dialog_config.kb_ids = args.kb_ids

    if not dialog_config.kb_ids:
        logger.warning(
            "No knowledge base IDs specified. The chat application will have "
            "nothing to retrieve from. Use --kb-ids or set 'knowledge_bases' in config."
        )

    # Create dialog
    try:
        with RAGFlowClient(base_url=base_url, api_key=api_key, timeout=timeout) as client:
            logger.info("Connecting to RAGFlow at %s", base_url)

            payload = dialog_config.to_api_payload()
            result = client.create_dialog(payload)

            data = result.get("data", {})
            dialog_id = data.get("id", data.get("kb_id", ""))

            print("\n=== Chat Application Created ===")
            print(f"  Dialog ID:   {dialog_id}")
            print(f"  Name:        {dialog_config.name}")
            print(f"  KB IDs:      {dialog_config.kb_ids}")
            print(f"  LLM Model:   {dialog_config.llm.model_id or '(tenant default)'}")
            print(f"  Temperature: {dialog_config.llm.temperature}")
            print(f"  Top-N:       {dialog_config.retrieval.top_n}")
            print(f"  Similarity:  {dialog_config.retrieval.similarity_threshold}")
            print()
            print("To start chatting, run:")
            print(f"  python scripts/chat.py --dialog-id {dialog_id} --base-url {base_url} --api-key YOUR_KEY")
            print()
            print(json.dumps({"dialog_id": dialog_id}, indent=2))

    except RAGFlowError as e:
        logger.error("RAGFlow API error: %s", e.message)
        sys.exit(1)
    except Exception as e:
        logger.error("Unexpected error: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
