#!/usr/bin/env python3
"""
List available RAGFlow resources (knowledge bases, dialogs, conversations).

Useful for discovering resource IDs needed by other scripts.

Usage:
    python scripts/list_resources.py --base-url http://localhost:9380 --api-key YOUR_KEY
    python scripts/list_resources.py --config config/local.yaml --type kb
    python scripts/list_resources.py --type conversations --dialog-id DIALOG_ID
    python scripts/list_resources.py --help
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.client.ragflow_client import RAGFlowClient, RAGFlowError
from src.utils.config_loader import load_config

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
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="RAGFlow server URL",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="RAGFlow API key",
    )
    parser.add_argument(
        "--type",
        choices=["kb", "dialogs", "conversations"],
        default="dialogs",
        help="Resource type to list (default: dialogs)",
    )
    parser.add_argument(
        "--dialog-id",
        type=str,
        default=None,
        help="Dialog ID (required when listing conversations)",
    )
    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)
    server_config = config.get("server", {})

    base_url = args.base_url or server_config.get("base_url", "http://localhost:9380")
    api_key = args.api_key or server_config.get("api_key", "")

    if not api_key:
        logger.error("No API key provided. Use --api-key or set in config.")
        sys.exit(1)

    try:
        with RAGFlowClient(base_url=base_url, api_key=api_key) as client:
            if args.type == "kb":
                result = client.list_knowledge_bases()
                print("=== Knowledge Bases ===")
            elif args.type == "dialogs":
                result = client.list_dialogs()
                print("=== Chat Applications (Dialogs) ===")
            elif args.type == "conversations":
                if not args.dialog_id:
                    logger.error("--dialog-id is required when listing conversations")
                    sys.exit(1)
                result = client.list_conversations(args.dialog_id)
                print(f"=== Conversations for Dialog {args.dialog_id} ===")
            else:
                logger.error("Unknown resource type: %s", args.type)
                sys.exit(1)

            data = result.get("data", [])
            if isinstance(data, list):
                for item in data:
                    item_id = item.get("id", "N/A")
                    item_name = item.get("name", item.get("title", "Unnamed"))
                    print(f"  {item_id}  {item_name}")
                print(f"\nTotal: {len(data)}")
            else:
                print(json.dumps(data, indent=2, ensure_ascii=False))

    except RAGFlowError as e:
        logger.error("RAGFlow API error: %s", e.message)
        sys.exit(1)


if __name__ == "__main__":
    main()
