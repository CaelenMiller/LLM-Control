from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from huggingface_hub import snapshot_download

from app.backend.model_registry import get_model_download_path, get_model_registry


DEFAULT_ALLOW_PATTERNS = [
    "*.json",
    "*.model",
    "*.safetensors",
    "*.txt",
    "tokenizer*",
    "generation_config.json",
]


def find_model(model_id: str) -> dict:
    for model in get_model_registry():
        if model["id"] == model_id:
            return model
    raise SystemExit(f"Unknown model id: {model_id}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download a configured Hugging Face model into models/huggingface.")
    parser.add_argument("--model-id", default="gemma-3-4b")
    parser.add_argument("--revision", default=None)
    parser.add_argument("--token", default=None, help="Optional Hugging Face token. Falls back to cached login/env token.")
    args = parser.parse_args()

    model = find_model(args.model_id)
    repo_id = model["checkpoint"]
    local_dir = get_model_download_path(repo_id)
    local_dir.mkdir(parents=True, exist_ok=True)

    path = snapshot_download(
        repo_id=repo_id,
        revision=args.revision,
        local_dir=local_dir,
        token=args.token,
        allow_patterns=DEFAULT_ALLOW_PATTERNS,
    )
    print(path)


if __name__ == "__main__":
    main()
