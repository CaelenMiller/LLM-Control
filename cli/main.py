import argparse
import json
import sys

from app.backend.model_registry import get_model_registry
from app.backend.sample_data import DASHBOARD_SUMMARY, DATASET_REGISTRY


def print_json(payload):
    print(json.dumps(payload, indent=2))


def cmd_status(args):
    summary = dict(DASHBOARD_SUMMARY)
    models = get_model_registry()
    summary["cards"] = [
        {"label": "Models", "value": f"{len(models)} configured", "detail": models[0]["status"] if models else "None"},
        *summary["cards"][1:],
    ]
    print_json(summary)


def cmd_model_info(args):
    for model in get_model_registry():
        if model["id"] == args.model_id:
            print_json(model)
            return 0
    print(f"Unknown model id: {args.model_id}", file=sys.stderr)
    return 1


def cmd_list_datasets(args):
    print_json({"datasets": DATASET_REGISTRY})
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m cli.main",
        description="CLI entry point for Gemma Control Lab local/HPC workflows.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    status_parser = subparsers.add_parser("status", help="Show current skeleton status.")
    status_parser.set_defaults(func=cmd_status)

    model_parser = subparsers.add_parser("model-info", help="Show model metadata.")
    model_parser.add_argument("--model-id", default="gemma-3-4b")
    model_parser.set_defaults(func=cmd_model_info)

    dataset_parser = subparsers.add_parser("list-datasets", help="List registered datasets.")
    dataset_parser.set_defaults(func=cmd_list_datasets)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    result = args.func(args)
    if isinstance(result, int):
        raise SystemExit(result)


if __name__ == "__main__":
    main()
