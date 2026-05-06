from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_CONFIG_DIR = PROJECT_ROOT / "configs"
MODEL_DOWNLOAD_ROOT = PROJECT_ROOT / "models" / "huggingface"


def repo_id_to_dirname(repo_id: str) -> str:
    return repo_id.replace("/", "--")


def get_model_download_path(repo_id: str) -> Path:
    return MODEL_DOWNLOAD_ROOT / repo_id_to_dirname(repo_id)


def bytes_to_gb(size_bytes: int) -> float:
    return round(size_bytes / 1_000_000_000, 2)


def format_parameter_count(parameter_count: int | None) -> str:
    if parameter_count is None:
        return "Not available"
    if parameter_count >= 1_000_000_000:
        return f"{parameter_count / 1_000_000_000:.2f}B"
    if parameter_count >= 1_000_000:
        return f"{parameter_count / 1_000_000:.2f}M"
    return f"{parameter_count:,}"


def load_model_configs() -> list[dict[str, Any]]:
    configs: list[dict[str, Any]] = []
    for path in sorted(MODEL_CONFIG_DIR.glob("model.*.yaml")):
        with path.open("r", encoding="utf-8") as handle:
            payload = yaml.safe_load(handle) or {}
        payload["config_path"] = str(path.relative_to(PROJECT_ROOT))
        configs.append(payload)
    return configs


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _sum_file_sizes(paths: list[Path]) -> int:
    return sum(path.stat().st_size for path in paths if path.is_file())


def _read_safetensors_header(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        header_size = int.from_bytes(handle.read(8), "little")
        header = handle.read(header_size)
    return json.loads(header)


def _count_safetensor_parameters(paths: list[Path]) -> int | None:
    if not paths:
        return None

    total = 0
    for path in paths:
        header = _read_safetensors_header(path)
        for key, tensor_metadata in header.items():
            if key == "__metadata__":
                continue
            numel = 1
            for dimension in tensor_metadata["shape"]:
                numel *= dimension
            total += numel
    return total


def inspect_local_model(repo_id: str) -> dict[str, Any]:
    local_path = get_model_download_path(repo_id)
    metadata: dict[str, Any] = {
        "local_path": str(local_path),
        "is_downloaded": local_path.exists(),
        "parameter_count": None,
        "parameter_count_display": "Not downloaded",
        "model_size_gb": None,
        "model_size_display": "Not downloaded",
        "snapshot_size_gb": None,
        "transformer_blocks": None,
        "transformer_blocks_display": "Not downloaded",
    }

    if not local_path.exists():
        return metadata

    config_path = local_path / "config.json"
    if config_path.exists():
        config = _read_json(config_path)
        text_config = config.get("text_config", {})
        vision_config = config.get("vision_config", {})
        transformer_blocks = config.get("num_hidden_layers") or text_config.get("num_hidden_layers")
        metadata["transformer_blocks"] = transformer_blocks
        metadata["transformer_blocks_display"] = str(transformer_blocks or "Not available")
        metadata["architecture"] = ", ".join(config.get("architectures", [])) or "Not available"
        metadata["torch_dtype"] = config.get("torch_dtype", "Not available")
        metadata["vision_blocks"] = vision_config.get("num_hidden_layers")

    safetensor_paths = sorted(local_path.glob("*.safetensors"))
    parameter_count = _count_safetensor_parameters(safetensor_paths)
    weight_size_bytes = _sum_file_sizes(safetensor_paths)
    snapshot_size_bytes = _sum_file_sizes([path for path in local_path.rglob("*") if path.is_file()])

    metadata["parameter_count"] = parameter_count
    metadata["parameter_count_display"] = format_parameter_count(parameter_count)
    metadata["model_size_gb"] = bytes_to_gb(weight_size_bytes)
    metadata["model_size_display"] = f"{bytes_to_gb(weight_size_bytes):.2f} GB"
    metadata["snapshot_size_gb"] = bytes_to_gb(snapshot_size_bytes)
    return metadata


def get_model_registry() -> list[dict[str, Any]]:
    registry: list[dict[str, Any]] = []
    for config in load_model_configs():
        repo_id = config["checkpoint"]
        local_metadata = inspect_local_model(repo_id)
        registry.append(
            {
                "id": config["id"],
                "display_name": config["display_name"],
                "provider": config.get("provider", "Google / Hugging Face"),
                "checkpoint": repo_id,
                "precision": config.get("precision", "TBD"),
                "device": config.get("device", "auto"),
                "status": "downloaded" if local_metadata["is_downloaded"] else "not downloaded",
                "download_root": str(MODEL_DOWNLOAD_ROOT),
                "notes": config.get("notes", ""),
                **local_metadata,
            }
        )
        if registry[-1].get("precision") == "TBD" and registry[-1].get("torch_dtype"):
            registry[-1]["precision"] = registry[-1]["torch_dtype"]
    return registry


MODEL_REGISTRY = get_model_registry()
