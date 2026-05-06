from __future__ import annotations

from typing import Any

from app.backend.sandbox import get_capture_run, get_capture_tensor_map, list_capture_runs


def get_analysis_capture_options() -> list[dict[str, Any]]:
    return list_capture_runs()


def compute_svd_analysis(
    *,
    capture_ids: list[str],
    normalize_tokens: bool = True,
    block_indices: list[int] | None = None,
    singular_x: int = 1,
    singular_y: int = 2,
) -> dict[str, Any]:
    import torch

    runs = []
    selected_blocks = sorted(set(block_indices or []))
    singular_x = max(1, singular_x)
    singular_y = max(1, singular_y)
    for capture_id in capture_ids:
        capture = get_capture_run(capture_id)
        if capture is None:
            continue

        tensor_map = get_capture_tensor_map(capture_id)
        rows = []
        token_labels = []
        captured_blocks = sorted({block for token_map in tensor_map.values() for block in token_map.keys()})
        blocks_for_run = [block for block in (selected_blocks or captured_blocks) if block in captured_blocks]
        missing_blocks = [block for block in selected_blocks if block not in captured_blocks]

        for token in capture["tokens"]:
            token_index = int(token["index"])
            block_vectors = tensor_map.get(token_index, {})
            if not block_vectors:
                continue
            vectors = [block_vectors[block].reshape(-1).float() for block in blocks_for_run if block in block_vectors]
            if not vectors:
                continue
            row = torch.cat(vectors)
            if normalize_tokens:
                norm = row.norm(p=2)
                if float(norm.item()) > 0:
                    row = row / norm
            rows.append(row)
            token_labels.append(
                {
                    "index": token_index,
                    "text": token["text"],
                    "source": token["source"],
                }
            )

        if not rows:
            runs.append(_empty_run(capture, captured_blocks, blocks_for_run, missing_blocks))
            continue

        matrix = torch.stack(rows)
        singular_values = torch.linalg.svdvals(matrix)
        singular_list = [round(float(value), 6) for value in singular_values.detach().cpu().tolist()]
        x_value = _singular_value_at(singular_list, singular_x)
        y_value = _singular_value_at(singular_list, singular_y)

        mean_selected = (x_value + y_value) / 2
        std_selected = _std([x_value, y_value], mean_selected)
        runs.append(
            {
                "capture_id": capture["capture_id"],
                "model_id": capture["model_id"],
                "created_at": capture["created_at"],
                "tags": sorted(capture.get("tags", [])),
                "token_count": len(token_labels),
                "feature_count": int(matrix.shape[1]),
                "captured_blocks": captured_blocks,
                "used_blocks": blocks_for_run,
                "missing_blocks": missing_blocks,
                "warnings": _warnings_for_missing(capture, missing_blocks),
                "singular_values": singular_list,
                "plot_values": [x_value, y_value],
                "mean_selected": round(float(mean_selected), 6),
                "std_selected": round(float(std_selected), 6),
                "tokens": token_labels,
            }
        )

    return {
        "normalize_tokens": normalize_tokens,
        "block_indices": selected_blocks,
        "singular_x": singular_x,
        "singular_y": singular_y,
        "runs": runs,
    }


def _empty_run(
    capture: dict[str, Any],
    captured_blocks: list[int] | None = None,
    used_blocks: list[int] | None = None,
    missing_blocks: list[int] | None = None,
) -> dict[str, Any]:
    missing_blocks = missing_blocks or []
    return {
        "capture_id": capture["capture_id"],
        "model_id": capture["model_id"],
        "created_at": capture["created_at"],
        "tags": sorted(capture.get("tags", [])),
        "token_count": 0,
        "feature_count": 0,
        "captured_blocks": captured_blocks or [],
        "used_blocks": used_blocks or [],
        "missing_blocks": missing_blocks,
        "warnings": _warnings_for_missing(capture, missing_blocks),
        "singular_values": [],
        "plot_values": [0.0, 0.0],
        "mean_selected": 0.0,
        "std_selected": 0.0,
        "tokens": [],
    }


def _singular_value_at(values: list[float], index: int) -> float:
    if index <= 0 or index > len(values):
        return 0.0
    return values[index - 1]


def _warnings_for_missing(capture: dict[str, Any], missing_blocks: list[int]) -> list[str]:
    if not missing_blocks:
        return []
    return [
        f"{capture['capture_id'][:8]} does not include layer(s): "
        + ", ".join(str(block) for block in missing_blocks)
    ]


def _std(values: list[float], mean: float) -> float:
    if not values:
        return 0.0
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return variance**0.5
