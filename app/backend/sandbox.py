from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

from app.backend.model_registry import PROJECT_ROOT
from app.backend.model_registry import get_model_registry

SANDBOX_DATA_ROOT = PROJECT_ROOT / "data" / "sandbox"

@dataclass
class LoadedModel:
    model_id: str
    local_path: str
    processor: Any
    model: Any


_LOADED_MODEL: LoadedModel | None = None
_MODEL_LOCK = threading.Lock()
_STOP_EVENTS: dict[str, threading.Event] = {}
_CAPTURE_RUNS: dict[str, dict[str, Any]] = {}
_CAPTURE_TENSORS: dict[str, dict[int, dict[int, Any]]] = {}
_CAPTURE_ORDER: list[str] = []


def get_sandbox_model_options() -> list[dict[str, Any]]:
    return get_model_registry()


def get_model_by_id(model_id: str) -> dict[str, Any]:
    for model in get_model_registry():
        if model["id"] == model_id:
            return model
    raise ValueError(f"Unknown model id: {model_id}")


def get_allowed_blocks(model_id: str) -> list[int]:
    model = get_model_by_id(model_id)
    block_count = int(model.get("transformer_blocks") or 0)
    return list(range(block_count))


def clamp_generation_settings(max_new_tokens: int, temperature: float, top_k: int) -> tuple[int, float, int]:
    return max(1, min(max_new_tokens, 512)), max(0.0, min(temperature, 2.0)), max(1, min(top_k, 100))


def stop_generation(run_id: str) -> bool:
    stop_event = _STOP_EVENTS.get(run_id)
    if stop_event is None:
        return False
    stop_event.set()
    return True


def list_capture_runs() -> list[dict[str, Any]]:
    _load_capture_index_from_disk()
    runs = []
    for capture_id in reversed(_CAPTURE_ORDER):
        run = _CAPTURE_RUNS[capture_id]
        runs.append(
            {
                "capture_id": capture_id,
                "model_id": run["model_id"],
                "created_at": run["created_at"],
                "token_count": len(run["tokens"]),
                "block_count": len(run["blocks"]),
                "captured_blocks": run.get("selected_blocks", _captured_blocks_from_tokens(run)),
                "full_text": run["full_text"],
                "tags": sorted(run.get("tags", [])),
            }
        )
    return runs


def _captured_blocks_from_tokens(capture: dict[str, Any]) -> list[int]:
    blocks = set()
    for token in capture.get("tokens", []):
        for block in token.get("captures", {}).keys():
            blocks.add(int(block))
    return sorted(blocks)


def get_capture_run(capture_id: str | None = None) -> dict[str, Any] | None:
    _load_capture_index_from_disk()
    if capture_id:
        return _CAPTURE_RUNS.get(capture_id)
    if not _CAPTURE_ORDER:
        return None
    return _CAPTURE_RUNS[_CAPTURE_ORDER[-1]]


def list_tags() -> list[str]:
    _load_capture_index_from_disk()
    tags = set()
    for capture in _CAPTURE_RUNS.values():
        tags.update(capture.get("tags", []))
    return sorted(tags)


def update_capture_tags(capture_id: str, tags: list[str]) -> dict[str, Any] | None:
    _load_capture_index_from_disk()
    capture = _CAPTURE_RUNS.get(capture_id)
    if capture is None:
        return None

    normalized = sorted(
        {
            tag.strip()
            for tag in tags
            if isinstance(tag, str) and tag.strip()
        }
    )
    capture["tags"] = normalized
    _save_capture_run_to_disk(capture)
    return capture


def _save_capture_run(capture: dict[str, Any]) -> None:
    capture_id = capture["capture_id"]
    _CAPTURE_RUNS[capture_id] = capture
    _CAPTURE_ORDER.append(capture_id)
    _save_capture_run_to_disk(capture)
    while len(_CAPTURE_ORDER) > 20:
        old_id = _CAPTURE_ORDER.pop(0)
        _CAPTURE_RUNS.pop(old_id, None)
        _CAPTURE_TENSORS.pop(old_id, None)


def get_capture_tensor_map(capture_id: str):
    _load_capture_index_from_disk()
    if capture_id in _CAPTURE_TENSORS:
        return _CAPTURE_TENSORS[capture_id]

    tensor_path = SANDBOX_DATA_ROOT / capture_id / "residuals.pt"
    if not tensor_path.exists():
        return {}

    import torch

    _CAPTURE_TENSORS[capture_id] = torch.load(tensor_path, map_location="cpu", weights_only=True)
    return _CAPTURE_TENSORS[capture_id]


def _save_capture_run_to_disk(capture: dict[str, Any]) -> None:
    capture_id = capture["capture_id"]
    capture_dir = SANDBOX_DATA_ROOT / capture_id
    capture_dir.mkdir(parents=True, exist_ok=True)
    with (capture_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(capture, handle, indent=2)

    tensor_map = _CAPTURE_TENSORS.get(capture_id, {})
    if tensor_map:
        import torch

        torch.save(tensor_map, capture_dir / "residuals.pt")


def _load_capture_index_from_disk() -> None:
    if not SANDBOX_DATA_ROOT.exists():
        return

    for metadata_path in sorted(SANDBOX_DATA_ROOT.glob("*/metadata.json")):
        capture_id = metadata_path.parent.name
        if capture_id in _CAPTURE_RUNS:
            continue
        with metadata_path.open("r", encoding="utf-8") as handle:
            capture = json.load(handle)
        _CAPTURE_RUNS[capture_id] = capture
        _CAPTURE_ORDER.append(capture_id)


def _load_model(model_metadata: dict[str, Any]) -> LoadedModel:
    global _LOADED_MODEL

    import torch
    from transformers import AutoProcessor, Gemma3ForConditionalGeneration

    with _MODEL_LOCK:
        if (
            _LOADED_MODEL is not None
            and _LOADED_MODEL.model_id == model_metadata["id"]
            and _LOADED_MODEL.local_path == model_metadata["local_path"]
        ):
            return _LOADED_MODEL

        if not model_metadata["is_downloaded"]:
            raise ValueError(f"{model_metadata['display_name']} is not downloaded.")

        processor = AutoProcessor.from_pretrained(model_metadata["local_path"], local_files_only=True, use_fast=False)
        model = Gemma3ForConditionalGeneration.from_pretrained(
            model_metadata["local_path"],
            device_map=None,
            dtype=torch.bfloat16,
            local_files_only=True,
        )
        model.eval()

        _LOADED_MODEL = LoadedModel(
            model_id=model_metadata["id"],
            local_path=model_metadata["local_path"],
            processor=processor,
            model=model,
        )
        return _LOADED_MODEL


def _build_input_ids(loaded: LoadedModel, prompt: str, continuation: str):
    import torch

    messages = [
        {
            "role": "user",
            "content": [{"type": "text", "text": prompt}],
        }
    ]
    inputs = loaded.processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )

    if continuation.strip():
        continuation_ids = loaded.processor.tokenizer(
            continuation,
            add_special_tokens=False,
            return_tensors="pt",
        )["input_ids"]
        inputs["input_ids"] = torch.cat([inputs["input_ids"], continuation_ids], dim=-1)
        continuation_length = continuation_ids.shape[-1]
        for key, value in list(inputs.items()):
            if key == "input_ids" or value.shape[-1] != inputs["input_ids"].shape[-1] - continuation_length:
                continue
            fill_value = 1 if key == "attention_mask" else 0
            extension = torch.full(
                (*value.shape[:-1], continuation_length),
                fill_value,
                dtype=value.dtype,
                device=value.device,
            )
            inputs[key] = torch.cat([value, extension], dim=-1)

    return {key: value.to(loaded.model.device) for key, value in inputs.items()}


def stream_response_events(
    *,
    model_id: str,
    prompt: str,
    continuation: str,
    max_new_tokens: int,
    temperature: float,
    capture_residuals: bool = False,
    capture_blocks: list[int] | None = None,
    top_k: int = 10,
) -> Iterator[str]:
    import torch

    prompt = prompt.strip()
    if not prompt:
        yield _json_line({"type": "error", "message": "Enter a prompt before generating."})
        return

    max_new_tokens, temperature, top_k = clamp_generation_settings(max_new_tokens, temperature, top_k)
    model_metadata = get_model_by_id(model_id)
    allowed_blocks = get_allowed_blocks(model_id)
    selected_blocks = sorted(set(capture_blocks if capture_blocks is not None else allowed_blocks))
    selected_blocks = [block for block in selected_blocks if block in allowed_blocks]
    run_id = uuid.uuid4().hex
    capture_id = uuid.uuid4().hex if capture_residuals else None
    stop_event = threading.Event()
    _STOP_EVENTS[run_id] = stop_event
    started_at = time.perf_counter()
    generated_text = ""
    generated_token_count = 0
    hooks = []
    residual_cache: dict[int, Any] = {}
    capture_tokens: list[dict[str, Any]] = []

    try:
        loaded = _load_model(model_metadata)
        tokenizer = loaded.processor.tokenizer
        inputs = _build_input_ids(loaded, prompt, continuation)
        input_token_count = int(inputs["input_ids"].shape[-1])
        input_token_ids = inputs["input_ids"][0].detach().cpu().tolist()
        capture_tokens.extend(_prompt_token_rows(tokenizer, input_token_ids, selected_blocks))

        if capture_residuals:
            hooks = _register_residual_hooks(loaded.model, selected_blocks, residual_cache)

        eos_ids = loaded.model.generation_config.eos_token_id
        if eos_ids is None:
            eos_id_set = set()
        elif isinstance(eos_ids, list):
            eos_id_set = set(eos_ids)
        else:
            eos_id_set = {eos_ids}

        yield _json_line(
            {
                "type": "start",
                "run_id": run_id,
                "capture_id": capture_id,
                "input_tokens": input_token_count,
                "max_new_tokens": max_new_tokens,
                "temperature": temperature,
                "capture_enabled": capture_residuals,
                "capture_blocks": selected_blocks,
                "top_k": top_k,
            }
        )

        with torch.inference_mode():
            for _ in range(max_new_tokens):
                if stop_event.is_set():
                    break

                residual_cache.clear()
                outputs = loaded.model(**inputs, use_cache=True)
                logits = outputs.logits[:, -1, :]
                probability_logits = logits / temperature if temperature > 0 else logits
                probabilities = torch.softmax(probability_logits.float(), dim=-1)
                top_probabilities, top_indices = torch.topk(probabilities[0], k=top_k)

                if temperature > 0:
                    next_token = torch.multinomial(probabilities, num_samples=1)
                else:
                    next_token = torch.argmax(logits, dim=-1, keepdim=True)

                token_id = int(next_token[0, 0].item())
                token_text = tokenizer.decode([token_id], skip_special_tokens=True)
                generated_text += token_text
                generated_token_count += 1

                row = {
                    "index": len(capture_tokens),
                    "token_id": token_id,
                    "text": token_text,
                    "source": "generated",
                    "top_k": _format_topk(tokenizer, top_indices, top_probabilities),
                    "captures": _format_residual_captures(
                        residual_cache,
                        selected_blocks,
                        capture_id,
                        len(capture_tokens),
                    )
                    if capture_residuals
                    else {},
                }
                capture_tokens.append(row)

                yield _json_line({"type": "token", "text": token_text})

                if token_id in eos_id_set:
                    break

                inputs = _next_step_inputs(inputs, next_token, getattr(outputs, "past_key_values", None))

        elapsed_seconds = time.perf_counter() - started_at
        if capture_residuals and capture_id:
            _save_capture_run(
                {
                    "capture_id": capture_id,
                    "run_id": run_id,
                    "model_id": model_id,
                    "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "prompt": prompt,
                    "continuation": continuation,
                    "generated_text": generated_text,
                    "full_text": prompt + continuation + generated_text,
                    "blocks": allowed_blocks,
                    "selected_blocks": selected_blocks,
                    "tags": [],
                    "top_k": top_k,
                    "tokens": capture_tokens,
                }
            )

        yield _json_line(
            {
                "type": "done",
                "stopped": stop_event.is_set(),
                "generated_tokens": generated_token_count,
                "elapsed_seconds": round(elapsed_seconds, 2),
                "tokens_per_second": round(generated_token_count / elapsed_seconds, 2) if elapsed_seconds > 0 else None,
                "capture_id": capture_id,
            }
        )
    except Exception as exc:
        yield _json_line({"type": "error", "message": str(exc)})
    finally:
        for hook in hooks:
            hook.remove()
        _STOP_EVENTS.pop(run_id, None)


def _next_step_inputs(inputs: dict[str, Any], next_token, past_key_values):
    import torch

    next_inputs = {
        "input_ids": next_token,
        "past_key_values": past_key_values,
    }
    if "attention_mask" in inputs:
        extension = torch.ones((*inputs["attention_mask"].shape[:-1], 1), dtype=inputs["attention_mask"].dtype, device=inputs["attention_mask"].device)
        next_inputs["attention_mask"] = torch.cat([inputs["attention_mask"], extension], dim=-1)
    if "token_type_ids" in inputs:
        extension = torch.zeros((*inputs["token_type_ids"].shape[:-1], 1), dtype=inputs["token_type_ids"].dtype, device=inputs["token_type_ids"].device)
        next_inputs["token_type_ids"] = torch.cat([inputs["token_type_ids"], extension], dim=-1)
    return next_inputs


def _register_residual_hooks(model, selected_blocks: list[int], residual_cache: dict[int, Any]) -> list[Any]:
    hooks = []
    layers = model.language_model.layers

    def make_hook(block_index: int):
        def hook(_module, _inputs, output):
            tensor = output[0] if isinstance(output, tuple) else output
            residual_cache[block_index] = tensor[:, -1, :].detach().float().cpu()

        return hook

    for block_index in selected_blocks:
        hooks.append(layers[block_index].register_forward_hook(make_hook(block_index)))
    return hooks


def _format_residual_captures(
    residual_cache: dict[int, Any],
    selected_blocks: list[int],
    capture_id: str | None,
    token_index: int,
) -> dict[str, dict[str, Any]]:
    captures = {}
    for block_index in selected_blocks:
        tensor = residual_cache.get(block_index)
        if tensor is None:
            continue
        vector = tensor.reshape(-1)
        if capture_id:
            _CAPTURE_TENSORS.setdefault(capture_id, {}).setdefault(token_index, {})[block_index] = vector.clone()
        captures[str(block_index)] = {
            "mean": round(float(vector.mean().item()), 6),
            "std_dev": round(float(vector.std(unbiased=False).item()), 6),
            "l2_norm": round(float(vector.norm(p=2).item()), 6),
            "shape": list(tensor.shape),
        }
    return captures


def _format_topk(tokenizer, top_indices, top_probabilities) -> list[dict[str, Any]]:
    values = []
    for token_id, probability in zip(top_indices.detach().cpu().tolist(), top_probabilities.detach().cpu().tolist()):
        values.append(
            {
                "token_id": int(token_id),
                "token": tokenizer.decode([int(token_id)], skip_special_tokens=True),
                "probability": round(float(probability), 8),
            }
        )
    return values


def _prompt_token_rows(tokenizer, token_ids: list[int], selected_blocks: list[int]) -> list[dict[str, Any]]:
    rows = []
    for index, token_id in enumerate(token_ids):
        rows.append(
            {
                "index": index,
                "token_id": token_id,
                "text": tokenizer.decode([token_id], skip_special_tokens=True),
                "source": "prompt",
                "top_k": [],
                "captures": {},
            }
        )
    return rows


def _json_line(payload: dict[str, Any]) -> str:
    return json.dumps(payload) + "\n"
