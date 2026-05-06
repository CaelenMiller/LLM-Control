DASHBOARD_SUMMARY = {
    "project_name": "Gemma Control Lab",
    "current_model": "gemma-3-4b",
    "status": "Skeleton only",
    "notes": "Dummy navigation app. Backend and CLI integration points are placeholders.",
    "cards": [
        {"label": "Models", "value": "1 configured", "detail": "Gemma 3 4B placeholder"},
        {"label": "Datasets", "value": "2 placeholders", "detail": "Toy stance and behavior datasets"},
        {"label": "Jobs", "value": "0 active", "detail": "Job system not implemented"},
    ],
}

MODEL_REGISTRY = [
    {
        "id": "gemma-3-4b",
        "display_name": "Gemma 3 4B",
        "provider": "Google / Hugging Face",
        "status": "planned",
        "parameter_count": "TBD from loaded checkpoint",
        "estimated_memory": "TBD by precision/device",
        "num_blocks": "TBD from config",
        "activation_scale": "TBD after calibration pass",
        "notes": "Initial target model. All values should eventually be measured or read from model config, not hand-entered.",
    }
]

DATASET_REGISTRY = [
    {
        "id": "toy_stance_v0",
        "display_name": "Toy stance dataset",
        "status": "placeholder",
        "examples": "TBD",
        "labels": "continuous stance [-1, 1]",
        "purpose": "Initial activation mapping and probe sanity checks.",
    },
    {
        "id": "toy_behavior_v0",
        "display_name": "Toy behavior dataset",
        "status": "placeholder",
        "examples": "TBD",
        "labels": "categorical behavior tags",
        "purpose": "Potential later behavior/control tests.",
    },
]
