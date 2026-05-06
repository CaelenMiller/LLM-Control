# Model Page README

## Purpose

The Model page tracks the model currently being used for activation-space and control experiments. The initial target is Gemma 3 4B.

This page should act as a model metadata and inspection page. It should not contain experiment-running logic directly.

## Initial scope

The first implementation should show a single configured model:

- model ID;
- display name;
- checkpoint name/path;
- provider/source;
- exact parameter count, once implemented;
- estimated memory needed to run;
- number of transformer blocks;
- hidden size and other architecture metadata, once implemented;
- current load status;
- rough activation scale/statistics, once implemented.

For now, most values may be placeholders. Codex should later replace placeholders with values read from actual model config or measured by backend inspection commands.

## Backend/API expectations

Initial endpoint:

```text
GET /api/models
```

Eventually useful additional endpoints:

```text
GET /api/models/{model_id}
POST /api/models/{model_id}/inspect
POST /api/models/{model_id}/estimate-memory
```

However, the skeleton currently only needs the list endpoint.

## Model inspection behavior

When implemented, the model inspection logic should be backend/service-layer functionality, not frontend code.

Desired service behavior:

1. Load or inspect the model configuration.
2. Report exact or config-derived architecture metadata.
3. Estimate weight memory by precision.
4. Estimate activation/KV-cache memory under a small set of common context lengths.
5. Optionally run a small calibration batch to estimate activation norms/scales.

## Frontend and command parity requirement

Every model-inspection operation available through the frontend should also be available from the CLI.

Example frontend action:

```text
POST /api/models/gemma-3-4b/inspect
```

Equivalent command:

```bash
python -m cli.main model-info --model-id gemma-3-4b
```

For future expensive operations, the CLI form must be usable inside a SLURM script on the BYU supercomputer. That means it should be possible to run model inspection without starting the web server.

The frontend should submit requests to the backend. The backend should call shared service-layer code. The CLI should call the same service-layer code.

## BYU supercomputer / SLURM requirement

The implementation should assume that model inspection and later model execution may happen through SLURM. Avoid designing model logic that requires a browser session.

Example intended future pattern:

```bash
sbatch slurm/inspect_model.sbatch
```

where the SLURM script runs something like:

```bash
python -m cli.main model-info --model-id gemma-3-4b --inspect-live
```

## Out of scope for this skeleton

Do not include Activation Probing, controllers, visualizers, or experiment runners in this page README yet. Those will be added later.
