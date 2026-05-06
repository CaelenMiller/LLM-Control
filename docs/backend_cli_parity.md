# Backend / CLI / SLURM Parity

The project should be designed so that serious functionality is implemented once and exposed through multiple interfaces.

## Required pattern

```text
shared service function
  ├── FastAPI route
  └── Typer CLI command
        └── local shell script or SLURM script
```

## Why

The frontend is for convenient inspection and visualization. Actual work may need to run:

- locally from the command line;
- through the webapp backend;
- as a SLURM batch job on the BYU supercomputer.

Therefore, the frontend must not be the only way to run any important operation.

## Example

A model inspection operation should be structured like this:

```text
app/backend/services/model_service.py
  inspect_model(model_id)

app/backend/routes/model_routes.py
  POST /api/models/{model_id}/inspect -> inspect_model(model_id)

cli/main.py
  python -m cli.main inspect-model --model-id gemma-3-4b -> inspect_model(model_id)

slurm/inspect_model.sbatch
  python -m cli.main inspect-model --model-id gemma-3-4b
```

The current skeleton has only stubs. Future implementation should follow this pattern.
