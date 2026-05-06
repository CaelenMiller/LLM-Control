# Dashboard Page README

## Purpose

The Dashboard is the top-level status page for the Gemma Control Lab project. In the initial version, it should remain simple and focus only on high-level visibility into configured models, datasets, and backend/CLI readiness.

This page should not directly run model code, train probes, capture activations, or launch experiments. It should display status information provided by the backend.

## Initial scope

The Dashboard should show:

- selected/default model;
- number of configured models;
- number of configured datasets;
- whether the backend is reachable;
- whether CLI commands are available;
- placeholder job status, even if no real job system exists yet;
- links to the Model page and Dataset page.

## Backend/API expectations

The page should retrieve data from backend endpoints, not from hard-coded frontend values.

Initial endpoint:

```text
GET /api/status
```

Expected information:

```yaml
project_name: Gemma Control Lab
current_model: gemma-3-4b
status: Skeleton only / Ready / Error
cards:
  - label: Models
    value: 1 configured
    detail: Gemma 3 4B placeholder
  - label: Datasets
    value: 2 configured
    detail: Toy datasets
```

## Frontend and command parity requirement

All operational information shown on the Dashboard should come from backend/service-layer functions that are also callable from the command line.

For example, if the frontend uses:

```text
GET /api/status
```

there should be an equivalent command such as:

```bash
python -m cli.main status
```

The command-line path is required because the same project should eventually run locally, through the frontend, or as a SLURM script on the BYU supercomputer.

Do not implement logic only in the browser.
Do not implement logic only in a route handler if it will also be needed by CLI jobs.
Prefer a shared service function called by both the FastAPI route and the Typer CLI command.

## Later implementation notes

The Dashboard may eventually include status for:

- model loadability;
- local CPU/GPU availability;
- activation cache existence;
- dataset tokenization status;
- active or recent jobs;
- latest run artifacts;
- warnings about missing configs or inaccessible model weights.

Those are intentionally out of scope for the current skeleton.
