# Gemma Control Lab Skeleton

A minimal webapp/backend skeleton for early Gemma 3 4B activation-control experiments.

This version intentionally includes only:

- Dashboard
- Model page
- Dataset page

The frontend is only a convenient visualization and navigation layer. Actual model loading, dataset processing, activation capture, training, and experiments should be implemented in backend services that are callable from both:

1. the frontend, through HTTP endpoints; and
2. command-line workflows, including SLURM scripts on the BYU supercomputer.

The goal is to avoid creating separate logic paths for local interactive use and HPC batch execution.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
uvicorn app.backend.main:app --reload
```

Then open:

```text
http://127.0.0.1:8000
```

## CLI quick check

```bash
python -m cli.main status
python -m cli.main model-info --model-id gemma-3-4b
python -m cli.main list-datasets
```

These commands are placeholders for now. They should eventually call the same backend/service-layer functions used by the frontend.

## Project layout

```text
gemma-control-lab/
  app/
    backend/              FastAPI app, routes, service layer
    frontend/             Jinja templates and static files
  cli/                    Command-line entry points for local/HPC use
  configs/                YAML configs for models, datasets, and jobs
  docs/pages/             Page-specific implementation READMEs
  scripts/                Local helper scripts
  slurm/                  BYU supercomputer SLURM script templates
  data/                   Local data placeholder, usually gitignored later
  models/                 Local model metadata/cache placeholder
  datasets/               Dataset metadata/cache placeholder
  runs/                   Run outputs and artifacts placeholder
```

## Implementation principle

Every serious operation should be implemented once in backend/service code, then exposed through both:

- a FastAPI endpoint for the frontend; and
- a CLI command for local scripts or SLURM jobs.

Do not implement model/dataset logic directly inside page templates or browser JavaScript.

## Current status

This skeleton is deliberately non-functional beyond navigation and static dummy data. The READMEs in `docs/pages/` are intended to guide Codex or another coding assistant when implementing each page.
