# Dataset Page README

## Purpose

The Dataset page tracks datasets that will later be used for activation mapping, probing, and experiments.

For the current skeleton, it should only list dataset metadata and provide a simple place to expand later.

## Initial scope

The Dataset page should show:

- dataset ID;
- display name;
- status;
- path or source;
- number of examples, once implemented;
- label type;
- intended purpose;
- whether the dataset has been validated, once implemented.

The current skeleton uses placeholder datasets only.

## Backend/API expectations

Initial endpoint:

```text
GET /api/datasets
```

Possible later endpoints:

```text
GET /api/datasets/{dataset_id}
POST /api/datasets/{dataset_id}/validate
POST /api/datasets/{dataset_id}/summarize
```

For now, only the list endpoint is needed.

## Dataset metadata

The implementation should eventually read dataset metadata from config files or a simple registry rather than hard-coded frontend data.

Possible metadata format:

```yaml
id: toy_stance_v0
display_name: Toy stance dataset
path: datasets/toy_stance_v0
label_type: continuous
label_range: [-1, 1]
text_field: prompt
label_field: stance
splits:
  train: train.jsonl
  validation: validation.jsonl
  test: test.jsonl
```

## Frontend and command parity requirement

Every dataset operation available through the frontend should also be available from the command line.

Example frontend action:

```text
GET /api/datasets
```

Equivalent command:

```bash
python -m cli.main list-datasets
```

Example future validation action:

```text
POST /api/datasets/toy_stance_v0/validate
```

Equivalent future command:

```bash
python -m cli.main validate-dataset --dataset-id toy_stance_v0
```

The command-line path is required so the same dataset logic can be run locally or through a SLURM script on the BYU supercomputer.

## BYU supercomputer / SLURM requirement

Dataset preparation and validation should not depend on the frontend. The frontend can trigger backend jobs, but the same jobs must also be runnable by command.

Future SLURM usage should look like:

```bash
python -m cli.main validate-dataset --dataset-id toy_stance_v0
```

or:

```bash
python -m cli.main summarize-dataset --dataset-id toy_stance_v0
```

inside an `.sbatch` script.

## Out of scope for this skeleton

Do not include activation capture, probing, controllers, visualizers, or experiment-running details in this README yet. The dataset page should remain a simple registry/status page for now.
