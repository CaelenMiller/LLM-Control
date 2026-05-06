#!/usr/bin/env bash
set -euo pipefail
uvicorn app.backend.main:app --reload
