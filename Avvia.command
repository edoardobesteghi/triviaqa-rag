#!/bin/zsh
set -e

cd "${0:A:h}"
exec .venv/bin/python scripts/launch_jupyter.py
