#!/usr/bin/env bash
set -eu
exec python scripts/make_space.py "${1:?provide the full seed 42 run}" "${2:-space_out}"
