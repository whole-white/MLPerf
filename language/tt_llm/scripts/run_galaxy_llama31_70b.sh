#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

echo "run_galaxy_llama31_70b.sh is kept for compatibility; running Llama-3.3-70B instead."
exec ./run_galaxy_llama33_70b.sh "$@"