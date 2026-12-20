#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
interpreter=python3
if [ -x .venv/bin/python ]; then
    interpreter=.venv/bin/python
fi
# Ako Homebrew nema OpenMP, XGBoost može da koristi postojeći macOS runtime.
if [ "$(uname -s)" = Darwin ] && [ -f /opt/anaconda3/lib/libomp.dylib ]; then
    export DYLD_FALLBACK_LIBRARY_PATH="${DYLD_FALLBACK_LIBRARY_PATH:+$DYLD_FALLBACK_LIBRARY_PATH:}/opt/anaconda3/lib"
fi
exec "$interpreter" -m istrazivanje "$@"
