#!/bin/sh
# Non-spending preview from adjacent source checkouts. Never import a key.
set -eu
umask 077
base=$(CDPATH='' cd -- "$(dirname -- "$0")/../.." && pwd -P)
for interpreter in "${PYTHON:-python3}" python3.14 python3.13 python3.12 python3.11 "$HOME"/.local/share/uv/python/cpython-3.*/bin/python3; do
    if "$interpreter" -I -c 'import sys; sys.exit(sys.version_info < (3,11))' 2>/dev/null; then
        export PYTHONPATH="$base/aclarai/components/src:$base/aclarai-contracts/src:$base/aclarai-reasoning/src:$base/aclarai-obsidian/src"
        case $# in
            0) exec "$interpreter" -B -P -S -m aclarai.budget ;;
            2) export PYTHONPATH="$PYTHONPATH:$base/aclarai-hindsight/src"
               exec "$interpreter" -B -P -S -m aclarai.cli --profile "$1" estimate --plan "$2" ;;
            *) echo 'usage: sh components/preview.sh [PROFILE PLAN]' >&2; exit 2 ;;
        esac
    fi
done
echo 'Select a Python 3.11+ interpreter with PYTHON.' >&2
exit 1
