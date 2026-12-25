#!/bin/sh
# Check an installed wheel from outside the checkout, where only packaged files exist.
# Usage: sh tests/smoke_wheel.sh VENV/bin/summarizer
set -eu
summarizer=$(realpath -s "$1")
expected=$(realpath "$(dirname "$0")/../summarizer.example.yaml")
workdir=$(mktemp -d)
trap 'rm -rf "$workdir"' EXIT
cd "$workdir"
unset PYTHONPATH

# Guard against an editable install, which would read the checkout instead.
package=$("$(dirname "$summarizer")/python" -c 'import summarizer; print(summarizer.__path__[0])')
case $package in
  */site-packages/summarizer) ;;
  *) echo "Not an installed wheel: $package" >&2; exit 1 ;;
esac

"$summarizer" --help > /dev/null
"$summarizer" --init-config
cmp summarizer.yaml "$expected"
echo "Wheel smoke test passed: $package"
