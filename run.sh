#!/bin/sh
set -eu
cd "$(dirname "$0")"
case "$(uname -s):$(uname -m)" in
    Darwin:arm64) target=macos-arm64 ;;
    Linux:x86_64) target=linux-x64 ;;
    *) echo "Use macOS Apple Silicon or Linux x64." >&2; exit 1 ;;
esac
runtime=".offline_env/runtime-$target"
if [ ! -x "$runtime/python/bin/python3.12" ]; then
    [ -f "runtime/$target.tar.gz" ] || { echo "Missing runtime. Extract SMZ_offline.zip." >&2; exit 1; }
    mkdir -p .offline_env
    staging=$(mktemp -d ".offline_env/$target.XXXXXX")
    trap 'rm -rf "$staging"' EXIT
    tar -xzf "runtime/$target.tar.gz" -C "$staging"
    [ -x "$staging/python/bin/python3.12" ]
    if [ ! -d "$runtime" ]; then mv "$staging" "$runtime"; fi
fi
exec "$runtime/python/bin/python3.12" run_offline.py "$@"
