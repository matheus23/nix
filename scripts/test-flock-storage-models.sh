#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../custom/btrfs-space-index"

case "${1:-}" in
    "")
        exec cargo test --locked --lib
        ;;
    --watch)
        exec cargo watch \
            -w src -w Cargo.toml -w Cargo.lock \
            -w ../flock-top/src/storage.rs -w ../flock-top/src/storage \
            -x 'test --locked --lib'
        ;;
    *)
        printf 'Usage: %s [--watch]\n' "${0##*/}" >&2
        exit 2
        ;;
esac
