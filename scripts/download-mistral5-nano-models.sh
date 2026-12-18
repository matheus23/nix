#!/usr/bin/env bash
set -euo pipefail

model_root="${MISTRAL5_NANO_MODEL_ROOT:-$HOME/.local/share/models/huggingface}"

work_dir="$(mktemp -d)"
trap 'rm -rf "$work_dir"' EXIT

# Downloads and verifies files of one Hugging Face repo at a pinned revision into
# $model_root/<repo>/<revision>, then marks that directory with .verified.
# Usage: fetch_repo REPO REVISION FILE SHA256 [FILE SHA256 ...]
fetch_repo() {
  local repo="$1" revision="$2"
  shift 2
  local target_dir="$model_root/$repo/$revision"
  local aria_input="$work_dir/aria2-${repo//\//_}.input"
  local files=() sha256s=()
  while (($#)); do
    files+=("$1")
    sha256s+=("$2")
    shift 2
  done

  if [[ -f "$target_dir/.verified" ]] \
    && [[ "$(<"$target_dir/.verified")" == "$repo@$revision" ]]; then
    local missing=false file
    for file in "${files[@]}"; do
      if [[ ! -f "$target_dir/$file" ]]; then
        missing=true
        break
      fi
    done
    if [[ "$missing" == false ]]; then
      printf 'Already downloaded and verified: %s\n' "$target_dir"
      return 0
    fi
  fi

  mkdir -p "$target_dir"
  rm -f "$target_dir/.verified"
  printf '%s@%s\n' "$repo" "$revision" > "$target_dir/.source-revision"

  local i file sha256 output_dir output_file
  for i in "${!files[@]}"; do
    file="${files[$i]}"
    sha256="${sha256s[$i]}"
    output_dir="$target_dir/$(dirname "$file")"
    output_file="$(basename "$file")"
    mkdir -p "$output_dir"
    if [[ -f "$output_dir/$output_file" ]] \
      && printf '%s  %s\n' "$sha256" "$output_dir/$output_file" | sha256sum --check --status; then
      printf 'Already downloaded: %s\n' "$output_dir/$output_file"
      continue
    fi
    if [[ -f "$output_dir/$output_file" && ! -f "$output_dir/$output_file.aria2" ]]; then
      printf 'Checksum mismatch for completed file: %s\n' "$output_dir/$output_file" >&2
      printf 'Remove or move it before retrying.\n' >&2
      exit 1
    fi
    printf 'https://huggingface.co/%s/resolve/%s/%s?download=true\n  dir=%s\n  out=%s\n  checksum=sha-256=%s\n' \
      "$repo" "$revision" "$file" "$output_dir" "$output_file" "$sha256" >> "$aria_input"
  done

  if [[ -s "$aria_input" ]]; then
    aria2c \
      --input-file="$aria_input" \
      --continue=true \
      --max-concurrent-downloads=3 \
      --max-connection-per-server=16 \
      --split=16 \
      --min-split-size=16M \
      --file-allocation=none \
      --auto-file-renaming=false \
      --allow-overwrite=false \
      --retry-wait=5 \
      --max-tries=0
  fi

  for i in "${!files[@]}"; do
    printf '%s  %s\n' "${sha256s[$i]}" "$target_dir/${files[$i]}"
  done | sha256sum --check

  printf '%s@%s\n' "$repo" "$revision" > "$target_dir/.verified"
  printf 'Ready and verified: %s\n' "$target_dir"
}

fetch_repo "loom-fun/NemoChonk-Nano-95B-A7B-Preview-GGUF" "64d2042e3ac9b91ec9b0db412442d1ec0706d785" \
  "NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf" "c2e3f4f09b1634889b9a13babe8a820d06a8652245a43c78caf6d6341b319823" \
  "mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf" "37e925ac6f8c4a947f7cf248ee3de1f600ec0256c48a00f827a68e19c424d8e2" \
  "mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf" "adfacf725308ccf304e1d2e82db5a07185f751d0490051a5f80865f6125adc58"
