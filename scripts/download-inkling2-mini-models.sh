#!/usr/bin/env bash
set -euo pipefail

model_root="${INKLING2_MODEL_ROOT:-$HOME/.local/share/models/huggingface}"

repo="unsloth/Inkling-2-Mini-GGUF"
revision="8078d149286eec7193795413b9e0643da6d11fa1"
target_dir="$model_root/$repo/$revision"

files=(
  "Inkling-2-Mini-UD-Q4_K_XL.gguf"
  "mmproj-BF16.gguf"
  "dspark-Inkling-2-Mini-Q8_0.gguf"
)
sha256s=(
  "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3"
  "2c165c78790e78a3f45a2d1e9e931083e52ee69d45ff2a0dc9c281fdf1a666e7"
  "3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0"
)

work_dir="$(mktemp -d)"
trap 'rm -rf "$work_dir"' EXIT
aria_input="$work_dir/aria2.input"

if [[ -f "$target_dir/.verified" ]] \
  && [[ "$(<"$target_dir/.verified")" == "$repo@$revision" ]]; then
  missing=false
  for file in "${files[@]}"; do
    if [[ ! -f "$target_dir/$file" ]]; then
      missing=true
      break
    fi
  done
  if [[ "$missing" == false ]]; then
    printf 'Already downloaded and verified: %s\n' "$target_dir"
    exit 0
  fi
fi

mkdir -p "$target_dir"
rm -f "$target_dir/.verified"
printf '%s@%s\n' "$repo" "$revision" > "$target_dir/.source-revision"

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
