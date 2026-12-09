#!/usr/bin/env bash
set -euo pipefail

# Use the booted NixOS kernel and a small initramfs. All Btrfs writes stay in
# the guest's RAM disk. The host needs neither a loop device nor sudo.
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT

qemu=${FLOCK_BTRFS_QEMU:-}
if [[ -z $qemu ]]; then
    qemu=$(command -v qemu-system-x86_64 || true)
fi
if [[ -z $qemu ]]; then
    nix build --out-link "$work/qemu" nixpkgs#qemu_test
    qemu="$work/qemu/bin/qemu-system-x86_64"
fi
busybox=${FLOCK_BTRFS_BUSYBOX:-}
if [[ -z $busybox ]]; then
    nix build --out-link "$work/busybox" nixpkgs#pkgsStatic.busybox
    busybox="$work/busybox/bin/busybox"
fi

cargo test --manifest-path "$repo/custom/btrfs-space-index/Cargo.toml" \
    --locked --lib --no-run --message-format=json > "$work/cargo.json"
test_binary=$(jq -er '
    select(.reason == "compiler-artifact" and .profile.test and (.target.kind | index("lib")))
    | .executable
' "$work/cargo.json")

root="$work/root"
mkdir -p "$root"/{bin,dev,proc,sys,testfs,modules}
install -m755 "$busybox" "$root/bin/busybox"

stage_binary() {
    local name=$1 binary library
    binary=$(realpath -- "$2")
    install -D -m755 "$binary" "$root$binary"
    ln -s -- "$binary" "$root/bin/$name"
    ldd "$binary" | awk '$2 == "=>" && $3 ~ /^\// { print $3 } $1 ~ /^\// { print $1 }' |
        while IFS= read -r library; do
            install -D -m755 "$library" "$root$library"
        done
}
stage_binary btrfs "$(command -v btrfs)"
stage_binary mkfs.btrfs "$(command -v mkfs.btrfs)"
stage_binary cp "$(command -v cp)"
stage_binary reference-model-tests "$test_binary"

kernel=/run/booted-system/kernel
modules=/run/booted-system/kernel-modules
for module in brd crc32c btrfs; do
    modprobe --show-depends -d "$modules" -S "$(uname -r)" "$module" |
        awk '$1 == "insmod" { print $2 }' > "$work/$module.modules"
    while IFS= read -r lib; do
        filename=${lib##*/}
        case "$filename" in
            *.ko.xz) filename=${filename%.xz}; xz -dc -- "$lib" > "$root/modules/$filename" ;;
            *.ko.zst) filename=${filename%.zst}; zstd -dc -- "$lib" > "$root/modules/$filename" ;;
            *.ko) cp -- "$lib" "$root/modules/$filename" ;;
            *) printf 'Unsupported kernel module format: %s\n' "$lib" >&2; exit 1 ;;
        esac
        printf '%s\n' "$filename" >> "$root/modules/$module.order"
    done < "$work/$module.modules"
done
cases=${PROPTEST_CASES:-24}
seed=${PROPTEST_RNG_SEED:-$(od -An -N8 -tu8 /dev/urandom | tr -d '[:space:]')}
printf '%s\n%s\n' "$cases" "$seed" > "$root/test-config"
printf 'Running %s real Btrfs histories with PROPTEST_RNG_SEED=%s\n' "$cases" "$seed"

cat > "$root/init" <<'GUEST'
#!/bin/busybox sh
set -eu
export PATH=/bin
finish() {
    result=$?
    if [ "$result" -ne 0 ]; then
        busybox dmesg | busybox tail -n 35
    fi
    printf '\nFLOCK_BTRFS_TEST_EXIT=%s\n' "$result"
    busybox poweroff -f
}
trap finish EXIT
busybox mount -t devtmpfs devtmpfs /dev
busybox mount -t proc proc /proc
busybox mount -t sysfs sysfs /sys
for order in brd crc32c btrfs; do
    if [ -f "/modules/$order.order" ]; then
        while IFS= read -r module; do
            case "$module" in
                brd.ko) busybox insmod "/modules/$module" rd_nr=1 rd_size=524288 ;;
                *) busybox insmod "/modules/$module" ;;
            esac
        done < "/modules/$order.order"
    fi
done
mkfs.btrfs -q -s 4096 -d single -m single /dev/ram0
busybox mount -t btrfs -o max_inline=0,compress=no,nodiscard /dev/ram0 /testfs
{
    IFS= read -r PROPTEST_CASES
    IFS= read -r seed
} < /test-config
export PROPTEST_CASES PROPTEST_RNG_SEED="$seed" FLOCK_BTRFS_TEST_MOUNT=/testfs
reference-model-tests --ignored --nocapture reference_model_matches_real_btrfs
GUEST
chmod +x "$root/init"
(cd "$root" && find . -print0 | cpio --null -o -H newc --quiet | gzip -1) > "$work/initramfs.gz"

accelerator=tcg
if [[ -r /dev/kvm && -w /dev/kvm ]]; then
    accelerator=kvm:tcg
fi
timeout 300 "$qemu" -machine "accel=$accelerator" -m 2G -smp 2 \
    -nodefaults -display none -serial stdio -monitor none -nic none -no-reboot \
    -kernel "$kernel" -initrd "$work/initramfs.gz" \
    -append 'console=ttyS0 quiet loglevel=2 ramdisk_size=524288 rdinit=/init panic=1' |
    tee "$work/guest.log"
rg -q '^FLOCK_BTRFS_TEST_EXIT=0[[:space:]]*$' "$work/guest.log"
