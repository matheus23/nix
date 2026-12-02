{
  lib,
  rustPlatform,
}:

rustPlatform.buildRustPackage {
  pname = "btrfs-ro-proxyd";
  version = "0.1.0";

  src = ./.;
  cargoLock.lockFile = ./Cargo.lock;

  meta = {
    description = "Minimal strictly read-only Btrfs ioctl proxy over a local Unix socket";
    mainProgram = "btrfs-ro-proxyd";
    license = lib.licenses.mit;
    platforms = lib.platforms.linux;
  };
}
