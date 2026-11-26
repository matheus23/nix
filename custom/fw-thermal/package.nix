{
  lib,
  rustPlatform,
}:

rustPlatform.buildRustPackage {
  pname = "fw-thermal";
  version = "0.1.0";

  src = ./.;
  cargoLock.lockFile = ./Cargo.lock;

  meta = {
    description = "Power-aware acoustic fan controller and thermal simulator for Framework Desktop";
    mainProgram = "fw-thermal";
    license = lib.licenses.mit;
    platforms = lib.platforms.linux;
  };
}
