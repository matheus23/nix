{
  lib,
  rustPlatform,
}:

rustPlatform.buildRustPackage {
  pname = "flock";
  version = "0.1.0";

  src = ./.;
  cargoLock.lockFile = ./Cargo.lock;

  postInstall = ''
    mkdir -p "$out/share/gnome-shell/extensions"
    cp -r gnome-extension/flock-clipboard@philipp \
      "$out/share/gnome-shell/extensions/flock-clipboard@philipp"
  '';

  meta = {
    description = "Peer-to-peer clipboard & Nix binary cache sync over iroh";
    mainProgram = "flock";
    license = lib.licenses.mit;
    platforms = lib.platforms.linux;
  };
}
