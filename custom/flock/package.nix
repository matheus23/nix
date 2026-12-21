{
  lib,
  runCommand,
  rustPlatform,
  irohLaboratorySrc,
  qlogHexaneSrc,
}:

let
  baseSrc = lib.fileset.toSource {
    root = ./.;
    fileset = lib.fileset.unions [
      ./Cargo.toml
      ./Cargo.lock
      ./build.rs
      ./src
      ./gnome-extension
    ];
  };

  patchedSrc = runCommand "flock-lab-src" { } ''
    cp -r --no-preserve=mode ${baseSrc} "$out"
    cp -r --no-preserve=mode ${qlogHexaneSrc} "$out/qlog-hexane"
    cp -r --no-preserve=mode ${irohLaboratorySrc} "$out/iroh-laboratory"
    chmod -R u+w "$out"
    cd "$out"
    cat >> Cargo.toml <<'EOF'

    [patch.crates-io]
    iroh = { path = "iroh-laboratory/iroh/iroh" }
    iroh-base = { path = "iroh-laboratory/iroh/iroh-base" }
    iroh-dns = { path = "iroh-laboratory/iroh/iroh-dns" }
    iroh-relay = { path = "iroh-laboratory/iroh/iroh-relay" }
    noq = { path = "iroh-laboratory/noq/noq" }
    noq-proto = { path = "iroh-laboratory/noq/noq-proto" }
    noq-udp = { path = "iroh-laboratory/noq/noq-udp" }
    rustls = { path = "iroh-laboratory/rustls/rustls" }
    EOF
  '';
in
rustPlatform.buildRustPackage {
  pname = "flock";
  version = "0.2.0-lab";

  src = patchedSrc;

  cargoHash = "sha256-hfX2pONy2qM7c1gDJensXpE7TsuVZQcqjeTwFPPTZ4k=";

  FLOCK_BUILD_FLAVOR = "flock-lab";
  FLOCK_IROH_COMMIT = irohLaboratorySrc.rev or "unknown";
  FLOCK_NOQ_COMMIT = irohLaboratorySrc.rev or "unknown";

  postInstall = ''
    mkdir -p "$out/share/gnome-shell/extensions"
    cp -r gnome-extension/flock-clipboard@philipp \
      "$out/share/gnome-shell/extensions/flock-clipboard@philipp"
  '';

  meta = {
    description = "Peer-to-peer clipboard, port tunnels, telemetry & Nix binary cache sync over iroh-laboratory";
    mainProgram = "flock";
    license = lib.licenses.mit;
    platforms = lib.platforms.linux;
  };
}
