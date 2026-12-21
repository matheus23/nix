{
  lib,
  runCommand,
  rustPlatform,
  src,
  irohLaboratorySrc,
  qlogHexaneSrc,
}:

let
  patchedSrc = runCommand "dumbpipe-lab-src" { } ''
    cp -r --no-preserve=mode ${src} "$out"
    cp -r --no-preserve=mode ${qlogHexaneSrc} "$out/qlog-hexane"
    cp -r --no-preserve=mode ${irohLaboratorySrc} "$out/iroh-laboratory"
    chmod -R u+w "$out"
    cd "$out"
    patch -p1 < ${./qlog-hook.patch}
    cp ${./build.rs} build.rs
    cp ${./qlog_capture.rs} src/qlog_capture.rs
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
    cp ${./Cargo.lock} Cargo.lock
  '';
in
rustPlatform.buildRustPackage {
  pname = "dumbpipe";
  version = "0.40.3-lab";

  src = patchedSrc;

  cargoHash = "sha256-NwNLmGcl7bNdMFbH4p0olyNwenyNyWe/HPUTTseb8FA=";

  DUMBPIPE_BUILD_COMMIT = src.rev or "unknown";
  DUMBPIPE_BUILD_FLAVOR = "dumbpipe-lab";
  DUMBPIPE_IROH_COMMIT = irohLaboratorySrc.rev or "unknown";
  DUMBPIPE_NOQ_COMMIT = irohLaboratorySrc.rev or "unknown";

  # dumbpipe has no unit tests; tests/cli.rs spawns live iroh endpoints (no network
  # in Nix sandbox) and hits a Cargo LTO rlib collision under `cargo test --profile release`.
  doCheck = false;

  meta = {
    description = "Unix pipes between devices — built against iroh-laboratory with qlog-hexane capture";
    homepage = "https://github.com/n0-computer/dumbpipe";
    license = with lib.licenses; [
      mit
      asl20
    ];
    mainProgram = "dumbpipe";
    platforms = lib.platforms.linux;
  };
}
