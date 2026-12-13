{
  lib,
  runCommand,
  rustPlatform,
  src,
  irohLaboratorySrc,
  qlogHexaneSrc,
}:

let
  patchedSrc = runCommand "pigeons-lab-src" { } ''
    cp -r --no-preserve=mode ${src} "$out"
    cp -r --no-preserve=mode ${qlogHexaneSrc} "$out/qlog-hexane"
    cp -r --no-preserve=mode ${irohLaboratorySrc} "$out/iroh-laboratory"
    chmod -R u+w "$out"
    cd "$out"
    patch -p1 < ${../pigeons/qlog-hook.patch}
    cp ${../pigeons/build.rs} build.rs
    cp ${../pigeons/qlog_capture.rs} src/qlog_capture.rs
    patch -p1 < ${./disable-telemetry.patch}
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
  pname = "pigeons-lab";
  version = "0.2.6-lab";

  src = patchedSrc;

  cargoHash = "sha256-NTDBCZqWoWblBbzvQD7yCaxfEana+ZsGanbf6BHggQA=";

  PIGEONS_BUILD_COMMIT = src.rev or "unknown";
  PIGEONS_BUILD_FLAVOR = "pigeons-lab";
  PIGEONS_IROH_COMMIT = irohLaboratorySrc.rev or "unknown";
  PIGEONS_NOQ_COMMIT = irohLaboratorySrc.rev or "unknown";

  # In the Nix sandbox HOME=/homeless-shelter disagrees with nixbld's /etc/passwd home (/build).
  checkFlags = [
    "--skip=config::tests::config_path_for_user_lands_in_that_users_home"
  ];

  postInstall = ''
    mv "$out/bin/pigeons" "$out/bin/pigeons-lab"
  '';

  meta = {
    description = "carrier pigeons for your SSH connections — built against iroh-laboratory";
    homepage = "https://github.com/n0-computer/pigeons";
    license = with lib.licenses; [
      mit
      asl20
    ];
    mainProgram = "pigeons-lab";
    platforms = lib.platforms.linux;
  };
}
