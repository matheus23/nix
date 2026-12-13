{
  lib,
  runCommand,
  rustPlatform,
  src,
  qlogHexaneSrc,
}:

let
  patchedSrc = runCommand "pigeons-qlog-src" { } ''
    cp -r --no-preserve=mode ${src} "$out"
    cp -r --no-preserve=mode ${qlogHexaneSrc} "$out/qlog-hexane"
    chmod -R u+w "$out"
    cd "$out"
    patch -p1 < ${./qlog-hook.patch}
    cp ${./build.rs} build.rs
    cp ${./qlog_capture.rs} src/qlog_capture.rs
    cp ${./Cargo.lock} Cargo.lock
  '';
in
rustPlatform.buildRustPackage {
  pname = "pigeons";
  version = "0.2.6";

  src = patchedSrc;

  cargoHash = "sha256-g913IJdviNc4ZqgoWluwZ88frq4QQf9ODbwLyS+yqFo=";

  PIGEONS_BUILD_COMMIT = src.rev or "unknown";
  PIGEONS_BUILD_FLAVOR = "pigeons";

  # In the Nix sandbox HOME=/homeless-shelter disagrees with nixbld's /etc/passwd home (/build).
  checkFlags = [
    "--skip=config::tests::config_path_for_user_lands_in_that_users_home"
  ];

  meta = {
    description = "carrier pigeons for your SSH connections — SSH without an IP, behind NAT/firewall";
    homepage = "https://github.com/n0-computer/pigeons";
    license = with lib.licenses; [
      mit
      asl20
    ];
    mainProgram = "pigeons";
    platforms = lib.platforms.linux;
  };
}
