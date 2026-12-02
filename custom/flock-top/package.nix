{
  lib,
  rustPlatform,
  pkg-config,
  makeWrapper,
  fontconfig,
  freetype,
  libgbm,
  libx11,
  libxcb,
  libxkbcommon,
  openssl,
  vulkan-loader,
  wayland,
  zstd,
}:

let
  runtimeLibs = [
    vulkan-loader
    wayland
    libxkbcommon
    libgbm
    libxcb
    libx11
  ];
in
rustPlatform.buildRustPackage {
  pname = "flock-top";
  version = "0.1.0";

  src = lib.fileset.toSource {
    root = ./..;
    fileset = lib.fileset.unions [
      ./Cargo.toml
      ./Cargo.lock
      ./src
      ./assets
      ../btrfs-space-index/Cargo.toml
      ../btrfs-space-index/src
    ];
  };
  sourceRoot = "source/flock-top";
  cargoLock.lockFile = ./Cargo.lock;

  nativeBuildInputs = [
    pkg-config
    makeWrapper
  ];

  buildInputs = [
    fontconfig
    freetype
    libgbm
    libx11
    libxcb
    libxkbcommon
    openssl
    vulkan-loader
    wayland
    zstd
  ];

  postInstall = ''
    mkdir -p "$out/libexec"
    mv "$out/bin/flock-top" "$out/libexec/flock-ui"
    mv "$out/bin/flock-snap-scrub" "$out/libexec/flock-snap-scrub"
    rmdir "$out/bin"
    wrapProgram "$out/libexec/flock-ui" \
      --prefix LD_LIBRARY_PATH : ${lib.makeLibraryPath runtimeLibs}

    install -Dm644 assets/flock-top.svg \
      "$out/share/icons/hicolor/scalable/apps/flock.svg"

    mkdir -p "$out/share/applications"
    cat > "$out/share/applications/flock.desktop" <<EOF
[Desktop Entry]
Type=Application
Version=1.0
Name=Flock
GenericName=System Monitor
Comment=Multi-machine system resource monitor over flock
Exec=$out/libexec/flock-ui
Icon=$out/share/icons/hicolor/scalable/apps/flock.svg
Terminal=false
StartupNotify=false
StartupWMClass=flock
Categories=System;Monitor;
Keywords=system;monitor;gpu;memory;cpu;process;flock;iroh;
EOF
  '';

  meta = {
    description = "Flock multi-machine system monitor (GPUI)";
    license = lib.licenses.mit;
    platforms = lib.platforms.linux;
  };
}
