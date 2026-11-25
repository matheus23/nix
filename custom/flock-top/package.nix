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

  src = ./.;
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

  # xattr 0.2.3 (via gpui_http_client -> zed-async-tar) references libc::ENOATTR,
  # which libc >= 0.2.190 removed on Linux (where ENOATTR == ENODATA).
  preConfigure = ''
    substituteInPlace ../cargo-vendor-dir/xattr-0.2.3/src/sys/mod.rs \
      --replace-fail '::libc::ENOATTR' '::libc::ENODATA'
    sed -i 's/"files":{[^}]*}/"files":{}/' ../cargo-vendor-dir/xattr-0.2.3/.cargo-checksum.json
  '';

  postInstall = ''
    mkdir -p "$out/libexec"
    mv "$out/bin/flock-top" "$out/libexec/flock-ui"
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
StartupNotify=true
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
