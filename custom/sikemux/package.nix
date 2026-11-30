{
  lib,
  stdenv,
  fetchurl,
  autoPatchelfHook,
  makeWrapper,
  wrapGAppsHook3,
  cairo,
  gdk-pixbuf,
  glib,
  glib-networking,
  gst_all_1,
  gtk3,
  libgbm,
  libglvnd,
  libsoup_3,
  libx11,
  libxcb,
  libxkbcommon,
  openssl,
  vulkan-loader,
  wayland,
  webkitgtk_4_1,
  zlib,
}:

let
  runtimeLibs = [
    vulkan-loader
    wayland
    libgbm
    libglvnd
    libxkbcommon
    libxcb
    libx11
    openssl
  ];
in
stdenv.mkDerivation rec {
  pname = "sikemux";
  version = "0.6.3";

  src = fetchurl {
    url = "https://github.com/nodelike/sikemux/releases/download/v${version}/Sikemux_${version}_amd64.tar.gz";
    hash = "sha256-g8D/r1lrS5YHMgGl9/RvHHS+O8GJREmtpB/a1gt2iSQ=";
  };

  sourceRoot = ".";

  nativeBuildInputs = [
    autoPatchelfHook
    makeWrapper
    wrapGAppsHook3
  ];

  buildInputs = [
    cairo
    gdk-pixbuf
    glib
    glib-networking
    gst_all_1.gstreamer
    gst_all_1.gst-plugins-base
    gst_all_1.gst-plugins-good
    gst_all_1.gst-plugins-bad
    gtk3
    libsoup_3
    libx11
    libxcb
    libxkbcommon
    stdenv.cc.cc.lib
    webkitgtk_4_1
    zlib
  ];

  dontWrapGApps = true;

  installPhase = ''
    runHook preInstall

    mkdir -p "$out/bin" "$out/lib/sikemux" "$out/share"
    cp -a usr/lib/sikemux/. "$out/lib/sikemux/"
    cp -a usr/share/. "$out/share/"
    install -Dm644 LICENSE "$out/share/licenses/sikemux/LICENSE"

    substituteInPlace "$out/share/applications/com.nodelike.sikemux.desktop" \
      --replace-fail "Exec=sikemux %u" "Exec=$out/bin/sikemux %u"

    ln -s ../lib/sikemux/sikemux-host "$out/bin/sikemux-host"

    runHook postInstall
  '';

  preFixup = ''
    makeWrapper "$out/lib/sikemux/sikemux" "$out/bin/sikemux" \
      "''${gappsWrapperArgs[@]}" \
      --prefix LD_LIBRARY_PATH : "${lib.makeLibraryPath runtimeLibs}"
  '';

  meta = {
    description = "Open-source multi-agent IDE and developer workspace";
    homepage = "https://sikemux.com";
    license = lib.licenses.mit;
    mainProgram = "sikemux";
    platforms = [ "x86_64-linux" ];
  };
}
