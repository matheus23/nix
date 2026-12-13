# Prebuilt OpenAI Codex CLI package from GitHub Releases.
# Temporary override for GPT-6.3 Astra (>= 0.177.1) while waiting for
# NixOS/nixpkgs#600896 to merge and reach nixos-unstable.
#
# Bump: update `version` and recompute `hash`:
#   nix hash convert --hash-algo sha256 --to sri "$(nix-prefetch-url --type sha256 \
#     "https://github.com/openai/codex/releases/download/rust-v<version>/codex-package-x86_64-unknown-linux-musl.tar.zst")"
{
  lib,
  stdenvNoCC,
  fetchurl,
  autoPatchelfHook,
  installShellFiles,
  versionCheckHook,
  writableTmpDirAsHomeHook,
  zstd,
}:
let
  pname = "codex";
  version = "0.177.4";
in
stdenvNoCC.mkDerivation {
  inherit pname version;

  src = fetchurl {
    url = "https://github.com/openai/codex/releases/download/rust-v${version}/codex-package-x86_64-unknown-linux-musl.tar.zst";
    hash = "sha256-2ufKR/nNKDXE5tfI+E2Pnc82M7Ti9V93KXxA13CM1ls=";
  };

  __structuredAttrs = true;
  strictDeps = true;

  nativeBuildInputs = [
    autoPatchelfHook
    installShellFiles
    zstd
  ];

  unpackPhase = ''
    runHook preUnpack
    mkdir -p source
    tar --zstd -xf "$src" -C source
    runHook postUnpack
  '';
  sourceRoot = "source";

  dontConfigure = true;
  dontBuild = true;
  dontStrip = true;

  installPhase = ''
    runHook preInstall

    mkdir -p "$out"
    cp -a bin codex-package.json codex-path codex-resources "$out/"

    installShellCompletion --cmd codex \
      --bash <("$out/bin/codex" completion bash) \
      --fish <("$out/bin/codex" completion fish) \
      --zsh <("$out/bin/codex" completion zsh)

    runHook postInstall
  '';

  doInstallCheck = true;
  nativeInstallCheckInputs = [
    versionCheckHook
    writableTmpDirAsHomeHook
  ];
  versionCheckProgramArg = "--version";

  meta = {
    description = "Lightweight coding agent that runs in your terminal";
    homepage = "https://github.com/openai/codex";
    changelog = "https://github.com/openai/codex/releases/tag/rust-v${version}";
    license = lib.licenses.asl20;
    mainProgram = "codex";
    platforms = [ "x86_64-linux" ];
    sourceProvenance = with lib.sourceTypes; [ binaryNativeCode ];
  };
}
