{
  lib,
  rustPlatform,
  src,
}:

rustPlatform.buildRustPackage {
  pname = "qlog-hexane";
  version = "0.1.0";

  inherit src;

  cargoHash = "sha256-DKINAn6OekOVmkIvgwzCOygYe3rUVphYWJXAIJhiORY=";

  meta = {
    description = "Lossless qlog JSON-SEQ transcoder into zstd-compressed hexane columnar chunks in SQLite";
    homepage = "https://github.com/matheus23/qlog-hexane";
    license = with lib.licenses; [
      mit
      asl20
    ];
    mainProgram = "qlog-hexane";
    platforms = lib.platforms.linux;
  };
}
