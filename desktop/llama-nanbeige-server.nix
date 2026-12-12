{
  lib,
  pkgs,
  ...
}:

let
  llamaCpp = pkgs.callPackage ./llama-cpp-inkling.nix { };

  modelDir = "/home/philipp/.local/share/models/huggingface/Nanbeige/Nanbeige4.3-3B-GGUF/fe50591c889c2beeb957f0bc39a9bec23783846f";
  modelPath = "${modelDir}/Nanbeige4.3-3B-Q8_0.gguf";

  draftDir = "/home/philipp/.local/share/models/huggingface/Nanbeige/Nanbeige4.3-3B-Dflash2-GGUF/45d094369a6b9a069431a3b2dd83dcb8bd4d32fc";
  draftPath = "${draftDir}/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf";

  downloadNanbeigeModels = pkgs.writeShellApplication {
    name = "download-nanbeige43-3b-model";
    runtimeInputs = with pkgs; [
      aria2
      coreutils
    ];
    text = builtins.readFile ../scripts/download-nanbeige43-3b-models.sh;
  };
in
{
  environment.systemPackages = [ downloadNanbeigeModels ];

  # Started manually; uses port 8424 so it can run alongside gufo-server (8422) / gufo-inkling-server (8423).
  systemd.services.llama-nanbeige-server = {
    description = "llama.cpp inference server (Nanbeige 4.3 3B Looped + DFlash2)";
    after = [ "network.target" ];
    wantedBy = [ ];
    unitConfig.ConditionPathExists = [
      "${modelDir}/.verified"
      modelPath
      "${draftDir}/.verified"
      draftPath
    ];
    serviceConfig = {
      Type = "simple";
      User = "philipp";
      Group = "users";
      SupplementaryGroups = [
        "render"
        "video"
      ];
      Environment = [
        "HOME=/home/philipp"
        "GGML_VK_VISIBLE_DEVICES=0"
      ];
      ExecStart = lib.escapeShellArgs [
        "${llamaCpp}/bin/llama-server"
        "--host"
        "127.0.0.1"
        "--port"
        "8424"
        "-m"
        modelPath
        "-md"
        draftPath
        "--alias"
        "nanbeige4.3-3b"
        "--spec-type"
        "draft-dflash2"
        "--spec-draft-n-max"
        "7"
        "-ngl"
        "999"
        "-ngld"
        "999"
        "-fa"
        "on"
        "-b"
        "4096"
        "-ub"
        "2048"
        "-lm"
        "none"
        "-c"
        "131072"
        "-ctk"
        "f16"
        "-ctv"
        "f16"
        "-np"
        "1"
        "--fit"
        "off"
        "--jinja"
        "--reasoning"
        "on"
        "--reasoning-format"
        "deepseek"
        "--temp"
        "1.0"
        "--top-p"
        "0.95"
        "--top-k"
        "20"
        "--metrics"
      ];
      Restart = "on-failure";
      RestartSec = 30;
      TimeoutStartSec = 600;
      TimeoutStopSec = 60;
      LimitMEMLOCK = "infinity";
      LimitNOFILE = 1048576;
    };
  };
}
