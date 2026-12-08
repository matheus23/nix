{
  inputs,
  pkgs,
  ...
}:

let
  system = pkgs.stdenv.hostPlatform.system;
  gufoFlake = inputs.gufo;
  # Raise decoded-image budget to 256 MiB for agent screenshot turns
  gufo = gufoFlake.packages.${system}.default.overrideAttrs (
    _final: prev: { patches = (prev.patches or [ ]) ++ [ ./gufo-image-limit.patch ]; }
  );
  gufoServe = gufoFlake.lib.${system}.mkGufoServe {
    inherit gufo;
    host = "127.0.0.1";
    port = 8422;
    sessions = 2;
    model = "/home/philipp/.local/share/models/huggingface/unsloth/Qwen3.8-Flash-Next-GGUF/f5d175de2cf7f720d45d6064019a81fcf056e986/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf";
    servedModelName = "qwen3.8-flash-next-q4";
    context = 262144;
    speculative = "mtp";
    mtpModel = "/home/philipp/.local/share/models/huggingface/unsloth/Qwen3.8-Flash-Next-GGUF/f5d175de2cf7f720d45d6064019a81fcf056e986/MTP/mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf";
    think = "on";
    reasoningEffort = "high";
    preserveThinking = "on";
    cacheDisk = "/var/lib/gufo/cache";
    cacheDiskBytes = 8589934592;
    cacheDiskStagingBytes = 8589934592;
    maxRequestBytes = 512 * 1024 * 1024; # base64 overhead for 256 MiB image budget
    extraArgs = [ "--log-progress" ];
  };

  inklingModelDir = "/home/philipp/.local/share/models/huggingface/unsloth/Inkling-2-Mini-GGUF/8078d149286eec7193795413b9e0643da6d11fa1";
  inklingModelPath = "${inklingModelDir}/Inkling-2-Mini-UD-Q4_K_XL.gguf";
  inklingMmprojPath = "${inklingModelDir}/mmproj-BF16.gguf";
  inklingDsparkPath = "${inklingModelDir}/dspark-Inkling-2-Mini-Q8_0.gguf";

  gufoInklingServe = gufoFlake.lib.${system}.mkGufoServe {
    inherit gufo;
    host = "127.0.0.1";
    port = 8423;
    sessions = 2;
    model = inklingModelPath;
    servedModelName = "inkling-2-mini";
    # DSpark over DFlash2: DFlash2 only sees the last 2,048 tokens and accepted far less at ~300K context
    speculative = "dspark";
    dsparkModel = inklingDsparkPath;
    think = "on";
    reasoningEffort = "high";
    preserveThinking = "on";
    cacheDisk = "/var/lib/gufo-inkling/cache";
    cacheDiskBytes = 32 * 1024 * 1024 * 1024;
    cacheDiskStagingBytes = 32 * 1024 * 1024 * 1024;
    maxRequestBytes = 512 * 1024 * 1024;
    extraArgs = [
      "--mmproj"
      inklingMmprojPath
      "--log-progress"
    ];
  };

  downloadModels = pkgs.writeShellApplication {
    name = "download-qwen38-flash-next-model";
    runtimeInputs = with pkgs; [
      aria2
      coreutils
    ];
    text = builtins.readFile ../scripts/download-qwen38-llama-models.sh;
  };

  downloadInklingModels = pkgs.writeShellApplication {
    name = "download-inkling2-mini-model";
    runtimeInputs = with pkgs; [
      aria2
      coreutils
    ];
    text = builtins.readFile ../scripts/download-inkling2-mini-models.sh;
  };
in
{
  environment.systemPackages = [
    gufo
    downloadModels
    downloadInklingModels
  ];

  # Started manually; shares the GPU with llama-server
  systemd.services.gufo-server = {
    description = "Gufo Strix Halo inference server (Qwen3.8 Flash-Next)";
    after = [ "network.target" ];
    conflicts = [ "llama-server.service" ];
    serviceConfig = {
      Type = "simple";
      User = "philipp";
      Group = "users";
      SupplementaryGroups = [ "render" "video" ];
      StateDirectory = "gufo";
      UMask = "0077";
      Environment = [
        "HOME=/home/philipp"
        "GPU_MAX_HW_QUEUES=2"
      ];
      ExecStart = gufoServe;
      Restart = "on-failure";
      RestartSec = 30;
      TimeoutStartSec = 1800;
      TimeoutStopSec = 120;
      LimitMEMLOCK = "infinity";
      LimitNOFILE = 1048576;
    };
  };

  # Started manually; uses port 8423 (same as llama-server)
  systemd.services.gufo-inkling-server = {
    description = "Gufo Strix Halo inference server (Inkling 2 Mini)";
    after = [ "network.target" ];
    conflicts = [ "llama-server.service" ];
    unitConfig.ConditionPathExists = [
      "${inklingModelDir}/.verified"
      inklingModelPath
      inklingMmprojPath
      inklingDsparkPath
    ];
    serviceConfig = {
      Type = "simple";
      User = "philipp";
      Group = "users";
      SupplementaryGroups = [ "render" "video" ];
      StateDirectory = "gufo-inkling";
      UMask = "0077";
      Environment = [
        "HOME=/home/philipp"
        "GPU_MAX_HW_QUEUES=2"
      ];
      ExecStart = gufoInklingServe;
      Restart = "on-failure";
      RestartSec = 30;
      TimeoutStartSec = 1800;
      TimeoutStopSec = 120;
      LimitMEMLOCK = "infinity";
      LimitNOFILE = 1048576;
    };
  };
}
