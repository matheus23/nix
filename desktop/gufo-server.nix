{
  inputs,
  lib,
  pkgs,
  ...
}:

let
  system = pkgs.stdenv.hostPlatform.system;
  gufoFlake = inputs.gufo;
  rocm10Gfx1151 =
    (import gufoFlake.inputs.nixpkgs-rocm10 { inherit system; }).rocmPackages_10.gfx1151;

  strixMxKernels = pkgs.callPackage ../custom/strix-mx-kernels/package.nix {
    rocmPackages = rocm10Gfx1151;
  };
  llamaCppHip = pkgs.callPackage ../custom/gufochonk/llama-cpp-hip.nix {
    rocmPackages = rocm10Gfx1151;
    inherit strixMxKernels;
  };
  gufochonk = pkgs.callPackage ../custom/gufochonk { };

  # Build Gufo for Strix Halo (gfx1151) with:
  # - decoded-image budget raised to 256 MiB for agent screenshot turns
  # - self-terminating Tekken v15 tool syntax (gufo#2141)
  # - boomskats/gufochonk extension (patched for upstream nemochonk GGUFs)
  gufo =
    (gufoFlake.packages.${system}.default.override {
      gpuTargets = [ "gfx1151" ];
      rocmPackages = rocm10Gfx1151;
      extensions = [ gufochonk ];
    }).overrideAttrs
      (
        _final: prev:
        let
          wrappedPostFixup =
            builtins.replaceStrings
              [ ''wrapProgram "$out/bin/gufo" \'' ]
              [
                ''
                  wrapProgram "$out/bin/gufo" \
                    --prefix LD_LIBRARY_PATH : "${llamaCppHip}/lib:${strixMxKernels}/lib" \''
              ]
              prev.postFixup;
        in
        assert lib.assertMsg (
          wrappedPostFixup != prev.postFixup
        ) "desktop/gufo-server.nix: failed to inject llamaCppHip/lib into gufo wrapper";
        {
          patches = (prev.patches or [ ]) ++ [
            ./gufo-image-limit.patch
            ../custom/gufochonk/gufo-tool-syntax.patch
          ];
          buildInputs = (prev.buildInputs or [ ]) ++ [
            llamaCppHip
            pkgs.nlohmann_json
          ];
          cmakeFlags = (prev.cmakeFlags or [ ]) ++ [
            "-DNEMOCHONK_LLAMA_DIR=${llamaCppHip.src}"
            "-DNEMOCHONK_GGML_LIB_DIR=${llamaCppHip}/lib"
          ];
          postFixup = wrappedPostFixup;
        }
      );

  inklingModelDir = "/home/philipp/.local/share/models/huggingface/unsloth/Inkling-2-Mini-GGUF/8078d149286eec7193795413b9e0643da6d11fa1";
  inklingModelPath = "${inklingModelDir}/Inkling-2-Mini-UD-Q4_K_XL.gguf";
  inklingMmprojPath = "${inklingModelDir}/mmproj-BF16.gguf";
  inklingDsparkPath = "${inklingModelDir}/dspark-Inkling-2-Mini-Q8_0.gguf";

  mistralModelDir = "/home/philipp/.local/share/models/huggingface/loom-fun/NemoChonk-Nano-95B-A7B-Preview-GGUF/64d2042e3ac9b91ec9b0db412442d1ec0706d785";
  mistralModelPath = "${mistralModelDir}/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf";
  mistralMtpPath = "${mistralModelDir}/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf";
  mistralMmprojPath = "${mistralModelDir}/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf";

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

  # gufochonk supports sessions = 1, context <= 1048576 (patched), and RAM prefix cache only (no cacheDisk).
  gufoMistralNanoServe = gufoFlake.lib.${system}.mkGufoServe {
    inherit gufo;
    host = "127.0.0.1";
    port = 8422;
    sessions = 1;
    context = 1048576;
    model = mistralModelPath;
    servedModelName = "mistral-5-nano";
    speculative = "mtp";
    mtpModel = mistralMtpPath;
    think = "on";
    reasoningEffort = "high";
    preserveThinking = "on";
    maxRequestBytes = 512 * 1024 * 1024;
    extraArgs = [
      "--mmproj"
      mistralMmprojPath
      "--log-progress"
    ];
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
    downloadInklingModels
  ];

  # Started manually; uses port 8423 (same as llama-server).
  # Conflicts with Mistral 5 Nano services so switching models frees GPU memory cleanly.
  systemd.services.gufo-inkling-server = {
    description = "Gufo Strix Halo inference server (Inkling 2 Mini)";
    after = [ "network.target" ];
    conflicts = [
      "llama-server.service"
      "gufo-mistral-nano-server.service"
      "llama-mistral-nano-server.service"
    ];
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
      SupplementaryGroups = [
        "render"
        "video"
      ];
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

  # Started manually; uses port 8422 (same as llama-mistral-nano-server).
  # ROCm 10.1 HIP + fused MXFP4/Q8_0 + MTP-3 + Pixtral vision via boomskats/gufochonk.
  # Conflicts with Inkling services and llama-mistral-nano-server; can run alongside llama-nanbeige-server (8424).
  systemd.services.gufo-mistral-nano-server = {
    description = "Gufo Strix Halo inference server (Mistral 5 Nano / gufochonk + MTP-3 + Vision)";
    after = [ "network.target" ];
    wantedBy = [ ];
    conflicts = [
      "gufo-inkling-server.service"
      "llama-server.service"
      "llama-mistral-nano-server.service"
    ];
    unitConfig.ConditionPathExists = [
      "${mistralModelDir}/.verified"
      mistralModelPath
      mistralMtpPath
      mistralMmprojPath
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
        "GPU_MAX_HW_QUEUES=2"
        # Avoid ROCm 10.1 HIP-graph slowdown (~5x) once sparse FA compaction activates at >= 16K ctx.
        "GGML_CUDA_DISABLE_GRAPHS=1"
        # Enable hipBLASLt WMMA for prefill dense GEMMs (e.g. F16 MoE routers) on gfx1151.
        "ROCBLAS_USE_HIPBLASLT=1"
        # Use strix-mx-kernels preshuffled W8A16 Q8_0 GEMM/GEMV + 7-op dense FFN fusion directly
        # instead of the 6.59 GB FP16 dense weight shadow (faster prefill & decode, -6.59 GB RAM).
        "NANO_PREFILL_F16=0"
        "STRIX_MX_Q8=1"
      ];
      ExecStart = gufoMistralNanoServe;
      Restart = "on-failure";
      RestartSec = 30;
      TimeoutStartSec = 1800;
      TimeoutStopSec = 120;
      LimitMEMLOCK = "infinity";
      LimitNOFILE = 1048576;
    };
  };
}
