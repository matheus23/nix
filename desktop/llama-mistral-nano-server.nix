{
  lib,
  pkgs,
  ...
}:

let
  llamaCpp = pkgs.callPackage ./llama-cpp-inkling.nix { };

  modelDir = "/home/philipp/.local/share/models/huggingface/loom-fun/NemoChonk-Nano-95B-A7B-Preview-GGUF/64d2042e3ac9b91ec9b0db412442d1ec0706d785";
  modelPath = "${modelDir}/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf";
  mtpPath = "${modelDir}/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf";
  mmprojPath = "${modelDir}/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf";

  # Map standard OpenAI/Goose reasoning_effort values (none/minimal/medium/xhigh) onto
  # NemoChonk's supported set (low/high/max) so clients like Goose don't get HTTP 400.
  chatTemplate = pkgs.runCommand "mistralai-NemoChonk-compat.jinja" { } ''
    substitute "${llamaCpp.src}/models/templates/mistralai-NemoChonk.jinja" "$out" \
      --replace-fail \
        "{%- set effort = reasoning_effort | default('high', true) -%}" \
        "{%- set effort = reasoning_effort | default('high', true) -%}
            {%- if effort == 'medium' -%}{%- set effort = 'high' -%}
            {%- elif effort == 'xhigh' -%}{%- set effort = 'max' -%}
            {%- elif effort in ['none', 'minimal'] -%}{%- set effort = 'low' -%}
            {%- endif -%}"
  '';

  # Prebuilt Llama Chat UI (same as llama-server.nix)
  llamaUi = pkgs.fetchzip {
    name = "llama-ui";
    url = "https://huggingface.co/buckets/ggml-org/llama-ui/resolve/latest/dist.tar.gz?download=true";
    hash = "sha256-7xNWI6FJH/nuSRCWapn1QptnhTVNlVf9i2hfEg4zzvw=";
    stripRoot = false;
  };

  downloadMistralNanoModels = pkgs.writeShellApplication {
    name = "download-mistral5-nano-model";
    runtimeInputs = with pkgs; [
      aria2
      coreutils
    ];
    text = builtins.readFile ../scripts/download-mistral5-nano-models.sh;
  };

  enterPerformanceProfile = pkgs.writeShellScript "llama-mistral-nano-enter-performance" ''
    previous="$(${pkgs.power-profiles-daemon}/bin/powerprofilesctl get)"
    printf '%s\n' "$previous" > /run/llama-mistral-nano-server/previous-power-profile
    ${pkgs.power-profiles-daemon}/bin/powerprofilesctl set performance
  '';

  restorePowerProfile = pkgs.writeShellScript "llama-mistral-nano-restore-power" ''
    profile_file=/run/llama-mistral-nano-server/previous-power-profile
    if [[ -s "$profile_file" ]]; then
      ${pkgs.power-profiles-daemon}/bin/powerprofilesctl set "$(<"$profile_file")"
    fi
  '';
in
{
  environment.systemPackages = [ downloadMistralNanoModels ];

  # Started manually; takes over port 8422 (formerly Qwen3.8 Flash-Next).
  # Conflicts with gufo-inkling-server / llama-server so GPU GTT (~68 GiB at 1M ctx) is freed cleanly.
  # Can run alongside llama-nanbeige-server on port 8424.
  systemd.services.llama-mistral-nano-server = {
    description = "llama.cpp inference server (Mistral 5 Nano / NemoChonk 95B-A7B + MTP + Vision)";
    after = [ "network.target" ];
    wantedBy = [ ];
    conflicts = [
      "gufo-inkling-server.service"
      "gufo-mistral-nano-server.service"
      "llama-server.service"
    ];
    unitConfig.ConditionPathExists = [
      "${modelDir}/.verified"
      modelPath
      mtpPath
      mmprojPath
    ];
    serviceConfig = {
      Type = "simple";
      User = "philipp";
      Group = "users";
      SupplementaryGroups = [
        "render"
        "video"
      ];
      RuntimeDirectory = "llama-mistral-nano-server";
      Environment = [
        "HOME=/home/philipp"
        "GGML_VK_VISIBLE_DEVICES=0"
      ];
      ExecStartPre = "+${enterPerformanceProfile}";
      ExecStart = lib.escapeShellArgs [
        "${llamaCpp}/bin/llama-server"
        "--host"
        "127.0.0.1"
        "--port"
        "8422"
        "--path"
        llamaUi
        "-m"
        modelPath
        "--mmproj"
        mmprojPath
        "-md"
        mtpPath
        "--alias"
        "mistral-5-nano"
        "--spec-type"
        "draft-mtp"
        "--spec-draft-n-max"
        "3"
        "-ngl"
        "999"
        "-ngld"
        "999"
        "-fa"
        "on"
        "-b"
        "2048"
        "-ub"
        "512"
        "-c"
        "1048576"
        "-ctk"
        "f16"
        "-ctv"
        "f16"
        "-np"
        "1"
        "--fit"
        "off"
        "--jinja"
        "--chat-template-file"
        chatTemplate
        "--temp"
        "1.0"
        "--top-p"
        "1.0"
        "--min-p"
        "0.005"
        "--metrics"
      ];
      ExecStopPost = "+${restorePowerProfile}";
      Restart = "on-failure";
      RestartSec = 30;
      TimeoutStartSec = 1800;
      TimeoutStopSec = 120;
      LimitMEMLOCK = "infinity";
      LimitNOFILE = 1048576;
    };
  };
}
