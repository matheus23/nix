{
  config,
  inputs,
  lib,
  pkgs,
  ...
}:

let
  cfg = config.services.flock;
  flock = pkgs.callPackage ./custom/flock/package.nix {
    irohLaboratorySrc = inputs.iroh-laboratory-src;
    qlogHexaneSrc = inputs.qlog-hexane-src;
  };
  tomlFormat = pkgs.formats.toml { };

  configFile = tomlFormat.generate "flock.toml" {
    secret_key_path = "/var/lib/flock/secret_key";
    endpoint_id_path = "/var/lib/flock/endpoint_id";
    ipc_socket = "/run/flock/ipc.sock";
    cache_listen_addr = cfg.cacheListenAddr;
    harmonia_addr = cfg.harmoniaAddr;
    connect_timeout_ms = cfg.connectTimeoutMs;
    backoff_secs = cfg.backoffSecs;
    max_clipboard_bytes = cfg.maxClipboardBytes;
    mdns_service_name = cfg.mdnsServiceName;
    peers = cfg.peers;
  };
in
{
  options.services.flock = {
    enable = lib.mkEnableOption "flock iroh mesh (shared clipboard & Nix cache)";

    peers = lib.mkOption {
      type = lib.types.listOf (
        lib.types.submodule {
          options = {
            name = lib.mkOption { type = lib.types.str; };
            id = lib.mkOption { type = lib.types.str; };
          };
        }
      );
      default = [ ];
      description = "Allowlisted peer machines (local node ID is ignored automatically).";
    };

    trustedPublicKeys = lib.mkOption {
      type = lib.types.listOf lib.types.str;
      default = [ ];
      description = "Harmonia binary cache public keys trusted from flock peers.";
    };

    cacheListenAddr = lib.mkOption {
      type = lib.types.str;
      default = "127.0.0.1:5731";
    };

    harmoniaAddr = lib.mkOption {
      type = lib.types.str;
      default = "127.0.0.1:5000";
    };

    cachePriority = lib.mkOption {
      type = lib.types.int;
      default = 30;
    };

    connectTimeoutMs = lib.mkOption {
      type = lib.types.int;
      default = 200;
    };

    backoffSecs = lib.mkOption {
      type = lib.types.int;
      default = 10;
    };

    maxClipboardBytes = lib.mkOption {
      type = lib.types.int;
      default = 16 * 1024 * 1024;
    };

    mdnsServiceName = lib.mkOption {
      type = lib.types.str;
      default = "flock";
    };
  };

  config = lib.mkIf cfg.enable {
    environment.systemPackages = [ flock ];

    users.users.flock = {
      isSystemUser = true;
      group = "flock";
      extraGroups = [ "pigeons-qlog" ];
    };
    users.groups.flock = { };

    # Allow mDNS-SD discovery packets when the host firewall is enabled
    networking.firewall.allowedUDPPorts = [ 5353 ];

    # Local socket-activated Harmonia serving /nix/store exclusively to flock
    services.harmonia.cache = {
      enable = true;
      signKeyPaths = [ "/var/lib/harmonia/cache-priv-key.pem" ];
      settings = {
        bind = cfg.harmoniaAddr;
        priority = cfg.cachePriority;
      };
    };

    systemd.services.harmonia-keygen = {
      description = "Generate Harmonia binary cache signing key";
      before = [ "harmonia.service" ];
      requiredBy = [ "harmonia.service" ];
      unitConfig.ConditionPathExists = "!/var/lib/harmonia/cache-priv-key.pem";
      serviceConfig = {
        Type = "oneshot";
        StateDirectory = "harmonia";
        StateDirectoryMode = "0755";
        ExecStart = pkgs.writeShellScript "harmonia-keygen" ''
          set -euo pipefail
          umask 0077
          ${pkgs.nix}/bin/nix-store --generate-binary-cache-key \
            "${config.networking.hostName}-flock" \
            /var/lib/harmonia/cache-priv-key.pem \
            /var/lib/harmonia/cache-pub-key.pem
          chmod 0644 /var/lib/harmonia/cache-pub-key.pem
        '';
      };
    };

    systemd.services.flock = {
      description = "flock — iroh clipboard & Nix cache mesh daemon";
      after = [
        "network-online.target"
        "NetworkManager-wait-online.service"
        "nss-lookup.target"
      ];
      wants = [
        "network-online.target"
        "NetworkManager-wait-online.service"
        "nss-lookup.target"
      ];
      wantedBy = [ "multi-user.target" ];
      environment = {
        RUST_LOG = "flock=info";
        FLOCK_QLOG_DB = "/var/lib/pigeons-qlog/qlog.db";
        FLOCK_QLOG_FLAVOR = "flock-lab";
      };
      serviceConfig = {
        Type = "simple";
        User = "flock";
        Group = "users";
        SupplementaryGroups = [ "pigeons-qlog" ];
        UMask = "0002";
        StateDirectory = "flock";
        StateDirectoryMode = "0755";
        RuntimeDirectory = "flock";
        RuntimeDirectoryMode = "0750";
        ExecStart = "${flock}/bin/flock daemon --config ${configFile}";
        # Read-only access to /proc/<pid>/fdinfo for per-process amdgpu GTT/VRAM stats
        AmbientCapabilities = [
          "CAP_SYS_PTRACE"
          "CAP_DAC_READ_SEARCH"
        ];
        CapabilityBoundingSet = [
          "CAP_SYS_PTRACE"
          "CAP_DAC_READ_SEARCH"
        ];
        Restart = "on-failure";
        RestartSec = 3;
      };
    };

    nix.settings = lib.mkIf (cfg.peers != [ ]) {
      extra-substituters = [ "http://${cfg.cacheListenAddr}?priority=${toString cfg.cachePriority}" ];
      extra-trusted-public-keys = cfg.trustedPublicKeys;
    };
  };
}
