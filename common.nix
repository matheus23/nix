{
  inputs,
  lib,
  pkgs,
  unstable,
  ...
}:

let
  qlog-hexane = pkgs.callPackage ./custom/qlog-hexane/package.nix {
    src = inputs.qlog-hexane-src;
  };
  pigeons = pkgs.callPackage ./custom/pigeons/package.nix {
    src = inputs.pigeons-src;
    qlogHexaneSrc = inputs.qlog-hexane-src;
  };
  pigeons-lab = pkgs.callPackage ./custom/pigeons-lab/package.nix {
    src = inputs.pigeons-src;
    irohLaboratorySrc = inputs.iroh-laboratory-src;
    qlogHexaneSrc = inputs.qlog-hexane-src;
  };
  dumbpipe = pkgs.callPackage ./custom/dumbpipe/package.nix {
    src = inputs.dumbpipe-src;
    irohLaboratorySrc = inputs.iroh-laboratory-src;
    qlogHexaneSrc = inputs.qlog-hexane-src;
  };

  rebuild = pkgs.writeShellApplication {
    name = "rebuild";
    text = ''
      flake_dir="''${NIXOS_CONFIG_DIR:-$HOME/program/nix}"

      if [[ $# -eq 0 || "$1" == -* ]]; then
        action="switch"
      else
        action="$1"
        shift
      fi

      extra=()
      case "$action" in
        switch|boot|test|dry-activate) extra=(--sudo) ;;
      esac

      exec nixos-rebuild "$action" --flake "$flake_dir" "''${extra[@]}" "$@"
    '';
  };
in
{
  imports = [
    inputs.home-manager.nixosModules.home-manager
    ./flock.nix
  ];

  services.flock = {
    enable = true;
    peers = [
      {
        name = "philipps-desktop";
        id = "826c42741a4f24b1c6b7210ea91353ca3c0054ca702878e8b56d1223d5616c94";
      }
      {
        name = "nixos";
        id = "b8e1c47d4dc5a5200b4cb21391f99c6b9183dfc4c3000f7eebc53b956d9d6e54";
      }
    ];
    trustedPublicKeys = [
      "philipps-desktop-flock:V6Rg1qzK0oVtDpO97xgbgxxBSvkkf+RfNkSSW0+1mL8="
      "nixos-flock:bYa+l2vhr73w5DUf+EIzoopyPLpMtCNITmt6gMH3+CI="
    ];
  };

  # Mozilla bug 2083449
  security.pki.caCertificateBlacklist = [
    "Comodo AAA Services root"
  ];

  environment.sessionVariables = {
    SSL_CERT_FILE = "/etc/ssl/certs/ca-certificates.crt";
    NIX_SSL_CERT_FILE = "/etc/ssl/certs/ca-certificates.crt";
    PIGEONS_QLOG_DB = "/var/lib/pigeons-qlog/qlog.db";
  };

  boot.loader.systemd-boot.enable = true;
  boot.loader.efi.canTouchEfiVariables = true;

  networking.networkmanager.enable = true;

  i18n.defaultLocale = "en_US.UTF-8";

  i18n.extraLocaleSettings = {
    LC_ADDRESS = "de_DE.UTF-8";
    LC_IDENTIFICATION = "de_DE.UTF-8";
    LC_MEASUREMENT = "de_DE.UTF-8";
    LC_MONETARY = "de_DE.UTF-8";
    LC_NAME = "de_DE.UTF-8";
    LC_NUMERIC = "de_DE.UTF-8";
    LC_PAPER = "de_DE.UTF-8";
    LC_TELEPHONE = "de_DE.UTF-8";
    LC_TIME = "de_DE.UTF-8";
  };

  services.xserver.enable = true;
  services.displayManager.gdm.enable = true;
  services.desktopManager.gnome.enable = true;

  services.xserver.xkb = {
    layout = "de";
    variant = "";
  };
  console.keyMap = "de";

  services.pulseaudio.enable = false;
  security.rtkit.enable = true;
  services.pipewire = {
    enable = true;
    alsa.enable = true;
    alsa.support32Bit = true;
    pulse.enable = true;
  };

  users.users.philipp = {
    isNormalUser = true;
    description = "Philipp Pohl-Krüger";
    extraGroups = [
      "networkmanager"
      "wheel"
      "pigeons-qlog"
    ];
    openssh.authorizedKeys.keys = [
      "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIG4gDlyPtlzJJ5IvuQXSaB3d8uhOrpTYUzon+CLHqPIM philipp.krueger1@gmail.com"
    ];
  };

  home-manager.useGlobalPkgs = true;
  home-manager.extraSpecialArgs = {
    inherit inputs unstable;
  };
  home-manager.users.philipp.imports = [ ./home-manager/home.nix ];

  nix.settings.experimental-features = [
    "nix-command"
    "flakes"
  ];
  nix.settings.trusted-users = [
    "root"
    "@wheel"
  ];
  nix.registry.nixpkgs.flake = inputs.nixpkgs;

  nixpkgs.config.allowUnfree = true;

  programs.nix-ld.enable = true;
  programs.steam.enable = true;

  # 1Password CLI + GUI via NixOS modules so setgid wrappers (`op`,
  # `1Password-BrowserSupport`) and Polkit unlock work properly.
  programs._1password.enable = true;
  programs._1password-gui = {
    enable = true;
    polkitPolicyOwners = [ "philipp" ];
  };

  # Use 1Password's SSH agent in local shells once enabled, without clobbering
  # a forwarded agent over SSH. In SSH sessions, disable 1Password desktop-app
  # integration so `op signin` works in the terminal instead of hanging on GUI.
  environment.interactiveShellInit = ''
    if [ -n "''${SSH_CONNECTION:-}" ]; then
      export OP_BIOMETRIC_UNLOCK_ENABLED=false
    elif [ -S "$HOME/.1password/agent.sock" ]; then
      export SSH_AUTH_SOCK="$HOME/.1password/agent.sock"
    fi
  '';

  environment.systemPackages = [
    dumbpipe
    pigeons
    pigeons-lab
    qlog-hexane
    rebuild
  ];

  # Shared group & non-snapshotted Btrfs subvolume (plain dir on ext4) for qlog-hexane SQLite WAL.
  # Default POSIX ACL ensures qlog.db/-wal/-shm stay group-writable across roosts and `philipp` fly sessions.
  users.groups.pigeons-qlog = { };
  systemd.tmpfiles.rules = [
    "v /var/lib/pigeons-qlog 2775 root pigeons-qlog -"
    "a+ /var/lib/pigeons-qlog - - - - d:g:pigeons-qlog:rwx,g:pigeons-qlog:rwx"
    "f /var/lib/pigeons-qlog/qlog.db 0664 root pigeons-qlog -"
    "z /var/lib/pigeons-qlog/qlog.db 0664 root pigeons-qlog -"
  ];

  # Dedicated user for the side-by-side pigeons-lab roost (iroh-laboratory).
  # Key lives at /var/lib/pigeons-lab/.ssh/pigeons_ed25519; endpoint ID is logged to journalctl -u pigeons-lab.
  users.users.pigeons-lab = {
    isSystemUser = true;
    group = "pigeons-lab";
    extraGroups = [ "pigeons-qlog" ];
    home = "/var/lib/pigeons-lab";
    createHome = true;
  };
  users.groups.pigeons-lab = { };

  # Declarative pigeons roost (don't also run `pigeons service install`).
  # Endpoint ID is published to /etc/pigeons/endpoint_id.
  systemd.services.pigeons = {
    description = "pigeons roost — carrier pigeon SSH tunnel";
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
      RUST_LOG = lib.mkDefault "info";
      PIGEONS_QLOG_DB = "/var/lib/pigeons-qlog/qlog.db";
      PIGEONS_QLOG_FLAVOR = "pigeons";
    };
    serviceConfig = {
      Type = "simple";
      ExecStart = "${pigeons}/bin/pigeons roost";
      Restart = "on-failure";
      RestartSec = 3;
      UMask = "0002";
      SupplementaryGroups = [ "pigeons-qlog" ];
    };
  };

  # Side-by-side pigeons roost built against iroh-laboratory (separate identity from pigeons.service).
  # Endpoint ID is logged on startup (`journalctl -u pigeons-lab`).
  systemd.services.pigeons-lab = {
    description = "pigeons-lab roost — carrier pigeon SSH tunnel (iroh-laboratory)";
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
      RUST_LOG = lib.mkDefault "info";
      PIGEONS_QLOG_DB = "/var/lib/pigeons-qlog/qlog.db";
      PIGEONS_QLOG_FLAVOR = "pigeons-lab";
    };
    serviceConfig = {
      Type = "simple";
      ExecStart = "${pigeons-lab}/bin/pigeons-lab roost";
      Restart = "on-failure";
      RestartSec = 3;
      User = "pigeons-lab";
      Group = "pigeons-lab";
      SupplementaryGroups = [ "pigeons-qlog" ];
      UMask = "0002";
    };
  };

  services.openssh.enable = true;
  services.openssh.settings.PasswordAuthentication = false;

  programs.ssh.knownHosts."github.com".publicKey =
    "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIOMqqnkVzrm0SdG6UOoqKLsabgH5C9okWi0dh2l9GKJl";

  # Use 1Password's SSH agent for local OpenSSH clients (including GUI apps like Zed)
  # once enabled, without overriding a forwarded SSH_AUTH_SOCK in remote SSH sessions.
  programs.ssh.extraConfig = ''
    Host vacuum
        ProxyCommand pigeons fly --stdio 1a9c81751d1a514b5891ac9d05428dd6a33e7a872ffd52a4fddde04360a0668a
        User root
        KexAlgorithms curve25519-sha256
        UserKnownHostsFile /dev/null
        StrictHostKeyChecking no

    Match host * exec "test -z \"$SSH_CONNECTION\" -a -S \"$HOME/.1password/agent.sock\""
      IdentityAgent ~/.1password/agent.sock
  '';
}
