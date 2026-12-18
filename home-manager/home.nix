{
  pkgs,
  config,
  osConfig,
  inputs,
  lib,
  unstable,
  ...
}:

let
  secureNode = import ../custom/nodejs-security.nix { pkgs = unstable; };

  # Make Python requests use the system CA bundle
  withSystemCAs = package: package.overridePythonAttrs (old: {
    makeWrapperArgs = (old.makeWrapperArgs or [ ]) ++ [
      "--set" "REQUESTS_CA_BUNDLE" "/etc/ssl/certs/ca-certificates.crt"
      "--set" "NIX_SSL_CERT_FILE" "/etc/ssl/certs/ca-certificates.crt"
    ];
  });

  signingPubKey = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAII4oFL+qMOmADJ+KGZwQ13Ma65zcEcXuF4JYjNrjvIr5 nixos git commit signing for philipp.krueger1@gmail.com";

  sessionPath = [
    "$HOME/.local/bin"
    "$HOME/.cargo/bin"
    "$PATH"
  ];

  # Use 1Password's op-ssh-sign locally once its SSH agent is enabled;
  # fall back to ssh-keygen over SSH (forwarded agent) or before enabling the agent.
  git-ssh-sign = pkgs.writeShellApplication {
    name = "git-ssh-sign";
    runtimeInputs = [ pkgs.openssh ];
    text = ''
      if [ -z "''${SSH_CONNECTION:-}" ] && [ -S "$HOME/.1password/agent.sock" ]; then
        exec "${osConfig.programs._1password-gui.package}/share/1password/op-ssh-sign" "$@"
      else
        exec ssh-keygen "$@"
      fi
    '';
  };

  kache = pkgs.callPackage ../custom/kache/package.nix { };

in
{
  imports = [
    ./antigravity-cli.nix
    ./discord-archive.nix
    ./flock.nix
  ];

  home.username = "philipp";
  home.homeDirectory = "/home/philipp";
  home.stateVersion = "22.11";

  home.sessionPath = sessionPath;
  home.sessionVariables = {
    KACHE_CACHE_DIR = "${config.xdg.cacheHome}/kache";
  };

  # Configure kache and disable rustup's self-contained lld wrapper (whose Nix store path
  # breaks across rustup upgrades + GC; gcc-wrapper's ld.bfd is always valid).
  home.file.".cargo/config.toml".text = ''
    [build]
    rustc-wrapper = "${kache}/bin/kache"

    [target.x86_64-unknown-linux-gnu]
    rustflags = ["-C", "linker-features=-lld"]
  '';

  home.activation.createKacheCacheDir = lib.hm.dag.entryAfter [ "writeBoundary" ] ''
    $DRY_RUN_CMD mkdir -p "${config.xdg.cacheHome}/kache"
  '';

  # I hoped that this fixes home.sessionPath for me under gnome
  # It doesn't.
  home.file.".profile" = {
    executable = true;
    text = "source $HOME/.nix-profile/etc/profile.d/hm-session-vars.sh";
  };

  # Let's also try this
  programs.bash.initExtra = "source $HOME/.nix-profile/etc/profile.d/hm-session-vars.sh";

  programs.home-manager.enable = true;

  # Git stuff
  programs.git = {
    enable = true;
    settings.user.name = "Philipp Krüger";
    settings.user.email = "philipp.krueger1@gmail.com";
    signing.key = signingPubKey;
    signing.signByDefault = true;

    settings = {
      init.defaultBranchName = "main";
      init.defaultbranch = "main";
      pull.ff = "only";
      core.excludesfile = "/home/philipp/.config/git/gitignore_global";

      rerere.enabled = "true";

      # https://calebhearth.com/sign-git-with-ssh
      gpg.format = "ssh";
      gpg.ssh.allowedSignersFile = "/home/philipp/.ssh/allowed_signers";
      gpg.ssh.program = "${git-ssh-sign}/bin/git-ssh-sign";
    };
  };

  home.file.".ssh/allowed_signers".text = ''
    * ${signingPubKey}
  '';

  xdg.configFile."1Password/ssh/agent.toml".text = ''
    # Personal keys first so SSH tries daily-driver keys before work/shared keys.
    [[ssh-keys]]
    account = "my.1password.com"
    vault = "Private"

    [[ssh-keys]]
    account = "number0.1password.com"
    vault = "Employee"

    [[ssh-keys]]
    account = "number0.1password.com"
    vault = "Shared"
  '';

  # we already have an ssh agent via gnome keyring
  # services.ssh-agent.enable = true;

  programs.gh = {
    enable = true;
  };

  programs.firefox = {
    enable = true;
    package = unstable.firefox;
    configPath = ".mozilla/firefox";
  };

  programs.obs-studio = {
    enable = true;
    plugins = with pkgs.obs-studio-plugins; [ obs-backgroundremoval ];
  };

  # programs.atuin = {
  #   enable = true;
  #   enableBashIntegration = true;
  #   settings = {
  #     # Uncomment this to use your instance
  #     # sync_address = "https://majiy00-shell.fly.dev";
  #   };
  # };

  home.packages = [
    (unstable.spotify.override { deviceScaleFactor = 2; })
    # Discord itself comes from ./discord-archive.nix, wired to the gateway tap.
    pkgs.zoom-us
    unstable.chromium
    pkgs.yarn
    secureNode.nodejs_24
    pkgs.nixfmt
    # pkgs.fastfetch # for fun (prints system info)
    pkgs.obsidian
    pkgs.yq
    pkgs.jq
    pkgs.pre-commit
    pkgs.ffmpeg
    pkgs.elmPackages.elm-format
    pkgs.elmPackages.elm
    unstable.signal-desktop # we need unstable for the latest version, so it actually works.
    pkgs.steam-run
    pkgs.cargo-nextest
    pkgs.cargo-audit
    pkgs.cargo-deny
    pkgs.cargo-modules
    pkgs.cargo-workspaces
    pkgs.cargo-insta
    pkgs.cargo-udeps
    pkgs.cargo-bloat
    pkgs.cargo-make
    pkgs.cargo-watch
    unstable.cargo-release
    pkgs.cargo-semver-checks
    unstable.cargo-outdated
    kache
    # pkgs.cargo-public-api # outdated, need to use cargo install cargo-public-api --locked version instead
    # (import ../custom/wesnoth.nix { pkgs = pkgs; }) # is not up-to-date enough for high DPI
    pkgs.wesnoth
    pkgs.kubo
    # Fonts
    # (import ../custom/ideal-fonts.nix { pkgs = pkgs; }) # Couldn't get this to be picked up by figma-linux.
    pkgs.overpass
    pkgs.gimp
    pkgs.protobuf
    pkgs.perf
    pkgs.binaryen
    pkgs.zig
    pkgs.prismlauncher # minecraft (with mods)
    pkgs.nfs-utils
    pkgs.nix-index
    unstable.rust-analyzer
    pkgs.direnv
    (withSystemCAs pkgs.maestral)
    (withSystemCAs pkgs.maestral-gui)
    pkgs.lnav # this is really a pretty decent log viewer
    pkgs.git-filter-repo
    pkgs.tmux
    unstable.zed-editor
    # these two are useful for building the openssl-sys rust crate, which is used in many places
    pkgs.openssl
    pkgs.pkg-config
    pkgs.tig

    pkgs.libreoffice
    pkgs.wireshark
    pkgs.clang_multi # jumping into a nix shell nixpkgs#clang_multi every time I want to compile ring to Wasm gets old

    pkgs.inkscape
    pkgs.lld # I apparently need this for rustc now?
    pkgs.nftables

    # (pkgs.callPackage ../custom/opencode/package.nix { }) # seems to be broken on some download
    # unstable.opencode # disabled pending CA/runtime fixes
    unstable.nono # sandbox for agents
    # (pkgs.callPackage ./oc-nono.nix { unstable = unstable; })

    # I really really hate aws-lc-rs. But I guess I need to install these now
    pkgs.cmake
    pkgs.go

    (unstable.pi-coding-agent.override {
      buildNpmPackage = unstable.buildNpmPackage.override { nodejs = secureNode.nodejs_24; };
    })
    # (pkgs.callPackage ../custom/open-design/package.nix { }) # opendesign kinda sucks
    unstable.claude-code
    # Lets goose use Claude Code (and its subscription) over ACP.
    (unstable.claude-agent-acp.override {
      buildNpmPackage = unstable.buildNpmPackage.override { nodejs = secureNode.nodejs_24; };
    })
    (unstable.callPackage ../custom/claude-desktop/package.nix { })
    (unstable.callPackage ../custom/goose-desktop/package.nix { })
    # Temporary prebuilt override for GPT-6.3 Astra (>= 0.177.1) until NixOS/nixpkgs#600896 lands in nixos-unstable.
    (unstable.callPackage ../custom/codex/package.nix { })
    unstable.codex-acp

    # two nix language servers that help with getting zed nix integration going
    pkgs.nil
    pkgs.nixd

    pkgs.libnotify # for notify-send utility

    pkgs.ripgrep

    # "uninstalled" section

    # pkgs.brave
    # pkgs.figma-linux
    # pkgs.tailscale
    # pkgs.hotspot
    # pkgs.shotcut
    # pkgs.musescore
    # pkgs.code-cursor
    # pkgs.ldtk
  ];

  dconf.settings = {
    # Let gnome handle my time zone
    "org/gnome/desktop/datetime" = {
      automatic-timezone = true;
    };
  };
}
