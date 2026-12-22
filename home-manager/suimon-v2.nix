# Always-on Suimon v2 user service (`suimon boot` supervisor).
# Kept intentionally minimal so Rust binary upgrades (`harness.upgrade` into
# ~/.local/share/suimon-v2/bin) and web UI rebuilds (`web/dist` served live
# via ServeDir) hot-reload without needing `nixos-rebuild`.
{
  pkgs,
  ...
}:

let
  suimon-v2-boot = pkgs.writeShellApplication {
    name = "suimon-v2-boot";
    runtimeInputs = [ pkgs.coreutils ];
    text = ''
      data_dir="''${SUIMON_V2_DATA_DIR:-$HOME/.local/share/suimon-v2}"
      bin_dir="''${SUIMON_V2_BIN_DIR:-$data_dir/bin}"
      worktree="''${SUIMON_V2_WORKTREE:-$HOME/program/work/suimon}"
      web_dist="''${SUIMON_V2_WEB_DIST:-$worktree/web/dist}"
      bind="''${SUIMON_V2_BIND:-127.0.0.1:8788}"

      # Match interactive shell PATH so spawned ACP agents & dev tools resolve.
      export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

      # Pick the newest valid candidate in bin_dir (mirroring boot.rs),
      # falling back to the local cargo build if bin_dir is empty.
      boot_bin=""
      if [ -d "$bin_dir" ]; then
        while IFS= read -r name; do
          case "$name" in
            .*|*.failed|*.tmp|*.json) continue ;;
          esac
          candidate="$bin_dir/$name"
          if [ -f "$candidate" ] && [ -x "$candidate" ]; then
            boot_bin="$candidate"
            break
          fi
        done < <(LC_ALL=C ls -1r "$bin_dir" 2>/dev/null || true)
      fi

      if [ -z "$boot_bin" ]; then
        for fallback in \
          "$HOME/program/work/suimon/target/release/suimon" \
          "$HOME/program/work/suimon/target/debug/suimon"; do
          if [ -x "$fallback" ]; then
            boot_bin="$fallback"
            break
          fi
        done
      fi

      if [ -z "$boot_bin" ]; then
        echo "suimon-v2-boot: no executable suimon binary found in $bin_dir or ~/program/work/suimon/target/{release,debug}/suimon" >&2
        exit 1
      fi

      exec "$boot_bin" boot \
        --bind "$bind" \
        --data-dir "$data_dir" \
        --bin-dir "$bin_dir" \
        --web-dist "$web_dist" \
        --iroh \
        "$@"
    '';
  };
in
{
  home.packages = [ suimon-v2-boot ];

  systemd.user.services.suimon-v2 = {
    Unit = {
      Description = "Suimon v2 supervisor (suimon boot)";
      After = [ "network-online.target" ];
    };
    Service = {
      ExecStart = "${suimon-v2-boot}/bin/suimon-v2-boot";
      WorkingDirectory = "%h/program/work/suimon";
      Restart = "on-failure";
      RestartSec = 5;
      KillMode = "mixed";
      TimeoutStopSec = 10;
    };
    Install.WantedBy = [ "default.target" ];
  };
}
