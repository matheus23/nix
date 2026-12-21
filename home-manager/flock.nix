{
  inputs,
  pkgs,
  ...
}:

let
  flock = pkgs.callPackage ../custom/flock/package.nix {
    irohLaboratorySrc = inputs.iroh-laboratory-src;
    qlogHexaneSrc = inputs.qlog-hexane-src;
  };
  flock-ui = pkgs.callPackage ../custom/flock-top/package.nix { };

  # Single `flock` command: launches the GUI with no args, or delegates subcommands to the CLI/daemon.
  flock-cli = pkgs.writeShellScriptBin "flock" ''
    if [ "$#" -eq 0 ]; then
      exec "${flock-ui}/libexec/flock-ui"
    else
      exec "${flock}/bin/flock" "$@"
    fi
  '';
in
{
  home.packages = [
    flock-cli
    flock-ui
  ];

  # Link into ~/.local/share/applications so GNOME Shell picks it up live without logging out.
  home.file.".local/share/applications/flock.desktop".source =
    "${flock-ui}/share/applications/flock.desktop";

  home.file.".local/share/gnome-shell/extensions/flock-clipboard@philipp".source =
    "${flock}/share/gnome-shell/extensions/flock-clipboard@philipp";

  dconf.settings."org/gnome/shell" = {
    disable-user-extensions = false;
    enabled-extensions = [ "flock-clipboard@philipp" ];
  };

  systemd.user.services.flock-clipboard = {
    Unit = {
      Description = "Bridge GNOME Shell clipboard to flock daemon";
      After = [ "graphical-session.target" ];
      PartOf = [ "graphical-session.target" ];
    };
    Service = {
      ExecStart = "${flock}/bin/flock clipboard";
      Restart = "on-failure";
      RestartSec = 3;
    };
    Install.WantedBy = [ "graphical-session.target" ];
  };
}
