{
  pkgs,
  ...
}:

let
  flock = pkgs.callPackage ../custom/flock/package.nix { };
in
{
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
