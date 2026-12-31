{
  fetchzip,
  applyPatches,
}:
let
  rev = "928944dd158fa3ca5ac26203b2d3d8476f117d53";
in
(applyPatches {
  name = "gufochonk-${builtins.substring 0 8 rev}";
  src = fetchzip {
    url = "https://github.com/boomskats/gufochonk/archive/${rev}.tar.gz";
    hash = "sha256-u0bT7gZeOIQvSOyypTkF7hrMjofdlxGRh+3F4B2hX+A=";
  };
  patches = [
    ./direct-hip.patch
    ./nemochonk-v15-chat-template.patch
    ./nemochonk-sampling-defaults.patch
  ];
})
// {
  inherit rev;
}
