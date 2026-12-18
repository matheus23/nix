{
  lib,
  llama-cpp,
  fetchzip,
  fetchurl,
  runCommand,
  python3,
}:

let
  # Pinned from ggml/src/ggml-vulkan/cmake/shaderc/sources.json (Shaderc v2026.4 / glslang >= 16.6.0).
  shadercArchives = {
    shaderc = fetchurl {
      url = "https://codeload.github.com/google/shaderc/tar.gz/b64fd42c4a2a9d501c47aca5d3571f7673a5e9cc";
      sha256 = "b0f73c2f50df5f24e78fae6d04f1e95131c65ea3ea13fd8998a317a5d632a51f";
    };
    glslang = fetchurl {
      url = "https://codeload.github.com/KhronosGroup/glslang/tar.gz/e1b562a8bed273a02f30b59b66a5d499793cede5";
      sha256 = "907174a24713c6202c146f164bf81783f1fbc79c8cb821a30f18f159eb980312";
    };
    spirv-tools = fetchurl {
      url = "https://codeload.github.com/KhronosGroup/SPIRV-Tools/tar.gz/ef96ed763b43b59b33b31b362f09a02b729fa1c9";
      sha256 = "82c62146083fd558735a3171cf97cfc47903ca7d368482e87f94bd44883c0f00";
    };
    spirv-headers = fetchurl {
      url = "https://codeload.github.com/KhronosGroup/SPIRV-Headers/tar.gz/04fd3caa1e8267e4d95c806cad901181728e1006";
      sha256 = "392f4801409aad9c4f1b77745f179952fd6264e4c8bd0fc1bc45dfa6807bf6d0";
    };
  };

  shadercSources = runCommand "ggml-vulkan-shaderc-sources" { } ''
    unpack() {
      mkdir -p "$2"
      tar -xzf "$1" --strip-components=1 -C "$2"
    }
    unpack ${shadercArchives.shaderc} "$out"
    unpack ${shadercArchives.glslang} "$out/third_party/glslang"
    unpack ${shadercArchives.spirv-tools} "$out/third_party/spirv-tools"
    unpack ${shadercArchives.spirv-headers} "$out/third_party/spirv-headers"
  '';
in
# Upstream llama.cpp with `inkling2_loop` and Mistral 5 Nano (`nemochonk`, PR #35028) support.
# Bump: pick a `b*` tag from github.com/ggml-org/llama.cpp/releases (or a master rev) and update `version` + `hash`:
#   nix-prefetch-url --unpack https://github.com/ggml-org/llama.cpp/archive/refs/tags/<tag>.tar.gz
#   nix hash convert --hash-algo sha256 --to sri <hash>
(llama-cpp.override {
  vulkanSupport = true;
  rocmSupport = false;
  blasSupport = false;
}).overrideAttrs
  (
    finalAttrs: prev: {
      # Must be numeric for -DLLAMA_BUILD_NUMBER; pinned to master commit merging PR #35028 (post-b13435).
      version = "13436";

      src = fetchzip {
        url = "https://github.com/ggml-org/llama.cpp/archive/80ca635e13fe0baadbb82861e5937b0400ce7ba2.tar.gz";
        hash = "sha256-x/qu7+vXvrTqP8SKnPCF+fCNRUmPcY9SwputnRoBsQo=";
      };

      # Upstream removed tools/ui, so drop nixpkgs' npm UI build
      npmDeps = null;
      nativeBuildInputs =
        builtins.filter (
          p: !(lib.isDerivation p && p.pname or "" == "npm-config-hook")
        ) prev.nativeBuildInputs
        ++ [ python3 ];

      preConfigure = ''
        printf '%s\n' '80ca635e' > COMMIT
        prependToVar cmakeFlags "-DLLAMA_BUILD_COMMIT:STRING=80ca635e"
      '';

      cmakeFlags = prev.cmakeFlags ++ [
        "-DLLAMA_BUILD_UI=OFF"
        "-DLLAMA_USE_PREBUILT_UI=OFF"
        "-DGGML_VULKAN_SHADERC_SOURCE_DIR=${shadercSources}"
      ];
    }
  )
