{
  lib,
  stdenv,
  rocmPackages,
  gpuTarget ? "gfx1151",
}:

stdenv.mkDerivation {
  pname = "strix-mx-kernels";
  version = "0.1.0";

  src = ./.;

  buildInputs = [
    rocmPackages.clr
  ];

  buildPhase = ''
    runHook preBuild
    make -j"$NIX_BUILD_CORES" lib \
      HIPCXX="${rocmPackages.llvm.clang}/bin/clang++" \
      CLR="${rocmPackages.clr}" \
      DEVLIB="${rocmPackages.rocm-device-libs}/amdgcn/bitcode" \
      GPU_ARCH="${gpuTarget}"
    runHook postBuild
  '';

  installPhase = ''
    runHook preInstall
    mkdir -p "$out/lib" "$out/include" "$out/adapters/ggml"
    cp -a build/libstrix_mx.so build/libstrix_mx.a "$out/lib/"
    cp -a include/strix_mx.h "$out/include/"
    cp -a adapters/ggml/strix_ggml_adapter.cuh "$out/adapters/ggml/"
    runHook postInstall
  '';

  meta = {
    description = "Lossless ROCm HIP OCP MXFP4/MXFP8/Q8_0 WMMA kernels for AMD Strix Halo (gfx1151)";
    license = lib.licenses.mit;
    platforms = [ "x86_64-linux" ];
  };
}
