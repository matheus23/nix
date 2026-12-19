{
  lib,
  stdenv,
  cmake,
  ninja,
  pkg-config,
  fetchzip,
  rocmPackages,
  strixMxKernels ? null,
  gpuTarget ? "gfx1151",
}:

let
  rev = "80ca635e13fe0baadbb82861e5937b0400ce7ba2";
  src = fetchzip {
    url = "https://github.com/ggml-org/llama.cpp/archive/${rev}.tar.gz";
    hash = "sha256-x/qu7+vXvrTqP8SKnPCF+fCNRUmPcY9SwputnRoBsQo=";
  };
in
stdenv.mkDerivation {
  pname = "llama-cpp-nemochonk-hip";
  version = "13436";

  inherit src;

  patches = [
    ./llama-hip-prefill.patch
  ];

  nativeBuildInputs = [
    cmake
    ninja
    pkg-config
    rocmPackages.clr
  ];

  buildInputs = [
    rocmPackages.clr
    rocmPackages.hipblas
    rocmPackages.hipblaslt
    rocmPackages.rocblas
  ] ++ lib.optional (strixMxKernels != null) strixMxKernels;

  preConfigure = ''
    export HIP_PATH="${rocmPackages.clr}"
    export ROCM_PATH="${rocmPackages.clr}"
    cmakeFlagsArray+=(
      "-DCMAKE_HIP_FLAGS=--rocm-path=${rocmPackages.clr} -mllvm --amdgpu-unroll-threshold-local=600"
      "-DCMAKE_BUILD_WITH_INSTALL_RPATH=ON"
      "-DCMAKE_INSTALL_RPATH=$out/lib"
      "-DCMAKE_INSTALL_RPATH_USE_LINK_PATH=ON"
    )
  '';

  cmakeFlags = [
    "-GNinja"
    "-DCMAKE_BUILD_TYPE=Release"
    "-DCMAKE_HIP_COMPILER=${rocmPackages.llvm.clang}/bin/clang"
    "-DCMAKE_HIP_ARCHITECTURES=${gpuTarget}"
    "-DGGML_NATIVE=OFF"
    "-DGGML_HIP=ON"
    "-DGGML_HIP_GRAPHS=ON"
    "-DGGML_HIP_NO_VMM=ON"
    "-DGGML_BACKEND_DL=OFF"
    "-DBUILD_SHARED_LIBS=ON"
    "-DLLAMA_BUILD_TESTS=OFF"
    "-DLLAMA_BUILD_EXAMPLES=OFF"
    "-DLLAMA_BUILD_SERVER=OFF"
    "-DLLAMA_BUILD_TOOLS=ON"
    "-DLLAMA_BUILD_UI=OFF"
    "-DLLAMA_USE_PREBUILT_UI=OFF"
    "-DLLAMA_OPENSSL=OFF"
    "-DLLAMA_BUILD_NUMBER=13436"
    "-DLLAMA_BUILD_COMMIT:STRING=80ca635e"
  ] ++ lib.optional (strixMxKernels != null) "-DGGML_STRIX_MX_DIR=${strixMxKernels}";

  # Only build the shared libraries gufochonk links against.
  buildPhase = ''
    runHook preBuild
    ninja -j"$NIX_BUILD_CORES" ggml ggml-base llama mtmd
    runHook postBuild
  '';

  installPhase = ''
    runHook preInstall
    mkdir -p "$out/lib"
    cp -a bin/lib*.so* "$out/lib/"
    runHook postInstall
  '';

  passthru = {
    inherit src rev;
  };

  meta = {
    description = "Shared ROCm HIP GGML/llama/mtmd libraries for gufochonk on Strix Halo";
    homepage = "https://github.com/ggml-org/llama.cpp";
    license = lib.licenses.mit;
    platforms = [ "x86_64-linux" ];
  };
}
