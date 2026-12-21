# strix-mx-kernels Makefile — AMD Strix Halo (gfx1151, RDNA 3.5)
# Auto-detects system ROCm/HIP or Nix store ROCm 10.1 toolchain

HIPCXX   ?= /nix/store/92bpbb2rmrkszhw83x63x7qzj9jsz324-rocm-toolchain/bin/clang++
CLR      ?= /nix/store/al4qwi7jfyrdkyb25xsri8b00b1agj1r-clr-10.1
DEVLIB   ?= /nix/store/gyzwfffwdwj8dpkrasiqd5hkr2adx844-rocm-device-libs-24.0.0-rocm/amdgcn/bitcode
GPU_ARCH ?= gfx1151

HIPFLAGS := -O3 -std=c++20 --offload-arch=$(GPU_ARCH) \
            --rocm-path=$(CLR) --rocm-device-lib-path=$(DEVLIB) \
            -I$(CLR)/include -Iinclude -Ikernels \
            -mllvm --amdgpu-unroll-threshold-local=600 -fno-math-errno
LDFLAGS  := --hip-link -L$(CLR)/lib -Wl,-rpath,$(CLR)/lib -lamdhip64

BUILD    := build

LIB_SRCS := kernels/convert.hip kernels/mxfp4_gemm.hip kernels/mxfp4_moe.hip \
            kernels/q8_0_gemm.hip kernels/mxfp8_gemm.hip kernels/sparse_attn.hip \
            kernels/nano_ops.hip
LIB_OBJS := $(patsubst kernels/%.hip,$(BUILD)/%.o,$(LIB_SRCS))

.PHONY: all lib test bench peak clean

all: lib test bench

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.o: kernels/%.hip include/strix_mx.h kernels/common.cuh | $(BUILD)
	$(HIPCXX) -x hip $(HIPFLAGS) -fPIC -c $< -o $@

lib: $(BUILD)/libstrix_mx.so $(BUILD)/libstrix_mx.a

$(BUILD)/libstrix_mx.so: $(LIB_OBJS)
	$(HIPCXX) -shared -Wl,-soname,libstrix_mx.so --offload-arch=$(GPU_ARCH) --rocm-path=$(CLR) $(LDFLAGS) $(LIB_OBJS) -o $@

$(BUILD)/libstrix_mx.a: $(LIB_OBJS)
	ar rcs $@ $(LIB_OBJS)

peak: $(BUILD)/bench_peak_wmma
	./$(BUILD)/bench_peak_wmma

$(BUILD)/bench_peak_wmma: bench/bench_peak_wmma.hip | $(BUILD)
	$(HIPCXX) -x hip $(HIPFLAGS) $(LDFLAGS) $< -o $@

test: $(BUILD)/test_parity $(BUILD)/test_nano_ops
	./$(BUILD)/test_parity
	./$(BUILD)/test_nano_ops

$(BUILD)/test_parity: tests/test_parity.hip $(BUILD)/libstrix_mx.a | $(BUILD)
	$(HIPCXX) -x hip $(HIPFLAGS) -c $< -o $(BUILD)/test_parity.o
	$(HIPCXX) --offload-arch=$(GPU_ARCH) --rocm-path=$(CLR) $(LDFLAGS) $(BUILD)/test_parity.o $(BUILD)/libstrix_mx.a -o $@

$(BUILD)/test_nano_ops: tests/test_nano_ops.hip $(BUILD)/libstrix_mx.a | $(BUILD)
	$(HIPCXX) -x hip $(HIPFLAGS) -c $< -o $(BUILD)/test_nano_ops.o
	$(HIPCXX) --offload-arch=$(GPU_ARCH) --rocm-path=$(CLR) $(LDFLAGS) $(BUILD)/test_nano_ops.o $(BUILD)/libstrix_mx.a -o $@

bench: $(BUILD)/bench_all
	./$(BUILD)/bench_all

$(BUILD)/bench_all: bench/bench_all.hip $(BUILD)/libstrix_mx.a | $(BUILD)
	$(HIPCXX) -x hip $(HIPFLAGS) -c $< -o $(BUILD)/bench_all.o
	$(HIPCXX) --offload-arch=$(GPU_ARCH) --rocm-path=$(CLR) $(LDFLAGS) $(BUILD)/bench_all.o $(BUILD)/libstrix_mx.a -o $@

clean:
	rm -rf $(BUILD)
