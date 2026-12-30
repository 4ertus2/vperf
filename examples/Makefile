CXX      ?= g++
CXXFLAGS ?= -O3 -march=x86-64-v3 -std=c++17 -Wall -g -fno-omit-frame-pointer

BINDIR   := bin
SRCDIR   := .

SOURCES_SIMPLE  := membound.cpp sleeper.cpp matrix.cpp
TARGETS_SIMPLE  := $(SOURCES_SIMPLE:.cpp=)

SOURCES_SIMD    := simd_levels.cpp
TARGETS_SIMD    := simd_levels_scalar simd_levels_sse simd_levels_avx

# avx-512: build only if compiler supports it
AVX512_OK := $(shell $(CXX) $(CXXFLAGS) -mavx512f -mavx512dq -DUSE_AVX512 \
              -fsyntax-only $(SRCDIR)/$(SOURCES_SIMD) 2>/dev/null && echo yes)
ifeq ($(AVX512_OK),yes)
TARGETS_SIMD += simd_levels_avx512
endif

TARGETS := $(TARGETS_SIMPLE) $(TARGETS_SIMD) simd_levels_all gpu_dot gpu_matrix

.PHONY: all clean

all: $(addprefix $(BINDIR)/,$(TARGETS))

$(BINDIR):
	mkdir -p $(BINDIR)

# simple targets: one source, no extra flags
$(BINDIR)/membound: $(SRCDIR)/membound.cpp | $(BINDIR)
	$(CXX) $(CXXFLAGS) -o $@ $<

$(BINDIR)/sleeper: $(SRCDIR)/sleeper.cpp | $(BINDIR)
	$(CXX) $(CXXFLAGS) -o $@ $<

# four threads by default; -pthread is needed for std::thread
$(BINDIR)/matrix: $(SRCDIR)/matrix.cpp | $(BINDIR)
	$(CXX) $(CXXFLAGS) -pthread -o $@ $<

# simd tiers: same source, different flags + defines
$(BINDIR)/simd_levels_scalar: $(SRCDIR)/simd_levels.cpp | $(BINDIR)
	$(CXX) $(CXXFLAGS) -fno-tree-vectorize -fno-tree-slp-vectorize -DUSE_SCALAR -o $@ $<

$(BINDIR)/simd_levels_sse: $(SRCDIR)/simd_levels.cpp | $(BINDIR)
	$(CXX) $(CXXFLAGS) -msse4.2 -DUSE_SSE -o $@ $<

$(BINDIR)/simd_levels_avx: $(SRCDIR)/simd_levels.cpp | $(BINDIR)
	$(CXX) $(CXXFLAGS) -mavx2 -mfma -DUSE_AVX -o $@ $<

$(BINDIR)/simd_levels_avx512: $(SRCDIR)/simd_levels.cpp | $(BINDIR)
	$(CXX) $(CXXFLAGS) -mavx512f -mavx512dq -DUSE_AVX512 -o $@ $<

# multi-tier: one binary, all four tiers, AVX-512 dispatched at runtime.
# Must NOT be built with TU-wide -mavx512f, or the compiler emits zmm code
# into the non-AVX512 tiers and the binary dies on CPUs without AVX-512.
$(BINDIR)/simd_levels_all: $(SRCDIR)/simd_levels_all.cpp | $(BINDIR)
	$(CXX) $(CXXFLAGS) -pthread -o $@ $<

# GPU dot-product (OpenGL compute via EGL/GBM), dlopen'd - no GPU dev headers/libs.
$(BINDIR)/gpu_dot: $(SRCDIR)/gpu_dot.cpp | $(BINDIR)
	$(CXX) $(CXXFLAGS) -o $@ $< -ldl

# GPU matrix multiply (naive/tiled compute shaders), dlopen'd like gpu_dot.
$(BINDIR)/gpu_matrix: $(SRCDIR)/gpu_matrix.cpp | $(BINDIR)
	$(CXX) $(CXXFLAGS) -o $@ $< -ldl

clean:
	rm -rf $(BINDIR)
