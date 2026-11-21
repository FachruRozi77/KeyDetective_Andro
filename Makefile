# keydetective - x86-64 (AVX2) and AArch64 (NEON) build
#
#   make            build ./keydetective for the machine you are on
#   make test       known-answer / differential self-test (needs python3)
#   make clean
#
# Useful overrides:
#   make ARCHFLAGS="-mcpu=cortex-a76+crypto"     explicit CPU (Raspberry Pi 5 ...)
#   make ARCHFLAGS="-march=armv8-a"              portable AArch64 binary (NEON 4-way SHA256, no SHA2 extension)
#   make CXX=clang++ OMP="-Xpreprocessor -fopenmp -I$(brew --prefix libomp)/include" LDLIBS="-L$(brew --prefix libomp)/lib -lomp"   (macOS)
#   make CXX=aarch64-linux-gnu-g++ STATIC=-static                                                                            (cross build)

UNAME_M := $(shell uname -m)
CXX     ?= g++
OMP     ?= -fopenmp
STATIC  ?=
OPT     ?= -O3 -funroll-loops
CXXFLAGS += -std=c++17 $(OPT) $(OMP) $(ARCHFLAGS) $(STATIC)

COMMON := SECP256K1.cpp Int.cpp IntGroup.cpp IntMod.cpp Point.cpp p2pkh_decoder.cpp Random.cpp Timer.cpp

ifneq ($(filter aarch64 arm64,$(UNAME_M)),)
  SIMD_SRC  := sha256_neon.cpp ripemd160_neon.cpp
  ARCHFLAGS ?= -mcpu=native
else ifeq ($(findstring aarch64,$(CXX)),aarch64)
  SIMD_SRC  := sha256_neon.cpp ripemd160_neon.cpp
  ARCHFLAGS ?= -march=armv8-a
else
  SIMD_SRC  := sha256_avx2.cpp ripemd160_avx2.cpp
  ARCHFLAGS ?= -mavx2 -mbmi2 -madx
endif

keydetective: keydetective-extended.cpp $(COMMON) $(SIMD_SRC) $(wildcard *.h)
	$(CXX) $(CXXFLAGS) -w -o $@ keydetective-extended.cpp $(COMMON) $(SIMD_SRC) $(LDLIBS)

test_arm_port: test_arm_port.cpp $(filter-out p2pkh_decoder.cpp,$(COMMON)) $(SIMD_SRC) $(wildcard *.h)
	$(CXX) $(CXXFLAGS) -w -o $@ test_arm_port.cpp $(filter-out p2pkh_decoder.cpp,$(COMMON)) $(SIMD_SRC) $(LDLIBS)

test: test_arm_port
	./test_arm_port | python3 verify_port.py

clean:
	rm -f keydetective test_arm_port

.PHONY: test clean
