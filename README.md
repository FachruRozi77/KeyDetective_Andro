# KeyDetective_Andro
Ported for Android from https://github.com/nendy1101/keydetective.git

# keydetective – AArch64 / NEON port

Builds natively on x86-64 (AVX2, unchanged behaviour) **and** AArch64 (Raspberry Pi 4/5, Apple Silicon, ARM servers, Termux).

    make            # picks the right SIMD backend from `uname -m`
    make test       # self-test vs Python hashlib + pure-python secp256k1

## What changed

| File | Change |
|---|---|
| `Int.h` | New AArch64 layer: `_umul128`, `_mul128`, `_udiv128`, `_addcarry_u64`, `_subborrow_u64`, funnel shifts, `my_rdtsc` (no x86 intrinsics/asm). Clang uses `__builtin_addcll/subcll` (-> ADCS/SBCS chains), GCC uses `unsigned __int128`. x86 block untouched. |
| `IntMod.cpp` | `DivStep62` (the modular-inverse core) had SSE2 `__m128i` code; ARM gets an equivalent scalar version. x86 path untouched. |
| `Int.cpp`, `IntGroup.cpp` | removed x86-only includes; `__rdtsc` -> portable wrapper. |
| `Timer.cpp` | added missing `<cstdio>/<cstdlib>/<cerrno>` (strict compilers). |
| **new** `sha256_neon.*` | 4-lane NEON SHA-256; uses the ARMv8 SHA2 instructions automatically when the compiler enables them (`-mcpu=native`, `-march=armv8-a+crypto`). `-DKD_NO_ARM_SHA2` forces plain NEON. |
| **new** `ripemd160_neon.*` | 4-lane NEON RIPEMD-160 (round tables copied verbatim from the AVX2 file). |
| **new** `arch_hash.h` | one entry point (`kd_sha256_8B`, `kd_ripemd160_8x32`) selecting AVX2 or NEON. |
| `p2pkh_decoder.cpp`, `keydetective-extended.cpp` | call the hashing through `arch_hash.h`; `<immintrin.h>` only on x86. |

NEON is 128-bit vs AVX2's 256-bit, so the "8 hashes per call" API is kept but runs as 2 x 4 lanes.
