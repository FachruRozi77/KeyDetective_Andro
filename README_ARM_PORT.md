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

## Behaviour change (on purpose, switchable)

The original never tested the key at the centre of each 511-key batch: `plus[0]` is `ComputePublicKey(0)`, which is not a valid point, so keys `start, start+510, start+1020, ...` were skipped (1 key in 510, including the first key of every range). Reproduced on the original x86 build: key `0xd01fe` in range `0d0000:0dffff` is missed, `0xd01ff` is found. Fixed with two assignments under `KD_TEST_BASE_KEY` (default 1). Build with `-DKD_TEST_BASE_KEY=0` for byte-for-byte original search behaviour.

## Verification done (all under qemu-user, not on real ARM hardware)

* aarch64 GCC 13 and Clang (zig 0.17.1): NEON path and SHA2-extension path, 1,444 checks each: SHA-256, HASH160, k*G for 40 keys, ModMulK1/ModSquareK1/ModInv (200 each), IntGroup batch inverse, Int::Div – all against independent Python.
* End to end: puzzle #20 (`1HsMJxNiV7TLxmoF6uJNkydxPFDog4NQum`, key `0xd2c55`) found on x86 original, x86 modified, ARM NEON, ARM SHA2.
* macOS arm64: compile-only (no Apple hardware). Android/NDK: **not** verified.

## Known issues I did NOT change

* `--public-deny`: when a deny-skip leaves fewer than 8 pending pubkeys at the end of a batch, they carry into the next batch together with stale indices, so a match among them would report the wrong private key. Without `--public-deny` the 512-slot batch divides evenly, so it does not trigger.
* `#pragma omp cancel parallel` is a no-op unless `OMP_CANCELLATION=true`; threads still stop via the `matchFound` flag.
* x86 only (pre-existing): `ShiftL/ShiftR` by an exact multiple of 64 bits (>=64) corrupts the top limb because the original funnel-shift macro shifts by 64 when n==0. The ARM macros are correct for n==0. I did not audit whether this app's code paths ever hit it.
* `Secp256K1` holds a ~1 MB generator table; it lives on `main()`'s stack (fine with the default 8 MB, tight on some embedded/musl setups with small stacks).
* macOS needs `brew install libomp` and the `OMP`/`LDLIBS` overrides shown in the Makefile.
