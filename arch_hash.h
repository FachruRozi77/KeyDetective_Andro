/*MIT License

Copyright (c) 2025 CryptI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.*/
#ifndef ARCH_HASH_H
#define ARCH_HASH_H

// Single entry point for the 8-way hashing primitives, so that the rest of the
// code base does not care whether it is built for x86-64 (AVX2) or AArch64 (NEON).
//
//   kd_sha256_8B(in, out)      : 8 x (one padded 64-byte block  -> 32-byte digest)
//   kd_ripemd160_8x32(in, out) : 8 x (32-byte message           -> 20-byte digest)
//
// in[]/out[] are arrays of 8 pointers. Output pointers may alias each other.
// ripemd input buffers must be 64 bytes long on x86 (the AVX2 code pads in place).

#include <cstdint>

#if defined(__aarch64__)

  #include "sha256_neon.h"
  #include "ripemd160_neon.h"

  static inline void kd_sha256_8B(const uint8_t* const in[8], unsigned char* const out[8])
  {
      sha256neon_8B(in[0], in[1], in[2], in[3], in[4], in[5], in[6], in[7],
                    out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7]);
  }

  static inline void kd_ripemd160_8x32(unsigned char* const in[8], unsigned char* const out[8])
  {
      ripemd160neon::ripemd160neon_32(in[0], in[1], in[2], in[3], in[4], in[5], in[6], in[7],
                                      out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7]);
  }

  static inline const char* kd_simd_name()
  {
      return sha256neon_impl_name();   // "arm-sha2" or "neon-4way"
  }

#else

  #include "sha256_avx2.h"
  #include "ripemd160_avx2.h"

  static inline void kd_sha256_8B(const uint8_t* const in[8], unsigned char* const out[8])
  {
      sha256avx2_8B(in[0], in[1], in[2], in[3], in[4], in[5], in[6], in[7],
                    out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7]);
  }

  static inline void kd_ripemd160_8x32(unsigned char* const in[8], unsigned char* const out[8])
  {
      ripemd160avx2::ripemd160avx2_32(in[0], in[1], in[2], in[3], in[4], in[5], in[6], in[7],
                                      out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7]);
  }

  static inline const char* kd_simd_name() { return "avx2"; }

#endif

#endif // ARCH_HASH_H
