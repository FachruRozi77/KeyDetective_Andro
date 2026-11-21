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
#ifndef RIPEMD160_NEON_H
#define RIPEMD160_NEON_H

#include <cstdint>

namespace ripemd160neon {

// RIPEMD-160 of 8 independent 32-byte messages (the SHA-256 digest in a HASH160).
// Drop-in equivalent of ripemd160avx2::ripemd160avx2_32() for AArch64 / NEON.
//
// Differences vs the AVX2 version (both are improvements, API-compatible):
//   * the input buffers are only READ (first 32 bytes) - the AVX2 code wrote the
//     padding back into the caller's buffer and therefore needed 64 bytes;
//   * outputs (20 bytes each) may alias each other.
void ripemd160neon_32(
    const unsigned char *i0, const unsigned char *i1, const unsigned char *i2, const unsigned char *i3,
    const unsigned char *i4, const unsigned char *i5, const unsigned char *i6, const unsigned char *i7,
    unsigned char *d0, unsigned char *d1, unsigned char *d2, unsigned char *d3,
    unsigned char *d4, unsigned char *d5, unsigned char *d6, unsigned char *d7);

}  // namespace ripemd160neon

#endif  // RIPEMD160_NEON_H
