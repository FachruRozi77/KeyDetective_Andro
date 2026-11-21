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
#ifndef SHA256_NEON_H
#define SHA256_NEON_H

#include <cstdint>

// SHA-256 of 8 independent, ALREADY PADDED 64-byte blocks (one compression each).
// Drop-in equivalent of sha256avx2_8B() for AArch64.
//
// Implementation selected at compile time:
//   * ARMv8 Cryptographic Extension (SHA256H/SHA256H2/SU0/SU1) when the compiler
//     defines __ARM_FEATURE_SHA2  (-march=armv8-a+crypto, -mcpu=native, Apple Silicon)
//   * otherwise portable 4-lane NEON (two passes of 4 messages)
// Define KD_NO_ARM_SHA2 to force the NEON path.
void sha256neon_8B(
    const uint8_t* data0, const uint8_t* data1, const uint8_t* data2, const uint8_t* data3,
    const uint8_t* data4, const uint8_t* data5, const uint8_t* data6, const uint8_t* data7,
    unsigned char* hash0, unsigned char* hash1, unsigned char* hash2, unsigned char* hash3,
    unsigned char* hash4, unsigned char* hash5, unsigned char* hash6, unsigned char* hash7
);

// Name of the compiled implementation ("arm-sha2" or "neon-4way"), for the banner.
const char* sha256neon_impl_name();

#endif // SHA256_NEON_H
