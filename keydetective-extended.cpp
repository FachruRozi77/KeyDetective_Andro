//  Build: see Makefile.   x86-64 (AVX2):   make
//                         AArch64 (NEON): make            (auto-detected; add ARCHFLAGS=-mcpu=native for the SHA2 extension)
//  Manual AArch64 build (GCC, OpenMP):
//   g++ -std=c++17 -O3 -funroll-loops -fopenmp -mcpu=native -o keydetective keydetective-extended.cpp SECP256K1.cpp Int.cpp IntGroup.cpp IntMod.cpp Point.cpp p2pkh_decoder.cpp sha256_neon.cpp ripemd160_neon.cpp Random.cpp Timer.cpp
//  Original x86 command line (kept for reference):
//  g++ -std=c++17 -Ofast -funroll-loops -ftree-vectorize -fstrict-aliasing -fno-semantic-interposition -fvect-cost-model=unlimited -fno-trapping-math -fipa-ra -fipa-modref -flto -fassociative-math -fopenmp -mavx2 -mbmi2 -madx -static -o keydetective keydetective.cpp SECP256K1.cpp Int.cpp IntGroup.cpp IntMod.cpp Point.cpp ripemd160_avx2.cpp p2pkh_decoder.cpp sha256_avx2.cpp Random.cpp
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
#if !defined(__aarch64__)
#include <immintrin.h>
#endif
#include <iostream>
#include <iomanip>
#include <string>
#include <cstring>
#include <chrono>
#include <vector>
#include <sstream>
#include <stdexcept>
#include <algorithm>
#include <fstream>
#include <omp.h>
#include <array>
#include <utility>
#include <cstdint>
#include <climits>
#include <random>
#include <unordered_set>
#include <cctype>
#include <atomic>
#include <cstdio>

#ifdef _WIN32
#include <windows.h>
#include <io.h>
#else
#include <unistd.h>
#include <sys/ioctl.h>
#endif

#include "p2pkh_decoder.h"
#include "arch_hash.h"
#include "SECP256K1.h"
#include "Point.h"
#include "Int.h"
#include "IntGroup.h"


// The original batch logic never tested the key at the centre of each batch
// (priv, priv+510, priv+1020, ... i.e. 1 key in 510, including the first key of
// every range): slot 0 of the batch holds ComputePublicKey(0), which is not a valid
// point. With KD_TEST_BASE_KEY=1 slots 0 and 256 are replaced by the base point.
// Set to 0 to get the exact original behaviour.
#ifndef KD_TEST_BASE_KEY
#define KD_TEST_BASE_KEY 1
#endif

static constexpr unsigned long KD_FIXED_SEED = 1421280000UL;   // fixed static seed for the Mersenne Twister
static constexpr int    POINTS_BATCH_SIZE       = 256;
static constexpr int    HASH_BATCH_SIZE         = 8;
static constexpr double STATUS_INTERVAL_SEC     = 0.1;
static constexpr double SAVE_PROGRESS_INTERVAL  = 300.0;

static int                          g_progressSaveCount = 0;
static unsigned long long           g_candidatesFound   = 0ULL;
static unsigned long long           g_jumpsCount        = 0ULL; 
static std::atomic<unsigned long long> g_randomJumps(0); 
static uint64_t                     g_jumpSize          = 0ULL;
static std::vector<std::string>     g_threadPrivateKeys;
static bool                         g_saveCandidates    = false;


static inline std::string bytesToHex(const uint8_t* data, size_t len)
{
    static constexpr char lut[] = "0123456789abcdef";
    std::string out; out.reserve(len * 2);
    for (size_t i = 0; i < len; ++i) {
        uint8_t b = data[i];
        out.push_back(lut[b >> 4]);
        out.push_back(lut[b & 0x0F]);
    }
    return out;
}

static inline bool isEven(const Int& n) { return n.IsEven(); }

static inline std::string intXToHex64(const Int& x)
{
    Int t; t.Set((Int*)&x);
    std::string h=t.GetBase16();
    if (h.size()<64) h.insert(0,64-h.size(),'0');
    return h;
}

static inline std::string pointToCompressedHex(const Point& p)
{
    return (isEven(p.y) ? "02" : "03") + intXToHex64(p.x);
}

static void appendCandidateToFile(const std::string& privHex,
                                  const std::string& pubHex,
                                  const std::string& hash160Hex)
{
    ++g_candidatesFound;
    if (!g_saveCandidates) return;

#pragma omp critical(candidates_io)
    {
        std::ofstream ofs("candidates.txt", std::ios::app);
        if (ofs)
            ofs << privHex << ' ' << pubHex << ' ' << hash160Hex << '\n';
        else
            std::cerr << "Cannot open candidates.txt for writing\n";
    }
}

void saveProgressToFile(const std::string &progressStr)
{
    std::ofstream ofs("progress.txt", std::ios::app);
    if (ofs) ofs << progressStr << "\n";
    else     std::cerr << "Cannot open progress.txt for writing\n";
}

std::vector<uint64_t> hexToBigNum(const std::string& hex)
{
    if (hex.empty()) return {0};
    std::vector<uint64_t> bigNum;
    const size_t len = hex.size();
    bigNum.reserve((len + 15) / 16);
    for (size_t i = 0; i < len; i += 16) {
        size_t start   = (len > 16 + i) ? len - 16 - i : 0;
        size_t partLen = (start == 0 && len % 16 != 0) ? len % 16 : 16;
        if(partLen == 0 && len != 0) partLen = 16;
        if (partLen == 0) continue; 
        uint64_t value = std::stoull(hex.substr(start, partLen), nullptr, 16);
        bigNum.push_back(value);
    }
    return bigNum;
}

std::string bigNumToHex(const std::vector<uint64_t>& num)
{
    if (num.empty() || (num.size() == 1 && num[0] == 0)) return "0";
    std::ostringstream oss;
    oss << std::hex;
    bool first = true;
    for (auto it = num.rbegin(); it != num.rend(); ++it) {
        if (!first) {
            oss << std::setw(16) << std::setfill('0');
        }
        oss << *it;
        first = false;
    }
    return oss.str();
}

std::vector<uint64_t> singleElementVector(uint64_t v) { return {v}; }

std::vector<uint64_t> bigNumAdd(const std::vector<uint64_t>& a,
                                const std::vector<uint64_t>& b)
{
    std::vector<uint64_t> s;
    s.reserve(std::max(a.size(), b.size()) + 1);
    uint64_t carry = 0;
    for (size_t i = 0, sz = std::max(a.size(), b.size()); i < sz; ++i) {
        uint64_t x = (i < a.size()) ? a[i] : 0ULL;
        uint64_t y = (i < b.size()) ? b[i] : 0ULL;
        __uint128_t t = (__uint128_t)x + y + carry;
        carry = uint64_t(t >> 64);
        s.push_back(uint64_t(t));
    }
    if (carry) s.push_back(carry);
    return s;
}

std::vector<uint64_t> bigNumSubtract(const std::vector<uint64_t>& a,
                                     const std::vector<uint64_t>& b)
{
    std::vector<uint64_t> d = a;
    uint64_t borrow = 0;
    size_t b_size = b.size();
    size_t d_size = d.size();

    for (size_t i = 0; i < d_size; ++i) {
        uint64_t b_val = (i < b_size) ? b[i] : 0;
        __uint128_t diff = (__uint128_t)d[i] - b_val - borrow;
        d[i] = (uint64_t)diff;
        borrow = (diff >> 127);
    }
    
    while (d.size() > 1 && d.back() == 0ULL) d.pop_back();
    return d;
}

std::pair<std::vector<uint64_t>, uint64_t> bigNumDivide(
    const std::vector<uint64_t>& a, uint64_t divisor)
{
    if (divisor == 0) throw std::invalid_argument("Division by zero");
    std::vector<uint64_t> q;
    if (a.empty()) return {std::vector<uint64_t>{0}, 0};
    q.resize(a.size(), 0ULL);
    __uint128_t r = 0;
    for (int i = int(a.size()) - 1; i >= 0; --i) {
        r = (r << 64) | a[i];
        q[i] = uint64_t(r / divisor);
        r %= divisor;
    }
    while (q.size() > 1 && q.back() == 0ULL) q.pop_back();
    return {q, uint64_t(r)};
}

long double hexStrToLongDouble(const std::string& h)
{
    long double res = 0.0L;
    for (char c: h) {
        res *= 16.0L;
        if      (c >= '0' && c <= '9') res += (c - '0');
        else if (c >= 'a' && c <= 'f') res += (c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') res += (c - 'A' + 10);
    }
    return res;
}

static inline std::string padHexTo64(const std::string& h)
{
    return (h.size() >= 64) ? h : std::string(64 - h.size(), '0') + h;
}

static inline Int hexToInt(const std::string& h)
{
    Int n; 
    std::string padded_h = (h.length() > 64) ? h.substr(h.length() - 64) : h;
    char buf[65] = {0};
    std::strncpy(buf, padded_h.c_str(), 64);
    n.SetBase16(buf);
    return n;
}

static inline std::string intToHex(const Int& v)
{
    Int t; t.Set((Int*)&v); 
    std::string hex = t.GetBase16();
    return hex.empty() ? "0" : hex;
}

static inline bool intGreater(const Int& a, const Int& b)
{
    const Int* pa = &a;
    const Int* pb = &b;
    for (int i = NB64BLOCK - 1; i >= 0; --i) {
        if (pa->bits64[i] > pb->bits64[i]) return true;
        if (pa->bits64[i] < pb->bits64[i]) return false;
    }
    return false; 
}

static inline void pointToCompressedBin(const Point& p,uint8_t out[33])
{
    out[0] = isEven(p.y) ? 0x02 : 0x03;
    Int t; t.Set((Int*)&p.x);
    for (int i = 0; i < 32; ++i)
        out[1+i] = uint8_t(t.GetByte(31-i));
}

inline void prepareShaBlock(const uint8_t* src,size_t len,uint8_t* out)
{
    std::fill_n(out,64,0);
    std::memcpy(out,src,len);
    out[len]=0x80;
    uint32_t bitLen = uint32_t(len*8);
    out[60]=uint8_t(bitLen>>24);
    out[61]=uint8_t(bitLen>>16);
    out[62]=uint8_t(bitLen>> 8);
    out[63]=uint8_t(bitLen    );
}

inline void prepareRipemdBlock(const uint8_t* src,uint8_t* out)
{
    std::fill_n(out,64,0);
    std::memcpy(out,src,32);
    out[32]=0x80;
    uint32_t bitLen=256;
    out[60]=uint8_t(bitLen>>24);
    out[61]=uint8_t(bitLen>>16);
    out[62]=uint8_t(bitLen>> 8);
    out[63]=uint8_t(bitLen    );
}

static inline bool isDeniedPub(const uint8_t pub[33], int denyHexLen)
{
    if (denyHexLen <= 0) return false;
    int fullBytes   = denyHexLen / 2;
    bool halfNibble = denyHexLen & 1;

    for (int i = 0; i < fullBytes; ++i)
        if (pub[1 + i] != 0x00) return false;          

    if (halfNibble) {
        if ((pub[1 + fullBytes] & 0xF0) != 0x00) return false; 
    }
    return true;   
}

static void computeHash160BatchBinSingle(int nKeys,
                                         uint8_t pub[][33],
                                         uint8_t outHash[][20])
{
    std::array<std::array<uint8_t,64>,HASH_BATCH_SIZE> shaIn;
    std::array<std::array<uint8_t,32>,HASH_BATCH_SIZE> shaOut;
    std::array<std::array<uint8_t,64>,HASH_BATCH_SIZE> ripIn;
    std::array<std::array<uint8_t,20>,HASH_BATCH_SIZE> ripOut;

    size_t nBatches=(nKeys+HASH_BATCH_SIZE-1)/HASH_BATCH_SIZE;

    for (size_t b = 0; b < nBatches; ++b) {
        size_t cnt = std::min<size_t>(HASH_BATCH_SIZE, nKeys - b*HASH_BATCH_SIZE);

        for (size_t i = 0; i < cnt; ++i)
            prepareShaBlock(pub[b*HASH_BATCH_SIZE+i],33,shaIn[i].data());
        for (size_t i = cnt; i < HASH_BATCH_SIZE; ++i)
            std::memcpy(shaIn[i].data(),shaIn[0].data(),64);

        const uint8_t* in[HASH_BATCH_SIZE];
        uint8_t*       out[HASH_BATCH_SIZE];
        for (int i = 0; i < HASH_BATCH_SIZE; ++i) {
            in[i]=shaIn[i].data();
            out[i]=shaOut[i].data();
        }
        kd_sha256_8B(in, out);

        for (size_t i = 0; i < cnt; ++i)
            prepareRipemdBlock(shaOut[i].data(),ripIn[i].data());
        for (size_t i = cnt; i < HASH_BATCH_SIZE; ++i)
            std::memcpy(ripIn[i].data(),ripIn[0].data(),64);

        unsigned char* rin[HASH_BATCH_SIZE];
        for (int i = 0; i < HASH_BATCH_SIZE; ++i) {
            rin[i]=ripIn[i].data();
            out[i]=ripOut[i].data();
        }
        kd_ripemd160_8x32(rin, out);

        for (size_t i = 0; i < cnt; ++i)
            std::memcpy(outHash[b*HASH_BATCH_SIZE+i],ripOut[i].data(),20);
    }
}

static void printUsage(const char* prog)
{

    std::cerr<<"Usage: "<<prog
             <<" -a <Base58_P2PKH> -r <START:END>"
             <<" [-p <HEXLEN>] [-j <JUMP>] [-s]"
             <<" [-t <THREADS>] [--public-deny <HEXLEN>] [-R <M_COUNT>]"
             <<" [-x <MAX_RUN>]\n"
             <<"Random-start mode: draws a full random hex number (CSPRNG) inside the -r range,\n"
             <<"scans 80,000,000 keys forward from it, then draws a new number if nothing was found.\n"
             <<"-x: reject generated numbers with MAX_RUN or more identical hex chars in a row (default 3, 0 = off).\n"
             <<"-k: keys scanned forward from each generated number (default 80000000).\n"
             <<"-R: Randomly jump after M_COUNT million keys. E.g., -R 1 for 1 million.\n";
}

static std::string formatElapsedTime(double sec)
{
    int h=int(sec)/3600, m=(int(sec)%3600)/60, s=int(sec)%60;
    std::ostringstream oss;
    oss<<std::setw(2)<<std::setfill('0')<<h<<":"
       <<std::setw(2)<<m<<":"
       <<std::setw(2)<<s;
    return oss.str();
}

static void printStats(int nCPU,
                       const std::string& addr,
                       const std::string& hashHex,
                       const std::string& range,
                       double mks,
                       unsigned long long checked,
                       double elapsed,
                       int saves,
                       long double prog,
                       bool showCand,
                       unsigned long long candCnt,
                       bool showJump,
                       unsigned long long jumpCnt,
                       bool randomJumpMode,
                       unsigned long long randomJumpsTotal)
{
    // ---- build every row first --------------------------------------------
    std::vector<std::string> rows;
    rows.push_back("================= PASS 8891689 version =================");
    rows.push_back("Target Address: " + addr);
    rows.push_back("Hash160       : " + hashHex);
    rows.push_back("CPU Threads   : " + std::to_string(nCPU));
    {
        std::ostringstream o;
        o << "Mkeys/s       : " << std::fixed << std::setprecision(2) << mks;
        rows.push_back(o.str());
    }
    rows.push_back("Total Checked : " + std::to_string(checked));
    rows.push_back("Elapsed Time  : " + formatElapsedTime(elapsed));
    rows.push_back("Range         : " + range);
    {
        std::ostringstream o;
        o << "Progress      : " << std::fixed << std::setprecision(4) << prog << " %";
        if (randomJumpMode) o << " (Random Mode)";
        rows.push_back(o.str());
    }
    rows.push_back("Progress Save : " + std::to_string(saves));
    if (showCand)       rows.push_back("Candidates    : " + std::to_string(candCnt));
    if (showJump)       rows.push_back("Jumps (-j)    : " + std::to_string(jumpCnt));
    if (randomJumpMode) rows.push_back("Random Jumps  : " + std::to_string(randomJumpsTotal));

    const int lines = static_cast<int>(rows.size());
    static bool first = true;

#ifdef _WIN32
    static HANDLE hConsole = NULL;
    static COORD startCursorPos;
    const bool isTty = _isatty(_fileno(stdout)) != 0;
    if (first) {
        hConsole = GetStdHandle(STD_OUTPUT_HANDLE);
        CONSOLE_SCREEN_BUFFER_INFO csbi;
        GetConsoleScreenBufferInfo(hConsole, &csbi);
        startCursorPos = csbi.dwCursorPosition;
        first = false;
    } else {
        SetConsoleCursorPosition(hConsole, startCursorPos);
    }
    std::ostringstream frame;
    for (const auto& r : rows) frame << r << "\n";
    std::cout << frame.str() << std::flush;
    (void)isTty;
#else
    // Not a terminal (pipe / file): no escape codes, one compact line per update.
    if (!isatty(STDOUT_FILENO)) {
        std::ostringstream o;
        o << "[" << formatElapsedTime(elapsed) << "] "
          << std::fixed << std::setprecision(2) << mks << " Mkeys/s | checked "
          << checked << " | " << std::setprecision(4) << prog << " %\n";
        std::cout << o.str() << std::flush;
        return;
    }

    // Terminal width: a row longer than the terminal wraps onto a 2nd screen
    // line, so "move up N lines" lands in the wrong place and every redraw
    // stacks on top of the previous one. Truncate rows to fit.
    size_t cols = 80;
    struct winsize ws;
    if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 1) cols = ws.ws_col;
    const size_t maxw = cols - 1;

    std::string frame;
    if (first) {
        first = false;
    } else {
        frame += "\033[" + std::to_string(lines) + "A";   // back to first row
    }
    frame += "\033[?7l";                                   // autowrap off while drawing
    for (const auto& r : rows) {
        frame += "\r\033[2K";                              // column 0, erase whole line
        frame += (r.size() > maxw) ? r.substr(0, maxw) : r;
        frame += "\n";
    }
    frame += "\033[?7h";                                   // autowrap back on
    // single write: no interleaving with other threads / stderr mid-frame
    std::cout << frame << std::flush;
#endif
}


// ---------------------------------------------------------------------------
//  Random-start mode helpers
// ---------------------------------------------------------------------------
static constexpr int    DEFAULT_MAX_RUN    = 3;          // default for -x  (reject numbers with >= N equal hex chars in a row)
static constexpr unsigned long long MAX_REJECTS = 10000000ULL; // give up if -x rejects (almost) everything
static constexpr unsigned long long DEFAULT_SCAN_KEYS = 80000000ULL; // default for -k (keys scanned forward from each generated number)

static inline std::string toLowerStr(std::string s)
{
    for (auto& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

// true if s contains `n` or more identical characters in a row
static inline bool hasRepeatRun(const std::string& s, int n)
{
    int run = 1;
    for (size_t i = 1; i < s.size(); ++i) {
        run = (s[i] == s[i-1]) ? run + 1 : 1;
        if (run >= n) return true;
    }
    return (n <= 1 && !s.empty());
}

// ---- CSPRNG ----------------------------------------------------------------
// OS-provided cryptographically secure randomness only. There is deliberately
// NO fallback to a weaker generator: if the OS source fails, the program stops.
#ifdef _WIN32
extern "C" BOOLEAN NTAPI SystemFunction036(PVOID buffer, ULONG length);   // RtlGenRandom (advapi32)
#endif

static void csprngFill(uint8_t* buf, size_t n)
{
#ifdef _WIN32
    if (!SystemFunction036(buf, (ULONG)n)) {
        std::cerr << "CSPRNG failure (RtlGenRandom)\n"; std::exit(1);
    }
#else
    static FILE* f = std::fopen("/dev/urandom", "rb");
    if (!f) { std::cerr << "Cannot open /dev/urandom\n"; std::exit(1); }
    if (std::fread(buf, 1, n, f) != n) {
        std::cerr << "Cannot read /dev/urandom\n"; std::exit(1);
    }
#endif
}

// Uniform random Int in [lo, hi] (inclusive). Rejection sampling on the exact
// bit length of (hi - lo), so there is no modulo bias.
static Int randomInRange(const Int& lo, const Int& hi)
{
    Int span; span.Sub((Int*)&hi, (Int*)&lo);          // hi - lo
    const int bits = span.GetBitLength();
    Int r; r.SetInt32(0);
    if (bits > 0) {
        const int nbytes = (bits + 7) / 8;              // <= 32
        const int extra  = nbytes * 8 - bits;           // top bits to clear
        for (;;) {
            alignas(8) uint8_t buf[32];
            std::memset(buf, 0, sizeof(buf));
            csprngFill(buf + (32 - nbytes), (size_t)nbytes);
            buf[32 - nbytes] &= (uint8_t)(0xFFu >> extra);
            r.Set32Bytes(buf);                          // big-endian 32 bytes
            if (!r.IsGreater(&span)) break;
        }
    }
    Int out; out.Set((Int*)&lo); out.Add(&r);
    return out;
}

// lower-case hex of v, left-padded with zeros to `width` characters
static std::string hexPadded(const Int& v, size_t width)
{
    std::string h = toLowerStr(intToHex(v));
    if (h.size() < width) h.insert(0, width - h.size(), '0');
    return h;
}

// ---------------------------------------------------------------------------
//  Scanned-range bookkeeping ("<rangestart>-<rangeend>_scanned.txt")
//
//  NOTE on the file name: the user's own request used a colon
//  ("startrange:endrange.txt"), but ':' is not a legal character in a
//  filename on Windows (NTFS/FAT reserve it for drive letters), and this
//  codebase is built with MinGW. The file below uses '-' as the separator
//  in the NAME, while each LINE inside the file still records one range as
//  "starthex:endhex" exactly as requested, since ':' is fine inside file
//  content.
// ---------------------------------------------------------------------------
struct HexRange { Int lo, hi; };

static inline bool intEQ(const Int& a,const Int& b){ return !intGreater(a,b) && !intGreater(b,a); }
static inline bool intGE(const Int& a,const Int& b){ return !intGreater(b,a); }   // a >= b
static inline bool intLE(const Int& a,const Int& b){ return !intGreater(a,b); }   // a <= b

static std::string scannedRangesFilePath(const std::string& outerStart,const std::string& outerEnd)
{
    return toLowerStr(outerStart)+"-"+toLowerStr(outerEnd)+"_scanned.txt";
}

// One line per previously-scanned, nothing-found range: "starthex:endhex".
// Malformed lines are skipped rather than aborting the whole file.
static std::vector<HexRange> loadScannedRanges(const std::string& path)
{
    std::vector<HexRange> out;
    std::ifstream ifs(path);
    if(!ifs) return out;   // no file yet -> nothing scanned yet
    std::string line;
    while(std::getline(ifs,line)){
        size_t pos=line.find(':');
        if(pos==std::string::npos) continue;
        std::string a=line.substr(0,pos), b=line.substr(pos+1);
        if(a.empty()||b.empty()) continue;
        HexRange r;
        r.lo=hexToInt(toLowerStr(a));
        r.hi=hexToInt(toLowerStr(b));
        if(intGreater(r.lo,r.hi)) std::swap(r.lo,r.hi);
        out.push_back(r);
    }
    return out;
}

// Append one finished, nothing-found range to the file (flushed immediately,
// so a later crash / Ctrl-C does not lose ranges already fully checked).
static void appendScannedRange(const std::string& path,const std::string& startHex,const std::string& endHex)
{
    std::ofstream ofs(path, std::ios::app);
    if(ofs) ofs<<startHex<<":"<<endHex<<"\n";
    else std::cerr<<"\nCannot open "<<path<<" for writing!\n";
}

// Carefully compute the part of [cand.lo, cand.hi] NOT already covered by
// `covered` (which may itself contain overlapping/adjacent entries from
// separate runs). Returns the uncovered pieces, in increasing order, each
// clipped to exactly [cand.lo, cand.hi].
static std::vector<HexRange> subtractCovered(const HexRange& cand, std::vector<HexRange> covered)
{
    // keep only entries that actually touch the candidate range
    std::vector<HexRange> rel;
    for(const auto& c: covered){
        if(intGE(c.hi,cand.lo) && intLE(c.lo,cand.hi)) rel.push_back(c);
    }
    std::sort(rel.begin(), rel.end(), [](const HexRange& a,const HexRange& b){
        return intGreater(b.lo,a.lo);   // a.lo < b.lo
    });

    // merge overlapping / adjacent covered entries so the walk below is a
    // single clean pass (adjacent meaning next.lo <= cur.hi+1)
    std::vector<HexRange> merged;
    for(const auto& c: rel){
        if(!merged.empty()){
            Int curHiPlus1; curHiPlus1.Set(&merged.back().hi); curHiPlus1.AddOne();
            if(intLE(c.lo, curHiPlus1)){
                if(intGreater(c.hi, merged.back().hi)) merged.back().hi = c.hi;
                continue;
            }
        }
        merged.push_back(c);
    }

    std::vector<HexRange> gaps;
    Int cursor; cursor.Set((Int*)&cand.lo);
    for(const auto& m: merged){
        Int clipLo = intGreater(m.lo,cand.lo) ? m.lo : cand.lo;
        Int clipHi = intGreater(cand.hi,m.hi) ? m.hi : cand.hi;
        if(intGreater(clipLo,cursor)){
            Int gapHi; gapHi.Set(&clipLo); gapHi.SubOne();
            gaps.push_back({cursor, gapHi});
        }
        if(intGreater(clipHi,cursor) || intEQ(clipHi,cursor)){
            cursor.Set(&clipHi); cursor.AddOne();
        }
        if(intGreater(cursor,cand.hi)) break;   // fully covered to the end already
    }
    if(intLE(cursor,cand.hi)) gaps.push_back({cursor, cand.hi});
    return gaps;
}

struct ThreadRange { std::string startHex,endHex; };
static std::vector<ThreadRange> g_threadRanges;

int main(int argc, char* argv[])
{
    bool aOK=false, rOK=false, pOK=false, jOK=false, sOK=false;
    bool tOK=false,  denyOK=false;

    int  prefLenHex   = 0;
    uint64_t jumpSize = 0ULL;
    int  userThreads  = 0;     
    int  denyHexLen   = 0;   
    
    bool randomJumpMode = false;
    unsigned long long jumpAfterCount = 0ULL;

    int    maxRun    = DEFAULT_MAX_RUN;      // -x (0 = filter off)
    unsigned long long scanKeys = DEFAULT_SCAN_KEYS; // -k

    std::string targetAddress, rangeStr;
    std::vector<uint8_t> targetHash160;

    for(int i=1;i<argc;++i){
        if(!std::strcmp(argv[i],"-a") && i+1<argc){
            targetAddress=argv[++i]; aOK=true;
            targetHash160=P2PKHDecoder::getHash160(targetAddress);
        }
        else if(!std::strcmp(argv[i],"-r") && i+1<argc){
            rangeStr=argv[++i]; rOK=true;
        }
        else if(!std::strcmp(argv[i],"-p") && i+1<argc){
            prefLenHex=std::stoi(argv[++i]); pOK=true;
            if(prefLenHex<1||prefLenHex>40){
                std::cerr<<"-p must be 1-40\n"; return 1;
            }
        }
        else if(!std::strcmp(argv[i],"-j") && i+1<argc){
            jumpSize=std::stoull(argv[++i]); jOK=true;
            if(jumpSize==0){
                std::cerr<<"-j must be >0\n"; return 1;
            }
        }
        else if(!std::strcmp(argv[i],"-s")){
            sOK=true;
        }
        else if(!std::strcmp(argv[i],"-t") && i+1<argc){
            userThreads=std::stoi(argv[++i]); tOK=true;
            if(userThreads<1){
                std::cerr<<"-t must be >0\n"; return 1;
            }
        }
        else if(!std::strcmp(argv[i],"--public-deny") && i+1<argc){
            denyHexLen=std::stoi(argv[++i]); denyOK=true;
            if(denyHexLen<1||denyHexLen>64){
                std::cerr<<"--public-deny must be 1-64\n"; return 1;
            }
        }
        else if(!std::strcmp(argv[i],"-x") && i+1<argc){
            maxRun=std::stoi(argv[++i]);
            if(maxRun!=0 && maxRun<2){ std::cerr<<"-x must be 0 (off) or >= 2\n"; return 1; }
        }
        else if(!std::strcmp(argv[i],"-k") && i+1<argc){
            scanKeys=std::stoull(argv[++i]);
            if(scanKeys==0){ std::cerr<<"-k must be >= 1\n"; return 1; }
        }
        else if(!std::strcmp(argv[i],"-R") && i+1<argc){
            double m_count = std::stod(argv[++i]);
            if(m_count <= 0){
                std::cerr << "-R count must be > 0\n"; return 1;
            }
            jumpAfterCount = static_cast<unsigned long long>(m_count * 1000000);
            randomJumpMode = true;
        }
        else{
            printUsage(argv[0]); return 1;
        }
    }
    if(!aOK||!rOK){ printUsage(argv[0]); return 1; }
    if(jOK&&!pOK){ std::cerr<<"-j requires -p\n"; return 1; }
    if (randomJumpMode && !rOK) {
        std::cerr << "-R requires -r to define the search range.\n"; return 1;
    }

    std::cerr << "SIMD backend: " << kd_simd_name() << "\n";
    g_saveCandidates      = sOK;
    const bool partialEnabled  = pOK;
    const bool jumpEnabled     = jOK;
    const bool pubDenyEnabled  = denyOK;
    g_jumpSize                = jumpEnabled ? jumpSize : 0ULL;

    int hwThreads = omp_get_num_procs();
    int numCPUs   = tOK ? std::min(userThreads, hwThreads) : hwThreads;

    std::string targetHashHex = bytesToHex(targetHash160.data(),
                                           targetHash160.size());

    size_t colon=rangeStr.find(':');
    if(colon==std::string::npos){ std::cerr<<"Bad range\n"; return 1; }
    const std::string outerStart=rangeStr.substr(0,colon);
    const std::string outerEnd  =rangeStr.substr(colon+1);

    if(outerStart.size()!=outerEnd.size()){
        std::cerr<<"Range start/end must have the same number of hex characters\n";
        return 1;
    }
    if(outerStart.empty() || outerStart.size()>64){
        std::cerr<<"Range must be 1-64 hex characters\n"; return 1;
    }
    {
        const std::string s_=toLowerStr(outerStart), e_=toLowerStr(outerEnd);
        if(s_>e_){ std::cerr<<"Range start > end\n"; return 1; }
    }
    const size_t hexWidth = outerStart.size();
    const Int rangeLo = hexToInt(toLowerStr(outerStart));
    const Int rangeHi = hexToInt(toLowerStr(outerEnd));

    // seed the project's random generator once, with a fixed static seed.
    // This is the ONLY rseed() call in the program: nothing may reseed later
    // (the generator in Random.cpp is one global state shared by all threads).
    rseed(KD_FIXED_SEED);

    Secp256K1 secp; secp.Init();
    Int i512; i512.SetInt32(510);
    Point big512G=secp.ComputePublicKey(&i512);

    const std::string scannedFile = scannedRangesFilePath(outerStart, outerEnd);
    unsigned long long fullyCoveredStreak = 0;

    for(;;){   // ---- one iteration = one random start number / one 80M-key scan ----

    // 1) draw a full random hex number (CSPRNG) inside [start, end]
    // 2) -x rule: if it has MAX_RUN+ identical hex chars in a row, throw it away and draw again
    HexRange candRange;
    {
        unsigned long long rejects = 0;
        Int cand;
        std::string candHex;
        for(;;){
            cand    = randomInRange(rangeLo, rangeHi);
            candHex = hexPadded(cand, hexWidth);
            if(!(maxRun>0 && hasRepeatRun(candHex, maxRun))) break;
            if(++rejects >= MAX_REJECTS){
                std::cout<<"\n\nGave up after "<<MAX_REJECTS<<" numbers rejected by -x "<<maxRun
                         <<". The -x rule is too strict for this range.\n";
                return 0;
            }
        }
        candRange.lo = cand;
        Int last; last.Set(&cand);
        last.Add((uint64_t)(scanKeys - 1));
        if(intGreater(last, rangeHi)) last.Set((Int*)&rangeHi);   // never leave the range
        candRange.hi = last;
    }

    // 3) check the drawn range against everything already scanned-with-nothing-
    //    found, and scan only the part(s) that are not covered yet.
    std::vector<HexRange> gaps = subtractCovered(candRange, loadScannedRanges(scannedFile));
    if(gaps.empty()){
        if(++fullyCoveredStreak % 50 == 0){
            std::cout<<"\n"<<fullyCoveredStreak<<" draws in a row landed entirely inside "
                     <<scannedFile<<" (nothing left to scan there).\n";
        }
        continue;   // draw a new random number
    }
    fullyCoveredStreak = 0;

    for(const HexRange& gap : gaps){   // ---- scan each not-yet-covered piece of this draw ----
    std::string startHex = hexPadded(gap.lo, hexWidth);
    std::string endHex   = hexPadded(gap.hi, hexWidth);

        auto startBN=hexToBigNum(startHex), endBN=hexToBigNum(endHex);

        bool okRange=false;
        if(startBN.size() < endBN.size()) okRange=true;
        else if(startBN.size() == endBN.size()){
            for(int i=int(startBN.size())-1;i>=0;--i){
                if(startBN[i] < endBN[i]) { okRange = true; break; }
                if(startBN[i] > endBN[i]) { okRange = false; break; }
                if(i == 0) okRange = true;
            }
        }
        if(!okRange){ std::cerr<<"Range start > end\n"; return 1; }

        auto rangeSize=bigNumAdd(bigNumSubtract(endBN,startBN),
                                 singleElementVector(1ULL));
        long double totalRangeLD=hexStrToLongDouble(bigNumToHex(rangeSize));

        g_threadPrivateKeys.assign(numCPUs,"0");

        auto [chunk,remainder]=bigNumDivide(rangeSize,(uint64_t)numCPUs);
        if(chunk.empty()) chunk.push_back(0); 
        g_threadRanges.resize(numCPUs);
        std::vector<uint64_t> cur=startBN;
        for(int t=0;t<numCPUs;++t){
            auto chunk_to_add = chunk;
            if(t < int(remainder)) chunk_to_add = bigNumAdd(chunk_to_add, singleElementVector(1ULL));
        
            auto e = bigNumAdd(cur, chunk_to_add);
            e = bigNumSubtract(e, singleElementVector(1ULL));
        
            g_threadRanges[t].startHex=bigNumToHex(cur);
            g_threadRanges[t].endHex  =bigNumToHex(e);
        
            cur=bigNumAdd(e,singleElementVector(1ULL));
        }
        std::string displayRange=startHex+":"+endHex;

        unsigned long long globalChecked=0ULL;
        double             globalElapsed=0.0, mkeys=0.0;
        auto tStart   = std::chrono::high_resolution_clock::now();
        auto lastStat = tStart;
        auto lastSave = tStart;

        bool        matchFound=false;
        std::string foundPriv, foundPub, foundWIF;



    #pragma omp parallel num_threads(numCPUs) \
        shared(globalChecked,globalElapsed,mkeys,matchFound, \
               foundPriv,foundPub,foundWIF, \
               tStart,lastStat,lastSave,g_progressSaveCount, \
               g_threadPrivateKeys,g_candidatesFound,g_jumpsCount, \
               randomJumpMode, jumpAfterCount, g_randomJumps)
        {
            int tid=omp_get_thread_num();

            unsigned long long localCheckedSinceJump = 0;
            Int rangeStartInt, rangeEndInt, rangeSizeInt;

            if (randomJumpMode) {
                rangeStartInt = hexToInt(g_threadRanges[tid].startHex);
                rangeEndInt   = hexToInt(g_threadRanges[tid].endHex);
                rangeSizeInt.Sub(&rangeEndInt, &rangeStartInt);
                // No per-thread reseed here: the generator is one global state, so
                // reseeding from a thread would overwrite the fixed seed set in main.
            }

            Int priv = hexToInt(g_threadRanges[tid].startHex);
            const Int privEnd = hexToInt(g_threadRanges[tid].endHex);
            Point base=secp.ComputePublicKey(&priv);

            // plus[i]/minus[i] hold +-i*G for i=1..POINTS_BATCH_SIZE-1, used below to
            // reach base+i and base-i via the chord/slope formula. i=0 is deliberately
            // left unset here: Secp256K1::ComputePublicKey(0) has no valid 0*G to return
            // (GetByte() never finds a nonzero byte, so the function falls through to a
            // leftover GTable "dummy" entry) and the chord formula itself has no slope
            // for base+base or base+(-base) anyway. Offset 0 is just `base` and is
            // injected directly into ptBatch below instead of going through either path
            // -- see the "blind point" note at the two `for` loops further down.
            std::vector<Point> plus(POINTS_BATCH_SIZE), minus(POINTS_BATCH_SIZE);
            plus[0]=base; minus[0]=base;
            for(int i=1;i<POINTS_BATCH_SIZE;++i){
                Int t; t.SetInt32(i);
                Point p=secp.ComputePublicKey(&t);
                plus[i]=p; p.y.ModNeg(); minus[i]=p;
            }
            std::vector<Int>  deltaX(POINTS_BATCH_SIZE);
            IntGroup          modGrp(POINTS_BATCH_SIZE);

            const int fullBatch=2*POINTS_BATCH_SIZE;
            std::vector<Point> ptBatch(fullBatch);
            uint8_t pubKeys[HASH_BATCH_SIZE][33];
            uint8_t hashRes[HASH_BATCH_SIZE][20];
            int localCnt=0, idxArr[HASH_BATCH_SIZE];
            unsigned long long localChecked=0ULL;
            unsigned long long localJumps   =0ULL;
            unsigned long long loopCounter = 0;

            Int jumpInt;
            if(jumpEnabled){
                std::ostringstream oss; oss << std::hex << g_jumpSize;
                jumpInt = hexToInt(oss.str());
            }

            while(!matchFound){
                if (intGreater(priv, privEnd)) {
                    if (!randomJumpMode) {
                        break; 
                    } else {

                        localCheckedSinceJump = jumpAfterCount;
                    }
                }

                if (randomJumpMode && localCheckedSinceJump >= jumpAfterCount) {
                    Int randomOffset;
                    #pragma omp critical(random_gen)
                    {
                        randomOffset.Rand(&rangeSizeInt);
                    }
                    priv.Set(&rangeStartInt);
                    priv.Add(&randomOffset);
                    base = secp.ComputePublicKey(&priv);
                    localCheckedSinceJump = 0;
                    g_randomJumps++;
                    continue;
                }
          
                loopCounter++;

                if (loopCounter % 10000 == 1) {
                    #pragma omp critical(update_key_display)
                    {
                        g_threadPrivateKeys[tid]=padHexTo64(intToHex(priv));
                    }
                }

                // deltaX[0] = plus[0].x - base.x = 0 by construction (plus[0]==base).
                // That is the "blind point" case the chord formula can't divide through;
                // IntGroup::ModInv() now isolates it instead of letting it corrupt
                // deltaX[1..255] (see IntGroup.cpp).
                for(int i=0;i<POINTS_BATCH_SIZE;++i){
                    deltaX[i].ModSub(&plus[i].x,&base.x);
                }
                modGrp.Set(deltaX.data()); modGrp.ModInv();

                // Offset 0 is base itself -- inject it directly rather than running it
                // through the chord formula, which is undefined at deltaX==0.
                ptBatch[0]=base;
                for(int i=1;i<POINTS_BATCH_SIZE;++i){
                    Point r=base;
                    Int dY; dY.ModSub(&plus[i].y,&base.y);
                    Int k; k.ModMulK1(&dY,&deltaX[i]);
                    Int k2; k2.ModSquareK1(&k);
                    Int xNew; xNew.Set(&base.x); xNew.ModNeg(); xNew.ModAdd(&k2);
                    xNew.ModSub(&plus[i].x); r.x.Set(&xNew);
                    Int dx; dx.Set(&base.x); dx.ModSub(&r.x); dx.ModMulK1(&k);
                    r.y.ModNeg(); r.y.ModAdd(&dx);
                    ptBatch[i]=r;
                }
                // minus[0] is also base (offset -0 == offset +0): same point, same fix.
                ptBatch[POINTS_BATCH_SIZE]=base;
                for(int i=1;i<POINTS_BATCH_SIZE;++i){
                    Point r=base;
                    Int dY; dY.ModSub(&minus[i].y,&base.y);
                    Int k; k.ModMulK1(&dY,&deltaX[i]);
                    Int k2; k2.ModSquareK1(&k);
                    Int xNew; xNew.Set(&base.x); xNew.ModNeg(); xNew.ModAdd(&k2);
                    xNew.ModSub(&minus[i].x); r.x.Set(&xNew);
                    Int dx; dx.Set(&base.x); dx.ModSub(&r.x); dx.ModMulK1(&k);
                    r.y.ModNeg(); r.y.ModAdd(&dx);
                    ptBatch[POINTS_BATCH_SIZE+i]=r;
                }

#if KD_TEST_BASE_KEY
                // slot 0 / slot 256 would be priv+0 / priv-0 (see comment at KD_TEST_BASE_KEY)
                ptBatch[0]=base;
                ptBatch[POINTS_BATCH_SIZE]=base;
#endif

                unsigned int pendingJumps=0;

                for(int i=0;i<fullBatch;++i){
                    uint8_t tmpPub[33];
                    pointToCompressedBin(ptBatch[i], tmpPub);

                    if(pubDenyEnabled && isDeniedPub(tmpPub, denyHexLen)){
                        ++localChecked;      
                        if (randomJumpMode) ++localCheckedSinceJump; 
                        continue;             
                    }

                    std::memcpy(pubKeys[localCnt], tmpPub, 33);
                    idxArr[localCnt]=i;
                    ++localCnt;

                    if(localCnt==HASH_BATCH_SIZE){
                        computeHash160BatchBinSingle(localCnt,pubKeys,hashRes);
                        for(int j=0;j<HASH_BATCH_SIZE;++j){
                            const uint8_t* cand=hashRes[j];

                            bool prefixOK=true;
                            if(partialEnabled){
                                const int prefBytes  = prefLenHex/2;
                                const bool halfNibble= (prefLenHex&1);

                                if (prefBytes &&
                                    std::memcmp(cand,targetHash160.data(),prefBytes)!=0)
                                    prefixOK=false;

                                if(prefixOK && halfNibble){
                                    if ((cand[prefBytes] & 0xF0) !=
                                        (targetHash160[prefBytes] & 0xF0))
                                        prefixOK=false;
                                }
                                if(prefixOK){
                                    Int cPriv=priv;
                                    int idx=idxArr[j];
                                    if(idx<256){ Int off; off.SetInt32(idx); cPriv.Add(&off); }
                                    else       { Int off; off.SetInt32(idx-256); cPriv.Sub(&off); }

                                    appendCandidateToFile(
                                        padHexTo64(intToHex(cPriv)),
                                        pointToCompressedHex(ptBatch[idx]),
                                        bytesToHex(cand,20)
                                    );
                                    if(jumpEnabled) ++pendingJumps;
                                }
                            }

                            if(std::memcmp(cand,targetHash160.data(),20)==0){
    #pragma omp critical(full_match)
                                {
                                    if(!matchFound){
                                        matchFound=true;
                                        Int mPriv=priv;
                                        int idx=idxArr[j];
                                        if(idx<256){ Int off; off.SetInt32(idx); mPriv.Add(&off); }
                                        else       { Int off; off.SetInt32(idx-256); mPriv.Sub(&off); }
                                        foundPriv=padHexTo64(intToHex(mPriv));
                                        foundPub=pointToCompressedHex(ptBatch[idx]);
                                        foundWIF=P2PKHDecoder::compute_wif(foundPriv,true);
                                    }
                                }
    #pragma omp cancel parallel
                            }
                            ++localChecked;
                            if (randomJumpMode) ++localCheckedSinceJump; 
                        }
                        localCnt=0;
                    }
                } 

                if(jumpEnabled && pendingJumps>0){
                    for(unsigned int pj=0; pj<pendingJumps; ++pj)
                        priv.Add(&jumpInt);   
                    base = secp.ComputePublicKey(&priv);
                    unsigned long long skipped = static_cast<unsigned long long>(pendingJumps) * g_jumpSize;
                    localChecked += skipped;
                    if(randomJumpMode) localCheckedSinceJump += skipped;
                    localJumps   += pendingJumps;
                    #pragma omp atomic
                    g_jumpsCount += pendingJumps;
                    pendingJumps  = 0;
                }

                {
                    Int step; step.SetInt32(fullBatch-2);
                    priv.Add(&step);
                    base=secp.AddDirect(base,big512G);
                }
            
                auto now=std::chrono::high_resolution_clock::now();
                if(std::chrono::duration<double>(now-lastStat).count() >= STATUS_INTERVAL_SEC)
                {
                    unsigned long long currentLocalChecked = 0;
                    #pragma omp atomic capture
                    {
                        currentLocalChecked = localChecked;
                        localChecked = 0;
                    }
                    #pragma omp atomic
                    globalChecked += currentLocalChecked;

                    #pragma omp master
                    {
                        if(std::chrono::duration<double>(now-lastStat).count() >= STATUS_INTERVAL_SEC) {
                            globalElapsed = std::chrono::duration<double>(now - tStart).count();
                            mkeys = (globalElapsed > 0) ? globalChecked/globalElapsed/1e6 : 0.0;
                            long double prog = totalRangeLD>0.0L
                                ? (static_cast<long double>(globalChecked)/totalRangeLD*100.0L)
                                : 0.0L;

                            printStats(numCPUs,targetAddress,targetHashHex,displayRange,
                                    mkeys,globalChecked,globalElapsed,
                                    g_progressSaveCount,prog,
                                    partialEnabled,g_candidatesFound,
                                    jumpEnabled,g_jumpsCount,
                                    randomJumpMode, g_randomJumps.load()); 
                            lastStat=now;
                        }
                    }
                }
                if(std::chrono::duration<double>(now-lastSave).count() >= SAVE_PROGRESS_INTERVAL)
                {
                    #pragma omp master
                    {
                        if(std::chrono::duration<double>(now-lastSave).count() >= SAVE_PROGRESS_INTERVAL) {
                            g_progressSaveCount++;
                            auto nowSave=std::chrono::high_resolution_clock::now();
                            double sinceStart=
                                std::chrono::duration<double>(nowSave - tStart).count();
                        
                            std::vector<std::string> currentKeys(numCPUs);
                            #pragma omp critical(update_key_display)
                            {
                                currentKeys = g_threadPrivateKeys;
                            }

                            std::ostringstream oss;
                            oss<<"Progress Save #"<<g_progressSaveCount
                            <<" at "<<sinceStart<<" sec: "
                            <<"TotalChecked="<<globalChecked<<", " 
                            <<"ElapsedTime="<<formatElapsedTime(globalElapsed)<<", "
                            <<"Mkeys/s="<<std::fixed<<std::setprecision(2)
                                        <<mkeys<<"\n";
                            for(int k=0;k<numCPUs;++k){
                                oss<<"Thread Key "<<k<<": "<<currentKeys[k]<<"\n";
                            }
                            saveProgressToFile(oss.str());
                            lastSave=now;
                        }
                    }
                }
            } 
    #pragma omp atomic
            globalChecked += localChecked;
        }
    
        auto tEnd = std::chrono::high_resolution_clock::now();
        globalElapsed = std::chrono::duration<double>(tEnd - tStart).count();
        mkeys = (globalElapsed > 0) ? globalChecked / globalElapsed / 1e6 : 0.0;
        long double prog = matchFound ? (static_cast<long double>(globalChecked) / totalRangeLD * 100.0L) : 100.0L;

        printStats(numCPUs,targetAddress,targetHashHex,displayRange, mkeys,globalChecked,globalElapsed, g_progressSaveCount,prog, partialEnabled,g_candidatesFound, jumpEnabled,g_jumpsCount, randomJumpMode, g_randomJumps.load());
        if(!matchFound){
            appendScannedRange(scannedFile, startHex, endHex);
            continue;   // scan the next not-yet-covered piece of this draw (if any), else draw a new number
        }

        {
            std::ofstream ofs("foundkeys.txt", std::ios::app);
            if(ofs){
                ofs<<"Private Key           : "<<foundPriv<<"\n"
                   <<"WIF                   : "<<foundWIF<<"\n"
                   <<"Compressed Public Key : "<<foundPub<<"\n"
                   <<"Address               : "<<targetAddress<<"\n\n";
            } else {
                std::cerr<<"\nCannot open foundkeys.txt for writing!\n";
            }
        }

        std::cout << "\n\n";
        std::cout<<"================== Gong Xi Fa Cai ! ==================\n"
                 <<"Private Key   : "<<foundPriv<<"\n"
                 <<"Public Key    : "<<foundPub<<"\n"
                 <<"WIF           : "<<foundWIF<<"\n"
                 <<"P2PKH Address : "<<targetAddress<<"\n"
                 <<"Saved to foundkeys.txt\n";
        return 0;
    }   // end for(gap : gaps)
    }   // end for(;;)

}
