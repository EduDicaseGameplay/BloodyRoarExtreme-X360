// v44: native versions of the title's hottest small functions, from the v43p per function profile of a heavy fight
// (Stage 3 Freeway, Yugo x Shenlong, 20053 samples of the title's thread, prof_mark.py):
//   sub_000E3930 _ftol2 2.7%, sub_000336C0 1.2%, sub_00033730 1.1%, sub_0001BE00 0.9%, sub_000338C0 0.5%.
// Recompiled, each float of them goes through memory between the integer and the float or vector registers, a
// load-hit-store on the Xenon every time. These do the same arithmetic in registers, in the same order.
//
// Each one checks itself, as the JSRF port's native ADX decoder did (KNOWN_ISSUES JSRF-24): for its first kCheck calls
// it runs the recompiled function, keeps what it produced, puts back the memory it wrote, runs the native version and
// compares registers, x87 stack and memory written. Any difference turns that native version off for the rest of the
// run (the recompiled one runs from then on) and is logged; after kCheck calls the log says how many were compared.
#include "cpu/x86_ops.h"
#include "core/log.h"

#include <string.h>
#include <vectorintrinsics.h>

namespace {

const uint32_t kCheck = 20000;  // calls compared, per function

struct Check {
    const char* name;
    uint32_t calls;
    bool off;
};

void Report(Check& c, bool same, const char* what) {
    if (!same) {
        c.off = true;
        LOGE("native: %s differs from the recompiled function at call %u (%s): native version off", c.name, c.calls, what);
        return;
    }
    if (++c.calls == kCheck) LOGI("native: %s equal to the recompiled function in %u calls, native version on", c.name, kCheck);
}

inline bool SameBits(double a, double b) { return memcmp(&a, &b, sizeof(a)) == 0; }

__declspec(align(16)) const uint32_t kLeWords[4] = {0x03020100u, 0x07060504u, 0x0B0A0908u, 0x0F0E0D0Cu};
__declspec(align(16)) const float kOneW[4] = {0.0f, 0.0f, 0.0f, 1.0f};
__declspec(align(16)) const uint32_t kXyz[4] = {0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0};

// 16 guest bytes, any alignment, as four floats (lane i = float i)
inline __vector4 LoadLe(const uint8_t* p, __vector4 swap) {
    return __vperm(__vor(__lvlx(p, 0), __lvrx(p, 16)), __vzero(), swap);
}
// three floats at p: the fourth lane is zero; reads only those 12 bytes when they sit in one 16 byte block
inline __vector4 LoadLe3(const uint8_t* p, __vector4 swap) {
    __vector4 v = (reinterpret_cast<uintptr_t>(p) & 15) <= 4 ? __lvlx(p, 0) : __vor(__lvlx(p, 0), __lvrx(p, 16));
    return __vand(__vperm(v, __vzero(), swap), __lvx(kXyz, 0));
}
// the guest float (little endian) of lane k of v, at p, 4 byte aligned
inline void StoreLane(uint8_t* p, __vector4 v, int k, __vector4 swap) {
    const __vector4 s = __vperm(v, __vzero(), swap);
    __stvewx(k == 0 ? __vspltw(s, 0) : k == 1 ? __vspltw(s, 1) : k == 2 ? __vspltw(s, 2) : __vspltw(s, 3), p, 0);
}
// 16 bytes at p, any alignment
inline void Store16(uint8_t* p, __vector4 v, __vector4 swap) {
    v = __vperm(v, __vzero(), swap);
    __stvlx(v, p, 0);
    __stvrx(v, p, 16);
}

// ---------------------------------------------------------------------------------------------------------------
// sub_000E3930: MSVC's _ftol2. st0 (popped) to a 64 bit integer, truncated, in edx:eax. fistp rounds by the control
// word, then the difference from the original, as a float, moves the result one toward zero when needed. ecx keeps
// that difference's bits (as the original leaves it). Called from 547 places.
Check g_ftol = {"_ftol2 (sub_000E3930)", 0, false};

void Ftol2(X86Context& ctx) {
    const uint32_t t = ctx.top & 7;
    const double v = ctx.st[t];
    union {
        float f;
        uint32_t u;
    } c;
    c.f = float(v);  // fld st0; fst dword [esp+0x18]
    const uint32_t vbits = c.u;
    const int64_t r = x87_to_i64(ctx, v);  // fistp qword [esp+0x10]
    const double rd = double(r);           // fild qword [esp+0x10]
    const uint32_t lo = uint32_t(uint64_t(r)), hi = uint32_t(uint64_t(r) >> 32);
    uint32_t eax = lo, edx = vbits, ecx = ctx.ecx;
    bool whole = false;
    if (lo == 0) {
        edx = hi;
        whole = (edx & 0x7FFFFFFFu) == 0;  // zero, or the integer indefinite
    }
    if (!whole) {
        const double diff = x87_prec(ctx, v - rd);  // fsubp st1, st0
        ctx.st[t] = diff;
        c.f = float(diff);  // fstp dword [esp]
        ecx = c.u;
        if (int32_t(edx) < 0) {
            ecx ^= 0x80000000u;
            const uint64_t s = uint64_t(ecx) + 0x7FFFFFFFu;  // add ecx, 0x7FFFFFFF
            ecx = uint32_t(s);
            const uint64_t s2 = uint64_t(lo) + uint32_t(s >> 32);  // adc eax, 0
            eax = uint32_t(s2);
            edx = hi + uint32_t(s2 >> 32);  // mov edx, [esp+0x14]; adc edx, 0
        } else {
            const uint64_t s = uint64_t(ecx) + 0x7FFFFFFFu;
            ecx = uint32_t(s);
            const uint32_t cf = uint32_t(s >> 32);
            eax = lo - cf;  // sbb eax, 0
            edx = hi - uint32_t(lo < cf);  // mov edx, [esp+0x14]; sbb edx, 0
        }
    }
    ctx.top = (t + 1) & 7;
    ctx.eax = eax;
    ctx.edx = edx;
    ctx.ecx = ecx;
    ctx.esp += 4;
}

}  // namespace

extern "C" void __imp__sub_000E3930(X86Context& ctx, uint8_t* base);
X86_FUNC(sub_000E3930) {
    if (g_ftol.off) {
        __imp__sub_000E3930(ctx, base);
        return;
    }
    if (g_ftol.calls < kCheck) {
        const X86Context in = ctx;
        __imp__sub_000E3930(ctx, base);
        const X86Context want = ctx;
        ctx = in;
        Ftol2(ctx);
        const uint32_t t = in.top & 7;
        const bool same = want.eax == ctx.eax && want.edx == ctx.edx && want.ecx == ctx.ecx && want.esp == ctx.esp &&
                          want.ebp == ctx.ebp && want.top == ctx.top && SameBits(want.st[t], ctx.st[t]) &&
                          SameBits(want.st[(t + 7) & 7], ctx.st[(t + 7) & 7]);
        if (!same) {
            LOGE("native: _ftol2 of %.17g: recompiled eax %08X edx %08X ecx %08X, native eax %08X edx %08X ecx %08X",
                 in.st[t], want.eax, want.edx, want.ecx, ctx.eax, ctx.edx, ctx.ecx);
            ctx = want;  // keep the recompiled result
        }
        Report(g_ftol, same, "registers or x87 stack");
        return;
    }
    Ftol2(ctx);
}

namespace {

// ---------------------------------------------------------------------------------------------------------------
// sub_000336C0(m, v, out) and sub_00033730(m, v, out): out[r] = (v0*m[4r] + v1*m[4r+1]) + (v2*m[4r+2] + m[4r+3])
// for r = 0..2, the point v through the 3x4 matrix m (sub_000336C0), or without the last column (sub_00033730:
// (v0*m[4r] + v1*m[4r+1]) + v2*m[4r+2]). SSE in the original: mulps, then addps, single precision; vmulfp and vaddfp
// here, not fused, in the same order. Leaves ecx = v, edx = out as the original does; eax and the stack as they were.
Check g_xpoint = {"point transform (sub_000336C0)", 0, false};
Check g_xvec = {"vector transform (sub_00033730)", 0, false};

template <bool kPoint>
bool Transform(X86Context& ctx, uint8_t* base) {
    const uint32_t rm = X86_MEM32(ctx.esp + 4), rv = X86_MEM32(ctx.esp + 8), rout = X86_MEM32(ctx.esp + 12);
    // the output is written by 4 byte words below; v is read 16 bytes at a time, so not in the last bytes of a page
    if ((rout & 3) || (rv & 0xFFF) > 0xFF0) return false;
    const __vector4 swap = __lvx(kLeWords, 0);
    const uint8_t* m = X86_ADDR(rm);
    // v0, v1, v2 and then 1.0 for the translation column (m[4r+3] * 1.0 is m[4r+3] exactly)
    const __vector4 v = __vor(LoadLe3(X86_ADDR(rv), swap), kPoint ? __lvx(kOneW, 0) : __vzero());
    __vector4 res[3];
    for (int r = 0; r < 3; r++) {
        __vector4 p = __vmulfp(LoadLe(m + r * 16, swap), v);  // lanes: v0*m0, v1*m1, v2*m2, m3 (or 0)
        if (!kPoint) p = __vand(p, __lvx(kXyz, 0));
        const __vector4 s = __vaddfp(p, __vsldoi(p, p, 4));  // lane 0: p0 + p1, lane 2: p2 + p3
        res[r] = kPoint ? __vaddfp(s, __vsldoi(s, s, 8))     // (p0 + p1) + (p2 + p3)
                        : __vaddfp(s, __vsldoi(p, p, 8));    // (p0 + p1) + p2
    }
    uint8_t* out = X86_ADDR(rout);
    for (int r = 0; r < 3; r++) StoreLane(out + r * 4, res[r], 0, swap);
    ctx.ecx = rv;
    ctx.edx = rout;
    ctx.esp += 4;
    return true;
}

// sub_0001BE00(s, a, b, out): out[i] = a[i] * s + b[i], i = 0..11 (mulps then addps). eax = a, ecx = b, edx = out.
Check g_madd = {"scale and add (sub_0001BE00)", 0, false};

void ScaleAdd(X86Context& ctx, uint8_t* base) {
    const uint32_t rs = ctx.esp + 4, ra = X86_MEM32(ctx.esp + 8), rb = X86_MEM32(ctx.esp + 12), rout = X86_MEM32(ctx.esp + 16);
    const __vector4 swap = __lvx(kLeWords, 0);
    const __vector4 s = __vspltw(LoadLe(X86_ADDR(rs), swap), 0);
    const uint8_t* a = X86_ADDR(ra);
    const uint8_t* b = X86_ADDR(rb);
    // all of a and b first, as the original reads each row before writing it and out may be a or b
    __vector4 r[3];
    for (int k = 0; k < 3; k++) r[k] = __vaddfp(__vmulfp(LoadLe(a + k * 16, swap), s), LoadLe(b + k * 16, swap));
    uint8_t* out = X86_ADDR(rout);
    for (int k = 0; k < 3; k++) Store16(out + k * 16, r[k], swap);
    ctx.eax = ra;
    ctx.ecx = rb;
    ctx.edx = rout;
    ctx.esp += 4;
}

// sub_000338C0(v): the length of the 3 float vector v, sqrt((v0*v0 + v1*v1) + v2*v2) in single precision, pushed
// on the x87 stack (fld of the float). edx = v; ecx is pushed and popped, eax untouched.
Check g_len = {"vector length (sub_000338C0)", 0, false};

bool Length(X86Context& ctx, uint8_t* base) {
    const uint32_t rv = X86_MEM32(ctx.esp + 4);
    if ((rv & 0xFFF) > 0xFF0) return false;  // v is read 16 bytes at a time
    const __vector4 swap = __lvx(kLeWords, 0);
    const __vector4 v = LoadLe3(X86_ADDR(rv), swap);
    const __vector4 p = __vmulfp(v, v);
    const __vector4 sum = __vaddfp(__vaddfp(p, __vsldoi(p, p, 4)), __vsldoi(p, p, 8));  // (p0 + p1) + p2
    __declspec(align(16)) float f[4];
    __stvx(sum, f, 0);
    const float len = __fsqrts(f[0]);
    ctx.top = (ctx.top - 1) & 7;
    ctx.st[ctx.top] = double(len);
    ctx.edx = rv;
    ctx.esp += 4;
    return true;
}

// runs the recompiled function, then the native one on the same input, and compares; out/len: the guest bytes written
template <class F>
void Checked(Check& c, X86Context& ctx, uint8_t* base, void (*orig)(X86Context&, uint8_t*), uint32_t out, uint32_t len,
             F native) {
    uint8_t before[48], want[48];
    if (len) memcpy(before, X86_ADDR(out), len);
    const X86Context in = ctx;
    orig(ctx, base);
    const X86Context got = ctx;
    if (len) {
        memcpy(want, X86_ADDR(out), len);
        memcpy(X86_ADDR(out), before, len);
    }
    ctx = in;
    if (!native(ctx, base)) {  // a case the native version leaves to the recompiled one
        ctx = got;
        if (len) memcpy(X86_ADDR(out), want, len);
        return;
    }
    const uint32_t t = got.top & 7;
    bool same = got.eax == ctx.eax && got.ecx == ctx.ecx && got.edx == ctx.edx && got.esp == ctx.esp &&
                got.ebx == ctx.ebx && got.ebp == ctx.ebp && got.esi == ctx.esi && got.edi == ctx.edi &&
                got.top == ctx.top && SameBits(got.st[t], ctx.st[t]);
    if (len && memcmp(want, X86_ADDR(out), len) != 0) same = false;
    if (!same) {
        LOGE("native: %s at call %u: recompiled %08X %08X %08X, native %08X %08X %08X", c.name, c.calls,
             len ? _byteswap_ulong(*reinterpret_cast<uint32_t*>(want)) : got.eax,
             len > 4 ? _byteswap_ulong(*reinterpret_cast<uint32_t*>(want + 4)) : got.edx,
             len > 8 ? _byteswap_ulong(*reinterpret_cast<uint32_t*>(want + 8)) : uint32_t(got.top),
             len ? _byteswap_ulong(*reinterpret_cast<uint32_t*>(X86_ADDR(out))) : ctx.eax,
             len > 4 ? _byteswap_ulong(*reinterpret_cast<uint32_t*>(X86_ADDR(out) + 4)) : ctx.edx,
             len > 8 ? _byteswap_ulong(*reinterpret_cast<uint32_t*>(X86_ADDR(out) + 8)) : uint32_t(ctx.top));
        ctx = got;  // keep the recompiled result
        if (len) memcpy(X86_ADDR(out), want, len);
    }
    Report(c, same, len ? "memory written or registers" : "registers or x87 stack");
}

bool PointNative(X86Context& ctx, uint8_t* base) { return Transform<true>(ctx, base); }
bool VecNative(X86Context& ctx, uint8_t* base) { return Transform<false>(ctx, base); }
bool ScaleAddNative(X86Context& ctx, uint8_t* base) {
    ScaleAdd(ctx, base);
    return true;
}
bool LengthNative(X86Context& ctx, uint8_t* base) { return Length(ctx, base); }

}  // namespace

extern "C" void __imp__sub_000336C0(X86Context& ctx, uint8_t* base);
X86_FUNC(sub_000336C0) {
    if (!g_xpoint.off && g_xpoint.calls >= kCheck && Transform<true>(ctx, base)) return;
    if (!g_xpoint.off && g_xpoint.calls < kCheck) {
        Checked(g_xpoint, ctx, base, __imp__sub_000336C0, X86_MEM32(ctx.esp + 12), 12, PointNative);
        return;
    }
    __imp__sub_000336C0(ctx, base);
}

extern "C" void __imp__sub_00033730(X86Context& ctx, uint8_t* base);
X86_FUNC(sub_00033730) {
    if (!g_xvec.off && g_xvec.calls >= kCheck && Transform<false>(ctx, base)) return;
    if (!g_xvec.off && g_xvec.calls < kCheck) {
        Checked(g_xvec, ctx, base, __imp__sub_00033730, X86_MEM32(ctx.esp + 12), 12, VecNative);
        return;
    }
    __imp__sub_00033730(ctx, base);
}

extern "C" void __imp__sub_0001BE00(X86Context& ctx, uint8_t* base);
X86_FUNC(sub_0001BE00) {
    if (!g_madd.off && g_madd.calls >= kCheck) {
        ScaleAdd(ctx, base);
        return;
    }
    if (!g_madd.off) {
        Checked(g_madd, ctx, base, __imp__sub_0001BE00, X86_MEM32(ctx.esp + 16), 48, ScaleAddNative);
        return;
    }
    __imp__sub_0001BE00(ctx, base);
}

extern "C" void __imp__sub_000338C0(X86Context& ctx, uint8_t* base);
X86_FUNC(sub_000338C0) {
    if (!g_len.off && g_len.calls >= kCheck && Length(ctx, base)) return;
    if (!g_len.off && g_len.calls >= kCheck) {
        __imp__sub_000338C0(ctx, base);
        return;
    }
    if (!g_len.off) {
        Checked(g_len, ctx, base, __imp__sub_000338C0, 0, 0, LengthNative);
        return;
    }
    __imp__sub_000338C0(ctx, base);
}
