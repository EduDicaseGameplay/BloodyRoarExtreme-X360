// Hooks for default.xbe. A strong definition replaces the recompiled function at that address.
#include "cpu/x86_ops.h"
#include "core/log.h"

#include <vectorintrinsics.h>

#include "gpu/backend.h"
#include "kernel/kernel.h"

// The title advances one step per frame and assumes 60 of them a second: below 60 fps it runs in slow motion (v28 video:
// the round timer at 0.4 of real time at 24 fps). The frame skip below keeps the steps' rate by not showing some.
//   1 (the default): a step behind schedule still runs all its code, its draws and its swap are dropped. 2: also skips
//   sub_000794E0, the scene and the HUD (v33 log: sub_000791D0 holds 1846 of the draws and 20 ms; if nothing but drawing is
//   in there), two steps in a row at most. 0: off. The right stick pressed in cycles them. Only in the fight loop,
//   sub_0007C9E0. (v32 log: the task lists hold no draws, they are the title's logic, so they always run.)
// The same hooks time the frame's parts and each task, logged every 5 s.
namespace {
const uint32_t kTasks = 0x9C0EC0;     // the task lists, 16 bytes each: first node at +0; a node: next +0, function +8, data +0x10
const int64_t kTbPerSec = 50000000;   // time base (logged by the renderer: 49999980)
const int64_t kStepTb = kTbPerSec / 60;
volatile int g_fs_mode = 2;
bool g_in_fight = false;
int g_skip_run = 0;  // steps in a row not shown
int64_t g_schedule = 0;
// the frame's parts, time base ticks and draws since the last log
enum { kPartLogic, kPartScene, kPartLate, kPartSwap, kPartTop, kPartPre, kPartBegin, kPartCamera, kPartAfter, kParts };
int64_t g_part_tb[kParts];
uint32_t g_part_draws[kParts];
struct TaskStat {
    uint32_t fn, draws, list;
    int64_t tb;
};
TaskStat g_task[96];
uint32_t g_task_n = 0, g_steps = 0, g_shown = 0, g_late_steps = 0, g_skipped = 0;
int64_t g_log_at = 0, g_step_start = 0, g_shown_tb = 0, g_skipped_tb = 0;

inline int64_t Tb() { return int64_t(__mftb()); }

TaskStat* TaskFor(uint32_t fn, uint32_t list) {
    for (uint32_t i = 0; i < g_task_n; i++)
        if (g_task[i].fn == fn && g_task[i].list == list) return &g_task[i];
    if (g_task_n == sizeof(g_task) / sizeof(g_task[0])) return NULL;
    TaskStat& t = g_task[g_task_n++];
    t.fn = fn;
    t.list = list;
    t.draws = 0;
    t.tb = 0;
    return &t;
}

void LogFrameParts() {
    const double ms = g_steps ? 1000.0 / (double(kTbPerSec) * g_steps) : 0, per = g_steps ? 1.0 / g_steps : 0;
    LOGI("game: frame skip mode %d, in 5 s %u steps, %u shown, %u behind schedule. Per step: lists 0-4 %.2f ms (%.0f draws), scene %.2f ms "
         "(%.0f), lists 5-24 %.2f ms (%.0f), lists 25-29 %.2f ms (%.0f), step %.2f ms",
         g_fs_mode, g_steps, g_shown, g_late_steps, double(g_part_tb[kPartLogic]) * ms, g_part_draws[kPartLogic] * per, double(g_part_tb[kPartScene]) * ms,
         g_part_draws[kPartScene] * per, double(g_part_tb[kPartLate]) * ms, g_part_draws[kPartLate] * per, double(g_part_tb[kPartSwap]) * ms,
         g_part_draws[kPartSwap] * per, double(g_part_tb[kPartTop]) * ms);
    LOGI("game: loop per step: 78D70 %.2f ms (%.0f draws), 791D0 %.2f ms (%.0f), 7B7E0 %.2f ms (%.0f), 7BF50 %.2f ms (%.0f); a step shown %.2f ms, "
         "a step skipped %.2f ms",
         double(g_part_tb[kPartPre]) * ms, g_part_draws[kPartPre] * per, double(g_part_tb[kPartBegin]) * ms, g_part_draws[kPartBegin] * per,
         double(g_part_tb[kPartCamera]) * ms, g_part_draws[kPartCamera] * per, double(g_part_tb[kPartAfter]) * ms, g_part_draws[kPartAfter] * per,
         g_shown ? double(g_shown_tb) * 1000.0 / kTbPerSec / g_shown : 0, g_skipped ? double(g_skipped_tb) * 1000.0 / kTbPerSec / g_skipped : 0);
    // the costliest tasks
    for (int shown = 0; shown < 12; shown++) {
        TaskStat* best = NULL;
        for (uint32_t i = 0; i < g_task_n; i++)
            if (g_task[i].tb > 0 && (!best || g_task[i].tb > best->tb)) best = &g_task[i];
        if (!best) break;
        LOGI("game:   list %u task %08X %.2f ms, %.0f draws", best->list, best->fn, double(best->tb) * ms, best->draws * per);
        best->tb = 0;
    }
    g_task_n = 0;
    g_steps = g_shown = g_late_steps = g_skipped = 0;
    g_shown_tb = g_skipped_tb = 0;
    memset(g_part_tb, 0, sizeof(g_part_tb));
    memset(g_part_draws, 0, sizeof(g_part_draws));
}
}  // namespace

namespace game {
void CycleFrameSkip() {
    g_fs_mode = (g_fs_mode + 1) % 3;
    LOGI("game: frame skip mode now %d", g_fs_mode);
}
}  // namespace game

// sub_0007BE80(first, end): runs the tasks of those lists. The same walk as the original, timed task by task.
extern "C" void __imp__sub_0007BE80(X86Context& ctx, uint8_t* base);
X86_FUNC(sub_0007BE80) {
    const int32_t first = int32_t(uint32_t(X86_MEM32(ctx.esp + 4))), end = int32_t(uint32_t(X86_MEM32(ctx.esp + 8)));
    const int part = first == 0 ? kPartLogic : first == 5 ? kPartLate : kPartSwap;
    const int64_t t0 = Tb();
    const uint32_t d0 = gpu::g_draws_asked;
    for (int32_t list = first; list < end; list++) {
        uint32_t node = X86_MEM32(kTasks + uint32_t(list) * 16);
        uint32_t fn = X86_MEM32(node + 8);
        while (fn) {
            const int64_t ta = Tb();
            const uint32_t da = gpu::g_draws_asked;
            X86_PUSH32(0u);
            X86_PUSH32(node + 0x10);
            X86_PUSH32(0x7BEB8u);
            x86_icall(ctx, base, fn);
            ctx.esp += 8;
            if (TaskStat* t = TaskFor(fn, uint32_t(list))) {
                t->tb += Tb() - ta;
                t->draws += gpu::g_draws_asked - da;
            }
            node = X86_MEM32(node);
            fn = X86_MEM32(node + 8);
        }
    }
    g_part_tb[part] += Tb() - t0;
    g_part_draws[part] += gpu::g_draws_asked - d0;
    ctx.eax = 0;
    ctx.esp += 4;
}

// the rest of the fight loop's calls, timed: where the title's draws come from
#define TIMED_PART(addr, part)                                       \
    extern "C" void __imp__sub_##addr(X86Context& ctx, uint8_t* base); \
    X86_FUNC(sub_##addr) {                                           \
        const int64_t t0 = Tb();                                     \
        const uint32_t d0 = gpu::g_draws_asked;                      \
        __imp__sub_##addr(ctx, base);                                \
        g_part_tb[part] += Tb() - t0;                                \
        g_part_draws[part] += gpu::g_draws_asked - d0;               \
    }
TIMED_PART(00078D70, kPartPre)
TIMED_PART(000791D0, kPartBegin)
TIMED_PART(0007B7E0, kPartCamera)
TIMED_PART(0007BF50, kPartAfter)

// sub_000794E0: the scene and the HUD
extern "C" void __imp__sub_000794E0(X86Context& ctx, uint8_t* base);
X86_FUNC(sub_000794E0) {
    if (gpu::g_skip_frame && g_fs_mode == 2 && g_in_fight) {
        ctx.esp += 4;
        return;
    }
    __imp__sub_000794E0(ctx, base);
}

// sub_000274B0: between the first two groups of lists in every loop
extern "C" void __imp__sub_000274B0(X86Context& ctx, uint8_t* base);
X86_FUNC(sub_000274B0) {
    const int64_t t0 = Tb();
    const uint32_t d0 = gpu::g_draws_asked;
    __imp__sub_000274B0(ctx, base);
    g_part_tb[kPartScene] += Tb() - t0;
    g_part_draws[kPartScene] += gpu::g_draws_asked - d0;
}

// the fight's loop
extern "C" void __imp__sub_0007C9E0(X86Context& ctx, uint8_t* base);
X86_FUNC(sub_0007C9E0) {
    g_in_fight = true;
    g_schedule = 0;
    __imp__sub_0007C9E0(ctx, base);
    g_in_fight = false;
    gpu::g_skip_frame = false;
}

// sub_00026C60: the swap at the end of a step. The next step is not shown when this one ended a step or more behind
// schedule, one in a row at most; the frames shown wait for the vertical blank in the renderer, which holds the pace.
extern "C" void __imp__sub_00026C60(X86Context& ctx, uint8_t* base);
X86_FUNC(sub_00026C60) {
    const bool skipped = gpu::g_skip_frame;
    if (skipped) {
        ctx.esp += 4;  // no swap: the buffers stay as they are
    } else {
        __imp__sub_00026C60(ctx, base);
        g_shown++;
    }
    const int64_t now = Tb();
    g_steps++;
    if (g_step_start) {
        g_part_tb[kPartTop] += now - g_step_start;
        if (skipped) {
            g_skipped_tb += now - g_step_start;
            g_skipped++;
        } else {
            g_shown_tb += now - g_step_start;
        }
    }
    g_step_start = now;
    bool next = false;
    if (g_in_fight && g_fs_mode) {
        g_schedule = g_schedule ? g_schedule + kStepTb : now;
        int64_t late = now - g_schedule;
        // a stall (a load, a capture) is not caught up
        if (late > kTbPerSec / 5) {
            g_schedule = now;
            late = 0;
        }
        if (late < -kStepTb) g_schedule = now;
        if (late >= kStepTb) g_late_steps++;
        g_skip_run = skipped ? g_skip_run + 1 : 0;
        next = late >= kStepTb && g_skip_run < (g_fs_mode == 2 ? 2 : 1);
    }
    gpu::g_skip_frame = next;
    if (!g_log_at) g_log_at = now + kTbPerSec * 5;
    if (now >= g_log_at) {
        g_log_at = now + kTbPerSec * 5;
        LogFrameParts();
    }
}

// In original Xbox XDK D3D, sub_000EF960 is an internal GPU pushbuffer FIFO flush that
// spins on NV2A MMIO register bit [eax+0x100410] & 0x10000.
// On PC recompilation there is no NV2A GPU to clear this bit, so we stub it out.
X86_FUNC(sub_000EF960) {
    ctx.esp += 4;
}

// sub_000EFAA0 is CDevice::KickOff(wait=true) which flushes and spins on sub_000EB640.
X86_FUNC(sub_000EFAA0) {
    ctx.esp += 4;
}

// sub_000EB640 checks if the NV2A GPU is busy (returns 1 if busy, 0 if idle).
// With HLE D3D12, GPU commands are synchronous/pipelined by the host, so always report idle (0).
X86_FUNC(sub_000EB640) {
    ctx.eax = 0;
    ctx.esp += 4;
}

// sub_00032870(a, b, out): the title's 3x4 matrix product, SSE in the original, called for every bone. Recompiled, every
// mulps and shufps goes through ctx.xmm in memory (v28 profile: about 6% of the title's thread). The same in VMX128:
// out[r] = a[r].x * b[0] + a[r].y * b[1] + a[r].z * b[2] + (0, 0, 0, a[r].w); b is read first and each row of a before
// its row of out is written, as the original does, so out may be a or b.
__declspec(align(16)) static const uint32_t kLeWords[4] = {0x03020100u, 0x07060504u, 0x0B0A0908u, 0x0F0E0D0Cu};
__declspec(align(16)) static const uint32_t kLastLane[4] = {0, 0, 0, 0xFFFFFFFFu};
// (compared with the recompiled function on the console over 512 calls: 0 of 6144 values differ by more than 1e-4)

static inline __vector4 LoadLe(const uint8_t* p, __vector4 swap) {
    return __vperm(__vor(__lvlx(p, 0), __lvrx(p, 16)), __vzero(), swap);
}

X86_FUNC(sub_00032870) {
    const uint32_t ra = X86_MEM32(ctx.esp + 4), rb = X86_MEM32(ctx.esp + 8), rout = X86_MEM32(ctx.esp + 12);
    const __vector4 swap = __lvx(kLeWords, 0), last = __lvx(kLastLane, 0);
    const uint8_t* a = X86_ADDR(ra);
    const uint8_t* b = X86_ADDR(rb);
    uint8_t* out = X86_ADDR(rout);
    const __vector4 b0 = LoadLe(b, swap), b1 = LoadLe(b + 16, swap), b2 = LoadLe(b + 32, swap);
    for (int r = 0; r < 3; r++) {
        const __vector4 row = LoadLe(a + r * 16, swap);
        __vector4 v = __vmaddfp(__vspltw(row, 2), b2, __vand(row, last));
        v = __vmaddfp(__vspltw(row, 1), b1, v);
        v = __vmaddfp(__vspltw(row, 0), b0, v);
        v = __vperm(v, __vzero(), swap);
        __stvlx(v, out + r * 16, 0);
        __stvrx(v, out + r * 16, 16);
    }
    ctx.eax = rout;
    ctx.ecx = ra;
    ctx.edx = rb;
    ctx.esp += 4;
}

// sub_0001B990(m, out): out's rows are the inverse transpose of m's upper 3x3 (1.0 / det times each cofactor row), the
// last column zero; returns 0 and leaves out alone when det equals the title's constant (zero). x87 in the original, at
// 53 bits (ctx.fcw): the same arithmetic in doubles, on floats read once, against dozens of memory reads there.
// (compared with the recompiled function on the console over 512 calls: 0 of 6144 values differ, worst 1.8e-7)

X86_FUNC(sub_0001B990) {
    const uint32_t ra = X86_MEM32(ctx.esp + 4), rout = X86_MEM32(ctx.esp + 8);
    const __vector4 swap = __lvx(kLeWords, 0);
    const uint8_t* a = X86_ADDR(ra);
    __declspec(align(16)) float mf[12];
    __stvx(LoadLe(a, swap), mf, 0);
    __stvx(LoadLe(a + 16, swap), mf, 16);
    __stvx(LoadLe(a + 32, swap), mf, 32);
    const double m0 = mf[0], m1 = mf[1], m2 = mf[2], m4 = mf[4], m5 = mf[5], m6 = mf[6], m8 = mf[8], m9 = mf[9], m10 = mf[10];
    const double det = m8 * m1 * m6 + m2 * m4 * m9 + m10 * m0 * m5 - m8 * m2 * m5 - m10 * m1 * m4 - m0 * m9 * m6;
    const bool singular = det == double(float(X86_MEMF32(0x0013FC68u)));
    __declspec(align(16)) float o[12];
    if (!singular) {
        const float fdet = float(det);
        const double f = double(float(X86_MEMF32(0x0013FD18u))) / double(fdet);
        o[0] = float((m10 * m5 - m6 * m9) * f);
        o[1] = float(-((m10 * m4 - m6 * m8) * f));
        o[2] = float((m9 * m4 - m8 * m5) * f);
        o[3] = 0;
        o[4] = float(-((m10 * m1 - m9 * m2) * f));
        o[5] = float((m10 * m0 - m8 * m2) * f);
        o[6] = float(-((m0 * m9 - m8 * m1) * f));
        o[7] = 0;
        o[8] = float((m6 * m1 - m2 * m5) * f);
        o[9] = float(-((m6 * m0 - m4 * m2) * f));
        o[10] = float((m0 * m5 - m4 * m1) * f);
        o[11] = 0;
    }
    if (!singular) {
        uint8_t* out = X86_ADDR(rout);
        for (int r = 0; r < 3; r++) {
            const __vector4 v = __vperm(__lvx(o, r * 16), __vzero(), swap);
            __stvlx(v, out + r * 16, 0);
            __stvrx(v, out + r * 16, 16);
        }
    }
    ctx.eax = singular ? 0 : 1;
    ctx.ecx = ra;
    ctx.esp += 4;
}

extern "C" void __imp__sub_00016C50(X86Context& ctx, uint8_t* base);
X86_FUNC(sub_00016C50) {
    static uint32_t count = 0;
    if (++count <= 10) {
        LOGI("game: sub_00016C50 (ClearScreen) called from %08X, arg=%08X",
             (uint32_t)X86_MEM32(ctx.esp), (uint32_t)X86_MEM32(ctx.esp + 4));
    }
    __imp__sub_00016C50(ctx, base);
}
