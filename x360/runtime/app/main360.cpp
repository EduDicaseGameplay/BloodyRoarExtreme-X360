// Bloody Roar Extreme on the Xbox 360: entry point. The game's files sit beside default.xex (game:\) as they are on
// the disc, default.xbe among them; saves go under game:\hdd. Log: game:\bre360.log.
// Back + Start held for two seconds returns to the dashboard.
#include "app/app.h"

#include <stdio.h>
#include <string.h>

#include <algorithm>
#include <map>
#include <vector>

#include "core/input.h"
#include "core/log.h"
#include "gpu/backend.h"
#include "host.h"
#include "kernel/kernel.h"
#include "x86_build_info.h"   // written by x360/tools/regs_build.py: the passes that made the generated code
#include "x86_rdata_fold.h"  // written by x360/tools/rdata_const.py beside the generated code
#include "xbe/xbe.h"

namespace game {
void CycleFrameSkip();
}
namespace kernel {
extern const xbe::Image* g_image;
}

namespace app {

uint32_t Language() {
    // XC_LANGUAGE: 1 English, 2 Japanese, 3 German, 4 French, 5 Spanish, 6 Italian; the USA release has English only
    return 1;
}

bool Widescreen() {
    XVIDEO_MODE mode;
    memset(&mode, 0, sizeof(mode));
    XGetVideoMode(&mode);
    return mode.fIsWideScreen != 0;
}

}  // namespace app

namespace {

// bring-up: where each guest thread is, every 5 s
const bool kWatch = false;

// the title's code (dispatch: 4700 functions over 00011000..0013F770)
const uint32_t kCodeLo = 0x00011000, kCodeHi = 0x0013F770;

// a sampling profiler of the guest threads: the innermost return address on each one's stack, about a thousand times
// a second, the most frequent ones logged every 10 s (the time the title's own code takes, by caller)
struct Sampler {
    std::map<uint64_t, uint32_t> hits;  // thread id << 32 | return address
    std::map<uint32_t, uint32_t> totals;
    std::vector<kernel::ThreadRef> threads;
    int64_t next_list, next_log;
    Sampler() : next_list(0), next_log(0) {}

    void Sample(int64_t now) {
        if (now >= next_list) {
            threads = kernel::Threads();
            next_list = now + 100000000ll;
        }
        for (size_t i = 0; i < threads.size(); i++) {
            X86Context* c = threads[i]->ctx;
            if (!c) continue;
            uint32_t esp = c->esp, ra = 0;
            if (esp < 0x1000) continue;
            for (uint32_t k = 0; k < 48; k++) {
                uint32_t v = kernel::R32(esp + k * 4);
                if (v >= kCodeLo && v < kCodeHi) {
                    ra = v;
                    break;
                }
            }
            hits[uint64_t(threads[i]->id) << 32 | ra]++;
            totals[threads[i]->id]++;
#if X86_PROFILE
            // v43 profile builds: the function the thread is in, from its own mark (x360/tools/prof_mark.py)
            fns[uint64_t(threads[i]->id) << 32 | c->prof_fn]++;
#endif
        }
        if (now < next_log) return;
        if (next_log) {
            for (std::map<uint32_t, uint32_t>::iterator t = totals.begin(); t != totals.end(); ++t) {
                std::vector<std::pair<uint32_t, uint32_t> > top;
                for (std::map<uint64_t, uint32_t>::iterator h = hits.begin(); h != hits.end(); ++h)
                    if (uint32_t(h->first >> 32) == t->first) top.push_back(std::make_pair(h->second, uint32_t(h->first)));
                std::sort(top.rbegin(), top.rend());
                std::string line;
                for (size_t k = 0; k < top.size() && k < 60; k++) {
                    char b[32];
                    _snprintf(b, sizeof(b), " %08X:%u%%", top[k].second, top[k].first * 100 / t->second);
                    line += b;
                }
                LOGI("prof: thread %X, %u samples:%s", t->first, t->second, line.c_str());
#if X86_PROFILE
                // per function, in tenths of a percent; "h" = inside an HLE function it called, "k" = a kernel export
                std::vector<std::pair<uint32_t, uint32_t> > ftop;
                for (std::map<uint64_t, uint32_t>::iterator h = fns.begin(); h != fns.end(); ++h)
                    if (uint32_t(h->first >> 32) == t->first) ftop.push_back(std::make_pair(h->second, uint32_t(h->first)));
                std::sort(ftop.rbegin(), ftop.rend());
                std::string fl;
                for (size_t k = 0; k < ftop.size() && k < 80; k++) {
                    const uint32_t v = ftop[k].second, a = v & 0x3FFFFFFFu;
                    char b[40];
                    _snprintf(b, sizeof(b), " %08X%s:%u.%u", a, v & 0x80000000u ? "h" : v & 0x40000000u ? "k" : "",
                              ftop[k].first * 1000 / t->second / 10, ftop[k].first * 1000 / t->second % 10);
                    fl += b;
                }
                LOGI("prof2: thread %X, %u samples, %% per function:%s", t->first, t->second, fl.c_str());
#endif
            }
        }
        hits.clear();
        totals.clear();
#if X86_PROFILE
        fns.clear();
#endif
        next_log = now + 10000000000ll;
    }
#if X86_PROFILE
    std::map<uint64_t, uint32_t> fns;  // thread id << 32 | ctx.prof_fn
#endif
};

// v42: x360/tools/rdata_const.py made the float constants the game reads from .rdata host constants. .rdata is not
// writable in the XBE, so nothing should ever change it; this compares the folded range with the file every 10 s,
// logs that it is intact once a minute, and logs the first change (once) if one ever shows up.
struct RdataCheck {
    const uint8_t* file;
    uint32_t lo, hi;
    bool told;
    int64_t next, next_ok;
    RdataCheck() : file(NULL), lo(0), hi(0), told(false), next(0), next_ok(0) {}

    void Init() {
        const xbe::Image* img = kernel::g_image;
        if (!X86_RDATA_FOLD_CONSTS || !img) return;
        for (size_t i = 0; i < img->sections.size(); i++) {
            const xbe::Section& s = img->sections[i];
            const uint32_t end = s.va + (s.rsize < s.vsize ? s.rsize : s.vsize);
            if (X86_RDATA_FOLD_LO >= s.va && X86_RDATA_FOLD_HI <= end && s.raw + (end - s.va) <= img->file.size()) {
                file = &img->file[s.raw + (X86_RDATA_FOLD_LO - s.va)];
                lo = X86_RDATA_FOLD_LO;
                hi = X86_RDATA_FOLD_HI;
            }
        }
        LOGI("rdata: %u reads of %u guest float constants are host constants (%08X..%08X)%s", X86_RDATA_FOLD_READS,
             X86_RDATA_FOLD_CONSTS, X86_RDATA_FOLD_LO, X86_RDATA_FOLD_HI, file ? "" : ", range NOT found in the file");
    }

    void Check(int64_t now) {
        if (!file || told || now < next) return;
        next = now + 10000000000ll;
        const uint8_t* g = kernel::HostAddr(lo);
        if (memcmp(g, file, hi - lo) == 0) {
            if (now >= next_ok) {
                LOGI("rdata: the folded constants are intact");
                next_ok = now + 60000000000ll;
            }
            return;
        }
        uint32_t k = 0;
        while (k < hi - lo && g[k] == file[k]) k++;
        LOGE("rdata: guest byte %08X is %02X, the file has %02X: a folded constant may be stale (x360/tools/rdata_const.py)",
             lo + k, g[k], file[k]);
        told = true;
    }
};

}  // namespace

void __cdecl main() {
    logx::Init("game:\\bre360.log");
    LOGR("Bloody Roar Extreme for Xbox 360, built " __DATE__ " " __TIME__);
    LOGI("code: v44, generated code passes: " X86_CODE_PASSES);
    MEMORYSTATUS ms;
    GlobalMemoryStatus(&ms);
    LOGI("memory: %u MB free of %u MB", unsigned(ms.dwAvailPhys >> 20), unsigned(ms.dwTotalPhys >> 20));

    if (!kernel::Boot("game:\\default.xbe", "game:", "game:\\hdd")) {
        LOGE("boot failed, see the lines above");
        logx::Flush();
        // stay up long enough for the log to be read, then leave
        Sleep(3000);
        XLaunchNewImage(XLAUNCH_KEYWORD_DEFAULT_APP, 0);
        return;
    }
    LOGI("boot: guest started");

    int64_t held_since = 0, start = host::NowNs(), next_dump = start + 5000000000ll, next_pad = 0;
    Sampler sampler;
    RdataCheck rdata;
    rdata.Init();
    // v43: the frame capture (left stick pressed in) writes a BMP every 40 draws, about 0.7 s each: the v42 console test
    // froze for several seconds twice when the stick was pressed by accident. Only with game:\captura.txt now (JSRF-08).
    bool capture_on = false;
    if (FILE* f = fopen("game:\\captura.txt", "rb")) {
        capture_on = true;
        fclose(f);
    }
    LOGI("capture: left stick capture %s", capture_on ? "on (game:\\captura.txt)" : "off (put game:\\captura.txt to turn it on)");
    bool cap_held = false, fs_held = false, gm_held = false;
    for (;;) {
        Sleep(1);
        sampler.Sample(host::NowNs());
        rdata.Check(host::NowNs());
        if (host::NowNs() < next_pad) continue;
        next_pad = host::NowNs() + 50000000ll;
        // bring-up diagnostics: where each guest thread is, every 5 s for the first two minutes
        int64_t now = host::NowNs();
        if (kWatch && now >= next_dump && now - start < 120000000000ll) {
            next_dump += 5000000000ll;
            std::vector<kernel::ThreadRef> ts = kernel::Threads();
            LOGI("watch: %.0f s, %u guest threads", double(now - start) / 1e9, unsigned(ts.size()));
            for (size_t i = 0; i < ts.size(); i++)
                if (ts[i]->ctx) {
                    LOGI("watch: thread %X last indirect call %08X", ts[i]->id, ts[i]->ctx->last_icall);
                    kernel::LogGuestStack(*ts[i]->ctx, 24);
                }
        }
        input::Pad p = input::Poll(0);
        // the left stick pressed in: a frame capture (gpu/xenos.cpp)
        bool cap = (p.buttons & 0x40) != 0;
        if (cap && !cap_held && capture_on) gpu::RequestCapture();
        cap_held = cap;
        // the right stick pressed in: the next frame skip mode (game/hooks.cpp)
        bool fs = (p.buttons & 0x80) != 0;
        if (fs && !fs_held) game::CycleFrameSkip();
        fs_held = fs;
        // back alone: the next output gamma
        bool gm = (p.buttons & 0x30) == 0x20;
        if (gm && !gm_held) gpu::CycleGamma();
        gm_held = gm;
        bool exit_combo = (p.buttons & 0x30) == 0x30;  // start and back
        if (exit_combo) {
            if (!held_since) held_since = host::NowNs();
            if (host::NowNs() - held_since > 2000000000ll) kernel::Shutdown(0);
        } else {
            held_since = 0;
        }
    }
}
