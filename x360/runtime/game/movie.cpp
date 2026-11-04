// The game's movies, native. v39's log: its WMV decoder plays the opening at about 35% of its speed (10 fps), and since
// the sound comes out of the same decoder it arrives in pieces. So the movies are converted on the PC, from the player's
// own copy (x360/tools/convert_movies.py), to game:\movie360\<name>.brm: DXT1 pictures the GPU reads as they are and
// plain 16 bit sound. The sound plays on its own voice and is the clock: the picture shown follows the samples played,
// so a slow read stops both together. Only the game's movie functions are replaced, and only for a movie with a file:
// without one the original runs, and files.cpp reports the WMV missing, as the game allows.
#include "cpu/x86_ops.h"
#include "core/log.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string>
#include <xtl.h>

#include "audio/audio.h"
#include "gpu/backend.h"
#include "host.h"
#include "kernel/kernel.h"
#include "xdk/d3d8.h"

namespace {

const uint32_t kFlags = 0x9BE998;  // the game's movie state: 0x80 paused, 0x10 finished, 0x04 loops
const uint32_t kRing = 16, kMaxAudio = 8192, kFrameBytes = 640 * 480 / 2;

struct Header {
    char magic[4];
    uint32_t w, h, frames, fps_milli, rate, audio_bytes, frame_bytes;
};

bool g_active = false;
Header g_h;
std::string g_path;
uint8_t* g_ring = NULL;
HANDLE g_file = INVALID_HANDLE_VALUE;
volatile uint32_t g_written = 0, g_show = 0, g_total = 0;
volatile bool g_stop = false, g_read_done = true;
uint32_t g_shown = 0, g_starved = 0, g_last_shown = 0xFFFFFFFF;

inline uint8_t* Slot(uint32_t n) { return g_ring + (n % kRing) * (kMaxAudio + kFrameBytes); }

void Reader() {
    const uint32_t record = g_h.audio_bytes + g_h.frame_bytes;
    bool started = false;
    for (uint32_t n = 0; n < g_h.frames && !g_stop; n++) {
        while (!g_stop && n >= g_show + kRing - 3) Sleep(2);
        if (g_stop) break;
        // sound then picture, as in the file; the picture starts where the slot's picture part starts
        uint8_t* s = Slot(n);
        DWORD got = 0;
        if (!ReadFile(g_file, s + kMaxAudio - g_h.audio_bytes, record, &got, NULL) || got != record) {
            LOGW("movie: read stops at frame %u of %u", n, g_h.frames);
            break;
        }
        audio::MovieSubmit(s + kMaxAudio - g_h.audio_bytes, g_h.audio_bytes);
        __lwsync();
        g_written = n + 1;
        if (!started && n >= 3) {
            audio::MoviePlay(true);
            started = true;
        }
    }
    if (!started && !g_stop) audio::MoviePlay(true);
    g_total = g_written;
    __lwsync();
    g_read_done = true;
}

void Close() {
    if (!g_active) return;
    gpu::g_movie_frame = NULL;
    g_stop = true;
    while (!g_read_done) Sleep(1);
    audio::MovieStop();
    if (g_file != INVALID_HANDLE_VALUE) CloseHandle(g_file);
    g_file = INVALID_HANDLE_VALUE;
    g_active = false;
    LOGI("movie: closed after %u pictures shown of %u, %u calls waited for the disk", g_shown, g_h.frames, g_starved);
}

bool Open(const std::string& path) {
    HANDLE f = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, NULL);
    if (f == INVALID_HANDLE_VALUE) return false;
    uint8_t raw[64];
    DWORD got = 0;
    Header h;
    if (!ReadFile(f, raw, 64, &got, NULL) || got != 64 || memcmp(raw, "BRM1", 4) != 0) {
        CloseHandle(f);
        LOGW("movie: %s is not a movie file", path.c_str());
        return false;
    }
    memcpy(&h, raw, sizeof(h));  // written big endian by the converter
    if (h.frame_bytes != kFrameBytes || h.audio_bytes > kMaxAudio || (h.audio_bytes & 3) || !h.frames || !h.rate || !h.fps_milli) {
        CloseHandle(f);
        LOGW("movie: %s has an unexpected layout", path.c_str());
        return false;
    }
    if (!g_ring) g_ring = static_cast<uint8_t*>(malloc(kRing * (kMaxAudio + kFrameBytes)));
    if (!g_ring || !audio::MovieOpen(h.rate)) {
        CloseHandle(f);
        LOGW("movie: no memory or sound voice for %s", path.c_str());
        return false;
    }
    g_h = h;
    g_file = f;
    g_path = path;
    g_written = g_show = g_total = 0;
    g_stop = false;
    g_read_done = false;
    g_shown = g_starved = 0;
    g_last_shown = 0xFFFFFFFF;
    g_active = true;
    host::Spawn(Reader, "movie", 0);
    LOGI("movie: %s, %u pictures at %.3f fps", path.c_str(), h.frames, h.fps_milli / 1000.0);
    return true;
}

}  // namespace

// sub_000C4B30(name): opens a movie
extern "C" void __imp__sub_000C4B30(X86Context& ctx, uint8_t* base);
X86_FUNC(sub_000C4B30) {
    std::string name;
    for (uint32_t a = X86_MEM32(ctx.esp + 4), i = 0; i < 200; i++) {
        const uint8_t c = X86_MEM8(a + i);
        if (!c) break;
        name += char(tolower(c));
    }
    const size_t slash = name.find_last_of("/\\"), dot = name.find_last_of('.');
    std::string stem = name.substr(slash == std::string::npos ? 0 : slash + 1);
    if (dot != std::string::npos && dot > (slash == std::string::npos ? 0 : slash)) stem = name.substr(slash == std::string::npos ? 0 : slash + 1, dot - (slash == std::string::npos ? 0 : slash + 1));
    Close();
    if (Open("game:\\movie360\\" + stem + ".brm")) {
        ctx.eax = 1;
        ctx.esp += 4;
        return;
    }
    __imp__sub_000C4B30(ctx, base);
}

// sub_000C4CC0(): the movie's frame, 1 while it plays, 2 when stopped or paused
extern "C" void __imp__sub_000C4CC0(X86Context& ctx, uint8_t* base);
X86_FUNC(sub_000C4CC0) {
    if (!g_active) {
        __imp__sub_000C4CC0(ctx, base);
        return;
    }
    const uint32_t flags = X86_MEM32(kFlags);
    ctx.esp += 4;
    if (flags & 0x90) {
        ctx.eax = 2;
        return;
    }
    const uint64_t played = audio::MoviePlayed();
    uint32_t n = uint32_t(played * g_h.fps_milli / (uint64_t(g_h.rate) * 1000));
    __lwsync();
    const uint32_t written = g_written;
    const bool ended = g_read_done && (n >= written || audio::MovieQueued() == 0);
    if (written && n >= written) {
        n = written - 1;
        if (!g_read_done) g_starved++;
    }
    if (written) {
        g_show = n;
        gpu::g_movie_frame = Slot(n) + kMaxAudio;
        // v40's log: no swap from the title between its frames 10 and 60, the old player's UpdateOverlay was what
        // presented. And the title's loop only waits in here, so it does not spin between pictures.
        if (n != g_last_shown) {
            g_last_shown = n;
            g_shown++;
            d3d::MoviePresent();
        } else {
            Sleep(1);
        }
    }
    if (ended) {
        if (flags & 4) {
            const std::string again = g_path;
            Close();
            if (Open(again)) {
                ctx.eax = 1;
                return;
            }
            g_active = true;  // the state below is what the game reads until it closes the movie
        }
        X86_MEM32(kFlags) = 0x10u;
    }
    ctx.eax = 1;
}

// sub_000C4C00(): closes it
extern "C" void __imp__sub_000C4C00(X86Context& ctx, uint8_t* base);
X86_FUNC(sub_000C4C00) {
    if (!g_active) {
        __imp__sub_000C4C00(ctx, base);
        return;
    }
    Close();
    X86_MEM32(kFlags) = 0x10u;
    ctx.eax = 1;
    ctx.esp += 4;
}

// sub_000C4A30(): 0 playing, 1 paused, 2 finished, 5 nothing open
extern "C" void __imp__sub_000C4A30(X86Context& ctx, uint8_t* base);
X86_FUNC(sub_000C4A30) {
    if (!g_active) {
        __imp__sub_000C4A30(ctx, base);
        return;
    }
    const uint32_t flags = X86_MEM32(kFlags);
    ctx.eax = flags & 0x10 ? 2 : (flags >> 7) & 1;
    ctx.esp += 4;
}

// the picture's size, what the game centres it with
extern "C" void __imp__sub_000C4A60(X86Context& ctx, uint8_t* base);
X86_FUNC(sub_000C4A60) {
    if (!g_active) {
        __imp__sub_000C4A60(ctx, base);
        return;
    }
    ctx.eax = g_h.w;
    ctx.esp += 4;
}
extern "C" void __imp__sub_000C4A80(X86Context& ctx, uint8_t* base);
X86_FUNC(sub_000C4A80) {
    if (!g_active) {
        __imp__sub_000C4A80(ctx, base);
        return;
    }
    ctx.eax = g_h.h;
    ctx.esp += 4;
}

// pause and go on
extern "C" void __imp__sub_000C4AD0(X86Context& ctx, uint8_t* base);
X86_FUNC(sub_000C4AD0) {
    if (!g_active) {
        __imp__sub_000C4AD0(ctx, base);
        return;
    }
    X86_MEM32(kFlags) = uint32_t(X86_MEM32(kFlags)) | 0x80u;
    audio::MoviePlay(false);
    ctx.esp += 4;
}
extern "C" void __imp__sub_000C4AF0(X86Context& ctx, uint8_t* base);
X86_FUNC(sub_000C4AF0) {
    if (!g_active) {
        __imp__sub_000C4AF0(ctx, base);
        return;
    }
    X86_MEM32(kFlags) = uint32_t(X86_MEM32(kFlags)) & 0xFFFFFF6Fu;
    audio::MoviePlay(true);
    ctx.esp += 4;
}
