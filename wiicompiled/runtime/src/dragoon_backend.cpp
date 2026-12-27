// Dragoon JIT backend for Emissary-Dragoon.
// Replaces EmissaryRecomp's static C++ recompiler and xbyak PoyoJIT with a single
// Dragoon 32-bit PowerPC engine (dragoon-capi).

#include "dragoon_backend.h"

#include "abi_bridge.h"
#include "brawl_dirty_memory.h"
#include "brawl_online_core.h"
#include "brawl_online_ipc.h"
#include "brawl_rollback.h"
#include "det_clock.h"
#include "dragoon.h"
#include "fighter_outline.h"
#include "fighter_outline_runtime.h"
#include "guest_memory_map.h"
#include "hle/gx/gx_internal.h"
#include "memory.h"
#include "memory_access.h"
#include "ppc_runtime.h"
#include "runtime_log.h"
#include "system_bridge.h"

#include <aurora/gfx.h>
#include <aurora/outline.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

// Alignment guarantee required by Dragoon when uncounted=true and calls!=0.
static_assert((offsetof(CpuContext, dragoon_stop) - 7u) % 8u == 0u,
              "dragoon_stop - 7 must be 8-byte aligned");

namespace DragoonBackend {
namespace {

constexpr uint32_t kReturnSentinel = 0xFFFFFFFCu;
constexpr uint32_t kReasonReturn = 1u;
constexpr uint32_t kReasonFirstHook = 2u;

// 4 KiB hardware Write Gather Pipe buffer per thread for inline GX FIFO (0xCC008000) writes.
constexpr size_t kWgpBytes = 4096u;
alignas(64) thread_local uint8_t t_wgpBuf[kWgpBytes];

inline void FlushWgp(CpuContext& ctx) {
    uint8_t* const cur = ctx.dragoon_pipe_cur;
    if (cur > t_wgpBuf) {
        const uint32_t bytes = static_cast<uint32_t>(cur - t_wgpBuf);
        ctx.dragoon_pipe_cur = t_wgpBuf;
        GX_HLE_FIFO_WriteBurst(t_wgpBuf, bytes);
    }
}

enum class HookKind : uint8_t {
    NativeHle,
    OutlineDraw,
    PcBrawlOnlineStage,
    PcSeedCrossplayStage,
    PcRollbackLoopTop,
    PcOnlineFrameEnd,
    PcRollbackLoopEnd,
    PcRollbackLoopFix1,
    PcRollbackLoopFix2,
    PcOnlineSound,
    PcRollbackRun,
    PcRollbackUpdateSystem,
    PcRollbackAnchorPads,
    PcGeckoHandler,
};

struct HookSlot {
    uint32_t addr = 0;
    uint32_t reason = 0;
    HookKind kind = HookKind::NativeHle;
    const TranslatedFunctionInfo* nativeInfo = nullptr;
    uint8_t outlinePass = 0;
    bool active = false;
};

dragoon_engine* g_engine = nullptr;
std::mutex g_hooksMutex;
std::vector<HookSlot> g_hooks;
std::unordered_map<uint32_t, size_t> g_hookByAddr;

struct CodeRange {
    uint32_t start;
    uint32_t size;
};
std::mutex g_rangesMutex;
std::vector<CodeRange> g_dolTextRanges;

bool g_diag = false;
std::atomic<uint64_t> g_diagInterpret{0};
std::atomic<uint64_t> g_diagHooks{0};
std::atomic<uint64_t> g_diagSlowLoads{0};
std::atomic<uint64_t> g_diagSlowStores{0};
std::atomic<uint64_t> g_diagFifoStores{0};
std::atomic<uint64_t> g_diagSlowLc{0};
std::atomic<uint64_t> g_diagSlowUncached{0};
std::atomic<uint64_t> g_diagSlowMmio{0};
std::atomic<uint64_t> g_diagSlowUnmapped{0};
std::atomic<uint64_t> g_diagCheckDirtyCalls{0};
std::atomic<uint64_t> g_diagCheckDirtyLines{0};
std::atomic<uint64_t> g_diagCheckDirtyChanged{0};
std::atomic<uint64_t> g_diagCheckDirtyNs{0};
std::atomic<uint64_t> g_diagGeckoNs{0};
std::atomic<uint64_t> g_diagGeckoCalls{0};
std::mutex g_diagInterpMutex;
std::unordered_map<uint32_t, uint64_t> g_diagInterpOps;  // key = (op << 16) | xo, value = count
std::unordered_map<uint32_t, uint32_t> g_diagInterpSamplePc;
std::unordered_map<uint32_t, uint64_t> g_diagHookCounts;

// Track 4 KiB pages that Dragoon has ever fetched instructions from, along with a 4 KiB
// shadow copy of each page's last-checked bytes. When Gecko codes rewrite the same words
// on every audio frame, memcmp(64B) rejects unchanged lines in ~1 ns without calling dragoon_check.
struct CodePage {
    uint32_t guestAddr = 0;   // 4 KiB aligned (0x80xxxxxx or 0x90xxxxxx)
    uint32_t canonAddr = 0;   // guestAddr & kLeanMask
    alignas(64) uint8_t shadow[4096];
};

constexpr uint32_t kMaxCanonicalPages = 1u << 18;  // 1 GiB / 4 KiB = 262,144 pages
std::atomic<uint64_t> g_codePageBits[kMaxCanonicalPages / 64u]{};
std::mutex g_codePagesMutex;
CodePage* g_codePageList[kMaxCanonicalPages]{};
std::atomic<size_t> g_codePageCount{0};
std::vector<std::unique_ptr<CodePage>> g_codePagesOwned;
std::unordered_map<uint32_t, CodePage*> g_codePageByCanon;

// Dirty code lines whose bytes actually changed at each WriteWatch consume sequence,
// so rollback restores only re-check code lines modified since the restored snapshot.
std::mutex g_dirtyHistoryMutex;
std::vector<std::pair<uint32_t, uint32_t>> g_dirtyCodeHistory;  // (consumeSeq, guestLineAddr)

inline void NoteCodePage(uint32_t guestPc) {
    if ((guestPc & 0xE0000000u) != 0x80000000u) return;
    const uint32_t pageAddr = guestPc & ~0xFFFu;
    const uint32_t canonAddr = pageAddr & MemoryInline::kLeanMask;
    const uint32_t pageIdx = canonAddr >> 12;
    const uint64_t bit = 1ull << (pageIdx & 63u);
    auto& word = g_codePageBits[pageIdx >> 6];
    if ((word.load(std::memory_order_relaxed) & bit) != 0u) return;
    if ((word.fetch_or(bit, std::memory_order_acq_rel) & bit) == 0u) {
        auto page = std::make_unique<CodePage>();
        page->guestAddr = pageAddr;
        page->canonAddr = canonAddr;
        std::memcpy(page->shadow, MemoryInline::g_leanBase + canonAddr, 4096u);
        CodePage* raw = page.get();
        std::lock_guard<std::mutex> lock(g_codePagesMutex);
        g_codePageByCanon[canonAddr] = raw;
        const size_t idx = g_codePageCount.load(std::memory_order_relaxed);
        g_codePageList[idx] = raw;
        g_codePageCount.store(idx + 1u, std::memory_order_release);
        g_codePagesOwned.push_back(std::move(page));
    }
}

void RefreshShadowRange(uint32_t start, uint32_t bytes) {
    if (bytes == 0u || !MemoryInline::g_leanBase) return;
    const uint32_t lo = start & ~0xFFFu;
    const uint32_t hi = (start + bytes + 0xFFFu) & ~0xFFFu;
    std::lock_guard<std::mutex> lock(g_codePagesMutex);
    for (uint32_t addr = lo; addr < hi; addr += 4096u) {
        if ((addr & 0xE0000000u) != 0x80000000u) continue;
        const uint32_t canon = addr & MemoryInline::kLeanMask;
        const auto it = g_codePageByCanon.find(canon);
        if (it != g_codePageByCanon.end()) {
            std::memcpy(it->second->shadow, MemoryInline::g_leanBase + canon, 4096u);
        }
    }
}

void CheckDirtyCodeImpl(uint32_t recordSeq) {
    if (!g_engine || !BrawlDirtyMemory::leanBlocks || !MemoryInline::g_leanBase) return;
    const auto t0 = g_diag ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    uint8_t* const marks = BrawlDirtyMemory::leanBlocks;
    uint8_t* const base = MemoryInline::g_leanBase;
    uint64_t linesDirty = 0;
    uint64_t linesChanged = 0;
    const size_t count = g_codePageCount.load(std::memory_order_acquire);
    for (size_t i = 0; i < count; ++i) {
        CodePage& page = *g_codePageList[i];
        const uint32_t canonPage = page.canonAddr;
        const bool tracked = BrawlDirtyMemory::trackedPages[canonPage >> 16].load(std::memory_order_relaxed) != 0;
        if (recordSeq != 0u && !tracked) continue;  // SaveFrame only consumes tracked pages
        uint8_t* const pageMarks = marks + (canonPage >> 6);
        const uint8_t* const guestPage = base + canonPage;
        for (uint32_t w = 0; w < 8u; ++w) {
            uint64_t bits = 0;
            std::memcpy(&bits, pageMarks + w * 8u, sizeof(bits));
            if (bits == 0u) continue;
            for (uint32_t b = 0; b < 8u; ++b) {
                const uint32_t idx = w * 8u + b;
                if (pageMarks[idx] == 0u) continue;
                ++linesDirty;
                const uint32_t off = idx << 6;
                if (std::memcmp(guestPage + off, page.shadow + off, 64u) != 0) {
                    std::memcpy(page.shadow + off, guestPage + off, 64u);
                    const uint32_t lineAddr = page.guestAddr + off;
                    dragoon_check(g_engine, lineAddr, 64u);
                    ++linesChanged;
                    if (recordSeq != 0u && tracked) {
                        std::lock_guard<std::mutex> hlock(g_dirtyHistoryMutex);
                        g_dirtyCodeHistory.emplace_back(recordSeq, lineAddr);
                    }
                }
                if (!tracked) {
                    pageMarks[idx] = 0u;
                }
            }
        }
    }
    if (g_diag) {
        const auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
        g_diagCheckDirtyCalls.fetch_add(1, std::memory_order_relaxed);
        g_diagCheckDirtyLines.fetch_add(linesDirty, std::memory_order_relaxed);
        g_diagCheckDirtyChanged.fetch_add(linesChanged, std::memory_order_relaxed);
        g_diagCheckDirtyNs.fetch_add(static_cast<uint64_t>(dt), std::memory_order_relaxed);
    }
}

void OnMarksRestored(uint32_t snapshotSeq) {
    if (!g_engine || !MemoryInline::g_leanBase) return;
    std::vector<uint32_t> toCheck;
    {
        std::lock_guard<std::mutex> lock(g_dirtyHistoryMutex);
        size_t first = g_dirtyCodeHistory.size();
        while (first > 0 && g_dirtyCodeHistory[first - 1].first > snapshotSeq) --first;
        for (size_t i = first; i < g_dirtyCodeHistory.size(); ++i) {
            toCheck.push_back(g_dirtyCodeHistory[i].second);
        }
        if (first < g_dirtyCodeHistory.size()) {
            const uint32_t now = BrawlDirtyMemory::consumeSeq.fetch_add(1, std::memory_order_acq_rel) + 1u;
            std::sort(toCheck.begin(), toCheck.end());
            toCheck.erase(std::unique(toCheck.begin(), toCheck.end()), toCheck.end());
            g_dirtyCodeHistory.resize(first);
            for (uint32_t addr : toCheck) {
                g_dirtyCodeHistory.emplace_back(now, addr);
            }
        }
    }
    if (toCheck.empty()) return;
    uint8_t* const base = MemoryInline::g_leanBase;
    for (uint32_t addr : toCheck) {
        const uint32_t canonPage = (addr & ~0xFFFu) & MemoryInline::kLeanMask;
        const uint32_t off = addr & 0xFC0u;
        {
            std::lock_guard<std::mutex> lock(g_codePagesMutex);
            const auto it = g_codePageByCanon.find(canonPage);
            if (it != g_codePageByCanon.end()) {
                std::memcpy(it->second->shadow + off, base + canonPage + off, 64u);
            }
        }
        dragoon_check(g_engine, addr, 64u);
    }
}

// Rollback main-loop recursion depth (mirrors ppc_interpreter.cpp's t_rollbackLoopDepth).
thread_local unsigned t_rollbackLoopDepth = 0;

// Sync scalar/CR/XER state between Dragoon's native layout and Emissary's CpuContext fields.
// Using dragoon_fpr_shadow[32] ensures an HLE that does not touch fpr[i] never disturbs ps0/ps1.
inline void SyncFromDragoon(CpuContext& ctx) {
    for (int i = 0; i < 32; ++i) {
        uint64_t bits = 0;
        std::memcpy(&bits, &ctx.dragoon_fpr[i][0], sizeof(bits));
        ctx.fpr[i].raw = bits;
        ctx.dragoon_fpr_shadow[i] = bits;
    }
    for (int i = 0; i < 8; ++i) {
        ctx.crv[i] = PpcCrvFromNibble(dragoon_ppc_field(ctx.dragoon_cr[i]));
    }
    if (ctx.dragoon_ca & 1u) {
        ctx.xer |= 0x20000000u;
    } else {
        ctx.xer &= ~0x20000000u;
    }
    ctx.pc = static_cast<uint32_t>(ctx.dragoon_pc);
}

inline void SyncToDragoon(CpuContext& ctx) {
    for (int i = 0; i < 32; ++i) {
        if (ctx.fpr[i].raw != ctx.dragoon_fpr_shadow[i]) {
            double d = 0.0;
            std::memcpy(&d, &ctx.fpr[i].raw, sizeof(d));
            ctx.dragoon_fpr[i][0] = d;
            ctx.dragoon_fpr_shadow[i] = ctx.fpr[i].raw;
        }
    }
    for (int i = 0; i < 8; ++i) {
        ctx.dragoon_cr[i] = dragoon_ppc_from_field(PpcCrvNibble(ctx.crv[i]));
    }
    ctx.dragoon_ca = (ctx.xer >> 29) & 1u;
}

inline void PrepareContext(CpuContext& ctx) {
    if (!ctx.dragoon_table) {
        ctx.dragoon_table = dragoon_table(g_engine);
        ctx.dragoon_memory = MemoryInline::g_leanBase;
        ctx.dragoon_next = DRAGOON_NO_NEXT;
        ctx.dragoon_reserve = DRAGOON_PPC_NONE;
        ctx.dragoon_reserved = 0;
        ctx.dragoon_irq_pending = 0;
        ctx.dragoon_cycles = 0;
        ctx.dragoon_deadline = 0;
        ctx.dragoon_stop = 0;
        ctx.dragoon_calls = 0;
        ctx.dragoon_pipe_cur = t_wgpBuf;
        ctx.dragoon_pipe_end = t_wgpBuf + kWgpBytes - 8u;
        for (int i = 0; i < 32; ++i) {
            ctx.dragoon_fpr[i][0] = ctx.fpr[i].d;
            ctx.dragoon_fpr[i][1] = 0.0;
            ctx.dragoon_fpr_shadow[i] = ctx.fpr[i].raw;
        }
        for (int i = 0; i < 8; ++i) {
            ctx.dragoon_cr[i] = dragoon_ppc_from_field(PpcCrvNibble(ctx.crv[i]));
        }
        ctx.dragoon_ca = (ctx.xer >> 29) & 1u;
    } else {
        ctx.dragoon_memory = MemoryInline::g_leanBase;
        ctx.dragoon_pipe_cur = t_wgpBuf;
        ctx.dragoon_pipe_end = t_wgpBuf + kWgpBytes - 8u;
        SyncToDragoon(ctx);
    }
}

// Estimates for fres / frsqrte using Emissary's exact Dolphin-matching tables.
uint64_t DragoonFres(void*, const void*, uint64_t bits, uint64_t, uint64_t, uint64_t) {
    const double res = PpcApproximateReciprocalInline(PpcBitCastToDoubleInline(bits));
    return PpcBitCastToU64Inline(res);
}

uint64_t DragoonFrsqrte(void*, const void*, uint64_t bits, uint64_t, uint64_t, uint64_t) {
    const double res = PpcApproximateReciprocalSquareRootInline(PpcBitCastToDoubleInline(bits));
    return PpcBitCastToU64Inline(res);
}

inline uint16_t BSwap16(uint16_t v) { return __builtin_bswap16(v); }
inline uint32_t BSwap32(uint32_t v) { return __builtin_bswap32(v); }
inline uint64_t BSwap64(uint64_t v) { return __builtin_bswap64(v); }

// Fetch a big-endian 32-bit PowerPC instruction from guest RAM (thread-safe).
bool DragoonFetch(void*, uint64_t pc64, uint32_t* word) {
    if ((pc64 & 3u) != 0u || pc64 >= 0x100000000ull) {
        return false;
    }
    const uint32_t pc = static_cast<uint32_t>(pc64);
    const GuestMemoryMap::Location loc = GuestMemoryMap::Decode(pc);
    if (!loc.bank || loc.offset + 4u > loc.bank->size) {
        return false;
    }
    // Only fetch from virtual cached/uncached/locked-cache views (>= 0x80000000).
    if (pc < 0x80000000u) {
        return false;
    }
    uint8_t* const base = MemoryInline::g_leanBase;
    if (!base) {
        return false;
    }
    uint32_t raw = 0;
    std::memcpy(&raw, base + (pc & MemoryInline::kLeanMask), sizeof(raw));
    *word = BSwap32(raw);
    NoteCodePage(pc);
    return true;
}

inline bool TryMapSlowRam(uint32_t ea, uint32_t bytes, uint8_t*& outPtr, bool& outIsRam) {
    // Fast path for Locked Cache (0xE0000000..0xE003FFFF), the overwhelmingly hottest slow-path target (NW4R G3D).
    if (__builtin_expect((ea - 0xE0000000u) <= (0x00040000u - bytes), 1)) {
        outPtr = MemoryInline::g_leanBase + (ea & MemoryInline::kLeanMask);
        outIsRam = false;
        if (g_diag) g_diagSlowLc.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    if (ea < 0x80000000u) {
        if (g_diag) g_diagSlowUnmapped.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    // Uncached MEM1 (0xC0000000..0xC7FFFFFF) and uncached MEM2 (0xD0000000..0xD4FFFFFF).
    if (((ea - 0xC0000000u) < 0x08000000u) || ((ea - 0xD0000000u) < 0x05000000u)) {
        outPtr = MemoryInline::g_leanBase + (ea & MemoryInline::kLeanMask);
        outIsRam = true;
        if (g_diag) g_diagSlowUncached.fetch_add(1, std::memory_order_relaxed);
        return true;
    }
    if (g_diag) {
        if (MemoryInline::IsMmioAddress(ea)) g_diagSlowMmio.fetch_add(1, std::memory_order_relaxed);
        else g_diagSlowUnmapped.fetch_add(1, std::memory_order_relaxed);
    }
    return false;
}

// Inline slow-path load: handles uncached MEM1/MEM2 (0xC0/0xD0), Locked Cache (0xE0),
// MMIO (0xCC/0xCD), and unmapped addresses (< 0x80000000 -> 0, matching Dolphin).
dragoon_loaded DragoonSlowLoad(void*, void* state, uint64_t address, uint32_t bytes, bool big) {
    auto& ctx = *static_cast<CpuContext*>(state);
    const uint32_t ea = static_cast<uint32_t>(address);
    if (g_diag) {
        g_diagSlowLoads.fetch_add(1, std::memory_order_relaxed);
    }

    if (ea < 0x80000000u) {
        return {0, false};
    }

    uint8_t* ptr = nullptr;
    bool isRam = false;
    if (TryMapSlowRam(ea, bytes, ptr, isRam)) {
        uint64_t v = 0;
        if (bytes == 1u) {
            v = *ptr;
        } else if (bytes == 2u) {
            uint16_t raw = 0;
            std::memcpy(&raw, ptr, 2);
            v = big ? BSwap16(raw) : raw;
        } else if (bytes == 4u) {
            uint32_t raw = 0;
            std::memcpy(&raw, ptr, 4);
            v = big ? BSwap32(raw) : raw;
        } else if (bytes == 8u) {
            uint64_t raw = 0;
            std::memcpy(&raw, ptr, 8);
            v = big ? BSwap64(raw) : raw;
        }
        return {v, false};
    }

    FlushWgp(ctx);
    if (MemoryInline::IsMmioAddress(ea)) {
        uint64_t v = 0;
        if (bytes == 1u) v = MemoryInline::Read8Slow(ea);
        else if (bytes == 2u) v = MemoryInline::Read16Slow(ea);
        else if (bytes == 4u) v = MemoryInline::Read32Slow(ea);
        else if (bytes == 8u) v = MemoryInline::Read64Slow(ea);
        if (!big) {
            if (bytes == 2u) v = BSwap16(static_cast<uint16_t>(v));
            else if (bytes == 4u) v = BSwap32(static_cast<uint32_t>(v));
            else if (bytes == 8u) v = BSwap64(v);
        }
        return {v, false};
    }

    // Any other unmapped address reads 0 (Dolphin behavior).
    return {0, false};
}

// Inline slow-path store: handles GX FIFO, MMIO, uncached RAM, Locked Cache, and unmapped drops.
bool DragoonSlowStore(void*, void* state, uint64_t address, uint64_t value, uint32_t bytes, bool big) {
    auto& ctx = *static_cast<CpuContext*>(state);
    const uint32_t ea = static_cast<uint32_t>(address);
    if (g_diag) {
        g_diagSlowStores.fetch_add(1, std::memory_order_relaxed);
    }

    if (ea < 0x80000000u) {
        return false;
    }

    uint8_t* ptr = nullptr;
    bool isRam = false;
    if (TryMapSlowRam(ea, bytes, ptr, isRam)) {
        if (bytes == 1u) {
            *ptr = static_cast<uint8_t>(value);
        } else if (bytes == 2u) {
            const uint16_t raw = big ? BSwap16(static_cast<uint16_t>(value)) : static_cast<uint16_t>(value);
            std::memcpy(ptr, &raw, 2);
        } else if (bytes == 4u) {
            const uint32_t raw = big ? BSwap32(static_cast<uint32_t>(value)) : static_cast<uint32_t>(value);
            std::memcpy(ptr, &raw, 4);
        } else if (bytes == 8u) {
            const uint64_t raw = big ? BSwap64(value) : value;
            std::memcpy(ptr, &raw, 8);
        }
        if (isRam) {
            BrawlDirtyMemory::Mark(ea, bytes);
        }
        return false;
    }

    FlushWgp(ctx);
    if (!big) {
        if (bytes == 2u) value = BSwap16(static_cast<uint16_t>(value));
        else if (bytes == 4u) value = BSwap32(static_cast<uint32_t>(value));
        else if (bytes == 8u) value = BSwap64(value);
    }
    if (MemoryInline::IsGpuFifoAddress(ea)) {
        if (g_diag) {
            g_diagFifoStores.fetch_add(1, std::memory_order_relaxed);
        }
        if (bytes == 1u) GX_HLE_FIFO_Write8(static_cast<uint8_t>(value));
        else if (bytes == 2u) GX_HLE_FIFO_Write16(static_cast<uint16_t>(value));
        else if (bytes == 4u) GX_HLE_FIFO_Write32(static_cast<uint32_t>(value));
        else if (bytes == 8u) {
            GX_HLE_FIFO_Write32(static_cast<uint32_t>(value >> 32));
            GX_HLE_FIFO_Write32(static_cast<uint32_t>(value));
        }
        return false;
    }
    if (MemoryInline::IsMmioAddress(ea)) {
        if (bytes == 1u) MemoryInline::Write8Slow(ea, static_cast<uint8_t>(value));
        else if (bytes == 2u) MemoryInline::Write16Slow(ea, static_cast<uint16_t>(value));
        else if (bytes == 4u) MemoryInline::Write32Slow(ea, static_cast<uint32_t>(value));
        else if (bytes == 8u) MemoryInline::Write64Slow(ea, value);
    }
    return false;
}

// Stateless fast slow-path store: called directly from compiled code without flushing guest registers.
uint64_t DragoonFastStore(void*, uint64_t address, uint64_t value, uint32_t acc) {
    const uint32_t ea = static_cast<uint32_t>(address);
    const uint32_t bytes = acc & 0xFFu;
    const bool big = (acc & 0x100u) != 0u;
    if (g_diag) {
        g_diagSlowStores.fetch_add(1, std::memory_order_relaxed);
    }
    if (MemoryInline::IsGpuFifoAddress(ea) && big) {
        if (g_diag) {
            g_diagFifoStores.fetch_add(1, std::memory_order_relaxed);
        }
        if (CpuContext* ctx = TryGetCpuContext()) {
            FlushWgp(*ctx);
        }
        if (bytes == 1u) GX_HLE_FIFO_Write8(static_cast<uint8_t>(value));
        else if (bytes == 2u) GX_HLE_FIFO_Write16(static_cast<uint16_t>(value));
        else if (bytes == 4u) GX_HLE_FIFO_Write32(static_cast<uint32_t>(value));
        else if (bytes == 8u) {
            GX_HLE_FIFO_Write32(static_cast<uint32_t>(value >> 32));
            GX_HLE_FIFO_Write32(static_cast<uint32_t>(value));
        }
        return 0;
    }
    if (ea < 0x80000000u) {
        return 0;
    }
    uint8_t* ptr = nullptr;
    bool isRam = false;
    if (TryMapSlowRam(ea, bytes, ptr, isRam)) {
        if (bytes == 1u) {
            *ptr = static_cast<uint8_t>(value);
        } else if (bytes == 2u) {
            const uint16_t raw = big ? BSwap16(static_cast<uint16_t>(value)) : static_cast<uint16_t>(value);
            std::memcpy(ptr, &raw, 2);
        } else if (bytes == 4u) {
            const uint32_t raw = big ? BSwap32(static_cast<uint32_t>(value)) : static_cast<uint32_t>(value);
            std::memcpy(ptr, &raw, 4);
        } else if (bytes == 8u) {
            const uint64_t raw = big ? BSwap64(value) : value;
            std::memcpy(ptr, &raw, 8);
        }
        if (isRam) {
            BrawlDirtyMemory::Mark(ea, bytes);
        }
        return 0;
    }
    if (CpuContext* ctx = TryGetCpuContext()) {
        FlushWgp(*ctx);
    }
    if (!big) {
        if (bytes == 2u) value = BSwap16(static_cast<uint16_t>(value));
        else if (bytes == 4u) value = BSwap32(static_cast<uint32_t>(value));
        else if (bytes == 8u) value = BSwap64(value);
    }
    if (MemoryInline::IsGpuFifoAddress(ea)) {
        if (bytes == 1u) GX_HLE_FIFO_Write8(static_cast<uint8_t>(value));
        else if (bytes == 2u) GX_HLE_FIFO_Write16(static_cast<uint16_t>(value));
        else if (bytes == 4u) GX_HLE_FIFO_Write32(static_cast<uint32_t>(value));
        else if (bytes == 8u) {
            GX_HLE_FIFO_Write32(static_cast<uint32_t>(value >> 32));
            GX_HLE_FIFO_Write32(static_cast<uint32_t>(value));
        }
        return 0;
    }
    if (MemoryInline::IsMmioAddress(ea)) {
        if (bytes == 1u) MemoryInline::Write8Slow(ea, static_cast<uint8_t>(value));
        else if (bytes == 2u) MemoryInline::Write16Slow(ea, static_cast<uint16_t>(value));
        else if (bytes == 4u) MemoryInline::Write32Slow(ea, static_cast<uint32_t>(value));
        else if (bytes == 8u) MemoryInline::Write64Slow(ea, value);
    }
    return 0;
}

// ============================================================================
// Single-instruction fallback for DRAGOON_INTERPRET
// ============================================================================

inline uint32_t DecodeSpr(uint32_t w) {
    const uint32_t lo = (w >> 16) & 31u;
    const uint32_t hi = (w >> 11) & 31u;
    return (hi << 5) | lo;
}

inline void SetCr0FromI32(CpuContext& ctx, int32_t res) {
    const uint32_t so = (ctx.xer >> 31) & 1u;
    uint32_t nib = so;
    if (res < 0) nib |= 8u;
    else if (res > 0) nib |= 4u;
    else nib |= 2u;
    ctx.crv[0] = PpcCrvFromNibble(nib);
}

inline void SetXerOv(CpuContext& ctx, bool ov) {
    if (ov) {
        ctx.xer |= 0xC0000000u;  // OV | SO
    } else {
        ctx.xer &= ~0x40000000u; // clear OV, keep SO
    }
}

// Quantized load/store fallback if a GQR changes >= 4 times at one instruction.
inline double Dequantize(uint32_t raw, uint32_t type, uint32_t scale) {
    const int s = (scale & 32u) ? (static_cast<int>(scale) - 64) : static_cast<int>(scale);
    const float mult = std::ldexp(1.0f, -s);
    switch (type) {
    case 0: {
        float f = 0.0f;
        std::memcpy(&f, &raw, sizeof(f));
        return static_cast<double>(f);
    }
    case 4: return static_cast<double>(static_cast<uint8_t>(raw)) * mult;
    case 5: return static_cast<double>(static_cast<uint16_t>(raw)) * mult;
    case 6: return static_cast<double>(static_cast<int8_t>(raw)) * mult;
    case 7: return static_cast<double>(static_cast<int16_t>(raw)) * mult;
    default: return 0.0;
    }
}

inline uint32_t Quantize(double val, uint32_t type, uint32_t scale) {
    const int s = (scale & 32u) ? (static_cast<int>(scale) - 64) : static_cast<int>(scale);
    const float mult = std::ldexp(1.0f, s);
    switch (type) {
    case 0: {
        const float f = static_cast<float>(val);
        uint32_t bits = 0;
        std::memcpy(&bits, &f, sizeof(bits));
        return bits;
    }
    case 4: {
        const float s = static_cast<float>(val) * mult;
        const float c = std::clamp(s, 0.0f, 255.0f);
        return static_cast<uint32_t>(static_cast<uint8_t>(c));
    }
    case 5: {
        const float s = static_cast<float>(val) * mult;
        const float c = std::clamp(s, 0.0f, 65535.0f);
        return static_cast<uint32_t>(static_cast<uint16_t>(c));
    }
    case 6: {
        const float s = static_cast<float>(val) * mult;
        const float c = std::clamp(s, -128.0f, 127.0f);
        return static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(c)));
    }
    case 7: {
        const float s = static_cast<float>(val) * mult;
        const float c = std::clamp(s, -32768.0f, 32767.0f);
        return static_cast<uint32_t>(static_cast<uint16_t>(static_cast<int16_t>(c)));
    }
    default: return 0u;
    }
}

inline uint32_t GqrElemBytes(uint32_t type) {
    switch (type) {
    case 0: return 4u;
    case 4: case 6: return 1u;
    case 5: case 7: return 2u;
    default: return 4u;
    }
}

inline uint32_t ReadGuestScalar(uint32_t ea, uint32_t bytes) {
    if (bytes == 1u) return MemoryInline::FlatRead8(ea);
    if (bytes == 2u) return MemoryInline::FlatRead16(ea);
    return MemoryInline::FlatRead32(ea);
}

inline void WriteGuestScalar(uint32_t ea, uint32_t val, uint32_t bytes) {
    if (bytes == 1u) MemoryInline::FlatStore<uint8_t>(ea, static_cast<uint8_t>(val));
    else if (bytes == 2u) MemoryInline::FlatStore<uint16_t>(ea, static_cast<uint16_t>(val));
    else MemoryInline::FlatStore<uint32_t>(ea, val);
}

void StepOne(CpuContext& ctx, uint32_t& pc) {
    uint32_t w = 0;
    if (!DragoonFetch(nullptr, pc, &w)) {
        RT_LOG(RT_TAG_RUNTIME) << "[dragoon] FATAL: cannot fetch instruction at 0x" << std::hex << pc << std::dec
                               << std::endl;
        SystemBridge::DumpCpuState(&ctx);
        std::abort();
    }

    const uint32_t op = w >> 26;
    const uint32_t rd = (w >> 21) & 31u;
    const uint32_t ra = (w >> 16) & 31u;
    const uint32_t rb = (w >> 11) & 31u;
    const uint32_t xo = (w >> 1) & 1023u;
    const bool rc = (w & 1u) != 0u;
    if (g_diag) {
        const uint32_t key = (op << 16) | (op == 31 || op == 63 || op == 19 || op == 4 ? xo : 0u);
        std::lock_guard<std::mutex> lock(g_diagInterpMutex);
        if (++g_diagInterpOps[key] == 1u) g_diagInterpSamplePc[key] = pc;
    }

    // Default next PC.
    uint32_t nextPc = pc + 4u;

    switch (op) {
    case 3: {  // twi
        const int32_t a = static_cast<int32_t>(ctx.gpr[ra]);
        const int32_t imm = static_cast<int16_t>(w & 0xFFFFu);
        const uint32_t ua = ctx.gpr[ra];
        const uint32_t uimm = static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(w & 0xFFFFu)));
        const bool trap = ((rd & 16u) && a < imm) || ((rd & 8u) && a > imm) || ((rd & 4u) && a == imm) ||
                          ((rd & 2u) && ua < uimm) || ((rd & 1u) && ua > uimm);
        if (trap) {
            RT_LOGF(RT_TAG_RUNTIME, "[dragoon] guest trap (twi) at 0x%08X (w=0x%08X)\n", pc, w);
            SystemBridge::DumpCpuState(&ctx);
            std::abort();
        }
        pc = nextPc;
        return;
    }

    case 4: {  // Paired-single / dcbz_l / indexed psq_l/st
        const uint32_t xo6 = (w >> 1) & 63u;
        if (xo == 1014u) {  // dcbz_l
            const uint32_t ea = ((ra ? ctx.gpr[ra] : 0u) + ctx.gpr[rb]) & ~31u;
            uint8_t* ptr = nullptr;
            bool isRam = false;
            if (TryMapSlowRam(ea, 32u, ptr, isRam)) {
                std::memset(ptr, 0, 32u);
                if (isRam) BrawlDirtyMemory::Mark(ea, 32u);
            } else if (Memory::Contains(ea, 32u)) {
                std::memset(Memory::GetPointer(ea, 32u), 0, 32u);
                BrawlDirtyMemory::Mark(ea, 32u);
            }
            pc = nextPc;
            return;
        }
        if (xo6 == 6u || xo6 == 38u || xo6 == 7u || xo6 == 39u) {  // psq_lx / psq_lux / psq_stx / psq_stux
            const bool isStore = (xo6 == 7u || xo6 == 39u);
            const bool isUpdate = (xo6 == 38u || xo6 == 39u);
            const bool W = ((w >> 10) & 1u) != 0u;
            const uint32_t I = (w >> 7) & 7u;
            const uint32_t gqr = ctx.gqr[I];
            const uint32_t ea = (ra ? ctx.gpr[ra] : 0u) + ctx.gpr[rb];
            if (!isStore) {
                const uint32_t ldType = (gqr >> 16) & 7u;
                const uint32_t ldScale = (gqr >> 24) & 63u;
                const uint32_t elem = GqrElemBytes(ldType);
                ctx.dragoon_fpr[rd][0] = Dequantize(ReadGuestScalar(ea, elem), ldType, ldScale);
                ctx.dragoon_fpr[rd][1] = W ? 1.0 : Dequantize(ReadGuestScalar(ea + elem, elem), ldType, ldScale);
                ctx.fpr[rd].d = ctx.dragoon_fpr[rd][0];
                ctx.dragoon_fpr_shadow[rd] = ctx.fpr[rd].raw;
            } else {
                const uint32_t stType = gqr & 7u;
                const uint32_t stScale = (gqr >> 8) & 63u;
                const uint32_t elem = GqrElemBytes(stType);
                WriteGuestScalar(ea, Quantize(ctx.dragoon_fpr[rd][0], stType, stScale), elem);
                if (!W) {
                    WriteGuestScalar(ea + elem, Quantize(ctx.dragoon_fpr[rd][1], stType, stScale), elem);
                }
            }
            if (isUpdate && ra != 0u) ctx.gpr[ra] = ea;
            pc = nextPc;
            return;
        }
        break;
    }

    case 17: {  // sc
        RT_LOGF(RT_TAG_RUNTIME, "[dragoon] ignoring guest sc at 0x%08X\n", pc);
        pc = nextPc;
        return;
    }

    case 19: {  // isync / rfi
        if (xo == 150u) {  // isync
            pc = nextPc;
            return;
        }
        if (xo == 50u) {  // rfi
            ctx.msr = (ctx.msr & ~0x87C0FF73u) | (ctx.srr1 & 0x87C0FF73u);
            pc = ctx.srr0 & ~3u;
            return;
        }
        break;
    }

    case 31: {
        // Check overflow-capable arithmetic (bit 10 set -> xo9 = xo & 511, oe = (xo & 512) != 0).
        const bool oe = (xo & 512u) != 0u;
        const uint32_t xo9 = xo & 511u;
        if (oe) {
            switch (xo9) {
            case 266u: {  // addo[.]
                const int64_t a = static_cast<int32_t>(ctx.gpr[ra]);
                const int64_t b = static_cast<int32_t>(ctx.gpr[rb]);
                const int64_t s = a + b;
                const int32_t r = static_cast<int32_t>(s);
                ctx.gpr[rd] = static_cast<uint32_t>(r);
                SetXerOv(ctx, s != r);
                if (rc) SetCr0FromI32(ctx, r);
                pc = nextPc;
                return;
            }
            case 40u: {  // subfo[.]
                const int64_t a = static_cast<int32_t>(ctx.gpr[ra]);
                const int64_t b = static_cast<int32_t>(ctx.gpr[rb]);
                const int64_t d = b - a;
                const int32_t r = static_cast<int32_t>(d);
                ctx.gpr[rd] = static_cast<uint32_t>(r);
                SetXerOv(ctx, d != r);
                if (rc) SetCr0FromI32(ctx, r);
                pc = nextPc;
                return;
            }
            case 104u: {  // nego[.]
                const int64_t a = static_cast<int32_t>(ctx.gpr[ra]);
                const int64_t d = -a;
                const int32_t r = static_cast<int32_t>(d);
                ctx.gpr[rd] = static_cast<uint32_t>(r);
                SetXerOv(ctx, d != r);
                if (rc) SetCr0FromI32(ctx, r);
                pc = nextPc;
                return;
            }
            case 235u: {  // mullwo[.]
                const int64_t p = int64_t{static_cast<int32_t>(ctx.gpr[ra])} * int64_t{static_cast<int32_t>(ctx.gpr[rb])};
                const int32_t r = static_cast<int32_t>(p);
                ctx.gpr[rd] = static_cast<uint32_t>(r);
                SetXerOv(ctx, p != r);
                if (rc) SetCr0FromI32(ctx, r);
                pc = nextPc;
                return;
            }
            case 491u: {  // divwo[.]
                const int32_t a = static_cast<int32_t>(ctx.gpr[ra]);
                const int32_t b = static_cast<int32_t>(ctx.gpr[rb]);
                const bool ov = (b == 0) || (a == INT32_MIN && b == -1);
                const int32_t r = ov ? 0 : (a / b);
                ctx.gpr[rd] = static_cast<uint32_t>(r);
                SetXerOv(ctx, ov);
                if (rc) SetCr0FromI32(ctx, r);
                pc = nextPc;
                return;
            }
            case 459u: {  // divwuo[.]
                const uint32_t a = ctx.gpr[ra];
                const uint32_t b = ctx.gpr[rb];
                const bool ov = (b == 0u);
                const uint32_t r = ov ? 0u : (a / b);
                ctx.gpr[rd] = r;
                SetXerOv(ctx, ov);
                if (rc) SetCr0FromI32(ctx, static_cast<int32_t>(r));
                pc = nextPc;
                return;
            }
            case 10u: {  // addco[.]
                const uint64_t ua = ctx.gpr[ra], ub = ctx.gpr[rb];
                const uint64_t us = ua + ub;
                const int64_t ss = int64_t{static_cast<int32_t>(ctx.gpr[ra])} + int64_t{static_cast<int32_t>(ctx.gpr[rb])};
                const int32_t r = static_cast<int32_t>(us);
                ctx.gpr[rd] = static_cast<uint32_t>(r);
                if (us >> 32) ctx.xer |= 0x20000000u; else ctx.xer &= ~0x20000000u;
                SetXerOv(ctx, ss != r);
                if (rc) SetCr0FromI32(ctx, r);
                pc = nextPc;
                return;
            }
            case 8u: {  // subfco[.]
                const uint64_t ua = ~ctx.gpr[ra], ub = ctx.gpr[rb];
                const uint64_t us = ua + ub + 1ull;
                const int64_t ss = int64_t{static_cast<int32_t>(ctx.gpr[rb])} - int64_t{static_cast<int32_t>(ctx.gpr[ra])};
                const int32_t r = static_cast<int32_t>(us);
                ctx.gpr[rd] = static_cast<uint32_t>(r);
                if (us >> 32) ctx.xer |= 0x20000000u; else ctx.xer &= ~0x20000000u;
                SetXerOv(ctx, ss != r);
                if (rc) SetCr0FromI32(ctx, r);
                pc = nextPc;
                return;
            }
            case 138u: {  // addeo[.]
                const uint32_t ca = (ctx.xer >> 29) & 1u;
                const uint64_t us = uint64_t{ctx.gpr[ra]} + uint64_t{ctx.gpr[rb]} + ca;
                const int64_t ss = int64_t{static_cast<int32_t>(ctx.gpr[ra])} + int64_t{static_cast<int32_t>(ctx.gpr[rb])} + int64_t{ca};
                const int32_t r = static_cast<int32_t>(us);
                ctx.gpr[rd] = static_cast<uint32_t>(r);
                if (us >> 32) ctx.xer |= 0x20000000u; else ctx.xer &= ~0x20000000u;
                SetXerOv(ctx, ss != r);
                if (rc) SetCr0FromI32(ctx, r);
                pc = nextPc;
                return;
            }
            case 136u: {  // subfeo[.]
                const uint32_t ca = (ctx.xer >> 29) & 1u;
                const uint64_t us = uint64_t{~ctx.gpr[ra]} + uint64_t{ctx.gpr[rb]} + ca;
                const int64_t ss = int64_t{static_cast<int32_t>(ctx.gpr[rb])} - int64_t{static_cast<int32_t>(ctx.gpr[ra])} - (1 - int64_t{ca});
                const int32_t r = static_cast<int32_t>(us);
                ctx.gpr[rd] = static_cast<uint32_t>(r);
                if (us >> 32) ctx.xer |= 0x20000000u; else ctx.xer &= ~0x20000000u;
                SetXerOv(ctx, ss != r);
                if (rc) SetCr0FromI32(ctx, r);
                pc = nextPc;
                return;
            }
            case 202u: {  // addzeo[.]
                const uint32_t ca = (ctx.xer >> 29) & 1u;
                const uint64_t us = uint64_t{ctx.gpr[ra]} + ca;
                const int64_t ss = int64_t{static_cast<int32_t>(ctx.gpr[ra])} + int64_t{ca};
                const int32_t r = static_cast<int32_t>(us);
                ctx.gpr[rd] = static_cast<uint32_t>(r);
                if (us >> 32) ctx.xer |= 0x20000000u; else ctx.xer &= ~0x20000000u;
                SetXerOv(ctx, ss != r);
                if (rc) SetCr0FromI32(ctx, r);
                pc = nextPc;
                return;
            }
            case 200u: {  // subfzeo[.]
                const uint32_t ca = (ctx.xer >> 29) & 1u;
                const uint64_t us = uint64_t{~ctx.gpr[ra]} + ca;
                const int64_t ss = -int64_t{static_cast<int32_t>(ctx.gpr[ra])} - (1 - int64_t{ca});
                const int32_t r = static_cast<int32_t>(us);
                ctx.gpr[rd] = static_cast<uint32_t>(r);
                if (us >> 32) ctx.xer |= 0x20000000u; else ctx.xer &= ~0x20000000u;
                SetXerOv(ctx, ss != r);
                if (rc) SetCr0FromI32(ctx, r);
                pc = nextPc;
                return;
            }
            case 234u: {  // addmeo[.]
                const uint32_t ca = (ctx.xer >> 29) & 1u;
                const uint64_t us = uint64_t{ctx.gpr[ra]} + 0xFFFFFFFFull + ca;
                const int64_t ss = int64_t{static_cast<int32_t>(ctx.gpr[ra])} - 1 + int64_t{ca};
                const int32_t r = static_cast<int32_t>(us);
                ctx.gpr[rd] = static_cast<uint32_t>(r);
                if (us >> 32) ctx.xer |= 0x20000000u; else ctx.xer &= ~0x20000000u;
                SetXerOv(ctx, ss != r);
                if (rc) SetCr0FromI32(ctx, r);
                pc = nextPc;
                return;
            }
            case 232u: {  // subfmeo[.]
                const uint32_t ca = (ctx.xer >> 29) & 1u;
                const uint64_t us = uint64_t{~ctx.gpr[ra]} + 0xFFFFFFFFull + ca;
                const int64_t ss = -1 - int64_t{static_cast<int32_t>(ctx.gpr[ra])} - (1 - int64_t{ca});
                const int32_t r = static_cast<int32_t>(us);
                ctx.gpr[rd] = static_cast<uint32_t>(r);
                if (us >> 32) ctx.xer |= 0x20000000u; else ctx.xer &= ~0x20000000u;
                SetXerOv(ctx, ss != r);
                if (rc) SetCr0FromI32(ctx, r);
                pc = nextPc;
                return;
            }
            default:
                break;
            }
        }

        switch (xo) {
        case 4u: {  // tw
            const int32_t a = static_cast<int32_t>(ctx.gpr[ra]);
            const int32_t b = static_cast<int32_t>(ctx.gpr[rb]);
            const uint32_t ua = ctx.gpr[ra], ub = ctx.gpr[rb];
            const bool trap = ((rd & 16u) && a < b) || ((rd & 8u) && a > b) || ((rd & 4u) && a == b) ||
                              ((rd & 2u) && ua < ub) || ((rd & 1u) && ua > ub);
            if (trap) {
                RT_LOGF(RT_TAG_RUNTIME, "[dragoon] guest trap (tw) at 0x%08X (w=0x%08X)\n", pc, w);
                SystemBridge::DumpCpuState(&ctx);
                std::abort();
            }
            pc = nextPc;
            return;
        }
        case 83u:  // mfmsr
            ctx.gpr[rd] = ctx.msr;
            pc = nextPc;
            return;
        case 146u:  // mtmsr
            ctx.msr = ctx.gpr[rd];
            pc = nextPc;
            return;
        case 150u: {  // stwcx. (reservation mismatch path from Dragoon)
            const uint32_t ea = (ra ? ctx.gpr[ra] : 0u) + ctx.gpr[rb];
            const bool match = (ctx.dragoon_reserve == ea);
            uint32_t nib = (ctx.xer >> 31) & 1u;
            if (match) {
                MemoryInline::FlatStore<uint32_t>(ea, ctx.gpr[rd]);
                nib |= 2u;  // EQ = 1 (store succeeded)
            }
            ctx.dragoon_reserve = DRAGOON_PPC_NONE;
            ctx.crv[0] = PpcCrvFromNibble(nib);
            pc = nextPc;
            return;
        }
        case 371u: {  // mftb / mftbu
            const uint32_t tbr = DecodeSpr(w);
            if (tbr == 268u) ctx.gpr[rd] = PPC_Mftb();
            else if (tbr == 269u) ctx.gpr[rd] = PPC_Mftbu();
            else ctx.gpr[rd] = 0u;
            pc = nextPc;
            return;
        }
        case 339u: {  // mfspr
            ctx.gpr[rd] = PPC_ReadSpr(DecodeSpr(w));
            pc = nextPc;
            return;
        }
        case 467u: {  // mtspr
            PPC_WriteSpr(DecodeSpr(w), ctx.gpr[rd]);
            pc = nextPc;
            return;
        }
        case 512u: {  // mcrxr
            const uint32_t bf = rd >> 2;
            ctx.crv[bf] = PpcCrvFromNibble((ctx.xer >> 28) & 0xFu);
            ctx.xer &= 0x0FFFFFFFu;
            pc = nextPc;
            return;
        }
        case 533u: {  // lswx
            const uint32_t ea = (ra ? ctx.gpr[ra] : 0u) + ctx.gpr[rb];
            const uint32_t nb = ctx.xer & 0x7Fu;
            uint32_t r = rd;
            uint32_t shift = 24u;
            for (uint32_t i = 0; i < nb; ++i) {
                if (shift == 24u) ctx.gpr[r] = 0u;
                ctx.gpr[r] |= uint32_t{MemoryInline::FlatRead8(ea + i)} << shift;
                if (shift == 0u) { shift = 24u; r = (r + 1u) & 31u; }
                else { shift -= 8u; }
            }
            pc = nextPc;
            return;
        }
        case 661u: {  // stswx
            const uint32_t ea = (ra ? ctx.gpr[ra] : 0u) + ctx.gpr[rb];
            const uint32_t nb = ctx.xer & 0x7Fu;
            uint32_t r = rd;
            uint32_t shift = 24u;
            for (uint32_t i = 0; i < nb; ++i) {
                MemoryInline::FlatStore<uint8_t>(ea + i, static_cast<uint8_t>((ctx.gpr[r] >> shift) & 0xFFu));
                if (shift == 0u) { shift = 24u; r = (r + 1u) & 31u; }
                else { shift -= 8u; }
            }
            pc = nextPc;
            return;
        }
        case 982u: {  // icbi
            const uint32_t ea = ((ra ? ctx.gpr[ra] : 0u) + ctx.gpr[rb]) & ~31u;
            if (g_engine) dragoon_check(g_engine, ea, 32u);
            pc = nextPc;
            return;
        }
        case 1014u: {  // dcbz
            const uint32_t ea = ((ra ? ctx.gpr[ra] : 0u) + ctx.gpr[rb]) & ~31u;
            if (Memory::Contains(ea, 32u)) {
                std::memset(Memory::GetPointer(ea, 32u), 0, 32u);
                BrawlDirtyMemory::Mark(ea, 32u);
            }
            pc = nextPc;
            return;
        }
        case 54u:   // dcbst
        case 86u:   // dcbf
        case 246u:  // dcbtst
        case 278u:  // dcbt
        case 306u:  // tlbie
        case 470u:  // dcbi
        case 566u:  // tlbsync
        case 598u:  // sync
        case 854u:  // eieio
        case 210u:  // mtsr
        case 242u:  // mtsrin
            pc = nextPc;
            return;
        case 595u:  // mfsr
        case 659u:  // mfsrin
            ctx.gpr[rd] = 0u;
            pc = nextPc;
            return;
        default:
            break;
        }
        break;
    }

    case 56:  // psq_l
    case 57:  // psq_lu
    case 60:  // psq_st
    case 61: {  // psq_stu
        const bool isStore = (op == 60u || op == 61u);
        const bool isUpdate = (op == 57u || op == 61u);
        const bool W = ((w >> 15) & 1u) != 0u;
        const uint32_t I = (w >> 12) & 7u;
        int32_t d = static_cast<int32_t>(w & 0xFFFu);
        if (d & 0x800) d |= ~0xFFF;
        const uint32_t ea = (ra ? ctx.gpr[ra] : 0u) + static_cast<uint32_t>(d);
        const uint32_t gqr = ctx.gqr[I];
        if (!isStore) {
            const uint32_t ldType = (gqr >> 16) & 7u;
            const uint32_t ldScale = (gqr >> 24) & 63u;
            const uint32_t elem = GqrElemBytes(ldType);
            ctx.dragoon_fpr[rd][0] = Dequantize(ReadGuestScalar(ea, elem), ldType, ldScale);
            ctx.dragoon_fpr[rd][1] = W ? 1.0 : Dequantize(ReadGuestScalar(ea + elem, elem), ldType, ldScale);
            ctx.fpr[rd].d = ctx.dragoon_fpr[rd][0];
            ctx.dragoon_fpr_shadow[rd] = ctx.fpr[rd].raw;
        } else {
            const uint32_t stType = gqr & 7u;
            const uint32_t stScale = (gqr >> 8) & 63u;
            const uint32_t elem = GqrElemBytes(stType);
            WriteGuestScalar(ea, Quantize(ctx.dragoon_fpr[rd][0], stType, stScale), elem);
            if (!W) {
                WriteGuestScalar(ea + elem, Quantize(ctx.dragoon_fpr[rd][1], stType, stScale), elem);
            }
        }
        if (isUpdate && ra != 0u) ctx.gpr[ra] = ea;
        pc = nextPc;
        return;
    }

    case 63: {  // FPSCR instructions
        switch (xo) {
        case 583u: {  // mffs[.]
            const uint64_t val = 0xFFF8000000000000ull | uint64_t{ctx.fpscr};
            std::memcpy(&ctx.dragoon_fpr[rd][0], &val, sizeof(val));
            ctx.fpr[rd].raw = val;
            ctx.dragoon_fpr_shadow[rd] = val;
            if (rc) ctx.crv[1] = PpcCrvFromNibble((ctx.fpscr >> 28) & 0xFu);
            pc = nextPc;
            return;
        }
        case 711u: {  // mtfsf[.]
            const uint32_t fm = (w >> 17) & 0xFFu;
            uint64_t bits = 0;
            std::memcpy(&bits, &ctx.dragoon_fpr[rb][0], sizeof(bits));
            const uint32_t src = static_cast<uint32_t>(bits);
            uint32_t mask = 0u;
            for (int i = 0; i < 8; ++i) {
                if (fm & (1u << (7 - i))) mask |= (0xFu << (28 - i * 4));
            }
            ctx.fpscr = (ctx.fpscr & ~mask) | (src & mask);
            MkwApplyHostNiMode(ctx.fpscr);
            if (rc) ctx.crv[1] = PpcCrvFromNibble((ctx.fpscr >> 28) & 0xFu);
            pc = nextPc;
            return;
        }
        case 134u: {  // mtfsfi[.]
            const uint32_t crfd = rd >> 2;
            const uint32_t imm = (w >> 12) & 0xFu;
            const uint32_t shift = (7u - crfd) * 4u;
            ctx.fpscr = (ctx.fpscr & ~(0xFu << shift)) | (imm << shift);
            MkwApplyHostNiMode(ctx.fpscr);
            if (rc) ctx.crv[1] = PpcCrvFromNibble((ctx.fpscr >> 28) & 0xFu);
            pc = nextPc;
            return;
        }
        case 70u: {  // mtfsb0[.]
            ctx.fpscr &= ~(1u << (31u - rd));
            MkwApplyHostNiMode(ctx.fpscr);
            if (rc) ctx.crv[1] = PpcCrvFromNibble((ctx.fpscr >> 28) & 0xFu);
            pc = nextPc;
            return;
        }
        case 38u: {  // mtfsb1[.]
            ctx.fpscr |= (1u << (31u - rd));
            MkwApplyHostNiMode(ctx.fpscr);
            if (rc) ctx.crv[1] = PpcCrvFromNibble((ctx.fpscr >> 28) & 0xFu);
            pc = nextPc;
            return;
        }
        case 64u: {  // mcrfs
            const uint32_t crfd = rd >> 2;
            const uint32_t crfs = ra >> 2;
            const uint32_t shift = (7u - crfs) * 4u;
            ctx.crv[crfd] = PpcCrvFromNibble((ctx.fpscr >> shift) & 0xFu);
            // Clear sticky exception bits copied by mcrfs.
            constexpr uint32_t kClearMasks[8] = {
                0x9FF80000u, 0x00000000u, 0x00000000u, 0x00000000u,
                0x00000000u, 0x00000000u, 0x00000000u, 0x00000000u
            };
            ctx.fpscr &= ~(kClearMasks[crfs] & (0xFu << shift));
            pc = nextPc;
            return;
        }
        default:
            break;
        }
        break;
    }

    default:
        break;
    }

    RT_LOGF(RT_TAG_RUNTIME, "[dragoon] FATAL: unhandled DRAGOON_INTERPRET instruction at 0x%08X: word=0x%08X (op=%u xo=%u)\n",
            pc, w, op, xo);
    SystemBridge::DumpCpuState(&ctx);
    std::abort();
}

// ============================================================================
// Hook Management
// ============================================================================

HookSlot& GetOrCreateSlotLocked(uint32_t addr) {
    auto it = g_hookByAddr.find(addr);
    if (it != g_hookByAddr.end()) {
        return g_hooks[it->second];
    }
    const size_t idx = g_hooks.size();
    HookSlot slot;
    slot.addr = addr;
    slot.reason = kReasonFirstHook + static_cast<uint32_t>(idx);
    g_hooks.push_back(slot);
    g_hookByAddr[addr] = idx;
    return g_hooks.back();
}

void SyncSlotLocked(const HookSlot& slot) {
    if (!g_engine) return;
    if (slot.active) {
        dragoon_hook_stop(g_engine, slot.addr, slot.reason);
    } else {
        dragoon_unhook(g_engine, slot.addr);
    }
}

void InstallPcHookLocked(uint32_t addr, HookKind kind, bool enable) {
    HookSlot& slot = GetOrCreateSlotLocked(addr);
    if (slot.active && slot.kind == HookKind::NativeHle) {
        return;  // never overwrite a native HLE override
    }
    slot.kind = kind;
    slot.active = enable;
    SyncSlotLocked(slot);
}

void RunEngineLoop(CpuContext* ctx, uint32_t entryAddr, bool startOriginal, bool setReturnSentinel) {
    if (!g_engine) {
        Initialize();
    }
    CpuContext& c = *(ctx ? ctx : &GetPersistentCpuContext());
    const bool needContextScope = (TryGetCpuContext() != &c);

    struct OptionalScope {
        CpuContext* prev = nullptr;
        uint32_t savedMxcsr = 0;
        bool active = false;
        OptionalScope(CpuContext* target, bool enable) : active(enable) {
            if (active) {
                prev = g_currentCpuContext;
                g_currentCpuContext = target;
                savedMxcsr = MkwGetHostFpControl();
                MkwApplyHostNiMode(target->fpscr);
            }
        }
        ~OptionalScope() {
            if (active) {
                g_currentCpuContext = prev;
                if (prev) MkwApplyHostNiMode(prev->fpscr);
                else MkwRestoreHostMxcsr(savedMxcsr);
            }
        }
    } ctxScope(&c, needContextScope);

    // Save outer Dragoon execution cursor so nested RunCall/RunOriginal calls restore cleanly.
    const uint32_t savedLr = c.lr;
    const uint64_t savedPc = c.dragoon_pc;
    const uint64_t savedNext = c.dragoon_next;
    struct RestoreScope {
        CpuContext& c;
        uint32_t lr;
        uint64_t pc;
        uint64_t next;
        bool restoreLr;
        ~RestoreScope() {
            FlushWgp(c);
            SyncFromDragoon(c);
            if (restoreLr) c.lr = lr;
            c.dragoon_pc = pc;
            c.dragoon_next = next;
        }
    } restore{c, savedLr, savedPc, savedNext, setReturnSentinel};

    PrepareContext(c);
    if (setReturnSentinel) {
        c.lr = kReturnSentinel;
    }
    c.dragoon_pc = entryAddr;
    c.dragoon_next = DRAGOON_NO_NEXT;
    c.pc = entryAddr;

    bool useOriginal = startOriginal;

    for (;;) {
        if (setReturnSentinel && c.dragoon_pc == kReturnSentinel) {
            return;
        }

        const dragoon_event ev = useOriginal ? dragoon_run_original(g_engine, &c)
                                             : dragoon_run(g_engine, &c);
        useOriginal = false;
        FlushWgp(c);

        if (ev.kind == DRAGOON_STOPPED || ev.kind == DRAGOON_DEADLINE) {
            continue;
        }

        if (ev.kind == DRAGOON_INTERPRET) {
            if (setReturnSentinel && c.dragoon_pc == kReturnSentinel) {
                return;
            }
            if (g_diag) {
                g_diagInterpret.fetch_add(1, std::memory_order_relaxed);
            }
            uint32_t pc = static_cast<uint32_t>(c.dragoon_pc);
            SyncFromDragoon(c);
            StepOne(c, pc);
            SyncToDragoon(c);
            c.dragoon_pc = pc;
            c.dragoon_next = DRAGOON_NO_NEXT;
            continue;
        }

        if (ev.kind == DRAGOON_HOOK) {
            if (ev.reason == kReasonReturn) {
                return;
            }
            if (g_diag) {
                g_diagHooks.fetch_add(1, std::memory_order_relaxed);
            }
            HookSlot slot;
            {
                std::lock_guard<std::mutex> lock(g_hooksMutex);
                const size_t idx = ev.reason - kReasonFirstHook;
                if (idx >= g_hooks.size()) {
                    RT_LOGF(RT_TAG_RUNTIME, "[dragoon] FATAL: unknown hook reason %u at pc=0x%08X\n",
                            ev.reason, static_cast<uint32_t>(c.dragoon_pc));
                    std::abort();
                }
                slot = g_hooks[idx];
                if (g_diag) {
                    ++g_diagHookCounts[slot.addr];
                }
            }

            SyncFromDragoon(c);

            switch (slot.kind) {
            case HookKind::NativeHle: {
                const uint32_t callerLr = c.lr;
                TryDispatchResolvedCpuTarget(slot.nativeInfo, &c);
                SyncToDragoon(c);
                c.dragoon_pc = callerLr;
                c.dragoon_next = DRAGOON_NO_NEXT;
                break;
            }

            case HookKind::OutlineDraw: {
                const bool wantOutline =
                    !((slot.outlinePass == 0 && c.gpr[4] != 6 && c.gpr[4] != 7) || g3dn::IsDrawSuppressed() ||
                      (!aurora_get_outlines_on() && aurora_get_shading() == 0));
                if (wantOutline) {
                    const FighterOutline::ModelState previous = FighterOutline::current;
                    auto& cur = FighterOutline::current;
                    const uint32_t model = c.gpr[3];
                    cur.pass = slot.outlinePass ? slot.outlinePass : (c.gpr[4] == 6 ? 1 : 2);
                    cur.character = FighterOutline::IsMainFighterModel(model, Memory::TryRead32);
                    cur.metal = cur.character && FighterOutline::UsesMetalMaterial(model, Memory::TryRead32);
                    cur.flatMaterial = cur.character && FighterOutline::UsesFlatOutlineMaterial(model, Memory::TryRead32);
                    cur.teamBattle = cur.character && FighterOutline::IsTeamBattle(Memory::TryRead32);
                    cur.depthScale = cur.character ? FighterOutline::DepthScale(model, Memory::TryRead32)
                                                   : std::array<float, 4>{0.f, 0.f, 1.f, 1.f};
                    cur.worldNormals = cur.character ? FighterOutline::SingularWorldNormals(model, Memory::TryRead32) : nullptr;
                    cur.distance = cur.character ? std::abs(std::bit_cast<float>(MemoryInline::FlatRead32(model + 0x98))) : 0.0f;
                    cur.Emit();
                    struct OutlineRestore {
                        FighterOutline::ModelState prev;
                        ~OutlineRestore() { prev.Emit(); FighterOutline::current = prev; }
                    } outlineRestore{previous};
                    const uint32_t callerLr = c.lr;
                    RunOriginal(&c, slot.addr);
                    SyncToDragoon(c);
                    c.dragoon_pc = callerLr;
                    c.dragoon_next = DRAGOON_NO_NEXT;
                } else {
                    useOriginal = true;
                }
                break;
            }

            case HookKind::PcBrawlOnlineStage:
                BrawlOnline::Stage();
                SyncToDragoon(c);
                useOriginal = true;
                break;

            case HookKind::PcSeedCrossplayStage:
                BrawlRollback::SeedCrossplayStage();
                SyncToDragoon(c);
                useOriginal = true;
                break;

            case HookKind::PcRollbackLoopTop: {
                if (t_rollbackLoopDepth == 0) {
                    if (g_diag) {
                        static uint64_t s_loopCount = 0;
                        if ((++s_loopCount % 600u) == 0u) LogStats();
                    }
                    BrawlRollback::RunLoop(&c, [](CpuContext* loopCtx) {
                        ++t_rollbackLoopDepth;
                        RunEngineLoop(loopCtx, 0x800171B4u, /*startOriginal=*/true, /*setReturnSentinel=*/false);
                        --t_rollbackLoopDepth;
                    });
                    SyncToDragoon(c);
                    c.dragoon_pc = 0x800171B4u;
                    c.dragoon_next = DRAGOON_NO_NEXT;
                } else {
                    useOriginal = true;
                }
                break;
            }

            case HookKind::PcOnlineFrameEnd:
                if (t_rollbackLoopDepth > 0 && BrawlOnlineCore::Enabled() && BrawlOnlineCore::FrameEnd(&c)) {
                    SyncToDragoon(c);
                    c.dragoon_pc = 0x80017508u;
                    c.dragoon_next = DRAGOON_NO_NEXT;
                } else {
                    SyncToDragoon(c);
                    useOriginal = true;
                }
                break;

            case HookKind::PcRollbackLoopEnd:
                if (t_rollbackLoopDepth > 0) {
                    if (BrawlOnlineCore::Enabled()) {
                        BrawlOnlineCore::LoopEnd(&c);
                    }
                    return;  // ends this RunLoop pass
                }
                useOriginal = true;
                break;

            case HookKind::PcRollbackLoopFix1:
                if (t_rollbackLoopDepth > 0 && BrawlRollback::DrivesLoop()) {
                    c.gpr[20] = 1u;
                }
                SyncToDragoon(c);
                useOriginal = true;
                break;

            case HookKind::PcRollbackLoopFix2:
                if (t_rollbackLoopDepth > 0 && BrawlRollback::DrivesLoop()) {
                    c.gpr[20] = 1u;
                    Memory::Write32(c.gpr[23] + 0xFCu, Memory::Read16(c.gpr[23] + 0xF8u));
                }
                SyncToDragoon(c);
                useOriginal = true;
                break;

            case HookKind::PcOnlineSound: {
                if (BrawlOnlineCore::Enabled()) {
                    const uint32_t to = BrawlOnlineCore::SoundHook(&c, slot.addr);
                    SyncToDragoon(c);
                    if (to != slot.addr) {
                        c.dragoon_pc = to;
                        c.dragoon_next = DRAGOON_NO_NEXT;
                        break;
                    }
                }
                useOriginal = true;
                break;
            }

            case HookKind::PcRollbackRun: {
                const uint32_t callerLr = c.lr;
                BrawlRollback::Run(&c, [](CpuContext* rcCtx) { RunOriginal(rcCtx, 0x80017618u); });
                SyncToDragoon(c);
                c.dragoon_pc = callerLr;
                c.dragoon_next = DRAGOON_NO_NEXT;
                break;
            }

            case HookKind::PcRollbackUpdateSystem: {
                const uint32_t callerLr = c.lr;
                BrawlRollback::UpdateSystem(&c, [](CpuContext* rcCtx) { RunOriginal(rcCtx, 0x8002A210u); });
                SyncToDragoon(c);
                c.dragoon_pc = callerLr;
                c.dragoon_next = DRAGOON_NO_NEXT;
                break;
            }

            case HookKind::PcRollbackAnchorPads: {
                const uint32_t callerLr = c.lr;
                RunOriginal(&c, 0x80029438u);
                BrawlRollback::AnchorPads(false);
                SyncToDragoon(c);
                c.dragoon_pc = callerLr;
                c.dragoon_next = DRAGOON_NO_NEXT;
                break;
            }

            case HookKind::PcGeckoHandler: {
                const uint32_t callerLr = c.lr;
                const auto t0 = g_diag ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                RunOriginal(&c, 0x800018A8u);
                if (g_diag) {
                    const auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        std::chrono::steady_clock::now() - t0)
                                        .count();
                    g_diagGeckoCalls.fetch_add(1, std::memory_order_relaxed);
                    g_diagGeckoNs.fetch_add(static_cast<uint64_t>(dt), std::memory_order_relaxed);
                }
                CheckDirtyCodeImpl(0u);
                SyncToDragoon(c);
                c.dragoon_pc = callerLr;
                c.dragoon_next = DRAGOON_NO_NEXT;
                break;
            }
            }
        }
    }
}

// ============================================================================
// Direct inline dragoon_hook_call trampolines for pure leaf HLEs
// ============================================================================

uint64_t DragoonNoopHook(void*, void* state, uint64_t) {
    return static_cast<CpuContext*>(state)->lr;
}

uint64_t DragoonLeafIntHook(void* user, void* state, uint64_t) {
    auto& c = *static_cast<CpuContext*>(state);
    FlushWgp(c);
    static_cast<const TranslatedFunctionInfo*>(user)->rawCpuInvoker(&c);
    return c.lr;
}

uint64_t DragoonLeafFloatHook(void* user, void* state, uint64_t) {
    auto& c = *static_cast<CpuContext*>(state);
    FlushWgp(c);
    for (int i = 1; i <= 6; ++i) {
        std::memcpy(&c.fpr[i].raw, &c.dragoon_fpr[i][0], sizeof(uint64_t));
    }
    const uint64_t beforeF1 = c.fpr[1].raw;
    static_cast<const TranslatedFunctionInfo*>(user)->rawCpuInvoker(&c);
    if (c.fpr[1].raw != beforeF1) {
        std::memcpy(&c.dragoon_fpr[1][0], &c.fpr[1].raw, sizeof(double));
        c.dragoon_fpr_shadow[1] = c.fpr[1].raw;
    }
    return c.lr;
}

uint64_t DragoonOsGetTimeHook(void* user, void* state, uint64_t) {
    if (MemoryInline::FlatRead32(0x801E1B34u) != 0x7C6D42E6u) {
        return DRAGOON_ORIGINAL;
    }
    auto& c = *static_cast<CpuContext*>(state);
    static_cast<const TranslatedFunctionInfo*>(user)->rawCpuInvoker(&c);
    return c.lr;
}

// Fast inline path for uncontended OSLockMutex (0x801DEBB4) and OSUnlockMutex (0x801DEC90).
// Contended cases fall back to guest code (which calls OSSleepThread / OSWakeupThread HLEs).
uint64_t DragoonOsLockMutexHook(void* user, void* state, uint64_t) {
    auto& c = *static_cast<CpuContext*>(state);
    const uint32_t mutexPtr = c.gpr[3];
    if (mutexPtr != 0u) {
        const uint32_t currentThread = MemoryInline::FlatRead32(0x800000E4u);
        if (currentThread != 0u) {
            const uint32_t owner = MemoryInline::FlatRead32(mutexPtr + 0x08u);
            if (owner != 0u && owner != currentThread) {
                return DRAGOON_ORIGINAL;
            }
        }
    }
    static_cast<const TranslatedFunctionInfo*>(user)->rawCpuInvoker(&c);
    return c.lr;
}

uint64_t DragoonOsUnlockMutexHook(void* user, void* state, uint64_t) {
    auto& c = *static_cast<CpuContext*>(state);
    const uint32_t mutexPtr = c.gpr[3];
    if (mutexPtr != 0u && MemoryInline::FlatRead32(mutexPtr + 0x00u) != 0u) {
        // Wait queue is non-empty; check if this unlock will release the mutex.
        if (MemoryInline::FlatRead32(mutexPtr + 0x0Cu) <= 1u) {
            return DRAGOON_ORIGINAL;
        }
    }
    static_cast<const TranslatedFunctionInfo*>(user)->rawCpuInvoker(&c);
    return c.lr;
}

// Fast inline Locked-Cache DMA for ut::LC::StoreBlocks (0x8015D8BC) and LCStoreBlocks (0x801D7974):
// replaces two mtspr DMA_U/DMA_L DRAGOON_INTERPRET exits per call with a single direct memcpy.
uint64_t DragoonLcStoreBlocksHook(void*, void* state, uint64_t) {
    auto& c = *static_cast<CpuContext*>(state);
    const uint32_t dst = c.gpr[3] & 0x1FFFFFFFu;
    const uint32_t blocksArg = c.gpr[5];
    const uint32_t dmaU = ((blocksArg >> 2) & 31u) | dst;
    const uint32_t dmaL = c.gpr[4] | ((blocksArg << 2) & 12u);
    uint32_t blocks = ((dmaU & 0x1Fu) << 2) | ((dmaL >> 2) & 3u);
    if (blocks == 0u) blocks = 128u;
    const uint32_t memAddr = dmaU & ~0x1Fu;
    const uint32_t lcAddr = dmaL & ~0x1Fu;
    const uint32_t bytes = blocks * 32u;
    uint8_t* const mem = Memory::GetPointer(memAddr, bytes);
    uint8_t* const lc = Memory::GetPointer(lcAddr, bytes);
    if (mem != nullptr && lc != nullptr) {
        if ((dmaL & 0x10u) != 0u) {
            BrawlDirtyMemory::Mark(lcAddr, bytes);
            std::memcpy(lc, mem, bytes);
        } else {
            BrawlDirtyMemory::Mark(memAddr, bytes);
            std::memcpy(mem, lc, bytes);
            GxNotifyGuestRamDmaWrite(memAddr, bytes);
        }
    }
    PPC_WriteSpr(922u, dmaU);
    PPC_WriteSpr(923u, dmaL);
    c.gpr[3] = dst;
    c.gpr[6] = dmaL | 2u;
    return c.lr;
}

bool IsLeafNoopHle(uint32_t addr) {
    return addr == 0x801D50A0u ||  // PPCSync
           addr == 0x801D76A8u ||  // DCEnable
           addr == 0x801D7810u ||  // ICEnable
           addr == 0x801D7928u;    // LCDisable
}

bool IsLeafFloatGxHle(uint32_t addr) {
    return addr == 0x801F19E8u ||  // GXSetDispCopyYScale
           addr == 0x801F17B8u ||  // GXGetYScaleFactor
           addr == 0x801F421Cu ||  // GXSetFog
           addr == 0x801F2B44u ||  // GXInitTexObjLOD
           addr == 0x801F5448u ||  // GXSetViewportJitter
           addr == 0x801F5484u;    // GXSetViewport
}

bool IsLeafIntHle(const TranslatedFunctionInfo* info) {
    const uint32_t addr = info->address;
    if (addr == 0x801DCF10u ||  // OSDisableInterrupts
        addr == 0x801DCF24u ||  // OSEnableInterrupts
        addr == 0x801DCF38u ||  // OSRestoreInterrupts
        addr == 0x801D76BCu ||  // DCInvalidateRange
        addr == 0x801D76E8u ||  // DCFlushRange
        addr == 0x801D7748u ||  // DCFlushRangeNoSync
        addr == 0x801E1B54u ||  // __OSGetSystemTime
        addr == 0x801FAC98u ||  // DVDGetDriveStatus
        addr == 0x801FECA8u ||  // AIGetDMABytesLeft
        addr == 0x8020981Cu ||  // DSPCheckMailToDSP
        addr == 0x80209850u) {  // DSPSendMailToDSP
        return true;
    }
    // Pure leaf GX state/FIFO setters only (exclude DVD at 0x801F6xxx, GXInit, CopyDisp/CopyTex,
    // DrawDone/FinishInterruptHandler, and GXBegin outside DetClock).
    if (addr >= 0x801ED700u && addr < 0x801F6000u && info->name &&
        (std::strncmp(info->name, "GX", 2) == 0 || std::strncmp(info->name, "__GX", 4) == 0)) {
        if (addr == 0x801ED908u ||  // GXInit
            addr == 0x801F0A30u ||  // GXDrawDone
            addr == 0x801F0D2Cu ||  // GXFinishInterruptHandler
            addr == 0x801F1D24u ||  // GXCopyDisp
            addr == 0x801F1E60u ||  // GXCopyTex
            addr == 0x801F1088u ||  // GXBegin (promoted dynamically when DetClock::Enabled())
            IsLeafFloatGxHle(addr)) {
            return false;
        }
        return true;
    }
    return false;
}

}  // namespace

void NoteDolTextRange(uint32_t start, uint32_t size) {
    std::lock_guard<std::mutex> lock(g_rangesMutex);
    g_dolTextRanges.push_back({start, size});
}

void Initialize() {
    if (g_engine != nullptr) {
        return;
    }
    if (MemoryInline::g_leanBase == nullptr) {
        throw std::runtime_error("[dragoon] Memory::Init must run before DragoonBackend::Initialize");
    }

    g_diag = (std::getenv("BRAWL_DRAGOON_DIAG") != nullptr) || (std::getenv("BRAWL_DRAGOON_STATS") != nullptr);

    dragoon_options opts{};
    opts.layout.cycles = static_cast<int32_t>(offsetof(CpuContext, dragoon_cycles));
    opts.layout.deadline = static_cast<int32_t>(offsetof(CpuContext, dragoon_deadline));
    opts.layout.pc = static_cast<int32_t>(offsetof(CpuContext, dragoon_pc));
    opts.layout.next = static_cast<int32_t>(offsetof(CpuContext, dragoon_next));
    opts.layout.stop = static_cast<int32_t>(offsetof(CpuContext, dragoon_stop));
    opts.layout.table = static_cast<int32_t>(offsetof(CpuContext, dragoon_table));
    opts.layout.memory = static_cast<int32_t>(offsetof(CpuContext, dragoon_memory));
    opts.layout.calls = static_cast<int32_t>(offsetof(CpuContext, dragoon_calls));
    opts.user = nullptr;
    opts.fetch = DragoonFetch;
    opts.memory = 256ull << 20;  // 256 MiB code cache
    const unsigned hw = std::thread::hardware_concurrency();
    opts.threads = std::min(8u, std::max(1u, hw / 2u));
    opts.margin = false;
    opts.uncounted = true;
    opts.begin = nullptr;
    opts.isolated = (std::getenv("BRAWL_DRAGOON_NO_FORWARD") == nullptr);
    opts.liveness = DRAGOON_LIVE_REGION;
    if (const char* live = std::getenv("BRAWL_DRAGOON_LIVENESS")) {
        const int v = std::atoi(live);
        if (v >= 0 && v <= 2) opts.liveness = static_cast<uint32_t>(v);
    }

    dragoon_ppc_registers regs{};
    regs.gpr = static_cast<uint32_t>(offsetof(CpuContext, gpr));
    regs.fpr = static_cast<uint32_t>(offsetof(CpuContext, dragoon_fpr));
    regs.cr = static_cast<uint32_t>(offsetof(CpuContext, dragoon_cr));
    regs.lr = static_cast<uint32_t>(offsetof(CpuContext, lr));
    regs.ctr = static_cast<uint32_t>(offsetof(CpuContext, ctr));
    regs.ca = static_cast<uint32_t>(offsetof(CpuContext, dragoon_ca));
    regs.gqr = static_cast<uint32_t>(offsetof(CpuContext, gqr));
    regs.reserve = static_cast<uint32_t>(offsetof(CpuContext, dragoon_reserve));
    regs.reserved = static_cast<uint32_t>(offsetof(CpuContext, dragoon_reserved));

    // Checked 512 MiB window covering BOTH MEM1 (0x80000000..0x87FFFFFF) and MEM2 (0x90000000..0x94FFFFFF)
    // in Emissary's lean 1 GiB window, with dirty marks wired directly into BrawlDirtyMemory::leanBlocks.
    dragoon_marks dirty{};
    dirty.table = static_cast<int32_t>(MemoryInline::kLeanDirtyOffset);
    dirty.shift = 6u;
    dirty.beyond = 0u;

    dragoon_pipe wgp{};
    wgp.mask = 0xFFFFF000ull;
    wgp.value = 0xCC008000ull;
    wgp.cur = static_cast<int32_t>(offsetof(CpuContext, dragoon_pipe_cur));
    wgp.end = static_cast<int32_t>(offsetof(CpuContext, dragoon_pipe_end));
    const bool usePipe = (std::getenv("BRAWL_DRAGOON_NO_PIPE") == nullptr);

    // Checked memory window covering MEM1 (0x80..87), MEM2 (0x90..97), uncached MEM1/2 (0xC0..C7, 0xD0..D7),
    // AND Locked Cache (0xE0..E7) in Emissary's 1 GiB lean window (mask 0x3FFFFFFF), while excluding
    // WGP (0xCC008000) and MMIO (0xCC/0xCD: bit 27 == 1) and unmapped (< 0x80000000: bit 31 == 0).
    dragoon_ppc_memory mem{};
    mem.check_mask = 0x88000000u;
    mem.check_value = 0x80000000u;
    mem.offset_mask = 0x3FFFFFFFu;
    mem.load = DragoonSlowLoad;
    mem.store = DragoonSlowStore;
    mem.fast_store = DragoonFastStore;
    mem.pipe = usePipe ? &wgp : nullptr;
#if MKW_LEAN_DIRTY_MARKS
    mem.dirty = &dirty;
    mem.dirty_in_memory = true;
#else
    mem.dirty = nullptr;
    mem.dirty_in_memory = false;
#endif
    mem.has_msr = true;
    mem.msr = static_cast<uint32_t>(offsetof(CpuContext, msr));
    mem.has_pending = false;
    mem.pending = 0u;
    mem.guarded = false;
    mem.low = 0u;

    const dragoon_compute estimates[2] = {DragoonFres, DragoonFrsqrte};
    g_engine = dragoon_ppc_memory_new(&opts, &regs, estimates, &mem);
    if (!g_engine) {
        throw std::runtime_error("[dragoon] dragoon_ppc_memory_new failed");
    }

    dragoon_hook_stop(g_engine, kReturnSentinel, kReasonReturn);

    // Install Dragoon hooks for every registered native HLE override.
    // Verified pure leaf HLEs use dragoon_hook_call (no dragoon_run exit, no mutex, no full FP/CR sync).
    const auto natives = TranslatedFunctionRegistry::AllRegisteredNatives();
    size_t installed = 0;
    size_t inlineHooks = 0;
    {
        std::lock_guard<std::mutex> lock(g_hooksMutex);
        for (const TranslatedFunctionInfo* info : natives) {
            if (!info || !info->rawCpuInvoker) continue;
            const uint32_t addr = info->address;
            if (IsLeafNoopHle(addr)) {
                dragoon_hook_call(g_engine, addr, DragoonNoopHook, nullptr);
                ++inlineHooks;
            } else if (addr == 0x801E1B34u) {
                dragoon_hook_call(g_engine, addr, DragoonOsGetTimeHook, const_cast<TranslatedFunctionInfo*>(info));
                ++inlineHooks;
            } else if (addr == 0x801DEBB4u) {
                dragoon_hook_call(g_engine, addr, DragoonOsLockMutexHook, const_cast<TranslatedFunctionInfo*>(info));
                ++inlineHooks;
            } else if (addr == 0x801DEC90u) {
                dragoon_hook_call(g_engine, addr, DragoonOsUnlockMutexHook, const_cast<TranslatedFunctionInfo*>(info));
                ++inlineHooks;
            } else if (IsLeafFloatGxHle(addr)) {
                dragoon_hook_call(g_engine, addr, DragoonLeafFloatHook, const_cast<TranslatedFunctionInfo*>(info));
                ++inlineHooks;
            } else if (IsLeafIntHle(info)) {
                dragoon_hook_call(g_engine, addr, DragoonLeafIntHook, const_cast<TranslatedFunctionInfo*>(info));
                ++inlineHooks;
            } else {
                HookSlot& slot = GetOrCreateSlotLocked(addr);
                slot.kind = HookKind::NativeHle;
                slot.nativeInfo = info;
                slot.active = true;
                SyncSlotLocked(slot);
            }
            ++installed;
        }
    }

    // Inline Locked-Cache DMA store helpers (ut::LC::StoreBlocks and LCStoreBlocks).
    dragoon_hook_call(g_engine, 0x8015D8BCu, DragoonLcStoreBlocksHook, nullptr);
    dragoon_hook_call(g_engine, 0x801D7974u, DragoonLcStoreBlocksHook, nullptr);
    inlineHooks += 2u;

    SyncRuntimeHooks();

    // Ensure rollback memory saves/restores track and check only modified guest code lines.
    BrawlDirtyMemory::consumingMarks = [](uint32_t seq) { CheckDirtyCodeImpl(seq); };
    BrawlDirtyMemory::restoredMarks = [](uint32_t snapshotSeq) { OnMarksRestored(snapshotSeq); };

    // Precompile the DOL entry point so boot starts warm.
    const uint64_t entryPc = DolEntryPoint();
    const uint32_t defaultGqr[8] = {};
    dragoon_precompile(g_engine, &entryPc, 1u, defaultGqr);

    RT_LOG(RT_TAG_RUNTIME) << "[dragoon] Engine initialized (" << installed << " HLE hooks, " << inlineHooks
                           << " inline call hooks, " << (opts.memory >> 20) << " MiB code cache, " << opts.threads
                           << " compiler threads, liveness=" << opts.liveness
                           << ", isolated=" << (opts.isolated ? 1 : 0)
                           << ", pipe=" << (usePipe ? 1 : 0) << ")" << std::endl;
}

void Shutdown() {
    if (!g_engine) return;
    if (g_diag) {
        LogStats();
    }
    dragoon_free(g_engine);
    g_engine = nullptr;
}

void RunCall(CpuContext* ctx, uint32_t target) {
    RunEngineLoop(ctx, target, /*startOriginal=*/false, /*setReturnSentinel=*/true);
}

void RunOriginal(CpuContext* ctx, uint32_t target) {
    RunEngineLoop(ctx, target, /*startOriginal=*/true, /*setReturnSentinel=*/true);
}

void RunJump(CpuContext* ctx, uint32_t target) {
    RunEngineLoop(ctx, target, /*startOriginal=*/false, /*setReturnSentinel=*/false);
}

uint64_t CheckCode(uint32_t start, uint32_t bytes) {
    if (!g_engine || bytes == 0u) return 0;
    return dragoon_check(g_engine, start, bytes);
}

uint64_t InvalidateCode(uint32_t start, uint32_t bytes) {
    if (!g_engine || bytes == 0u) return 0;
    RefreshShadowRange(start, bytes);
    return dragoon_invalidate(g_engine, start, bytes);
}

void Flush() {
    if (!g_engine) return;
    {
        std::lock_guard<std::mutex> lock(g_codePagesMutex);
        if (MemoryInline::g_leanBase) {
            for (const auto& p : g_codePagesOwned) {
                std::memcpy(p->shadow, MemoryInline::g_leanBase + p->canonAddr, 4096u);
            }
        }
    }
    dragoon_flush(g_engine);
}

void CheckAllCode() {
    if (!g_engine) return;
    CheckDirtyCodeImpl(0u);
}

void SyncOutlineHooks() {
    if (!g_engine) return;
    const bool enable = aurora_get_outlines_on() || aurora_get_shading() != 0;
    struct Entry { uint32_t addr; uint8_t pass; };
    static constexpr Entry kEntries[4] = {
        {0x801AE668u, 0u},
        {0x801B21E8u, 0u},
        {0x801B1F50u, 1u},
        {0x801B2078u, 2u},
    };
    std::lock_guard<std::mutex> lock(g_hooksMutex);
    for (const auto& e : kEntries) {
        HookSlot& slot = GetOrCreateSlotLocked(e.addr);
        if (slot.active && slot.kind == HookKind::NativeHle) continue;
        slot.kind = HookKind::OutlineDraw;
        slot.outlinePass = e.pass;
        slot.active = enable;
        SyncSlotLocked(slot);
    }
}

void SyncRuntimeHooks() {
    if (!g_engine) return;
    const bool core = BrawlOnlineCore::Enabled();
    const bool rollback = core || (std::getenv("BRAWL_ROLLBACK_INPUT") != nullptr) ||
                          (std::getenv("BRAWL_ROLLBACK_LIVE") != nullptr) ||
                          (std::getenv("BRAWL_ONLINE_IPC") != nullptr);
    std::lock_guard<std::mutex> lock(g_hooksMutex);
    InstallPcHookLocked(0x80949BC0u, HookKind::PcBrawlOnlineStage, rollback);
    InstallPcHookLocked(0x809435F0u, HookKind::PcSeedCrossplayStage, rollback);
    InstallPcHookLocked(0x800171B4u, HookKind::PcRollbackLoopTop, rollback);
    InstallPcHookLocked(0x80017504u, HookKind::PcOnlineFrameEnd, core);
    InstallPcHookLocked(0x80017508u, HookKind::PcRollbackLoopEnd, rollback);
    InstallPcHookLocked(0x800172D0u, HookKind::PcRollbackLoopFix1, rollback);
    InstallPcHookLocked(0x8001730Cu, HookKind::PcRollbackLoopFix2, rollback);
    InstallPcHookLocked(0x801C9AACu, HookKind::PcOnlineSound, core);
    InstallPcHookLocked(0x801C9B54u, HookKind::PcOnlineSound, core);
    InstallPcHookLocked(0x801C9BFCu, HookKind::PcOnlineSound, core);
    InstallPcHookLocked(0x801C9C70u, HookKind::PcOnlineSound, core);
    InstallPcHookLocked(0x801BC684u, HookKind::PcOnlineSound, core);
    InstallPcHookLocked(0x80017618u, HookKind::PcRollbackRun, rollback && !core);
    InstallPcHookLocked(0x8002A210u, HookKind::PcRollbackUpdateSystem, rollback && !core);
    InstallPcHookLocked(0x80029438u, HookKind::PcRollbackAnchorPads, rollback);
    InstallPcHookLocked(0x800018A8u, HookKind::PcGeckoHandler, true);
    // In deterministic mode, GXBegin never pumps deferred VI callbacks and is a pure leaf HLE.
    if (DetClock::Enabled()) {
        if (const auto* info = TranslatedFunctionRegistry::FindByAddressPtr(0x801F1088u);
            info && info->rawCpuInvoker) {
            dragoon_hook_call(g_engine, 0x801F1088u, DragoonLeafIntHook, const_cast<TranslatedFunctionInfo*>(info));
        }
    }
}

void LogStats() {
    if (!g_engine) return;
    const dragoon_stats s = dragoon_get_stats(g_engine);
    RT_LOGF(RT_TAG_RUNTIME,
            "[dragoon] stats: regions=%llu insns=%llu code=%.2f MiB tables=%.2f MiB "
            "compile=%.1f ms longest=%.2f ms entered=%llu late=%llu (%.1f ms) "
            "changed=%llu context=%llu flushes=%llu interpret=%llu hooks=%llu "
            "slowLoad=%llu slowStore=%llu fifoSlow=%llu\n",
            static_cast<unsigned long long>(s.regions),
            static_cast<unsigned long long>(s.instructions),
            s.code / (1024.0 * 1024.0),
            s.tables / (1024.0 * 1024.0),
            s.nanoseconds / 1e6,
            s.longest / 1e6,
            static_cast<unsigned long long>(s.entered),
            static_cast<unsigned long long>(s.late),
            s.late_nanoseconds / 1e6,
            static_cast<unsigned long long>(s.changed),
            static_cast<unsigned long long>(s.context),
            static_cast<unsigned long long>(s.flushes),
            static_cast<unsigned long long>(g_diagInterpret.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(g_diagHooks.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(g_diagSlowLoads.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(g_diagSlowStores.load(std::memory_order_relaxed)),
            static_cast<unsigned long long>(g_diagFifoStores.load(std::memory_order_relaxed)));
    if (g_diag) {
        RT_LOGF(RT_TAG_RUNTIME,
                "[dragoon] gecko=%llu (%.1f ms) checkDirty=%llu (dirtyLines=%llu, changed=%llu, %.1f ms, pages=%zu) "
                "slow[lc=%llu uncached=%llu mmio=%llu unmapped=%llu]\n",
                static_cast<unsigned long long>(g_diagGeckoCalls.load(std::memory_order_relaxed)),
                g_diagGeckoNs.load(std::memory_order_relaxed) / 1e6,
                static_cast<unsigned long long>(g_diagCheckDirtyCalls.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(g_diagCheckDirtyLines.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(g_diagCheckDirtyChanged.load(std::memory_order_relaxed)),
                g_diagCheckDirtyNs.load(std::memory_order_relaxed) / 1e6,
                g_codePageCount.load(std::memory_order_relaxed),
                static_cast<unsigned long long>(g_diagSlowLc.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(g_diagSlowUncached.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(g_diagSlowMmio.load(std::memory_order_relaxed)),
                static_cast<unsigned long long>(g_diagSlowUnmapped.load(std::memory_order_relaxed)));
        {
            std::lock_guard<std::mutex> lock(g_diagInterpMutex);
            std::vector<std::pair<uint64_t, uint32_t>> top;
            for (const auto& [key, count] : g_diagInterpOps) top.emplace_back(count, key);
            std::sort(top.rbegin(), top.rend());
            for (size_t i = 0; i < std::min<size_t>(15, top.size()); ++i) {
                const uint32_t key = top[i].second;
                RT_LOGF(RT_TAG_RUNTIME, "[dragoon] interp op=%u xo=%u count=%llu sample_pc=0x%08X\n",
                        key >> 16, key & 0xFFFFu, static_cast<unsigned long long>(top[i].first),
                        g_diagInterpSamplePc[key]);
            }
        }
        {
            std::lock_guard<std::mutex> lock(g_hooksMutex);
            std::vector<std::pair<uint64_t, uint32_t>> top;
            for (const auto& [addr, count] : g_diagHookCounts) top.emplace_back(count, addr);
            std::sort(top.rbegin(), top.rend());
            for (size_t i = 0; i < std::min<size_t>(20, top.size()); ++i) {
                const auto it = g_hookByAddr.find(top[i].second);
                const char* name = (it != g_hookByAddr.end() && g_hooks[it->second].nativeInfo &&
                                    g_hooks[it->second].nativeInfo->name)
                                       ? g_hooks[it->second].nativeInfo->name
                                       : "pc_hook";
                RT_LOGF(RT_TAG_RUNTIME, "[dragoon] hook 0x%08X (%s) count=%llu\n",
                        top[i].second, name, static_cast<unsigned long long>(top[i].first));
            }
        }
    }
}

}  // namespace DragoonBackend
