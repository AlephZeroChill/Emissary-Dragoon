// Runtime glue shims for Emissary-Dragoon (MKW_DRAGOON=1).
// Replaces static-recompilation-specific subsystems (GuestCodePatch guard tables, optional
// native-body wrappers for AXFX/G3D/MTX/Gecko) with clean Dragoon-backed equivalents.

#include "abi_bridge.h"
#include "axfx_async.h"
#include "brawl_online_core.h"
#include "dragoon_backend.h"
#include "fighter_outline_runtime.h"
#include "g3d_native.h"
#include "game_switch_state.h"
#include "guest_code_patch.h"
#include "guest_float_abi.h"
#include "memory.h"
#include "runtime_log.h"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <vector>

// Static-recomp guard/hook/variant globals referenced by headers; unused under Dragoon.
extern "C" {
__attribute__((visibility("hidden"))) uint8_t g_mkwGuestCodePatched[1] = {0};
__attribute__((visibility("hidden"))) MkwNativeHookFn g_mkwNativeHook[4] = {};
const uint32_t g_mkwCodeVariantCount = 0;
const MkwCodeVariant g_mkwCodeVariants[1] = {};
const uint32_t g_mkwCodeVariantGuards[1] = {};
const uint32_t g_mkwCodeVariantWords[1] = {};
const uint32_t g_mkwCodeVariantRegionCount = 0;
const uint32_t g_mkwCodeVariantRegions[1] = {};
const MkwGuestFloatAbi g_mkwGuestFloatAbi[1] = {};
const uint32_t g_mkwGuestFloatAbiCount = 0;
void GX_HLE_MaterializeVertexStateSlow(int) {}
}  // extern "C"

void G3dNativeNoteScene() {}
void G3dNativeLogStats(double) {
    if (std::getenv("BRAWL_DRAGOON_STATS") != nullptr) {
        DragoonBackend::LogStats();
    }
}
void GameNativesLogStats(double) {}

#if !MKW_BRAWL_ONLINE_CORE
namespace BrawlOnlineCore {
bool Enabled() { return false; }
void Start() {}
void Shutdown() {}
void RunLoop(CpuContext* ctx, Pass pass) { if (pass) pass(ctx); }
bool FrameEnd(CpuContext*) { return false; }
void LoopEnd(CpuContext*) {}
bool DrivesLoop() { return false; }
uint32_t SoundHook(CpuContext*, uint32_t pc) { return pc; }
void StageCreate(CpuContext*) {}
void StageFile(CpuContext*) {}
void PadRead(CpuContext*) {}
void PadThreadUpdated(CpuContext*) {}
void HarnessPads(void*) {}
void HarnessPeekPads(void*) {}
void HostPadsRead(void*) {}
void TracePresent(std::chrono::steady_clock::time_point, std::chrono::steady_clock::time_point, bool) {}
bool SampleForSuggestions() { return false; }
void NoteLocalPads(const void*) {}
void DrawUi(float) {}
bool UiBlocksInput() { return false; }
void ApplyDolphinControls(PADStatus*, bool) {}
bool DolphinControlsRumble(int32_t, bool) { return false; }
bool Playback() { return false; }
bool InSession() { return false; }
int32_t MotorPad(int32_t chan, uint32_t* generation) {
    if (generation) *generation = 0;
    return chan;
}
bool DolphinControlsActive() { return false; }
int DolphinControlsSiDevice(int) { return 0; }
std::string DolphinControlsDevice(int) { return {}; }
bool DolphinControlsUseKey(const char*) { return false; }
bool DolphinControllersAvailable() { return false; }
bool DolphinControllersShowing() { return false; }
bool OpenDolphinControllers() { return false; }
}  // namespace BrawlOnlineCore
#endif

// AXFX runs synchronously in Dragoon guest PPC code; no background worker to join.
namespace AxfxAsync {
void Join() {}
}  // namespace AxfxAsync

// G3D native recorder / draw-suppression glue (used by GX HLE and rollback).
namespace g3dn {

MKW_TLS_CONSTINIT thread_local bool g_recJob = false;
MKW_TLS_CONSTINIT thread_local bool g_nativeDraw = false;
MKW_TLS_CONSTINIT thread_local bool g_recOn = false;
MKW_TLS_CONSTINIT thread_local bool g_recSuppress = false;
MKW_TLS_CONSTINIT thread_local int g_recDepth = 0;

namespace {
thread_local bool t_drawSuppressed = false;
}

void SetDrawSuppressed(bool suppressed) { t_drawSuppressed = suppressed; }
bool IsDrawSuppressed() { return t_drawSuppressed; }

void RecGuestWords(uint32_t* out, uint32_t addr, uint32_t words) {
    for (uint32_t i = 0; i < words; ++i) {
        out[i] = Memory::Read32(addr + i * 4u);
    }
}

void RecEvent(uint8_t, const void*, uint32_t) {}

}  // namespace g3dn

// GuestCodePatch under Dragoon: Dragoon handles self-modifying code, Gecko hooks, and
// dynamically linked REL modules via dragoon_check / dragoon_invalidate.
namespace GuestCodePatch {
namespace {
std::atomic<bool> g_active{false};
}  // namespace

void Protect(uint32_t start, uint32_t end, const char*) {
    g_active.store(true, std::memory_order_release);
    if (end > start) {
        DragoonBackend::CheckCode(start, end - start);
    }
}

bool NoteWrite(uint32_t address) {
    DragoonBackend::CheckCode(address & ~3u, 8u);
    return true;
}

void Sync() {
    DragoonBackend::CheckAllCode();
}

void SyncFrame() {
    // PcGeckoHandler and BrawlDirtyMemory::consumingMarks already check dirty code lines.
}

void ResetPristine(uint32_t start, uint32_t end) {
    if (end > start) {
        DragoonBackend::InvalidateCode(start, end - start);
    }
}

void RecordPatch(uint32_t, uint32_t) {}
void Reapply(uint32_t, uint32_t) {}
bool Active() { return g_active.load(std::memory_order_acquire); }
void ReleaseBaked() {}

void RunPatched(CpuContext* ctx, uint32_t address) {
    DragoonBackend::RunOriginal(ctx, address);
}

void (*ContinuationAt(uint32_t))(CpuContext*) { return nullptr; }
bool ContinuationPossibleAt(uint32_t) { return false; }

void ModuleLinkedInPlace(uint32_t start, uint32_t end) {
    if (end > start) {
        DragoonBackend::InvalidateCode(start, end - start);
    }
}

void InterpretFromEnvironment() {}
void InterpretReplacedModule(uint32_t start, uint32_t end, const char*) {
    if (end > start) {
        DragoonBackend::InvalidateCode(start, end - start);
    }
}

void InterpretForHooks(uint32_t, const char*) {
    DragoonBackend::SyncRuntimeHooks();
}

void RedirectModule(uint32_t, uint32_t, uint32_t, const char*, std::vector<RedirectMove>) {}
void ClearRedirect(uint32_t) {}
void ForgetRedirectsInto(uint32_t, uint32_t) {}
std::vector<uint32_t> TranslatedFunctionsIn(uint32_t, uint32_t) { return {}; }
std::vector<uint8_t> SwitchState() { return {}; }
bool SetSwitchState(const std::vector<uint8_t>&) {
    DragoonBackend::Flush();
    return true;
}

}  // namespace GuestCodePatch
