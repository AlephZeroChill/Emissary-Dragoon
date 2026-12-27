# iOS build notes and Dragoon interpreter flags

Emissary does not yet have an Xcode / iOS target, but the guest execution path needed for an App Store-safe build is in
place through Dragoon's fast threaded C interpreter (`dragoon-interp`). This page records the build-time and run-time
flags for that mode and the small pieces of Emissary glue still needed when wiring up an iOS build.

## Why `dragoon-interp` for iOS

App Store Guideline 2.5.2 forbids generating or mapping executable code at run time (`PROT_EXEC`, `MAP_JIT`).
`dragoon-interp` meets that constraint:

- **Zero executable memory (`Backend::executable() == false`).** Bytecode regions and direct link patches live in plain
  `PROT_READ | PROT_WRITE` data arenas.
- **No JIT or private Apple APIs.** No `PROT_EXEC`, `MAP_JIT`, `pthread_jit_write_protect_np`, `sys_icache_invalidate`,
  `dlopen`, or `SIGSEGV` fault handlers.
- **iOS runtime settings in Dragoon.** On `target_os = "ios"`, `dragoon-runtime/src/os.rs` uses 16 KiB pages, omits
  Linux's `MAP_NORESERVE`, and compiles out `Rights::Execute`.
- **Single static Mach-O handler section.** All built-in handlers (`dragoon-interp/c/interp.c`) and Emissary's Project+
  direct chains (`wiicompiled/runtime/src/dragoon_pplus_ops.c`) are placed in one code-signed, 8-byte-aligned Mach-O
  section: `__TEXT,__dragoon_interp,regular,pure_instructions`. Compiled for `aarch64-apple-ios` with `-O3`, the combined
  section is ~63.7 KiB (41.1 KiB built-in + 22.6 KiB Project+ chains), well within the 512 KiB 16-bit computed-dispatch
  range and Apple Silicon's 192 KiB L1i cache.

## Build-time flags

### CMake (`wiicompiled/runtime/CMakeLists.txt`)

- `-DMKW_DRAGOON=ON` (default `ON`): run guest PowerPC code through Dragoon. Automatically forces `MKW_JIT=OFF`.
- `-DMKW_LEAN_MEMORY=ON` and `-DMKW_FLAT_MEMORY=OFF` (default): use the 1 GiB masked lean window with inline bounds
  checks and no fault handlers (`LeanWindow::g_aliased` and `g_storeView` stay off on Apple).
- `-DDRAGOON_DIR=<path>`: path to the Dragoon repository (`main` at commit `3004f02` or later, which carries the iOS
  page size, no-exec guard, and Mach-O section attribute).
- `wiicompiled/runtime/src/dragoon_pplus_ops.c` must be compiled with Clang using the same optimization flags
  (`-O3 -std=c11 -fno-math-errno -fno-trapping-math -fno-strict-aliasing`, already set in `CMakeLists.txt`) so its
  chain handlers are linked into `__TEXT,__dragoon_interp,regular,pure_instructions` alongside `interp.c`.

### Rust and C toolchain (Apple Silicon / iOS)

- **Clang version:** Xcode 16+ / Clang 19+ is recommended so both `__has_attribute(preserve_none)` and
  `__has_attribute(musttail)` are active on `arm64`. Older Clang builds fall back safely without `preserve_none`, at a
  performance cost.
- **Rust target:** `aarch64-apple-ios` for devices (`aarch64-apple-ios-sim` for Simulator), building the static library
  `dragoon-capi`:

  ```sh
  rustup target add aarch64-apple-ios
  SDKROOT="$(xcrun --sdk iphoneos --show-sdk-path)" \
  DRAGOON_CC="$(xcrun --sdk iphoneos -f clang)" \
  cargo build --release --package dragoon-capi --target aarch64-apple-ios
  ```

- **Optional profile build:** setting `DRAGOON_INTERP_PROFILE=1` when building `dragoon-interp` enables per-handler and
  pair/triple counters so `wiicompiled/runtime/src/dragoon_pplus_ops.c` can be re-tuned from Apple Silicon profiles.

## Run-time flags (`wiicompiled/runtime/src/dragoon_backend.cpp`)

All flags below are checked at `DragoonBackend::Initialize()` when `MKW_DRAGOON=ON`.

| Variable | Default | What it does |
|---|---|---|
| `BRAWL_DRAGOON_INTERP` | off | **Required for interpreter mode today.** Selects `dragoon_ppc_interp_memory_new_ex` instead of the JIT, disables guarded memory, and enables the interpreter's pure-leaf HLEs. On iOS this should default to on. |
| `BRAWL_DRAGOON_NO_CHAINS` | off | Disables the 395 Project+ direct handler chains (`dragoon_pplus_ops.c`). Diagnostic / A-B toggle. |
| `BRAWL_DRAGOON_NO_LC_FAST` | off | Disables the 256 KiB locked-cache fast window (`0xE0000000`–`0xE003FFFF`) in interpreter mode. |
| `BRAWL_DRAGOON_NO_INTERP_HLES` | off | Disables the extra pure-leaf HLE hooks (CHR keyframe readers, camera/light/env-tex matrices, `tan`, game natives) that are enabled by default under `BRAWL_DRAGOON_INTERP=1` using partial state sync (`dragoon_hook_call_ranges`). |
| `BRAWL_DRAGOON_INTERP_HLES` | off | Enables those same extra HLE hooks even when running the JIT. |
| `BRAWL_DRAGOON_NO_G3D_CALC`, `BRAWL_DRAGOON_NO_MTX`, `BRAWL_DRAGOON_NO_LC_HOOKS`, `BRAWL_DRAGOON_NO_MEMCPY`, `BRAWL_DRAGOON_NO_GAME_NATIVES` | off | Disables individual HLE hook groups (useful when bisecting a mismatch or measuring hook ROI). |
| `BRAWL_DRAGOON_LIVENESS` | `1` | Dragoon IR liveness level: `0` (block), `1` (`DRAGOON_LIVE_REGION`, default), or `2` (treats ABI scratch registers as dead across calls/returns — test carefully with Gecko codes). |
| `BRAWL_DRAGOON_NO_PIPE` | off | Disables the write-gather pipe fast path (`0xCC008000`). |
| `BRAWL_DRAGOON_NO_FORWARD` | off | Disables `opts.isolated` (forwarding across regions). |
| `BRAWL_DRAGOON_DIAG` / `BRAWL_DRAGOON_STATS` | off | Logs Dragoon compile and execution statistics. |

(Linux-only guarded-memory switches `BRAWL_DRAGOON_NO_GUARDED` and `BRAWL_DRAGOON_NO_LOW` do not apply on Apple
platforms; guarded memory is compiled under `#if defined(__linux__)` and is always off in interpreter mode.)

## Remaining Emissary work for an iOS target

1. **CMake platform & Cargo cross-build (`wiicompiled/runtime/CMakeLists.txt`):** add an `MKW_PLATFORM_IOS` branch
   (currently `APPLE` maps only to `MKW_PLATFORM_MACOS`, and `dragoon_build` invokes `cargo build` without `--target` or
   an iOS `SDKROOT`).
2. **Default to interpreter mode (`wiicompiled/runtime/src/dragoon_backend.cpp`):** default `useInterp` to `true` under
   `#if TARGET_OS_IPHONE`, and tune `opts.memory` (currently a 256 MiB bytecode arena reservation) if needed for iOS
   Jetsam limits.
3. **Lean memory under the iOS sandbox (`wiicompiled/runtime/src/lean_window.cpp`):** `MapSharedViews` aliases MEM1's
   mirrors with `shm_open` (falling back to `mkstemp` in `TMPDIR`). On iOS, `shm_open` can be restricted by the App
   Sandbox; replacing it with Mach `vm_remap` avoids temporary files and sandbox issues. Also verify `MAP_NORESERVE` in
   `Reserve()` against the iOS SDK headers.
4. **App packaging:** Xcode / `.ipa` bundle, SDL3 for iOS (`UIKit` / `Metal` / `GameController`), Aurora's Metal
   backend for `iphoneos`, and storing user-provided disc images and `UserData` inside the app's `Documents` container.
   (`HostContext` already uses static AArch64 assembly coroutines on `__APPLE__ && __aarch64__`, with no executable
   data mappings.)

## Current performance baseline

Measured on x86-64 Linux across three ranked Project+ replays (3 alternating rounds, distance-4 rollback, frames
`[600, 2400)`, 0 / 20,470 checksum mismatches) against Dragoon's x86-64 JIT:

- **Update time:** 3.28× JIT (10.66–11.84 ms mean, p95 14.55–16.62 ms)
- **Shown frame:** 3.01× JIT
- **Resimulated frame:** 3.85× JIT
- **Whole-process cycles:** 1.912× JIT

Apple Silicon hardware has not been measured yet. Register-carried accumulators (`acc_i`/`acc_f`) and pinned `r1` are
expected to recover more overhead on Apple M/A-series cores than on x86-64, where store-to-load forwarding latency is
much lower, and `dragoon_pplus_ops.c` can be re-profiled on device once the iOS build runs.
