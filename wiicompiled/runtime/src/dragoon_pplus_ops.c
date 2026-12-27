/* Project+-profiled direct-chained superinstructions for Dragoon's threaded interpreter.
 *
 * Selected from pure-gameplay ([750, 2350) boot-subtracted) dynamic bigram and trigram profiles
 * across three ranked Project+ matches. Each handler executes H1's body in the exact same
 * preserve_none + musttail calling convention and direct-tailcalls H2 (zero indirect jump).
 * Kept in Emissary so Dragoon stays completely guest- and game-agnostic. */

#include "dragoon.h"
#include "dragoon_interp.h"
#include "ops.h"

#define PPLUS_MARK_DIRTY(f, addr, nbytes)                                                                              \
    do {                                                                                                               \
        uint32_t _ds = (uint32_t)(f)->s0_dirty_shift;                                                                  \
        uintptr_t _db = (f)->s0_dirty_biased;                                                                          \
        *(uint8_t *)(_db + (uintptr_t)((addr) >> _ds)) = 1;                                                            \
        if ((nbytes) > 1u) {                                                                                           \
            *(uint8_t *)(_db + (uintptr_t)(((uint64_t)(addr) + ((nbytes) - 1u)) >> _ds)) = 1;                          \
        }                                                                                                              \
    } while (0)

/* Shared cold paths for chained handlers (keeps every hot chain handler frame-free). */
static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t pplus_cold_load_tail(DRAGOON_INTERP_PARAMS) {
    const DragoonColdExit *cold = (const DragoonColdExit *)(uintptr_t)pc[-1];
    uint64_t r = di_load_general(state, ram, &cyc, vregs, &acc_i, &acc_f, &pin0, &pin1, cold);
    if (DRAGOON_INTERP_UNLIKELY(r != 0)) return r;
    DRAGOON_INTERP_NEXT();
}

static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t pplus_cold_store_tail(DRAGOON_INTERP_PARAMS) {
    const DragoonColdExit *cold = (const DragoonColdExit *)(uintptr_t)pc[-1];
    uint64_t r = di_store_general(state, ram, &cyc, vregs, acc_i, acc_f, &pin0, &pin1, cold);
    if (DRAGOON_INTERP_UNLIKELY(r != 0)) return r;
    DRAGOON_INTERP_NEXT();
}

static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t pplus_cold_fwiden_v(DRAGOON_INTERP_PARAMS) {
    uint64_t u = di_fwiden_exact((uint32_t)vregs[di_b(insn)]);
    vregs[di_a(insn)] = u;
    acc_f = di_u64_to_f64(u);
    DRAGOON_INTERP_NEXT();
}

static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t pplus_cold_fused_fwiden(DRAGOON_INTERP_PARAMS) {
    uint64_t u = di_fwiden_exact((uint32_t)acc_i);
    vregs[di_a(insn)] = u;
    acc_f = di_u64_to_f64(u);
    DRAGOON_INTERP_NEXT();
}

static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t pplus_cold_ftof_32_64(DRAGOON_INTERP_PARAMS) {
    uint64_t u = di_ftof_nan(0, (uint32_t)vregs[di_b(insn)]);
    vregs[di_a(insn)] = u;
    acc_f = di_u64_to_f64(u);
    DRAGOON_INTERP_NEXT();
}

static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t pplus_cold_ftof_64_32(DRAGOON_INTERP_PARAMS) {
    uint32_t u = (uint32_t)di_ftof_nan(1, vregs[di_b(insn)]);
    vregs[di_a(insn)] = u;
    acc_f = di_u64_to_f64((uint64_t)u);
    DRAGOON_INTERP_NEXT();
}

#define PPLUS_COLD_FP32(name, expr)                                                                                    \
    static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t pplus_cold_##name(DRAGOON_INTERP_PARAMS) {                   \
        uint32_t ua = (uint32_t)vregs[di_b(insn)], ub = (uint32_t)vregs[di_c(insn)];                                   \
        float a = di_u32_to_f32(ua), b = di_u32_to_f32(ub);                                                            \
        uint32_t u = di_fix_nan32(di_frame(vregs)->setup->nan_rule, ua, ub, di_f32_to_u32(expr));                      \
        vregs[di_a(insn)] = u;                                                                                         \
        acc_f = di_u64_to_f64((uint64_t)u);                                                                            \
        DRAGOON_INTERP_NEXT();                                                                                         \
    }

#define PPLUS_COLD_FP64(name, expr)                                                                                    \
    static DRAGOON_INTERP_CC DRAGOON_INTERP_COLD uint64_t pplus_cold_##name(DRAGOON_INTERP_PARAMS) {                   \
        uint64_t ua = vregs[di_b(insn)], ub = vregs[di_c(insn)];                                                       \
        double a = di_u64_to_f64(ua), b = di_u64_to_f64(ub);                                                           \
        uint64_t u = di_fix_nan64(di_frame(vregs)->setup->nan_rule, ua, ub, di_f64_to_u64(expr));                      \
        vregs[di_a(insn)] = u;                                                                                         \
        acc_f = di_u64_to_f64(u);                                                                                      \
        DRAGOON_INTERP_NEXT();                                                                                         \
    }

PPLUS_COLD_FP32(fmul32, a * b)
PPLUS_COLD_FP32(fadd32, a + b)
PPLUS_COLD_FP32(fsub32, a - b)
PPLUS_COLD_FP64(fmul64, a * b)
PPLUS_COLD_FP64(fadd64, a + b)
PPLUS_COLD_FP64(fsub64, a - b)

/* Exported built-in Dragoon handler entry points (direct tail-call targets). */
extern DRAGOON_INTERP_CC uint64_t di_h_add32_ai_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_add32_av_a(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_add32_av_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_add32_p0i_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_add32_vi_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_add32_vv_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_add64_vv_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_and32_ai_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_and32_vi_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_and32_vv_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_and64_vi_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_and64_vv_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_br_a(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_check_addr32_fast_p0(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_cmp32_eq_ai_br(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_cmp32_eq_vi(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_cmp32_eq_vi_br(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_cmp32_eq_vv_br(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_cmp32_ne_ai_br(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_cmp32_ne_vi_br(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_cmp32_ne_vv_br(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_cmp32_sle_vi_br(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_cmp32_sle_vv_br(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_cmp32_slt_vi(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_cmp32_slt_vi_br(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_cmp32_slt_vv_br(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_cmp32_ule_vi_br(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_cmp32_ult_vi_br(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_cmp32_ult_vv_br(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_cmp32_vv(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_cmp64_eq_vi(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_cmp64_ne_vi(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_cmp64_vv(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_const32_to_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_const32_to_v2(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_const32_to_v_link_call_direct_limit(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_const32_to_v_link_return_direct_tbl_limit(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_const64_to_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_fadd32_vv_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_fadd64_vv_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_fcmp32_vv(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_fcmp64_vv(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_fma32_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_fmul32_vv_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_fmul64_vv_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_fsub32_vv_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_fsub64_vv_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_ftof_32_64_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_ftof_64_32_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_fused_add32_vi_cmp_ne_br(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_fused_check_addr32_ld32be(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_fused_check_addr32_tables2_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_fused_fcut_st32be_2_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_fused_fcut_st32be_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_fused_guard_cmp32_eq_vi(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_fused_ld32be_2_p0(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_fused_ld32be_2_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_fused_ld32be_4_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_fused_ld32be_fwiden_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_fused_sext32_cmp32_eq_vi_br(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_fused_sext32_sub64_vi(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_fused_shl32_add32_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_fused_shl32_and32_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_fused_shl32_or32_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_fused_shru32_and32_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_fused_st32be_2_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_fused_st32be_4_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_fused_st32be_p0_p0(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_fwiden_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_jmp(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_ld16be_u_chk(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_ld16be_u_v_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_ld32be_chk(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_ld32be_chk_a(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_ld32be_p0_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_ld32be_v_a(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_ld32be_v_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_ld64be_p0_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_ld64be_v_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_ld8u_chk(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_ld8u_v_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_link_call_direct_limit(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_link_call_direct_tbl_limit(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_link_return_direct_tbl_limit(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_mov2_vv(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_mov2_vv_jmp(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_mov3_vv(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_mov4_vv(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_mov_p0_link_call_direct_limit(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_mov_p0_link_return_direct_tbl_limit(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_mov_v_to_p0(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_mov_v_to_p0_jmp(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_mov_v_to_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_mov_v_to_v_jmp(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_mov_v_to_v_link_direct_tbl_limit(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_mov_v_to_v_link_return_direct_tbl_limit(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_mul32_vi_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_or32_vv_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_or64_vv_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_select_a(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_select_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_sext8_32_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_sext_32_64_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_shl32_vi_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_shl64_vv_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_shrs32_vi_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_shru32_vi_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_shru64_vi_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_st16be_chk(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_st16be_dirty_v_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_st16be_v_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_st32be_chk(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_st32be_dirty_p0_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_st32be_dirty_v_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_st32be_p0_a(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_st32be_p0_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_st32be_v_a(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_st32be_v_f(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_st32be_v_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_st64be_v_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_st8_chk(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_st8_v_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_sub32_vi_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_sub32_vv_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_sub64_vi_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_sub64_vv_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_trunc_64_32_v(DRAGOON_INTERP_PARAMS);
extern DRAGOON_INTERP_CC uint64_t di_h_xor64_vv_v(DRAGOON_INTERP_PARAMS);

/* H1 body templates (NEXT expands to DRAGOON_INTERP_CHAIN_TO(...)). */
#define PPLUS_BODY_DI_OP_ADD32_AI_V(NEXT) do { vregs[di_a(insn)] = acc_i = (uint32_t)((uint32_t)acc_i + di_uimm32(insn)); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_ADD32_AV_A(NEXT) do { acc_i = (uint32_t)((uint32_t)acc_i + (uint32_t)vregs[di_b(insn)]); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_ADD32_AV_V(NEXT) do { vregs[di_a(insn)] = acc_i = (uint32_t)((uint32_t)acc_i + (uint32_t)vregs[di_b(insn)]); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_ADD32_P0I_V(NEXT) do { vregs[di_a(insn)] = acc_i = (uint32_t)((uint32_t)pin0 + di_uimm32(insn)); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_ADD32_VI_V(NEXT) do { vregs[di_a(insn)] = acc_i = (uint32_t)((uint32_t)vregs[di_b(insn)] + di_uimm32(insn)); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_ADD32_VV_V(NEXT) do { vregs[di_a(insn)] = acc_i = (uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)vregs[di_c(insn)]); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_ADD64_VV_V(NEXT) do { vregs[di_a(insn)] = acc_i = vregs[di_b(insn)] + vregs[di_c(insn)]; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_AND32_AI_V(NEXT) do { vregs[di_a(insn)] = acc_i = (uint32_t)acc_i & di_uimm32(insn); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_AND32_VI_V(NEXT) do { vregs[di_a(insn)] = acc_i = (uint32_t)vregs[di_b(insn)] & di_uimm32(insn); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_AND32_VV_A(NEXT) do { acc_i = (uint32_t)vregs[di_b(insn)] & (uint32_t)vregs[di_c(insn)]; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_AND32_VV_V(NEXT) do { vregs[di_a(insn)] = acc_i = (uint32_t)vregs[di_b(insn)] & (uint32_t)vregs[di_c(insn)]; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_AND64_VI_V(NEXT) do { vregs[di_a(insn)] = acc_i = vregs[di_b(insn)] & (uint64_t)(int64_t)di_imm32(insn); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_AND64_VV_V(NEXT) do { vregs[di_a(insn)] = acc_i = vregs[di_b(insn)] & vregs[di_c(insn)]; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_CHECK_ADDR32_FAST_P0(NEXT) do { uint64_t _w = *pc++; uint32_t _rel = (uint32_t)pin0 + di_uimm32(insn); if (DRAGOON_INTERP_UNLIKELY(_rel > (uint32_t)_w)) { DRAGOON_INTERP_DISPATCH(pc + (int32_t)(_w >> 32)); } NEXT; } while (0)
#define PPLUS_BODY_DI_OP_CHECK_ADDR32_FAST_V(NEXT) do { uint64_t _w = *pc++; uint32_t _rel = (uint32_t)vregs[di_a(insn)] + di_uimm32(insn); if (DRAGOON_INTERP_UNLIKELY(_rel > (uint32_t)_w)) { DRAGOON_INTERP_DISPATCH(pc + (int32_t)(_w >> 32)); } NEXT; } while (0)
#define PPLUS_BODY_DI_OP_CLZ32_V(NEXT) do { uint32_t _x = (uint32_t)vregs[di_b(insn)]; vregs[di_a(insn)] = acc_i = (_x == 0) ? 32u : (uint32_t)__builtin_clz(_x); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_CMP32_EQ_VI(NEXT) do { vregs[di_a(insn)] = acc_i = ((uint32_t)vregs[di_b(insn)] == di_uimm32(insn)); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_CMP32_SLT_VI(NEXT) do { vregs[di_a(insn)] = acc_i = ((int32_t)vregs[di_b(insn)] < di_imm32(insn)); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_CMP32_VV(NEXT) do { uint32_t _x = (uint32_t)vregs[di_b(insn)], _y = (uint32_t)vregs[di_d(insn)]; uint64_t _r = 0; switch (di_c(insn)) { case 0: _r = _x == _y; break; case 1: _r = _x != _y; break; case 2: _r = (int32_t)_x < (int32_t)_y; break; case 3: _r = (int32_t)_x <= (int32_t)_y; break; case 4: _r = _x < _y; break; case 5: _r = _x <= _y; break; } vregs[di_a(insn)] = acc_i = _r; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_CMP64_EQ_VI(NEXT) do { vregs[di_a(insn)] = acc_i = (vregs[di_b(insn)] == (uint64_t)(int64_t)di_imm32(insn)); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_CMP64_NE_VI(NEXT) do { vregs[di_a(insn)] = acc_i = (vregs[di_b(insn)] != (uint64_t)(int64_t)di_imm32(insn)); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_CMP64_VV(NEXT) do { uint64_t _x = vregs[di_b(insn)], _y = vregs[di_d(insn)], _r = 0; switch (di_c(insn)) { case 0: _r = _x == _y; break; case 1: _r = _x != _y; break; case 2: _r = (int64_t)_x < (int64_t)_y; break; case 3: _r = (int64_t)_x <= (int64_t)_y; break; case 4: _r = _x < _y; break; case 5: _r = _x <= _y; break; } vregs[di_a(insn)] = acc_i = _r; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_CONST32_TO_V(NEXT) do { vregs[di_a(insn)] = acc_i = di_uimm32(insn); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_CONST32_TO_V2(NEXT) do { uint64_t _w = *pc++; vregs[di_a(insn)] = (uint32_t)_w; vregs[di_b(insn)] = (uint32_t)(_w >> 32); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_CONST64_TO_V(NEXT) do { vregs[di_a(insn)] = acc_i = *pc++; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_FADD32_VV_V(NEXT) do { float _a = di_u32_to_f32((uint32_t)vregs[di_b(insn)]), _b = di_u32_to_f32((uint32_t)vregs[di_c(insn)]); float _r = _a + _b; if (DRAGOON_INTERP_UNLIKELY(_r != _r)) { DRAGOON_INTERP_MUSTTAIL return pplus_cold_fadd32(DRAGOON_INTERP_ARGS(pc, insn)); } uint32_t _u = di_f32_to_u32(_r); vregs[di_a(insn)] = _u; acc_f = di_u64_to_f64((uint64_t)_u); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_FADD64_VV_V(NEXT) do { double _a = di_u64_to_f64(vregs[di_b(insn)]), _b = di_u64_to_f64(vregs[di_c(insn)]); double _r = _a + _b; if (DRAGOON_INTERP_UNLIKELY(_r != _r)) { DRAGOON_INTERP_MUSTTAIL return pplus_cold_fadd64(DRAGOON_INTERP_ARGS(pc, insn)); } vregs[di_a(insn)] = di_f64_to_u64(_r); acc_f = _r; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_FCMP32_VV(NEXT) do { uint32_t _ux = (uint32_t)vregs[di_b(insn)], _uy = (uint32_t)vregs[di_d(insn)]; float _x = di_u32_to_f32(_ux), _y = di_u32_to_f32(_uy); uint64_t _r = 0; switch (di_c(insn)) { case 6: _r = _x == _y; break; case 7: _r = _x < _y; break; case 8: _r = _x <= _y; break; case 9: _r = ((_ux & 0x7fffffffu) > 0x7f800000u) || ((_uy & 0x7fffffffu) > 0x7f800000u); break; } vregs[di_a(insn)] = acc_i = _r; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_FCMP64_VV(NEXT) do { uint64_t _ux = vregs[di_b(insn)], _uy = vregs[di_d(insn)]; double _x = di_u64_to_f64(_ux), _y = di_u64_to_f64(_uy); uint64_t _r = 0; switch (di_c(insn)) { case 6: _r = _x == _y; break; case 7: _r = _x < _y; break; case 8: _r = _x <= _y; break; case 9: _r = ((_ux & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL) || ((_uy & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL); break; } vregs[di_a(insn)] = acc_i = _r; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_FMUL32_VV_V(NEXT) do { float _a = di_u32_to_f32((uint32_t)vregs[di_b(insn)]), _b = di_u32_to_f32((uint32_t)vregs[di_c(insn)]); float _r = _a * _b; if (DRAGOON_INTERP_UNLIKELY(_r != _r)) { DRAGOON_INTERP_MUSTTAIL return pplus_cold_fmul32(DRAGOON_INTERP_ARGS(pc, insn)); } uint32_t _u = di_f32_to_u32(_r); vregs[di_a(insn)] = _u; acc_f = di_u64_to_f64((uint64_t)_u); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_FMUL64_VV_V(NEXT) do { double _a = di_u64_to_f64(vregs[di_b(insn)]), _b = di_u64_to_f64(vregs[di_c(insn)]); double _r = _a * _b; if (DRAGOON_INTERP_UNLIKELY(_r != _r)) { DRAGOON_INTERP_MUSTTAIL return pplus_cold_fmul64(DRAGOON_INTERP_ARGS(pc, insn)); } vregs[di_a(insn)] = di_f64_to_u64(_r); acc_f = _r; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_FSUB32_VV_V(NEXT) do { float _a = di_u32_to_f32((uint32_t)vregs[di_b(insn)]), _b = di_u32_to_f32((uint32_t)vregs[di_c(insn)]); float _r = _a - _b; if (DRAGOON_INTERP_UNLIKELY(_r != _r)) { DRAGOON_INTERP_MUSTTAIL return pplus_cold_fsub32(DRAGOON_INTERP_ARGS(pc, insn)); } uint32_t _u = di_f32_to_u32(_r); vregs[di_a(insn)] = _u; acc_f = di_u64_to_f64((uint64_t)_u); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_FSUB64_VV_V(NEXT) do { double _a = di_u64_to_f64(vregs[di_b(insn)]), _b = di_u64_to_f64(vregs[di_c(insn)]); double _r = _a - _b; if (DRAGOON_INTERP_UNLIKELY(_r != _r)) { DRAGOON_INTERP_MUSTTAIL return pplus_cold_fsub64(DRAGOON_INTERP_ARGS(pc, insn)); } vregs[di_a(insn)] = di_f64_to_u64(_r); acc_f = _r; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_FTOF_32_64_V(NEXT) do { uint32_t _ua = (uint32_t)vregs[di_b(insn)]; if (DRAGOON_INTERP_UNLIKELY((_ua & 0x7fffffffu) > 0x7f800000u)) { DRAGOON_INTERP_MUSTTAIL return pplus_cold_ftof_32_64(DRAGOON_INTERP_ARGS(pc, insn)); } double _dv = (double)di_u32_to_f32(_ua); vregs[di_a(insn)] = di_f64_to_u64(_dv); acc_f = _dv; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_FTOF_64_32_V(NEXT) do { uint64_t _ua = vregs[di_b(insn)]; if (DRAGOON_INTERP_UNLIKELY((_ua & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL)) { DRAGOON_INTERP_MUSTTAIL return pplus_cold_ftof_64_32(DRAGOON_INTERP_ARGS(pc, insn)); } uint32_t _u = di_f32_to_u32((float)di_u64_to_f64(_ua)); vregs[di_a(insn)] = _u; acc_f = di_u64_to_f64((uint64_t)_u); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_FUSED_CHECK_ADDR32_LD32BE(NEXT) do { uint32_t _b = (uint32_t)vregs[di_b(insn)]; uint64_t _w = *pc++; uint32_t _rel = _b + di_uimm32(insn); if (DRAGOON_INTERP_UNLIKELY(_rel > (uint32_t)_w)) { DRAGOON_INTERP_DISPATCH(pc + (int16_t)(_w >> 48)); } vregs[di_a(insn)] = acc_i = di_bswap32(di_rd32(ram + (uint32_t)(_b + (uint32_t)(int32_t)(int16_t)(uint16_t)(_w >> 32)))); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_FUSED_CHECK_ADDR32_LD8U(NEXT) do { uint32_t _b = (uint32_t)vregs[di_b(insn)]; uint64_t _w = *pc++; uint32_t _rel = _b + di_uimm32(insn); if (DRAGOON_INTERP_UNLIKELY(_rel > (uint32_t)_w)) { DRAGOON_INTERP_DISPATCH(pc + (int16_t)(_w >> 48)); } vregs[di_a(insn)] = acc_i = ram[(uint32_t)(_b + (uint32_t)(int32_t)(int16_t)(uint16_t)(_w >> 32))]; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_FUSED_CHECK_ADDR32_TABLES2_P0(NEXT) do { uint64_t _w = *pc++; uint32_t _rel = (uint32_t)pin0 + di_uimm32(insn); if (DRAGOON_INTERP_UNLIKELY(_rel > (uint32_t)_w)) { DRAGOON_INTERP_DISPATCH(pc + (int32_t)(_w >> 32)); } const DragoonInterpFrame *_f = di_frame(vregs); uint8_t *_d = _f->s0_dirty_ptr; uint32_t _sh = _f->s0_dirty_shift; _d[(_rel + (uint32_t)di_a(insn)) >> _sh] = 1; _d[(_rel + (uint32_t)di_b(insn)) >> _sh] = 1; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_FUSED_CHECK_ADDR32_TABLES2_V(NEXT) do { uint64_t _w = *pc++; uint32_t _rel = (uint32_t)vregs[di_a(insn)] + di_uimm32(insn); if (DRAGOON_INTERP_UNLIKELY(_rel > (uint32_t)_w)) { DRAGOON_INTERP_DISPATCH(pc + (int32_t)(_w >> 32)); } const DragoonInterpFrame *_f = di_frame(vregs); uint8_t *_d = _f->s0_dirty_ptr; uint32_t _sh = _f->s0_dirty_shift; _d[_rel >> _sh] = 1; _d[(_rel + (uint32_t)di_b(insn)) >> _sh] = 1; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_FUSED_FCUT_ST32BE_2_V(NEXT) do { uint64_t _w = *pc++; uint32_t _b = (uint32_t)vregs[di_c(insn)]; uint64_t _x0 = vregs[di_a(insn)], _x1 = vregs[di_b(insn)]; uint32_t _e0 = (uint32_t)((_x0 >> 52) & 0x7ffu), _e1 = (uint32_t)((_x1 >> 52) & 0x7ffu); uint32_t _r0 = DRAGOON_INTERP_UNLIKELY(_e0 >= 874u && _e0 <= 896u) ? di_fcut_exact(_x0) : (((uint32_t)(_x0 >> 32) & 0xc0000000u) | ((uint32_t)(_x0 >> 29) & 0x3fffffffu)); uint32_t _r1 = DRAGOON_INTERP_UNLIKELY(_e1 >= 874u && _e1 <= 896u) ? di_fcut_exact(_x1) : (((uint32_t)(_x1 >> 32) & 0xc0000000u) | ((uint32_t)(_x1 >> 29) & 0x3fffffffu)); di_wr32(ram + (uint32_t)(_b + (uint32_t)_w), di_bswap32(_r0)); di_wr32(ram + (uint32_t)(_b + (uint32_t)(_w >> 32)), di_bswap32(_r1)); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_FUSED_GUARD_CMP32_EQ_VI(NEXT) do { if (DRAGOON_INTERP_UNLIKELY((uint32_t)vregs[di_a(insn)] != (uint32_t)(int32_t)di_lo16(insn))) { DRAGOON_INTERP_DISPATCH(pc + di_hi16(insn)); } NEXT; } while (0)
#define PPLUS_BODY_DI_OP_FUSED_LD32BE_2_P0(NEXT) do { uint32_t _b = (uint32_t)pin0; uint32_t _v0 = di_bswap32(di_rd32(ram + (uint32_t)(_b + (uint32_t)(int32_t)di_lo16(insn)))); uint32_t _v1 = di_bswap32(di_rd32(ram + (uint32_t)(_b + (uint32_t)(int32_t)di_hi16(insn)))); vregs[di_a(insn)] = _v0; vregs[di_b(insn)] = acc_i = _v1; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_FUSED_LD32BE_2_V(NEXT) do { uint64_t _w = *pc++; uint32_t _b = (uint32_t)vregs[di_c(insn)]; uint32_t _v0 = di_bswap32(di_rd32(ram + (uint32_t)(_b + (uint32_t)_w))); uint32_t _v1 = di_bswap32(di_rd32(ram + (uint32_t)(_b + (uint32_t)(_w >> 32)))); vregs[di_a(insn)] = _v0; vregs[di_b(insn)] = acc_i = _v1; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_FUSED_LD32BE_4_V(NEXT) do { uint64_t _w = *pc++; uint32_t _b = (uint32_t)vregs[di_uhi16(insn)]; uint32_t _v0 = di_bswap32(di_rd32(ram + (uint32_t)(_b + (uint32_t)(int32_t)(int16_t)(uint16_t)_w))); uint32_t _v1 = di_bswap32(di_rd32(ram + (uint32_t)(_b + (uint32_t)(int32_t)(int16_t)(uint16_t)(_w >> 16)))); uint32_t _v2 = di_bswap32(di_rd32(ram + (uint32_t)(_b + (uint32_t)(int32_t)(int16_t)(uint16_t)(_w >> 32)))); uint32_t _v3 = di_bswap32(di_rd32(ram + (uint32_t)(_b + (uint32_t)(int32_t)(int16_t)(uint16_t)(_w >> 48)))); vregs[di_a(insn)] = _v0; vregs[di_b(insn)] = _v1; vregs[di_c(insn)] = _v2; vregs[di_d(insn)] = acc_i = _v3; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_FUSED_LD32BE_FWIDEN_V(NEXT) do { uint32_t _ua = di_bswap32(di_rd32(ram + (uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn)))); float _fv = di_u32_to_f32(_ua); if (DRAGOON_INTERP_UNLIKELY(_fv != _fv)) { acc_i = _ua; DRAGOON_INTERP_MUSTTAIL return pplus_cold_fused_fwiden(DRAGOON_INTERP_ARGS(pc, insn)); } double _dv = (double)_fv; vregs[di_a(insn)] = di_f64_to_u64(_dv); acc_f = _dv; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_FUSED_SEXT32_SUB64_VI(NEXT) do { vregs[di_a(insn)] = acc_i = (uint64_t)((int64_t)(int32_t)vregs[di_b(insn)] - (int64_t)di_imm32(insn)); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_FUSED_SHL32_ADD32_V(NEXT) do { vregs[di_a(insn)] = acc_i = (uint32_t)(((uint32_t)vregs[di_b(insn)] << (di_d(insn) & 31u)) + (uint32_t)vregs[di_c(insn)]); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_FUSED_SHL32_AND32_V(NEXT) do { uint32_t _m = (uint32_t)(*pc++); vregs[di_a(insn)] = acc_i = ((uint32_t)vregs[di_b(insn)] << (di_c(insn) & 31u)) & _m; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_FUSED_SHL32_OR32_V(NEXT) do { vregs[di_a(insn)] = acc_i = ((uint32_t)vregs[di_b(insn)] << (di_d(insn) & 31u)) | (uint32_t)vregs[di_c(insn)]; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_FUSED_SHRU32_AND32_V(NEXT) do { uint32_t _m = (uint32_t)(*pc++); vregs[di_a(insn)] = acc_i = ((uint32_t)vregs[di_b(insn)] >> (di_c(insn) & 31u)) & _m; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_FUSED_ST32BE_2_V(NEXT) do { uint64_t _w = *pc++; uint32_t _b = (uint32_t)vregs[di_c(insn)]; di_wr32(ram + (uint32_t)(_b + (uint32_t)_w), di_bswap32((uint32_t)vregs[di_a(insn)])); di_wr32(ram + (uint32_t)(_b + (uint32_t)(_w >> 32)), di_bswap32((uint32_t)vregs[di_b(insn)])); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_FUSED_ST32BE_4_V(NEXT) do { uint64_t _w = *pc++; uint32_t _b = (uint32_t)vregs[di_uhi16(insn)]; di_wr32(ram + (uint32_t)(_b + (uint32_t)(int32_t)(int16_t)(uint16_t)_w), di_bswap32((uint32_t)vregs[di_a(insn)])); di_wr32(ram + (uint32_t)(_b + (uint32_t)(int32_t)(int16_t)(uint16_t)(_w >> 16)), di_bswap32((uint32_t)vregs[di_b(insn)])); di_wr32(ram + (uint32_t)(_b + (uint32_t)(int32_t)(int16_t)(uint16_t)(_w >> 32)), di_bswap32((uint32_t)vregs[di_c(insn)])); di_wr32(ram + (uint32_t)(_b + (uint32_t)(int32_t)(int16_t)(uint16_t)(_w >> 48)), di_bswap32((uint32_t)vregs[di_d(insn)])); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_FUSED_ST32BE_P0_P0(NEXT) do { di_wr32(ram + (uint32_t)((uint32_t)pin0 + (uint32_t)di_imm32(insn)), di_bswap32((uint32_t)pin0)); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_FWIDEN_V(NEXT) do { uint32_t _ua = (uint32_t)vregs[di_b(insn)]; float _fv = di_u32_to_f32(_ua); if (DRAGOON_INTERP_UNLIKELY(_fv != _fv)) { DRAGOON_INTERP_MUSTTAIL return pplus_cold_fwiden_v(DRAGOON_INTERP_ARGS(pc, insn)); } double _dv = (double)_fv; vregs[di_a(insn)] = di_f64_to_u64(_dv); acc_f = _dv; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_LD16BE_U_V_V(NEXT) do { vregs[di_a(insn)] = acc_i = di_bswap16(di_rd16(ram + (uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn)))); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_LD32BE_CHK(NEXT) do { const DragoonInterpFrame *_f = di_frame(vregs); uint32_t _a = (uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn); pc += 1; if (DRAGOON_INTERP_UNLIKELY((_a & (uint32_t)_f->s0_check_mask) != (uint32_t)_f->s0_check_value)) { DRAGOON_INTERP_MUSTTAIL return pplus_cold_load_tail(DRAGOON_INTERP_ARGS(pc, insn)); } vregs[di_a(insn)] = acc_i = di_bswap32(di_rd32(ram + _a)); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_LD32BE_CHK_A(NEXT) do { const DragoonInterpFrame *_f = di_frame(vregs); uint32_t _a = (uint32_t)acc_i + (uint32_t)di_imm32(insn); pc += 1; if (DRAGOON_INTERP_UNLIKELY((_a & (uint32_t)_f->s0_check_mask) != (uint32_t)_f->s0_check_value)) { DRAGOON_INTERP_MUSTTAIL return pplus_cold_load_tail(DRAGOON_INTERP_ARGS(pc, insn)); } vregs[di_a(insn)] = acc_i = di_bswap32(di_rd32(ram + _a)); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_LD32BE_CHK_P0(NEXT) do { const DragoonInterpFrame *_f = di_frame(vregs); uint32_t _a = (uint32_t)pin0 + (uint32_t)di_imm32(insn); pc += 1; if (DRAGOON_INTERP_UNLIKELY((_a & (uint32_t)_f->s0_check_mask) != (uint32_t)_f->s0_check_value)) { DRAGOON_INTERP_MUSTTAIL return pplus_cold_load_tail(DRAGOON_INTERP_ARGS(pc, insn)); } vregs[di_a(insn)] = acc_i = di_bswap32(di_rd32(ram + _a)); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_LD32BE_CHK_TO_A(NEXT) do { const DragoonInterpFrame *_f = di_frame(vregs); uint32_t _a = (uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn); pc += 1; if (DRAGOON_INTERP_UNLIKELY((_a & (uint32_t)_f->s0_check_mask) != (uint32_t)_f->s0_check_value)) { DRAGOON_INTERP_MUSTTAIL return pplus_cold_load_tail(DRAGOON_INTERP_ARGS(pc, insn)); } acc_i = di_bswap32(di_rd32(ram + _a)); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_LD32BE_P0_V(NEXT) do { vregs[di_a(insn)] = acc_i = di_bswap32(di_rd32(ram + (uint32_t)((uint32_t)pin0 + (uint32_t)di_imm32(insn)))); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_LD32BE_V_A(NEXT) do { acc_i = di_bswap32(di_rd32(ram + (uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn)))); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_LD32BE_V_V(NEXT) do { vregs[di_a(insn)] = acc_i = di_bswap32(di_rd32(ram + (uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn)))); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_LD64BE_P0_V(NEXT) do { vregs[di_a(insn)] = acc_i = di_bswap64(di_rd64(ram + (uint32_t)((uint32_t)pin0 + di_uimm32(insn)))); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_LD64BE_V_V(NEXT) do { vregs[di_a(insn)] = acc_i = di_bswap64(di_rd64(ram + (uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn)))); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_LD8U_CHK(NEXT) do { const DragoonInterpFrame *_f = di_frame(vregs); uint32_t _a = (uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn); pc += 1; if (DRAGOON_INTERP_UNLIKELY((_a & (uint32_t)_f->s0_check_mask) != (uint32_t)_f->s0_check_value)) { DRAGOON_INTERP_MUSTTAIL return pplus_cold_load_tail(DRAGOON_INTERP_ARGS(pc, insn)); } vregs[di_a(insn)] = acc_i = ram[_a]; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_LD8U_V_V(NEXT) do { vregs[di_a(insn)] = acc_i = ram[(uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn))]; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_MOV2_VV(NEXT) do { vregs[di_a(insn)] = vregs[di_b(insn)]; vregs[di_c(insn)] = vregs[di_d(insn)]; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_MOV3_VV(NEXT) do { uint16_t _hi = di_uhi16(insn); vregs[di_a(insn)] = vregs[di_b(insn)]; vregs[di_c(insn)] = vregs[di_d(insn)]; vregs[(uint8_t)_hi] = vregs[(uint8_t)(_hi >> 8)]; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_MOV4_VV(NEXT) do { uint64_t _w = *pc++; uint16_t _hi = di_uhi16(insn); vregs[di_a(insn)] = vregs[di_b(insn)]; vregs[di_c(insn)] = vregs[di_d(insn)]; vregs[(uint8_t)_hi] = vregs[(uint8_t)(_hi >> 8)]; vregs[(uint8_t)_w] = vregs[(uint8_t)(_w >> 8)]; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_MOV_P0_TO_V(NEXT) do { vregs[di_a(insn)] = pin0; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_MOV_V_TO_P0(NEXT) do { pin0 = vregs[di_b(insn)]; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_MOV_V_TO_V(NEXT) do { vregs[di_a(insn)] = vregs[di_b(insn)]; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_MUL32_VI_V(NEXT) do { vregs[di_a(insn)] = acc_i = (uint32_t)((uint32_t)vregs[di_b(insn)] * di_uimm32(insn)); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_OR32_VV_V(NEXT) do { vregs[di_a(insn)] = acc_i = (uint32_t)vregs[di_b(insn)] | (uint32_t)vregs[di_c(insn)]; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_OR64_VV_V(NEXT) do { vregs[di_a(insn)] = acc_i = vregs[di_b(insn)] | vregs[di_c(insn)]; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_POLL_UNCOUNTED(NEXT) do { const DragoonInterpSetup *_s = di_frame(vregs)->setup; if (DRAGOON_INTERP_UNLIKELY(__atomic_load_n(state + _s->off_stop, __ATOMIC_RELAXED) != 0)) { DRAGOON_INTERP_DISPATCH(pc + di_imm32(insn)); } NEXT; } while (0)
#define PPLUS_BODY_DI_OP_SELECT_V(NEXT) do { vregs[di_a(insn)] = acc_i = (vregs[di_b(insn)] & 1u) ? vregs[di_c(insn)] : vregs[di_d(insn)]; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_SEXT_32_64_V(NEXT) do { vregs[di_a(insn)] = acc_i = (uint64_t)(int64_t)(int32_t)vregs[di_b(insn)]; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_SHL32_VI_V(NEXT) do { vregs[di_a(insn)] = acc_i = (uint32_t)vregs[di_b(insn)] << (di_uimm32(insn) & 31u); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_SHL64_VI_V(NEXT) do { vregs[di_a(insn)] = acc_i = vregs[di_b(insn)] << (di_uimm32(insn) & 63u); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_SHRS32_VI_V(NEXT) do { vregs[di_a(insn)] = acc_i = (uint32_t)((int32_t)vregs[di_b(insn)] >> (di_uimm32(insn) & 31u)); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_SHRU64_VI_V(NEXT) do { vregs[di_a(insn)] = acc_i = vregs[di_b(insn)] >> (di_uimm32(insn) & 63u); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_ST16BE_CHK(NEXT) do { const DragoonInterpFrame *_f = di_frame(vregs); uint32_t _a = (uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn); pc += 1; if (DRAGOON_INTERP_UNLIKELY((_a & (uint32_t)_f->s0_check_mask) != (uint32_t)_f->s0_check_value)) { DRAGOON_INTERP_MUSTTAIL return pplus_cold_store_tail(DRAGOON_INTERP_ARGS(pc, insn)); } PPLUS_MARK_DIRTY(_f, _a, 2u); di_wr16(ram + _a, di_bswap16((uint16_t)vregs[di_a(insn)])); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_ST16BE_DIRTY_V_V(NEXT) do { const DragoonInterpFrame *_f = di_frame(vregs); uint32_t _a = (uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn); PPLUS_MARK_DIRTY(_f, _a, 2u); di_wr16(ram + _a, di_bswap16((uint16_t)vregs[di_a(insn)])); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_ST32BE_CHK(NEXT) do { const DragoonInterpFrame *_f = di_frame(vregs); uint32_t _a = (uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn); pc += 1; if (DRAGOON_INTERP_UNLIKELY((_a & (uint32_t)_f->s0_check_mask) != (uint32_t)_f->s0_check_value)) { DRAGOON_INTERP_MUSTTAIL return pplus_cold_store_tail(DRAGOON_INTERP_ARGS(pc, insn)); } PPLUS_MARK_DIRTY(_f, _a, 4u); di_wr32(ram + _a, di_bswap32((uint32_t)vregs[di_a(insn)])); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_ST32BE_DIRTY_V_V(NEXT) do { const DragoonInterpFrame *_f = di_frame(vregs); uint32_t _a = (uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn); PPLUS_MARK_DIRTY(_f, _a, 4u); di_wr32(ram + _a, di_bswap32((uint32_t)vregs[di_a(insn)])); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_ST32BE_P0_V(NEXT) do { di_wr32(ram + (uint32_t)((uint32_t)pin0 + (uint32_t)di_imm32(insn)), di_bswap32((uint32_t)vregs[di_a(insn)])); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_ST32BE_V_A(NEXT) do { di_wr32(ram + (uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn)), di_bswap32((uint32_t)acc_i)); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_ST32BE_V_V(NEXT) do { di_wr32(ram + (uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn)), di_bswap32((uint32_t)vregs[di_a(insn)])); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_ST64BE_V_V(NEXT) do { di_wr64(ram + (uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn)), di_bswap64(vregs[di_a(insn)])); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_ST8_CHK(NEXT) do { const DragoonInterpFrame *_f = di_frame(vregs); uint32_t _a = (uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn); pc += 1; if (DRAGOON_INTERP_UNLIKELY((_a & (uint32_t)_f->s0_check_mask) != (uint32_t)_f->s0_check_value)) { DRAGOON_INTERP_MUSTTAIL return pplus_cold_store_tail(DRAGOON_INTERP_ARGS(pc, insn)); } PPLUS_MARK_DIRTY(_f, _a, 1u); ram[_a] = (uint8_t)vregs[di_a(insn)]; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_ST8_V_V(NEXT) do { ram[(uint32_t)((uint32_t)vregs[di_b(insn)] + (uint32_t)di_imm32(insn))] = (uint8_t)vregs[di_a(insn)]; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_SUB32_VI_V(NEXT) do { vregs[di_a(insn)] = acc_i = (uint32_t)((uint32_t)vregs[di_b(insn)] - di_uimm32(insn)); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_SUB32_VV_V(NEXT) do { vregs[di_a(insn)] = acc_i = (uint32_t)((uint32_t)vregs[di_b(insn)] - (uint32_t)vregs[di_c(insn)]); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_SUB64_VI_V(NEXT) do { vregs[di_a(insn)] = acc_i = vregs[di_b(insn)] - (uint64_t)(int64_t)di_imm32(insn); NEXT; } while (0)
#define PPLUS_BODY_DI_OP_SUB64_VV_V(NEXT) do { vregs[di_a(insn)] = acc_i = vregs[di_b(insn)] - vregs[di_c(insn)]; NEXT; } while (0)
#define PPLUS_BODY_DI_OP_TRUNC_64_32_V(NEXT) do { vregs[di_a(insn)] = acc_i = (uint32_t)vregs[di_b(insn)]; NEXT; } while (0)

#define PPLUS_CHAIN(op1, fn2, tag)                                                                                     \
    static DRAGOON_INTERP_HANDLER(pplus_ch_##tag) {                                                                    \
        PPLUS_BODY_##op1(DRAGOON_INTERP_CHAIN_TO(fn2));                                                                \
    }

#define PPLUS_CHAIN3(op1, ch2_fn, tag)                                                                                 \
    static DRAGOON_INTERP_HANDLER(pplus_ch3_##tag) {                                                                   \
        PPLUS_BODY_##op1(DRAGOON_INTERP_CHAIN_TO(ch2_fn));                                                             \
    }

PPLUS_CHAIN(DI_OP_ADD32_P0I_V, di_h_and32_vi_v, 0) /* 0.87% DI_OP_ADD32_P0I_V -> DI_OP_AND32_VI_V */
PPLUS_CHAIN(DI_OP_LD32BE_CHK_A, di_h_and32_ai_v, 1) /* 0.85% DI_OP_LD32BE_CHK_A -> DI_OP_AND32_AI_V */
PPLUS_CHAIN(DI_OP_FUSED_ST32BE_P0_P0, di_h_add32_p0i_v, 2) /* 0.85% DI_OP_FUSED_ST32BE_P0_P0 -> DI_OP_ADD32_P0I_V */
PPLUS_CHAIN(DI_OP_LD32BE_V_V, di_h_fwiden_v, 3) /* 0.75% DI_OP_LD32BE_V_V -> DI_OP_FWIDEN_V */
PPLUS_CHAIN(DI_OP_LD32BE_CHK, di_h_ld32be_chk_a, 4) /* 0.72% DI_OP_LD32BE_CHK -> DI_OP_LD32BE_CHK_A */
PPLUS_CHAIN(DI_OP_AND32_VI_V, di_h_fused_guard_cmp32_eq_vi, 5) /* 0.64% DI_OP_AND32_VI_V -> DI_OP_FUSED_GUARD_CMP32_EQ_VI */
PPLUS_CHAIN(DI_OP_AND32_VI_V, di_h_mov_v_to_v, 6) /* 0.62% DI_OP_AND32_VI_V -> DI_OP_MOV_V_TO_V */
PPLUS_CHAIN(DI_OP_MOV_V_TO_V, di_h_mov_p0_link_return_direct_tbl_limit, 7) /* 0.58% DI_OP_MOV_V_TO_V -> DI_OP_MOV_P0_LINK_RETURN_DIRECT_TBL_LIMIT */
PPLUS_CHAIN(DI_OP_FUSED_LD32BE_2_P0, di_h_fwiden_v, 8) /* 0.54% DI_OP_FUSED_LD32BE_2_P0 -> DI_OP_FWIDEN_V */
PPLUS_CHAIN(DI_OP_FUSED_CHECK_ADDR32_TABLES2_P0, di_h_fused_st32be_p0_p0, 9) /* 0.54% DI_OP_FUSED_CHECK_ADDR32_TABLES2_P0 -> DI_OP_FUSED_ST32BE_P0_P0 */
PPLUS_CHAIN(DI_OP_LD32BE_P0_V, di_h_add32_p0i_v, 10) /* 0.51% DI_OP_LD32BE_P0_V -> DI_OP_ADD32_P0I_V */
PPLUS_CHAIN(DI_OP_CHECK_ADDR32_FAST_P0, di_h_fused_ld32be_2_p0, 11) /* 0.49% DI_OP_CHECK_ADDR32_FAST_P0 -> DI_OP_FUSED_LD32BE_2_P0 */
PPLUS_CHAIN(DI_OP_FMUL32_VV_V, di_h_ftof_32_64_v, 12) /* 0.48% DI_OP_FMUL32_VV_V -> DI_OP_FTOF_32_64_V */
PPLUS_CHAIN(DI_OP_FWIDEN_V, di_h_ld64be_p0_v, 13) /* 0.45% DI_OP_FWIDEN_V -> DI_OP_LD64BE_P0_V */
PPLUS_CHAIN(DI_OP_LD64BE_P0_V, di_h_fused_ld32be_2_p0, 14) /* 0.44% DI_OP_LD64BE_P0_V -> DI_OP_FUSED_LD32BE_2_P0 */
PPLUS_CHAIN(DI_OP_CONST32_TO_V, di_h_link_call_direct_tbl_limit, 15) /* 0.44% DI_OP_CONST32_TO_V -> DI_OP_LINK_CALL_DIRECT_TBL_LIMIT */
PPLUS_CHAIN(DI_OP_MOV_V_TO_V, di_h_const32_to_v, 16) /* 0.42% DI_OP_MOV_V_TO_V -> DI_OP_CONST32_TO_V */
PPLUS_CHAIN(DI_OP_CONST64_TO_V, di_h_select_v, 17) /* 0.40% DI_OP_CONST64_TO_V -> DI_OP_SELECT_V */
PPLUS_CHAIN(DI_OP_CONST32_TO_V, di_h_const64_to_v, 18) /* 0.40% DI_OP_CONST32_TO_V -> DI_OP_CONST64_TO_V */
PPLUS_CHAIN(DI_OP_FUSED_FCUT_ST32BE_2_V, di_h_st64be_v_v, 19) /* 0.40% DI_OP_FUSED_FCUT_ST32BE_2_V -> DI_OP_ST64BE_V_V */
PPLUS_CHAIN(DI_OP_AND32_VI_V, di_h_link_return_direct_tbl_limit, 20) /* 0.40% DI_OP_AND32_VI_V -> DI_OP_LINK_RETURN_DIRECT_TBL_LIMIT */
PPLUS_CHAIN(DI_OP_ST64BE_V_V, di_h_fused_fcut_st32be_2_v, 21) /* 0.39% DI_OP_ST64BE_V_V -> DI_OP_FUSED_FCUT_ST32BE_2_V */
PPLUS_CHAIN(DI_OP_LD32BE_CHK_A, di_h_ld32be_chk_a, 22) /* 0.38% DI_OP_LD32BE_CHK_A -> DI_OP_LD32BE_CHK_A */
PPLUS_CHAIN(DI_OP_FWIDEN_V, di_h_ld32be_v_v, 23) /* 0.38% DI_OP_FWIDEN_V -> DI_OP_LD32BE_V_V */
PPLUS_CHAIN(DI_OP_FTOF_64_32_V, di_h_ftof_32_64_v, 24) /* 0.37% DI_OP_FTOF_64_32_V -> DI_OP_FTOF_32_64_V */
PPLUS_CHAIN(DI_OP_ADD32_P0I_V, di_h_st32be_v_v, 25) /* 0.37% DI_OP_ADD32_P0I_V -> DI_OP_ST32BE_V_V */
PPLUS_CHAIN(DI_OP_MOV2_VV, di_h_const32_to_v, 26) /* 0.36% DI_OP_MOV2_VV -> DI_OP_CONST32_TO_V */
PPLUS_CHAIN(DI_OP_CONST32_TO_V, di_h_select_v, 27) /* 0.36% DI_OP_CONST32_TO_V -> DI_OP_SELECT_V */
PPLUS_CHAIN(DI_OP_CMP32_SLT_VI, di_h_and32_vv_v, 28) /* 0.35% DI_OP_CMP32_SLT_VI -> DI_OP_AND32_VV_V */
PPLUS_CHAIN(DI_OP_CONST32_TO_V, di_h_st32be_v_v, 29) /* 0.35% DI_OP_CONST32_TO_V -> DI_OP_ST32BE_V_V */
PPLUS_CHAIN(DI_OP_SHL32_VI_V, di_h_cmp32_vv, 30) /* 0.34% DI_OP_SHL32_VI_V -> DI_OP_CMP32_VV */
PPLUS_CHAIN(DI_OP_CMP32_VV, di_h_cmp32_slt_vi, 31) /* 0.34% DI_OP_CMP32_VV -> DI_OP_CMP32_SLT_VI */
PPLUS_CHAIN(DI_OP_SHRS32_VI_V, di_h_shl32_vi_v, 32) /* 0.34% DI_OP_SHRS32_VI_V -> DI_OP_SHL32_VI_V */
PPLUS_CHAIN(DI_OP_FUSED_CHECK_ADDR32_LD32BE, di_h_fwiden_v, 33) /* 0.33% DI_OP_FUSED_CHECK_ADDR32_LD32BE -> DI_OP_FWIDEN_V */
PPLUS_CHAIN(DI_OP_CONST32_TO_V, di_h_jmp, 34) /* 0.32% DI_OP_CONST32_TO_V -> DI_OP_JMP */
PPLUS_CHAIN(DI_OP_CHECK_ADDR32_FAST_V, di_h_ld16be_u_v_v, 35) /* 0.31% DI_OP_CHECK_ADDR32_FAST_V -> DI_OP_LD16BE_U_V_V */
PPLUS_CHAIN(DI_OP_SEXT_32_64_V, di_h_sext_32_64_v, 36) /* 0.28% DI_OP_SEXT_32_64_V -> DI_OP_SEXT_32_64_V */
PPLUS_CHAIN(DI_OP_MOV4_VV, di_h_mov4_vv, 37) /* 0.28% DI_OP_MOV4_VV -> DI_OP_MOV4_VV */
PPLUS_CHAIN(DI_OP_SEXT_32_64_V, di_h_sub64_vv_v, 38) /* 0.28% DI_OP_SEXT_32_64_V -> DI_OP_SUB64_VV_V */
PPLUS_CHAIN(DI_OP_AND32_AI_V, di_h_mov_v_to_v_link_direct_tbl_limit, 39) /* 0.27% DI_OP_AND32_AI_V -> DI_OP_MOV_V_TO_V_LINK_DIRECT_TBL_LIMIT */
PPLUS_CHAIN(DI_OP_CONST32_TO_V, di_h_mov_v_to_p0, 40) /* 0.27% DI_OP_CONST32_TO_V -> DI_OP_MOV_V_TO_P0 */
PPLUS_CHAIN(DI_OP_FUSED_CHECK_ADDR32_LD32BE, di_h_ld32be_v_v, 41) /* 0.27% DI_OP_FUSED_CHECK_ADDR32_LD32BE -> DI_OP_LD32BE_V_V */
PPLUS_CHAIN(DI_OP_LD32BE_CHK, di_h_fwiden_v, 42) /* 0.27% DI_OP_LD32BE_CHK -> DI_OP_FWIDEN_V */
PPLUS_CHAIN(DI_OP_FTOF_32_64_V, di_h_fmul32_vv_v, 43) /* 0.26% DI_OP_FTOF_32_64_V -> DI_OP_FMUL32_VV_V */
PPLUS_CHAIN(DI_OP_CONST64_TO_V, di_h_and64_vv_v, 44) /* 0.26% DI_OP_CONST64_TO_V -> DI_OP_AND64_VV_V */
PPLUS_CHAIN(DI_OP_SELECT_V, di_h_const32_to_v, 45) /* 0.26% DI_OP_SELECT_V -> DI_OP_CONST32_TO_V */
PPLUS_CHAIN(DI_OP_ADD32_VI_V, di_h_add32_vi_v, 46) /* 0.26% DI_OP_ADD32_VI_V -> DI_OP_ADD32_VI_V */
PPLUS_CHAIN(DI_OP_SELECT_V, di_h_const64_to_v, 47) /* 0.25% DI_OP_SELECT_V -> DI_OP_CONST64_TO_V */
PPLUS_CHAIN(DI_OP_SUB64_VI_V, di_h_cmp32_ne_vi_br, 48) /* 0.25% DI_OP_SUB64_VI_V -> DI_OP_CMP32_NE_VI_BR */
PPLUS_CHAIN(DI_OP_ST32BE_P0_V, di_h_st32be_p0_v, 49) /* 0.25% DI_OP_ST32BE_P0_V -> DI_OP_ST32BE_P0_V */
PPLUS_CHAIN(DI_OP_FUSED_LD32BE_2_P0, di_h_add32_p0i_v, 50) /* 0.24% DI_OP_FUSED_LD32BE_2_P0 -> DI_OP_ADD32_P0I_V */
PPLUS_CHAIN(DI_OP_FCMP32_VV, di_h_cmp32_eq_ai_br, 51) /* 0.24% DI_OP_FCMP32_VV -> DI_OP_CMP32_EQ_AI_BR */
PPLUS_CHAIN(DI_OP_CONST32_TO_V, di_h_st8_chk, 52) /* 0.24% DI_OP_CONST32_TO_V -> DI_OP_ST8_CHK */
PPLUS_CHAIN(DI_OP_MOV3_VV, di_h_const32_to_v, 53) /* 0.24% DI_OP_MOV3_VV -> DI_OP_CONST32_TO_V */
PPLUS_CHAIN(DI_OP_FCMP32_VV, di_h_fcmp32_vv, 54) /* 0.24% DI_OP_FCMP32_VV -> DI_OP_FCMP32_VV */
PPLUS_CHAIN(DI_OP_FUSED_ST32BE_2_V, di_h_st32be_v_v, 55) /* 0.23% DI_OP_FUSED_ST32BE_2_V -> DI_OP_ST32BE_V_V */
PPLUS_CHAIN(DI_OP_FCMP64_VV, di_h_cmp32_eq_ai_br, 56) /* 0.23% DI_OP_FCMP64_VV -> DI_OP_CMP32_EQ_AI_BR */
PPLUS_CHAIN(DI_OP_FMUL64_VV_V, di_h_ftof_64_32_v, 57) /* 0.22% DI_OP_FMUL64_VV_V -> DI_OP_FTOF_64_32_V */
PPLUS_CHAIN(DI_OP_FUSED_LD32BE_2_P0, di_h_ld32be_p0_v, 58) /* 0.22% DI_OP_FUSED_LD32BE_2_P0 -> DI_OP_LD32BE_P0_V */
PPLUS_CHAIN(DI_OP_FSUB64_VV_V, di_h_ftof_64_32_v, 59) /* 0.22% DI_OP_FSUB64_VV_V -> DI_OP_FTOF_64_32_V */
PPLUS_CHAIN(DI_OP_FCMP64_VV, di_h_fcmp64_vv, 60) /* 0.22% DI_OP_FCMP64_VV -> DI_OP_FCMP64_VV */
PPLUS_CHAIN(DI_OP_MOV_V_TO_V, di_h_sub64_vv_v, 61) /* 0.21% DI_OP_MOV_V_TO_V -> DI_OP_SUB64_VV_V */
PPLUS_CHAIN(DI_OP_FUSED_SEXT32_SUB64_VI, di_h_cmp32_slt_vi_br, 62) /* 0.21% DI_OP_FUSED_SEXT32_SUB64_VI -> DI_OP_CMP32_SLT_VI_BR */
PPLUS_CHAIN(DI_OP_CONST64_TO_V, di_h_const32_to_v, 63) /* 0.21% DI_OP_CONST64_TO_V -> DI_OP_CONST32_TO_V */
PPLUS_CHAIN(DI_OP_CONST32_TO_V, di_h_ld64be_v_v, 64) /* 0.21% DI_OP_CONST32_TO_V -> DI_OP_LD64BE_V_V */
PPLUS_CHAIN(DI_OP_SUB32_VI_V, di_h_cmp32_ne_ai_br, 65) /* 0.21% DI_OP_SUB32_VI_V -> DI_OP_CMP32_NE_AI_BR */
PPLUS_CHAIN(DI_OP_ST32BE_V_V, di_h_const32_to_v, 66) /* 0.21% DI_OP_ST32BE_V_V -> DI_OP_CONST32_TO_V */
PPLUS_CHAIN(DI_OP_FADD32_VV_V, di_h_ftof_32_64_v, 67) /* 0.21% DI_OP_FADD32_VV_V -> DI_OP_FTOF_32_64_V */
PPLUS_CHAIN(DI_OP_AND32_AI_V, di_h_mov2_vv, 68) /* 0.21% DI_OP_AND32_AI_V -> DI_OP_MOV2_VV */
PPLUS_CHAIN(DI_OP_ADD32_AV_V, di_h_ld32be_chk_a, 69) /* 0.20% DI_OP_ADD32_AV_V -> DI_OP_LD32BE_CHK_A */
PPLUS_CHAIN(DI_OP_ADD32_VI_V, di_h_sub32_vi_v, 70) /* 0.20% DI_OP_ADD32_VI_V -> DI_OP_SUB32_VI_V */
PPLUS_CHAIN(DI_OP_ADD32_VV_V, di_h_ld32be_chk_a, 71) /* 0.20% DI_OP_ADD32_VV_V -> DI_OP_LD32BE_CHK_A */
PPLUS_CHAIN(DI_OP_CONST32_TO_V, di_h_st32be_chk, 72) /* 0.20% DI_OP_CONST32_TO_V -> DI_OP_ST32BE_CHK */
PPLUS_CHAIN(DI_OP_MOV4_VV, di_h_mov2_vv, 73) /* 0.20% DI_OP_MOV4_VV -> DI_OP_MOV2_VV */
PPLUS_CHAIN(DI_OP_MOV4_VV, di_h_mov_v_to_v, 74) /* 0.20% DI_OP_MOV4_VV -> DI_OP_MOV_V_TO_V */
PPLUS_CHAIN(DI_OP_POLL_UNCOUNTED, di_h_mov_v_to_v_jmp, 75) /* 0.20% DI_OP_POLL_UNCOUNTED -> DI_OP_MOV_V_TO_V_JMP */
PPLUS_CHAIN(DI_OP_AND32_VI_V, di_h_mov3_vv, 76) /* 0.20% DI_OP_AND32_VI_V -> DI_OP_MOV3_VV */
PPLUS_CHAIN(DI_OP_CHECK_ADDR32_FAST_P0, di_h_ld32be_p0_v, 77) /* 0.20% DI_OP_CHECK_ADDR32_FAST_P0 -> DI_OP_LD32BE_P0_V */
PPLUS_CHAIN(DI_OP_MOV_V_TO_P0, di_h_link_call_direct_tbl_limit, 78) /* 0.19% DI_OP_MOV_V_TO_P0 -> DI_OP_LINK_CALL_DIRECT_TBL_LIMIT */
PPLUS_CHAIN(DI_OP_FUSED_ST32BE_4_V, di_h_fused_st32be_4_v, 79) /* 0.19% DI_OP_FUSED_ST32BE_4_V -> DI_OP_FUSED_ST32BE_4_V */
PPLUS_CHAIN(DI_OP_LD32BE_P0_V, di_h_fwiden_v, 80) /* 0.19% DI_OP_LD32BE_P0_V -> DI_OP_FWIDEN_V */
PPLUS_CHAIN(DI_OP_FUSED_LD32BE_2_P0, di_h_fused_ld32be_2_p0, 81) /* 0.18% DI_OP_FUSED_LD32BE_2_P0 -> DI_OP_FUSED_LD32BE_2_P0 */
PPLUS_CHAIN(DI_OP_LD32BE_CHK, di_h_shrs32_vi_v, 82) /* 0.18% DI_OP_LD32BE_CHK -> DI_OP_SHRS32_VI_V */
PPLUS_CHAIN(DI_OP_AND32_AI_V, di_h_mov4_vv, 83) /* 0.18% DI_OP_AND32_AI_V -> DI_OP_MOV4_VV */
PPLUS_CHAIN(DI_OP_FMUL64_VV_V, di_h_fadd64_vv_v, 84) /* 0.18% DI_OP_FMUL64_VV_V -> DI_OP_FADD64_VV_V */
PPLUS_CHAIN(DI_OP_ADD32_AV_A, di_h_add32_ai_v, 85) /* 0.18% DI_OP_ADD32_AV_A -> DI_OP_ADD32_AI_V */
PPLUS_CHAIN(DI_OP_FWIDEN_V, di_h_fcmp64_vv, 86) /* 0.18% DI_OP_FWIDEN_V -> DI_OP_FCMP64_VV */
PPLUS_CHAIN(DI_OP_MOV_V_TO_V, di_h_const32_to_v_link_call_direct_limit, 87) /* 0.17% DI_OP_MOV_V_TO_V -> DI_OP_CONST32_TO_V_LINK_CALL_DIRECT_LIMIT */
PPLUS_CHAIN(DI_OP_MOV4_VV, di_h_const32_to_v, 88) /* 0.17% DI_OP_MOV4_VV -> DI_OP_CONST32_TO_V */
PPLUS_CHAIN(DI_OP_MOV_V_TO_V, di_h_mov_v_to_v, 89) /* 0.17% DI_OP_MOV_V_TO_V -> DI_OP_MOV_V_TO_V */
PPLUS_CHAIN(DI_OP_FADD64_VV_V, di_h_fmul64_vv_v, 90) /* 0.17% DI_OP_FADD64_VV_V -> DI_OP_FMUL64_VV_V */
PPLUS_CHAIN(DI_OP_ST8_CHK, di_h_add32_vi_v, 91) /* 0.17% DI_OP_ST8_CHK -> DI_OP_ADD32_VI_V */
PPLUS_CHAIN(DI_OP_SUB64_VV_V, di_h_cmp32_slt_vv_br, 92) /* 0.17% DI_OP_SUB64_VV_V -> DI_OP_CMP32_SLT_VV_BR */
PPLUS_CHAIN(DI_OP_AND32_AI_V, di_h_fused_sext32_cmp32_eq_vi_br, 93) /* 0.17% DI_OP_AND32_AI_V -> DI_OP_FUSED_SEXT32_CMP32_EQ_VI_BR */
PPLUS_CHAIN(DI_OP_POLL_UNCOUNTED, di_h_jmp, 94) /* 0.17% DI_OP_POLL_UNCOUNTED -> DI_OP_JMP */
PPLUS_CHAIN(DI_OP_FUSED_CHECK_ADDR32_TABLES2_V, di_h_fused_st32be_2_v, 95) /* 0.17% DI_OP_FUSED_CHECK_ADDR32_TABLES2_V -> DI_OP_FUSED_ST32BE_2_V */
PPLUS_CHAIN(DI_OP_SELECT_V, di_h_fmul64_vv_v, 96) /* 0.17% DI_OP_SELECT_V -> DI_OP_FMUL64_VV_V */
PPLUS_CHAIN(DI_OP_ADD64_VV_V, di_h_select_v, 97) /* 0.17% DI_OP_ADD64_VV_V -> DI_OP_SELECT_V */
PPLUS_CHAIN(DI_OP_AND64_VI_V, di_h_add64_vv_v, 98) /* 0.17% DI_OP_AND64_VI_V -> DI_OP_ADD64_VV_V */
PPLUS_CHAIN(DI_OP_AND64_VI_V, di_h_and64_vi_v, 99) /* 0.17% DI_OP_AND64_VI_V -> DI_OP_AND64_VI_V */
PPLUS_CHAIN(DI_OP_FCMP64_VV, di_h_and64_vi_v, 100) /* 0.17% DI_OP_FCMP64_VV -> DI_OP_AND64_VI_V */
PPLUS_CHAIN(DI_OP_SHL64_VI_V, di_h_or64_vv_v, 101) /* 0.17% DI_OP_SHL64_VI_V -> DI_OP_OR64_VV_V */
PPLUS_CHAIN(DI_OP_FMUL32_VV_V, di_h_fmul32_vv_v, 102) /* 0.16% DI_OP_FMUL32_VV_V -> DI_OP_FMUL32_VV_V */
PPLUS_CHAIN(DI_OP_LD32BE_CHK_A, di_h_cmp32_eq_ai_br, 103) /* 0.16% DI_OP_LD32BE_CHK_A -> DI_OP_CMP32_EQ_AI_BR */
PPLUS_CHAIN(DI_OP_ST64BE_V_V, di_h_and32_vi_v, 104) /* 0.16% DI_OP_ST64BE_V_V -> DI_OP_AND32_VI_V */
PPLUS_CHAIN(DI_OP_FUSED_GUARD_CMP32_EQ_VI, di_h_fused_fcut_st32be_2_v, 105) /* 0.16% DI_OP_FUSED_GUARD_CMP32_EQ_VI -> DI_OP_FUSED_FCUT_ST32BE_2_V */
PPLUS_CHAIN(DI_OP_ST32BE_CHK, di_h_const32_to_v, 106) /* 0.16% DI_OP_ST32BE_CHK -> DI_OP_CONST32_TO_V */
PPLUS_CHAIN(DI_OP_ADD32_P0I_V, di_h_fused_check_addr32_ld32be, 107) /* 0.16% DI_OP_ADD32_P0I_V -> DI_OP_FUSED_CHECK_ADDR32_LD32BE */
PPLUS_CHAIN(DI_OP_CONST32_TO_V, di_h_mov_p0_link_call_direct_limit, 108) /* 0.16% DI_OP_CONST32_TO_V -> DI_OP_MOV_P0_LINK_CALL_DIRECT_LIMIT */
PPLUS_CHAIN(DI_OP_ST32BE_V_V, di_h_st64be_v_v, 109) /* 0.16% DI_OP_ST32BE_V_V -> DI_OP_ST64BE_V_V */
PPLUS_CHAIN(DI_OP_CONST32_TO_V, di_h_const32_to_v, 110) /* 0.16% DI_OP_CONST32_TO_V -> DI_OP_CONST32_TO_V */
PPLUS_CHAIN(DI_OP_FTOF_64_32_V, di_h_ftof_64_32_v, 111) /* 0.15% DI_OP_FTOF_64_32_V -> DI_OP_FTOF_64_32_V */
PPLUS_CHAIN(DI_OP_AND32_AI_V, di_h_mov_v_to_v, 112) /* 0.15% DI_OP_AND32_AI_V -> DI_OP_MOV_V_TO_V */
PPLUS_CHAIN(DI_OP_ST32BE_CHK, di_h_st32be_chk, 113) /* 0.15% DI_OP_ST32BE_CHK -> DI_OP_ST32BE_CHK */
PPLUS_CHAIN(DI_OP_CONST32_TO_V, di_h_cmp64_vv, 114) /* 0.15% DI_OP_CONST32_TO_V -> DI_OP_CMP64_VV */
PPLUS_CHAIN(DI_OP_AND64_VI_V, di_h_cmp64_eq_vi, 115) /* 0.15% DI_OP_AND64_VI_V -> DI_OP_CMP64_EQ_VI */
PPLUS_CHAIN(DI_OP_SHRU64_VI_V, di_h_and64_vi_v, 116) /* 0.15% DI_OP_SHRU64_VI_V -> DI_OP_AND64_VI_V */
PPLUS_CHAIN(DI_OP_AND64_VV_V, di_h_cmp64_ne_vi, 117) /* 0.15% DI_OP_AND64_VV_V -> DI_OP_CMP64_NE_VI */
PPLUS_CHAIN(DI_OP_ADD32_AI_V, di_h_and32_vi_v, 118) /* 0.15% DI_OP_ADD32_AI_V -> DI_OP_AND32_VI_V */
PPLUS_CHAIN(DI_OP_FWIDEN_V, di_h_fcmp32_vv, 119) /* 0.15% DI_OP_FWIDEN_V -> DI_OP_FCMP32_VV */
PPLUS_CHAIN(DI_OP_MOV2_VV, di_h_const32_to_v2, 120) /* 0.15% DI_OP_MOV2_VV -> DI_OP_CONST32_TO_V2 */
PPLUS_CHAIN(DI_OP_CMP32_EQ_VI, di_h_fused_shl32_or32_v, 121) /* 0.15% DI_OP_CMP32_EQ_VI -> DI_OP_FUSED_SHL32_OR32_V */
PPLUS_CHAIN(DI_OP_CMP64_VV, di_h_fused_shl32_or32_v, 122) /* 0.15% DI_OP_CMP64_VV -> DI_OP_FUSED_SHL32_OR32_V */
PPLUS_CHAIN(DI_OP_FUSED_SHL32_OR32_V, di_h_shru64_vi_v, 123) /* 0.15% DI_OP_FUSED_SHL32_OR32_V -> DI_OP_SHRU64_VI_V */
PPLUS_CHAIN(DI_OP_FUSED_SHL32_OR32_V, di_h_const64_to_v, 124) /* 0.15% DI_OP_FUSED_SHL32_OR32_V -> DI_OP_CONST64_TO_V */
PPLUS_CHAIN(DI_OP_CMP64_NE_VI, di_h_fused_shl32_or32_v, 125) /* 0.15% DI_OP_CMP64_NE_VI -> DI_OP_FUSED_SHL32_OR32_V */
PPLUS_CHAIN(DI_OP_FUSED_SHL32_OR32_V, di_h_const32_to_v, 126) /* 0.15% DI_OP_FUSED_SHL32_OR32_V -> DI_OP_CONST32_TO_V */
PPLUS_CHAIN(DI_OP_LD8U_V_V, di_h_ld8u_v_v, 127) /* 0.15% DI_OP_LD8U_V_V -> DI_OP_LD8U_V_V */
PPLUS_CHAIN(DI_OP_SUB64_VV_V, di_h_cmp32_ult_vv_br, 128) /* 0.15% DI_OP_SUB64_VV_V -> DI_OP_CMP32_ULT_VV_BR */
PPLUS_CHAIN(DI_OP_FUSED_CHECK_ADDR32_LD32BE, di_h_fused_ld32be_4_v, 129) /* 0.15% DI_OP_FUSED_CHECK_ADDR32_LD32BE -> DI_OP_FUSED_LD32BE_4_V */
PPLUS_CHAIN(DI_OP_ST32BE_V_V, di_h_add32_ai_v, 130) /* 0.15% DI_OP_ST32BE_V_V -> DI_OP_ADD32_AI_V */
PPLUS_CHAIN(DI_OP_SHL32_VI_V, di_h_add32_av_v, 131) /* 0.15% DI_OP_SHL32_VI_V -> DI_OP_ADD32_AV_V */
PPLUS_CHAIN(DI_OP_FCMP64_VV, di_h_br_a, 132) /* 0.15% DI_OP_FCMP64_VV -> DI_OP_BR_A */
PPLUS_CHAIN(DI_OP_FMUL32_VV_V, di_h_fma32_v, 133) /* 0.15% DI_OP_FMUL32_VV_V -> DI_OP_FMA32_V */
PPLUS_CHAIN(DI_OP_AND32_VV_V, di_h_add32_vv_v, 134) /* 0.15% DI_OP_AND32_VV_V -> DI_OP_ADD32_VV_V */
PPLUS_CHAIN(DI_OP_ADD32_P0I_V, di_h_fused_st32be_2_v, 135) /* 0.14% DI_OP_ADD32_P0I_V -> DI_OP_FUSED_ST32BE_2_V */
PPLUS_CHAIN(DI_OP_FUSED_LD32BE_FWIDEN_V, di_h_fused_ld32be_fwiden_v, 136) /* 0.14% DI_OP_FUSED_LD32BE_FWIDEN_V -> DI_OP_FUSED_LD32BE_FWIDEN_V */
PPLUS_CHAIN(DI_OP_ADD32_VV_V, di_h_fused_sext32_sub64_vi, 137) /* 0.14% DI_OP_ADD32_VV_V -> DI_OP_FUSED_SEXT32_SUB64_VI */
PPLUS_CHAIN(DI_OP_CONST64_TO_V, di_h_xor64_vv_v, 138) /* 0.14% DI_OP_CONST64_TO_V -> DI_OP_XOR64_VV_V */
PPLUS_CHAIN(DI_OP_FUSED_GUARD_CMP32_EQ_VI, di_h_check_addr32_fast_p0, 139) /* 0.14% DI_OP_FUSED_GUARD_CMP32_EQ_VI -> DI_OP_CHECK_ADDR32_FAST_P0 */
PPLUS_CHAIN(DI_OP_FUSED_ST32BE_4_V, di_h_fused_st32be_2_v, 140) /* 0.14% DI_OP_FUSED_ST32BE_4_V -> DI_OP_FUSED_ST32BE_2_V */
PPLUS_CHAIN(DI_OP_ADD32_VI_V, di_h_ld32be_chk, 141) /* 0.14% DI_OP_ADD32_VI_V -> DI_OP_LD32BE_CHK */
PPLUS_CHAIN(DI_OP_LD32BE_CHK_A, di_h_add32_vv_v, 142) /* 0.14% DI_OP_LD32BE_CHK_A -> DI_OP_ADD32_VV_V */
PPLUS_CHAIN(DI_OP_LD32BE_V_V, di_h_ld32be_chk_a, 143) /* 0.14% DI_OP_LD32BE_V_V -> DI_OP_LD32BE_CHK_A */
PPLUS_CHAIN(DI_OP_MOV2_VV, di_h_mov_v_to_v_jmp, 144) /* 0.14% DI_OP_MOV2_VV -> DI_OP_MOV_V_TO_V_JMP */
PPLUS_CHAIN(DI_OP_MOV_V_TO_V, di_h_sub64_vi_v, 145) /* 0.14% DI_OP_MOV_V_TO_V -> DI_OP_SUB64_VI_V */
PPLUS_CHAIN(DI_OP_SUB64_VV_V, di_h_cmp32_ne_vv_br, 146) /* 0.14% DI_OP_SUB64_VV_V -> DI_OP_CMP32_NE_VV_BR */
PPLUS_CHAIN(DI_OP_ADD32_VI_V, di_h_jmp, 147) /* 0.14% DI_OP_ADD32_VI_V -> DI_OP_JMP */
PPLUS_CHAIN(DI_OP_LD64BE_V_V, di_h_const32_to_v, 148) /* 0.14% DI_OP_LD64BE_V_V -> DI_OP_CONST32_TO_V */
PPLUS_CHAIN(DI_OP_LD32BE_CHK, di_h_ld32be_chk, 149) /* 0.13% DI_OP_LD32BE_CHK -> DI_OP_LD32BE_CHK */
PPLUS_CHAIN(DI_OP_FUSED_ST32BE_2_V, di_h_cmp32_eq_vi_br, 150) /* 0.13% DI_OP_FUSED_ST32BE_2_V -> DI_OP_CMP32_EQ_VI_BR */
PPLUS_CHAIN(DI_OP_MOV_V_TO_V, di_h_const32_to_v2, 151) /* 0.13% DI_OP_MOV_V_TO_V -> DI_OP_CONST32_TO_V2 */
PPLUS_CHAIN(DI_OP_AND32_AI_V, di_h_mov3_vv, 152) /* 0.13% DI_OP_AND32_AI_V -> DI_OP_MOV3_VV */
PPLUS_CHAIN(DI_OP_ADD32_AI_V, di_h_fused_st32be_4_v, 153) /* 0.13% DI_OP_ADD32_AI_V -> DI_OP_FUSED_ST32BE_4_V */
PPLUS_CHAIN(DI_OP_LD32BE_CHK, di_h_add32_av_v, 154) /* 0.13% DI_OP_LD32BE_CHK -> DI_OP_ADD32_AV_V */
PPLUS_CHAIN(DI_OP_FTOF_64_32_V, di_h_fmul32_vv_v, 155) /* 0.13% DI_OP_FTOF_64_32_V -> DI_OP_FMUL32_VV_V */
PPLUS_CHAIN(DI_OP_MOV3_VV, di_h_const32_to_v2, 156) /* 0.13% DI_OP_MOV3_VV -> DI_OP_CONST32_TO_V2 */
PPLUS_CHAIN(DI_OP_MOV3_VV, di_h_mov_p0_link_return_direct_tbl_limit, 157) /* 0.13% DI_OP_MOV3_VV -> DI_OP_MOV_P0_LINK_RETURN_DIRECT_TBL_LIMIT */
PPLUS_CHAIN(DI_OP_AND32_VI_V, di_h_mov4_vv, 158) /* 0.13% DI_OP_AND32_VI_V -> DI_OP_MOV4_VV */
PPLUS_CHAIN(DI_OP_FUSED_SEXT32_SUB64_VI, di_h_cmp32_eq_vi_br, 159) /* 0.13% DI_OP_FUSED_SEXT32_SUB64_VI -> DI_OP_CMP32_EQ_VI_BR */
PPLUS_CHAIN(DI_OP_ST32BE_V_V, di_h_ld32be_chk, 160) /* 0.13% DI_OP_ST32BE_V_V -> DI_OP_LD32BE_CHK */
PPLUS_CHAIN(DI_OP_CMP64_EQ_VI, di_h_fused_shl32_or32_v, 161) /* 0.13% DI_OP_CMP64_EQ_VI -> DI_OP_FUSED_SHL32_OR32_V */
PPLUS_CHAIN(DI_OP_FUSED_ST32BE_4_V, di_h_st32be_v_v, 162) /* 0.13% DI_OP_FUSED_ST32BE_4_V -> DI_OP_ST32BE_V_V */
PPLUS_CHAIN(DI_OP_AND32_VI_V, di_h_mov_v_to_v_link_return_direct_tbl_limit, 163) /* 0.13% DI_OP_AND32_VI_V -> DI_OP_MOV_V_TO_V_LINK_RETURN_DIRECT_TBL_LIMIT */
PPLUS_CHAIN(DI_OP_FUSED_SHL32_OR32_V, di_h_cmp32_eq_vi, 164) /* 0.13% DI_OP_FUSED_SHL32_OR32_V -> DI_OP_CMP32_EQ_VI */
PPLUS_CHAIN(DI_OP_OR64_VV_V, di_h_fsub64_vv_v, 165) /* 0.12% DI_OP_OR64_VV_V -> DI_OP_FSUB64_VV_V */
PPLUS_CHAIN(DI_OP_CONST32_TO_V, di_h_ld32be_v_v, 166) /* 0.12% DI_OP_CONST32_TO_V -> DI_OP_LD32BE_V_V */
PPLUS_CHAIN(DI_OP_LD32BE_CHK, di_h_jmp, 167) /* 0.12% DI_OP_LD32BE_CHK -> DI_OP_JMP */
PPLUS_CHAIN(DI_OP_CONST32_TO_V2, di_h_link_call_direct_tbl_limit, 168) /* 0.12% DI_OP_CONST32_TO_V2 -> DI_OP_LINK_CALL_DIRECT_TBL_LIMIT */
PPLUS_CHAIN(DI_OP_ADD32_VI_V, di_h_fused_add32_vi_cmp_ne_br, 169) /* 0.12% DI_OP_ADD32_VI_V -> DI_OP_FUSED_ADD32_VI_CMP_NE_BR */
PPLUS_CHAIN(DI_OP_LD32BE_V_V, di_h_fused_check_addr32_tables2_v, 170) /* 0.12% DI_OP_LD32BE_V_V -> DI_OP_FUSED_CHECK_ADDR32_TABLES2_V */
PPLUS_CHAIN(DI_OP_ST32BE_DIRTY_V_V, di_h_st32be_dirty_v_v, 171) /* 0.12% DI_OP_ST32BE_DIRTY_V_V -> DI_OP_ST32BE_DIRTY_V_V */
PPLUS_CHAIN(DI_OP_CONST32_TO_V2, di_h_const32_to_v2, 172) /* 0.12% DI_OP_CONST32_TO_V2 -> DI_OP_CONST32_TO_V2 */
PPLUS_CHAIN(DI_OP_AND32_AI_V, di_h_cmp32_ne_ai_br, 173) /* 0.11% DI_OP_AND32_AI_V -> DI_OP_CMP32_NE_AI_BR */
PPLUS_CHAIN(DI_OP_MUL32_VI_V, di_h_add32_av_a, 174) /* 0.11% DI_OP_MUL32_VI_V -> DI_OP_ADD32_AV_A */
PPLUS_CHAIN(DI_OP_ADD32_AI_V, di_h_ld32be_chk_a, 175) /* 0.11% DI_OP_ADD32_AI_V -> DI_OP_LD32BE_CHK_A */
PPLUS_CHAIN(DI_OP_MOV4_VV, di_h_const32_to_v2, 176) /* 0.11% DI_OP_MOV4_VV -> DI_OP_CONST32_TO_V2 */
PPLUS_CHAIN(DI_OP_FCMP32_VV, di_h_const32_to_v, 177) /* 0.11% DI_OP_FCMP32_VV -> DI_OP_CONST32_TO_V */
PPLUS_CHAIN(DI_OP_FSUB32_VV_V, di_h_ftof_32_64_v, 178) /* 0.11% DI_OP_FSUB32_VV_V -> DI_OP_FTOF_32_64_V */
PPLUS_CHAIN(DI_OP_CONST32_TO_V, di_h_sub32_vv_v, 179) /* 0.11% DI_OP_CONST32_TO_V -> DI_OP_SUB32_VV_V */
PPLUS_CHAIN(DI_OP_LD32BE_CHK, di_h_add32_vi_v, 180) /* 0.11% DI_OP_LD32BE_CHK -> DI_OP_ADD32_VI_V */
PPLUS_CHAIN(DI_OP_CONST32_TO_V, di_h_fcmp32_vv, 181) /* 0.11% DI_OP_CONST32_TO_V -> DI_OP_FCMP32_VV */
PPLUS_CHAIN(DI_OP_SHL32_VI_V, di_h_add32_ai_v, 182) /* 0.11% DI_OP_SHL32_VI_V -> DI_OP_ADD32_AI_V */
PPLUS_CHAIN(DI_OP_FUSED_LD32BE_2_V, di_h_ld32be_v_v, 183) /* 0.11% DI_OP_FUSED_LD32BE_2_V -> DI_OP_LD32BE_V_V */
PPLUS_CHAIN(DI_OP_MOV2_VV, di_h_const32_to_v_link_call_direct_limit, 184) /* 0.11% DI_OP_MOV2_VV -> DI_OP_CONST32_TO_V_LINK_CALL_DIRECT_LIMIT */
PPLUS_CHAIN(DI_OP_LD32BE_CHK_TO_A, di_h_and32_ai_v, 185) /* 0.11% DI_OP_LD32BE_CHK_TO_A -> DI_OP_AND32_AI_V */
PPLUS_CHAIN(DI_OP_FUSED_SHL32_ADD32_V, di_h_ld32be_chk_a, 186) /* 0.11% DI_OP_FUSED_SHL32_ADD32_V -> DI_OP_LD32BE_CHK_A */
PPLUS_CHAIN(DI_OP_CONST32_TO_V2, di_h_link_call_direct_limit, 187) /* 0.11% DI_OP_CONST32_TO_V2 -> DI_OP_LINK_CALL_DIRECT_LIMIT */
PPLUS_CHAIN(DI_OP_LD32BE_V_V, di_h_ld32be_p0_v, 188) /* 0.10% DI_OP_LD32BE_V_V -> DI_OP_LD32BE_P0_V */
PPLUS_CHAIN(DI_OP_CONST32_TO_V2, di_h_const32_to_v, 189) /* 0.10% DI_OP_CONST32_TO_V2 -> DI_OP_CONST32_TO_V */
PPLUS_CHAIN(DI_OP_AND32_VV_V, di_h_and32_vi_v, 190) /* 0.10% DI_OP_AND32_VV_V -> DI_OP_AND32_VI_V */
PPLUS_CHAIN(DI_OP_LD8U_V_V, di_h_st8_v_v, 191) /* 0.10% DI_OP_LD8U_V_V -> DI_OP_ST8_V_V */
PPLUS_CHAIN(DI_OP_LD8U_V_V, di_h_fused_shru32_and32_v, 192) /* 0.10% DI_OP_LD8U_V_V -> DI_OP_FUSED_SHRU32_AND32_V */
PPLUS_CHAIN(DI_OP_FTOF_32_64_V, di_h_const32_to_v, 193) /* 0.10% DI_OP_FTOF_32_64_V -> DI_OP_CONST32_TO_V */
PPLUS_CHAIN(DI_OP_MOV_P0_TO_V, di_h_st16be_v_v, 194) /* 0.10% DI_OP_MOV_P0_TO_V -> DI_OP_ST16BE_V_V */
PPLUS_CHAIN(DI_OP_ADD32_VV_V, di_h_const32_to_v, 195) /* 0.10% DI_OP_ADD32_VV_V -> DI_OP_CONST32_TO_V */
PPLUS_CHAIN(DI_OP_LD32BE_V_V, di_h_add32_vi_v, 196) /* 0.10% DI_OP_LD32BE_V_V -> DI_OP_ADD32_VI_V */
PPLUS_CHAIN(DI_OP_MUL32_VI_V, di_h_add32_av_v, 197) /* 0.10% DI_OP_MUL32_VI_V -> DI_OP_ADD32_AV_V */
PPLUS_CHAIN(DI_OP_SELECT_V, di_h_fcmp32_vv, 198) /* 0.10% DI_OP_SELECT_V -> DI_OP_FCMP32_VV */
PPLUS_CHAIN(DI_OP_FUSED_CHECK_ADDR32_LD8U, di_h_and32_ai_v, 199) /* 0.10% DI_OP_FUSED_CHECK_ADDR32_LD8U -> DI_OP_AND32_AI_V */
PPLUS_CHAIN(DI_OP_FCMP32_VV, di_h_select_a, 200) /* 0.10% DI_OP_FCMP32_VV -> DI_OP_SELECT_A */
PPLUS_CHAIN(DI_OP_FUSED_LD32BE_4_V, di_h_ld32be_v_v, 201) /* 0.10% DI_OP_FUSED_LD32BE_4_V -> DI_OP_LD32BE_V_V */
PPLUS_CHAIN(DI_OP_FUSED_LD32BE_4_V, di_h_fused_ld32be_4_v, 202) /* 0.10% DI_OP_FUSED_LD32BE_4_V -> DI_OP_FUSED_LD32BE_4_V */
PPLUS_CHAIN(DI_OP_ST32BE_V_V, di_h_add32_vi_v, 203) /* 0.10% DI_OP_ST32BE_V_V -> DI_OP_ADD32_VI_V */
PPLUS_CHAIN(DI_OP_FWIDEN_V, di_h_ld32be_p0_v, 204) /* 0.09% DI_OP_FWIDEN_V -> DI_OP_LD32BE_P0_V */
PPLUS_CHAIN(DI_OP_CONST32_TO_V, di_h_cmp32_eq_vv_br, 205) /* 0.09% DI_OP_CONST32_TO_V -> DI_OP_CMP32_EQ_VV_BR */
PPLUS_CHAIN(DI_OP_LD8U_CHK, di_h_sext8_32_v, 206) /* 0.09% DI_OP_LD8U_CHK -> DI_OP_SEXT8_32_V */
PPLUS_CHAIN(DI_OP_FTOF_32_64_V, di_h_and32_vi_v, 207) /* 0.09% DI_OP_FTOF_32_64_V -> DI_OP_AND32_VI_V */
PPLUS_CHAIN(DI_OP_FMUL32_VV_V, di_h_fadd32_vv_v, 208) /* 0.09% DI_OP_FMUL32_VV_V -> DI_OP_FADD32_VV_V */
PPLUS_CHAIN(DI_OP_CONST32_TO_V, di_h_st16be_chk, 209) /* 0.09% DI_OP_CONST32_TO_V -> DI_OP_ST16BE_CHK */
PPLUS_CHAIN(DI_OP_FUSED_SHRU32_AND32_V, di_h_cmp32_eq_ai_br, 210) /* 0.09% DI_OP_FUSED_SHRU32_AND32_V -> DI_OP_CMP32_EQ_AI_BR */
PPLUS_CHAIN(DI_OP_FUSED_LD32BE_4_V, di_h_fused_ld32be_2_v, 211) /* 0.09% DI_OP_FUSED_LD32BE_4_V -> DI_OP_FUSED_LD32BE_2_V */
PPLUS_CHAIN(DI_OP_MOV2_VV, di_h_mul32_vi_v, 212) /* 0.09% DI_OP_MOV2_VV -> DI_OP_MUL32_VI_V */
PPLUS_CHAIN(DI_OP_CONST64_TO_V, di_h_or64_vv_v, 213) /* 0.09% DI_OP_CONST64_TO_V -> DI_OP_OR64_VV_V */
PPLUS_CHAIN(DI_OP_ADD32_VI_V, di_h_sext_32_64_v, 214) /* 0.09% DI_OP_ADD32_VI_V -> DI_OP_SEXT_32_64_V */
PPLUS_CHAIN(DI_OP_MOV_V_TO_V, di_h_cmp32_eq_vi_br, 215) /* 0.09% DI_OP_MOV_V_TO_V -> DI_OP_CMP32_EQ_VI_BR */
PPLUS_CHAIN(DI_OP_FCMP64_VV, di_h_const32_to_v, 216) /* 0.09% DI_OP_FCMP64_VV -> DI_OP_CONST32_TO_V */
PPLUS_CHAIN(DI_OP_LD32BE_CHK, di_h_and32_ai_v, 217) /* 0.09% DI_OP_LD32BE_CHK -> DI_OP_AND32_AI_V */
PPLUS_CHAIN(DI_OP_LD32BE_V_V, di_h_cmp32_ne_vi_br, 218) /* 0.09% DI_OP_LD32BE_V_V -> DI_OP_CMP32_NE_VI_BR */
PPLUS_CHAIN(DI_OP_FTOF_32_64_V, di_h_ld32be_v_v, 219) /* 0.09% DI_OP_FTOF_32_64_V -> DI_OP_LD32BE_V_V */
PPLUS_CHAIN(DI_OP_LD32BE_CHK_A, di_h_fwiden_v, 220) /* 0.09% DI_OP_LD32BE_CHK_A -> DI_OP_FWIDEN_V */
PPLUS_CHAIN(DI_OP_ADD32_VI_V, di_h_mov_v_to_v_jmp, 221) /* 0.09% DI_OP_ADD32_VI_V -> DI_OP_MOV_V_TO_V_JMP */
PPLUS_CHAIN(DI_OP_MOV_P0_TO_V, di_h_fused_fcut_st32be_v, 222) /* 0.09% DI_OP_MOV_P0_TO_V -> DI_OP_FUSED_FCUT_ST32BE_V */
PPLUS_CHAIN(DI_OP_LD16BE_U_V_V, di_h_and32_ai_v, 223) /* 0.09% DI_OP_LD16BE_U_V_V -> DI_OP_AND32_AI_V */
PPLUS_CHAIN(DI_OP_ADD32_P0I_V, di_h_sext_32_64_v, 224) /* 0.09% DI_OP_ADD32_P0I_V -> DI_OP_SEXT_32_64_V */
PPLUS_CHAIN(DI_OP_ADD32_VI_V, di_h_and32_vi_v, 225) /* 0.09% DI_OP_ADD32_VI_V -> DI_OP_AND32_VI_V */
PPLUS_CHAIN(DI_OP_FUSED_LD32BE_FWIDEN_V, di_h_fcmp64_vv, 226) /* 0.09% DI_OP_FUSED_LD32BE_FWIDEN_V -> DI_OP_FCMP64_VV */
PPLUS_CHAIN(DI_OP_MOV_V_TO_V, di_h_and32_vi_v, 227) /* 0.09% DI_OP_MOV_V_TO_V -> DI_OP_AND32_VI_V */
PPLUS_CHAIN(DI_OP_ADD32_VI_V, di_h_mov_v_to_v, 228) /* 0.09% DI_OP_ADD32_VI_V -> DI_OP_MOV_V_TO_V */
PPLUS_CHAIN(DI_OP_ADD32_VI_V, di_h_fused_shl32_add32_v, 229) /* 0.09% DI_OP_ADD32_VI_V -> DI_OP_FUSED_SHL32_ADD32_V */
PPLUS_CHAIN(DI_OP_LD32BE_V_V, di_h_ld32be_v_v, 230) /* 0.09% DI_OP_LD32BE_V_V -> DI_OP_LD32BE_V_V */
PPLUS_CHAIN(DI_OP_LD32BE_V_A, di_h_st32be_v_a, 231) /* 0.09% DI_OP_LD32BE_V_A -> DI_OP_ST32BE_V_A */
PPLUS_CHAIN(DI_OP_CONST32_TO_V, di_h_st8_v_v, 232) /* 0.09% DI_OP_CONST32_TO_V -> DI_OP_ST8_V_V */
PPLUS_CHAIN(DI_OP_ST32BE_V_V, di_h_ld32be_v_v, 233) /* 0.09% DI_OP_ST32BE_V_V -> DI_OP_LD32BE_V_V */
PPLUS_CHAIN(DI_OP_TRUNC_64_32_V, di_h_cmp32_ne_ai_br, 234) /* 0.09% DI_OP_TRUNC_64_32_V -> DI_OP_CMP32_NE_AI_BR */
PPLUS_CHAIN(DI_OP_LD8U_V_V, di_h_shl32_vi_v, 235) /* 0.09% DI_OP_LD8U_V_V -> DI_OP_SHL32_VI_V */
PPLUS_CHAIN(DI_OP_AND32_VI_V, di_h_fused_sext32_cmp32_eq_vi_br, 236) /* 0.09% DI_OP_AND32_VI_V -> DI_OP_FUSED_SEXT32_CMP32_EQ_VI_BR */
PPLUS_CHAIN(DI_OP_MOV_V_TO_V, di_h_cmp32_ult_vi_br, 237) /* 0.09% DI_OP_MOV_V_TO_V -> DI_OP_CMP32_ULT_VI_BR */
PPLUS_CHAIN(DI_OP_SEXT_32_64_V, di_h_fused_st32be_2_v, 238) /* 0.09% DI_OP_SEXT_32_64_V -> DI_OP_FUSED_ST32BE_2_V */
PPLUS_CHAIN(DI_OP_OR32_VV_V, di_h_shru32_vi_v, 239) /* 0.09% DI_OP_OR32_VV_V -> DI_OP_SHRU32_VI_V */
PPLUS_CHAIN(DI_OP_CONST32_TO_V, di_h_mov_v_to_p0_jmp, 240) /* 0.08% DI_OP_CONST32_TO_V -> DI_OP_MOV_V_TO_P0_JMP */
PPLUS_CHAIN(DI_OP_ST8_V_V, di_h_ld8u_v_v, 241) /* 0.08% DI_OP_ST8_V_V -> DI_OP_LD8U_V_V */
PPLUS_CHAIN(DI_OP_CONST32_TO_V, di_h_fma32_v, 242) /* 0.08% DI_OP_CONST32_TO_V -> DI_OP_FMA32_V */
PPLUS_CHAIN(DI_OP_ADD32_AV_V, di_h_ld16be_u_chk, 243) /* 0.08% DI_OP_ADD32_AV_V -> DI_OP_LD16BE_U_CHK */
PPLUS_CHAIN(DI_OP_FWIDEN_V, di_h_ld32be_chk, 244) /* 0.08% DI_OP_FWIDEN_V -> DI_OP_LD32BE_CHK */
PPLUS_CHAIN(DI_OP_FUSED_SHRU32_AND32_V, di_h_sext_32_64_v, 245) /* 0.08% DI_OP_FUSED_SHRU32_AND32_V -> DI_OP_SEXT_32_64_V */
PPLUS_CHAIN(DI_OP_SUB32_VV_V, di_h_or32_vv_v, 246) /* 0.08% DI_OP_SUB32_VV_V -> DI_OP_OR32_VV_V */
PPLUS_CHAIN(DI_OP_FTOF_32_64_V, di_h_ftof_64_32_v, 247) /* 0.08% DI_OP_FTOF_32_64_V -> DI_OP_FTOF_64_32_V */
PPLUS_CHAIN(DI_OP_SEXT_32_64_V, di_h_jmp, 248) /* 0.08% DI_OP_SEXT_32_64_V -> DI_OP_JMP */
PPLUS_CHAIN(DI_OP_FUSED_FCUT_ST32BE_2_V, di_h_add32_vi_v, 249) /* 0.08% DI_OP_FUSED_FCUT_ST32BE_2_V -> DI_OP_ADD32_VI_V */
PPLUS_CHAIN(DI_OP_ADD32_P0I_V, di_h_add32_p0i_v, 250) /* 0.08% DI_OP_ADD32_P0I_V -> DI_OP_ADD32_P0I_V */
PPLUS_CHAIN(DI_OP_FTOF_64_32_V, di_h_fma32_v, 251) /* 0.08% DI_OP_FTOF_64_32_V -> DI_OP_FMA32_V */
PPLUS_CHAIN(DI_OP_FUSED_GUARD_CMP32_EQ_VI, di_h_fused_check_addr32_ld32be, 252) /* 0.08% DI_OP_FUSED_GUARD_CMP32_EQ_VI -> DI_OP_FUSED_CHECK_ADDR32_LD32BE */
PPLUS_CHAIN(DI_OP_FWIDEN_V, di_h_add32_p0i_v, 253) /* 0.08% DI_OP_FWIDEN_V -> DI_OP_ADD32_P0I_V */
PPLUS_CHAIN(DI_OP_FSUB32_VV_V, di_h_const32_to_v, 254) /* 0.08% DI_OP_FSUB32_VV_V -> DI_OP_CONST32_TO_V */
PPLUS_CHAIN(DI_OP_FUSED_CHECK_ADDR32_LD8U, di_h_sext8_32_v, 255) /* 0.08% DI_OP_FUSED_CHECK_ADDR32_LD8U -> DI_OP_SEXT8_32_V */
PPLUS_CHAIN(DI_OP_LD32BE_CHK, di_h_cmp32_ne_vv_br, 256) /* 0.08% DI_OP_LD32BE_CHK -> DI_OP_CMP32_NE_VV_BR */
PPLUS_CHAIN(DI_OP_FUSED_ST32BE_2_V, di_h_fused_ld32be_2_v, 257) /* 0.08% DI_OP_FUSED_ST32BE_2_V -> DI_OP_FUSED_LD32BE_2_V */
PPLUS_CHAIN(DI_OP_ADD32_VI_V, di_h_fused_st32be_4_v, 258) /* 0.08% DI_OP_ADD32_VI_V -> DI_OP_FUSED_ST32BE_4_V */
PPLUS_CHAIN(DI_OP_FUSED_LD32BE_2_V, di_h_fused_st32be_2_v, 259) /* 0.07% DI_OP_FUSED_LD32BE_2_V -> DI_OP_FUSED_ST32BE_2_V */
PPLUS_CHAIN(DI_OP_MOV4_VV, di_h_mov3_vv, 260) /* 0.07% DI_OP_MOV4_VV -> DI_OP_MOV3_VV */
PPLUS_CHAIN(DI_OP_CONST32_TO_V, di_h_cmp32_sle_vv_br, 261) /* 0.07% DI_OP_CONST32_TO_V -> DI_OP_CMP32_SLE_VV_BR */
PPLUS_CHAIN(DI_OP_LD32BE_CHK, di_h_cmp32_eq_ai_br, 262) /* 0.07% DI_OP_LD32BE_CHK -> DI_OP_CMP32_EQ_AI_BR */
PPLUS_CHAIN(DI_OP_FWIDEN_V, di_h_fmul32_vv_v, 263) /* 0.07% DI_OP_FWIDEN_V -> DI_OP_FMUL32_VV_V */
PPLUS_CHAIN(DI_OP_LD32BE_V_V, di_h_add32_av_v, 264) /* 0.07% DI_OP_LD32BE_V_V -> DI_OP_ADD32_AV_V */
PPLUS_CHAIN(DI_OP_ST32BE_V_V, di_h_cmp32_eq_vi_br, 265) /* 0.07% DI_OP_ST32BE_V_V -> DI_OP_CMP32_EQ_VI_BR */
PPLUS_CHAIN(DI_OP_ADD32_VI_V, di_h_sub64_vi_v, 266) /* 0.07% DI_OP_ADD32_VI_V -> DI_OP_SUB64_VI_V */
PPLUS_CHAIN(DI_OP_LD32BE_CHK, di_h_and32_vi_v, 267) /* 0.07% DI_OP_LD32BE_CHK -> DI_OP_AND32_VI_V */
PPLUS_CHAIN(DI_OP_AND32_VI_V, di_h_cmp32_ne_ai_br, 268) /* 0.07% DI_OP_AND32_VI_V -> DI_OP_CMP32_NE_AI_BR */
PPLUS_CHAIN(DI_OP_SHRU64_VI_V, di_h_trunc_64_32_v, 269) /* 0.07% DI_OP_SHRU64_VI_V -> DI_OP_TRUNC_64_32_V */
PPLUS_CHAIN(DI_OP_LD16BE_U_V_V, di_h_ld16be_u_v_v, 270) /* 0.07% DI_OP_LD16BE_U_V_V -> DI_OP_LD16BE_U_V_V */
PPLUS_CHAIN(DI_OP_FUSED_SHRU32_AND32_V, di_h_add32_vi_v, 271) /* 0.07% DI_OP_FUSED_SHRU32_AND32_V -> DI_OP_ADD32_VI_V */
PPLUS_CHAIN(DI_OP_AND32_VV_V, di_h_cmp32_ne_ai_br, 272) /* 0.07% DI_OP_AND32_VV_V -> DI_OP_CMP32_NE_AI_BR */
PPLUS_CHAIN(DI_OP_SEXT_32_64_V, di_h_cmp32_sle_vi_br, 273) /* 0.07% DI_OP_SEXT_32_64_V -> DI_OP_CMP32_SLE_VI_BR */
PPLUS_CHAIN(DI_OP_CONST32_TO_V2, di_h_mov_v_to_p0, 274) /* 0.07% DI_OP_CONST32_TO_V2 -> DI_OP_MOV_V_TO_P0 */
PPLUS_CHAIN(DI_OP_AND32_VI_V, di_h_and32_vv_v, 275) /* 0.07% DI_OP_AND32_VI_V -> DI_OP_AND32_VV_V */
PPLUS_CHAIN(DI_OP_FUSED_LD32BE_2_V, di_h_add32_vv_v, 276) /* 0.07% DI_OP_FUSED_LD32BE_2_V -> DI_OP_ADD32_VV_V */
PPLUS_CHAIN(DI_OP_LD16BE_U_V_V, di_h_ld32be_chk, 277) /* 0.07% DI_OP_LD16BE_U_V_V -> DI_OP_LD32BE_CHK */
PPLUS_CHAIN(DI_OP_FUSED_SHL32_AND32_V, di_h_shrs32_vi_v, 278) /* 0.07% DI_OP_FUSED_SHL32_AND32_V -> DI_OP_SHRS32_VI_V */
PPLUS_CHAIN(DI_OP_AND32_AI_V, di_h_st16be_dirty_v_v, 279) /* 0.07% DI_OP_AND32_AI_V -> DI_OP_ST16BE_DIRTY_V_V */
PPLUS_CHAIN(DI_OP_ST16BE_DIRTY_V_V, di_h_and32_vi_v, 280) /* 0.07% DI_OP_ST16BE_DIRTY_V_V -> DI_OP_AND32_VI_V */
PPLUS_CHAIN(DI_OP_SELECT_V, di_h_fcmp64_vv, 281) /* 0.07% DI_OP_SELECT_V -> DI_OP_FCMP64_VV */
PPLUS_CHAIN(DI_OP_ST16BE_CHK, di_h_const32_to_v, 282) /* 0.07% DI_OP_ST16BE_CHK -> DI_OP_CONST32_TO_V */
PPLUS_CHAIN(DI_OP_FUSED_SHRU32_AND32_V, di_h_fused_sext32_cmp32_eq_vi_br, 283) /* 0.07% DI_OP_FUSED_SHRU32_AND32_V -> DI_OP_FUSED_SEXT32_CMP32_EQ_VI_BR */
PPLUS_CHAIN(DI_OP_ADD32_VV_V, di_h_jmp, 284) /* 0.07% DI_OP_ADD32_VV_V -> DI_OP_JMP */
PPLUS_CHAIN(DI_OP_AND32_VI_V, di_h_sext_32_64_v, 285) /* 0.07% DI_OP_AND32_VI_V -> DI_OP_SEXT_32_64_V */
PPLUS_CHAIN(DI_OP_POLL_UNCOUNTED, di_h_mov2_vv, 286) /* 0.07% DI_OP_POLL_UNCOUNTED -> DI_OP_MOV2_VV */
PPLUS_CHAIN(DI_OP_MOV3_VV, di_h_const32_to_v_link_call_direct_limit, 287) /* 0.07% DI_OP_MOV3_VV -> DI_OP_CONST32_TO_V_LINK_CALL_DIRECT_LIMIT */
PPLUS_CHAIN(DI_OP_FUSED_CHECK_ADDR32_LD32BE, di_h_add32_vi_v, 288) /* 0.07% DI_OP_FUSED_CHECK_ADDR32_LD32BE -> DI_OP_ADD32_VI_V */
PPLUS_CHAIN(DI_OP_ST32BE_V_A, di_h_ld32be_v_a, 289) /* 0.07% DI_OP_ST32BE_V_A -> DI_OP_LD32BE_V_A */
PPLUS_CHAIN(DI_OP_LD16BE_U_V_V, di_h_st16be_v_v, 290) /* 0.07% DI_OP_LD16BE_U_V_V -> DI_OP_ST16BE_V_V */
PPLUS_CHAIN(DI_OP_FWIDEN_V, di_h_cmp32_eq_vi_br, 291) /* 0.07% DI_OP_FWIDEN_V -> DI_OP_CMP32_EQ_VI_BR */
PPLUS_CHAIN(DI_OP_ST32BE_V_V, di_h_fused_check_addr32_ld32be, 292) /* 0.07% DI_OP_ST32BE_V_V -> DI_OP_FUSED_CHECK_ADDR32_LD32BE */
PPLUS_CHAIN(DI_OP_MOV_V_TO_V, di_h_add32_vi_v, 293) /* 0.07% DI_OP_MOV_V_TO_V -> DI_OP_ADD32_VI_V */
PPLUS_CHAIN(DI_OP_FUSED_SEXT32_SUB64_VI, di_h_const32_to_v, 294) /* 0.07% DI_OP_FUSED_SEXT32_SUB64_VI -> DI_OP_CONST32_TO_V */
PPLUS_CHAIN(DI_OP_CONST32_TO_V2, di_h_mov_p0_link_call_direct_limit, 295) /* 0.07% DI_OP_CONST32_TO_V2 -> DI_OP_MOV_P0_LINK_CALL_DIRECT_LIMIT */
PPLUS_CHAIN(DI_OP_CONST32_TO_V, di_h_shl64_vv_v, 296) /* 0.07% DI_OP_CONST32_TO_V -> DI_OP_SHL64_VV_V */
PPLUS_CHAIN(DI_OP_FUSED_CHECK_ADDR32_TABLES2_P0, di_h_st32be_p0_v, 297) /* 0.07% DI_OP_FUSED_CHECK_ADDR32_TABLES2_P0 -> DI_OP_ST32BE_P0_V */
PPLUS_CHAIN(DI_OP_ADD32_AV_V, di_h_ld8u_chk, 298) /* 0.06% DI_OP_ADD32_AV_V -> DI_OP_LD8U_CHK */
PPLUS_CHAIN(DI_OP_FTOF_32_64_V, di_h_fcmp64_vv, 299) /* 0.06% DI_OP_FTOF_32_64_V -> DI_OP_FCMP64_VV */
PPLUS_CHAIN(DI_OP_MOV4_VV, di_h_const32_to_v_link_call_direct_limit, 300) /* 0.06% DI_OP_MOV4_VV -> DI_OP_CONST32_TO_V_LINK_CALL_DIRECT_LIMIT */
PPLUS_CHAIN(DI_OP_AND32_VV_A, di_h_cmp32_eq_ai_br, 301) /* 0.06% DI_OP_AND32_VV_A -> DI_OP_CMP32_EQ_AI_BR */
PPLUS_CHAIN(DI_OP_ADD32_P0I_V, di_h_fused_st32be_4_v, 302) /* 0.06% DI_OP_ADD32_P0I_V -> DI_OP_FUSED_ST32BE_4_V */
PPLUS_CHAIN(DI_OP_FUSED_ST32BE_2_V, di_h_fused_check_addr32_ld32be, 303) /* 0.06% DI_OP_FUSED_ST32BE_2_V -> DI_OP_FUSED_CHECK_ADDR32_LD32BE */
PPLUS_CHAIN(DI_OP_CLZ32_V, di_h_shru32_vi_v, 304) /* 0.06% DI_OP_CLZ32_V -> DI_OP_SHRU32_VI_V */
PPLUS_CHAIN(DI_OP_MOV_P0_TO_V, di_h_ld8u_v_v, 305) /* 0.06% DI_OP_MOV_P0_TO_V -> DI_OP_LD8U_V_V */
PPLUS_CHAIN(DI_OP_LD32BE_CHK_P0, di_h_add32_p0i_v, 306) /* 0.06% DI_OP_LD32BE_CHK_P0 -> DI_OP_ADD32_P0I_V */
PPLUS_CHAIN(DI_OP_FTOF_32_64_V, di_h_fma32_v, 307) /* 0.06% DI_OP_FTOF_32_64_V -> DI_OP_FMA32_V */
PPLUS_CHAIN(DI_OP_ADD32_P0I_V, di_h_ld64be_p0_v, 308) /* 0.06% DI_OP_ADD32_P0I_V -> DI_OP_LD64BE_P0_V */
PPLUS_CHAIN(DI_OP_FUSED_CHECK_ADDR32_LD32BE, di_h_and32_ai_v, 309) /* 0.06% DI_OP_FUSED_CHECK_ADDR32_LD32BE -> DI_OP_AND32_AI_V */
PPLUS_CHAIN(DI_OP_LD8U_CHK, di_h_fused_shru32_and32_v, 310) /* 0.06% DI_OP_LD8U_CHK -> DI_OP_FUSED_SHRU32_AND32_V */
PPLUS_CHAIN(DI_OP_ADD32_VI_V, di_h_ld32be_v_v, 311) /* 0.06% DI_OP_ADD32_VI_V -> DI_OP_LD32BE_V_V */
PPLUS_CHAIN(DI_OP_FTOF_32_64_V, di_h_fadd32_vv_v, 312) /* 0.06% DI_OP_FTOF_32_64_V -> DI_OP_FADD32_VV_V */
PPLUS_CHAIN(DI_OP_FCMP32_VV, di_h_fused_shl32_or32_v, 313) /* 0.06% DI_OP_FCMP32_VV -> DI_OP_FUSED_SHL32_OR32_V */
PPLUS_CHAIN(DI_OP_AND32_VI_V, di_h_const32_to_v_link_return_direct_tbl_limit, 314) /* 0.06% DI_OP_AND32_VI_V -> DI_OP_CONST32_TO_V_LINK_RETURN_DIRECT_TBL_LIMIT */
PPLUS_CHAIN(DI_OP_ADD32_VI_V, di_h_cmp32_eq_vi_br, 315) /* 0.06% DI_OP_ADD32_VI_V -> DI_OP_CMP32_EQ_VI_BR */
PPLUS_CHAIN(DI_OP_LD32BE_CHK, di_h_add32_p0i_v, 316) /* 0.06% DI_OP_LD32BE_CHK -> DI_OP_ADD32_P0I_V */
PPLUS_CHAIN(DI_OP_LD32BE_CHK, di_h_fused_shl32_and32_v, 317) /* 0.06% DI_OP_LD32BE_CHK -> DI_OP_FUSED_SHL32_AND32_V */
PPLUS_CHAIN(DI_OP_AND32_VI_V, di_h_mov2_vv, 318) /* 0.06% DI_OP_AND32_VI_V -> DI_OP_MOV2_VV */
PPLUS_CHAIN(DI_OP_FCMP32_VV, di_h_br_a, 319) /* 0.06% DI_OP_FCMP32_VV -> DI_OP_BR_A */
PPLUS_CHAIN(DI_OP_FTOF_32_64_V, di_h_const64_to_v, 320) /* 0.06% DI_OP_FTOF_32_64_V -> DI_OP_CONST64_TO_V */
PPLUS_CHAIN(DI_OP_LD32BE_V_V, di_h_ld32be_chk, 321) /* 0.06% DI_OP_LD32BE_V_V -> DI_OP_LD32BE_CHK */
PPLUS_CHAIN(DI_OP_CHECK_ADDR32_FAST_P0, di_h_st32be_dirty_p0_v, 322) /* 0.06% DI_OP_CHECK_ADDR32_FAST_P0 -> DI_OP_ST32BE_DIRTY_P0_V */
PPLUS_CHAIN(DI_OP_LD64BE_V_V, di_h_fmul64_vv_v, 323) /* 0.06% DI_OP_LD64BE_V_V -> DI_OP_FMUL64_VV_V */
PPLUS_CHAIN(DI_OP_LD64BE_P0_V, di_h_fused_ld32be_4_v, 324) /* 0.06% DI_OP_LD64BE_P0_V -> DI_OP_FUSED_LD32BE_4_V */
PPLUS_CHAIN(DI_OP_FUSED_LD32BE_2_V, di_h_fwiden_v, 325) /* 0.06% DI_OP_FUSED_LD32BE_2_V -> DI_OP_FWIDEN_V */
PPLUS_CHAIN(DI_OP_SUB64_VI_V, di_h_cmp32_ule_vi_br, 326) /* 0.06% DI_OP_SUB64_VI_V -> DI_OP_CMP32_ULE_VI_BR */
PPLUS_CHAIN(DI_OP_LD32BE_CHK, di_h_fused_sext32_cmp32_eq_vi_br, 327) /* 0.06% DI_OP_LD32BE_CHK -> DI_OP_FUSED_SEXT32_CMP32_EQ_VI_BR */
PPLUS_CHAIN(DI_OP_FADD32_VV_V, di_h_st32be_v_f, 328) /* 0.06% DI_OP_FADD32_VV_V -> DI_OP_ST32BE_V_F */
PPLUS_CHAIN(DI_OP_FWIDEN_V, di_h_and32_vi_v, 329) /* 0.06% DI_OP_FWIDEN_V -> DI_OP_AND32_VI_V */
PPLUS_CHAIN(DI_OP_LD32BE_V_V, di_h_fmul32_vv_v, 330) /* 0.06% DI_OP_LD32BE_V_V -> DI_OP_FMUL32_VV_V */
PPLUS_CHAIN(DI_OP_FTOF_32_64_V, di_h_fcmp32_vv, 331) /* 0.06% DI_OP_FTOF_32_64_V -> DI_OP_FCMP32_VV */
PPLUS_CHAIN(DI_OP_LD32BE_V_V, di_h_const32_to_v, 332) /* 0.06% DI_OP_LD32BE_V_V -> DI_OP_CONST32_TO_V */
PPLUS_CHAIN(DI_OP_SHL32_VI_V, di_h_add32_av_a, 333) /* 0.06% DI_OP_SHL32_VI_V -> DI_OP_ADD32_AV_A */
PPLUS_CHAIN(DI_OP_ADD32_VV_V, di_h_add32_vv_v, 334) /* 0.06% DI_OP_ADD32_VV_V -> DI_OP_ADD32_VV_V */
PPLUS_CHAIN(DI_OP_FUSED_CHECK_ADDR32_TABLES2_V, di_h_st32be_v_v, 335) /* 0.06% DI_OP_FUSED_CHECK_ADDR32_TABLES2_V -> DI_OP_ST32BE_V_V */
PPLUS_CHAIN(DI_OP_FUSED_CHECK_ADDR32_LD8U, di_h_sub64_vi_v, 336) /* 0.06% DI_OP_FUSED_CHECK_ADDR32_LD8U -> DI_OP_SUB64_VI_V */
PPLUS_CHAIN(DI_OP_ADD32_VV_V, di_h_ld8u_chk, 337) /* 0.06% DI_OP_ADD32_VV_V -> DI_OP_LD8U_CHK */
PPLUS_CHAIN(DI_OP_POLL_UNCOUNTED, di_h_mov2_vv_jmp, 338) /* 0.06% DI_OP_POLL_UNCOUNTED -> DI_OP_MOV2_VV_JMP */
PPLUS_CHAIN(DI_OP_ST32BE_P0_V, di_h_st32be_p0_a, 339) /* 0.06% DI_OP_ST32BE_P0_V -> DI_OP_ST32BE_P0_A */
PPLUS_CHAIN(DI_OP_FUSED_CHECK_ADDR32_LD32BE, di_h_cmp32_eq_ai_br, 340) /* 0.06% DI_OP_FUSED_CHECK_ADDR32_LD32BE -> DI_OP_CMP32_EQ_AI_BR */
PPLUS_CHAIN(DI_OP_FUSED_CHECK_ADDR32_TABLES2_V, di_h_const32_to_v, 341) /* 0.06% DI_OP_FUSED_CHECK_ADDR32_TABLES2_V -> DI_OP_CONST32_TO_V */
PPLUS_CHAIN(DI_OP_MOV_V_TO_V, di_h_mov_v_to_v_link_direct_tbl_limit, 342) /* 0.05% DI_OP_MOV_V_TO_V -> DI_OP_MOV_V_TO_V_LINK_DIRECT_TBL_LIMIT */
PPLUS_CHAIN(DI_OP_ADD32_VI_V, di_h_const32_to_v, 343) /* 0.05% DI_OP_ADD32_VI_V -> DI_OP_CONST32_TO_V */
PPLUS_CHAIN(DI_OP_FTOF_64_32_V, di_h_fsub32_vv_v, 344) /* 0.05% DI_OP_FTOF_64_32_V -> DI_OP_FSUB32_VV_V */

PPLUS_CHAIN3(DI_OP_ADD32_P0I_V, pplus_ch_6, 0) /* 0.58% DI_OP_ADD32_P0I_V -> DI_OP_AND32_VI_V -> DI_OP_MOV_V_TO_V */
PPLUS_CHAIN3(DI_OP_AND32_VI_V, pplus_ch_7, 1) /* 0.57% DI_OP_AND32_VI_V -> DI_OP_MOV_V_TO_V -> DI_OP_MOV_P0_LINK_RETURN_DIRECT_TBL_LIMIT */
PPLUS_CHAIN3(DI_OP_FUSED_CHECK_ADDR32_TABLES2_P0, pplus_ch_2, 2) /* 0.54% DI_OP_FUSED_CHECK_ADDR32_TABLES2_P0 -> DI_OP_FUSED_ST32BE_P0_P0 -> DI_OP_ADD32_P0I_V */
PPLUS_CHAIN3(DI_OP_LD32BE_CHK, pplus_ch_1, 3) /* 0.48% DI_OP_LD32BE_CHK -> DI_OP_LD32BE_CHK_A -> DI_OP_AND32_AI_V */
PPLUS_CHAIN3(DI_OP_LD32BE_P0_V, pplus_ch_0, 4) /* 0.45% DI_OP_LD32BE_P0_V -> DI_OP_ADD32_P0I_V -> DI_OP_AND32_VI_V */
PPLUS_CHAIN3(DI_OP_FUSED_LD32BE_2_P0, pplus_ch_13, 5) /* 0.45% DI_OP_FUSED_LD32BE_2_P0 -> DI_OP_FWIDEN_V -> DI_OP_LD64BE_P0_V */
PPLUS_CHAIN3(DI_OP_FWIDEN_V, pplus_ch_14, 6) /* 0.42% DI_OP_FWIDEN_V -> DI_OP_LD64BE_P0_V -> DI_OP_FUSED_LD32BE_2_P0 */
PPLUS_CHAIN3(DI_OP_FUSED_FCUT_ST32BE_2_V, pplus_ch_21, 7) /* 0.39% DI_OP_FUSED_FCUT_ST32BE_2_V -> DI_OP_ST64BE_V_V -> DI_OP_FUSED_FCUT_ST32BE_2_V */
PPLUS_CHAIN3(DI_OP_LD64BE_P0_V, pplus_ch_8, 8) /* 0.37% DI_OP_LD64BE_P0_V -> DI_OP_FUSED_LD32BE_2_P0 -> DI_OP_FWIDEN_V */
PPLUS_CHAIN3(DI_OP_FUSED_ST32BE_P0_P0, pplus_ch_25, 9) /* 0.37% DI_OP_FUSED_ST32BE_P0_P0 -> DI_OP_ADD32_P0I_V -> DI_OP_ST32BE_V_V */
PPLUS_CHAIN3(DI_OP_CMP32_VV, pplus_ch_28, 10) /* 0.34% DI_OP_CMP32_VV -> DI_OP_CMP32_SLT_VI -> DI_OP_AND32_VV_V */
PPLUS_CHAIN3(DI_OP_SHL32_VI_V, pplus_ch_31, 11) /* 0.34% DI_OP_SHL32_VI_V -> DI_OP_CMP32_VV -> DI_OP_CMP32_SLT_VI */
PPLUS_CHAIN3(DI_OP_SHRS32_VI_V, pplus_ch_30, 12) /* 0.34% DI_OP_SHRS32_VI_V -> DI_OP_SHL32_VI_V -> DI_OP_CMP32_VV */
PPLUS_CHAIN3(DI_OP_FWIDEN_V, pplus_ch_3, 13) /* 0.31% DI_OP_FWIDEN_V -> DI_OP_LD32BE_V_V -> DI_OP_FWIDEN_V */
PPLUS_CHAIN3(DI_OP_ST64BE_V_V, pplus_ch_19, 14) /* 0.30% DI_OP_ST64BE_V_V -> DI_OP_FUSED_FCUT_ST32BE_2_V -> DI_OP_ST64BE_V_V */
PPLUS_CHAIN3(DI_OP_SEXT_32_64_V, pplus_ch_38, 15) /* 0.28% DI_OP_SEXT_32_64_V -> DI_OP_SEXT_32_64_V -> DI_OP_SUB64_VV_V */
PPLUS_CHAIN3(DI_OP_LD32BE_CHK_A, pplus_ch_39, 16) /* 0.26% DI_OP_LD32BE_CHK_A -> DI_OP_AND32_AI_V -> DI_OP_MOV_V_TO_V_LINK_DIRECT_TBL_LIMIT */
PPLUS_CHAIN3(DI_OP_LD32BE_V_V, pplus_ch_23, 17) /* 0.26% DI_OP_LD32BE_V_V -> DI_OP_FWIDEN_V -> DI_OP_LD32BE_V_V */
PPLUS_CHAIN3(DI_OP_CONST32_TO_V, pplus_ch_47, 18) /* 0.25% DI_OP_CONST32_TO_V -> DI_OP_SELECT_V -> DI_OP_CONST64_TO_V */
PPLUS_CHAIN3(DI_OP_FUSED_LD32BE_2_P0, pplus_ch_0, 19) /* 0.24% DI_OP_FUSED_LD32BE_2_P0 -> DI_OP_ADD32_P0I_V -> DI_OP_AND32_VI_V */
PPLUS_CHAIN3(DI_OP_LD32BE_CHK_A, pplus_ch_1, 20) /* 0.23% DI_OP_LD32BE_CHK_A -> DI_OP_LD32BE_CHK_A -> DI_OP_AND32_AI_V */
PPLUS_CHAIN3(DI_OP_ADD32_VI_V, pplus_ch_65, 21) /* 0.20% DI_OP_ADD32_VI_V -> DI_OP_SUB32_VI_V -> DI_OP_CMP32_NE_AI_BR */
PPLUS_CHAIN3(DI_OP_FUSED_LD32BE_2_P0, pplus_ch_10, 22) /* 0.20% DI_OP_FUSED_LD32BE_2_P0 -> DI_OP_LD32BE_P0_V -> DI_OP_ADD32_P0I_V */
PPLUS_CHAIN3(DI_OP_CONST64_TO_V, pplus_ch_45, 23) /* 0.20% DI_OP_CONST64_TO_V -> DI_OP_SELECT_V -> DI_OP_CONST32_TO_V */
PPLUS_CHAIN3(DI_OP_SELECT_V, pplus_ch_17, 24) /* 0.20% DI_OP_SELECT_V -> DI_OP_CONST64_TO_V -> DI_OP_SELECT_V */
PPLUS_CHAIN3(DI_OP_SELECT_V, pplus_ch_27, 25) /* 0.20% DI_OP_SELECT_V -> DI_OP_CONST32_TO_V -> DI_OP_SELECT_V */
PPLUS_CHAIN3(DI_OP_CONST64_TO_V, pplus_ch_18, 26) /* 0.20% DI_OP_CONST64_TO_V -> DI_OP_CONST32_TO_V -> DI_OP_CONST64_TO_V */
PPLUS_CHAIN3(DI_OP_CONST32_TO_V, pplus_ch_17, 27) /* 0.20% DI_OP_CONST32_TO_V -> DI_OP_CONST64_TO_V -> DI_OP_SELECT_V */
PPLUS_CHAIN3(DI_OP_CONST32_TO_V, pplus_ch_63, 28) /* 0.20% DI_OP_CONST32_TO_V -> DI_OP_CONST64_TO_V -> DI_OP_CONST32_TO_V */
PPLUS_CHAIN3(DI_OP_FMUL32_VV_V, pplus_ch_43, 29) /* 0.18% DI_OP_FMUL32_VV_V -> DI_OP_FTOF_32_64_V -> DI_OP_FMUL32_VV_V */
PPLUS_CHAIN3(DI_OP_LD32BE_CHK_A, pplus_ch_68, 30) /* 0.18% DI_OP_LD32BE_CHK_A -> DI_OP_AND32_AI_V -> DI_OP_MOV2_VV */
PPLUS_CHAIN3(DI_OP_LD32BE_CHK, pplus_ch_32, 31) /* 0.18% DI_OP_LD32BE_CHK -> DI_OP_SHRS32_VI_V -> DI_OP_SHL32_VI_V */
PPLUS_CHAIN3(DI_OP_LD32BE_CHK, pplus_ch_22, 32) /* 0.18% DI_OP_LD32BE_CHK -> DI_OP_LD32BE_CHK_A -> DI_OP_LD32BE_CHK_A */
PPLUS_CHAIN3(DI_OP_AND32_AI_V, pplus_ch_26, 33) /* 0.18% DI_OP_AND32_AI_V -> DI_OP_MOV2_VV -> DI_OP_CONST32_TO_V */
PPLUS_CHAIN3(DI_OP_CONST32_TO_V, pplus_ch_66, 34) /* 0.18% DI_OP_CONST32_TO_V -> DI_OP_ST32BE_V_V -> DI_OP_CONST32_TO_V */
PPLUS_CHAIN3(DI_OP_SEXT_32_64_V, pplus_ch_92, 35) /* 0.17% DI_OP_SEXT_32_64_V -> DI_OP_SUB64_VV_V -> DI_OP_CMP32_SLT_VV_BR */
PPLUS_CHAIN3(DI_OP_CONST32_TO_V, pplus_ch_91, 36) /* 0.17% DI_OP_CONST32_TO_V -> DI_OP_ST8_CHK -> DI_OP_ADD32_VI_V */
PPLUS_CHAIN3(DI_OP_SELECT_V, pplus_ch_57, 37) /* 0.17% DI_OP_SELECT_V -> DI_OP_FMUL64_VV_V -> DI_OP_FTOF_64_32_V */
PPLUS_CHAIN3(DI_OP_FTOF_32_64_V, pplus_ch_12, 38) /* 0.17% DI_OP_FTOF_32_64_V -> DI_OP_FMUL32_VV_V -> DI_OP_FTOF_32_64_V */
PPLUS_CHAIN3(DI_OP_AND64_VI_V, pplus_ch_98, 39) /* 0.17% DI_OP_AND64_VI_V -> DI_OP_AND64_VI_V -> DI_OP_ADD64_VV_V */
PPLUS_CHAIN3(DI_OP_AND64_VI_V, pplus_ch_97, 40) /* 0.17% DI_OP_AND64_VI_V -> DI_OP_ADD64_VV_V -> DI_OP_SELECT_V */
PPLUS_CHAIN3(DI_OP_FCMP64_VV, pplus_ch_99, 41) /* 0.17% DI_OP_FCMP64_VV -> DI_OP_AND64_VI_V -> DI_OP_AND64_VI_V */
PPLUS_CHAIN3(DI_OP_ADD64_VV_V, pplus_ch_96, 42) /* 0.17% DI_OP_ADD64_VV_V -> DI_OP_SELECT_V -> DI_OP_FMUL64_VV_V */
PPLUS_CHAIN3(DI_OP_ST64BE_V_V, pplus_ch_5, 43) /* 0.16% DI_OP_ST64BE_V_V -> DI_OP_AND32_VI_V -> DI_OP_FUSED_GUARD_CMP32_EQ_VI */
PPLUS_CHAIN3(DI_OP_AND32_VI_V, pplus_ch_105, 44) /* 0.16% DI_OP_AND32_VI_V -> DI_OP_FUSED_GUARD_CMP32_EQ_VI -> DI_OP_FUSED_FCUT_ST32BE_2_V */
PPLUS_CHAIN3(DI_OP_CONST32_TO_V, pplus_ch_106, 45) /* 0.16% DI_OP_CONST32_TO_V -> DI_OP_ST32BE_CHK -> DI_OP_CONST32_TO_V */
PPLUS_CHAIN3(DI_OP_CONST32_TO_V, pplus_ch_78, 46) /* 0.16% DI_OP_CONST32_TO_V -> DI_OP_MOV_V_TO_P0 -> DI_OP_LINK_CALL_DIRECT_TBL_LIMIT */
PPLUS_CHAIN3(DI_OP_ADD32_P0I_V, pplus_ch_109, 47) /* 0.16% DI_OP_ADD32_P0I_V -> DI_OP_ST32BE_V_V -> DI_OP_ST64BE_V_V */
PPLUS_CHAIN3(DI_OP_LD32BE_CHK_A, pplus_ch_83, 48) /* 0.16% DI_OP_LD32BE_CHK_A -> DI_OP_AND32_AI_V -> DI_OP_MOV4_VV */
PPLUS_CHAIN3(DI_OP_SHRU64_VI_V, pplus_ch_115, 49) /* 0.15% DI_OP_SHRU64_VI_V -> DI_OP_AND64_VI_V -> DI_OP_CMP64_EQ_VI */

static const dragoon_interp_chain kPplusChains[] = {
    { (uint16_t)DI_OP_ADD32_P0I_V, (uint16_t)DI_OP_AND32_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_0 },
    { (uint16_t)DI_OP_LD32BE_CHK_A, (uint16_t)DI_OP_AND32_AI_V, UINT16_MAX, 0, (const void *)pplus_ch_1 },
    { (uint16_t)DI_OP_FUSED_ST32BE_P0_P0, (uint16_t)DI_OP_ADD32_P0I_V, UINT16_MAX, 0, (const void *)pplus_ch_2 },
    { (uint16_t)DI_OP_LD32BE_V_V, (uint16_t)DI_OP_FWIDEN_V, UINT16_MAX, 0, (const void *)pplus_ch_3 },
    { (uint16_t)DI_OP_LD32BE_CHK, (uint16_t)DI_OP_LD32BE_CHK_A, UINT16_MAX, 0, (const void *)pplus_ch_4 },
    { (uint16_t)DI_OP_AND32_VI_V, (uint16_t)DI_OP_FUSED_GUARD_CMP32_EQ_VI, UINT16_MAX, 0, (const void *)pplus_ch_5 },
    { (uint16_t)DI_OP_AND32_VI_V, (uint16_t)DI_OP_MOV_V_TO_V, UINT16_MAX, 0, (const void *)pplus_ch_6 },
    { (uint16_t)DI_OP_MOV_V_TO_V, (uint16_t)DI_OP_MOV_P0_LINK_RETURN_DIRECT_TBL_LIMIT, UINT16_MAX, 0, (const void *)pplus_ch_7 },
    { (uint16_t)DI_OP_FUSED_LD32BE_2_P0, (uint16_t)DI_OP_FWIDEN_V, UINT16_MAX, 0, (const void *)pplus_ch_8 },
    { (uint16_t)DI_OP_FUSED_CHECK_ADDR32_TABLES2_P0, (uint16_t)DI_OP_FUSED_ST32BE_P0_P0, UINT16_MAX, 0, (const void *)pplus_ch_9 },
    { (uint16_t)DI_OP_LD32BE_P0_V, (uint16_t)DI_OP_ADD32_P0I_V, UINT16_MAX, 0, (const void *)pplus_ch_10 },
    { (uint16_t)DI_OP_CHECK_ADDR32_FAST_P0, (uint16_t)DI_OP_FUSED_LD32BE_2_P0, UINT16_MAX, 0, (const void *)pplus_ch_11 },
    { (uint16_t)DI_OP_FMUL32_VV_V, (uint16_t)DI_OP_FTOF_32_64_V, UINT16_MAX, 0, (const void *)pplus_ch_12 },
    { (uint16_t)DI_OP_FWIDEN_V, (uint16_t)DI_OP_LD64BE_P0_V, UINT16_MAX, 0, (const void *)pplus_ch_13 },
    { (uint16_t)DI_OP_LD64BE_P0_V, (uint16_t)DI_OP_FUSED_LD32BE_2_P0, UINT16_MAX, 0, (const void *)pplus_ch_14 },
    { (uint16_t)DI_OP_CONST32_TO_V, (uint16_t)DI_OP_LINK_CALL_DIRECT_TBL_LIMIT, UINT16_MAX, 0, (const void *)pplus_ch_15 },
    { (uint16_t)DI_OP_MOV_V_TO_V, (uint16_t)DI_OP_CONST32_TO_V, UINT16_MAX, 0, (const void *)pplus_ch_16 },
    { (uint16_t)DI_OP_CONST64_TO_V, (uint16_t)DI_OP_SELECT_V, UINT16_MAX, 0, (const void *)pplus_ch_17 },
    { (uint16_t)DI_OP_CONST32_TO_V, (uint16_t)DI_OP_CONST64_TO_V, UINT16_MAX, 0, (const void *)pplus_ch_18 },
    { (uint16_t)DI_OP_FUSED_FCUT_ST32BE_2_V, (uint16_t)DI_OP_ST64BE_V_V, UINT16_MAX, 0, (const void *)pplus_ch_19 },
    { (uint16_t)DI_OP_AND32_VI_V, (uint16_t)DI_OP_LINK_RETURN_DIRECT_TBL_LIMIT, UINT16_MAX, 0, (const void *)pplus_ch_20 },
    { (uint16_t)DI_OP_ST64BE_V_V, (uint16_t)DI_OP_FUSED_FCUT_ST32BE_2_V, UINT16_MAX, 0, (const void *)pplus_ch_21 },
    { (uint16_t)DI_OP_LD32BE_CHK_A, (uint16_t)DI_OP_LD32BE_CHK_A, UINT16_MAX, 0, (const void *)pplus_ch_22 },
    { (uint16_t)DI_OP_FWIDEN_V, (uint16_t)DI_OP_LD32BE_V_V, UINT16_MAX, 0, (const void *)pplus_ch_23 },
    { (uint16_t)DI_OP_FTOF_64_32_V, (uint16_t)DI_OP_FTOF_32_64_V, UINT16_MAX, 0, (const void *)pplus_ch_24 },
    { (uint16_t)DI_OP_ADD32_P0I_V, (uint16_t)DI_OP_ST32BE_V_V, UINT16_MAX, 0, (const void *)pplus_ch_25 },
    { (uint16_t)DI_OP_MOV2_VV, (uint16_t)DI_OP_CONST32_TO_V, UINT16_MAX, 0, (const void *)pplus_ch_26 },
    { (uint16_t)DI_OP_CONST32_TO_V, (uint16_t)DI_OP_SELECT_V, UINT16_MAX, 0, (const void *)pplus_ch_27 },
    { (uint16_t)DI_OP_CMP32_SLT_VI, (uint16_t)DI_OP_AND32_VV_V, UINT16_MAX, 0, (const void *)pplus_ch_28 },
    { (uint16_t)DI_OP_CONST32_TO_V, (uint16_t)DI_OP_ST32BE_V_V, UINT16_MAX, 0, (const void *)pplus_ch_29 },
    { (uint16_t)DI_OP_SHL32_VI_V, (uint16_t)DI_OP_CMP32_VV, UINT16_MAX, 0, (const void *)pplus_ch_30 },
    { (uint16_t)DI_OP_CMP32_VV, (uint16_t)DI_OP_CMP32_SLT_VI, UINT16_MAX, 0, (const void *)pplus_ch_31 },
    { (uint16_t)DI_OP_SHRS32_VI_V, (uint16_t)DI_OP_SHL32_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_32 },
    { (uint16_t)DI_OP_FUSED_CHECK_ADDR32_LD32BE, (uint16_t)DI_OP_FWIDEN_V, UINT16_MAX, 0, (const void *)pplus_ch_33 },
    { (uint16_t)DI_OP_CONST32_TO_V, (uint16_t)DI_OP_JMP, UINT16_MAX, 0, (const void *)pplus_ch_34 },
    { (uint16_t)DI_OP_CHECK_ADDR32_FAST_V, (uint16_t)DI_OP_LD16BE_U_V_V, UINT16_MAX, 0, (const void *)pplus_ch_35 },
    { (uint16_t)DI_OP_SEXT_32_64_V, (uint16_t)DI_OP_SEXT_32_64_V, UINT16_MAX, 0, (const void *)pplus_ch_36 },
    { (uint16_t)DI_OP_MOV4_VV, (uint16_t)DI_OP_MOV4_VV, UINT16_MAX, 0, (const void *)pplus_ch_37 },
    { (uint16_t)DI_OP_SEXT_32_64_V, (uint16_t)DI_OP_SUB64_VV_V, UINT16_MAX, 0, (const void *)pplus_ch_38 },
    { (uint16_t)DI_OP_AND32_AI_V, (uint16_t)DI_OP_MOV_V_TO_V_LINK_DIRECT_TBL_LIMIT, UINT16_MAX, 0, (const void *)pplus_ch_39 },
    { (uint16_t)DI_OP_CONST32_TO_V, (uint16_t)DI_OP_MOV_V_TO_P0, UINT16_MAX, 0, (const void *)pplus_ch_40 },
    { (uint16_t)DI_OP_FUSED_CHECK_ADDR32_LD32BE, (uint16_t)DI_OP_LD32BE_V_V, UINT16_MAX, 0, (const void *)pplus_ch_41 },
    { (uint16_t)DI_OP_LD32BE_CHK, (uint16_t)DI_OP_FWIDEN_V, UINT16_MAX, 0, (const void *)pplus_ch_42 },
    { (uint16_t)DI_OP_FTOF_32_64_V, (uint16_t)DI_OP_FMUL32_VV_V, UINT16_MAX, 0, (const void *)pplus_ch_43 },
    { (uint16_t)DI_OP_CONST64_TO_V, (uint16_t)DI_OP_AND64_VV_V, UINT16_MAX, 0, (const void *)pplus_ch_44 },
    { (uint16_t)DI_OP_SELECT_V, (uint16_t)DI_OP_CONST32_TO_V, UINT16_MAX, 0, (const void *)pplus_ch_45 },
    { (uint16_t)DI_OP_ADD32_VI_V, (uint16_t)DI_OP_ADD32_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_46 },
    { (uint16_t)DI_OP_SELECT_V, (uint16_t)DI_OP_CONST64_TO_V, UINT16_MAX, 0, (const void *)pplus_ch_47 },
    { (uint16_t)DI_OP_SUB64_VI_V, (uint16_t)DI_OP_CMP32_NE_VI_BR, UINT16_MAX, 0, (const void *)pplus_ch_48 },
    { (uint16_t)DI_OP_ST32BE_P0_V, (uint16_t)DI_OP_ST32BE_P0_V, UINT16_MAX, 0, (const void *)pplus_ch_49 },
    { (uint16_t)DI_OP_FUSED_LD32BE_2_P0, (uint16_t)DI_OP_ADD32_P0I_V, UINT16_MAX, 0, (const void *)pplus_ch_50 },
    { (uint16_t)DI_OP_FCMP32_VV, (uint16_t)DI_OP_CMP32_EQ_AI_BR, UINT16_MAX, 0, (const void *)pplus_ch_51 },
    { (uint16_t)DI_OP_CONST32_TO_V, (uint16_t)DI_OP_ST8_CHK, UINT16_MAX, 0, (const void *)pplus_ch_52 },
    { (uint16_t)DI_OP_MOV3_VV, (uint16_t)DI_OP_CONST32_TO_V, UINT16_MAX, 0, (const void *)pplus_ch_53 },
    { (uint16_t)DI_OP_FCMP32_VV, (uint16_t)DI_OP_FCMP32_VV, UINT16_MAX, 0, (const void *)pplus_ch_54 },
    { (uint16_t)DI_OP_FUSED_ST32BE_2_V, (uint16_t)DI_OP_ST32BE_V_V, UINT16_MAX, 0, (const void *)pplus_ch_55 },
    { (uint16_t)DI_OP_FCMP64_VV, (uint16_t)DI_OP_CMP32_EQ_AI_BR, UINT16_MAX, 0, (const void *)pplus_ch_56 },
    { (uint16_t)DI_OP_FMUL64_VV_V, (uint16_t)DI_OP_FTOF_64_32_V, UINT16_MAX, 0, (const void *)pplus_ch_57 },
    { (uint16_t)DI_OP_FUSED_LD32BE_2_P0, (uint16_t)DI_OP_LD32BE_P0_V, UINT16_MAX, 0, (const void *)pplus_ch_58 },
    { (uint16_t)DI_OP_FSUB64_VV_V, (uint16_t)DI_OP_FTOF_64_32_V, UINT16_MAX, 0, (const void *)pplus_ch_59 },
    { (uint16_t)DI_OP_FCMP64_VV, (uint16_t)DI_OP_FCMP64_VV, UINT16_MAX, 0, (const void *)pplus_ch_60 },
    { (uint16_t)DI_OP_MOV_V_TO_V, (uint16_t)DI_OP_SUB64_VV_V, UINT16_MAX, 0, (const void *)pplus_ch_61 },
    { (uint16_t)DI_OP_FUSED_SEXT32_SUB64_VI, (uint16_t)DI_OP_CMP32_SLT_VI_BR, UINT16_MAX, 0, (const void *)pplus_ch_62 },
    { (uint16_t)DI_OP_CONST64_TO_V, (uint16_t)DI_OP_CONST32_TO_V, UINT16_MAX, 0, (const void *)pplus_ch_63 },
    { (uint16_t)DI_OP_CONST32_TO_V, (uint16_t)DI_OP_LD64BE_V_V, UINT16_MAX, 0, (const void *)pplus_ch_64 },
    { (uint16_t)DI_OP_SUB32_VI_V, (uint16_t)DI_OP_CMP32_NE_AI_BR, UINT16_MAX, 0, (const void *)pplus_ch_65 },
    { (uint16_t)DI_OP_ST32BE_V_V, (uint16_t)DI_OP_CONST32_TO_V, UINT16_MAX, 0, (const void *)pplus_ch_66 },
    { (uint16_t)DI_OP_FADD32_VV_V, (uint16_t)DI_OP_FTOF_32_64_V, UINT16_MAX, 0, (const void *)pplus_ch_67 },
    { (uint16_t)DI_OP_AND32_AI_V, (uint16_t)DI_OP_MOV2_VV, UINT16_MAX, 0, (const void *)pplus_ch_68 },
    { (uint16_t)DI_OP_ADD32_AV_V, (uint16_t)DI_OP_LD32BE_CHK_A, UINT16_MAX, 0, (const void *)pplus_ch_69 },
    { (uint16_t)DI_OP_ADD32_VI_V, (uint16_t)DI_OP_SUB32_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_70 },
    { (uint16_t)DI_OP_ADD32_VV_V, (uint16_t)DI_OP_LD32BE_CHK_A, UINT16_MAX, 0, (const void *)pplus_ch_71 },
    { (uint16_t)DI_OP_CONST32_TO_V, (uint16_t)DI_OP_ST32BE_CHK, UINT16_MAX, 0, (const void *)pplus_ch_72 },
    { (uint16_t)DI_OP_MOV4_VV, (uint16_t)DI_OP_MOV2_VV, UINT16_MAX, 0, (const void *)pplus_ch_73 },
    { (uint16_t)DI_OP_MOV4_VV, (uint16_t)DI_OP_MOV_V_TO_V, UINT16_MAX, 0, (const void *)pplus_ch_74 },
    { (uint16_t)DI_OP_POLL_UNCOUNTED, (uint16_t)DI_OP_MOV_V_TO_V_JMP, UINT16_MAX, 0, (const void *)pplus_ch_75 },
    { (uint16_t)DI_OP_AND32_VI_V, (uint16_t)DI_OP_MOV3_VV, UINT16_MAX, 0, (const void *)pplus_ch_76 },
    { (uint16_t)DI_OP_CHECK_ADDR32_FAST_P0, (uint16_t)DI_OP_LD32BE_P0_V, UINT16_MAX, 0, (const void *)pplus_ch_77 },
    { (uint16_t)DI_OP_MOV_V_TO_P0, (uint16_t)DI_OP_LINK_CALL_DIRECT_TBL_LIMIT, UINT16_MAX, 0, (const void *)pplus_ch_78 },
    { (uint16_t)DI_OP_FUSED_ST32BE_4_V, (uint16_t)DI_OP_FUSED_ST32BE_4_V, UINT16_MAX, 0, (const void *)pplus_ch_79 },
    { (uint16_t)DI_OP_LD32BE_P0_V, (uint16_t)DI_OP_FWIDEN_V, UINT16_MAX, 0, (const void *)pplus_ch_80 },
    { (uint16_t)DI_OP_FUSED_LD32BE_2_P0, (uint16_t)DI_OP_FUSED_LD32BE_2_P0, UINT16_MAX, 0, (const void *)pplus_ch_81 },
    { (uint16_t)DI_OP_LD32BE_CHK, (uint16_t)DI_OP_SHRS32_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_82 },
    { (uint16_t)DI_OP_AND32_AI_V, (uint16_t)DI_OP_MOV4_VV, UINT16_MAX, 0, (const void *)pplus_ch_83 },
    { (uint16_t)DI_OP_FMUL64_VV_V, (uint16_t)DI_OP_FADD64_VV_V, UINT16_MAX, 0, (const void *)pplus_ch_84 },
    { (uint16_t)DI_OP_ADD32_AV_A, (uint16_t)DI_OP_ADD32_AI_V, UINT16_MAX, 0, (const void *)pplus_ch_85 },
    { (uint16_t)DI_OP_FWIDEN_V, (uint16_t)DI_OP_FCMP64_VV, UINT16_MAX, 0, (const void *)pplus_ch_86 },
    { (uint16_t)DI_OP_MOV_V_TO_V, (uint16_t)DI_OP_CONST32_TO_V_LINK_CALL_DIRECT_LIMIT, UINT16_MAX, 0, (const void *)pplus_ch_87 },
    { (uint16_t)DI_OP_MOV4_VV, (uint16_t)DI_OP_CONST32_TO_V, UINT16_MAX, 0, (const void *)pplus_ch_88 },
    { (uint16_t)DI_OP_MOV_V_TO_V, (uint16_t)DI_OP_MOV_V_TO_V, UINT16_MAX, 0, (const void *)pplus_ch_89 },
    { (uint16_t)DI_OP_FADD64_VV_V, (uint16_t)DI_OP_FMUL64_VV_V, UINT16_MAX, 0, (const void *)pplus_ch_90 },
    { (uint16_t)DI_OP_ST8_CHK, (uint16_t)DI_OP_ADD32_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_91 },
    { (uint16_t)DI_OP_SUB64_VV_V, (uint16_t)DI_OP_CMP32_SLT_VV_BR, UINT16_MAX, 0, (const void *)pplus_ch_92 },
    { (uint16_t)DI_OP_AND32_AI_V, (uint16_t)DI_OP_FUSED_SEXT32_CMP32_EQ_VI_BR, UINT16_MAX, 0, (const void *)pplus_ch_93 },
    { (uint16_t)DI_OP_POLL_UNCOUNTED, (uint16_t)DI_OP_JMP, UINT16_MAX, 0, (const void *)pplus_ch_94 },
    { (uint16_t)DI_OP_FUSED_CHECK_ADDR32_TABLES2_V, (uint16_t)DI_OP_FUSED_ST32BE_2_V, UINT16_MAX, 0, (const void *)pplus_ch_95 },
    { (uint16_t)DI_OP_SELECT_V, (uint16_t)DI_OP_FMUL64_VV_V, UINT16_MAX, 0, (const void *)pplus_ch_96 },
    { (uint16_t)DI_OP_ADD64_VV_V, (uint16_t)DI_OP_SELECT_V, UINT16_MAX, 0, (const void *)pplus_ch_97 },
    { (uint16_t)DI_OP_AND64_VI_V, (uint16_t)DI_OP_ADD64_VV_V, UINT16_MAX, 0, (const void *)pplus_ch_98 },
    { (uint16_t)DI_OP_AND64_VI_V, (uint16_t)DI_OP_AND64_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_99 },
    { (uint16_t)DI_OP_FCMP64_VV, (uint16_t)DI_OP_AND64_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_100 },
    { (uint16_t)DI_OP_SHL64_VI_V, (uint16_t)DI_OP_OR64_VV_V, UINT16_MAX, 0, (const void *)pplus_ch_101 },
    { (uint16_t)DI_OP_FMUL32_VV_V, (uint16_t)DI_OP_FMUL32_VV_V, UINT16_MAX, 0, (const void *)pplus_ch_102 },
    { (uint16_t)DI_OP_LD32BE_CHK_A, (uint16_t)DI_OP_CMP32_EQ_AI_BR, UINT16_MAX, 0, (const void *)pplus_ch_103 },
    { (uint16_t)DI_OP_ST64BE_V_V, (uint16_t)DI_OP_AND32_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_104 },
    { (uint16_t)DI_OP_FUSED_GUARD_CMP32_EQ_VI, (uint16_t)DI_OP_FUSED_FCUT_ST32BE_2_V, UINT16_MAX, 0, (const void *)pplus_ch_105 },
    { (uint16_t)DI_OP_ST32BE_CHK, (uint16_t)DI_OP_CONST32_TO_V, UINT16_MAX, 0, (const void *)pplus_ch_106 },
    { (uint16_t)DI_OP_ADD32_P0I_V, (uint16_t)DI_OP_FUSED_CHECK_ADDR32_LD32BE, UINT16_MAX, 0, (const void *)pplus_ch_107 },
    { (uint16_t)DI_OP_CONST32_TO_V, (uint16_t)DI_OP_MOV_P0_LINK_CALL_DIRECT_LIMIT, UINT16_MAX, 0, (const void *)pplus_ch_108 },
    { (uint16_t)DI_OP_ST32BE_V_V, (uint16_t)DI_OP_ST64BE_V_V, UINT16_MAX, 0, (const void *)pplus_ch_109 },
    { (uint16_t)DI_OP_CONST32_TO_V, (uint16_t)DI_OP_CONST32_TO_V, UINT16_MAX, 0, (const void *)pplus_ch_110 },
    { (uint16_t)DI_OP_FTOF_64_32_V, (uint16_t)DI_OP_FTOF_64_32_V, UINT16_MAX, 0, (const void *)pplus_ch_111 },
    { (uint16_t)DI_OP_AND32_AI_V, (uint16_t)DI_OP_MOV_V_TO_V, UINT16_MAX, 0, (const void *)pplus_ch_112 },
    { (uint16_t)DI_OP_ST32BE_CHK, (uint16_t)DI_OP_ST32BE_CHK, UINT16_MAX, 0, (const void *)pplus_ch_113 },
    { (uint16_t)DI_OP_CONST32_TO_V, (uint16_t)DI_OP_CMP64_VV, UINT16_MAX, 0, (const void *)pplus_ch_114 },
    { (uint16_t)DI_OP_AND64_VI_V, (uint16_t)DI_OP_CMP64_EQ_VI, UINT16_MAX, 0, (const void *)pplus_ch_115 },
    { (uint16_t)DI_OP_SHRU64_VI_V, (uint16_t)DI_OP_AND64_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_116 },
    { (uint16_t)DI_OP_AND64_VV_V, (uint16_t)DI_OP_CMP64_NE_VI, UINT16_MAX, 0, (const void *)pplus_ch_117 },
    { (uint16_t)DI_OP_ADD32_AI_V, (uint16_t)DI_OP_AND32_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_118 },
    { (uint16_t)DI_OP_FWIDEN_V, (uint16_t)DI_OP_FCMP32_VV, UINT16_MAX, 0, (const void *)pplus_ch_119 },
    { (uint16_t)DI_OP_MOV2_VV, (uint16_t)DI_OP_CONST32_TO_V2, UINT16_MAX, 0, (const void *)pplus_ch_120 },
    { (uint16_t)DI_OP_CMP32_EQ_VI, (uint16_t)DI_OP_FUSED_SHL32_OR32_V, UINT16_MAX, 0, (const void *)pplus_ch_121 },
    { (uint16_t)DI_OP_CMP64_VV, (uint16_t)DI_OP_FUSED_SHL32_OR32_V, UINT16_MAX, 0, (const void *)pplus_ch_122 },
    { (uint16_t)DI_OP_FUSED_SHL32_OR32_V, (uint16_t)DI_OP_SHRU64_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_123 },
    { (uint16_t)DI_OP_FUSED_SHL32_OR32_V, (uint16_t)DI_OP_CONST64_TO_V, UINT16_MAX, 0, (const void *)pplus_ch_124 },
    { (uint16_t)DI_OP_CMP64_NE_VI, (uint16_t)DI_OP_FUSED_SHL32_OR32_V, UINT16_MAX, 0, (const void *)pplus_ch_125 },
    { (uint16_t)DI_OP_FUSED_SHL32_OR32_V, (uint16_t)DI_OP_CONST32_TO_V, UINT16_MAX, 0, (const void *)pplus_ch_126 },
    { (uint16_t)DI_OP_LD8U_V_V, (uint16_t)DI_OP_LD8U_V_V, UINT16_MAX, 0, (const void *)pplus_ch_127 },
    { (uint16_t)DI_OP_SUB64_VV_V, (uint16_t)DI_OP_CMP32_ULT_VV_BR, UINT16_MAX, 0, (const void *)pplus_ch_128 },
    { (uint16_t)DI_OP_FUSED_CHECK_ADDR32_LD32BE, (uint16_t)DI_OP_FUSED_LD32BE_4_V, UINT16_MAX, 0, (const void *)pplus_ch_129 },
    { (uint16_t)DI_OP_ST32BE_V_V, (uint16_t)DI_OP_ADD32_AI_V, UINT16_MAX, 0, (const void *)pplus_ch_130 },
    { (uint16_t)DI_OP_SHL32_VI_V, (uint16_t)DI_OP_ADD32_AV_V, UINT16_MAX, 0, (const void *)pplus_ch_131 },
    { (uint16_t)DI_OP_FCMP64_VV, (uint16_t)DI_OP_BR_A, UINT16_MAX, 0, (const void *)pplus_ch_132 },
    { (uint16_t)DI_OP_FMUL32_VV_V, (uint16_t)DI_OP_FMA32_V, UINT16_MAX, 0, (const void *)pplus_ch_133 },
    { (uint16_t)DI_OP_AND32_VV_V, (uint16_t)DI_OP_ADD32_VV_V, UINT16_MAX, 0, (const void *)pplus_ch_134 },
    { (uint16_t)DI_OP_ADD32_P0I_V, (uint16_t)DI_OP_FUSED_ST32BE_2_V, UINT16_MAX, 0, (const void *)pplus_ch_135 },
    { (uint16_t)DI_OP_FUSED_LD32BE_FWIDEN_V, (uint16_t)DI_OP_FUSED_LD32BE_FWIDEN_V, UINT16_MAX, 0, (const void *)pplus_ch_136 },
    { (uint16_t)DI_OP_ADD32_VV_V, (uint16_t)DI_OP_FUSED_SEXT32_SUB64_VI, UINT16_MAX, 0, (const void *)pplus_ch_137 },
    { (uint16_t)DI_OP_CONST64_TO_V, (uint16_t)DI_OP_XOR64_VV_V, UINT16_MAX, 0, (const void *)pplus_ch_138 },
    { (uint16_t)DI_OP_FUSED_GUARD_CMP32_EQ_VI, (uint16_t)DI_OP_CHECK_ADDR32_FAST_P0, UINT16_MAX, 0, (const void *)pplus_ch_139 },
    { (uint16_t)DI_OP_FUSED_ST32BE_4_V, (uint16_t)DI_OP_FUSED_ST32BE_2_V, UINT16_MAX, 0, (const void *)pplus_ch_140 },
    { (uint16_t)DI_OP_ADD32_VI_V, (uint16_t)DI_OP_LD32BE_CHK, UINT16_MAX, 0, (const void *)pplus_ch_141 },
    { (uint16_t)DI_OP_LD32BE_CHK_A, (uint16_t)DI_OP_ADD32_VV_V, UINT16_MAX, 0, (const void *)pplus_ch_142 },
    { (uint16_t)DI_OP_LD32BE_V_V, (uint16_t)DI_OP_LD32BE_CHK_A, UINT16_MAX, 0, (const void *)pplus_ch_143 },
    { (uint16_t)DI_OP_MOV2_VV, (uint16_t)DI_OP_MOV_V_TO_V_JMP, UINT16_MAX, 0, (const void *)pplus_ch_144 },
    { (uint16_t)DI_OP_MOV_V_TO_V, (uint16_t)DI_OP_SUB64_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_145 },
    { (uint16_t)DI_OP_SUB64_VV_V, (uint16_t)DI_OP_CMP32_NE_VV_BR, UINT16_MAX, 0, (const void *)pplus_ch_146 },
    { (uint16_t)DI_OP_ADD32_VI_V, (uint16_t)DI_OP_JMP, UINT16_MAX, 0, (const void *)pplus_ch_147 },
    { (uint16_t)DI_OP_LD64BE_V_V, (uint16_t)DI_OP_CONST32_TO_V, UINT16_MAX, 0, (const void *)pplus_ch_148 },
    { (uint16_t)DI_OP_LD32BE_CHK, (uint16_t)DI_OP_LD32BE_CHK, UINT16_MAX, 0, (const void *)pplus_ch_149 },
    { (uint16_t)DI_OP_FUSED_ST32BE_2_V, (uint16_t)DI_OP_CMP32_EQ_VI_BR, UINT16_MAX, 0, (const void *)pplus_ch_150 },
    { (uint16_t)DI_OP_MOV_V_TO_V, (uint16_t)DI_OP_CONST32_TO_V2, UINT16_MAX, 0, (const void *)pplus_ch_151 },
    { (uint16_t)DI_OP_AND32_AI_V, (uint16_t)DI_OP_MOV3_VV, UINT16_MAX, 0, (const void *)pplus_ch_152 },
    { (uint16_t)DI_OP_ADD32_AI_V, (uint16_t)DI_OP_FUSED_ST32BE_4_V, UINT16_MAX, 0, (const void *)pplus_ch_153 },
    { (uint16_t)DI_OP_LD32BE_CHK, (uint16_t)DI_OP_ADD32_AV_V, UINT16_MAX, 0, (const void *)pplus_ch_154 },
    { (uint16_t)DI_OP_FTOF_64_32_V, (uint16_t)DI_OP_FMUL32_VV_V, UINT16_MAX, 0, (const void *)pplus_ch_155 },
    { (uint16_t)DI_OP_MOV3_VV, (uint16_t)DI_OP_CONST32_TO_V2, UINT16_MAX, 0, (const void *)pplus_ch_156 },
    { (uint16_t)DI_OP_MOV3_VV, (uint16_t)DI_OP_MOV_P0_LINK_RETURN_DIRECT_TBL_LIMIT, UINT16_MAX, 0, (const void *)pplus_ch_157 },
    { (uint16_t)DI_OP_AND32_VI_V, (uint16_t)DI_OP_MOV4_VV, UINT16_MAX, 0, (const void *)pplus_ch_158 },
    { (uint16_t)DI_OP_FUSED_SEXT32_SUB64_VI, (uint16_t)DI_OP_CMP32_EQ_VI_BR, UINT16_MAX, 0, (const void *)pplus_ch_159 },
    { (uint16_t)DI_OP_ST32BE_V_V, (uint16_t)DI_OP_LD32BE_CHK, UINT16_MAX, 0, (const void *)pplus_ch_160 },
    { (uint16_t)DI_OP_CMP64_EQ_VI, (uint16_t)DI_OP_FUSED_SHL32_OR32_V, UINT16_MAX, 0, (const void *)pplus_ch_161 },
    { (uint16_t)DI_OP_FUSED_ST32BE_4_V, (uint16_t)DI_OP_ST32BE_V_V, UINT16_MAX, 0, (const void *)pplus_ch_162 },
    { (uint16_t)DI_OP_AND32_VI_V, (uint16_t)DI_OP_MOV_V_TO_V_LINK_RETURN_DIRECT_TBL_LIMIT, UINT16_MAX, 0, (const void *)pplus_ch_163 },
    { (uint16_t)DI_OP_FUSED_SHL32_OR32_V, (uint16_t)DI_OP_CMP32_EQ_VI, UINT16_MAX, 0, (const void *)pplus_ch_164 },
    { (uint16_t)DI_OP_OR64_VV_V, (uint16_t)DI_OP_FSUB64_VV_V, UINT16_MAX, 0, (const void *)pplus_ch_165 },
    { (uint16_t)DI_OP_CONST32_TO_V, (uint16_t)DI_OP_LD32BE_V_V, UINT16_MAX, 0, (const void *)pplus_ch_166 },
    { (uint16_t)DI_OP_LD32BE_CHK, (uint16_t)DI_OP_JMP, UINT16_MAX, 0, (const void *)pplus_ch_167 },
    { (uint16_t)DI_OP_CONST32_TO_V2, (uint16_t)DI_OP_LINK_CALL_DIRECT_TBL_LIMIT, UINT16_MAX, 0, (const void *)pplus_ch_168 },
    { (uint16_t)DI_OP_ADD32_VI_V, (uint16_t)DI_OP_FUSED_ADD32_VI_CMP_NE_BR, UINT16_MAX, 0, (const void *)pplus_ch_169 },
    { (uint16_t)DI_OP_LD32BE_V_V, (uint16_t)DI_OP_FUSED_CHECK_ADDR32_TABLES2_V, UINT16_MAX, 0, (const void *)pplus_ch_170 },
    { (uint16_t)DI_OP_ST32BE_DIRTY_V_V, (uint16_t)DI_OP_ST32BE_DIRTY_V_V, UINT16_MAX, 0, (const void *)pplus_ch_171 },
    { (uint16_t)DI_OP_CONST32_TO_V2, (uint16_t)DI_OP_CONST32_TO_V2, UINT16_MAX, 0, (const void *)pplus_ch_172 },
    { (uint16_t)DI_OP_AND32_AI_V, (uint16_t)DI_OP_CMP32_NE_AI_BR, UINT16_MAX, 0, (const void *)pplus_ch_173 },
    { (uint16_t)DI_OP_MUL32_VI_V, (uint16_t)DI_OP_ADD32_AV_A, UINT16_MAX, 0, (const void *)pplus_ch_174 },
    { (uint16_t)DI_OP_ADD32_AI_V, (uint16_t)DI_OP_LD32BE_CHK_A, UINT16_MAX, 0, (const void *)pplus_ch_175 },
    { (uint16_t)DI_OP_MOV4_VV, (uint16_t)DI_OP_CONST32_TO_V2, UINT16_MAX, 0, (const void *)pplus_ch_176 },
    { (uint16_t)DI_OP_FCMP32_VV, (uint16_t)DI_OP_CONST32_TO_V, UINT16_MAX, 0, (const void *)pplus_ch_177 },
    { (uint16_t)DI_OP_FSUB32_VV_V, (uint16_t)DI_OP_FTOF_32_64_V, UINT16_MAX, 0, (const void *)pplus_ch_178 },
    { (uint16_t)DI_OP_CONST32_TO_V, (uint16_t)DI_OP_SUB32_VV_V, UINT16_MAX, 0, (const void *)pplus_ch_179 },
    { (uint16_t)DI_OP_LD32BE_CHK, (uint16_t)DI_OP_ADD32_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_180 },
    { (uint16_t)DI_OP_CONST32_TO_V, (uint16_t)DI_OP_FCMP32_VV, UINT16_MAX, 0, (const void *)pplus_ch_181 },
    { (uint16_t)DI_OP_SHL32_VI_V, (uint16_t)DI_OP_ADD32_AI_V, UINT16_MAX, 0, (const void *)pplus_ch_182 },
    { (uint16_t)DI_OP_FUSED_LD32BE_2_V, (uint16_t)DI_OP_LD32BE_V_V, UINT16_MAX, 0, (const void *)pplus_ch_183 },
    { (uint16_t)DI_OP_MOV2_VV, (uint16_t)DI_OP_CONST32_TO_V_LINK_CALL_DIRECT_LIMIT, UINT16_MAX, 0, (const void *)pplus_ch_184 },
    { (uint16_t)DI_OP_LD32BE_CHK_TO_A, (uint16_t)DI_OP_AND32_AI_V, UINT16_MAX, 0, (const void *)pplus_ch_185 },
    { (uint16_t)DI_OP_FUSED_SHL32_ADD32_V, (uint16_t)DI_OP_LD32BE_CHK_A, UINT16_MAX, 0, (const void *)pplus_ch_186 },
    { (uint16_t)DI_OP_CONST32_TO_V2, (uint16_t)DI_OP_LINK_CALL_DIRECT_LIMIT, UINT16_MAX, 0, (const void *)pplus_ch_187 },
    { (uint16_t)DI_OP_LD32BE_V_V, (uint16_t)DI_OP_LD32BE_P0_V, UINT16_MAX, 0, (const void *)pplus_ch_188 },
    { (uint16_t)DI_OP_CONST32_TO_V2, (uint16_t)DI_OP_CONST32_TO_V, UINT16_MAX, 0, (const void *)pplus_ch_189 },
    { (uint16_t)DI_OP_AND32_VV_V, (uint16_t)DI_OP_AND32_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_190 },
    { (uint16_t)DI_OP_LD8U_V_V, (uint16_t)DI_OP_ST8_V_V, UINT16_MAX, 0, (const void *)pplus_ch_191 },
    { (uint16_t)DI_OP_LD8U_V_V, (uint16_t)DI_OP_FUSED_SHRU32_AND32_V, UINT16_MAX, 0, (const void *)pplus_ch_192 },
    { (uint16_t)DI_OP_FTOF_32_64_V, (uint16_t)DI_OP_CONST32_TO_V, UINT16_MAX, 0, (const void *)pplus_ch_193 },
    { (uint16_t)DI_OP_MOV_P0_TO_V, (uint16_t)DI_OP_ST16BE_V_V, UINT16_MAX, 0, (const void *)pplus_ch_194 },
    { (uint16_t)DI_OP_ADD32_VV_V, (uint16_t)DI_OP_CONST32_TO_V, UINT16_MAX, 0, (const void *)pplus_ch_195 },
    { (uint16_t)DI_OP_LD32BE_V_V, (uint16_t)DI_OP_ADD32_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_196 },
    { (uint16_t)DI_OP_MUL32_VI_V, (uint16_t)DI_OP_ADD32_AV_V, UINT16_MAX, 0, (const void *)pplus_ch_197 },
    { (uint16_t)DI_OP_SELECT_V, (uint16_t)DI_OP_FCMP32_VV, UINT16_MAX, 0, (const void *)pplus_ch_198 },
    { (uint16_t)DI_OP_FUSED_CHECK_ADDR32_LD8U, (uint16_t)DI_OP_AND32_AI_V, UINT16_MAX, 0, (const void *)pplus_ch_199 },
    { (uint16_t)DI_OP_FCMP32_VV, (uint16_t)DI_OP_SELECT_A, UINT16_MAX, 0, (const void *)pplus_ch_200 },
    { (uint16_t)DI_OP_FUSED_LD32BE_4_V, (uint16_t)DI_OP_LD32BE_V_V, UINT16_MAX, 0, (const void *)pplus_ch_201 },
    { (uint16_t)DI_OP_FUSED_LD32BE_4_V, (uint16_t)DI_OP_FUSED_LD32BE_4_V, UINT16_MAX, 0, (const void *)pplus_ch_202 },
    { (uint16_t)DI_OP_ST32BE_V_V, (uint16_t)DI_OP_ADD32_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_203 },
    { (uint16_t)DI_OP_FWIDEN_V, (uint16_t)DI_OP_LD32BE_P0_V, UINT16_MAX, 0, (const void *)pplus_ch_204 },
    { (uint16_t)DI_OP_CONST32_TO_V, (uint16_t)DI_OP_CMP32_EQ_VV_BR, UINT16_MAX, 0, (const void *)pplus_ch_205 },
    { (uint16_t)DI_OP_LD8U_CHK, (uint16_t)DI_OP_SEXT8_32_V, UINT16_MAX, 0, (const void *)pplus_ch_206 },
    { (uint16_t)DI_OP_FTOF_32_64_V, (uint16_t)DI_OP_AND32_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_207 },
    { (uint16_t)DI_OP_FMUL32_VV_V, (uint16_t)DI_OP_FADD32_VV_V, UINT16_MAX, 0, (const void *)pplus_ch_208 },
    { (uint16_t)DI_OP_CONST32_TO_V, (uint16_t)DI_OP_ST16BE_CHK, UINT16_MAX, 0, (const void *)pplus_ch_209 },
    { (uint16_t)DI_OP_FUSED_SHRU32_AND32_V, (uint16_t)DI_OP_CMP32_EQ_AI_BR, UINT16_MAX, 0, (const void *)pplus_ch_210 },
    { (uint16_t)DI_OP_FUSED_LD32BE_4_V, (uint16_t)DI_OP_FUSED_LD32BE_2_V, UINT16_MAX, 0, (const void *)pplus_ch_211 },
    { (uint16_t)DI_OP_MOV2_VV, (uint16_t)DI_OP_MUL32_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_212 },
    { (uint16_t)DI_OP_CONST64_TO_V, (uint16_t)DI_OP_OR64_VV_V, UINT16_MAX, 0, (const void *)pplus_ch_213 },
    { (uint16_t)DI_OP_ADD32_VI_V, (uint16_t)DI_OP_SEXT_32_64_V, UINT16_MAX, 0, (const void *)pplus_ch_214 },
    { (uint16_t)DI_OP_MOV_V_TO_V, (uint16_t)DI_OP_CMP32_EQ_VI_BR, UINT16_MAX, 0, (const void *)pplus_ch_215 },
    { (uint16_t)DI_OP_FCMP64_VV, (uint16_t)DI_OP_CONST32_TO_V, UINT16_MAX, 0, (const void *)pplus_ch_216 },
    { (uint16_t)DI_OP_LD32BE_CHK, (uint16_t)DI_OP_AND32_AI_V, UINT16_MAX, 0, (const void *)pplus_ch_217 },
    { (uint16_t)DI_OP_LD32BE_V_V, (uint16_t)DI_OP_CMP32_NE_VI_BR, UINT16_MAX, 0, (const void *)pplus_ch_218 },
    { (uint16_t)DI_OP_FTOF_32_64_V, (uint16_t)DI_OP_LD32BE_V_V, UINT16_MAX, 0, (const void *)pplus_ch_219 },
    { (uint16_t)DI_OP_LD32BE_CHK_A, (uint16_t)DI_OP_FWIDEN_V, UINT16_MAX, 0, (const void *)pplus_ch_220 },
    { (uint16_t)DI_OP_ADD32_VI_V, (uint16_t)DI_OP_MOV_V_TO_V_JMP, UINT16_MAX, 0, (const void *)pplus_ch_221 },
    { (uint16_t)DI_OP_MOV_P0_TO_V, (uint16_t)DI_OP_FUSED_FCUT_ST32BE_V, UINT16_MAX, 0, (const void *)pplus_ch_222 },
    { (uint16_t)DI_OP_LD16BE_U_V_V, (uint16_t)DI_OP_AND32_AI_V, UINT16_MAX, 0, (const void *)pplus_ch_223 },
    { (uint16_t)DI_OP_ADD32_P0I_V, (uint16_t)DI_OP_SEXT_32_64_V, UINT16_MAX, 0, (const void *)pplus_ch_224 },
    { (uint16_t)DI_OP_ADD32_VI_V, (uint16_t)DI_OP_AND32_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_225 },
    { (uint16_t)DI_OP_FUSED_LD32BE_FWIDEN_V, (uint16_t)DI_OP_FCMP64_VV, UINT16_MAX, 0, (const void *)pplus_ch_226 },
    { (uint16_t)DI_OP_MOV_V_TO_V, (uint16_t)DI_OP_AND32_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_227 },
    { (uint16_t)DI_OP_ADD32_VI_V, (uint16_t)DI_OP_MOV_V_TO_V, UINT16_MAX, 0, (const void *)pplus_ch_228 },
    { (uint16_t)DI_OP_ADD32_VI_V, (uint16_t)DI_OP_FUSED_SHL32_ADD32_V, UINT16_MAX, 0, (const void *)pplus_ch_229 },
    { (uint16_t)DI_OP_LD32BE_V_V, (uint16_t)DI_OP_LD32BE_V_V, UINT16_MAX, 0, (const void *)pplus_ch_230 },
    { (uint16_t)DI_OP_LD32BE_V_A, (uint16_t)DI_OP_ST32BE_V_A, UINT16_MAX, 0, (const void *)pplus_ch_231 },
    { (uint16_t)DI_OP_CONST32_TO_V, (uint16_t)DI_OP_ST8_V_V, UINT16_MAX, 0, (const void *)pplus_ch_232 },
    { (uint16_t)DI_OP_ST32BE_V_V, (uint16_t)DI_OP_LD32BE_V_V, UINT16_MAX, 0, (const void *)pplus_ch_233 },
    { (uint16_t)DI_OP_TRUNC_64_32_V, (uint16_t)DI_OP_CMP32_NE_AI_BR, UINT16_MAX, 0, (const void *)pplus_ch_234 },
    { (uint16_t)DI_OP_LD8U_V_V, (uint16_t)DI_OP_SHL32_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_235 },
    { (uint16_t)DI_OP_AND32_VI_V, (uint16_t)DI_OP_FUSED_SEXT32_CMP32_EQ_VI_BR, UINT16_MAX, 0, (const void *)pplus_ch_236 },
    { (uint16_t)DI_OP_MOV_V_TO_V, (uint16_t)DI_OP_CMP32_ULT_VI_BR, UINT16_MAX, 0, (const void *)pplus_ch_237 },
    { (uint16_t)DI_OP_SEXT_32_64_V, (uint16_t)DI_OP_FUSED_ST32BE_2_V, UINT16_MAX, 0, (const void *)pplus_ch_238 },
    { (uint16_t)DI_OP_OR32_VV_V, (uint16_t)DI_OP_SHRU32_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_239 },
    { (uint16_t)DI_OP_CONST32_TO_V, (uint16_t)DI_OP_MOV_V_TO_P0_JMP, UINT16_MAX, 0, (const void *)pplus_ch_240 },
    { (uint16_t)DI_OP_ST8_V_V, (uint16_t)DI_OP_LD8U_V_V, UINT16_MAX, 0, (const void *)pplus_ch_241 },
    { (uint16_t)DI_OP_CONST32_TO_V, (uint16_t)DI_OP_FMA32_V, UINT16_MAX, 0, (const void *)pplus_ch_242 },
    { (uint16_t)DI_OP_ADD32_AV_V, (uint16_t)DI_OP_LD16BE_U_CHK, UINT16_MAX, 0, (const void *)pplus_ch_243 },
    { (uint16_t)DI_OP_FWIDEN_V, (uint16_t)DI_OP_LD32BE_CHK, UINT16_MAX, 0, (const void *)pplus_ch_244 },
    { (uint16_t)DI_OP_FUSED_SHRU32_AND32_V, (uint16_t)DI_OP_SEXT_32_64_V, UINT16_MAX, 0, (const void *)pplus_ch_245 },
    { (uint16_t)DI_OP_SUB32_VV_V, (uint16_t)DI_OP_OR32_VV_V, UINT16_MAX, 0, (const void *)pplus_ch_246 },
    { (uint16_t)DI_OP_FTOF_32_64_V, (uint16_t)DI_OP_FTOF_64_32_V, UINT16_MAX, 0, (const void *)pplus_ch_247 },
    { (uint16_t)DI_OP_SEXT_32_64_V, (uint16_t)DI_OP_JMP, UINT16_MAX, 0, (const void *)pplus_ch_248 },
    { (uint16_t)DI_OP_FUSED_FCUT_ST32BE_2_V, (uint16_t)DI_OP_ADD32_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_249 },
    { (uint16_t)DI_OP_ADD32_P0I_V, (uint16_t)DI_OP_ADD32_P0I_V, UINT16_MAX, 0, (const void *)pplus_ch_250 },
    { (uint16_t)DI_OP_FTOF_64_32_V, (uint16_t)DI_OP_FMA32_V, UINT16_MAX, 0, (const void *)pplus_ch_251 },
    { (uint16_t)DI_OP_FUSED_GUARD_CMP32_EQ_VI, (uint16_t)DI_OP_FUSED_CHECK_ADDR32_LD32BE, UINT16_MAX, 0, (const void *)pplus_ch_252 },
    { (uint16_t)DI_OP_FWIDEN_V, (uint16_t)DI_OP_ADD32_P0I_V, UINT16_MAX, 0, (const void *)pplus_ch_253 },
    { (uint16_t)DI_OP_FSUB32_VV_V, (uint16_t)DI_OP_CONST32_TO_V, UINT16_MAX, 0, (const void *)pplus_ch_254 },
    { (uint16_t)DI_OP_FUSED_CHECK_ADDR32_LD8U, (uint16_t)DI_OP_SEXT8_32_V, UINT16_MAX, 0, (const void *)pplus_ch_255 },
    { (uint16_t)DI_OP_LD32BE_CHK, (uint16_t)DI_OP_CMP32_NE_VV_BR, UINT16_MAX, 0, (const void *)pplus_ch_256 },
    { (uint16_t)DI_OP_FUSED_ST32BE_2_V, (uint16_t)DI_OP_FUSED_LD32BE_2_V, UINT16_MAX, 0, (const void *)pplus_ch_257 },
    { (uint16_t)DI_OP_ADD32_VI_V, (uint16_t)DI_OP_FUSED_ST32BE_4_V, UINT16_MAX, 0, (const void *)pplus_ch_258 },
    { (uint16_t)DI_OP_FUSED_LD32BE_2_V, (uint16_t)DI_OP_FUSED_ST32BE_2_V, UINT16_MAX, 0, (const void *)pplus_ch_259 },
    { (uint16_t)DI_OP_MOV4_VV, (uint16_t)DI_OP_MOV3_VV, UINT16_MAX, 0, (const void *)pplus_ch_260 },
    { (uint16_t)DI_OP_CONST32_TO_V, (uint16_t)DI_OP_CMP32_SLE_VV_BR, UINT16_MAX, 0, (const void *)pplus_ch_261 },
    { (uint16_t)DI_OP_LD32BE_CHK, (uint16_t)DI_OP_CMP32_EQ_AI_BR, UINT16_MAX, 0, (const void *)pplus_ch_262 },
    { (uint16_t)DI_OP_FWIDEN_V, (uint16_t)DI_OP_FMUL32_VV_V, UINT16_MAX, 0, (const void *)pplus_ch_263 },
    { (uint16_t)DI_OP_LD32BE_V_V, (uint16_t)DI_OP_ADD32_AV_V, UINT16_MAX, 0, (const void *)pplus_ch_264 },
    { (uint16_t)DI_OP_ST32BE_V_V, (uint16_t)DI_OP_CMP32_EQ_VI_BR, UINT16_MAX, 0, (const void *)pplus_ch_265 },
    { (uint16_t)DI_OP_ADD32_VI_V, (uint16_t)DI_OP_SUB64_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_266 },
    { (uint16_t)DI_OP_LD32BE_CHK, (uint16_t)DI_OP_AND32_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_267 },
    { (uint16_t)DI_OP_AND32_VI_V, (uint16_t)DI_OP_CMP32_NE_AI_BR, UINT16_MAX, 0, (const void *)pplus_ch_268 },
    { (uint16_t)DI_OP_SHRU64_VI_V, (uint16_t)DI_OP_TRUNC_64_32_V, UINT16_MAX, 0, (const void *)pplus_ch_269 },
    { (uint16_t)DI_OP_LD16BE_U_V_V, (uint16_t)DI_OP_LD16BE_U_V_V, UINT16_MAX, 0, (const void *)pplus_ch_270 },
    { (uint16_t)DI_OP_FUSED_SHRU32_AND32_V, (uint16_t)DI_OP_ADD32_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_271 },
    { (uint16_t)DI_OP_AND32_VV_V, (uint16_t)DI_OP_CMP32_NE_AI_BR, UINT16_MAX, 0, (const void *)pplus_ch_272 },
    { (uint16_t)DI_OP_SEXT_32_64_V, (uint16_t)DI_OP_CMP32_SLE_VI_BR, UINT16_MAX, 0, (const void *)pplus_ch_273 },
    { (uint16_t)DI_OP_CONST32_TO_V2, (uint16_t)DI_OP_MOV_V_TO_P0, UINT16_MAX, 0, (const void *)pplus_ch_274 },
    { (uint16_t)DI_OP_AND32_VI_V, (uint16_t)DI_OP_AND32_VV_V, UINT16_MAX, 0, (const void *)pplus_ch_275 },
    { (uint16_t)DI_OP_FUSED_LD32BE_2_V, (uint16_t)DI_OP_ADD32_VV_V, UINT16_MAX, 0, (const void *)pplus_ch_276 },
    { (uint16_t)DI_OP_LD16BE_U_V_V, (uint16_t)DI_OP_LD32BE_CHK, UINT16_MAX, 0, (const void *)pplus_ch_277 },
    { (uint16_t)DI_OP_FUSED_SHL32_AND32_V, (uint16_t)DI_OP_SHRS32_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_278 },
    { (uint16_t)DI_OP_AND32_AI_V, (uint16_t)DI_OP_ST16BE_DIRTY_V_V, UINT16_MAX, 0, (const void *)pplus_ch_279 },
    { (uint16_t)DI_OP_ST16BE_DIRTY_V_V, (uint16_t)DI_OP_AND32_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_280 },
    { (uint16_t)DI_OP_SELECT_V, (uint16_t)DI_OP_FCMP64_VV, UINT16_MAX, 0, (const void *)pplus_ch_281 },
    { (uint16_t)DI_OP_ST16BE_CHK, (uint16_t)DI_OP_CONST32_TO_V, UINT16_MAX, 0, (const void *)pplus_ch_282 },
    { (uint16_t)DI_OP_FUSED_SHRU32_AND32_V, (uint16_t)DI_OP_FUSED_SEXT32_CMP32_EQ_VI_BR, UINT16_MAX, 0, (const void *)pplus_ch_283 },
    { (uint16_t)DI_OP_ADD32_VV_V, (uint16_t)DI_OP_JMP, UINT16_MAX, 0, (const void *)pplus_ch_284 },
    { (uint16_t)DI_OP_AND32_VI_V, (uint16_t)DI_OP_SEXT_32_64_V, UINT16_MAX, 0, (const void *)pplus_ch_285 },
    { (uint16_t)DI_OP_POLL_UNCOUNTED, (uint16_t)DI_OP_MOV2_VV, UINT16_MAX, 0, (const void *)pplus_ch_286 },
    { (uint16_t)DI_OP_MOV3_VV, (uint16_t)DI_OP_CONST32_TO_V_LINK_CALL_DIRECT_LIMIT, UINT16_MAX, 0, (const void *)pplus_ch_287 },
    { (uint16_t)DI_OP_FUSED_CHECK_ADDR32_LD32BE, (uint16_t)DI_OP_ADD32_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_288 },
    { (uint16_t)DI_OP_ST32BE_V_A, (uint16_t)DI_OP_LD32BE_V_A, UINT16_MAX, 0, (const void *)pplus_ch_289 },
    { (uint16_t)DI_OP_LD16BE_U_V_V, (uint16_t)DI_OP_ST16BE_V_V, UINT16_MAX, 0, (const void *)pplus_ch_290 },
    { (uint16_t)DI_OP_FWIDEN_V, (uint16_t)DI_OP_CMP32_EQ_VI_BR, UINT16_MAX, 0, (const void *)pplus_ch_291 },
    { (uint16_t)DI_OP_ST32BE_V_V, (uint16_t)DI_OP_FUSED_CHECK_ADDR32_LD32BE, UINT16_MAX, 0, (const void *)pplus_ch_292 },
    { (uint16_t)DI_OP_MOV_V_TO_V, (uint16_t)DI_OP_ADD32_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_293 },
    { (uint16_t)DI_OP_FUSED_SEXT32_SUB64_VI, (uint16_t)DI_OP_CONST32_TO_V, UINT16_MAX, 0, (const void *)pplus_ch_294 },
    { (uint16_t)DI_OP_CONST32_TO_V2, (uint16_t)DI_OP_MOV_P0_LINK_CALL_DIRECT_LIMIT, UINT16_MAX, 0, (const void *)pplus_ch_295 },
    { (uint16_t)DI_OP_CONST32_TO_V, (uint16_t)DI_OP_SHL64_VV_V, UINT16_MAX, 0, (const void *)pplus_ch_296 },
    { (uint16_t)DI_OP_FUSED_CHECK_ADDR32_TABLES2_P0, (uint16_t)DI_OP_ST32BE_P0_V, UINT16_MAX, 0, (const void *)pplus_ch_297 },
    { (uint16_t)DI_OP_ADD32_AV_V, (uint16_t)DI_OP_LD8U_CHK, UINT16_MAX, 0, (const void *)pplus_ch_298 },
    { (uint16_t)DI_OP_FTOF_32_64_V, (uint16_t)DI_OP_FCMP64_VV, UINT16_MAX, 0, (const void *)pplus_ch_299 },
    { (uint16_t)DI_OP_MOV4_VV, (uint16_t)DI_OP_CONST32_TO_V_LINK_CALL_DIRECT_LIMIT, UINT16_MAX, 0, (const void *)pplus_ch_300 },
    { (uint16_t)DI_OP_AND32_VV_A, (uint16_t)DI_OP_CMP32_EQ_AI_BR, UINT16_MAX, 0, (const void *)pplus_ch_301 },
    { (uint16_t)DI_OP_ADD32_P0I_V, (uint16_t)DI_OP_FUSED_ST32BE_4_V, UINT16_MAX, 0, (const void *)pplus_ch_302 },
    { (uint16_t)DI_OP_FUSED_ST32BE_2_V, (uint16_t)DI_OP_FUSED_CHECK_ADDR32_LD32BE, UINT16_MAX, 0, (const void *)pplus_ch_303 },
    { (uint16_t)DI_OP_CLZ32_V, (uint16_t)DI_OP_SHRU32_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_304 },
    { (uint16_t)DI_OP_MOV_P0_TO_V, (uint16_t)DI_OP_LD8U_V_V, UINT16_MAX, 0, (const void *)pplus_ch_305 },
    { (uint16_t)DI_OP_LD32BE_CHK_P0, (uint16_t)DI_OP_ADD32_P0I_V, UINT16_MAX, 0, (const void *)pplus_ch_306 },
    { (uint16_t)DI_OP_FTOF_32_64_V, (uint16_t)DI_OP_FMA32_V, UINT16_MAX, 0, (const void *)pplus_ch_307 },
    { (uint16_t)DI_OP_ADD32_P0I_V, (uint16_t)DI_OP_LD64BE_P0_V, UINT16_MAX, 0, (const void *)pplus_ch_308 },
    { (uint16_t)DI_OP_FUSED_CHECK_ADDR32_LD32BE, (uint16_t)DI_OP_AND32_AI_V, UINT16_MAX, 0, (const void *)pplus_ch_309 },
    { (uint16_t)DI_OP_LD8U_CHK, (uint16_t)DI_OP_FUSED_SHRU32_AND32_V, UINT16_MAX, 0, (const void *)pplus_ch_310 },
    { (uint16_t)DI_OP_ADD32_VI_V, (uint16_t)DI_OP_LD32BE_V_V, UINT16_MAX, 0, (const void *)pplus_ch_311 },
    { (uint16_t)DI_OP_FTOF_32_64_V, (uint16_t)DI_OP_FADD32_VV_V, UINT16_MAX, 0, (const void *)pplus_ch_312 },
    { (uint16_t)DI_OP_FCMP32_VV, (uint16_t)DI_OP_FUSED_SHL32_OR32_V, UINT16_MAX, 0, (const void *)pplus_ch_313 },
    { (uint16_t)DI_OP_AND32_VI_V, (uint16_t)DI_OP_CONST32_TO_V_LINK_RETURN_DIRECT_TBL_LIMIT, UINT16_MAX, 0, (const void *)pplus_ch_314 },
    { (uint16_t)DI_OP_ADD32_VI_V, (uint16_t)DI_OP_CMP32_EQ_VI_BR, UINT16_MAX, 0, (const void *)pplus_ch_315 },
    { (uint16_t)DI_OP_LD32BE_CHK, (uint16_t)DI_OP_ADD32_P0I_V, UINT16_MAX, 0, (const void *)pplus_ch_316 },
    { (uint16_t)DI_OP_LD32BE_CHK, (uint16_t)DI_OP_FUSED_SHL32_AND32_V, UINT16_MAX, 0, (const void *)pplus_ch_317 },
    { (uint16_t)DI_OP_AND32_VI_V, (uint16_t)DI_OP_MOV2_VV, UINT16_MAX, 0, (const void *)pplus_ch_318 },
    { (uint16_t)DI_OP_FCMP32_VV, (uint16_t)DI_OP_BR_A, UINT16_MAX, 0, (const void *)pplus_ch_319 },
    { (uint16_t)DI_OP_FTOF_32_64_V, (uint16_t)DI_OP_CONST64_TO_V, UINT16_MAX, 0, (const void *)pplus_ch_320 },
    { (uint16_t)DI_OP_LD32BE_V_V, (uint16_t)DI_OP_LD32BE_CHK, UINT16_MAX, 0, (const void *)pplus_ch_321 },
    { (uint16_t)DI_OP_CHECK_ADDR32_FAST_P0, (uint16_t)DI_OP_ST32BE_DIRTY_P0_V, UINT16_MAX, 0, (const void *)pplus_ch_322 },
    { (uint16_t)DI_OP_LD64BE_V_V, (uint16_t)DI_OP_FMUL64_VV_V, UINT16_MAX, 0, (const void *)pplus_ch_323 },
    { (uint16_t)DI_OP_LD64BE_P0_V, (uint16_t)DI_OP_FUSED_LD32BE_4_V, UINT16_MAX, 0, (const void *)pplus_ch_324 },
    { (uint16_t)DI_OP_FUSED_LD32BE_2_V, (uint16_t)DI_OP_FWIDEN_V, UINT16_MAX, 0, (const void *)pplus_ch_325 },
    { (uint16_t)DI_OP_SUB64_VI_V, (uint16_t)DI_OP_CMP32_ULE_VI_BR, UINT16_MAX, 0, (const void *)pplus_ch_326 },
    { (uint16_t)DI_OP_LD32BE_CHK, (uint16_t)DI_OP_FUSED_SEXT32_CMP32_EQ_VI_BR, UINT16_MAX, 0, (const void *)pplus_ch_327 },
    { (uint16_t)DI_OP_FADD32_VV_V, (uint16_t)DI_OP_ST32BE_V_F, UINT16_MAX, 0, (const void *)pplus_ch_328 },
    { (uint16_t)DI_OP_FWIDEN_V, (uint16_t)DI_OP_AND32_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_329 },
    { (uint16_t)DI_OP_LD32BE_V_V, (uint16_t)DI_OP_FMUL32_VV_V, UINT16_MAX, 0, (const void *)pplus_ch_330 },
    { (uint16_t)DI_OP_FTOF_32_64_V, (uint16_t)DI_OP_FCMP32_VV, UINT16_MAX, 0, (const void *)pplus_ch_331 },
    { (uint16_t)DI_OP_LD32BE_V_V, (uint16_t)DI_OP_CONST32_TO_V, UINT16_MAX, 0, (const void *)pplus_ch_332 },
    { (uint16_t)DI_OP_SHL32_VI_V, (uint16_t)DI_OP_ADD32_AV_A, UINT16_MAX, 0, (const void *)pplus_ch_333 },
    { (uint16_t)DI_OP_ADD32_VV_V, (uint16_t)DI_OP_ADD32_VV_V, UINT16_MAX, 0, (const void *)pplus_ch_334 },
    { (uint16_t)DI_OP_FUSED_CHECK_ADDR32_TABLES2_V, (uint16_t)DI_OP_ST32BE_V_V, UINT16_MAX, 0, (const void *)pplus_ch_335 },
    { (uint16_t)DI_OP_FUSED_CHECK_ADDR32_LD8U, (uint16_t)DI_OP_SUB64_VI_V, UINT16_MAX, 0, (const void *)pplus_ch_336 },
    { (uint16_t)DI_OP_ADD32_VV_V, (uint16_t)DI_OP_LD8U_CHK, UINT16_MAX, 0, (const void *)pplus_ch_337 },
    { (uint16_t)DI_OP_POLL_UNCOUNTED, (uint16_t)DI_OP_MOV2_VV_JMP, UINT16_MAX, 0, (const void *)pplus_ch_338 },
    { (uint16_t)DI_OP_ST32BE_P0_V, (uint16_t)DI_OP_ST32BE_P0_A, UINT16_MAX, 0, (const void *)pplus_ch_339 },
    { (uint16_t)DI_OP_FUSED_CHECK_ADDR32_LD32BE, (uint16_t)DI_OP_CMP32_EQ_AI_BR, UINT16_MAX, 0, (const void *)pplus_ch_340 },
    { (uint16_t)DI_OP_FUSED_CHECK_ADDR32_TABLES2_V, (uint16_t)DI_OP_CONST32_TO_V, UINT16_MAX, 0, (const void *)pplus_ch_341 },
    { (uint16_t)DI_OP_MOV_V_TO_V, (uint16_t)DI_OP_MOV_V_TO_V_LINK_DIRECT_TBL_LIMIT, UINT16_MAX, 0, (const void *)pplus_ch_342 },
    { (uint16_t)DI_OP_ADD32_VI_V, (uint16_t)DI_OP_CONST32_TO_V, UINT16_MAX, 0, (const void *)pplus_ch_343 },
    { (uint16_t)DI_OP_FTOF_64_32_V, (uint16_t)DI_OP_FSUB32_VV_V, UINT16_MAX, 0, (const void *)pplus_ch_344 },
    { (uint16_t)DI_OP_ADD32_P0I_V, (uint16_t)DI_OP_AND32_VI_V, (uint16_t)DI_OP_MOV_V_TO_V, 0, (const void *)pplus_ch3_0 },
    { (uint16_t)DI_OP_AND32_VI_V, (uint16_t)DI_OP_MOV_V_TO_V, (uint16_t)DI_OP_MOV_P0_LINK_RETURN_DIRECT_TBL_LIMIT, 0, (const void *)pplus_ch3_1 },
    { (uint16_t)DI_OP_FUSED_CHECK_ADDR32_TABLES2_P0, (uint16_t)DI_OP_FUSED_ST32BE_P0_P0, (uint16_t)DI_OP_ADD32_P0I_V, 0, (const void *)pplus_ch3_2 },
    { (uint16_t)DI_OP_LD32BE_CHK, (uint16_t)DI_OP_LD32BE_CHK_A, (uint16_t)DI_OP_AND32_AI_V, 0, (const void *)pplus_ch3_3 },
    { (uint16_t)DI_OP_LD32BE_P0_V, (uint16_t)DI_OP_ADD32_P0I_V, (uint16_t)DI_OP_AND32_VI_V, 0, (const void *)pplus_ch3_4 },
    { (uint16_t)DI_OP_FUSED_LD32BE_2_P0, (uint16_t)DI_OP_FWIDEN_V, (uint16_t)DI_OP_LD64BE_P0_V, 0, (const void *)pplus_ch3_5 },
    { (uint16_t)DI_OP_FWIDEN_V, (uint16_t)DI_OP_LD64BE_P0_V, (uint16_t)DI_OP_FUSED_LD32BE_2_P0, 0, (const void *)pplus_ch3_6 },
    { (uint16_t)DI_OP_FUSED_FCUT_ST32BE_2_V, (uint16_t)DI_OP_ST64BE_V_V, (uint16_t)DI_OP_FUSED_FCUT_ST32BE_2_V, 0, (const void *)pplus_ch3_7 },
    { (uint16_t)DI_OP_LD64BE_P0_V, (uint16_t)DI_OP_FUSED_LD32BE_2_P0, (uint16_t)DI_OP_FWIDEN_V, 0, (const void *)pplus_ch3_8 },
    { (uint16_t)DI_OP_FUSED_ST32BE_P0_P0, (uint16_t)DI_OP_ADD32_P0I_V, (uint16_t)DI_OP_ST32BE_V_V, 0, (const void *)pplus_ch3_9 },
    { (uint16_t)DI_OP_CMP32_VV, (uint16_t)DI_OP_CMP32_SLT_VI, (uint16_t)DI_OP_AND32_VV_V, 0, (const void *)pplus_ch3_10 },
    { (uint16_t)DI_OP_SHL32_VI_V, (uint16_t)DI_OP_CMP32_VV, (uint16_t)DI_OP_CMP32_SLT_VI, 0, (const void *)pplus_ch3_11 },
    { (uint16_t)DI_OP_SHRS32_VI_V, (uint16_t)DI_OP_SHL32_VI_V, (uint16_t)DI_OP_CMP32_VV, 0, (const void *)pplus_ch3_12 },
    { (uint16_t)DI_OP_FWIDEN_V, (uint16_t)DI_OP_LD32BE_V_V, (uint16_t)DI_OP_FWIDEN_V, 0, (const void *)pplus_ch3_13 },
    { (uint16_t)DI_OP_ST64BE_V_V, (uint16_t)DI_OP_FUSED_FCUT_ST32BE_2_V, (uint16_t)DI_OP_ST64BE_V_V, 0, (const void *)pplus_ch3_14 },
    { (uint16_t)DI_OP_SEXT_32_64_V, (uint16_t)DI_OP_SEXT_32_64_V, (uint16_t)DI_OP_SUB64_VV_V, 0, (const void *)pplus_ch3_15 },
    { (uint16_t)DI_OP_LD32BE_CHK_A, (uint16_t)DI_OP_AND32_AI_V, (uint16_t)DI_OP_MOV_V_TO_V_LINK_DIRECT_TBL_LIMIT, 0, (const void *)pplus_ch3_16 },
    { (uint16_t)DI_OP_LD32BE_V_V, (uint16_t)DI_OP_FWIDEN_V, (uint16_t)DI_OP_LD32BE_V_V, 0, (const void *)pplus_ch3_17 },
    { (uint16_t)DI_OP_CONST32_TO_V, (uint16_t)DI_OP_SELECT_V, (uint16_t)DI_OP_CONST64_TO_V, 0, (const void *)pplus_ch3_18 },
    { (uint16_t)DI_OP_FUSED_LD32BE_2_P0, (uint16_t)DI_OP_ADD32_P0I_V, (uint16_t)DI_OP_AND32_VI_V, 0, (const void *)pplus_ch3_19 },
    { (uint16_t)DI_OP_LD32BE_CHK_A, (uint16_t)DI_OP_LD32BE_CHK_A, (uint16_t)DI_OP_AND32_AI_V, 0, (const void *)pplus_ch3_20 },
    { (uint16_t)DI_OP_ADD32_VI_V, (uint16_t)DI_OP_SUB32_VI_V, (uint16_t)DI_OP_CMP32_NE_AI_BR, 0, (const void *)pplus_ch3_21 },
    { (uint16_t)DI_OP_FUSED_LD32BE_2_P0, (uint16_t)DI_OP_LD32BE_P0_V, (uint16_t)DI_OP_ADD32_P0I_V, 0, (const void *)pplus_ch3_22 },
    { (uint16_t)DI_OP_CONST64_TO_V, (uint16_t)DI_OP_SELECT_V, (uint16_t)DI_OP_CONST32_TO_V, 0, (const void *)pplus_ch3_23 },
    { (uint16_t)DI_OP_SELECT_V, (uint16_t)DI_OP_CONST64_TO_V, (uint16_t)DI_OP_SELECT_V, 0, (const void *)pplus_ch3_24 },
    { (uint16_t)DI_OP_SELECT_V, (uint16_t)DI_OP_CONST32_TO_V, (uint16_t)DI_OP_SELECT_V, 0, (const void *)pplus_ch3_25 },
    { (uint16_t)DI_OP_CONST64_TO_V, (uint16_t)DI_OP_CONST32_TO_V, (uint16_t)DI_OP_CONST64_TO_V, 0, (const void *)pplus_ch3_26 },
    { (uint16_t)DI_OP_CONST32_TO_V, (uint16_t)DI_OP_CONST64_TO_V, (uint16_t)DI_OP_SELECT_V, 0, (const void *)pplus_ch3_27 },
    { (uint16_t)DI_OP_CONST32_TO_V, (uint16_t)DI_OP_CONST64_TO_V, (uint16_t)DI_OP_CONST32_TO_V, 0, (const void *)pplus_ch3_28 },
    { (uint16_t)DI_OP_FMUL32_VV_V, (uint16_t)DI_OP_FTOF_32_64_V, (uint16_t)DI_OP_FMUL32_VV_V, 0, (const void *)pplus_ch3_29 },
    { (uint16_t)DI_OP_LD32BE_CHK_A, (uint16_t)DI_OP_AND32_AI_V, (uint16_t)DI_OP_MOV2_VV, 0, (const void *)pplus_ch3_30 },
    { (uint16_t)DI_OP_LD32BE_CHK, (uint16_t)DI_OP_SHRS32_VI_V, (uint16_t)DI_OP_SHL32_VI_V, 0, (const void *)pplus_ch3_31 },
    { (uint16_t)DI_OP_LD32BE_CHK, (uint16_t)DI_OP_LD32BE_CHK_A, (uint16_t)DI_OP_LD32BE_CHK_A, 0, (const void *)pplus_ch3_32 },
    { (uint16_t)DI_OP_AND32_AI_V, (uint16_t)DI_OP_MOV2_VV, (uint16_t)DI_OP_CONST32_TO_V, 0, (const void *)pplus_ch3_33 },
    { (uint16_t)DI_OP_CONST32_TO_V, (uint16_t)DI_OP_ST32BE_V_V, (uint16_t)DI_OP_CONST32_TO_V, 0, (const void *)pplus_ch3_34 },
    { (uint16_t)DI_OP_SEXT_32_64_V, (uint16_t)DI_OP_SUB64_VV_V, (uint16_t)DI_OP_CMP32_SLT_VV_BR, 0, (const void *)pplus_ch3_35 },
    { (uint16_t)DI_OP_CONST32_TO_V, (uint16_t)DI_OP_ST8_CHK, (uint16_t)DI_OP_ADD32_VI_V, 0, (const void *)pplus_ch3_36 },
    { (uint16_t)DI_OP_SELECT_V, (uint16_t)DI_OP_FMUL64_VV_V, (uint16_t)DI_OP_FTOF_64_32_V, 0, (const void *)pplus_ch3_37 },
    { (uint16_t)DI_OP_FTOF_32_64_V, (uint16_t)DI_OP_FMUL32_VV_V, (uint16_t)DI_OP_FTOF_32_64_V, 0, (const void *)pplus_ch3_38 },
    { (uint16_t)DI_OP_AND64_VI_V, (uint16_t)DI_OP_AND64_VI_V, (uint16_t)DI_OP_ADD64_VV_V, 0, (const void *)pplus_ch3_39 },
    { (uint16_t)DI_OP_AND64_VI_V, (uint16_t)DI_OP_ADD64_VV_V, (uint16_t)DI_OP_SELECT_V, 0, (const void *)pplus_ch3_40 },
    { (uint16_t)DI_OP_FCMP64_VV, (uint16_t)DI_OP_AND64_VI_V, (uint16_t)DI_OP_AND64_VI_V, 0, (const void *)pplus_ch3_41 },
    { (uint16_t)DI_OP_ADD64_VV_V, (uint16_t)DI_OP_SELECT_V, (uint16_t)DI_OP_FMUL64_VV_V, 0, (const void *)pplus_ch3_42 },
    { (uint16_t)DI_OP_ST64BE_V_V, (uint16_t)DI_OP_AND32_VI_V, (uint16_t)DI_OP_FUSED_GUARD_CMP32_EQ_VI, 0, (const void *)pplus_ch3_43 },
    { (uint16_t)DI_OP_AND32_VI_V, (uint16_t)DI_OP_FUSED_GUARD_CMP32_EQ_VI, (uint16_t)DI_OP_FUSED_FCUT_ST32BE_2_V, 0, (const void *)pplus_ch3_44 },
    { (uint16_t)DI_OP_CONST32_TO_V, (uint16_t)DI_OP_ST32BE_CHK, (uint16_t)DI_OP_CONST32_TO_V, 0, (const void *)pplus_ch3_45 },
    { (uint16_t)DI_OP_CONST32_TO_V, (uint16_t)DI_OP_MOV_V_TO_P0, (uint16_t)DI_OP_LINK_CALL_DIRECT_TBL_LIMIT, 0, (const void *)pplus_ch3_46 },
    { (uint16_t)DI_OP_ADD32_P0I_V, (uint16_t)DI_OP_ST32BE_V_V, (uint16_t)DI_OP_ST64BE_V_V, 0, (const void *)pplus_ch3_47 },
    { (uint16_t)DI_OP_LD32BE_CHK_A, (uint16_t)DI_OP_AND32_AI_V, (uint16_t)DI_OP_MOV4_VV, 0, (const void *)pplus_ch3_48 },
    { (uint16_t)DI_OP_SHRU64_VI_V, (uint16_t)DI_OP_AND64_VI_V, (uint16_t)DI_OP_CMP64_EQ_VI, 0, (const void *)pplus_ch3_49 },
};

const dragoon_interp_chain *dragoon_pplus_chains(size_t *out_count) {
    if (out_count) *out_count = sizeof(kPplusChains) / sizeof(kPplusChains[0]);
    return kPplusChains;
}
