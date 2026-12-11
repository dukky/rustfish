//! Search constants that SPSA can tune (`cargo build --features tune`).
//!
//! Every entry is a function. In a normal build it returns the constant and
//! inlines away, so play is unchanged and bench-identical. With the `tune`
//! feature each one reads a relaxed atomic that `setoption name <Uci> value <v>`
//! sets, and the `uci` command lists them as spin options, so
//! `.github/workflows/spsa.yml` can tune them like the regular options.
//!
//! LMR adjustments are in 1/1024 ply (LMR_ONE = one ply): SPSA can move them by
//! fractions of a ply, and the reduction is rounded once at the end.

/// One ply in the fractional LMR units.
pub(crate) const LMR_ONE: i32 = 1024;

macro_rules! tunables {
    ($($name:ident, $uci:literal, $default:expr, $min:expr, $max:expr;)*) => {
        #[cfg(not(feature = "tune"))]
        mod imp {
            $(
                #[inline(always)]
                pub(crate) fn $name() -> i32 {
                    $default
                }
            )*
            pub(crate) fn set(_name: &str, _value: i32) -> bool {
                false
            }
            pub(crate) fn print_uci_options() {}
        }

        #[cfg(feature = "tune")]
        mod imp {
            #[allow(non_upper_case_globals)]
            mod cell {
                use std::sync::atomic::AtomicI32;
                $(pub(crate) static $name: AtomicI32 = AtomicI32::new($default);)*
            }
            $(
                #[inline(always)]
                pub(crate) fn $name() -> i32 {
                    cell::$name.load(std::sync::atomic::Ordering::Relaxed)
                }
            )*
            /// `name` is the UCI name in lower case; returns whether it was ours.
            pub(crate) fn set(name: &str, value: i32) -> bool {
                $(
                    if name == $uci.to_ascii_lowercase() {
                        cell::$name.store(value.clamp($min, $max), std::sync::atomic::Ordering::Relaxed);
                        return true;
                    }
                )*
                false
            }
            pub(crate) fn print_uci_options() {
                $(println!("option name {} type spin default {} min {} max {}", $uci, $default, $min, $max);)*
            }
        }

        pub(crate) use imp::*;

        #[cfg(test)]
        pub(crate) const ALL: &[(&str, i32, i32, i32)] = &[$(($uci, $default, $min, $max),)*];
    };
}

tunables! {
    // Singular extensions: minimum depth; margin below the TT score in 1/16 cp per ply.
    se_min_depth, "SeMinDepth", 7, 4, 14;
    se_margin_per_depth_16, "SeMarginPerDepth16", 32, 8, 96;
    // Singular extensions, measured one at a time (docs/provenance-review.md, item 3d): how many
    // plies shallower than the node the TT entry may be; the verification search depth is
    // (depth - SeVerifyDepthOffset) / 2; the multi-cut return moves from the singular beta
    // towards beta by SeMultiCutBlend16 / 16.
    se_tt_depth_slack, "SeTtDepthSlack", 3, 0, 8;
    se_verify_depth_offset, "SeVerifyDepthOffset", 2, -2, 6;
    se_multicut_blend_16, "SeMultiCutBlend16", 0, 0, 16;
    // ProbCut margin over beta.
    probcut_margin, "ProbcutMargin", 223, 80, 400;
    // SEE pruning: quiets below -margin * depth^2, captures below -margin * depth.
    see_quiet_margin, "SeeQuietMargin", 19, 5, 60;
    see_capture_margin, "SeeCaptureMargin", 96, 30, 250;
    // Reverse futility: growth per ply past depth 3.
    rfp_deep_step, "RfpDeepStep", 91, 40, 200;
    // Root aspiration half-window (widened by 2x this per fail).
    aspiration_window, "AspirationWindow", 30, 10, 100;
    // History bonus = min(mul * depth, max).
    history_bonus_mul, "HistoryBonusMul", 160, 64, 400;
    history_bonus_max, "HistoryBonusMax", 1132, 512, 4096;
    // LMR: table = round(ln d * ln m * 1000 / div + base / 1000), in plies.
    lmr_table_div, "LmrTableDiv", 1925, 1200, 3500;
    lmr_table_base, "LmrTableBase", 448, 0, 1000;
    // LMR adjustments, 1/1024 ply each.
    lmr_extra_1024, "LmrExtra1024", 1114, 0, 2048;
    lmr_check_1024, "LmrCheck1024", 979, 0, 2048;
    lmr_priority_1024, "LmrPriority1024", 1246, 0, 2048;
    lmr_child_eval_1024, "LmrChildEval1024", 1088, 0, 2048;
    lmr_child_eval_margin, "LmrChildEvalMargin", 13, 0, 100;
    // Rounding of the summed fractional reduction (512 = to nearest).
    lmr_round_1024, "LmrRound1024", 512, 0, 1023;
    // Razoring margins (depth 1 / 2), split from the move-futility margin they used to share:
    // razoring errs 1.6-2.2% of the time, move futility < 0.2% (search agent, 4 Dec).
    razor_margin_d1, "RazorMarginD1", 117, 0, 500;
    razor_margin_d2, "RazorMarginD2", 226, 0, 700;
    // Null move needs static eval >= beta + this.
    nmp_eval_margin, "NmpEvalMargin", 7, 0, 150;
    // Extra LMR when the static eval is not improving, 1/1024 ply (adds to LmrNotImproving).
    lmr_not_improving_1024, "LmrNotImproving1024", 192, 0, 2048;

    // ---- Search-coupling programme step 1 (plan.md, 7 Dec): the remaining
    // hard-coded search literals, defaults = the old constants (bench-identical).
    // Pruning depth limits and offsets.
    // Move futility: value = static eval + FutilityBase + FutilityMarginD1 * depth / 2, up to this depth.
    futility_base, "FutilityBase", 0, -100, 200;
    futility_max_depth, "FutilityMaxDepth", 8, 3, 12;
    // Quiet / capture SEE prunes apply up to these depths.
    see_quiet_max_depth, "SeeQuietMaxDepth", 8, 3, 12;
    see_capture_max_depth, "SeeCaptureMaxDepth", 6, 2, 10;
    probcut_min_depth, "ProbcutMinDepth", 5, 3, 9;
    // IIR from this depth (>= 4: futility/RFP/razoring decide on the true depth).
    iir_min_depth, "IirMinDepth", 4, 4, 10;
    // Aspiration: each fail widens the failing side by AspirationWindow * AspirationWidenMul,
    // and that step grows by AspirationWidenGrowthPct % per fail (0 = linear, the old rule).
    aspiration_widen_mul, "AspirationWidenMul", 2, 1, 8;
    aspiration_widen_growth_pct, "AspirationWidenGrowthPct", 0, 0, 200;
    // Time management: a score drop of more than ScoreDropMargin cp vs the last
    // iteration scales the soft target by ScoreDropExtendPct / 100.
    score_drop_margin, "ScoreDropMargin", 40, 10, 150;
    score_drop_extend_pct, "ScoreDropExtendPct", 125, 100, 250;
    // Correction history (search.rs CorrectionHistory): entry bound, bonus = residual * depth / div,
    // weights out of 1024 per table.
    corr_limit, "CorrLimit", 1029, 256, 4096;
    corr_bonus_depth_div, "CorrBonusDepthDiv", 6, 2, 32;
    corr_weight_pawn, "CorrWeightPawn", 57, 0, 256;
    corr_weight_nonpawn, "CorrWeightNonPawn", 48, 0, 256;
    corr_weight_minor, "CorrWeightMinor", 47, 0, 256;
    corr_weight_cont, "CorrWeightCont", 39, 0, 256;
    // Capture history: ordering divisor (vs 16 * SEE) and the capture SEE prune's shift divisor.
    capture_history_div, "CaptureHistoryDiv", 8, 2, 32;
    capture_history_see_div, "CaptureHistorySeeDiv", 64, 16, 256;
    // History updates, in % of history_bonus(depth): malus on the other tried quiets
    // (main + continuation), the continuation-history share of both, and capture bonus/malus.
    history_malus_pct, "HistoryMalusPct", 100, 25, 300;
    cont_history_pct, "ContHistoryPct", 100, 25, 300;
    capture_history_bonus_pct, "CaptureHistoryBonusPct", 100, 25, 300;
    capture_history_malus_pct, "CaptureHistoryMalusPct", 100, 25, 300;

    // ---- History coupling (search-coupling programme step 1, second half): the quiet
    // prunes and LMR read h = main + continuation quiet history (each within +-16384).
    // Coefficients per 16384 history units (one table's bound). Prune terms: 0 = off (the
    // default, neutral); positive = good history prunes less, bad history more.
    // Quiet SEE threshold and futility value: + h * Mul / 16384 cp; LMP limit: + h * Mul16 / 16
    // / 16384 moves.
    see_quiet_hist_mul, "SeeQuietHistMul", 0, -64, 256;
    futility_hist_mul, "FutilityHistMul", 0, -64, 256;
    lmp_hist_mul_16, "LmpHistMul16", 0, -64, 128;
    // LMR for non-killer quiets: r -= LmrHistOffset1024 + h * LmrHistMul1024 / 16384 (1/1024
    // ply), replacing the old LmrPriority1024 step for positive-history quiets; defaults fitted
    // to match that step on average (see search.rs). LmrHistContinuous = 0 restores the old step.
    lmr_hist_continuous, "LmrHistContinuous", 1, 0, 1;
    lmr_hist_mul_1024, "LmrHistMul1024", 1080, -512, 3072;
    lmr_hist_offset_1024, "LmrHistOffset1024", 321, -1024, 2048;
    // ---- Research (eval-uncertainty, branch research/eval-uncertainty): scale the RFP,
    // futility and ProbCut margins by the predicted static-eval error u (a readout of the
    // net's L1): margin * (1 + K/1024 * (u - mean) / mean). 0 = off (default). UncDummy = 1
    // replaces u by a hash of the position with the same mean and spread (control arm).
    unc_rfp_k, "UncRfpK", 0, -2048, 4096;
    unc_fut_k, "UncFutK", 0, -2048, 4096;
    unc_pc_k, "UncPcK", 0, -2048, 4096;
    unc_dummy, "UncDummy", 0, 0, 1;
}

#[cfg(test)]
mod tests {
    #[test]
    fn defaults_inside_ranges() {
        for &(name, d, lo, hi) in super::ALL {
            assert!(lo <= d && d <= hi, "{name}");
        }
    }
}
