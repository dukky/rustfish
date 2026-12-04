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
    se_verify_depth_offset, "SeVerifyDepthOffset", 1, -2, 6;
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
    lmr_table_div, "LmrTableDiv", 1882, 1200, 3500;
    lmr_table_base, "LmrTableBase", 500, 0, 1000;
    // LMR adjustments, 1/1024 ply each.
    lmr_extra_1024, "LmrExtra1024", 1143, 0, 2048;
    lmr_check_1024, "LmrCheck1024", 963, 0, 2048;
    lmr_priority_1024, "LmrPriority1024", 1205, 0, 2048;
    lmr_child_eval_1024, "LmrChildEval1024", 1056, 0, 2048;
    lmr_child_eval_margin, "LmrChildEvalMargin", 13, 0, 100;
    // Rounding of the summed fractional reduction (512 = to nearest).
    lmr_round_1024, "LmrRound1024", 512, 0, 1023;
    // TT replacement: depth discount per search of age when picking a victim, and how
    // much deeper (plies) a same-key entry from this search must be to survive a store.
    // Chosen by our own grid (4 Dec: 300 positions, depths 8-16, hash 1 and 4 MB): age 4 /
    // margin 8 searched ~3% fewer nodes than 8 / 4, and margin 0 cost ~10%.
    tt_age_weight, "TtAgeWeight", 4, 0, 32;
    tt_same_key_margin, "TtSameKeyMargin", 8, 0, 12;
    // Razoring margins (depth 1 / 2), split from the move-futility margin they used to share:
    // razoring errs 1.6-2.2% of the time, move futility < 0.2% (search agent, 4 Dec).
    razor_margin_d1, "RazorMarginD1", 117, 0, 500;
    razor_margin_d2, "RazorMarginD2", 226, 0, 700;
    // Null move needs static eval >= beta + this.
    nmp_eval_margin, "NmpEvalMargin", 7, 0, 150;
    // Extra LMR when the static eval is not improving, 1/1024 ply (adds to LmrNotImproving).
    lmr_not_improving_1024, "LmrNotImproving1024", 295, 0, 2048;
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
