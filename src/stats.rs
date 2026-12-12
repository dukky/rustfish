//! Eval-work counters for the `evalstats` feature (research builds only).
//! Without the feature every `stat!` compiles to nothing.

#[cfg(feature = "evalstats")]
pub(crate) mod imp {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicU64, Ordering};

    pub(crate) const NAMES: &[&str] = &[
        // main search, per node type (0 pv, 1 cut, 2 all)
        "ms_enter_pv", "ms_enter_cut", "ms_enter_all",
        "ms_ttcut_pv", "ms_ttcut_cut", "ms_ttcut_all",
        "ms_check_pv", "ms_check_cut", "ms_check_all",
        "ms_evtt_pv", "ms_evtt_cut", "ms_evtt_all",
        "ms_evcache_pv", "ms_evcache_cut", "ms_evcache_all",
        "ms_evnnue_pv", "ms_evnnue_cut", "ms_evnnue_all",
        "ms_razor_pv", "ms_razor_cut", "ms_razor_all",
        "ms_rfp_pv", "ms_rfp_cut", "ms_rfp_all",
        "ms_nmpcut_pv", "ms_nmpcut_cut", "ms_nmpcut_all",
        "ms_loop_pv", "ms_loop_cut", "ms_loop_all",
        // qsearch
        "qs_nodes", "qs_early", "qs_ttcut", "qs_check",
        "qs_evtt", "qs_evcache", "qs_evnnue", "qs_standpat_cut", "qs_nomoves_searched",
        "qs_nomoves_searched_ttstatic",
        // lmr child eval
        "lmr_calls", "lmr_hit", "lmr_nnue", "lmr_reused", "lmr_wasted",
        // nnue
        "nn_push", "nn_apply", "nn_refresh_persp", "nn_eval", "nn_eval_chain1", "nn_eval_chain2", "nn_eval_chain3p",
        "nn_eval_chain0",
        // eval cache totals
        "ec_calls", "ec_hit", "ec_store_fail",
        // TT static eval absent while entry exists
        "tt_entry_noeval",
        // misses whose key was NNUE-evaluated before (since the last reset)
        "ec_reeval", "ec_miss_evict", "ec_miss_empty", "ec_reeval_piece",
    ];
    pub(crate) static C: [AtomicU64; 64] = [const { AtomicU64::new(0) }; 64];

    pub(crate) fn idx(name: &str) -> usize {
        NAMES.iter().position(|n| *n == name).unwrap_or_else(|| panic!("stat {name}"))
    }

    thread_local! {
        pub(crate) static LMR_KEY: Cell<u64> = const { Cell::new(0) };
    }

    pub(crate) static SEEN: std::sync::Mutex<Option<std::collections::HashSet<u64>>> = std::sync::Mutex::new(None);
    pub(crate) static SEENP: std::sync::Mutex<Option<std::collections::HashSet<u64>>> = std::sync::Mutex::new(None);
    pub(crate) fn seenp_insert(key: u64) -> bool {
        SEENP.lock().unwrap().get_or_insert_with(Default::default).insert(key)
    }
    pub(crate) fn seen_insert(key: u64) -> bool {
        SEEN.lock().unwrap().get_or_insert_with(Default::default).insert(key)
    }

    pub(crate) fn add(i: usize, v: u64) {
        C[i].fetch_add(v, Ordering::Relaxed);
    }

    pub(crate) fn dump() {
        for (i, n) in NAMES.iter().enumerate() {
            println!("stat {n} {}", C[i].load(Ordering::Relaxed));
        }
    }
    pub(crate) fn reset() {
        *SEEN.lock().unwrap() = None;
        *SEENP.lock().unwrap() = None;
        for c in C.iter() {
            c.store(0, Ordering::Relaxed);
        }
    }
}

#[macro_export]
macro_rules! stat {
    ($name:expr) => {
        $crate::stat!($name, 1)
    };
    ($name:expr, $v:expr) => {{
        #[cfg(feature = "evalstats")]
        {
            thread_local! { static I: usize = $crate::stats::imp::idx($name); }
            I.with(|i| $crate::stats::imp::add(*i, $v as u64));
        }
    }};
}

/// Per node type counter: `nt` 0 = PV, 1 = cut, 2 = all.
#[macro_export]
macro_rules! stat3 {
    ($p:literal, $nt:expr) => {{
        #[cfg(feature = "evalstats")]
        match $nt {
            0 => $crate::stat!(concat!($p, "_pv")),
            1 => $crate::stat!(concat!($p, "_cut")),
            _ => $crate::stat!(concat!($p, "_all")),
        }
    }};
}
