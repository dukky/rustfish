#![allow(dead_code)]
//! Search-tree counters by node depth, compiled only with `--features diag`.
//! Normal builds expand `diag!` to nothing, so bench and speed are unchanged.
//! UCI: `diag` prints the table (since the last `diag`) and resets it.
//! Counts are global and unsynchronised: use with Threads=1.

pub(crate) const NODE: usize = 0;
pub(crate) const TT_HIT: usize = 1;
pub(crate) const TT_CUT: usize = 2;
pub(crate) const FAIL_HIGH: usize = 3;
pub(crate) const FH_FIRST: usize = 4;
pub(crate) const LMR: usize = 5;
pub(crate) const LMR_SUM: usize = 6;
pub(crate) const LMR_RE: usize = 7;
pub(crate) const LMR_RE_HOLD: usize = 8;
pub(crate) const PVS_RE: usize = 9;
pub(crate) const SE_TRY: usize = 10;
pub(crate) const SE_EXT: usize = 11;
pub(crate) const SE_NEG: usize = 12;
pub(crate) const MCUT: usize = 13;
pub(crate) const NMP_TRY: usize = 14;
pub(crate) const NMP_CUT: usize = 15;
pub(crate) const PC_CUT: usize = 16;
pub(crate) const RFP_CUT: usize = 17;
pub(crate) const MOVES: usize = 18;
pub(crate) const ALL_NODE: usize = 19;
pub(crate) const CUT_IDX_SUM: usize = 20;
pub(crate) const FH_REDUCED: usize = 21;
pub(crate) const IIR: usize = 22;
pub(crate) const LATE_CAP: usize = 23;
pub(crate) const LATE_CAP_FH: usize = 24;
pub(crate) const FH_TTMOVE: usize = 25;
pub(crate) const TT_MOVE: usize = 26;
pub(crate) const K: usize = 27;
const NAMES: [&str; K] = [
    "node", "tthit", "ttcut", "fh", "fh1st", "lmr", "lmrsum", "lmrre", "lmrhold", "pvsre", "setry", "seext",
    "seneg", "mcut", "nmptry", "nmpcut", "pccut", "rfpcut", "moves", "allnode", "cutidx", "fhred", "iir",
    "latecap", "latecapfh", "fhtt", "ttmove",
];
const D: usize = 32;

#[cfg(feature = "diag")]
static mut C: [[u64; D]; K] = [[0; D]; K];

#[cfg(feature = "diag")]
#[inline(always)]
pub(crate) fn bump(k: usize, depth: i32, by: u64) {
    let d = depth.clamp(0, D as i32 - 1) as usize;
    unsafe { (*std::ptr::addr_of_mut!(C))[k][d] += by };
}

#[macro_export]
macro_rules! diag {
    ($k:ident, $d:expr) => {
        $crate::diag!($k, $d, 1)
    };
    ($k:ident, $d:expr, $by:expr) => {
        #[cfg(feature = "diag")]
        {
            crate::diag::bump(crate::diag::$k, $d as i32, $by as u64);
        }
    };
}

/// Print the counter table (rows by depth, then a total row) and reset it.
pub(crate) fn dump() {
    #[cfg(feature = "diag")]
    unsafe {
        let c = &mut *std::ptr::addr_of_mut!(C);
        println!("diag depth {}", NAMES.join(" "));
        let mut tot = [0u64; K];
        for d in 0..D {
            if c[NODE][d] == 0 {
                continue;
            }
            let row: Vec<String> = (0..K).map(|k| c[k][d].to_string()).collect();
            for k in 0..K {
                tot[k] += c[k][d];
            }
            println!("diag {} {}", d, row.join(" "));
        }
        let row: Vec<String> = tot.iter().map(|v| v.to_string()).collect();
        println!("diag all {}", row.join(" "));
        *c = [[0; D]; K];
    }
    #[cfg(not(feature = "diag"))]
    {
        let _ = NAMES;
        println!("info string diag: build with --features diag");
    }
}
