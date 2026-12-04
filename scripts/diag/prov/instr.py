#!/usr/bin/env python3
"""Add diagnostic counters (history behaviour) to src/search.rs + src/uci.rs.

Usage: instr.py <repo dir>. Text-anchored so it applies to main-era and
clean-room-history variants alike. Counters dump to $RF_DIAG (cumulative) after
every search when that env var is set.
"""
import sys, pathlib

root = pathlib.Path(sys.argv[1])
full = (root / "src/search.rs").read_text()
_a = full.index("fn negamax_body(")
_b = full.index("\nfn ", _a + 10)
pre, s, post = full[:_a], full[_a:_b], full[_b:]

def sub(old, new, count=1):
    global s
    n = s.count(old)
    if n != count:
        sys.exit(f"anchor found {n}x (want {count}): {old[:80]!r}")
    s = s.replace(old, new)

MOD = r'''
pub(crate) mod diagprov {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    // depth buckets: 1,2,3,4-5,6-8,9+ ; history buckets (9)
    pub const DB: usize = 6;
    pub const HB: usize = 9;
    const EDGES: [i32; 8] = [-8000, -2000, -500, 0, 1, 500, 2000, 8000];
    fn db(d: i32) -> usize { match d { ..=1 => 0, 2 => 1, 3 => 2, 4..=5 => 3, 6..=8 => 4, _ => 5 } }
    fn hb(h: i32) -> usize { EDGES.iter().filter(|&&e| h >= e).count() }
    macro_rules! arr { ($n:expr) => { [const { AtomicU64::new(0) }; $n] } }
    // per (db, hb): searched quiets (idx>0), cuts, reduced, sum r, researched
    pub static Q_N: [AtomicU64; DB * HB] = arr!(DB * HB);
    pub static Q_CUT: [AtomicU64; DB * HB] = arr!(DB * HB);
    pub static Q_RED: [AtomicU64; DB * HB] = arr!(DB * HB);
    pub static Q_RSUM: [AtomicU64; DB * HB] = arr!(DB * HB);
    pub static Q_RS: [AtomicU64; DB * HB] = arr!(DB * HB);
    // sign pairs (h>0, ch>0): idx 0..4, per db
    pub static SP_N: [AtomicU64; DB * 4] = arr!(DB * 4);
    pub static SP_CUT: [AtomicU64; DB * 4] = arr!(DB * 4);
    // priority: n, cut, reduced, rsum, researched
    pub static PR: [AtomicU64; DB * 2 * 5] = arr!(DB * 2 * 5);
    // nodes with a first searched move; fail-high nodes; fh at idx 0; sum idx of cut; quiet cut at idx>0 ; idx>0 cut by any
    pub static ND: [AtomicU64; DB * 6] = arr!(DB * 6);
    // continuation-history buckets for searched quiets idx>0
    pub static C_N: [AtomicU64; DB * HB] = arr!(DB * HB);
    pub static C_CUT: [AtomicU64; DB * HB] = arr!(DB * HB);

    #[allow(clippy::too_many_arguments)]
    pub fn rec_move(depth: i32, quiet: bool, h: i32, ch: i32, pri: bool, r: i32, rs: bool, idx: usize, cut: bool) {
        let d = db(depth);
        if idx == 0 { ND[d * 6].fetch_add(1, Relaxed); }
        if cut {
            ND[d * 6 + 1].fetch_add(1, Relaxed);
            if idx == 0 { ND[d * 6 + 2].fetch_add(1, Relaxed); }
            ND[d * 6 + 3].fetch_add(idx as u64, Relaxed);
            if quiet && idx > 0 { ND[d * 6 + 4].fetch_add(1, Relaxed); }
        }
        if !quiet || idx == 0 { return; }
        let i = d * HB + hb(h);
        Q_N[i].fetch_add(1, Relaxed);
        if cut { Q_CUT[i].fetch_add(1, Relaxed); }
        if r > 0 { Q_RED[i].fetch_add(1, Relaxed); Q_RSUM[i].fetch_add(r as u64, Relaxed); }
        if rs { Q_RS[i].fetch_add(1, Relaxed); }
        let c = d * HB + hb(ch);
        C_N[c].fetch_add(1, Relaxed);
        if cut { C_CUT[c].fetch_add(1, Relaxed); }
        let sp = d * 4 + (h > 0) as usize * 2 + (ch > 0) as usize;
        SP_N[sp].fetch_add(1, Relaxed);
        if cut { SP_CUT[sp].fetch_add(1, Relaxed); }
        let p = (d * 2 + pri as usize) * 5;
        PR[p].fetch_add(1, Relaxed);
        if cut { PR[p + 1].fetch_add(1, Relaxed); }
        if r > 0 { PR[p + 2].fetch_add(1, Relaxed); PR[p + 3].fetch_add(r as u64, Relaxed); }
        if rs { PR[p + 4].fetch_add(1, Relaxed); }
    }

    pub fn dump() {
        let Ok(path) = std::env::var("RF_DIAG") else { return };
        let j = |a: &[AtomicU64]| a.iter().map(|x| x.load(Relaxed).to_string()).collect::<Vec<_>>().join(",");
        let out = format!(
            "{{\"q_n\":[{}],\"q_cut\":[{}],\"q_red\":[{}],\"q_rsum\":[{}],\"q_rs\":[{}],\"sp_n\":[{}],\"sp_cut\":[{}],\"pr\":[{}],\"nd\":[{}],\"c_n\":[{}],\"c_cut\":[{}]}}\n",
            j(&Q_N), j(&Q_CUT), j(&Q_RED), j(&Q_RSUM), j(&Q_RS), j(&SP_N), j(&SP_CUT), j(&PR), j(&ND), j(&C_N), j(&C_CUT)
        );
        let _ = std::fs::write(path, out);
    }
}
'''

sub("        let mut score;\n        if idx == 0 {",
    "        let mut diag_r: i32 = -1;\n        let mut diag_rs = false;\n        let mut score;\n        if idx == 0 {")
sub("            let reduced = reduction > 0;\n",
    "            let reduced = reduction > 0;\n            diag_r = reduction as i32;\n")
sub("            if reduced && score > alpha {\n",
    "            if reduced && score > alpha {\n                diag_rs = true;\n")
sub("""        rep_stack.pop();
        board.undo_move(mv, undo);

        if search.stop {
            return 0;
        }
""", """        rep_stack.pop();
        board.undo_move(mv, undo);

        if search.stop {
            return 0;
        }
        if excluded.is_none() {
            crate::search::diagprov::rec_move(depth, quiet, quiet_history, quiet_continuation, priority_quiet, diag_r, diag_rs, idx, score >= beta);
        }
""")
(root / "src/search.rs").write_text(pre + s + post + MOD)

m = (root / "src/main.rs").read_text()
a = 'println!("bestmove {}", best.unwrap_or_else(|| "0000".to_string()));'
assert m.count(a) == 1, "bestmove anchor"
m = m.replace(a, a + "\n            crate::search::diagprov::dump();")
(root / "src/main.rs").write_text(m)
