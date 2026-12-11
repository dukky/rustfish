//! Node-map instrumentation: `cargo build --release --features nodemap`.
//!
//! Counts where one search's nodes go (by depth, ply, node type, move index,
//! LMR reduction, re-searches, pruning rules, TT) and prints the totals as
//! `info string nodemap {json}` after each `go`. Research builds only: the
//! counters are process globals and assume Threads = 1. The default build
//! compiles none of this (its bench is unchanged).
#![allow(static_mut_refs)]

pub const D: usize = 40; // remaining-depth buckets (clamped; 0 = dropped to qsearch)
pub const P: usize = 64; // ply buckets
pub const I: usize = 48; // move-index buckets (searched-move index, clamped)
pub const R: usize = 12; // LMR reduction buckets

// Node types: expected (from the caller) and observed (from the result).
pub const PV: usize = 0;
pub const CUT: usize = 1;
pub const ALL: usize = 2;

// How a main-search node ended.
pub const X_DRAW: usize = 0; // repetition / 50-move / material / ply cap / mate-distance
pub const X_QS: usize = 1; // depth <= 0: handed to qsearch
pub const X_TT: usize = 2;
pub const X_RAZOR: usize = 3;
pub const X_RFP: usize = 4;
pub const X_NMP: usize = 5;
pub const X_PROBCUT: usize = 6;
pub const X_MULTICUT: usize = 7;
pub const X_NOMOVES: usize = 8;
pub const X_LOOP_CUT: usize = 9;
pub const X_LOOP_END: usize = 10; // move loop ran to the end (fail low or exact)
pub const X_OTHER: usize = 11; // stop, syzygy, excluded-only
pub const NX: usize = 12;
const X_NAMES: [&str; NX] = [
    "draw", "qs", "tt", "razor", "rfp", "nmp", "probcut", "multicut", "nomoves", "loop_cut", "loop_end", "other",
];

// Rules: eligible (all conditions but the final test) vs fired, by depth and expected type.
pub const R_RAZOR: usize = 0;
pub const R_RFP: usize = 1;
pub const R_NMP: usize = 2;
pub const R_PROBCUT: usize = 3;
pub const R_SE: usize = 4; // fired = extension
pub const R_LMP: usize = 5;
pub const R_FUT: usize = 6;
pub const R_SEEQ: usize = 7;
pub const R_SEEC: usize = 8;
pub const NR: usize = 9;
const R_NAMES: [&str; NR] = ["razor", "rfp", "nmp", "probcut", "se", "lmp", "fut", "seeq", "seec"];

// Sub-search costs (count, nodes).
pub const C_NMP: usize = 0;
pub const C_PROBCUT: usize = 1;
pub const C_SE: usize = 2;
pub const C_FIRST: usize = 3; // first (possibly reduced) search of a move
pub const C_LMR_RE: usize = 4; // full-depth zero-window re-search after a reduced fail high
pub const C_PVS_RE: usize = 5; // full-window re-search
pub const C_ASP_RE: usize = 6; // aspiration re-search of a whole root iteration
pub const C_ROOT_RE: usize = 7; // root reduced / PVS re-searches
pub const NC: usize = 8;
const C_NAMES: [&str; NC] = ["nmp", "probcut", "se", "first", "lmr_re", "pvs_re", "asp_re", "root_re"];

pub struct NodeMap {
    // negamax entries by requested depth x expected type, observed type.
    pub nodes: [[[u64; 3]; 3]; D],
    // subtree nodes of those entries (inclusive), by depth x expected type.
    pub subtree: [[u64; 3]; D],
    pub by_ply: [u64; P],
    pub q_by_ply: [u64; P],
    pub q_nodes: u64,
    pub exit: [[u64; NX]; D],
    pub rule: [[[[u64; 2]; 3]; NR]; D],
    pub cost: [[u64; 2]; NC],
    pub cost_by_depth: [[[u64; 2]; NC]; D],
    // children searched in the main move loop, by parent depth bucket x index.
    pub child_idx: [[[u64; 2]; I]; D],
    pub child_r: [[[u64; 2]; R]; D],
    // index of the move that failed high, by depth x expected type.
    pub cut_idx: [[[u64; I]; 3]; D],
    // move-loop nodes that ended without a cutoff: moves searched / pruned, by depth.
    pub loop_all: [[u64; 3]; D], // count, searched, pruned
    pub tt: [[u64; 3]; D],       // probes, hits, cutoffs
    pub tt_move: [[u64; 2]; D],  // move-loop nodes with a TT move / where it caused the cutoff
    pub iters: Vec<(i32, u64, u64)>, // depth, nodes at end, aspiration re-searches
    pub last_exit: usize,
}

static mut NM: Option<Box<NodeMap>> = None;

#[inline(always)]
pub fn nm() -> &'static mut NodeMap {
    unsafe {
        if NM.is_none() {
            reset();
        }
        NM.as_deref_mut().unwrap()
    }
}

pub fn reset() {
    unsafe {
        // Zeroed allocation (all fields are integers or an empty Vec, re-set below).
        let layout = std::alloc::Layout::new::<NodeMap>();
        let p = std::alloc::alloc_zeroed(layout) as *mut NodeMap;
        std::ptr::write(std::ptr::addr_of_mut!((*p).iters), Vec::new());
        NM = Some(Box::from_raw(p));
    }
}

#[inline(always)]
pub fn db(depth: i32) -> usize {
    depth.clamp(0, D as i32 - 1) as usize
}

#[inline(always)]
pub fn expected(alpha: i32, beta: i32, cut_node: bool) -> usize {
    if beta - alpha > 1 {
        PV
    } else if cut_node {
        CUT
    } else {
        ALL
    }
}

#[inline(always)]
pub fn exit(x: usize) {
    nm().last_exit = x;
}

#[inline(always)]
pub fn rule(r: usize, depth: i32, exp: usize, fired: bool) {
    nm().rule[db(depth)][r][exp][fired as usize] += 1;
}

#[inline(always)]
pub fn cost(c: usize, depth: i32, nodes: u64) {
    let m = nm();
    m.cost[c][0] += 1;
    m.cost[c][1] += nodes;
    m.cost_by_depth[db(depth)][c][0] += 1;
    m.cost_by_depth[db(depth)][c][1] += nodes;
}

/// After a negamax call returns: classify it.
pub fn on_node(depth: i32, ply: usize, alpha: i32, beta: i32, cut_node: bool, score: i32, sub: u64) {
    let m = nm();
    let d = db(depth);
    let e = expected(alpha, beta, cut_node);
    let o = if score >= beta {
        CUT
    } else if score <= alpha {
        ALL
    } else {
        PV
    };
    m.nodes[d][e][o] += 1;
    m.subtree[d][e] += sub;
    m.by_ply[ply.min(P - 1)] += 1;
    m.exit[d][m.last_exit] += 1;
    m.last_exit = X_OTHER;
}

fn arr(v: &[u64]) -> String {
    let mut s = String::from("[");
    for (i, x) in v.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&x.to_string());
    }
    s.push(']');
    s
}

fn nested<T, F: Fn(&T) -> String>(v: &[T], f: F) -> String {
    let parts: Vec<String> = v.iter().map(f).collect();
    format!("[{}]", parts.join(","))
}

fn names(n: &[&str]) -> String {
    let parts: Vec<String> = n.iter().map(|s| format!("\"{}\"", s)).collect();
    format!("[{}]", parts.join(","))
}

/// The whole map as one JSON object (one line).
pub fn json(total_nodes: u64) -> String {
    let m = nm();
    let mut f: Vec<String> = Vec::new();
    f.push(format!("\"total_nodes\":{}", total_nodes));
    f.push(format!("\"q_nodes\":{}", m.q_nodes));
    f.push(format!("\"exit_names\":{}", names(&X_NAMES)));
    f.push(format!("\"rule_names\":{}", names(&R_NAMES)));
    f.push(format!("\"cost_names\":{}", names(&C_NAMES)));
    f.push(format!("\"nodes\":{}", nested(&m.nodes, |a| nested(a, |b| arr(b)))));
    f.push(format!("\"subtree\":{}", nested(&m.subtree, |a| arr(a))));
    f.push(format!("\"by_ply\":{}", arr(&m.by_ply)));
    f.push(format!("\"q_by_ply\":{}", arr(&m.q_by_ply)));
    f.push(format!("\"exit\":{}", nested(&m.exit, |a| arr(a))));
    f.push(format!("\"rule\":{}", nested(&m.rule, |a| nested(a, |b| nested(b, |c| arr(c))))));
    f.push(format!("\"cost\":{}", nested(&m.cost, |a| arr(a))));
    f.push(format!("\"cost_by_depth\":{}", nested(&m.cost_by_depth, |a| nested(a, |b| arr(b)))));
    f.push(format!("\"child_idx\":{}", nested(&m.child_idx, |a| nested(a, |b| arr(b)))));
    f.push(format!("\"child_r\":{}", nested(&m.child_r, |a| nested(a, |b| arr(b)))));
    f.push(format!("\"cut_idx\":{}", nested(&m.cut_idx, |a| nested(a, |b| arr(b)))));
    f.push(format!("\"loop_all\":{}", nested(&m.loop_all, |a| arr(a))));
    f.push(format!("\"tt\":{}", nested(&m.tt, |a| arr(a))));
    f.push(format!("\"tt_move\":{}", nested(&m.tt_move, |a| arr(a))));
    let iters: Vec<String> = m.iters.iter().map(|(d, n, a)| format!("[{},{},{}]", d, n, a)).collect();
    f.push(format!("\"iters\":[{}]", iters.join(",")));
    format!("{{{}}}", f.join(","))
}
