use super::*;
use crate::movegen::{threat_maps, CheckInfo, ThreatMaps};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::sync::Arc;

// Singular extensions: minimum depth, and singular-beta margin per ply of depth.
// Iteration cap for timed searches; leaves MAX_PLY headroom for extensions and qsearch.
const MAX_SEARCH_DEPTH: i32 = 64;
// Sudden-death clocks are budgeted as if this many moves remain.
const DEFAULT_MOVES_TO_GO: u64 = 20;
// The hard limit (checked mid-iteration) is this multiple of the soft target.
const HARD_LIMIT_FACTOR: u64 = 3;
// Soft-target scale in percent by how many iterations the best move has held.
const STABILITY_SCALE: [u64; 5] = [150, 120, 100, 85, 70];
// A score drop of at least this many cp since the last iteration buys more time.
const SCORE_DROP_MARGIN: i32 = 40;
// Node-fraction time management (single-threaded searches only): from this
// depth on, the soft target is also scaled by (NodeTmBase - f) * NodeTmScale
// percent, f = percent of all search nodes spent under the current best move.
// Defaults are neutral at f ~ 41, the median measured in 120+1 self-play (the
// root has no LMR, so alternatives are expensive and f runs low): f = 90 (an
// obvious move) ends at ~0.64x, f = 10 (contested root) gets ~1.24x. The
// average comes out near 0.95x, so this redistributes time, not adds it.
const NODE_TM_MIN_DEPTH: i32 = 8;
// Internal iterative reduction: nodes this deep with no TT move search one ply less.
const IIR_MIN_DEPTH: i32 = 4;
// Reverse futility pruning applies up to this depth; beyond the tunable d1..d3
// margins it grows by RFP_DEEP_STEP per ply, and shrinks by a quarter when improving.
const RFP_MAX_DEPTH: i32 = 7;
// Static-eval stack sentinel for nodes searched in check.
const NO_EVAL: i32 = i32::MIN;

// ---- Correction history ----------------------------------------------------
// The static eval has errors that depend on parts of the position the net
// sees only coarsely. Correction history learns them online: several additive
// tables, each indexed by side to move and a hash of one slice of the
// position, hold a running estimate of (search score - static eval):
//   - pawn structure (CK_PAWN),
//   - non-pawn pieces (N, B, R, Q, K) of white, and of black (CK_NONPAWN),
//   - knights + bishops + kings of both colours (CK_MINOR),
//   - continuation: the previous move's piece and to-square.
//
// Keys: hashed from the bitboards at the node (`CorrIdx::new`), not kept in
// make/undo. Each (colour, kind) bitboard is folded and multiplied by its own
// odd constant; a slice's key is the xor of its bitboards' products, and the
// top bits index the table. Measured cheaper than incremental zobrist-subset
// keys (those cost ~4 xor-updates per make/undo pair on every node, also on
// nodes that never evaluate), and there is no incremental state to get wrong.
//
// corrected eval = raw + sum(weight_k * entry_k) / 2^CORR_WEIGHT_SHIFT, clamped
// to +-CORR_EVAL_BOUND (clear of mate scores). It is the static eval for every
// decision: futility/razoring, RFP, the NMP condition, improving, ProbCut and
// qsearch stand-pat (the existing TT-bound refinement is applied on top).
//
// TT: stores the *raw* eval (net output, neither corrected nor TT-refined);
// the correction is applied on every load, so stored evals never go stale as
// the tables learn.
//
// Update (negamax only: not qsearch, not singular-verification searches):
// when the node is not in check, the best move is neither a capture nor a
// promotion, the score is not a mate score, and the bound is informative (a
// fail-high only if score > corrected eval, a fail-low only if score <
// corrected eval). Every entry used is pushed toward the residual
// r = score - corrected eval (one shared residual for the additive tables, a
// gradient step) with bonus = clamp(r * depth / CORR_BONUS_DEPTH_DIV,
// +-CORR_LIMIT / 4) and gravity e += bonus - e * |bonus| / CORR_LIMIT, which
// keeps every entry within +-CORR_LIMIT. Entries are in centipawns.
pub(crate) const CORR_BITS: u32 = 14;
pub(crate) const CORR_SIZE: usize = 1 << CORR_BITS;
const CORR_LIMIT: i32 = 1024;
const CORR_BONUS_DEPTH_DIV: i32 = 8;
const CORR_WEIGHT_SHIFT: u32 = 10;
const CK_PAWN: usize = 0;
const CK_NONPAWN: [usize; 2] = [1, 2];
const CK_MINOR: usize = 3;
const CK_COUNT: usize = 4;
// Weights out of 2^CORR_WEIGHT_SHIFT, by CK_* slot: pawn, non-pawn white,
// non-pawn black, minor; then continuation. Conservative: a table can
// move the eval by at most weight * CORR_LIMIT / 2^CORR_WEIGHT_SHIFT cp.
const CORR_WEIGHTS: [i32; CK_COUNT] = [64, 56, 56, 40];
const CORR_WEIGHT_CONT: i32 = 40;
const CORR_EVAL_BOUND: i32 = MATE_SCORE - 2 * MAX_PLY as i32 - 1;
// Odd multipliers per [colour][kind] bitboard (fixed random values). A static
// read through black_box: loading them from memory is cheaper than the four
// instructions per 64-bit immediate that constant folding would emit on ARM.
static CK_MUL: [[u64; 6]; 2] = [
    [0x04ABCDAB2DBC1C77, 0x21709310D5842321, 0xEB4995A65D3437A3, 0xE9686BEFA32F445F, 0x753B4FAC0276969B, 0x83EEEB6E10D13959],
    [0x1854234621EBEA3B, 0x64374F030C657BB7, 0x8D6E3FF40D57462F, 0x99A4FA061C160B2B, 0x07F4651D4E08B4EF, 0xE2D49E4A4CAE7BE7],
];

/// The per-slice keys of a position, from its bitboards.
#[inline(always)]
fn corr_keys(bb: &crate::bitboard::BoardBB) -> [u64; CK_COUNT] {
    // Without the fold, a piece on a high square would set only the top few
    // product bits, the same ones for every multiplier.
    #[inline(always)]
    fn h(b: u64, m: u64) -> u64 {
        (b ^ (b >> 29)).wrapping_mul(m)
    }
    let p = &bb.pieces;
    let m: &[[u64; 6]; 2] = std::hint::black_box(&CK_MUL);
    let (wp, wn, wb, wr, wq, wk) = (
        h(p[0][0], m[0][0]),
        h(p[0][1], m[0][1]),
        h(p[0][2], m[0][2]),
        h(p[0][3], m[0][3]),
        h(p[0][4], m[0][4]),
        h(p[0][5], m[0][5]),
    );
    let (bp, bn, bbi, br, bq, bk) = (
        h(p[1][0], m[1][0]),
        h(p[1][1], m[1][1]),
        h(p[1][2], m[1][2]),
        h(p[1][3], m[1][3]),
        h(p[1][4], m[1][4]),
        h(p[1][5], m[1][5]),
    );
    let (wminor, bminor, wmajor, bmajor) = (wn ^ wb, bn ^ bbi, wr ^ wq, br ^ bq);
    let mut keys = [0u64; CK_COUNT];
    keys[CK_PAWN] = wp ^ bp;
    keys[CK_NONPAWN[0]] = wminor ^ wmajor ^ wk;
    keys[CK_NONPAWN[1]] = bminor ^ bmajor ^ bk;
    keys[CK_MINOR] = wminor ^ bminor ^ wk ^ bk;
    keys
}

/// Where a node's correction lives: computed once per node, reused by the update.
#[derive(Copy, Clone)]
pub(crate) struct CorrIdx {
    stm: usize,
    slots: [u16; CK_COUNT],
    /// piece_index(moved piece) * 64 + to of the move that led here.
    cont: Option<u16>,
}

impl CorrIdx {
    #[inline]
    fn new(board: &Board, prev_move: Option<Move>) -> Self {
        let keys = corr_keys(&board.bb);
        let cont = prev_move.and_then(|mv| {
            let piece = board.squares[mv.to as usize]?;
            Some((crate::tt::piece_index(piece) * 64 + mv.to as usize) as u16)
        });
        Self {
            stm: color_index(board.side_to_move),
            slots: [
                (keys[0] >> (64 - CORR_BITS)) as u16,
                (keys[1] >> (64 - CORR_BITS)) as u16,
                (keys[2] >> (64 - CORR_BITS)) as u16,
                (keys[3] >> (64 - CORR_BITS)) as u16,
            ],
            cont,
        }
    }
}

#[derive(Clone)]
pub(crate) struct CorrectionHistory {
    /// [side to move][CK_* slice][key slot]
    tables: [[[i16; CORR_SIZE]; CK_COUNT]; 2],
    /// [side to move][piece_index(moved piece) * 64 + to]
    cont: [[i16; 12 * 64]; 2],
}

impl CorrectionHistory {
    pub(crate) fn new_boxed() -> Box<Self> {
        Box::new(Self { tables: [[[0; CORR_SIZE]; CK_COUNT]; 2], cont: [[0; 12 * 64]; 2] })
    }

    pub(crate) fn clear(&mut self) {
        self.tables.as_flattened_mut().as_flattened_mut().fill(0);
        self.cont.as_flattened_mut().fill(0);
    }

    /// Correction in centipawns for the side to move.
    #[inline]
    fn correction(&self, idx: &CorrIdx) -> i32 {
        let t = &self.tables[idx.stm];
        let mut sum = 0i32;
        for k in 0..CK_COUNT {
            sum += CORR_WEIGHTS[k] * t[k][idx.slots[k] as usize] as i32;
        }
        if let Some(i) = idx.cont {
            sum += CORR_WEIGHT_CONT * self.cont[idx.stm][i as usize] as i32;
        }
        sum >> CORR_WEIGHT_SHIFT
    }

    /// Raw static eval -> corrected static eval.
    #[inline]
    fn apply(&self, idx: &CorrIdx, raw: i32) -> i32 {
        (raw + self.correction(idx)).clamp(-CORR_EVAL_BOUND, CORR_EVAL_BOUND)
    }

    /// Pushes every entry used at a node toward `residual` (score - corrected eval).
    fn update(&mut self, idx: &CorrIdx, depth: i32, residual: i32) {
        let bonus = (residual * depth / CORR_BONUS_DEPTH_DIV).clamp(-CORR_LIMIT / 4, CORR_LIMIT / 4);
        #[inline(always)]
        fn gravity(e: &mut i16, bonus: i32) {
            let v = *e as i32;
            *e = (v + bonus - v * bonus.abs() / CORR_LIMIT).clamp(-CORR_LIMIT, CORR_LIMIT) as i16;
        }
        let t = &mut self.tables[idx.stm];
        for k in 0..CK_COUNT {
            gravity(&mut t[k][idx.slots[k] as usize], bonus);
        }
        if let Some(i) = idx.cont {
            gravity(&mut self.cont[idx.stm][i as usize], bonus);
        }
    }
}

/// Drawishness scaling of the static eval, applied to the raw net output
/// before correction history (the TT and eval cache keep the unscaled value:
/// the halfmove clock is not part of their key). Positions fade towards 0 as
/// the 50-move clock runs: eval * (Rule50Div - clock) / Rule50Div. Measured on
/// the 25/26 Nov ladder games: at our eval >= +1.5 the share of positions in
/// games that were drawn rises from 15% (clock 0-9) to 59% (20-39) and 89%
/// (40-59). Search results (mates, TB scores) are never scaled.
#[inline]
fn scale_static_eval(board: &Board, raw: i32, p: &SearchParams) -> i32 {
    let clock = (board.halfmove_clock as i32).min(100);
    raw * (p.rule50_div - clock) / p.rule50_div
}

/// Folds a finished negamax node into the correction history, when its
/// result says something about the static eval's error (see above).
#[allow(clippy::too_many_arguments)]
fn update_correction(
    engine: &mut EngineState,
    board: &Board,
    idx: &CorrIdx,
    depth: i32,
    best: i32,
    best_move: Option<Move>,
    corr_eval: i32,
    bound: Bound,
) {
    if best.abs() >= MATE_SCORE - 2 * MAX_PLY as i32 {
        return;
    }
    if best_move.is_some_and(|mv| mv.promotion.is_some() || is_capture_move(board, mv)) {
        return;
    }
    match bound {
        Bound::Lower if best <= corr_eval => return,
        Bound::Upper if best >= corr_eval => return,
        _ => {}
    }
    engine.corr.update(idx, depth, best - corr_eval);
}

// Stop requests from the stdin reader (uci.rs). Each `go` the reader forwards
// gets a sequence number; `stop` marks every go issued so far as stopped. Tying
// stops to go numbers means a `stop` read before its `go` starts still applies,
// and a stale stop can't abort a later search. ACTIVE_GO is 0 when no
// stdin-driven search is running (e.g. during `bench`), so nothing stops it.
pub(crate) static GO_ISSUED: AtomicU64 = AtomicU64::new(0);
pub(crate) static STOP_UPTO: AtomicU64 = AtomicU64::new(0);
pub(crate) static ACTIVE_GO: AtomicU64 = AtomicU64::new(0);
/// Set by the stdin reader when it reads `quit` (see the `go infinite` wait).
pub(crate) static QUIT_SEEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn stop_requested() -> bool {
    let active = ACTIVE_GO.load(Ordering::Relaxed);
    active != 0 && STOP_UPTO.load(Ordering::Relaxed) >= active
}
// Quiet SEE pruning: at depth <= this, a quiet other than a killer or the
// counter-move in a non-PV node is skipped when SEE < -SEE_QUIET_MARGIN * depth^2.
const SEE_QUIET_MAX_DEPTH: i32 = 8;
// Non-PV nodes up to this depth skip losing captures with SEE below -margin * depth.
const SEE_PRUNE_MAX_DEPTH: i32 = 6;
// ProbCut: minimum depth, margin over beta, and depth reduction for the
// verification search (child searched at depth - 1 - PROBCUT_REDUCTION).
const PROBCUT_MIN_DEPTH: i32 = 5;
const PROBCUT_REDUCTION: i32 = 3;
const LMR_MAX_DEPTH: usize = 64;
const LMR_MAX_MOVES: usize = 64;
// Root LMR: after the early root moves, search late moves one ply shallower
// first. A reduced move that beats alpha is re-searched at full depth, so this
// only saves work on moves that fail low.
const ROOT_LMR_MIN_DEPTH: i32 = 5;
const ROOT_LMR_MIN_INDEX: usize = 4;
const ROOT_LMR_REDUCTION: i32 = 1;

pub(crate) fn build_lmr_table() -> [[i32; LMR_MAX_MOVES]; LMR_MAX_DEPTH] {
    let mut table = [[0i32; LMR_MAX_MOVES]; LMR_MAX_DEPTH];
    for d in 1..LMR_MAX_DEPTH {
        for m in 1..LMR_MAX_MOVES {
            let ln_d = {
                let mut x = d as f64;
                let mut result = 0.0f64;
                while x >= 2.0 {
                    x /= 2.0;
                    result += 0.693_147_180_559_945_3; // ln(2)
                }
                // ln(1+y) for y in [0,1) via Taylor
                let y = x - 1.0;
                let mut term = y;
                for k in 1..20 {
                    if k % 2 == 1 {
                        result += term / k as f64;
                    } else {
                        result -= term / k as f64;
                    }
                    term *= y;
                }
                result
            };
            let ln_m = {
                let mut x = m as f64;
                let mut result = 0.0f64;
                while x >= 2.0 {
                    x /= 2.0;
                    result += 0.693_147_180_559_945_3;
                }
                let y = x - 1.0;
                let mut term = y;
                for k in 1..20 {
                    if k % 2 == 1 {
                        result += term / k as f64;
                    } else {
                        result -= term / k as f64;
                    }
                    term *= y;
                }
                result
            };
            // Base reduction: ln(d) * ln(m) / 2.0
            // Defaults 2000 / 500: ln d * ln m / 2.0 + 0.5 exactly (both divisions are exact).
            let div = crate::tunables::lmr_table_div() as f64 / 1000.0;
            let base = crate::tunables::lmr_table_base() as f64 / 1000.0;
            table[d][m] = (ln_d * ln_m / div + base) as i32;
        }
    }
    table
}

// Per-thread datagen hooks: QUIET_SEARCH suppresses `info` output from
// handle_go, LAST_SEARCH_SCORE holds the last completed iteration's score
// (side to move) and LAST_SEARCH_DEPTH its depth. SOFT_NODE_LIMIT stops
// iterative deepening once an iteration completes past that many nodes
// (datagen's `softnodes=`). Normal play never sets QUIET_SEARCH or
// SOFT_NODE_LIMIT (u64::MAX: never triggers).
thread_local! {
    pub(crate) static QUIET_SEARCH: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    pub(crate) static LAST_SEARCH_SCORE: std::cell::Cell<i32> = const { std::cell::Cell::new(0) };
    pub(crate) static LAST_SEARCH_DEPTH: std::cell::Cell<i32> = const { std::cell::Cell::new(0) };
    pub(crate) static SOFT_NODE_LIMIT: std::cell::Cell<u64> = const { std::cell::Cell::new(u64::MAX) };
}

pub(crate) struct Search {
    pub(crate) nodes: u64,
    // `go nodes N`: stop once this many nodes are searched (u64::MAX = no limit).
    node_limit: u64,
    deadline: Option<Instant>,
    pub(crate) stop: bool,
    pub(crate) killers: [[Option<Move>; 2]; MAX_PLY],
    // Static eval per ply (NO_EVAL when in check), for the improving heuristic.
    static_evals: [i32; MAX_PLY],
    /// Move skipped by a singular-extension verification search at this ply.
    excluded: [Option<Move>; MAX_PLY],
    move_buf: Vec<Move>,
    /// Nodes spent under each root move (from * 64 + to) over the whole search,
    /// for node-fraction time management. Allocated by the first search_root.
    root_nodes: Vec<u64>,
    /// rep_stack index of the position after the most recent null move on
    /// the current path (0 when there is none); repetition lookahead must
    /// not reach behind it.
    null_idx: usize,
    /// Lazy SMP state shared with the other threads of this `go` (None when
    /// searching alone), and how many of `nodes` were already added to it.
    smp: Option<Arc<SmpShared>>,
    flushed_nodes: u64,
}

/// What the threads of one multi-threaded `go` share besides the TT.
pub(crate) struct SmpShared {
    /// Set by the main thread when its search ends; helpers then unwind.
    stop: AtomicBool,
    /// Nodes of all threads, each adding its count every 2048 nodes (and at
    /// the end), so `info nodes` and `go nodes` count the whole search.
    nodes: AtomicU64,
    /// `go nodes N` applied to the total; u64::MAX = no limit.
    node_limit: u64,
    /// The main thread's last completed depth; helpers start above it.
    main_depth: AtomicI32,
}

impl SmpShared {
    fn new(node_limit: u64) -> Self {
        Self { stop: AtomicBool::new(false), nodes: AtomicU64::new(0), node_limit, main_depth: AtomicI32::new(0) }
    }
}

impl Search {
    pub(crate) fn new(deadline: Option<Instant>) -> Self {
        Self {
            nodes: 0,
            node_limit: u64::MAX,
            deadline,
            stop: false,
            killers: [[None; 2]; MAX_PLY],
            static_evals: [NO_EVAL; MAX_PLY],
            excluded: [None; MAX_PLY],
            move_buf: Vec::with_capacity(256),
            root_nodes: Vec::new(),
            null_idx: 0,
            smp: None,
            flushed_nodes: 0,
        }
    }

    /// Add the nodes searched since the last flush to the shared total.
    /// Returns the new total (or this thread's count when searching alone).
    fn flush_nodes(&mut self) -> u64 {
        match &self.smp {
            None => self.nodes,
            Some(smp) => {
                let delta = self.nodes - self.flushed_nodes;
                self.flushed_nodes = self.nodes;
                smp.nodes.fetch_add(delta, Ordering::Relaxed) + delta
            }
        }
    }

    /// Nodes of the whole search so far: every thread's flushed count plus
    /// this thread's unflushed ones (exact once the helpers have finished).
    pub(crate) fn total_nodes(&self) -> u64 {
        match &self.smp {
            None => self.nodes,
            Some(smp) => smp.nodes.load(Ordering::Relaxed) + (self.nodes - self.flushed_nodes),
        }
    }

    #[cold]
    #[inline(never)]
    fn smp_should_stop(&mut self) -> bool {
        let total = self.flush_nodes();
        let smp = self.smp.as_ref().unwrap();
        smp.stop.load(Ordering::Relaxed) || total >= smp.node_limit
    }

    pub(crate) fn should_stop(&mut self) -> bool {
        if self.stop {
            return true;
        }
        if self.nodes >= self.node_limit {
            self.stop = true;
            return true;
        }
        if self.nodes & 2047 == 0 {
            if stop_requested() || (self.smp.is_some() && self.smp_should_stop()) {
                self.stop = true;
                return true;
            }
            if let Some(dl) = self.deadline {
                if Instant::now() >= dl {
                    self.stop = true;
                    return true;
                }
            }
        }
        false
    }
}

/// Threat bits of a move for history indexing: whether `threats` (the
/// opponent's attacks, or 0 with ThreatHistory off) covers its from/to squares.
#[inline(always)]
fn threat_slot(threats: u64, mv: Move) -> (usize, usize) {
    (((threats >> mv.from) & 1) as usize, ((threats >> mv.to) & 1) as usize)
}

fn history_score(history: &HistoryTable, side: Color, threats: u64, mv: Move) -> i32 {
    let (tf, tt) = threat_slot(threats, mv);
    history[color_index(side)][tf][tt][mv.from as usize][mv.to as usize] as i32
}

/// Opponent threat maps at a node that orders quiets; all-zero (and free)
/// when both threat features are off, which reproduces the threat-blind search.
fn node_threat_maps(board: &Board, params: &SearchParams) -> ThreatMaps {
    if params.threat_history || params.threat_escape_bonus != 0 {
        threat_maps(board, board.side_to_move.opposite())
    } else {
        ThreatMaps::default()
    }
}

/// The opponent attack mask history is indexed by (0 = threat-blind).
#[inline(always)]
fn history_threats(maps: &ThreatMaps, params: &SearchParams) -> u64 {
    if params.threat_history {
        maps.all
    } else {
        0
    }
}

/// Side-to-move pieces attacked by a lesser enemy piece (0 when the escape
/// bonus is off), so the per-move check is one bit test for most quiets.
fn threatened_pieces(board: &Board, maps: &ThreatMaps, bonus: i32) -> u64 {
    if bonus == 0 {
        return 0;
    }
    let p = &board.bb.pieces[color_index(board.side_to_move)];
    ((p[1] | p[2]) & maps.pawn) | (p[3] & maps.minor) | (p[4] & maps.rook)
}

/// Ordering bonus for a quiet that takes a piece attacked by a lesser enemy
/// piece to a square no lesser enemy piece attacks.
#[inline(always)]
fn threat_escape_bonus(board: &Board, maps: &ThreatMaps, threatened: u64, mv: Move, bonus: i32) -> i32 {
    if (threatened >> mv.from) & 1 == 0 {
        return 0;
    }
    let Some(piece) = board.squares[mv.from as usize] else {
        return 0;
    };
    let lesser = maps.by_lesser(piece.kind);
    if (lesser >> mv.from) & 1 != 0 && (lesser >> mv.to) & 1 == 0 {
        bonus
    } else {
        0
    }
}

fn continuation_history_score(
    engine: &EngineState,
    side: Color,
    prev_move: Option<Move>,
    mv: Move,
) -> i32 {
    prev_move
        .map(|prev| {
            engine.continuation_history[color_index(side)][prev.to as usize][mv.from as usize]
                [mv.to as usize] as i32
        })
        .unwrap_or(0)
}

/// Bound on |history| and |continuation history| under the gravity update.
const HISTORY_MAX: i32 = 16_384;
// The tables store i16 (see `HistoryTable`).
const _: () = assert!(HISTORY_MAX <= i16::MAX as i32);
/// Cap on a single history bonus/malus (reached at depth 10), so one deep
/// cutoff moves an entry at most ~9% of the way to the bound.
/// LMR reduces a quiet one ply less when its child's static eval (our view)
/// is above alpha - this margin. Measured with a what-if sampler (ext-diag): a
/// reduced quiet that fails low but beats alpha at full depth is 6-10x more
/// likely when the move's static result is within 25 cp of alpha or above
/// (0.7-2.0%) than when it is 100+ cp below (0.005-0.1%).

/// Linear in depth: 82% of fail highs happen at depth 1-3, where 16 * d^2
/// gave 16..144 and barely trained the tables (search-diagnosis-2026-11-19).
fn history_bonus(depth: i32) -> i32 {
    (crate::tunables::history_bonus_mul() * depth).min(crate::tunables::history_bonus_max())
}

/// "Gravity" update: h += delta - h * |delta| / HISTORY_MAX. Large values
/// move less in their own direction and more against it, so entries
/// self-limit to [-HISTORY_MAX, HISTORY_MAX] without a hard clamp.
fn apply_gravity(h: &mut i16, delta: i32) {
    let delta = delta.clamp(-HISTORY_MAX, HISTORY_MAX);
    let v = *h as i32;
    // |v| <= HISTORY_MAX and |delta| <= HISTORY_MAX keep the result within
    // +-HISTORY_MAX, so the i16 store is exact.
    *h = (v + delta - v * delta.abs() / HISTORY_MAX) as i16;
}

fn apply_history_delta(engine: &mut EngineState, side: Color, threats: u64, mv: Move, delta: i32) {
    let (tf, tt) = threat_slot(threats, mv);
    let h = &mut engine.history[color_index(side)][tf][tt][mv.from as usize][mv.to as usize];
    apply_gravity(h, delta);
}

fn apply_continuation_history_delta(
    engine: &mut EngineState,
    side: Color,
    prev_move: Option<Move>,
    mv: Move,
    delta: i32,
) {
    let Some(prev) = prev_move else {
        return;
    };
    let h = &mut engine.continuation_history[color_index(side)][prev.to as usize][mv.from as usize]
        [mv.to as usize];
    apply_gravity(h, delta);
}

/// Capture-history slot of a capture: (moving kind, to, victim kind).
#[inline(always)]
fn capture_slot(board: &Board, mv: Move) -> (usize, usize, usize) {
    let mover = board.squares[mv.from as usize]
        .map(|p| crate::bitboard::kind_index(p.kind))
        .unwrap_or(0);
    let victim = if mv.is_en_passant {
        0
    } else {
        board.squares[mv.to as usize]
            .map(|p| crate::bitboard::kind_index(p.kind))
            .unwrap_or(0)
    };
    (mover, mv.to as usize, victim)
}

fn capture_history_score(engine: &EngineState, side: Color, board: &Board, mv: Move) -> i32 {
    let (m, t, v) = capture_slot(board, mv);
    engine.capture_history[color_index(side)][m][t][v] as i32
}

fn apply_capture_history_delta(engine: &mut EngineState, side: Color, board: &Board, mv: Move, delta: i32) {
    let (m, t, v) = capture_slot(board, mv);
    apply_gravity(&mut engine.capture_history[color_index(side)][m][t][v], delta);
}

/// Capture history counts this much less than one SEE unit in capture ordering
/// (SEE is weighted 16 per centipawn, so the bound 16384 is worth ~128 cp of SEE).
const CAPTURE_HISTORY_DIV: i32 = 8;
/// Capture SEE pruning shifts its threshold by capture history / this: a
/// losing capture that has often cut is kept to a deeper SEE loss, one that
/// keeps failing is pruned sooner (the bound 16384 is worth 256 cp).
const CAPTURE_HISTORY_SEE_DIV: i32 = 64;

fn counter_move_for(engine: &EngineState, side: Color, prev_move: Option<Move>) -> Option<Move> {
    prev_move.and_then(|mv| engine.counter_moves[color_index(side)][mv.from as usize][mv.to as usize])
}

/// Tightens a static eval with the TT entry's score bound, if not a mate score.
fn tt_refine_eval(tt_entry: Option<crate::tt::TTEntry>, mut se: i32, ply: usize) -> i32 {
    let Some(entry) = tt_entry else { return se };
    let tt_score = score_from_tt(entry.score, ply);
    if tt_score.abs() < MATE_SCORE - 1000 {
        match entry.bound {
            Bound::Lower => se = se.max(tt_score),
            Bound::Upper => se = se.min(tt_score),
            Bound::Exact => se = tt_score,
        }
    }
    se
}

#[derive(Default)]
struct PickerBufs {
    good_captures: Vec<(Move, i32)>,
    priority_quiets: Vec<(Move, i32)>,
    quiets: Vec<(Move, i32)>,
    bad_captures: Vec<(Move, i32)>,
}

impl PickerBufs {
    /// Empty all lists and make room for any position's moves (no legal
    /// position has more than 218), so `push_either` never reallocates.
    fn clear(&mut self) {
        for v in [&mut self.good_captures, &mut self.priority_quiets, &mut self.quiets, &mut self.bad_captures] {
            v.clear();
            v.reserve(PICK_CAP);
        }
    }
}

/// Capacity every picker list is reserved to.
const PICK_CAP: usize = 256;

/// Append `e0` to `v0` if `to0`, else `e1` to `v1`, without a branch on
/// `to0`: both values are written into spare capacity and only one length
/// moves. Same contents as the branchy push.
#[inline(always)]
fn push_either(v0: &mut Vec<(Move, i32)>, v1: &mut Vec<(Move, i32)>, to0: bool, e0: (Move, i32), e1: (Move, i32)) {
    let (n0, n1) = (v0.len(), v1.len());
    assert!(n0 < v0.capacity() && n1 < v1.capacity());
    // SAFETY: both slots are inside the capacity (checked above), and the
    // lengths grow by exactly the one element written at the old end.
    unsafe {
        v0.as_mut_ptr().add(n0).write(e0);
        v1.as_mut_ptr().add(n1).write(e1);
        v0.set_len(n0 + to0 as usize);
        v1.set_len(n1 + !to0 as usize);
    }
}

thread_local! {
    static PICKER_BUF_POOL: std::cell::RefCell<Vec<PickerBufs>> =
        const { std::cell::RefCell::new(Vec::new()) };
    static MOVE_VEC_POOL: std::cell::RefCell<Vec<Vec<Move>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

struct PooledMoveVec {
    vec: Vec<Move>,
}

impl PooledMoveVec {
    fn take() -> Self {
        let mut vec = MOVE_VEC_POOL
            .with(|pool| pool.borrow_mut().pop())
            .unwrap_or_default();
        vec.clear();
        Self { vec }
    }
}

impl Drop for PooledMoveVec {
    fn drop(&mut self) {
        let vec = std::mem::take(&mut self.vec);
        MOVE_VEC_POOL.with(|pool| pool.borrow_mut().push(vec));
    }
}

impl std::ops::Deref for PooledMoveVec {
    type Target = Vec<Move>;
    fn deref(&self) -> &Vec<Move> {
        &self.vec
    }
}

impl std::ops::DerefMut for PooledMoveVec {
    fn deref_mut(&mut self) -> &mut Vec<Move> {
        &mut self.vec
    }
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum Stage {
    Tt,
    GoodCapture,
    PriorityQuiet,
    Quiet,
    BadCapture,
}

struct MovePicker {
    tt_move: Option<Move>,
    tt_yielded: bool,
    bufs: PickerBufs,
    total: usize,
    /// Opponent attack mask the quiet history was read with (see `history_threats`).
    threats: u64,
}

impl Drop for MovePicker {
    fn drop(&mut self) {
        let bufs = std::mem::take(&mut self.bufs);
        PICKER_BUF_POOL.with(|pool| pool.borrow_mut().push(bufs));
    }
}

impl MovePicker {
    fn new(
        board: &mut Board,
        engine: &EngineState,
        tt_move: Option<Move>,
        counter_move: Option<Move>,
        prev_move: Option<Move>,
        killers: &[Option<Move>; 2],
        history: &HistoryTable,
        captures_only: bool,
        move_buf: &mut Vec<Move>,
    ) -> Self {
        board.generate_legal_moves(captures_only, move_buf);
        let mut bufs = PICKER_BUF_POOL
            .with(|pool| pool.borrow_mut().pop())
            .unwrap_or_default();
        bufs.clear();

        if move_buf.is_empty() {
            return Self {
                tt_move: None,
                tt_yielded: true,
                bufs,
                total: 0,
                threats: 0,
            };
        }

        let side = board.side_to_move;
        let params = &engine.search_params;
        // Only nodes that generated quiets need the threat maps.
        let maps = if captures_only {
            ThreatMaps::default()
        } else {
            node_threat_maps(board, params)
        };
        let threats = history_threats(&maps, params);
        let escape = params.threat_escape_bonus;
        let threatened = threatened_pieces(board, &maps, escape);
        let mut picker = Self {
            tt_move: None,
            tt_yielded: false,
            bufs,
            total: 0,
            threats,
        };
        // The quiet scores below are `quiet_stage_score` / `is_priority_quiet`
        // with each history table read once per move.
        let side_hist = &history[color_index(side)];
        let cont_row = prev_move
            .map(|prev| &engine.continuation_history[color_index(side)][prev.to as usize]);

        for mv in move_buf.iter().copied() {
            picker.total += 1;
            if Some(mv) == tt_move {
                picker.tt_move = Some(mv);
                continue;
            }

            // Queen promotions are tactical: ordered (and pruned) with the
            // captures by SEE, never treated as quiets.
            if is_tactical_move(board, mv) {
                let see_score = see(board, mv);
                let score = capture_stage_score_from_see(board, mv, see_score)
                    + if captures_only { 0 } else { capture_history_score(engine, side, board, mv) / CAPTURE_HISTORY_DIV };
                let e = (mv, score);
                let b = &mut picker.bufs;
                push_either(&mut b.good_captures, &mut b.bad_captures, see_score >= 0, e, e);
                continue;
            }

            let (tf, tt) = threat_slot(threats, mv);
            let h = side_hist[tf][tt][mv.from as usize][mv.to as usize] as i32;
            let ch = cont_row.map(|row| row[mv.from as usize][mv.to as usize] as i32).unwrap_or(0);
            let is_k0 = Some(mv) == killers[0];
            let is_k1 = Some(mv) == killers[1];
            let is_counter = Some(mv) == counter_move;
            let mut score = h + ch;
            if is_k0 {
                score += 30_000;
            } else if is_counter {
                score += 20_000;
            } else if is_k1 {
                score += 10_000;
            }
            if mv.is_castle {
                score += 10;
            }
            score += mv
                .promotion
                .map(piece_value)
                .unwrap_or(0)
                .saturating_sub(piece_value(PieceType::Pawn));
            let esc = threat_escape_bonus(board, &maps, threatened, mv, escape);
            let priority = is_k0 | is_k1 | is_counter | (h > 0) | (ch > 0);
            let b = &mut picker.bufs;
            push_either(&mut b.priority_quiets, &mut b.quiets, priority, (mv, score + esc), (mv, score.max(h) + esc));
        }

        picker
    }

    fn is_empty(&self) -> bool {
        self.total == 0
    }

    fn next(&mut self) -> Option<(Move, Stage)> {
        if !self.tt_yielded {
            self.tt_yielded = true;
            if let Some(mv) = self.tt_move {
                return Some((mv, Stage::Tt));
            }
        }

        take_best_scored(&mut self.bufs.good_captures)
            .map(|mv| (mv, Stage::GoodCapture))
            .or_else(|| {
                take_best_scored(&mut self.bufs.priority_quiets)
                    .map(|mv| (mv, Stage::PriorityQuiet))
            })
            .or_else(|| take_best_scored(&mut self.bufs.quiets).map(|mv| (mv, Stage::Quiet)))
            .or_else(|| {
                take_best_scored(&mut self.bufs.bad_captures).map(|mv| (mv, Stage::BadCapture))
            })
    }
}

fn take_best_scored(moves: &mut Vec<(Move, i32)>) -> Option<Move> {
    if moves.is_empty() {
        return None;
    }

    let mut best_idx = 0usize;
    let mut best_score = moves[0].1;
    for (idx, &(_, score)) in moves.iter().enumerate().skip(1) {
        if score > best_score {
            best_score = score;
            best_idx = idx;
        }
    }
    Some(moves.swap_remove(best_idx).0)
}

const DARK_SQUARES: u64 = 0x55AA_55AA_55AA_55AA;

/// Score of a node whose halfmove clock reached 100: a draw, unless the move
/// that got here mated, which takes precedence over the 50-move rule. Rare
/// enough that the move generation only runs when in check.
#[cold]
fn fifty_move_score(board: &mut Board, ply: usize) -> i32 {
    if board.is_in_check(board.side_to_move) {
        let mut moves = Vec::new();
        board.generate_legal_moves(false, &mut moves);
        if moves.is_empty() {
            return -MATE_SCORE + ply as i32;
        }
    }
    0
}

/// True for positions no sequence of legal moves can (sensibly) win:
/// K vs K, KN vs K, KB vs K, KNN vs K, and kings plus any bishops that all
/// stand on one square colour (covers KB vs KB same-coloured). Pure bitboard
/// work; the leading popcount check rejects nearly every node immediately.
#[inline]
pub(crate) fn is_insufficient_material(board: &Board) -> bool {
    let bb = &board.bb;
    let all = bb.occ_all();
    if all.count_ones() > 4 {
        return false;
    }
    let p = &bb.pieces;
    let heavy_or_pawns = p[0][0] | p[1][0] | p[0][3] | p[1][3] | p[0][4] | p[1][4];
    if heavy_or_pawns != 0 {
        return false;
    }
    let knights = p[0][1] | p[1][1];
    let bishops = p[0][2] | p[1][2];
    let minors = knights | bishops;
    match minors.count_ones() {
        0 | 1 => true,
        _ => {
            if knights == 0 {
                // Bishops only: dead draw if all share a square colour.
                bishops & DARK_SQUARES == 0 || bishops & !DARK_SQUARES == 0
            } else {
                // KNN vs K: exactly two knights, both owned by one side.
                bishops == 0
                    && knights.count_ones() == 2
                    && (p[0][1] == 0 || p[1][1] == 0)
            }
        }
    }
}

pub(crate) fn is_repetition(rep_stack: &[u64], key: u64, halfmove_clock: u32) -> bool {
    if rep_stack.len() < 3 || halfmove_clock < 4 {
        return false;
    }

    let mut idx = rep_stack.len() - 3;
    let mut remaining = halfmove_clock as usize;
    loop {
        if rep_stack[idx] == key {
            return true;
        }
        if idx < 2 || remaining < 2 {
            break;
        }
        idx -= 2;
        remaining -= 2;
    }
    false
}

/// The side to move can play a reversible move back into a position that
/// `is_repetition` would score as a draw (see `cycle.rs`). The scan stops at
/// the last null move on the path.
#[inline]
fn upcoming_repetition(board: &Board, rep_stack: &[u64], key: u64, search: &Search) -> bool {
    let max_back = rep_stack.len() - 1 - search.null_idx;
    crate::cycle::upcoming_repetition(board, rep_stack, key, max_back)
}

pub(crate) fn handle_go(cmd: &str, board: &mut Board, engine: &mut EngineState) -> Option<String> {
    if engine.own_book {
        if let Some(book) = try_book_move(board, engine) {
            return Some(book);
        }
    }
    // Attach (fresh refresh) or detach the NNUE accumulators for this search.
    board.attach_nnue(engine.active_net());

    let tokens: Vec<&str> = cmd.split_whitespace().collect();
    let mut depth: Option<i32> = None;
    let mut movetime: Option<u64> = None;
    let mut wtime: Option<u64> = None;
    let mut btime: Option<u64> = None;
    let mut winc: u64 = 0;
    let mut binc: u64 = 0;
    let mut movestogo: Option<u64> = None;
    let mut node_limit: Option<u64> = None;
    let mut infinite = false;

    let mut i = 1;
    while i < tokens.len() {
        match tokens[i] {
            "depth" if i + 1 < tokens.len() => {
                depth = Some(tokens[i + 1].parse().unwrap_or(8));
                i += 2;
            }
            "movetime" if i + 1 < tokens.len() => {
                movetime = Some(tokens[i + 1].parse().unwrap_or(0));
                i += 2;
            }
            "wtime" if i + 1 < tokens.len() => {
                wtime = Some(tokens[i + 1].parse().unwrap_or(0));
                i += 2;
            }
            "btime" if i + 1 < tokens.len() => {
                btime = Some(tokens[i + 1].parse().unwrap_or(0));
                i += 2;
            }
            "winc" if i + 1 < tokens.len() => {
                winc = tokens[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "binc" if i + 1 < tokens.len() => {
                binc = tokens[i + 1].parse().unwrap_or(0);
                i += 2;
            }
            "movestogo" if i + 1 < tokens.len() => {
                movestogo = tokens[i + 1].parse().ok();
                i += 2;
            }
            "nodes" if i + 1 < tokens.len() => {
                node_limit = tokens[i + 1].parse().ok();
                i += 2;
            }
            "infinite" => {
                infinite = true;
                i += 1;
            }
            _ => i += 1,
        }
    }

    // Timed and infinite searches deepen until stopped; a bare `go` keeps the old fixed depth.
    let timed = movetime.is_some() || wtime.is_some() || btime.is_some() || node_limit.is_some();
    let depth_given = depth.is_some();
    let depth = depth.unwrap_or(if timed || infinite { MAX_SEARCH_DEPTH } else { 8 });

    let (time_left, inc) = match board.side_to_move {
        Color::White => (wtime, winc),
        Color::Black => (btime, binc),
    };
    // soft_ms is checked between iterations; the deadline aborts mid-iteration.
    let (soft_ms, deadline) = if infinite {
        (None, None)
    } else if let Some(ms) = movetime {
        (None, Some(Instant::now() + Duration::from_millis(ms.max(1))))
    } else if let Some(t) = time_left {
        let (soft, hard) = clock_limits(t, inc, movestogo, engine.move_overhead);
        (Some(soft), Some(Instant::now() + Duration::from_millis(hard)))
    } else {
        (None, None)
    };

    engine.prepare_for_search();

    let start = Instant::now();
    let mut search = Search::new(deadline);
    search.node_limit = node_limit.unwrap_or(u64::MAX);
    let mut best_score = -INF;

    let mut root_moves = Vec::new();
    board.generate_legal_moves(false, &mut root_moves);
    if root_moves.is_empty() {
        return None;
    }
    if let Some(tb) = engine.syzygy.clone() {
        let h = board_hash(board, &engine.zobrist);
        let repeated = engine.position_history.iter().filter(|&&x| x == h).count() >= 2;
        syzygy::filter_root_moves(&tb, board, &mut root_moves, repeated);
    }
    // A forced reply needs no thinking time: under clock management, search
    // one ply (so a score and PV are still reported) and play it. Fixed
    // depth, node, movetime and infinite searches (bench, datagen) are left
    // alone.
    let depth = if root_moves.len() == 1 && soft_ms.is_some() && !depth_given && node_limit.is_none() {
        1
    } else {
        depth
    };

    let hash = board_hash(board, &engine.zobrist);
    let tt_root_move = engine.tt.probe(hash).and_then(|e| e.best);
    let mut rep_stack = if engine.position_history.last().copied() == Some(hash) {
        engine.position_history.clone()
    } else {
        vec![hash]
    };
    order_moves(
        board,
        engine,
        &mut root_moves,
        tt_root_move,
        None,
        None,
        &search.killers[0],
        &engine.history,
    );

    if let Some(entry) = engine.tt.probe(hash) {
        if let Some(best) = entry.best {
            if let Some(pos) = root_moves.iter().position(|m| *m == best) {
                root_moves.swap(0, pos);
            }
        }
    }
    let mut best_move = Some(root_moves[0]);
    let mut stable_iterations = 0usize;
    let mut completed_depth = 0i32;

    // Lazy SMP: with Threads > 1, helper threads run their own iterative
    // deepening from the root on the shared TT until this (main) thread's
    // search ends. The main thread alone manages time and picks the move.
    let threaded = engine.threads > 1;
    let mut helpers = Vec::new();
    let mut helper_inputs = Vec::new();
    if threaded {
        // `go nodes` limits the total over all threads.
        search.smp = Some(Arc::new(SmpShared::new(search.node_limit)));
        helpers = take_helpers(engine);
        helper_inputs = helpers.iter().map(|_| (board.clone(), rep_stack.clone(), root_moves.clone())).collect();
    }
    let smp = search.smp.clone();

    let mut run_main = || {
        for d in 1..=depth.max(1) {
            if search.should_stop() {
                break;
            }

            let (score, mv, completed) =
                aspiration_search(board, d, best_score, hash, &mut search, engine, &mut root_moves, &mut rep_stack);
            if !completed {
                break;
            }

            let prev_score = best_score;
            best_score = score;
            if mv.is_some() && mv != best_move {
                stable_iterations = 0;
            } else {
                stable_iterations += 1;
            }
            if let Some(m) = mv {
                best_move = Some(m);
                if let Some(pos) = root_moves.iter().position(|x| *x == m) {
                    root_moves.swap(0, pos);
                }
            }

            completed_depth = d;
            if let Some(smp) = &search.smp {
                smp.main_depth.store(d, Ordering::Relaxed);
            }
            let elapsed = start.elapsed().as_millis() as u64;
            let nodes = search.total_nodes();
            if !QUIET_SEARCH.with(|q| q.get()) {
                print_info(d, best_score, nodes, elapsed, best_move);
            }
            if nodes >= SOFT_NODE_LIMIT.with(|s| s.get()) {
                break;
            }

            if let Some(soft) = soft_ms {
                let scale = STABILITY_SCALE[stable_iterations.min(STABILITY_SCALE.len() - 1)];
                let mut target = soft * scale / 100;
                if d >= 4 && best_score < prev_score - SCORE_DROP_MARGIN {
                    target = target * 5 / 4;
                }
                // Node fractions are the main thread's own: it searches the
                // whole tree whatever the helpers do.
                if d >= NODE_TM_MIN_DEPTH && search.nodes > 0 {
                    if let Some(m) = best_move {
                        let params = &engine.search_params;
                        let frac = search.root_nodes[root_node_index(m)] * 100 / search.nodes;
                        let pct = params.node_tm_base.saturating_sub(frac) * params.node_tm_scale / 100;
                        target = target * pct / 100;
                    }
                }
                if elapsed >= target {
                    break;
                }
            }
        }

        // UCI: an infinite search reports its move only after `stop`, even when
        // it ran out of depth first (a forced mate reaches MAX_SEARCH_DEPTH in
        // milliseconds). Searches not driven by stdin (ACTIVE_GO == 0) never wait.
        if infinite {
            while ACTIVE_GO.load(Ordering::Relaxed) != 0
                && !stop_requested()
                && !QUIT_SEEN.load(Ordering::Relaxed)
            {
                thread::sleep(Duration::from_millis(1));
            }
        }
    };

    if let Some(smp) = &smp {
        thread::scope(|scope| {
            for (i, (h, (b, rs, rm))) in helpers.iter_mut().zip(helper_inputs).enumerate() {
                let smp = smp.clone();
                thread::Builder::new()
                    .name(format!("helper{}", i + 1))
                    .stack_size(8 * 1024 * 1024)
                    .spawn_scoped(scope, move || helper_search(b, h, rs, rm, depth, hash, smp, i + 1))
                    .expect("spawn a search thread");
            }
            run_main();
            // The scope then joins the helpers; each sees this within 2048
            // of its own nodes.
            smp.stop.store(true, Ordering::Relaxed);
        });
        engine.helpers = helpers;
    } else {
        run_main();
    }

    // Exact: every helper has added its last nodes before the join returned.
    engine.last_search_nodes = search.total_nodes();
    LAST_SEARCH_SCORE.with(|s| s.set(best_score));
    LAST_SEARCH_DEPTH.with(|s| s.set(completed_depth));
    best_move.map(move_to_uci)
}

/// One iteration at depth `d` with an aspiration window around the previous
/// iteration's score, widened and re-searched on a fail high or low.
fn aspiration_search(
    board: &mut Board,
    d: i32,
    prev_score: i32,
    hash: u64,
    search: &mut Search,
    engine: &mut EngineState,
    root_moves: &mut Vec<Move>,
    rep_stack: &mut Vec<u64>,
) -> (i32, Option<Move>, bool) {
    let mut alpha = -INF;
    let mut beta = INF;
    if d >= 4 {
        alpha = prev_score - crate::tunables::aspiration_window();
        beta = prev_score + crate::tunables::aspiration_window();
    }
    loop {
        let result = search_root(board, d, alpha, beta, hash, search, engine, root_moves, rep_stack);
        if !result.2 || d < 4 {
            return result;
        }
        if result.0 <= alpha {
            alpha = (alpha - crate::tunables::aspiration_window() * 2).max(-INF);
            continue;
        }
        if result.0 >= beta {
            beta = (beta + crate::tunables::aspiration_window() * 2).min(INF);
            continue;
        }
        return result;
    }
}

/// The helpers for a multi-threaded search, made on first use and kept
/// across searches (their history carries over like the main thread's).
/// Kept out of line: a new helper passes a multi-MB `EngineState` through
/// the stack, and inlined into `handle_go` that made every search
/// (single-threaded ones included) probe a large stack frame on entry.
#[inline(never)]
#[cold]
fn take_helpers(engine: &mut EngineState) -> Vec<EngineState> {
    let mut helpers = std::mem::take(&mut engine.helpers);
    let want = engine.threads - 1;
    helpers.truncate(want);
    while helpers.len() < want {
        helpers.push(engine.helper_clone());
    }
    for h in helpers.iter_mut() {
        engine.sync_helper(h);
    }
    helpers
}

/// A Lazy SMP helper: iterative deepening from the root on the shared TT,
/// with its own history, killers and eval cache, until the main thread
/// stops it. Its results reach the main thread only through the TT.
/// Helpers keep level with the main thread: each iteration starts above
/// the main thread's last completed depth, odd-numbered helpers one ply
/// further ahead, so the threads spread over two depths instead of all
/// repeating the same one.
fn helper_search(
    mut board: Board,
    engine: &mut EngineState,
    mut rep_stack: Vec<u64>,
    mut root_moves: Vec<Move>,
    max_depth: i32,
    hash: u64,
    smp: Arc<SmpShared>,
    idx: usize,
) {
    engine.tick_history_decay();
    let mut search = Search::new(None);
    search.smp = Some(smp.clone());
    let mut best_score = -INF;
    let mut last_depth = 0i32;
    loop {
        let main_depth = smp.main_depth.load(Ordering::Relaxed);
        let d = (last_depth + 1).max(main_depth + 1 + (idx & 1) as i32);
        if d > max_depth.max(1) || search.should_stop() {
            break;
        }
        let (score, mv, completed) =
            aspiration_search(&mut board, d, best_score, hash, &mut search, engine, &mut root_moves, &mut rep_stack);
        if !completed {
            break;
        }
        best_score = score;
        last_depth = d;
        if let Some(m) = mv {
            if let Some(pos) = root_moves.iter().position(|x| *x == m) {
                root_moves.swap(0, pos);
            }
        }
    }
    search.flush_nodes();
}

fn root_node_index(mv: Move) -> usize {
    mv.from as usize * 64 + mv.to as usize
}

/// Soft target and hard limit in ms for a clock search. The soft target is
/// time/movestogo plus the whole increment; the hard limit allows a few
/// times that but never more than 4/5 of the usable clock.
fn clock_limits(time_left: u64, inc: u64, movestogo: Option<u64>, overhead: u64) -> (u64, u64) {
    let usable = time_left.saturating_sub(overhead).max(1);
    let mtg = movestogo.unwrap_or(DEFAULT_MOVES_TO_GO).clamp(1, DEFAULT_MOVES_TO_GO);
    let cap = if mtg == 1 { usable * 4 / 5 } else { usable / 2 };
    let soft = (usable / mtg + inc).min(cap).max(1);
    let hard = (soft * HARD_LIMIT_FACTOR).min(usable * 4 / 5).max(soft);
    (soft, hard)
}

fn search_root(
    board: &mut Board,
    depth: i32,
    mut alpha: i32,
    beta: i32,
    key: u64,
    search: &mut Search,
    engine: &mut EngineState,
    root_moves: &mut Vec<Move>,
    rep_stack: &mut Vec<u64>,
) -> (i32, Option<Move>, bool) {
    let alpha_orig = alpha;
    let root_entry = engine.tt.probe(key);
    let tt_move = root_entry.and_then(|e| e.best);
    // The root's static eval, computed as negamax computes a node's, so the
    // ply-2 nodes' `improving` has something to compare with (it was always
    // NO_EVAL here, so improving was false at every ply-2 node).
    search.static_evals[0] = if board.is_in_check(board.side_to_move) {
        NO_EVAL
    } else {
        let raw = root_entry
            .and_then(|e| e.static_eval())
            .unwrap_or_else(|| engine.eval_cache.eval(board, key));
        let corr = engine.corr.apply(&CorrIdx::new(board, None), scale_static_eval(board, raw, &engine.search_params));
        tt_refine_eval(root_entry, corr, 0)
    };
    order_moves(
        board,
        engine,
        root_moves,
        tt_move,
        None,
        None,
        &search.killers[0],
        &engine.history,
    );

    let mut best_move = None;
    let mut best_score = -INF;
    if search.root_nodes.is_empty() {
        search.root_nodes = vec![0; 64 * 64];
    }

    for (idx, mv) in root_moves.iter().copied().enumerate() {
        if search.should_stop() {
            return (best_score, best_move, false);
        }

        let nodes_before = search.nodes;
        let undo = board.make_move(mv);
        let child_key = child_hash(key, board, mv, undo, &engine.zobrist);
        rep_stack.push(child_key);

        let mut score;
        if idx == 0 {
            score = -negamax(
                board,
                depth - 1,
                -beta,
                -alpha,
                1,
                search,
                engine,
                rep_stack,
                child_key,
                Some(mv),
                true,
                None,
                false,
            );
        } else {
            let reduction = if idx >= ROOT_LMR_MIN_INDEX && depth >= ROOT_LMR_MIN_DEPTH {
                ROOT_LMR_REDUCTION
            } else {
                0
            };
            score = -negamax(
                board,
                depth - 1 - reduction,
                -alpha - 1,
                -alpha,
                1,
                search,
                engine,
                rep_stack,
                child_key,
                Some(mv),
                true,
                None,
                true,
            );
            if reduction > 0 && score > alpha {
                // The reduced search says this move might beat alpha; verify it
                // at full depth before accepting the score.
                score = -negamax(
                    board,
                    depth - 1,
                    -alpha - 1,
                    -alpha,
                    1,
                    search,
                    engine,
                    rep_stack,
                    child_key,
                    Some(mv),
                    true,
                    None,
                    true,
                );
            }
            if score > alpha && score < beta {
                score = -negamax(
                    board,
                    depth - 1,
                    -beta,
                    -alpha,
                    1,
                    search,
                    engine,
                    rep_stack,
                    child_key,
                    Some(mv),
                    true,
                    None,
                    false,
                );
            }
        }

        rep_stack.pop();
        board.undo_move(mv, undo);
        search.root_nodes[root_node_index(mv)] += search.nodes - nodes_before;

        if search.stop {
            return (best_score, best_move, false);
        }

        if score > best_score {
            best_score = score;
            best_move = Some(mv);
        }
        if score > alpha {
            alpha = score;
        }
        if alpha >= beta {
            break;
        }
    }

    let bound = if best_score <= alpha_orig {
        Bound::Upper
    } else if best_score >= beta {
        Bound::Lower
    } else {
        Bound::Exact
    };
    // As in negamax: after a fail low (an aspiration miss) the best move is
    // only the highest of upper bounds, so keep the stored move (the last
    // iteration's best), which the re-search then orders first.
    let tt_best = if bound == Bound::Upper { None } else { best_move };
    engine
        .tt
        .store(key, depth, score_to_tt(best_score, 0), None, bound, tt_best);

    (best_score, best_move, true)
}

pub(crate) fn print_info(depth: i32, score: i32, nodes: u64, time_ms: u64, best: Option<Move>) {
    if score.abs() >= MATE_SCORE - 1000 {
        let mate = if score > 0 {
            (MATE_SCORE - score + 1) / 2
        } else {
            -(MATE_SCORE + score + 1) / 2
        };
        println!(
            "info depth {} score mate {} nodes {} time {} pv {}",
            depth,
            mate,
            nodes,
            time_ms,
            best.map(move_to_uci).unwrap_or_else(|| "0000".to_string())
        );
    } else {
        println!(
            "info depth {} score cp {} nodes {} time {} pv {}",
            depth,
            score,
            nodes,
            time_ms,
            best.map(move_to_uci).unwrap_or_else(|| "0000".to_string())
        );
    }
    flush_stdout();
}

fn negamax(
    board: &mut Board,
    depth: i32,
    alpha: i32,
    beta: i32,
    ply: usize,
    search: &mut Search,
    engine: &mut EngineState,
    rep_stack: &mut Vec<u64>,
    key: u64,
    prev_move: Option<Move>,
    allow_null: bool,
    // Whether the side to move is in check, when the caller already knows.
    known_in_check: Option<bool>,
    // Expected cut node: a null-window node whose parent expects it to fail
    // high (alternates on null-window chains; never true at PV nodes).
    cut_node: bool,
) -> i32 {
    search.nodes += 1;
    if search.should_stop() {
        return 0;
    }

    if ply >= MAX_PLY - 1 {
        return eval_for_side(board);
    }

    if board.halfmove_clock >= 100 {
        return fifty_move_score(board, ply);
    }
    if is_repetition(rep_stack, key, board.halfmove_clock) {
        return 0;
    }
    if is_insufficient_material(board) {
        return 0;
    }
    if alpha < 0 && upcoming_repetition(board, rep_stack, key, search) {
        if beta <= 0 {
            return 0;
        }
        // The side to move can repeat, so the node is worth at least the
        // draw score: search with alpha raised to it and never report less.
        // A fail-low value below 0 would tell the parent its opponent cannot
        // draw here and could cut it off wrongly. The TT keeps the unclamped
        // bound (the draw is path-dependent, the subtree's bound is not).
        let score = negamax_body(
            board, depth, 0, beta, ply, search, engine, rep_stack, key, prev_move, allow_null,
            known_in_check, cut_node,
        );
        return score.max(0);
    }
    negamax_body(
        board, depth, alpha, beta, ply, search, engine, rep_stack, key, prev_move, allow_null,
        known_in_check, cut_node,
    )
}

/// negamax after the draw and repetition checks.
/// Score a tablebase WDL result; wins/losses sit below mate scores.
fn tb_score(wdl: i32, ply: usize) -> (i32, Bound) {
    match wdl {
        2 => (syzygy::TB_WIN - ply as i32, Bound::Lower),
        -2 => (-syzygy::TB_WIN + ply as i32, Bound::Upper),
        _ => (wdl.signum(), Bound::Exact),
    }
}

#[cold]
#[inline(never)]
fn syzygy_cutoff(board: &mut Board, depth: i32, alpha: i32, beta: i32, ply: usize, engine: &mut EngineState, key: u64) -> Option<i32> {
    if board.castling != 0 || syzygy::piece_count(board) > engine.syzygy_probe_limit {
        return None;
    }
    let tb = engine.syzygy.clone()?;
    let wdl = syzygy::probe_wdl(&tb, board)?;
    let (score, bound) = tb_score(wdl, ply);
    let cut = match bound {
        Bound::Exact => true,
        Bound::Lower => score >= beta,
        Bound::Upper => score <= alpha,
    };
    if cut {
        engine.tt.store(key, (depth + 6).min(MAX_PLY as i32), score_to_tt(score, ply), None, bound, None);
        return Some(score);
    }
    None
}

fn negamax_body(
    board: &mut Board,
    mut depth: i32,
    mut alpha: i32,
    mut beta: i32,
    ply: usize,
    search: &mut Search,
    engine: &mut EngineState,
    rep_stack: &mut Vec<u64>,
    key: u64,
    prev_move: Option<Move>,
    allow_null: bool,
    known_in_check: Option<bool>,
    cut_node: bool,
) -> i32 {
    let in_check = known_in_check.unwrap_or_else(|| board.is_in_check(board.side_to_move));
    if in_check {
        depth += 1;
    }

    let mate_low = -MATE_SCORE + ply as i32;
    let mate_high = MATE_SCORE - ply as i32 - 1;
    if alpha < mate_low {
        alpha = mate_low;
    }
    if beta > mate_high {
        beta = mate_high;
    }
    if alpha >= beta {
        return alpha;
    }

    let dnt: usize = if search.excluded[ply].is_some() { 3 } else if beta - alpha > 1 { 0 } else if cut_node { 1 } else { 2 };
    let d0 = depth;
    crate::diagpc::add(&crate::diagpc::NODE, crate::diagpc::db(depth) * crate::diagpc::NT + dnt, 1);
    if depth <= 0 {
        crate::diagpc::exit(0, dnt, crate::diagpc::X_QS);
        return quiescence(board, alpha, beta, search, engine, rep_stack, key, ply, Some(in_check), prev_move);
    }
    let dnp = crate::diagpc::NOPRUNE[ply].swap(0, std::sync::atomic::Ordering::Relaxed);

    let alpha_orig = alpha;
    let pv_node = beta - alpha > 1;
    // Singular verification search: same node, minus this move. The TT entry
    // describes the full node, so it must not cut off or be overwritten here.
    let excluded = search.excluded[ply];
    let tt_entry = engine.tt.probe(key);
    let mut tt_move = None;

    if let Some(entry) = tt_entry {
        tt_move = entry.best;
        // A moveless entry means this node will take the IIR ply below, so
        // its search would be exactly as deep as an entry one ply shallower.
        let iir = entry.best.is_none() && depth >= IIR_MIN_DEPTH;
        let needed = if iir { depth - 1 } else { depth };
        if excluded.is_none() && !pv_node && entry.depth as i32 >= needed {
            let tt_score = score_from_tt(entry.score, ply);
            let cut = match entry.bound {
                Bound::Exact => true,
                Bound::Lower => tt_score >= beta,
                Bound::Upper => tt_score <= alpha,
            };
            if cut {
                crate::diagpc::exit(d0, dnt, crate::diagpc::X_TT);
                return tt_score;
            }
        }
    }

    // Syzygy WDL probe (off unless SyzygyPath is set): only right after a
    // zeroing move, where the tables' 50-move semantics are exact, and not at
    // the root (root moves are filtered with DTZ instead).
    if engine.syzygy.is_some() && ply > 0 && board.halfmove_clock == 0 && excluded.is_none() {
        if let Some(score) = syzygy_cutoff(board, depth, alpha, beta, ply, engine, key) {
            return score;
        }
    }

    // raw_static_eval: the net's eval (TT field or eval cache); the TT stores this.
    // corr_eval: raw + correction history. static_eval: corr_eval tightened by
    // the TT bound; drives every pruning decision below.
    let raw_static_eval = if in_check {
        None
    } else {
        Some(
            tt_entry
                .and_then(|entry| entry.static_eval())
                .unwrap_or_else(|| engine.eval_cache.eval(board, key)),
        )
    };
    let corr_idx = raw_static_eval.map(|_| CorrIdx::new(board, prev_move));
    let corr_eval = raw_static_eval
        .zip(corr_idx)
        .map(|(raw, ci)| engine.corr.apply(&ci, scale_static_eval(board, raw, &engine.search_params)));
    let static_eval = corr_eval.map(|ce| tt_refine_eval(tt_entry, ce, ply));
    search.static_evals[ply] = static_eval.unwrap_or(NO_EVAL);
    // Improving: our static eval beats the one from our previous move (two plies up).
    let improving = match static_eval {
        Some(se) if ply >= 2 && search.static_evals[ply - 2] != NO_EVAL => {
            se > search.static_evals[ply - 2]
        }
        _ => false,
    };

    let params = engine.search_params;

    if let Some(se) = static_eval {
        if beta - alpha <= 1 && depth <= 2 {
            let margin = if depth == 1 {
                params.futility_margin_d1
            } else {
                params.futility_margin_d2
            };
            if se + margin <= alpha && dnp & crate::diagpc::NP_RAZOR == 0 {
                let q = quiescence(board, alpha, beta, search, engine, rep_stack, key, ply, Some(in_check), prev_move);
                crate::diagpc::prune(crate::diagpc::P_RAZOR, d0);
                let rb = crate::diagpc::mbi(1, d0, dnt, (alpha - se - margin) / 25);
                crate::diagpc::add(&crate::diagpc::MB, rb, 1);
                if q <= alpha {
                if crate::diagpc::sample(key, 1) {
                    crate::diagpc::VERIFYING.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let n0 = search.nodes;
                    crate::diagpc::NOPRUNE[ply].store(dnp | crate::diagpc::NP_RAZOR, std::sync::atomic::Ordering::Relaxed);
                    let v = negamax(board, d0 - in_check as i32, alpha, alpha + 1, ply, search, engine, rep_stack, key, prev_move, allow_null, Some(in_check), cut_node);
                    crate::diagpc::add(&crate::diagpc::SUB, crate::diagpc::M_VERIFY, search.nodes - n0);
                    crate::diagpc::VERIFYING.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                    crate::diagpc::verified(crate::diagpc::P_RAZOR, d0, v > alpha, v > alpha + 100);
                    crate::diagpc::add(&crate::diagpc::MB, rb + 2, 1);
                    if v > alpha { crate::diagpc::add(&crate::diagpc::MB, rb + 3, 1); }
                }
                }
                crate::diagpc::exit(d0, dnt, crate::diagpc::X_RAZOR);
                return q;
            }
        }

        if excluded.is_none()
            && beta - alpha <= 1
            && depth <= crate::diagpc::knob(2, RFP_MAX_DEPTH)
            && beta.abs() < MATE_SCORE - 1000
        {
            let mut margin = match depth {
                1 => params.reverse_futility_margin_d1,
                2 => params.reverse_futility_margin_d2,
                d => params.reverse_futility_margin_d3 + (d - 3) * crate::tunables::rfp_deep_step(),
            };
            if improving {
                margin -= margin / 4;
            }
            if se - margin >= beta && dnp & crate::diagpc::NP_RFP == 0 {
                crate::diagpc::prune(crate::diagpc::P_RFP, d0);
                if crate::diagpc::sample(key, 2) {
                    crate::diagpc::VERIFYING.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let n0 = search.nodes;
                    crate::diagpc::NOPRUNE[ply].store(dnp | crate::diagpc::NP_RFP, std::sync::atomic::Ordering::Relaxed);
                    let v = negamax(board, d0 - in_check as i32, beta - 1, beta, ply, search, engine, rep_stack, key, prev_move, allow_null, Some(in_check), cut_node);
                    crate::diagpc::add(&crate::diagpc::SUB, crate::diagpc::M_VERIFY, search.nodes - n0);
                    crate::diagpc::VERIFYING.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                    crate::diagpc::verified(crate::diagpc::P_RFP, d0, v < beta, v < beta - 100);
                }
                crate::diagpc::exit(d0, dnt, crate::diagpc::X_RFP);
                return se;
            }
        }
    }

    // IIR: with no TT move the node is likely poorly ordered and unexplored, so
    // search it one ply shallower instead of paying for an IID pre-search. It sits
    // after futility/RFP so those prunes are decided on the node's true depth
    // (and IIR_MIN_DEPTH > 3 keeps them from triggering on reduced depth here),
    // but before null move so its reduction and the main loop use the cheaper depth.
    if tt_move.is_none() && depth >= IIR_MIN_DEPTH {
        depth -= 1;
    }

    if allow_null && excluded.is_none() && depth >= 3 && !in_check && beta - alpha <= 1 && dnp & crate::diagpc::NP_NMP == 0 {
        let side_c = color_index(board.side_to_move);
        let side_pcs = &board.bb.pieces[side_c];
        let has_non_pawn = (side_pcs[1] | side_pcs[2] | side_pcs[3] | side_pcs[4]) != 0;
        if has_non_pawn && static_eval.is_some_and(|se| se >= beta) {
            let old_ep = board.en_passant;
            let old_halfmove = board.halfmove_clock;
            let old_fullmove = board.fullmove_number;
            let old_side = board.side_to_move;

            board.en_passant = None;
            board.side_to_move = board.side_to_move.opposite();
            board.halfmove_clock = board.halfmove_clock.saturating_add(1);
            if old_side == Color::Black {
                board.fullmove_number = board.fullmove_number.saturating_add(1);
            }

            let child_key = null_move_hash(key, old_ep, &engine.zobrist);
            engine.tt.prefetch(child_key);
            engine.eval_cache.prefetch(child_key);
            rep_stack.push(child_key);
            let null_idx_before = search.null_idx;
            search.null_idx = rep_stack.len() - 1;
            let dse = static_eval.unwrap_or(beta);
            let dslack = (dse - beta) / 50;
            let dk3 = crate::diagpc::knob(3, 0);
            let reduction = params.null_reduction_base + depth / params.null_reduction_depth_div
                + if dk3 > 0 { ((dse - beta) / dk3).min(crate::diagpc::knob(4, 3)) } else { 0 };
            crate::diagpc::add(&crate::diagpc::NMP, crate::diagpc::db(d0) * 2, 1);
            crate::diagpc::add(&crate::diagpc::MB, crate::diagpc::mbi(0, d0, dnt, dslack), 1);
            let n0 = search.nodes;
            let score = -negamax(
                board,
                depth - 1 - reduction,
                -beta,
                -beta + 1,
                ply + 1,
                search,
                engine,
                rep_stack,
                child_key,
                None,
                false,
                None,
                !cut_node,
            );
            rep_stack.pop();
            search.null_idx = null_idx_before;
            crate::diagpc::add(&crate::diagpc::SUB, crate::diagpc::M_NMP, search.nodes - n0);

            board.en_passant = old_ep;
            board.halfmove_clock = old_halfmove;
            board.fullmove_number = old_fullmove;
            board.side_to_move = old_side;

            if search.stop {
                return 0;
            }
            if score >= beta {
                crate::diagpc::add(&crate::diagpc::NMP, crate::diagpc::db(d0) * 2 + 1, 1);
                crate::diagpc::add(&crate::diagpc::MB, crate::diagpc::mbi(0, d0, dnt, dslack) + 1, 1);
                crate::diagpc::prune(crate::diagpc::P_NMP, d0);
                if crate::diagpc::sample(key, 3) {
                    crate::diagpc::VERIFYING.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let n0 = search.nodes;
                    crate::diagpc::NOPRUNE[ply].store(dnp | crate::diagpc::NP_NMP, std::sync::atomic::Ordering::Relaxed);
                    let v = negamax(board, d0 - in_check as i32, beta - 1, beta, ply, search, engine, rep_stack, key, prev_move, allow_null, Some(in_check), cut_node);
                    crate::diagpc::add(&crate::diagpc::SUB, crate::diagpc::M_VERIFY, search.nodes - n0);
                    crate::diagpc::VERIFYING.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                    crate::diagpc::verified(crate::diagpc::P_NMP, d0, v < beta, v < beta - 100);
                    crate::diagpc::add(&crate::diagpc::MB, crate::diagpc::mbi(0, d0, dnt, dslack) + 2, 1);
                    if v < beta { crate::diagpc::add(&crate::diagpc::MB, crate::diagpc::mbi(0, d0, dnt, dslack) + 3, 1); }
                }
                crate::diagpc::exit(d0, dnt, crate::diagpc::X_NMP);
                // A mate found after passing is not proven for the real
                // position (and its distance counts the null ply): fail high
                // with beta instead.
                return if score >= MATE_SCORE - MAX_PLY as i32 { beta } else { score };
            }
        }
    }

    // ProbCut: if a good capture beats beta by a wide margin in qsearch and
    // then in a shallow (depth - PROBCUT_REDUCTION) null-window search, the
    // full-depth search would almost surely fail high too. Not in a singular
    // verification search: it would search the excluded move (its picker
    // does not skip it) and store a bound for the full node.
    if !in_check
        && excluded.is_none()
        && dnp & crate::diagpc::NP_PC == 0
        && beta - alpha <= 1
        && depth >= crate::diagpc::knob(0, PROBCUT_MIN_DEPTH)
        && beta.abs() < MATE_SCORE - MAX_PLY as i32 * 2
    {
        let probcut_beta = beta + crate::tunables::probcut_margin();
        let tt_says_no = tt_entry
            .map(|e| {
                e.depth as i32 >= depth - 3 && score_from_tt(e.score, ply) < probcut_beta
            })
            .unwrap_or(false);
        if let (false, Some(se)) = (tt_says_no, static_eval) {
            let see_threshold = probcut_beta - se;
            crate::diagpc::add(&crate::diagpc::PC, crate::diagpc::db(d0) * 4, 1);
            let mut picker = MovePicker::new(
                board,
                engine,
                tt_move,
                None,
                None,
                &[None, None],
                &engine.history,
                true,
                &mut search.move_buf,
            );
            while let Some((mv, stage)) = picker.next() {
                if stage == Stage::BadCapture || !see_ge(board, mv, see_threshold) {
                    continue;
                }
                let undo = board.make_move(mv);
                let child_key = child_hash(key, board, mv, undo, &engine.zobrist);
                engine.tt.prefetch(child_key);
                engine.eval_cache.prefetch(child_key);
                rep_stack.push(child_key);
                crate::diagpc::add(&crate::diagpc::PC, crate::diagpc::db(d0) * 4 + 1, 1);
                let n0 = search.nodes;
                let mut score = -quiescence(
                    board,
                    -probcut_beta,
                    -probcut_beta + 1,
                    search,
                    engine,
                    rep_stack,
                    child_key,
                    ply + 1,
                    None,
                    Some(mv),
                );
                crate::diagpc::add(&crate::diagpc::SUB, crate::diagpc::M_PCQ, search.nodes - n0);
                let n0 = search.nodes;
                if score >= probcut_beta && !search.stop {
                    crate::diagpc::add(&crate::diagpc::PC, crate::diagpc::db(d0) * 4 + 2, 1);
                    score = -negamax(
                        board,
                        depth - 1 - crate::diagpc::knob(1, PROBCUT_REDUCTION),
                        -probcut_beta,
                        -probcut_beta + 1,
                        ply + 1,
                        search,
                        engine,
                        rep_stack,
                        child_key,
                        Some(mv),
                        true,
                        None,
                        !cut_node,
                    );
                }
                rep_stack.pop();
                board.undo_move(mv, undo);
                crate::diagpc::add(&crate::diagpc::SUB, crate::diagpc::M_PCS, search.nodes - n0);
                if search.stop {
                    return 0;
                }
                if score >= probcut_beta {
                    crate::diagpc::add(&crate::diagpc::PC, crate::diagpc::db(d0) * 4 + 3, 1);
                    crate::diagpc::prune(crate::diagpc::P_PC, d0);
                if crate::diagpc::sample(key, 4) {
                    crate::diagpc::VERIFYING.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let n0 = search.nodes;
                    crate::diagpc::NOPRUNE[ply].store(dnp | crate::diagpc::NP_PC, std::sync::atomic::Ordering::Relaxed);
                    let v = negamax(board, d0 - in_check as i32, beta - 1, beta, ply, search, engine, rep_stack, key, prev_move, allow_null, Some(in_check), cut_node);
                    crate::diagpc::add(&crate::diagpc::SUB, crate::diagpc::M_VERIFY, search.nodes - n0);
                    crate::diagpc::VERIFYING.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                    crate::diagpc::verified(crate::diagpc::P_PC, d0, v < beta, v < beta - 100);
                }
                    crate::diagpc::exit(d0, dnt, crate::diagpc::X_PC);
                    engine.tt.store(
                        key,
                        depth - 3,
                        score_to_tt(score, ply),
                        raw_static_eval,
                        Bound::Lower,
                        Some(mv),
                    );
                    return score;
                }
            }
        }
    }

    let counter_move = counter_move_for(engine, board.side_to_move, prev_move);
    let killers = search.killers[ply];
    let mut picker = MovePicker::new(
        board,
        engine,
        tt_move,
        counter_move,
        prev_move,
        &killers,
        &engine.history,
        false,
        &mut search.move_buf,
    );
    if picker.is_empty() {
        crate::diagpc::exit(d0, dnt, crate::diagpc::X_OTHER);
        if in_check {
            return -MATE_SCORE + ply as i32;
        }
        return 0;
    }
    if dnt < 3 {
        crate::diagpc::add(&crate::diagpc::MV, (crate::diagpc::db(d0) * 3 + dnt) * 2, 1);
    }

    let threats = picker.threats;
    crate::diagpc::CUTCNT[ply + 1].store(0, std::sync::atomic::Ordering::Relaxed);
    let dttk: usize = match tt_move { None => 0, Some(t) if is_capture_move(board, t) => 1, Some(_) => 2 };
    let mut best = -INF;
    let mut best_move = None;
    let side = board.side_to_move;
    let mut quiets_tried = PooledMoveVec::take();
    let mut captures_tried = PooledMoveVec::take();
    let mut idx = 0usize;
    let mut check_info: Option<CheckInfo> = None;

    while let Some((mv, stage)) = picker.next() {
        if Some(mv) == excluded {
            continue;
        }
        // Start the child's TT/eval-cache loads before the pruning checks
        // and make_move; the exact-key prefetch below covers the rest.
        let early = approx_child_hash(key, board, mv, &engine.zobrist);
        engine.tt.prefetch(early);
        engine.eval_cache.prefetch(early);
        // Singular extension: if every alternative to the TT move fails low
        // against a margin below the TT score, the TT move is singular.
        let mut extension = 0;
        if stage == Stage::Tt && excluded.is_none() && depth >= crate::tunables::se_min_depth() {
            if let Some(entry) = tt_entry {
                let tt_score = score_from_tt(entry.score, ply);
                if entry.best == Some(mv)
                    && matches!(entry.bound, Bound::Lower | Bound::Exact)
                    && entry.depth as i32 >= depth - 3
                    && tt_score.abs() < MATE_SCORE - MAX_PLY as i32
                {
                    let singular_beta = tt_score - crate::tunables::se_margin_per_depth_16() * depth / 16;
                    search.excluded[ply] = Some(mv);
                    crate::diagpc::add(&crate::diagpc::SE, crate::diagpc::db(depth) * 4, 1);
                    let n0 = search.nodes;
                    // `depth` already carries this node's check extension and
                    // the verification search re-enters this node, which adds
                    // it again: take it off here so it counts once.
                    let s = negamax(
                        board,
                        (depth - 1) / 2 - in_check as i32,
                        singular_beta - 1,
                        singular_beta,
                        ply,
                        search,
                        engine,
                        rep_stack,
                        key,
                        prev_move,
                        false,
                        Some(in_check),
                        cut_node,
                    );
                    search.excluded[ply] = None;
                    crate::diagpc::add(&crate::diagpc::SUB, crate::diagpc::M_SEV, search.nodes - n0);
                    if search.stop {
                        return 0;
                    }
                    if s < singular_beta {
                        crate::diagpc::add(&crate::diagpc::SE, crate::diagpc::db(depth) * 4 + 1, 1);
                        extension = 1;
                    } else if singular_beta >= beta && beta - alpha <= 1 {
                        // Multi-cut: the TT move and at least one alternative
                        // both beat beta.
                        crate::diagpc::add(&crate::diagpc::SE, crate::diagpc::db(depth) * 4 + 2, 1);
                        crate::diagpc::exit(d0, dnt, crate::diagpc::X_MC);
                        return singular_beta;
                    } else if tt_score >= beta {
                        crate::diagpc::add(&crate::diagpc::SE, crate::diagpc::db(depth) * 4 + 3, 1);
                        // Negative extension: not singular, and the TT score
                        // already beats beta, so an alternative likely cuts too.
                        extension = -params.se_negative_extension;
                    }
                }
            }
        }
        let quiet = match stage {
            Stage::Tt => !is_tactical_move(board, mv),
            Stage::GoodCapture | Stage::BadCapture => false,
            Stage::PriorityQuiet | Stage::Quiet => true,
        };
        let quiet_history = if quiet {
            history_score(&engine.history, side, threats, mv)
        } else {
            0
        };
        let quiet_continuation = if quiet {
            continuation_history_score(engine, side, prev_move, mv)
        } else {
            0
        };
        let priority_quiet = quiet
            && (Some(mv) == killers[0]
                || Some(mv) == killers[1]
                || Some(mv) == counter_move
                || quiet_history > 0
                || quiet_continuation > 0);
        // Only killers and the counter-move are exempt from the move-count,
        // futility and SEE prunes; a merely positive history is not.
        let prune_exempt = quiet
            && (Some(mv) == killers[0] || Some(mv) == killers[1] || Some(mv) == counter_move);

        // Not while every move searched so far is mated (as for the SEE
        // prunes below): the fail-soft upper bound would then be a mate
        // score that the pruned moves never had a chance to refute.
        if quiet
            && !prune_exempt
            && !in_check
            && beta - alpha <= 1
            && depth <= 3
            && best > -(MATE_SCORE - 1000)
        {
            let limit = match depth {
                1 => params.lmp_limit_d1,
                2 => params.lmp_limit_d2,
                _ => params.lmp_limit_d3,
            };
            // `max(1)`: LmpLimit* = 0 (allowed by the UCI option) would also
            // prune the first move, and a node with every move pruned returns
            // -INF to its parent.
            if idx >= limit.max(1) {
                crate::diagpc::prune(crate::diagpc::P_LMP, depth);
                if crate::diagpc::sample(key ^ ((mv.from as u64) << 8 | mv.to as u64), 5) {
                    crate::diagpc::VERIFYING.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let n0 = search.nodes;
                    let undo = board.make_move(mv);
                    let ck = child_hash(key, board, mv, undo, &engine.zobrist);
                    rep_stack.push(ck);
                    let v = -negamax(board, depth - 1, -alpha - 1, -alpha, ply + 1, search, engine, rep_stack, ck, Some(mv), true, None, !cut_node);
                    rep_stack.pop();
                    board.undo_move(mv, undo);
                    crate::diagpc::add(&crate::diagpc::SUB, crate::diagpc::M_VERIFY, search.nodes - n0);
                    crate::diagpc::VERIFYING.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                    crate::diagpc::verified(crate::diagpc::P_LMP, depth, v > alpha, v >= beta);
                }
                continue;
            }
        }

        // Per-move futility: a late quiet that cannot raise static eval to
        // alpha, and does not give check, is uninteresting at a zero window.
        // Fail-soft: the pruned move is assumed to score up to the futility
        // value, so the node's upper bound (`best`) must not claim less.
        if quiet
            && !prune_exempt
            && !in_check
            && beta - alpha <= 1
            && depth <= 8
            && idx > 0
        {
            let futility_value = static_eval.map_or(i32::MAX, |se| se + params.futility_margin_d1 * depth / 2);
            if futility_value <= alpha {
                let ci = check_info.get_or_insert_with(|| CheckInfo::new(board));
                if !ci.gives_check(board, mv) {
                    best = best.max(futility_value);
                    crate::diagpc::prune(crate::diagpc::P_FUT, depth);
                if crate::diagpc::sample(key ^ ((mv.from as u64) << 8 | mv.to as u64), 6) {
                    crate::diagpc::VERIFYING.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let n0 = search.nodes;
                    let undo = board.make_move(mv);
                    let ck = child_hash(key, board, mv, undo, &engine.zobrist);
                    rep_stack.push(ck);
                    let v = -negamax(board, depth - 1, -alpha - 1, -alpha, ply + 1, search, engine, rep_stack, ck, Some(mv), true, None, !cut_node);
                    rep_stack.pop();
                    board.undo_move(mv, undo);
                    crate::diagpc::add(&crate::diagpc::SUB, crate::diagpc::M_VERIFY, search.nodes - n0);
                    crate::diagpc::VERIFYING.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                    crate::diagpc::verified(crate::diagpc::P_FUT, depth, v > alpha, v >= beta);
                }
                    continue;
                }
            }
        }

        // Quiet SEE pruning: skip late, unremarkable quiets that hang material
        // by more than a depth-scaled margin.
        if quiet
            && !prune_exempt
            && !in_check
            && beta - alpha <= 1
            && idx > 0
            && depth <= SEE_QUIET_MAX_DEPTH
            && best > -(MATE_SCORE - 1000)
            && !see_ge(board, mv, -crate::tunables::see_quiet_margin() * depth * depth)
        {
            crate::diagpc::prune(crate::diagpc::P_SEEQ, depth);
                if crate::diagpc::sample(key ^ ((mv.from as u64) << 8 | mv.to as u64), 7) {
                    crate::diagpc::VERIFYING.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let n0 = search.nodes;
                    let undo = board.make_move(mv);
                    let ck = child_hash(key, board, mv, undo, &engine.zobrist);
                    rep_stack.push(ck);
                    let v = -negamax(board, depth - 1, -alpha - 1, -alpha, ply + 1, search, engine, rep_stack, ck, Some(mv), true, None, !cut_node);
                    rep_stack.pop();
                    board.undo_move(mv, undo);
                    crate::diagpc::add(&crate::diagpc::SUB, crate::diagpc::M_VERIFY, search.nodes - n0);
                    crate::diagpc::VERIFYING.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                    crate::diagpc::verified(crate::diagpc::P_SEEQ, depth, v > alpha, v >= beta);
                }
            continue;
        }

        // A rook taking a knight or bishop (the exchange sacrifice) is kept
        // at depth 1: there it proves right more often than other losing
        // captures the SEE prune would drop.
        if stage == Stage::BadCapture
            && !in_check
            && !(depth == 1
                && board.squares[mv.from as usize].is_some_and(|p| p.kind == PieceType::Rook)
                && board.squares[mv.to as usize]
                    .is_some_and(|p| matches!(p.kind, PieceType::Knight | PieceType::Bishop)))
            && beta - alpha <= 1
            && depth <= SEE_PRUNE_MAX_DEPTH
            && idx > 0
            && best > -(MATE_SCORE - 1000)
            && !see_ge(
                board,
                mv,
                -crate::tunables::see_capture_margin() * depth - capture_history_score(engine, side, board, mv) / CAPTURE_HISTORY_SEE_DIV,
            )
        {
            crate::diagpc::prune(crate::diagpc::P_SEEC, depth);
                if crate::diagpc::sample(key ^ ((mv.from as u64) << 8 | mv.to as u64), 8) {
                    crate::diagpc::VERIFYING.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let n0 = search.nodes;
                    let undo = board.make_move(mv);
                    let ck = child_hash(key, board, mv, undo, &engine.zobrist);
                    rep_stack.push(ck);
                    let v = -negamax(board, depth - 1, -alpha - 1, -alpha, ply + 1, search, engine, rep_stack, ck, Some(mv), true, None, !cut_node);
                    rep_stack.pop();
                    board.undo_move(mv, undo);
                    crate::diagpc::add(&crate::diagpc::SUB, crate::diagpc::M_VERIFY, search.nodes - n0);
                    crate::diagpc::VERIFYING.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                    crate::diagpc::verified(crate::diagpc::P_SEEC, depth, v > alpha, v >= beta);
                }
            continue;
        }

        if quiet {
            quiets_tried.push(mv);
        } else if is_capture_move(board, mv) {
            captures_tried.push(mv);
        }

        let undo = board.make_move(mv);
        let child_key = child_hash(key, board, mv, undo, &engine.zobrist);
        engine.tt.prefetch(child_key);
        engine.eval_cache.prefetch(child_key);
        if let Some(st) = board.nnue.as_deref() {
            st.prefetch_pending();
        }
        rep_stack.push(child_key);
        let gives_check = board.is_in_check(board.side_to_move);

        let mut score;
        let nmv0 = search.nodes;
        let mut dred = 0i32;
        let mut drs = false;
        let mut drs_above = false;
        crate::diagpc::RED[ply + 1].store(0, std::sync::atomic::Ordering::Relaxed);
        if idx == 0 {
            score = -negamax(
                board,
                depth - 1 + extension,
                -beta,
                -alpha,
                ply + 1,
                search,
                engine,
                rep_stack,
                child_key,
                Some(mv),
                true,
                Some(gives_check),
                !pv_node && !cut_node,
            );
        } else {
            let reduction = if quiet
                && !in_check
                && depth >= params.lmr_min_depth
                && idx >= params.lmr_min_move_index
            {
                let d = (depth as usize).min(LMR_MAX_DEPTH - 1);
                let m = idx.min(LMR_MAX_MOVES - 1);
                // Fractional: 1/1024 ply (tunables::LMR_ONE), rounded once below.
                let mut r = engine.lmr_table[d][m] * crate::tunables::LMR_ONE;
                if depth >= params.lmr_extra_depth && idx >= params.lmr_extra_move_index {
                    r += crate::tunables::lmr_extra_1024();
                }
                // Quiet checks are more forcing than ordinary quiets, so they
                // are reduced one ply less rather than exempt from LMR.
                if gives_check {
                    r -= crate::tunables::lmr_check_1024();
                }
                // Killers, counter-moves and positive-history quiets reduce one ply less.
                if priority_quiet {
                    r -= crate::tunables::lmr_priority_1024();
                }
                // Node type: expected cut nodes reduce more, PV nodes less.
                if cut_node {
                    r += params.lmr_cut_node * crate::tunables::LMR_ONE;
                }
                if pv_node {
                    r -= params.lmr_pv_node * crate::tunables::LMR_ONE;
                }
                // Reduce more when our static eval is not improving.
                if !improving {
                    r += params.lmr_not_improving * crate::tunables::LMR_ONE;
                }
                // A move whose static result already reaches (nearly) alpha is
                // where a reduction hides a fail high: reduce it one ply less.
                // The child evaluates itself from the same cache entry anyway.
                if !gives_check
                    && -engine.eval_cache.eval(board, child_key) > alpha - crate::tunables::lmr_child_eval_margin()
                {
                    r -= crate::tunables::lmr_child_eval_1024();
                }
                // Round once; with whole-ply terms any offset in 0..1024 is exact.
                let r = (r + crate::tunables::lmr_round_1024()).div_euclid(crate::tunables::LMR_ONE);
                // `max(0)`: with LmrMinDepth = 1 (inside the UCI and SPSA
                // ranges) a depth-1 node gives clamp(0, -1), which panics.
                r.clamp(0, (depth - 2).max(0))
            } else {
                0
            };
            let reduced = reduction > 0;
            crate::diagpc::RED[ply + 1].store(reduction as u64, std::sync::atomic::Ordering::Relaxed);
            let reduced_depth = (depth - 1 - reduction).max(0);
            dred = reduction;
            let n1 = search.nodes;

            score = -negamax(
                board,
                reduced_depth,
                -alpha - 1,
                -alpha,
                ply + 1,
                search,
                engine,
                rep_stack,
                child_key,
                Some(mv),
                true,
                Some(gives_check),
                reduced || !cut_node,
            );

            crate::diagpc::add(&crate::diagpc::SUB, if reduced { crate::diagpc::M_LMR1 } else { crate::diagpc::M_NORED }, search.nodes - n1);
            if reduced && score <= alpha && !search.stop && crate::diagpc::sample(child_key, 9) {
                crate::diagpc::prune(crate::diagpc::P_LMR, depth);
                crate::diagpc::VERIFYING.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let n0 = search.nodes;
                let v = -negamax(board, depth - 1, -alpha - 1, -alpha, ply + 1, search, engine, rep_stack, child_key, Some(mv), true, Some(gives_check), !cut_node);
                crate::diagpc::add(&crate::diagpc::SUB, crate::diagpc::M_VERIFY, search.nodes - n0);
                crate::diagpc::VERIFYING.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
                crate::diagpc::verified(crate::diagpc::P_LMR, depth, v > alpha, v >= beta);
            }
            crate::diagpc::RED[ply + 1].store(0, std::sync::atomic::Ordering::Relaxed);
            let n1 = search.nodes;
            if reduced && score > alpha {
                drs = true;
                score = -negamax(
                    board,
                    depth - 1,
                    -alpha - 1,
                    -alpha,
                    ply + 1,
                    search,
                    engine,
                    rep_stack,
                    child_key,
                    Some(mv),
                    true,
                    Some(gives_check),
                    !cut_node,
                );
            }

            if drs {
                drs_above = score > alpha;
                crate::diagpc::add(&crate::diagpc::SUB, crate::diagpc::M_LMRRS, search.nodes - n1);
            }
            let n1 = search.nodes;
            if score > alpha && score < beta {
                score = -negamax(
                    board,
                    depth - 1,
                    -beta,
                    -alpha,
                    ply + 1,
                    search,
                    engine,
                    rep_stack,
                    child_key,
                    Some(mv),
                    true,
                    Some(gives_check),
                    false,
                );
                crate::diagpc::add(&crate::diagpc::SUB, crate::diagpc::M_PVSRS, search.nodes - n1);
            }
        }
        if idx == 0 {
            crate::diagpc::add(&crate::diagpc::SUB, crate::diagpc::M_FIRST, search.nodes - nmv0);
        }
        if dnt < 3 {
            crate::diagpc::add(&crate::diagpc::MV, (crate::diagpc::db(d0) * 3 + dnt) * 2 + 1, 1);
            if idx > 0 {
                let sb = ((crate::diagpc::db(depth) * 3 + dnt) * crate::diagpc::RB + crate::diagpc::rb(dred)) * 4;
                crate::diagpc::add(&crate::diagpc::LMR, sb, 1);
                if drs { crate::diagpc::add(&crate::diagpc::LMR, sb + 1, 1); }
                if drs_above { crate::diagpc::add(&crate::diagpc::LMR, sb + 2, 1); }
                if score >= beta && !search.stop { crate::diagpc::add(&crate::diagpc::LMR, sb + 3, 1); }
                if quiet && dred > 0 {
                    let ow = match static_eval {
                        Some(se) if ply >= 1 && search.static_evals[ply - 1] != NO_EVAL => {
                            let w = se + search.static_evals[ply - 1];
                            if w < -60 { 0 } else if w < -20 { 1 } else if w <= 20 { 2 } else if w <= 60 { 3 } else { 4 }
                        }
                        _ => 5,
                    };
                    let cc = crate::diagpc::CUTCNT[ply + 1].load(std::sync::atomic::Ordering::Relaxed) as usize;
                    let hr = crate::diagpc::RED[ply].load(std::sync::atomic::Ordering::Relaxed) as usize;
                    let ttk = dttk;
                    let ib = idx.min(40) / 8;
                    crate::diagpc::lf(depth, dnt, &[improving as usize, cc, ow, hr, ttk * 2 + (ib > 1) as usize], score > alpha, drs);
                }
                let si = match stage { Stage::Tt => 0, Stage::GoodCapture => 1, Stage::PriorityQuiet => 2, Stage::Quiet => 3, Stage::BadCapture => 4 };
                let gb = (crate::diagpc::db(depth) * crate::diagpc::ST + si) * 3;
                crate::diagpc::add(&crate::diagpc::STG, gb, 1);
                if score >= beta { crate::diagpc::add(&crate::diagpc::STG, gb + 1, 1); }
                crate::diagpc::add(&crate::diagpc::STG, gb + 2, search.nodes - nmv0);
            }
        }

        rep_stack.pop();
        board.undo_move(mv, undo);

        if search.stop {
            return 0;
        }

        if score > best {
            best = score;
            best_move = Some(mv);
        }
        if score > alpha {
            alpha = score;
        }
        if alpha >= beta {
            crate::diagpc::exit(d0, dnt, if idx == 0 { crate::diagpc::X_FH0 } else { crate::diagpc::X_FHL });
            crate::diagpc::CUTCNT[ply].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let bonus = history_bonus(depth);
            if !quiet && is_capture_move(board, mv) {
                apply_capture_history_delta(engine, side, board, mv, bonus);
            }
            for tried in captures_tried.iter().copied() {
                if tried != mv {
                    apply_capture_history_delta(engine, side, board, tried, -bonus);
                }
            }
            if quiet {
                if let Some(prev) = prev_move {
                    engine.counter_moves[color_index(side)][prev.from as usize][prev.to as usize] =
                        Some(mv);
                }
                if search.killers[ply][0] != Some(mv) {
                    search.killers[ply][1] = search.killers[ply][0];
                    search.killers[ply][0] = Some(mv);
                }
                apply_history_delta(engine, side, threats, mv, bonus);
                apply_continuation_history_delta(engine, side, prev_move, mv, bonus);
                for tried in quiets_tried.iter().copied() {
                    if tried != mv {
                        apply_history_delta(engine, side, threats, tried, -bonus);
                        apply_continuation_history_delta(engine, side, prev_move, tried, -bonus);
                    }
                }
            }
            if excluded.is_none() {
                if let (Some(ce), Some(ci)) = (corr_eval, corr_idx) {
                    update_correction(engine, board, &ci, depth, best, best_move, ce, Bound::Lower);
                }
                engine.tt.store(
                    key,
                    depth,
                    score_to_tt(alpha, ply),
                    raw_static_eval,
                    Bound::Lower,
                    best_move,
                );
            }
            return alpha;
        }
        idx += 1;
    }

    if dnt == 2 && best <= alpha_orig {
        if let Some(se) = static_eval {
            let i = crate::diagpc::db(d0) * 2;
            crate::diagpc::FL[i].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            crate::diagpc::FL[i + 1].fetch_add((se - best).clamp(-1000, 1000) as i64, std::sync::atomic::Ordering::Relaxed);
        }
    }
    crate::diagpc::exit(d0, dnt, if best <= alpha_orig { crate::diagpc::X_FL } else { crate::diagpc::X_EX });
    if excluded.is_some() {
        // Only the excluded move was legal: alternatives are "infinitely" bad.
        return if best == -INF { alpha } else { best };
    }

    let bound = if best <= alpha_orig {
        Bound::Upper
    } else {
        Bound::Exact
    };
    if let (Some(ce), Some(ci)) = (corr_eval, corr_idx) {
        update_correction(engine, board, &ci, depth, best, best_move, ce, bound);
    }
    // A fail-low node's best move is only the highest of scores that all
    // failed low; as a TT move it cut 5-26% of the time against 83-93% for
    // fail-high moves (docs/search-diagnosis-2026-11-19.md). Store none, so
    // the slot keeps an older proven move or the next visit orders afresh.
    let tt_best = if bound == Bound::Upper { None } else { best_move };
    engine
        .tt
        .store(key, depth, score_to_tt(best, ply), raw_static_eval, bound, tt_best);

    best
}

/// |quiescence - static eval| for the side to move; 0 means the position is quiet.
/// Used by the tuner's position extractor.
pub(crate) fn qsearch_gap(board: &mut Board, engine: &mut EngineState) -> i32 {
    let key = board_hash(board, &engine.zobrist);
    let mut search = Search::new(None);
    let mut rep_stack = vec![key];
    let q = quiescence(board, -INF, INF, &mut search, engine, &mut rep_stack, key, 0, None, None);
    (q - eval_for_side(board)).abs()
}

fn quiescence(
    board: &mut Board,
    mut alpha: i32,
    beta: i32,
    search: &mut Search,
    engine: &mut EngineState,
    rep_stack: &mut Vec<u64>,
    key: u64,
    ply: usize,
    // Whether the side to move is in check, when the caller already knows.
    known_in_check: Option<bool>,
    // The move that led here (continuation correction history).
    prev_move: Option<Move>,
) -> i32 {
    search.nodes += 1;
    crate::diagpc::add(&crate::diagpc::QS, 0, 1);
    if search.should_stop() {
        return 0;
    }

    if board.halfmove_clock >= 100 {
        return fifty_move_score(board, ply);
    }

    if is_repetition(rep_stack, key, board.halfmove_clock) {
        return 0;
    }
    // ply > 0 keeps qsearch_gap (tuner, called at ply 0) unaffected.
    if ply > 0 && is_insufficient_material(board) {
        return 0;
    }
    // Fail-soft floor: a forced draw is available when the repetition check
    // raised alpha to 0, so the node never scores below it.
    let mut floor = -INF;
    if ply > 0 && alpha < 0 && upcoming_repetition(board, rep_stack, key, search) {
        alpha = 0;
        floor = 0;
        if alpha >= beta {
            return alpha;
        }
    }

    let alpha_orig = alpha;
    let tt_entry = engine.tt.probe(key);
    let mut tt_move = None;
    if let Some(entry) = tt_entry {
        tt_move = entry.best;
        if entry.depth >= 0 {
            let tt_score = score_from_tt(entry.score, ply);
            match entry.bound {
                Bound::Exact => { crate::diagpc::add(&crate::diagpc::QS, 1, 1); return tt_score }
                Bound::Lower if tt_score >= beta => return tt_score,
                Bound::Upper if tt_score <= alpha => return tt_score,
                _ => {}
            }
        }
    }

    let in_check = known_in_check.unwrap_or_else(|| board.is_in_check(board.side_to_move));
    let mut best_move = None;
    let raw_static_eval = if in_check {
        None
    } else {
        Some(
            tt_entry
                .and_then(|entry| entry.static_eval())
                .unwrap_or_else(|| engine.eval_cache.eval(board, key)),
        )
    };
    // Stand pat on the corrected eval; the TT keeps the raw one (see negamax).
    let static_eval = raw_static_eval
        .map(|raw| scale_static_eval(board, raw, &engine.search_params))
        .map(|raw| tt_refine_eval(tt_entry, engine.corr.apply(&CorrIdx::new(board, prev_move), raw), ply));

    // Fail-soft: `best` is the highest score seen (stand pat included) and is
    // what a fail-low node returns, as in negamax.
    let mut best = floor;
    if let Some(stand_pat) = static_eval {
        if stand_pat >= beta {
            crate::diagpc::add(&crate::diagpc::QS, 2, 1);
            return stand_pat;
        }
        best = best.max(stand_pat);
        if stand_pat > alpha {
            alpha = stand_pat;
        }
    }

    let mut picker = MovePicker::new(
        board,
        engine,
        tt_move,
        None,
        None,
        &[None, None],
        &engine.history,
        !in_check,
        &mut search.move_buf,
    );
    if picker.is_empty() {
        if in_check {
            return -MATE_SCORE + ply as i32;
        }
        return best;
    }

    while let Some((mv, stage)) = picker.next() {
        let early = approx_child_hash(key, board, mv, &engine.zobrist);
        engine.tt.prefetch(early);
        engine.eval_cache.prefetch(early);
        if !in_check {
            // Stage buckets already encode the SEE sign, so only the TT move
            // (which bypassed bucketing) needs a fresh SEE here.
            if stage == Stage::BadCapture {
                continue;
            }
            if stage == Stage::Tt && !see_ge(board, mv, 0) {
                continue;
            }
        }

        let undo = board.make_move(mv);
        let child_key = child_hash(key, board, mv, undo, &engine.zobrist);
        engine.tt.prefetch(child_key);
        engine.eval_cache.prefetch(child_key);
        if let Some(st) = board.nnue.as_deref() {
            st.prefetch_pending();
        }
        rep_stack.push(child_key);
        crate::diagpc::add(&crate::diagpc::QS, 3, 1);
        let score = -quiescence(board, -beta, -alpha, search, engine, rep_stack, child_key, ply + 1, None, Some(mv));
        rep_stack.pop();
        board.undo_move(mv, undo);

        if search.stop {
            return 0;
        }

        if score >= beta {
            crate::diagpc::add(&crate::diagpc::QS, 4, 1);
            engine
                .tt
                .store(
                    key,
                    0,
                    score_to_tt(score, ply),
                    raw_static_eval,
                    Bound::Lower,
                    Some(mv),
                );
            return score;
        }
        best = best.max(score);
        if score > alpha {
            alpha = score;
            best_move = Some(mv);
        }
    }

    // In check with every evasion pruned cannot happen (evasions are not
    // pruned), so best > -INF here unless the position had no moves.
    let best = if best == -INF { alpha } else { best };
    let bound = if best <= alpha_orig { Bound::Upper } else { Bound::Exact };
    engine
        .tt
        .store(key, 0, score_to_tt(best, ply), raw_static_eval, bound, best_move.or(tt_move));
    best
}

fn order_moves(
    board: &Board,
    engine: &EngineState,
    moves: &mut Vec<Move>,
    tt_move: Option<Move>,
    counter_move: Option<Move>,
    prev_move: Option<Move>,
    killers: &[Option<Move>; 2],
    history: &HistoryTable,
) {
    let maps = node_threat_maps(board, &engine.search_params);
    moves.sort_by_cached_key(|m| {
        Reverse(move_order_score(
            board,
            engine,
            *m,
            tt_move,
            counter_move,
            prev_move,
            killers,
            history,
            &maps,
        ))
    });
}

fn is_capture_move(board: &Board, mv: Move) -> bool {
    mv.is_en_passant || board.squares[mv.to as usize].is_some()
}

/// Captures and queen promotions: the moves the picker stages by SEE and the
/// quiet-move pruning, LMR and history leave alone.
#[inline]
fn is_tactical_move(board: &Board, mv: Move) -> bool {
    mv.promotion == Some(PieceType::Queen) || is_capture_move(board, mv)
}

/// Ordering score for a capture inside the bucket its `see_score` sign selects
/// (see `MovePicker::new`).
///
/// Winning captures go MVV-first: victim value, then the SEE margin, then the
/// cheapest attacker. The dearest victim is the most forcing winning capture
/// even when a cheaper one has the larger SEE margin -- an equal trade of
/// queens is a better first try than winning a pawn outright -- and SEE's
/// centipawn margin is only as exact as its swap sequence and order, so it
/// refines the order rather than choosing which piece to take.
///
/// Losing captures keep the opposite spirit: how close the trade is to equal
/// first (SEE nearest zero), then MVV/LVA. They are yielded after the quiets,
/// where the move worth trying is the sacrifice that is nearly sound.
fn capture_stage_score_from_see(board: &Board, mv: Move, see_score: i32) -> i32 {
    let victim = if mv.is_en_passant {
        piece_value(PieceType::Pawn)
    } else {
        board.squares[mv.to as usize]
            .map(|p| piece_value(p.kind))
            .unwrap_or(0)
    };
    let attacker = board.squares[mv.from as usize]
        .map(|p| piece_value(p.kind))
        .unwrap_or(piece_value(PieceType::Pawn));
    if see_score >= 0 {
        // 16x leaves SEE able to reorder only the 10cp knight/bishop step, so
        // it refines inside a victim tier; 1024x makes the attacker a pure
        // tie-break, capped below one SEE unit (the king value would other-
        // wise overflow it).
        (victim * 16 + see_score) * 1024 - attacker.min(1023)
    } else {
        see_score * 16 + victim - attacker
    }
}

/// Mailbox-scan SEE (the see-fix scalar version), kept only as the
/// reference for the differential test of the bitboard `see` below.
#[cfg(test)]
mod see_reference {
    use super::*;

    fn piece_on_square(squares: &[Option<Piece>; 64], f: i8, r: i8) -> Option<(u8, Piece)> {
        if !in_bounds(f, r) {
            return None;
        }
        let sq = (r as u8) * 8 + (f as u8);
        squares[sq as usize].map(|p| (sq, p))
    }

    /// First blocker along `ray` over occupancy `occ`; `toward_high` says
    /// whether the ray runs toward higher bit indices from the target.
    fn first_blocker(ray: u64, occ: u64, toward_high: bool) -> Option<u8> {
        let blockers = ray & occ;
        if blockers == 0 {
            return None;
        }
        Some(if toward_high {
            blockers.trailing_zeros() as u8
        } else {
            63 - blockers.leading_zeros() as u8
        })
    }

    /// Directional slider probes in the same order as the old mailbox scan, so
    /// equal-valued attacker selection (and therefore x-ray reveal order) is
    /// unchanged. Rays: DIAG_RAYS = [(1,1),(-1,1),(1,-1),(-1,-1)],
    /// ORTHO_RAYS = [(0,1),(1,0),(0,-1),(-1,0)]; first two of each run toward
    /// higher bits.
    fn first_slider_attacker(
        squares: &[Option<Piece>; 64],
        occ: u64,
        target: u8,
        side: Color,
        dirs: &[(usize, bool, bool)],
        allowed: &[PieceType],
    ) -> Option<(u8, Piece)> {
        use crate::bitboard::{DIAG_RAYS, ORTHO_RAYS};
        let t = target as usize;
        for &(idx, diag, toward_high) in dirs {
            let ray = if diag { DIAG_RAYS[idx][t] } else { ORTHO_RAYS[idx][t] };
            if let Some(sq) = first_blocker(ray, occ, toward_high) {
                if let Some(p) = squares[sq as usize] {
                    if p.color == side && allowed.contains(&p.kind) {
                        return Some((sq, p));
                    }
                }
            }
        }
        None
    }

    fn least_valuable_attacker(
        squares: &[Option<Piece>; 64],
        occ: u64,
        target: u8,
        side: Color,
    ) -> Option<(u8, Piece)> {
        let tf = (target % 8) as i8;
        let tr = (target / 8) as i8;

        let pawn_rank = match side {
            Color::White => tr - 1,
            Color::Black => tr + 1,
        };
        for pawn_file in [tf - 1, tf + 1] {
            if let Some((sq, p)) = piece_on_square(squares, pawn_file, pawn_rank) {
                if p.color == side && p.kind == PieceType::Pawn {
                    return Some((sq, p));
                }
            }
        }

        for (df, dr) in [
            (1, 2),
            (2, 1),
            (2, -1),
            (1, -2),
            (-1, -2),
            (-2, -1),
            (-2, 1),
            (-1, 2),
        ] {
            if let Some((sq, p)) = piece_on_square(squares, tf + df, tr + dr) {
                if p.color == side && p.kind == PieceType::Knight {
                    return Some((sq, p));
                }
            }
        }

        const BISHOP_DIRS: &[(usize, bool, bool)] =
            &[(0, true, true), (2, true, false), (1, true, true), (3, true, false)];
        const ROOK_DIRS: &[(usize, bool, bool)] =
            &[(1, false, true), (3, false, false), (0, false, true), (2, false, false)];
        const QUEEN_DIRS: &[(usize, bool, bool)] = &[
            (0, true, true),
            (2, true, false),
            (1, true, true),
            (3, true, false),
            (1, false, true),
            (3, false, false),
            (0, false, true),
            (2, false, false),
        ];

        if let Some(attacker) =
            first_slider_attacker(squares, occ, target, side, BISHOP_DIRS, &[PieceType::Bishop])
        {
            return Some(attacker);
        }

        if let Some(attacker) =
            first_slider_attacker(squares, occ, target, side, ROOK_DIRS, &[PieceType::Rook])
        {
            return Some(attacker);
        }

        if let Some(attacker) =
            first_slider_attacker(squares, occ, target, side, QUEEN_DIRS, &[PieceType::Queen])
        {
            return Some(attacker);
        }

        for df in -1..=1 {
            for dr in -1..=1 {
                if df == 0 && dr == 0 {
                    continue;
                }
                if let Some((sq, p)) = piece_on_square(squares, tf + df, tr + dr) {
                    if p.color == side && p.kind == PieceType::King {
                        return Some((sq, p));
                    }
                }
            }
        }

        None
    }

    pub(super) fn see(board: &Board, mv: Move) -> i32 {
        if mv.is_castle {
            return 0;
        }

        let mut squares = board.squares;
        let moving = match squares[mv.from as usize] {
            Some(p) => p,
            None => return 0,
        };

        let mut occ = board.bb.occ_all();

        let captured = if mv.is_en_passant {
            let cap_sq = if moving.color == Color::White { mv.to - 8 } else { mv.to + 8 };
            let c = squares[cap_sq as usize];
            squares[cap_sq as usize] = None;
            occ &= !(1u64 << cap_sq);
            c
        } else {
            squares[mv.to as usize]
        };
        // A quiet move starts the swap from 0: nothing is won on arrival.
        let captured_value = captured.map(|c| piece_value(c.kind)).unwrap_or(0);

        squares[mv.from as usize] = None;
        occ &= !(1u64 << mv.from);
        occ |= 1u64 << mv.to;
        let mut placed = moving;
        if let Some(promo) = mv.promotion {
            placed.kind = promo;
        }
        squares[mv.to as usize] = Some(placed);

        // Only a promotion changes the value of the capturing piece; a plain
        // capture must not be charged the pawn value.
        let promo_delta = mv
            .promotion
            .map(|p| piece_value(p) - piece_value(PieceType::Pawn))
            .unwrap_or(0);

        let mut gain = [0i32; 32];
        let mut depth = 0usize;
        gain[0] = captured_value + promo_delta;

        let mut side = board.side_to_move.opposite();
        let target = mv.to;
        let mut occupant_value = piece_value(placed.kind);

        loop {
            depth += 1;
            if depth >= gain.len() {
                depth -= 1;
                break;
            }

            // No recapture: gain[depth] was never written, so step back to the
            // last real entry before unwinding (otherwise the stale 0 clamps the
            // previous capture's gain to <= 0).
            let Some((from, attacker)) = least_valuable_attacker(&squares, occ, target, side) else {
                depth -= 1;
                break;
            };

            gain[depth] = occupant_value - gain[depth - 1];

            squares[from as usize] = None;
            occ &= !(1u64 << from);
            squares[target as usize] = Some(attacker);
            occupant_value = piece_value(attacker.kind);
            side = side.opposite();

            if gain[depth].max(-gain[depth - 1]) < 0 {
                break;
            }
        }

        while depth > 0 {
            gain[depth - 1] = -std::cmp::max(-gain[depth - 1], gain[depth]);
            depth -= 1;
        }

        gain[0]
    }
}

/// Pick the attacker the original direction-ordered scan would find first
/// when several sliders of one kind hit the target. Only one live attacker
/// can sit on each ray, so the first ray (in the old probe order) holding a
/// candidate decides. Keeping this order keeps x-ray reveals, and therefore
/// every SEE value, identical to the mailbox implementation.
#[inline(always)]
fn pick_slider(cands: u64, t: usize, order: &[(bool, usize)]) -> u64 {
    use crate::bitboard::{DIAG_RAYS, ORTHO_RAYS};
    if cands & (cands - 1) == 0 {
        return cands;
    }
    for &(diag, d) in order {
        let ray = if diag { DIAG_RAYS[d][t] } else { ORTHO_RAYS[d][t] };
        let m = cands & ray;
        if m != 0 {
            return m;
        }
    }
    cands & cands.wrapping_neg()
}

const SEE_BISHOP_ORDER: &[(bool, usize)] = &[(true, 0), (true, 2), (true, 1), (true, 3)];
const SEE_ROOK_ORDER: &[(bool, usize)] = &[(false, 1), (false, 3), (false, 0), (false, 2)];
const SEE_QUEEN_ORDER: &[(bool, usize)] = &[
    (true, 0),
    (true, 2),
    (true, 1),
    (true, 3),
    (false, 1),
    (false, 3),
    (false, 0),
    (false, 2),
];

/// Static exchange evaluation with a bitboard attackers-to-square set:
/// all attackers are computed once, x-rays are added by recomputing slider
/// attacks after any non-knight attacker leaves its square, and the least
/// valuable attacker is found by scanning piece-type bitboards in order.
/// Values match `see_reference::see` exactly (checked by a differential test).
///
/// Works for quiet moves too: the initial gain is 0 (plus any promotion
/// gain), then the opponent may capture the moved piece on `to` and the swap
/// proceeds as for captures. Castling returns 0. Capture values are unchanged.
fn see(board: &Board, mv: Move) -> i32 {
    use crate::bitboard::{bishop_attacks, rook_attacks, KING_ATTACKS, KNIGHT_ATTACKS, PAWN_ATTACKERS};

    if mv.is_castle {
        return 0;
    }

    let moving = match board.squares[mv.from as usize] {
        Some(p) => p,
        None => return 0,
    };

    let mut occ = board.bb.occ_all();

    let captured = if mv.is_en_passant {
        let cap_sq = if moving.color == Color::White { mv.to - 8 } else { mv.to + 8 };
        occ &= !(1u64 << cap_sq);
        board.squares[cap_sq as usize]
    } else {
        board.squares[mv.to as usize]
    };
    // A quiet move starts the swap from 0: nothing is won on arrival.
    let captured_value = captured.map(|c| piece_value(c.kind)).unwrap_or(0);

    occ &= !(1u64 << mv.from);
    occ |= 1u64 << mv.to;
    let placed_kind = mv.promotion.unwrap_or(moving.kind);

    // Only a promotion changes the value of the capturing piece; a plain
    // capture must not be charged the pawn value.
    let promo_delta = mv
        .promotion
        .map(|p| piece_value(p) - piece_value(PieceType::Pawn))
        .unwrap_or(0);

    let mut gain = [0i32; 32];
    let mut depth = 0usize;
    gain[0] = captured_value + promo_delta;

    let pc = &board.bb.pieces;
    let t = mv.to as usize;
    let diag_sliders = pc[0][2] | pc[0][4] | pc[1][2] | pc[1][4];
    let ortho_sliders = pc[0][3] | pc[0][4] | pc[1][3] | pc[1][4];
    let mut attackers = (PAWN_ATTACKERS[0][t] & pc[0][0])
        | (PAWN_ATTACKERS[1][t] & pc[1][0])
        | (KNIGHT_ATTACKS[t] & (pc[0][1] | pc[1][1]))
        | (KING_ATTACKS[t] & (pc[0][5] | pc[1][5]))
        | (bishop_attacks(t, occ) & diag_sliders)
        | (rook_attacks(t, occ) & ortho_sliders);

    let mut side = board.side_to_move.opposite();
    let mut occupant_value = piece_value(placed_kind);

    loop {
        depth += 1;
        if depth >= gain.len() {
            depth -= 1;
            break;
        }

        // Pieces already used (and the captured en-passant pawn / mover)
        // are no longer in `occ`.
        attackers &= occ;
        let c = color_index(side);
        let mine = attackers & board.bb.occ[c];
        // No recapture: gain[depth] was never written, so step back to the
        // last real entry before unwinding (otherwise the stale 0 clamps the
        // previous capture's gain to <= 0).
        if mine == 0 {
            depth -= 1;
            break;
        }

        let p = &pc[c];
        let (bit, kind) = if mine & p[0] != 0 {
            let b = mine & p[0];
            (b & b.wrapping_neg(), PieceType::Pawn)
        } else if mine & p[1] != 0 {
            let b = mine & p[1];
            (b & b.wrapping_neg(), PieceType::Knight)
        } else if mine & p[2] != 0 {
            (pick_slider(mine & p[2], t, SEE_BISHOP_ORDER), PieceType::Bishop)
        } else if mine & p[3] != 0 {
            (pick_slider(mine & p[3], t, SEE_ROOK_ORDER), PieceType::Rook)
        } else if mine & p[4] != 0 {
            (pick_slider(mine & p[4], t, SEE_QUEEN_ORDER), PieceType::Queen)
        } else {
            let b = mine & p[5];
            (b & b.wrapping_neg(), PieceType::King)
        };

        gain[depth] = occupant_value - gain[depth - 1];

        occ &= !bit;
        match kind {
            PieceType::Pawn | PieceType::Bishop => {
                attackers |= bishop_attacks(t, occ) & diag_sliders;
            }
            PieceType::Rook => attackers |= rook_attacks(t, occ) & ortho_sliders,
            // The king is adjacent to the target, so it can uncover a
            // slider on any line.
            PieceType::Queen | PieceType::King => {
                attackers |= (bishop_attacks(t, occ) & diag_sliders)
                    | (rook_attacks(t, occ) & ortho_sliders);
            }
            PieceType::Knight => {}
        }
        occupant_value = piece_value(kind);
        side = side.opposite();

        if gain[depth].max(-gain[depth - 1]) < 0 {
            break;
        }
    }

    while depth > 0 {
        gain[depth - 1] = -std::cmp::max(-gain[depth - 1], gain[depth]);
        depth -= 1;
    }

    gain[0]
}

/// Thresholded SEE: returns `see(board, mv) >= threshold` while building only
/// as much of the swap list as the answer needs. The unwound `see` value is
/// `min(gain[d], -A[d + 1])` at each ply, so the test alternates between
/// `gain >= bound` and `gain <= bound`, flipping the bound's sign every ply.
fn see_ge(board: &Board, mv: Move, threshold: i32) -> bool {
    use crate::bitboard::{bishop_attacks, rook_attacks, KING_ATTACKS, KNIGHT_ATTACKS, PAWN_ATTACKERS};

    if mv.is_castle {
        return 0 >= threshold;
    }

    let moving = match board.squares[mv.from as usize] {
        Some(p) => p,
        None => return 0 >= threshold,
    };

    let mut occ = board.bb.occ_all();

    let captured = if mv.is_en_passant {
        let cap_sq = if moving.color == Color::White { mv.to - 8 } else { mv.to + 8 };
        occ &= !(1u64 << cap_sq);
        board.squares[cap_sq as usize]
    } else {
        board.squares[mv.to as usize]
    };
    let captured_value = captured.map(|c| piece_value(c.kind)).unwrap_or(0);

    occ &= !(1u64 << mv.from);
    occ |= 1u64 << mv.to;
    let placed_kind = mv.promotion.unwrap_or(moving.kind);

    let promo_delta = mv
        .promotion
        .map(|p| piece_value(p) - piece_value(PieceType::Pawn))
        .unwrap_or(0);

    let mut gain = [0i32; 32];
    let mut depth = 0usize;
    gain[0] = captured_value + promo_delta;

    if gain[0] < threshold {
        return false;
    }
    // `ge` selects the running bound: true tests `gain[depth] >= bound`,
    // false tests `gain[depth] <= bound`.
    let mut ge = false;
    let mut bound = -threshold;

    let pc = &board.bb.pieces;
    let t = mv.to as usize;
    let diag_sliders = pc[0][2] | pc[0][4] | pc[1][2] | pc[1][4];
    let ortho_sliders = pc[0][3] | pc[0][4] | pc[1][3] | pc[1][4];
    let mut attackers = (PAWN_ATTACKERS[0][t] & pc[0][0])
        | (PAWN_ATTACKERS[1][t] & pc[1][0])
        | (KNIGHT_ATTACKS[t] & (pc[0][1] | pc[1][1]))
        | (KING_ATTACKS[t] & (pc[0][5] | pc[1][5]))
        | (bishop_attacks(t, occ) & diag_sliders)
        | (rook_attacks(t, occ) & ortho_sliders);

    let mut side = board.side_to_move.opposite();
    let mut occupant_value = piece_value(placed_kind);

    loop {
        depth += 1;
        if depth >= gain.len() {
            return !ge;
        }

        attackers &= occ;
        let c = color_index(side);
        let mine = attackers & board.bb.occ[c];
        // No recapture: the last real gain entry is the final result, and it
        // already passed the check that switched to this ply's bound.
        if mine == 0 {
            return !ge;
        }

        let p = &pc[c];
        let (bit, kind) = if mine & p[0] != 0 {
            let b = mine & p[0];
            (b & b.wrapping_neg(), PieceType::Pawn)
        } else if mine & p[1] != 0 {
            let b = mine & p[1];
            (b & b.wrapping_neg(), PieceType::Knight)
        } else if mine & p[2] != 0 {
            (pick_slider(mine & p[2], t, SEE_BISHOP_ORDER), PieceType::Bishop)
        } else if mine & p[3] != 0 {
            (pick_slider(mine & p[3], t, SEE_ROOK_ORDER), PieceType::Rook)
        } else if mine & p[4] != 0 {
            (pick_slider(mine & p[4], t, SEE_QUEEN_ORDER), PieceType::Queen)
        } else {
            let b = mine & p[5];
            (b & b.wrapping_neg(), PieceType::King)
        };

        gain[depth] = occupant_value - gain[depth - 1];

        // Same early stop as `see`: the side to move would rather not
        // continue the exchange, so this gain entry is the final one.
        if gain[depth].max(-gain[depth - 1]) < 0 {
            return if ge { gain[depth] >= bound } else { gain[depth] <= bound };
        }
        if ge {
            if gain[depth] < bound {
                return false;
            }
        } else if gain[depth] <= bound {
            return true;
        }
        ge = !ge;
        bound = -bound;

        occ &= !bit;
        match kind {
            PieceType::Pawn | PieceType::Bishop => {
                attackers |= bishop_attacks(t, occ) & diag_sliders;
            }
            PieceType::Rook => attackers |= rook_attacks(t, occ) & ortho_sliders,
            PieceType::Queen | PieceType::King => {
                attackers |= (bishop_attacks(t, occ) & diag_sliders)
                    | (rook_attacks(t, occ) & ortho_sliders);
            }
            PieceType::Knight => {}
        }
        occupant_value = piece_value(kind);
        side = side.opposite();
    }
}

fn move_order_score(
    board: &Board,
    engine: &EngineState,
    mv: Move,
    tt_move: Option<Move>,
    counter_move: Option<Move>,
    prev_move: Option<Move>,
    killers: &[Option<Move>; 2],
    history: &HistoryTable,
    maps: &ThreatMaps,
) -> i32 {
    if Some(mv) == tt_move {
        return 2_000_000;
    }

    if is_capture_move(board, mv) {
        let see_score = see(board, mv);
        return 1_000_000 + see_score * 12;
    }

    if Some(mv) == killers[0] {
        return 900_000;
    }
    if Some(mv) == counter_move {
        return 850_000;
    }
    if Some(mv) == killers[1] {
        return 800_000;
    }

    let promo = mv
        .promotion
        .map(piece_value)
        .unwrap_or(0)
        .saturating_sub(piece_value(PieceType::Pawn));
    let castle = if mv.is_castle { 10 } else { 0 };
    let continuation = continuation_history_score(engine, board.side_to_move, prev_move, mv);
    let params = &engine.search_params;
    let threats = history_threats(maps, params);
    let bonus = params.threat_escape_bonus;
    let escape = threat_escape_bonus(board, maps, threatened_pieces(board, maps, bonus), mv, bonus);
    history_score(history, board.side_to_move, threats, mv) + continuation / 2 + promo + castle + escape
}

pub(crate) fn piece_value(kind: PieceType) -> i32 {
    match kind {
        PieceType::Pawn => 100,
        PieceType::Knight => 320,
        PieceType::Bishop => 330,
        PieceType::Rook => 500,
        PieceType::Queen => 900,
        PieceType::King => 20_000,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    /// The board with only the given [colour][kind] bitboards kept.
    fn bb_subset(bb: &crate::bitboard::BoardBB, keep: impl Fn(usize, usize) -> bool) -> crate::bitboard::BoardBB {
        let mut out = *bb;
        for c in 0..2 {
            for k in 0..6 {
                if !keep(c, k) {
                    out.pieces[c][k] = 0;
                }
            }
        }
        out
    }

    /// Each correction key depends on exactly its slice of the position.
    #[test]
    fn corr_keys_depend_only_on_their_slice() {
        let mut board = Board::new();
        board.set_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
        let bb = board.bb;
        let keys = corr_keys(&bb);
        let slices: [(usize, &dyn Fn(usize, usize) -> bool); CK_COUNT] = [
            (CK_PAWN, &|_, k| k == 0),
            (CK_NONPAWN[0], &|c, k| c == 0 && k != 0),
            (CK_NONPAWN[1], &|c, k| c == 1 && k != 0),
            (CK_MINOR, &|_, k| matches!(k, 1 | 2 | 5)),
        ];
        for (slot, keep) in slices {
            assert_eq!(keys[slot], corr_keys(&bb_subset(&bb, keep))[slot], "slot {slot}");
            // Removing any one piece of the slice changes the key.
            for c in 0..2 {
                for k in 0..6 {
                    if keep(c, k) && bb.pieces[c][k] != 0 {
                        let mut less = bb;
                        less.pieces[c][k] &= less.pieces[c][k] - 1;
                        assert_ne!(keys[slot], corr_keys(&less)[slot], "slot {slot} c {c} k {k}");
                    }
                }
            }
        }
    }

    /// Keys from the incrementally kept bitboards equal keys from scratch
    /// along random games rich in castling, en passant and promotions, after
    /// every make and every undo; and distinct pawn structures spread over
    /// the table.
    #[test]
    fn corr_keys_after_random_moves_match_from_scratch() {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/1P4P1/8/2pPp3/8/8/1p4p1/R3K2R w KQkq e6 0 1",
            "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ];
        let (mut castles, mut eps, mut promos) = (0, 0, 0);
        let mut rng = 0x1234_5678_9abc_def1u64;
        let mut legal = Vec::new();
        let mut pawn_structs = std::collections::HashMap::new();
        for fen in fens {
            for _ in 0..40 {
                let mut board = Board::new();
                board.set_fen(fen);
                let mut line: Vec<(Move, Undo, [u64; CK_COUNT])> = Vec::new();
                for _ in 0..80 {
                    board.generate_legal_moves(false, &mut legal);
                    if legal.is_empty() {
                        break;
                    }
                    let special: Vec<Move> = legal
                        .iter()
                        .copied()
                        .filter(|m| m.is_castle || m.is_en_passant || m.promotion.is_some())
                        .collect();
                    let r = crate::tt::splitmix64(&mut rng);
                    let mv = if !special.is_empty() && r % 3 == 0 {
                        special[(r >> 8) as usize % special.len()]
                    } else {
                        legal[(r >> 8) as usize % legal.len()]
                    };
                    castles += mv.is_castle as u32;
                    eps += mv.is_en_passant as u32;
                    promos += mv.promotion.is_some() as u32;
                    let before = corr_keys(&board.bb);
                    let undo = board.make_move(mv);
                    let keys = corr_keys(&board.bb);
                    assert_eq!(keys, corr_keys(&board.recompute_bb()), "after {mv:?} from {fen}");
                    let pawns = (board.bb.pieces[0][0], board.bb.pieces[1][0]);
                    pawn_structs.insert(pawns, CorrIdx::new(&board, Some(mv)).slots[CK_PAWN]);
                    line.push((mv, undo, before));
                }
                while let Some((mv, undo, before)) = line.pop() {
                    board.undo_move(mv, undo);
                    assert_eq!(corr_keys(&board.bb), before);
                    assert_eq!(before, corr_keys(&board.recompute_bb()));
                }
            }
        }
        assert!(castles > 0 && eps > 0 && promos > 0, "{castles} {eps} {promos}");
        // n structures into CORR_SIZE slots: expect about n - n^2 / (2 * size) distinct.
        let n = pawn_structs.len() as f64;
        let distinct = pawn_structs.values().collect::<std::collections::HashSet<_>>().len() as f64;
        let expected = CORR_SIZE as f64 * (1.0 - (-n / CORR_SIZE as f64).exp());
        assert!(n > 2000.0 && distinct > 0.97 * expected, "n {n} distinct {distinct} expected {expected}");
    }

    #[test]
    fn mate_beats_fifty_move_rule() {
        let mut board = Board::new();
        // Black is mated on the move that brings the halfmove clock to 100.
        board.set_fen("R5k1/5ppp/8/8/8/8/5PPP/6K1 b - - 100 80");
        assert_eq!(fifty_move_score(&mut board, 1), -MATE_SCORE + 1);
        // In check with a way out: still a 50-move draw.
        board.set_fen("R5k1/5pp1/8/8/8/8/5PPP/6K1 b - - 100 80");
        assert_eq!(fifty_move_score(&mut board, 1), 0);
        board.set_fen("6k1/5ppp/8/8/8/8/5PPP/R5K1 b - - 100 80");
        assert_eq!(fifty_move_score(&mut board, 1), 0);
    }

    #[test]
    fn insufficient_material_detector() {
        let check = |fen: &str, expected: bool| {
            let mut board = Board::new();
            board.set_fen(fen);
            assert_eq!(is_insufficient_material(&board), expected, "{}", fen);
        };
        // Dead draws.
        check("8/8/4k3/8/8/3K4/8/8 w - - 0 1", true); // K vs K
        check("8/8/4k3/8/8/3KN3/8/8 w - - 0 1", true); // KN vs K
        check("8/8/4k3/8/8/3K4/8/5b2 b - - 0 1", true); // KB vs K
        check("8/8/4k3/8/8/3KNN2/8/8 w - - 0 1", true); // KNN vs K
        check("8/8/2n1k3/8/8/3K4/8/4n3 b - - 0 1", true); // K vs KNN
        check("8/8/4k3/8/8/3K4/8/2B1b3 w - - 0 1", true); // KB vs KB, c1 and e1 both dark
        check("8/8/4kb2/8/8/3K4/8/2B5 w - - 0 1", true); // c1 dark, f6 dark
        // Not dead draws.
        check("8/8/4k3/8/8/3K4/8/2B2b2 w - - 0 1", false); // c1 dark vs f1 light: opposite bishops
        check("8/8/4k3/8/8/3KB3/4P3/8 w - - 0 1", false); // KBP vs K
        check("8/8/4k3/8/8/3KR3/8/8 w - - 0 1", false); // KR vs K
        check("8/8/4k3/8/8/3KQ3/8/8 w - - 0 1", false); // KQ vs K
        check("8/8/4k3/8/8/3KBN2/8/8 w - - 0 1", false); // KBN vs K
        check("8/8/4k3/8/8/3KBB2/8/8 w - - 0 1", false); // KBB vs K (opposite colours)
        check("8/8/4kn2/8/8/3KN3/8/8 w - - 0 1", false); // KN vs KN
        check("8/8/4kn2/8/8/3KB3/8/8 w - - 0 1", false); // KB vs KN
        check("8/8/4k3/8/8/3KNN2/4p3/8 w - - 0 1", false); // KNN vs KP
        check("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", false);
    }

    fn see_of(fen: &str, uci: &str) -> i32 {
        let mut board = Board::new();
        board.set_fen(fen);
        let mv = parse_uci_move(&mut board, uci).expect("legal move");
        let v = see(&board, mv);
        assert_eq!(v, see_reference::see(&board, mv), "bitboard vs reference SEE for {}", uci);
        v
    }

    #[test]
    fn see_bitboard_matches_reference() {
        let seeds = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r1bq1rk1/pppn1ppp/3bpn2/3p4/2PP4/2N1PN2/PPQ2PPP/R1B1KB1R w KQ - 2 8",
            "8/2p5/3p4/KP5r/1R3pk1/4P1p1/5P2/8 w - - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "1r1q1rk1/1b2bppp/p2p1n2/1pnPp3/4P3/1BN1BN1P/PP3PP1/R2Q1RK1 w - - 0 1",
            "3r1rk1/1b1q1ppp/p3pn2/1pbnN3/3P4/P1N1B1P1/1PQ1PPBP/2RR2K1 w - - 0 1",
        ];
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut board = Board::new();
        let mut legal = Vec::new();
        let mut moves = Vec::new();
        let mut positions = 0usize;
        let mut captures = 0usize;
        let mut quiets = 0usize;
        for i in 0..20_000 {
            board.set_fen(seeds[i % seeds.len()]);
            let plies = (next() % 60) as usize;
            for _ in 0..plies {
                board.generate_legal_moves(false, &mut legal);
                if legal.is_empty() {
                    break;
                }
                let idx = (next() as usize) % legal.len();
                let _ = board.make_move(legal[idx]);
            }
            positions += 1;
            // All pseudo-legal moves, quiet ones included: search calls see()
            // on a TT move, which may be pseudo-legal and/or quiet.
            moves.clear();
            generate_pseudo_moves(&board, false, &mut moves);
            for &mv in &moves {
                if is_capture_move(&board, mv) {
                    captures += 1;
                } else {
                    quiets += 1;
                }
                assert_eq!(
                    see(&board, mv),
                    see_reference::see(&board, mv),
                    "SEE mismatch for {} (iteration {}, seed {}, {} plies)",
                    move_to_uci(mv),
                    i,
                    i % seeds.len(),
                    plies
                );
            }
        }
        eprintln!(
            "see differential: {} positions, {} captures, {} quiet moves",
            positions, captures, quiets
        );
        assert!(positions == 20_000 && captures > 60_000, "captures {}", captures);
    }

    #[test]
    fn see_ge_matches_see_thresholds() {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r1bq1rk1/pppn1ppp/3bpn2/3p4/2PP4/2N1PN2/PPQ2PPP/R1B1KB1R w KQ - 2 8",
            "8/2p5/3p4/KP5r/1R3pk1/4P1p1/5P2/8 w - - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "1r1q1rk1/1b2bppp/p2p1n2/1pnPp3/4P3/1BN1BN1P/PP3PP1/R2Q1RK1 w - - 0 1",
            "3r1rk1/1b1q1ppp/p3pn2/1pbnN3/3P4/P1N1B1P1/1PQ1PPBP/2RR2K1 w - - 0 1",
            "r3k2r/1P4P1/8/2pPp3/8/8/1p4p1/R3K2R w KQkq e6 0 1",
            "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
        ];
        let mut board = Board::new();
        let mut legal = Vec::new();
        let mut moves = Vec::new();
        let mut rng = 0xDEAD_BEEF_CAFE_1234u64;
        let (mut checked, mut castles, mut eps, mut promos) = (0usize, 0, 0, 0);
        for (i, fen) in fens.iter().enumerate() {
            // The initial position guarantees castling, en passant and promotion
            // moves at least once; the random walks then vary the material.
            for walk in 0..=50 {
                board.set_fen(fen);
                if walk > 0 {
                    let plies = (crate::tt::splitmix64(&mut rng) % 70) as usize;
                    for _ in 0..plies {
                        board.generate_legal_moves(false, &mut legal);
                        if legal.is_empty() {
                            break;
                        }
                        let r = crate::tt::splitmix64(&mut rng);
                        let _ = board.make_move(legal[(r >> 8) as usize % legal.len()]);
                    }
                }
                moves.clear();
                generate_pseudo_moves(&board, false, &mut moves);
                for &mv in &moves {
                    castles += mv.is_castle as usize;
                    eps += mv.is_en_passant as usize;
                    promos += mv.promotion.is_some() as usize;
                    let v = see(&board, mv);
                    for t in (-2000..=2000).step_by(25) {
                        assert_eq!(
                            see_ge(&board, mv, t),
                            v >= t,
                            "SEE {v} vs threshold {t} for {} (fen {i}, walk {walk})",
                            move_to_uci(mv)
                        );
                    }
                    for t in v - 1..=v + 1 {
                        assert_eq!(
                            see_ge(&board, mv, t),
                            v >= t,
                            "SEE {v} vs threshold {t} for {} (fen {i}, walk {walk})",
                            move_to_uci(mv)
                        );
                    }
                    checked += 1;
                }
            }
        }
        assert!(checked > 10_000, "checked {checked}");
        assert!(castles > 0 && eps > 0 && promos > 0, "castles {castles} eps {eps} promos {promos}");
    }

    #[test]
    fn see_standard_values() {
        // Undefended NxQ wins the queen.
        assert_eq!(see_of("4k3/8/8/3q4/8/4N3/8/4K3 w - - 0 1", "e3d5"), 900);
        // Undefended PxP wins a pawn.
        assert_eq!(see_of("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1", "e4d5"), 100);
        // Pawn-defended PxP is an even trade.
        assert_eq!(see_of("4k3/8/2p5/3p4/4P3/8/8/4K3 w - - 0 1", "e4d5"), 0);
        // QxP defended by a pawn loses the queen for a pawn.
        assert_eq!(see_of("4k3/8/2p5/3p4/8/8/3Q4/4K3 w - - 0 1", "d2d5"), -800);
        // NxB defended by a pawn: wins B, loses N.
        assert_eq!(see_of("4k3/8/2p5/3b4/8/4N3/8/4K3 w - - 0 1", "e3d5"), 10);
    }

    #[test]
    fn see_xray_recapture() {
        // RxP defended by a rook: loses the exchange without backup...
        assert_eq!(see_of("3rk3/8/8/3p4/8/8/3R4/4K3 w - - 0 1", "d2d5"), -400);
        // ...but a second rook behind the first (x-ray) recaptures.
        assert_eq!(see_of("3rk3/8/8/3p4/8/8/3R4/3RK3 w - - 0 1", "d2d5"), 100);
        // Black x-ray too (rooks d8+d7 vs d2+d1): R takes P, RxR, RxR, RxR.
        assert_eq!(see_of("3rk3/3r4/8/3p4/8/8/3R4/3RK3 w - - 0 1", "d2d5"), -400);
    }

    #[test]
    fn see_en_passant_and_promotion() {
        assert_eq!(see_of("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6"), 100);
        // Undefended capture-promotion: rook + (queen - pawn).
        assert_eq!(see_of("r3k3/1P6/8/8/8/8/8/4K3 w - - 0 1", "b7a8q"), 1300);
        // Defended capture-promotion: wins rook + promo, loses the new queen.
        assert_eq!(see_of("r3k3/1Pn5/8/8/8/8/8/4K3 w - - 0 1", "b7a8q"), 400);
    }

    #[test]
    fn see_quiet_move_into_pawn_attack_loses_the_piece() {
        // Qd1-d5 walks into the e6 pawn's attack.
        let fen = "4k3/8/4p3/8/8/8/8/3QK3 w - - 0 1";
        assert_eq!(see_of(fen, "d1d5"), -piece_value(PieceType::Queen));
    }

    #[test]
    fn see_safe_quiet_move_is_zero() {
        let fen = "4k3/8/4p3/8/8/8/8/3QK3 w - - 0 1";
        assert_eq!(see_of(fen, "d1d2"), 0);
    }

    #[test]
    fn see_quiet_move_to_defended_square_counts_recapture() {
        // Nb1-c3 is attacked by the b4 pawn but defended by the b2 pawn:
        // pawn takes knight, pawn retakes => -N + P.
        let fen = "4k3/8/8/8/1p6/8/1P6/1N2K3 w - - 0 1";
        assert_eq!(
            see_of(fen, "b1c3"),
            piece_value(PieceType::Pawn) - piece_value(PieceType::Knight)
        );
    }

    #[test]
    fn see_quiet_promotion_and_castling() {
        // Undefended push-promotion gains queen - pawn.
        assert_eq!(see_of("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q"), 800);
        // Rook on b8 takes the new queen: only the pawn is lost.
        assert_eq!(see_of("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q"), -100);
        // Castling is never scored.
        assert_eq!(see_of("4k3/8/8/8/8/8/8/4K2R w K - 0 1", "e1g1"), 0);
    }

    #[test]
    fn see_capture_values_unchanged_by_quiet_support() {
        // Undefended QxP wins a pawn; pawn-defended QxP loses Q for P.
        assert_eq!(see_of("4k3/8/4p3/8/8/8/8/4QK2 w - - 0 1", "e1e6"), 100);
        assert_eq!(see_of("4k3/3p4/4p3/8/8/8/8/4QK2 w - - 0 1", "e1e6"), -800);
    }

    #[test]
    fn see_king_as_last_attacker() {
        // Pawn defended only by the king: K recaptures the knight.
        assert_eq!(see_of("8/8/4k3/3p4/8/4N3/8/4K3 w - - 0 1", "e3d5"), -220);
        // With a bishop also covering d5 the king cannot recapture.
        assert_eq!(see_of("8/8/4k3/3p4/8/4N3/B7/4K3 w - - 0 1", "e3d5"), 100);
    }

    #[test]
    fn quiescence_checkmate_score_is_ply_aware() {
        thread::Builder::new()
            .stack_size(8 * 1024 * 1024)
            .spawn(|| {
                let mut board = Board::new();
                board.set_fen("7k/6Q1/5K2/8/8/8/8/8 b - - 0 1");

                let mut engine = EngineState::new();
                let key = board_hash(&board, &engine.zobrist);
                let mut rep_stack = vec![key];
                let mut search = Search::new(None);

                let score = quiescence(
                    &mut board,
                    -INF,
                    INF,
                    &mut search,
                    &mut engine,
                    &mut rep_stack,
                    key,
                    3,
                    None,
                    None,
                );

                assert_eq!(score, -MATE_SCORE + 3);
            })
            .unwrap()
            .join()
            .unwrap();
    }

    /// qsearch's move set holds a quiet queen promotion (not the under-
    /// promotions) and finds it: stand pat alone would miss the queen.
    #[test]
    fn quiescence_searches_quiet_queen_promotions() {
        thread::Builder::new()
            .stack_size(8 * 1024 * 1024)
            .spawn(|| {
                let mut board = Board::new();
                board.set_fen("8/4P1k1/8/8/8/8/8/4K3 w - - 0 1");
                let mut moves = Vec::new();
                board.generate_legal_moves(true, &mut moves);
                let promos: Vec<_> = moves.iter().map(|m| (m.from, m.to, m.promotion)).collect();
                assert_eq!(promos, vec![(52, 60, Some(PieceType::Queen))]);

                let mut engine = EngineState::new();
                let key = board_hash(&board, &engine.zobrist);
                let mut rep_stack = vec![key];
                let mut search = Search::new(None);
                let score = quiescence(
                    &mut board,
                    -INF,
                    INF,
                    &mut search,
                    &mut engine,
                    &mut rep_stack,
                    key,
                    0,
                    None,
                    None,
                );
                assert!(score > 600, "qsearch score {score}");
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn quiescence_tt_probe_is_ply_aware_for_mates() {
        thread::Builder::new()
            .stack_size(8 * 1024 * 1024)
            .spawn(|| {
                let mut board = Board::new();
                board.set_fen("7k/6Q1/5K2/8/8/8/8/8 b - - 0 1");

                let mut engine = EngineState::new();
                let key = board_hash(&board, &engine.zobrist);
                engine.tt.store(
                    key,
                    0,
                    score_to_tt(-MATE_SCORE + 5, 5),
                    None,
                    Bound::Exact,
                    None,
                );

                let mut rep_stack = vec![key];
                let mut search = Search::new(None);
                let score = quiescence(
                    &mut board,
                    -INF,
                    INF,
                    &mut search,
                    &mut engine,
                    &mut rep_stack,
                    key,
                    5,
                    None,
                    None,
                );

                assert_eq!(score, -MATE_SCORE + 5);
            })
            .unwrap()
            .join()
            .unwrap();
    }

    /// Score of capture `from`->`to` in `fen`, with the SEE it was scored from.
    fn capture_see_and_score(fen: &str, from: u8, to: u8) -> (i32, i32) {
        let mut board = Board::new();
        board.set_fen(fen);
        let mut moves = Vec::new();
        board.generate_legal_moves(true, &mut moves);
        let mv = *moves
            .iter()
            .find(|m| m.from == from && m.to == to)
            .unwrap_or_else(|| panic!("no capture {from}->{to} in {fen}"));
        let see_score = see(&board, mv);
        let score = capture_stage_score_from_see(&board, mv, see_score);
        (see_score, score)
    }

    /// Winning captures are ordered by victim value, not by SEE margin: an
    /// even queen trade outranks winning a pawn outright. Losing captures stay
    /// ordered by how close the trade is to equal.
    #[test]
    fn capture_ordering_prefers_the_dearest_victim_among_winning_captures() {
        // Qd1xd5 (0 after ...exd5) vs f2xg3 (+100, that pawn hangs).
        let fen = "4k3/8/4p3/3q4/8/6p1/5P2/3QK3 w - - 0 1";
        let (queen_see, queen_score) = capture_see_and_score(fen, 3, 35);
        let (pawn_see, pawn_score) = capture_see_and_score(fen, 13, 22);
        assert_eq!((queen_see, pawn_see), (0, 100));
        assert!(queen_score > pawn_score, "{queen_score} vs {pawn_score}");

        // Nf3xg5 (-220 after ...hxg5) vs Ra1xa5 (-400 after ...bxa5).
        let fen = "4k3/8/1p5p/p5p1/8/5N2/8/R3K3 w - - 0 1";
        let (knight_see, knight_score) = capture_see_and_score(fen, 21, 38);
        let (rook_see, rook_score) = capture_see_and_score(fen, 0, 32);
        assert_eq!((knight_see, rook_see), (-220, -400));
        assert!(knight_score > rook_score, "{knight_score} vs {rook_score}");
    }
}
