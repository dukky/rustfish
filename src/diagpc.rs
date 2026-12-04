//! Diagnostic counters (not for merge): where nodes go, per mechanism.
//! Cumulative; dumped as JSON to $RF_DIAG after every `go`. Single-thread use.
//! RF_VERIFY=N (N > 0): sample 1/N prune decisions and search them for real.
use std::sync::atomic::{AtomicI64, AtomicU64, AtomicU8, Ordering::Relaxed};

pub const DB: usize = 12; // depth buckets: 0,1,2,3,4,5,6,7,8,9-10,11-13,14+
pub const NT: usize = 4; // PV, CUT, ALL, SE-verification
pub const XR: usize = 12; // exit reasons
pub const MECH: usize = 10; // subtree node shares
pub const PK: usize = 10; // prune kinds
pub const RB: usize = 6; // LMR reduction buckets 0..5+
pub const ST: usize = 5; // stages Tt, GoodCapture, PriorityQuiet, Quiet, BadCapture

macro_rules! arr { ($n:expr) => { [const { AtomicU64::new(0) }; $n] } }

pub static NODE: [AtomicU64; DB * NT] = arr!(DB * NT);
pub static EXIT: [AtomicU64; DB * NT * XR] = arr!(DB * NT * XR);
pub static SUB: [AtomicU64; MECH] = arr!(MECH);
pub static QS: [AtomicU64; 8] = arr!(8);
// per depth bucket: [tries, cuts]
pub static NMP: [AtomicU64; DB * 2] = arr!(DB * 2);
// per depth bucket: [tries(node), moves, qs pass, cuts]
pub static PC: [AtomicU64; DB * 4] = arr!(DB * 4);
// per depth bucket: [tries, singular, multicut, negext]
pub static SE: [AtomicU64; DB * 4] = arr!(DB * 4);
// per (db, nt 0..3, rbucket): [searched, research, research_still_above, cut]
pub static LMR: [AtomicU64; DB * 3 * RB * 4] = arr!(DB * 3 * RB * 4);
// per (db, prune kind): [pruned, sampled, errors(raises alpha / fails beta), big errors]
pub static PR: [AtomicU64; PK * DB * 4] = arr!(PK * DB * 4);
// per (db, stage) at idx > 0 searched moves: [searched, cut, subtree nodes]
pub static STG: [AtomicU64; DB * ST * 3] = arr!(DB * ST * 3);
// per (db, nt): [nodes with a move loop, moves searched]
pub static MV: [AtomicU64; DB * 3 * 2] = arr!(DB * 3 * 2);
// static eval - result at fail-low ALL nodes, per db: [n, sum(se - best) clipped]
pub static FL: [AtomicI64; DB * 2] = [const { AtomicI64::new(0) }; DB * 2];

// Late reduced quiets: per (dbk 3, nt 2, feature 5, bucket 6): [searched, raised alpha finally, reduced search raised]
pub const NF: usize = 5;
pub const NBK: usize = 6;
pub static LF: [AtomicU64; 3 * 2 * NF * NBK * 3] = arr!(3 * 2 * NF * NBK * 3);
pub static CUTCNT: [AtomicU64; 258] = [const { AtomicU64::new(0) }; 258];
pub static RED: [AtomicU64; 258] = [const { AtomicU64::new(0) }; 258];
pub fn lf(depth: i32, nt: usize, feats: &[usize; NF], raised: bool, red_raised: bool) {
    if nt > 2 || nt == 0 {
        return;
    }
    let k = match depth {
        ..=5 => 0,
        6..=8 => 1,
        _ => 2,
    };
    for (f, &b) in feats.iter().enumerate() {
        let i = (((k * 2 + (nt - 1)) * NF + f) * NBK + b.min(NBK - 1)) * 3;
        add(&LF, i, 1);
        if raised {
            add(&LF, i + 1, 1);
        }
        if red_raised {
            add(&LF, i + 2, 1);
        }
    }
}

// Margin buckets: (kind 0 nmp / 1 razor, dbk 3, nt CUT/ALL, slack 8): [tries, cuts, sampled, err]
pub static MB: [AtomicU64; 2 * 3 * 2 * 8 * 4] = arr!(2 * 3 * 2 * 8 * 4);
pub fn mbi(kind: usize, depth: i32, nt: usize, slack_bucket: i32) -> usize {
    let k = match depth {
        ..=2 => 0,
        3..=5 => 1,
        _ => 2,
    };
    let t = if nt == 1 { 0 } else { 1 };
    (((kind * 3 + k) * 2 + t) * 8 + slack_bucket.clamp(0, 7) as usize) * 4
}

static KNOBS:[AtomicI64; 8] = [const { AtomicI64::new(i64::MIN) }; 8];
/// Counterfactual knob RF_K<i> (env), `def` when unset.
#[inline]
pub fn knob(i: usize, def: i32) -> i32 {
    let v = KNOBS[i].load(Relaxed);
    if v != i64::MIN {
        return v as i32;
    }
    let v = std::env::var(format!("RF_K{i}")).ok().and_then(|s| s.parse().ok()).unwrap_or(def);
    KNOBS[i].store(v as i64, Relaxed);
    v
}

pub static NOPRUNE: [AtomicU8; 256] = [const { AtomicU8::new(0) }; 256];
pub static VERIFYING: AtomicU64 = AtomicU64::new(0);
static RATE: AtomicU64 = AtomicU64::new(u64::MAX);

pub const X_TT: usize = 0;
pub const X_RAZOR: usize = 1;
pub const X_RFP: usize = 2;
pub const X_NMP: usize = 3;
pub const X_PC: usize = 4;
pub const X_MC: usize = 5;
pub const X_FH0: usize = 6;
pub const X_FHL: usize = 7;
pub const X_FL: usize = 8;
pub const X_EX: usize = 9;
pub const X_OTHER: usize = 10;
pub const X_QS: usize = 11; // depth <= 0 hand-off

pub const M_NMP: usize = 0;
pub const M_PCQ: usize = 1;
pub const M_PCS: usize = 2;
pub const M_SEV: usize = 3;
pub const M_FIRST: usize = 4;
pub const M_LMR1: usize = 5;
pub const M_LMRRS: usize = 6;
pub const M_NORED: usize = 7;
pub const M_PVSRS: usize = 8;
pub const M_VERIFY: usize = 9;

pub const P_LMP: usize = 0;
pub const P_FUT: usize = 1;
pub const P_SEEQ: usize = 2;
pub const P_SEEC: usize = 3;
pub const P_RAZOR: usize = 4;
pub const P_RFP: usize = 5;
pub const P_NMP: usize = 6;
pub const P_PC: usize = 7;
pub const P_LMR: usize = 8; // reduced search failed low: would full depth raise alpha?

pub const NP_RAZOR: u8 = 1;
pub const NP_RFP: u8 = 2;
pub const NP_NMP: u8 = 4;
pub const NP_PC: u8 = 8;

#[inline]
pub fn db(d: i32) -> usize {
    match d {
        ..=0 => 0,
        1..=8 => d as usize,
        9..=10 => 9,
        11..=13 => 10,
        _ => 11,
    }
}
#[inline]
pub fn add(a: &[AtomicU64], i: usize, v: u64) {
    a[i].fetch_add(v, Relaxed);
}
pub fn rate() -> u64 {
    let r = RATE.load(Relaxed);
    if r != u64::MAX {
        return r;
    }
    let v = std::env::var("RF_VERIFY").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    RATE.store(v, Relaxed);
    v
}
/// Sample this decision for verification?
#[inline]
pub fn sample(key: u64, salt: u64) -> bool {
    let r = rate();
    if r == 0 || VERIFYING.load(Relaxed) > 0 {
        return false;
    }
    let h = (key ^ salt.wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    (h >> 40) % r == 0
}
pub fn prune(kind: usize, depth: i32) {
    add(&PR, (kind * DB + db(depth)) * 4, 1);
}
pub fn verified(kind: usize, depth: i32, err: bool, big: bool) {
    let b = (kind * DB + db(depth)) * 4;
    add(&PR, b + 1, 1);
    if err {
        add(&PR, b + 2, 1);
    }
    if big {
        add(&PR, b + 3, 1);
    }
}
pub fn exit(depth: i32, nt: usize, r: usize) {
    add(&EXIT, (db(depth) * NT + nt) * XR + r, 1);
}
pub fn rb(r: i32) -> usize {
    (r.max(0) as usize).min(RB - 1)
}

fn dump_arr(out: &mut String, name: &str, a: &[AtomicU64]) {
    out.push_str(&format!("\"{name}\":["));
    for (i, x) in a.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&x.load(Relaxed).to_string());
    }
    out.push_str("],");
}
pub fn dump() {
    let Ok(path) = std::env::var("RF_DIAG") else { return };
    let mut s = String::from("{");
    dump_arr(&mut s, "node", &NODE);
    dump_arr(&mut s, "exit", &EXIT);
    dump_arr(&mut s, "sub", &SUB);
    dump_arr(&mut s, "qs", &QS);
    dump_arr(&mut s, "nmp", &NMP);
    dump_arr(&mut s, "pc", &PC);
    dump_arr(&mut s, "se", &SE);
    dump_arr(&mut s, "lmr", &LMR);
    dump_arr(&mut s, "pr", &PR);
    dump_arr(&mut s, "stg", &STG);
    dump_arr(&mut s, "mv", &MV);
    dump_arr(&mut s, "lf", &LF);
    dump_arr(&mut s, "mb", &MB);
    s.push_str("\"fl\":[");
    for (i, x) in FL.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&x.load(Relaxed).to_string());
    }
    s.push_str("]}");
    let tmp = format!("{path}.tmp");
    if std::fs::write(&tmp, s).is_ok() {
        let _ = std::fs::rename(&tmp, &path);
    }
}
