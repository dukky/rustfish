//! NNUE trainer for rustfish (v2).
//!
//! Trains `(KB*768 -> H) x 2 -> B` SCReLU networks (B = output buckets by
//! piece count, KB = king (input) buckets from `--king-buckets`; KB = B = 1
//! is the layout `src/nnue.rs` runs today) from datagen output. Std only,
//! like the engine.
//!
//! King buckets: each perspective's features live in the block of its own
//! king's bucket (`feature = bucket*768 + side*384 + kind*64 + sq`, squares
//! in the perspective's orientation); mirrored layouts also flip every file
//! (`sq ^ 7`) for a perspective whose king is on files e-h. The layouts and
//! their names match `KingLayout` in `src/nnue.rs`. `--init` from a
//! one-bucket net copies its 768 rows into every bucket.
//!
//! Factoriser (`--factorise`, bucketed layouts only): training also keeps a
//! shared 768 x H block `F`, stored after the net's params in the training
//! vector (and checkpoints). Every bucket's effective row is
//! `clamp(W[kb][f] + F[f], +-1.98)`; `F` gets the sum of all buckets'
//! gradients for feature `f`. Exported nets (per epoch and final) hold the
//! merged rows, so the file format and the engine are unchanged. From
//! scratch `W = 0` and `F` = the one-bucket init (same RNG draws as a KB=1
//! net); `--init` from a one-bucket net sets `F` = its rows, `W = 0`, so
//! the start is exactly that net (mirrored layouts: only for an m1 net).
//!
//! `--ft-clip c` (default: CLIP = 1.98, unchanged): every exported FT
//! weight is kept in +-c, so `c = 127/QA` gives an FT that the engine can
//! store as i8 (`FtStore=i8`); FT biases and the rest stay as before.
//! Without the factoriser the FT weights simply clamp to +-c in AdamW. With
//! it the box is on the effective (exported) weight `W + F`: `F` clamps to
//! +-c, and after each AdamW step each bucket's `W` is projected to
//! `clamp(W + F, +-c) - F` (|W| <= 2c), so the forward, the training state
//! and the export agree and no `W + F` drifts outside the box (a dead zone
//! with no gradient). `--init` / `--resume` starts are projected the same
//! way (`clip_ft`). Not supported with `NNUE_PAIR` (CUDA).
//!
//! `--keep-best` (needs `--val`): `<out>` is the epoch with the lowest
//! quantised val loss, the start net included, instead of the last one.
//!
//! `--wd-active-only` (default on when KB > 1, `--no-wd-active-only` turns
//! it off): AdamW weight decay on the bucketed FT rows (`W`) only for rows
//! whose feature occurs in the batch, so rarely hit buckets are not shrunk
//! toward zero. `F`, the biases and output weights decay as before.
//!
//! Pipeline:
//!
//! ```text
//! gunzip -c datagen-s9-n8000.gz | nnue-trainer convert - s9.bin   # text -> 32-byte records
//! nnue-trainer shuffle --out pool.bin s4.bin s5.bin s9.bin         # one global shuffle
//! nnue-trainer train --data pool.bin --val val.bin --out net.bin --hidden 256 --epochs 20
//! nnue-trainer eval --net net/nnue.bin --val val.bin              # same metric for any i16 net
//! ```
//!
//! Training runs in float with the standard quantisation scheme: feature
//! weights/biases are exported as `round(x * QA)`, output weights as
//! `round(x * QB)`, output bias as `round(x * QA * QB)`. Every parameter is
//! clipped to +-1.98 while training, so output weights export to |w| <= 127
//! (the engine's fast i32 SIMD path) and accumulators cannot overflow i16.
//!
//! Net output `o` is in units of `eval / SCALE`: the engine computes
//! `eval_cp = SCALE * (sum screlu(acc) * w + b)`, the loss is
//! `(sigmoid(o) - target)^2` with
//! `target = lambda * wdl + (1 - lambda) * sigmoid(score_cp / SCALE)`.

pub mod batch;
pub mod packed;
mod simd;
pub mod stream;

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const INPUTS: usize = 768;
const QA: f32 = 255.0;
const QB: f32 = 64.0;
const SCALE: f32 = 400.0;
pub const CLIP: f32 = 1.98;
pub const REC: usize = 32;
const CKPT_MAGIC: &[u8; 8] = b"RFNNT2\0\0";

/// Packed position: occupancy (8), piece nibbles in square order (16),
/// score cp White POV i16 (2), result 0/1/2 = Black win/draw/White win (1),
/// side to move 0 = White (1), padding (4).
pub type Rec = [u8; REC];

// ---------------------------------------------------------------- king buckets

/// A king-bucket layout: bucket per king square (perspective-relative,
/// a1 = 0) and horizontal mirroring. Identical to `src/nnue.rs`.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct KingLayout {
    pub name: &'static str,
    pub buckets: [u8; 64],
    pub mirror: bool,
}

/// Rank-major half-board (files a-d, rank 1 first) -> left-right symmetric table.
const fn mirrored(half: [u8; 32]) -> [u8; 64] {
    let mut t = [0u8; 64];
    let mut i = 0;
    while i < 32 {
        let (r, f) = (i / 4, i % 4);
        t[r * 8 + f] = half[i];
        t[r * 8 + 7 - f] = half[i];
        i += 1;
    }
    t
}

/// Index = layout id stored in checkpoints (0 = `none`, the original net).
#[rustfmt::skip]
const LAYOUTS: [KingLayout; 6] = [
    KingLayout { name: "none", buckets: [0; 64], mirror: false },
    KingLayout { name: "m1", buckets: [0; 64], mirror: true },
    KingLayout {
        name: "kb4",
        buckets: [
            0, 0, 0, 0, 1, 1, 1, 1,
            2, 2, 2, 2, 2, 2, 2, 2,
            3, 3, 3, 3, 3, 3, 3, 3,
            3, 3, 3, 3, 3, 3, 3, 3,
            3, 3, 3, 3, 3, 3, 3, 3,
            3, 3, 3, 3, 3, 3, 3, 3,
            3, 3, 3, 3, 3, 3, 3, 3,
            3, 3, 3, 3, 3, 3, 3, 3,
        ],
        mirror: false,
    },
    KingLayout {
        name: "kb4m",
        buckets: mirrored([
            0, 0, 1, 1,
            2, 2, 2, 2,
            3, 3, 3, 3,
            3, 3, 3, 3,
            3, 3, 3, 3,
            3, 3, 3, 3,
            3, 3, 3, 3,
            3, 3, 3, 3,
        ]),
        mirror: true,
    },
    KingLayout {
        name: "kb8m",
        buckets: mirrored([
            0, 1, 2, 3,
            4, 4, 5, 5,
            6, 6, 6, 6,
            6, 6, 6, 6,
            7, 7, 7, 7,
            7, 7, 7, 7,
            7, 7, 7, 7,
            7, 7, 7, 7,
        ]),
        mirror: true,
    },
    // Sixteen buckets with mirroring (`kb16m`): kb8m refined where kings
    // spend their time. Back rank and second rank one bucket per file
    // (castled / uncastled / walked-up kings), ranks 3, 4 and 5 split into
    // edge (files a-b) and centre (c-d), rank 6 one, ranks 7-8 one. Shares
    // of king squares (both perspectives, val-g12): rank 1 49%, rank 2 23%,
    // rank 3 12%, rank 4 7%, rank 5 4%, ranks 6-8 5%; positions with <= 12
    // pieces put 38% of kings on ranks 3-4.
    KingLayout {
        name: "kb16m",
        buckets: mirrored([
             0,  1,  2,  3,
             4,  5,  6,  7,
             8,  8,  9,  9,
            10, 10, 11, 11,
            12, 12, 13, 13,
            14, 14, 14, 14,
            15, 15, 15, 15,
            15, 15, 15, 15,
        ]),
        mirror: true,
    },
];

impl KingLayout {
    fn by_name(name: &str) -> &'static KingLayout {
        LAYOUTS.iter().find(|l| l.name == name).unwrap_or_else(|| {
            let names: Vec<_> = LAYOUTS.iter().map(|l| l.name).collect();
            panic!("unknown --king-buckets {name} (one of {})", names.join(", "))
        })
    }
    fn id(&self) -> usize {
        LAYOUTS.iter().position(|l| l == self).unwrap()
    }
    pub fn kb(&self) -> usize {
        *self.buckets.iter().max().unwrap() as usize + 1
    }
    /// Feature offset and square xor for a perspective whose own king is on
    /// `ksq_rel` (already in the perspective's orientation).
    #[inline]
    fn ctx(&self, ksq_rel: u16) -> (u16, u16) {
        let flip = if self.mirror && ksq_rel & 7 >= 4 { 7 } else { 0 };
        (self.buckets[ksq_rel as usize] as u16 * INPUTS as u16, flip)
    }
}

const NO_BUCKETS: &KingLayout = &LAYOUTS[0];

// ---------------------------------------------------------------- utilities

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        ((self.next_u64() >> 32) * n as u64 >> 32) as usize
    }
    fn uniform(&mut self, a: f32) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * a
    }
}

fn shuffle<T>(v: &mut [T], rng: &mut Rng) {
    for i in (1..v.len()).rev() {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        v.swap(i, j);
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn read_recs(path: &Path) -> Vec<Rec> {
    let mut bytes = Vec::new();
    File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())).read_to_end(&mut bytes).unwrap();
    assert!(bytes.len() % REC == 0, "{} is not a record file", path.display());
    bytes.chunks_exact(REC).map(|c| c.try_into().unwrap()).collect()
}

/// The first `n` records of a record file.
fn read_recs_n(path: &Path, n: usize) -> Vec<Rec> {
    let mut bytes = Vec::new();
    let f = File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    f.take((n * REC) as u64).read_to_end(&mut bytes).unwrap();
    bytes.chunks_exact(REC).map(|c| c.try_into().unwrap()).collect()
}

fn threads_default() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

// ---------------------------------------------------------------- encoding

/// `<FEN> | <score_cp White POV> | <result White POV>` -> record.
fn encode(line: &str) -> Option<Rec> {
    let mut parts = line.split('|');
    let fen = parts.next()?.trim();
    let score: f32 = parts.next()?.trim().parse().ok()?;
    let result: f32 = parts.next()?.trim().parse().ok()?;
    let mut fields = fen.split_whitespace();
    let board = fields.next()?;
    let stm = match fields.next()? {
        "w" => 0u8,
        "b" => 1,
        _ => return None,
    };
    let mut squares = [0xFFu8; 64];
    let (mut rank, mut file) = (7i32, 0i32);
    for c in board.chars() {
        match c {
            '/' => {
                rank -= 1;
                file = 0;
            }
            '1'..='8' => file += c as i32 - '0' as i32,
            _ => {
                let kind = "pnbrqk".find(c.to_ascii_lowercase())? as u8;
                let black = c.is_ascii_lowercase() as u8;
                if !(0..8).contains(&rank) || !(0..8).contains(&file) {
                    return None;
                }
                squares[(rank * 8 + file) as usize] = black << 3 | kind;
                file += 1;
            }
        }
    }
    let mut rec = [0u8; REC];
    let mut occ = 0u64;
    let mut n = 0usize;
    for (sq, &p) in squares.iter().enumerate() {
        if p != 0xFF {
            if n >= 32 {
                return None;
            }
            occ |= 1 << sq;
            rec[8 + n / 2] |= p << (4 * (n & 1));
            n += 1;
        }
    }
    rec[..8].copy_from_slice(&occ.to_le_bytes());
    let s = score.round().clamp(-32000.0, 32000.0) as i16;
    rec[24..26].copy_from_slice(&s.to_le_bytes());
    rec[26] = if result == 1.0 {
        2
    } else if result == 0.5 {
        1
    } else if result == 0.0 {
        0
    } else {
        return None;
    };
    rec[27] = stm;
    Some(rec)
}

/// Both perspectives' active features: index 0 = side to move.
#[derive(Clone, Copy)]
pub struct Sample {
    /// Feature indices per perspective (0 = side to move), `n` of each.
    pub f: [[u16; 32]; 2],
    pub n: usize,
    /// Output bucket.
    pub bucket: usize,
    pub target: f32,
}

/// Output (material) bucket of a position with `n` pieces (kings included).
#[inline]
pub fn out_bucket(n: usize, buckets: usize) -> usize {
    if buckets == 1 { 0 } else { ((n.saturating_sub(2)) * buckets / 32).min(buckets - 1) }
}

/// How strongly a record's stored score contradicts its game result:
/// `|result - sigmoid(score / SCALE)|` in [0, 1] (the same from either
/// side's point of view, so White POV is used as stored).
#[inline]
pub fn wdl_disagreement(r: &Rec) -> f32 {
    let score = i16::from_le_bytes([r[24], r[25]]) as f32;
    (r[26] as f32 / 2.0 - sigmoid(score / SCALE)).abs()
}

/// `--wdl-skip s`: probability of dropping a record, `s * d^3` with `d` its
/// `wdl_disagreement` (clamped to [0, 1]). The cube keeps ordinary
/// disagreement (a level score in a decided game, d ~ 0.5: s/8) mostly in
/// and drops confident scores the game refuted (d -> 1: up to s).
#[inline]
pub fn wdl_skip_prob(r: &Rec, strength: f32) -> f32 {
    let d = wdl_disagreement(r);
    (strength * d * d * d).clamp(0.0, 1.0)
}

// ---------------------------------------------------------------- loss selection

/// `--loss-select`: cells of the online data selection, from record fields
/// only (free to compute in the loader): output bucket of 8 (phase) x
/// |stored score| bin x result vs score sign (agree, draw, disagree).
pub const SEL_CELLS: usize = 8 * 7 * 3;

/// Selection cell of a record (see `SEL_CELLS`).
#[inline]
pub fn sel_cell(r: &Rec) -> usize {
    let pieces = u64::from_le_bytes(r[..8].try_into().unwrap()).count_ones() as usize;
    let score = i16::from_le_bytes([r[24], r[25]]) as i32;
    let a = score.unsigned_abs();
    let sb = [50u32, 150, 300, 600, 1200, 10000].iter().position(|&t| a < t).unwrap_or(6);
    let rel = match (r[26], score.signum()) {
        (1, _) => 1,
        (2, 1) | (0, -1) => 0,
        _ => 2,
    };
    out_bucket(pieces, 8) * 21 + sb * 3 + rel
}

/// `--loss-select DROP[,FLOOR[,ALPHA]]` settings.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SelCfg {
    /// Target fraction of the (post `--wdl-skip`) stream to drop.
    pub drop: f32,
    /// Minimum keep probability of any cell (easy cells stay represented).
    pub floor: f32,
    /// keep = clamp((cell mean loss / r)^alpha, floor, 1).
    pub alpha: f32,
    /// Training progress in [0, 1] from which selection is on (curriculum
    /// arm: full data first, selected data last); `--loss-select-from`.
    pub from: f32,
}

impl SelCfg {
    pub fn parse(s: &str) -> Self {
        let v: Vec<f32> = s.split(',').map(|x| x.parse().unwrap_or_else(|_| panic!("--loss-select: bad number {x}"))).collect();
        let c = SelCfg { drop: v[0], floor: *v.get(1).unwrap_or(&0.1), alpha: *v.get(2).unwrap_or(&1.0), from: 0.0 };
        assert!(v.len() <= 3, "--loss-select DROP[,FLOOR[,ALPHA]]");
        assert!((0.0..1.0).contains(&c.drop) && (0.0..=1.0).contains(&c.floor) && c.alpha > 0.0, "--loss-select: DROP in [0, 1), FLOOR in [0, 1], ALPHA > 0");
        c
    }
}

/// Keep probabilities `clamp((loss_c / r)^alpha, floor, 1)` with `r` chosen
/// so the expected kept fraction `sum mass_c keep_c / sum mass_c` is
/// `1 - drop` (all `floor` if that is above it). `None` loss = unknown cell:
/// kept with probability 1 and counted as kept.
pub fn solve_keep(mass: &[f64], loss: &[Option<f64>], c: &SelCfg) -> Vec<f32> {
    let total: f64 = mass.iter().sum();
    let keep_at = |r: f64| -> Vec<f32> {
        loss.iter().map(|l| l.map_or(1.0, |l| ((l / r).powf(c.alpha as f64) as f32).clamp(c.floor, 1.0))).collect()
    };
    if total <= 0.0 || c.drop <= 0.0 {
        return vec![1.0; mass.len()];
    }
    let frac = |k: &[f32]| mass.iter().zip(k).map(|(m, k)| m * *k as f64).sum::<f64>() / total;
    let target = 1.0 - c.drop as f64;
    let (mut lo, mut hi) = (1e-12f64, 1e3f64); // frac(lo) = 1 >= target >= frac(hi)
    for _ in 0..100 {
        let mid = (lo * hi).sqrt();
        if frac(&keep_at(mid)) > target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    keep_at(hi)
}

/// The online selection state: per-cell loss means of the current model
/// (from the per-sample losses the backend returns, so no extra forward
/// pass) and per-cell stream mass (counted by the loader), turned into keep
/// probabilities the loader reads (`keep`, f32 bits).
pub struct LossSelect {
    pub cfg: SelCfg,
    pub keep: std::sync::Arc<Vec<std::sync::atomic::AtomicU32>>,
    /// Records per cell the loader has read (after `--wdl-skip`).
    pub mass: std::sync::Arc<Vec<std::sync::atomic::AtomicU64>>,
    /// Exponential means of the loss per cell, and the window sums.
    mean: Vec<Option<f64>>,
    win: Vec<(f64, u64)>,
    observed: u64,
    batches: u64,
    /// Positions observed before the first keep update (all kept until then).
    pub warmup: u64,
    /// Batches per keep update.
    pub every: u64,
    /// Minimum window observations for a cell's mean to move.
    pub min_obs: u64,
}

impl LossSelect {
    pub fn new(cfg: SelCfg) -> Self {
        use std::sync::atomic::{AtomicU32, AtomicU64};
        LossSelect {
            cfg,
            keep: std::sync::Arc::new((0..SEL_CELLS).map(|_| AtomicU32::new(1.0f32.to_bits())).collect()),
            mass: std::sync::Arc::new((0..SEL_CELLS).map(|_| AtomicU64::new(0)).collect()),
            mean: vec![None; SEL_CELLS],
            win: vec![(0.0, 0); SEL_CELLS],
            observed: 0,
            batches: 0,
            warmup: 1 << 24,
            every: 64,
            min_obs: 64,
        }
    }

    /// Per-sample training losses of a batch (same order as `recs`).
    pub fn observe(&mut self, recs: &[Rec], losses: &[f32], progress: f64) {
        assert_eq!(recs.len(), losses.len());
        for (r, &l) in recs.iter().zip(losses) {
            let w = &mut self.win[sel_cell(r)];
            w.0 += l as f64;
            w.1 += 1;
        }
        self.observed += recs.len() as u64;
        self.batches += 1;
        if self.batches % self.every == 0 {
            self.update(progress);
        }
    }

    fn update(&mut self, progress: f64) {
        use std::sync::atomic::Ordering::Relaxed;
        for (m, w) in self.mean.iter_mut().zip(self.win.iter_mut()) {
            if w.1 >= self.min_obs {
                let x = w.0 / w.1 as f64;
                *m = Some(m.map_or(x, |m| 0.7 * m + 0.3 * x));
                *w = (0.0, 0);
            }
        }
        let on = self.observed >= self.warmup && progress >= self.cfg.from as f64;
        let k = if on {
            let mass: Vec<f64> = self.mass.iter().map(|m| m.load(Relaxed) as f64).collect();
            solve_keep(&mass, &self.mean, &self.cfg)
        } else {
            vec![1.0; SEL_CELLS]
        };
        for (a, k) in self.keep.iter().zip(k) {
            a.store(k.to_bits(), Relaxed);
        }
    }

    /// Kept fraction of the stream at the current keep probabilities.
    pub fn kept_fraction(&self) -> f64 {
        use std::sync::atomic::Ordering::Relaxed;
        let (mut t, mut k) = (0.0, 0.0);
        for (m, p) in self.mass.iter().zip(self.keep.iter()) {
            let m = m.load(Relaxed) as f64;
            t += m;
            k += m * f32::from_bits(p.load(Relaxed)) as f64;
        }
        if t > 0.0 { k / t } else { 1.0 }
    }
}

/// `--lambda-end`: lambda at progress `t` in [0, 1], linear from `lambda`
/// to `lambda_end` (None = constant `lambda`).
#[inline]
pub fn lambda_at(lambda: f32, lambda_end: Option<f32>, t: f64) -> f32 {
    match lambda_end {
        None => lambda,
        Some(e) => lambda + (e - lambda) * t.clamp(0.0, 1.0) as f32,
    }
}

/// `mirror` is the `--mirror` data augmentation (flip the whole board's
/// files), applied before anything else; `kl` the king-bucket layout.
#[inline]
pub fn decode(r: &Rec, lambda: f32, buckets: usize, mirror: bool, kl: &KingLayout) -> Sample {
    let occ0 = u64::from_le_bytes(r[..8].try_into().unwrap());
    let score = i16::from_le_bytes([r[24], r[25]]) as f32;
    let stm_black = r[27] == 1;
    let mut s = Sample { f: [[0; 32]; 2], n: 0, bucket: 0, target: 0.0 };
    let flip = if mirror { 7u16 } else { 0 };
    // King contexts of both perspectives (0 = side to move), from their own kings.
    let mut ctx = [(0u16, 0u16); 2];
    if kl.kb() > 1 || kl.mirror {
        let (mut occ, mut n) = (occ0, 0);
        let mut ksq = [0u16; 2]; // by colour: 0 = White
        while occ != 0 {
            let sq = occ.trailing_zeros() as u16 ^ flip;
            occ &= occ - 1;
            let nib = r[8 + n / 2] >> (4 * (n & 1)) & 0xF;
            if nib & 7 == 5 {
                ksq[(nib >> 3) as usize] = sq;
            }
            n += 1;
        }
        for (i, persp_black) in [stm_black, !stm_black].into_iter().enumerate() {
            let k = ksq[persp_black as usize];
            ctx[i] = kl.ctx(if persp_black { k ^ 56 } else { k });
        }
    }
    let mut occ = occ0;
    while occ != 0 {
        let sq = occ.trailing_zeros() as u16 ^ flip;
        occ &= occ - 1;
        let nib = r[8 + s.n / 2] >> (4 * (s.n & 1)) & 0xF;
        let black = nib >> 3 == 1;
        let kind = (nib & 7) as u16;
        // Perspective 0 is the side to move, 1 the opponent.
        for (i, persp_black) in [stm_black, !stm_black].into_iter().enumerate() {
            let side = if black == persp_black { 0 } else { 384 };
            let rel = if persp_black { sq ^ 56 } else { sq };
            s.f[i][s.n] = ctx[i].0 + side + kind * 64 + (rel ^ ctx[i].1);
        }
        s.n += 1;
    }
    s.bucket = out_bucket(s.n, buckets);
    let mut wdl = r[26] as f32 / 2.0;
    let mut sc = score;
    if stm_black {
        wdl = 1.0 - wdl;
        sc = -sc;
    }
    s.target = lambda * wdl + (1.0 - lambda) * sigmoid(sc / SCALE);
    s
}

// ---------------------------------------------------------------- network

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Shape {
    pub h: usize,
    pub buckets: usize,
    /// King (input) buckets: the FT has `kb * 768` rows.
    pub kb: usize,
    /// `--head`: 1 = a dense head (2H -> 16 -> 32 -> 1 per output bucket,
    /// SCReLU) added to the linear output (docs/nnue-deeper-head.md);
    /// 2 = `--head pairwise` (the H pairwise products -> 16 -> 32 -> 1,
    /// added to the SCReLU linear output); 3 = `--head pairwise-skip`
    /// (pairwise, no linear output: L1 neuron 15 is added to the output
    /// as is, neurons 0..15 feed L2). See `pw_in`.
    pub hd: usize,
}

/// Pairwise heads (`hd` 2 and 3), the engine's integer scheme modelled
/// exactly in the float forward (quantisation-aware: training, `eval`
/// and `fen-eval` all run the quantised function):
///
/// - Per perspective (side to move first), input `i < H/2` is
///   `p = clamp(a[i], 0, 1) * clamp(a[i + H/2], 0, 1)`, then
///   `x = round(p * PW_QX)` in 0..=127 and the head sees `x / PW_QX`. The
///   engine computes `x = (c[i] * c[i + H/2] + 256) >> 9` from the u8
///   clamped i16 accumulators (`c = 255 a`), and `65025 / 512 = PW_QX`.
///   Gradients pass the rounding straight through (`dx/dp = 1`).
/// - W1 is used as `round(64 w) / 64`, clamped to +-127/64 (`q_w1`): an i8
///   at scale 64, so the engine's `u8 x i8` dot products are exact. The
///   latent float W1 gets the gradient (straight through); exports write
///   the quantised values (multiples of 1/64, exact at HEAD_Q).
/// - Optional `--ft-l1 L`: adds `L * sum(p)` per sample to the loss (FT
///   activation sparsity for the sparse engine L1), default 0.
pub const PW_QX: f32 = 65025.0 / 512.0;
/// The rounding offset of `pw_in`: a half plus 1/1024, so that inputs
/// from integer accumulators (`eval` / `fen-eval` of a quantised net) round
/// their exact ties (`c1 c2 = 512 k + 256`) up, as the engine does, despite
/// float error (~1e-5 here; the nearest non-tie is 1/512 away).
pub const PW_HALF: f32 = 0.5 + 1.0 / 1024.0;
/// Initial b1 / b2 of pairwise heads (`init_params`); `NNUE_PW_B1` /
/// `NNUE_PW_B2` override them (experiments).
pub const PW_B1_INIT: f32 = 0.5;
pub const PW_B2_INIT: f32 = 0.25;
/// W1 scale of pairwise heads (i8 in the engine).
pub const PW_W1Q: f32 = 64.0;

/// `--ft-l1` as f32 bits (set once by `cmd_train`, read by the kernels).
pub static FT_L1: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// `--head pairwise-skip` seen on a non-train command: a pairwise-sized
/// net file is read as `hd` 3 (the file sizes of 2 and 3 are equal).
static HEAD_SKIP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub fn ft_l1() -> f32 {
    f32::from_bits(FT_L1.load(std::sync::atomic::Ordering::Relaxed))
}

/// `--ft-clip` as f32 bits (set once by `cmd_train`, read by the kernels):
/// the box of the effective FT weights; default `CLIP` (no change). With
/// `c < CLIP` every exported FT weight is in `+-round(c * QA)`, e.g.
/// `127 / QA` for an i8 FT (engine `FtStore=i8`). See `clip_ft`.
pub static FT_CLIP: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(CLIP.to_bits());

pub fn ft_clip() -> f32 {
    f32::from_bits(FT_CLIP.load(std::sync::atomic::Ordering::Relaxed))
}

/// `--ft-clip c` (c < CLIP) on a training vector: plain FT weights clamp
/// to +-c; with the factoriser `F` clamps to +-c and each bucket's `W` is
/// projected so that `W + F` (the exported weight) is in +-c
/// (`W = clamp(W + F, +-c) - F`, so `|W| <= 2c <= CLIP`). Used on the
/// `--init` / `--resume` start; the AdamW steps keep the same invariant.
fn clip_ft(p: &mut [f32], sh: Shape, fac: Fac) {
    let c = ft_clip();
    if c >= CLIP {
        return;
    }
    let (n, ftb) = (sh.len(), sh.ft_b());
    if !fac.on() {
        for x in &mut p[..ftb] {
            *x = x.clamp(-c, c);
        }
        return;
    }
    let (w, f) = p.split_at_mut(n);
    let f = &mut f[..fac.fl];
    for x in f.iter_mut() {
        *x = x.clamp(-c, c);
    }
    for wb in w[..ftb].chunks_mut(fac.fl) {
        for (x, &y) in wb.iter_mut().zip(f.iter()) {
            *x = (*x + y).clamp(-c, c) - y;
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Tests: this thread's pairwise forward skips the fake quantisation
    /// (finite-difference checks of the straight-through gradients).
    static NO_QAT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[inline(always)]
fn qat() -> bool {
    #[cfg(test)]
    if NO_QAT.with(|c| c.get()) {
        return false;
    }
    *QAT_ON
}

/// `NNUE_PW_NO_QAT=1`: pairwise forward without fake quantisation
/// (diagnostics only: such nets do not match the engine).
static QAT_ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| std::env::var("NNUE_PW_NO_QAT").is_err());

fn env_f32(name: &str, default: f32) -> f32 {
    std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

/// Pairwise W1 as the forward uses it.
#[inline(always)]
pub fn q_w1(w: f32) -> f32 {
    if !qat() {
        return w;
    }
    (w * PW_W1Q).round().clamp(-127.0, 127.0) * (1.0 / PW_W1Q)
}

/// Quantised pairwise input of accumulator values `a` and `b`.
#[inline(always)]
pub fn pw_in(a: f32, b: f32) -> f32 {
    let p = a.clamp(0.0, 1.0) * b.clamp(0.0, 1.0);
    if !qat() {
        return p;
    }
    (p * PW_QX + PW_HALF).floor() / PW_QX
}

/// Pairwise input `i` (0..H) of the 2H accumulators `acc`.
#[inline(always)]
pub fn pw_at(acc: &[f32], h: usize, i: usize) -> f32 {
    let half = h / 2;
    let (s, j) = (i / half, i % half);
    pw_in(acc[s * h + j], acc[s * h + j + half])
}

/// Accumulator lane `l` (0..2H) of a pairwise head: its pairwise input
/// index and its partner lane.
#[inline(always)]
pub fn pw_lane(h: usize, l: usize) -> (usize, usize) {
    let half = h / 2;
    let (s, j) = (l / h, l % h);
    let partner = if j < half { l + half } else { l - half };
    (s * half + j % half, partner)
}

/// dLoss/dacc of lane `x` (pairwise heads): the linear output's term
/// `lin`, plus `dp` (dLoss/d input) times the partner's clamped value.
#[inline(always)]
pub fn pw_dacc(x: f32, lin: f32, dp: f32, cp: f32) -> f32 {
    if x > 0.0 && x < 1.0 {
        lin + dp * cp
    } else {
        0.0
    }
}

/// Head layer sizes. H1 = 16 (the format of every net so far); the cargo
/// feature `h1-32` builds a trainer for H1 = 32 heads (a different net
/// file size: an H1 = 32 binary neither reads nor writes H1 = 16 nets).
pub const H1: usize = if cfg!(feature = "h1-32") { 32 } else { 16 };
pub const H2: usize = 32;
/// Export scale of head params (fine, not engine-shaped: for loss checks).
const HEAD_Q: f32 = 8192.0;
/// Head scratch per sample: [z1 (H1), z2 (H2), dz1 (H1), dz2 (H2)].
pub const HS: usize = 2 * (H1 + H2);

impl Shape {
    pub fn ft_b(&self) -> usize {
        self.kb * INPUTS * self.h
    }
    pub fn out_w(&self) -> usize {
        self.ft_b() + self.h
    }
    pub fn out_b(&self) -> usize {
        self.out_w() + self.buckets * 2 * self.h
    }
    /// First head param (= the net's length without a head).
    pub fn head_off(&self) -> usize {
        self.out_b() + self.buckets
    }
    /// Pairwise head (`hd` 2 or 3).
    pub fn pw(&self) -> bool {
        self.hd >= 2
    }
    /// Pairwise head without a linear output (`hd` 3).
    pub fn skip(&self) -> bool {
        self.hd == 3
    }
    /// Head inputs: 2H (SCReLU of both accumulators) or H (pairwise).
    pub fn head_in(&self) -> usize {
        if self.pw() {
            self.h
        } else {
            2 * self.h
        }
    }
    /// L1 neurons that feed L2 (pairwise-skip: neuron 15 is the skip).
    pub fn h1_act(&self) -> usize {
        if self.skip() {
            H1 - 1
        } else {
            H1
        }
    }
    /// Head params per output bucket: W1 (H1 x head_in), b1, W2 (H2 x H1), b2, W3 (H2), b3.
    pub fn head_len(&self) -> usize {
        H1 * self.head_in() + H1 + H2 * H1 + H2 + H2 + 1
    }
    pub fn len(&self) -> usize {
        self.head_off() + (self.hd > 0) as usize * self.buckets * self.head_len()
    }
    /// Size of the exported i16 file.
    fn file_bytes(&self) -> usize {
        self.len() * 2
    }
    /// The shape of a net file: a plain net, or else a `--head` net.
    fn from_file_bytes(bytes: usize, buckets: usize, kb: usize) -> Option<Self> {
        let words = bytes / 2;
        let h = words.checked_sub(buckets)? / (kb * INPUTS + 1 + 2 * buckets);
        let s = Shape { h, buckets, kb, hd: 0 };
        if s.file_bytes() == bytes {
            return Some(s);
        }
        // Head: per bucket H1*2H + (H1 + H1*32 + 32 + 32 + 1) more words.
        let fixed = buckets * (1 + H1 + H2 * H1 + 2 * H2 + 1);
        let h = words.checked_sub(fixed)? / (kb * INPUTS + 1 + 2 * buckets + buckets * 2 * H1);
        let s = Shape { h, buckets, kb, hd: 1 };
        if s.file_bytes() == bytes {
            return Some(s);
        }
        // Pairwise: W1 is H1 x H per bucket.
        let h = words.checked_sub(fixed)? / (kb * INPUTS + 1 + 2 * buckets + buckets * H1);
        let hd = if HEAD_SKIP.load(std::sync::atomic::Ordering::Relaxed) { 3 } else { 2 };
        let s = Shape { h, buckets, kb, hd };
        (h % 8 == 0 && s.file_bytes() == bytes).then_some(s)
    }
}

/// Factoriser bookkeeping: the training vector is the net's `sh.len()`
/// params followed by `fl` floats of `F` (`fl = 0` without `--factorise`).
#[derive(Clone, Copy, PartialEq, Debug)]
struct Fac {
    fl: usize,
}

impl Fac {
    fn new(sh: Shape, on: bool) -> Self {
        Fac { fl: if on { INPUTS * sh.h } else { 0 } }
    }
    fn on(&self) -> bool {
        self.fl > 0
    }
}

/// Effective net params from the training vector: FT row `f` of bucket `kb`
/// = `clamp(W[kb][f] + F[f % 768], +-ft_clip)`, everything else copied.
fn merge_factor(p: &[f32], sh: Shape, fac: Fac, out: &mut [f32]) {
    let n = sh.len();
    let (w, f) = (&p[..sh.ft_b()], &p[n..n + fac.fl]);
    let c = ft_clip();
    std::thread::scope(|sc| {
        let (ow, rest) = out.split_at_mut(sh.ft_b());
        rest.copy_from_slice(&p[sh.ft_b()..n]);
        for (wb, ob) in w.chunks(fac.fl).zip(ow.chunks_mut(fac.fl)) {
            sc.spawn(move || {
                for ((o, &a), &b) in ob.iter_mut().zip(wb).zip(f) {
                    *o = (a + b).clamp(-c, c);
                }
            });
        }
    });
}

/// Training vector for `--factorise` from a net's params: `F` = `rows`
/// (768 x H), and `W = 0` (or the net's own bucket rows when `rows` is None
/// and `F = 0`).
fn factor_vector(p: Vec<f32>, sh: Shape, rows: Option<&[f32]>) -> Vec<f32> {
    let fl = INPUTS * sh.h;
    let mut v = p;
    match rows {
        Some(r) => {
            v[..sh.ft_b()].fill(0.0);
            v.extend_from_slice(r);
        }
        None => v.resize(sh.len() + fl, 0.0),
    }
    v
}

/// Forward pass. `acc` (len 2h) receives the pre-activation accumulators.
#[inline]
fn forward(p: &[f32], sh: Shape, s: &Sample, acc: &mut [f32]) -> f32 {
    let h = sh.h;
    let fw = &p[..sh.ft_b()];
    let fb = &p[sh.ft_b()..sh.ft_b() + h];
    for side in 0..2 {
        let a = &mut acc[side * h..(side + 1) * h];
        a.copy_from_slice(fb);
        for &f in &s.f[side][..s.n] {
            let row = &fw[f as usize * h..f as usize * h + h];
            for (x, w) in a.iter_mut().zip(row) {
                *x += *w;
            }
        }
    }
    let ow = &p[sh.out_w() + s.bucket * 2 * h..sh.out_w() + (s.bucket + 1) * 2 * h];
    let mut out = p[sh.out_b() + s.bucket];
    let mut sum = 0.0f32;
    for (x, w) in acc.iter().zip(ow) {
        let a = x.clamp(0.0, 1.0);
        sum += a * a * *w;
    }
    out += sum;
    if sh.hd > 0 {
        let mut scr = [0.0f32; HS];
        out += head_fwd_acc(p, sh, s.bucket, acc, None, &mut scr);
    }
    out
}

/// `head_forward` on accumulators `acc` (2H): SCReLU or pairwise inputs.
#[inline(always)]
pub(crate) fn head_fwd_acc(p: &[f32], sh: Shape, b: usize, acc: &[f32], w1t: Option<&[f32]>, scr: &mut [f32; HS]) -> f32 {
    if sh.pw() {
        let h = sh.h;
        head_forward(p, sh, b, |i| pw_at(acc, h, i), w1t, scr)
    } else {
        head_forward(p, sh, b, |i| sq01(acc[i]), w1t, scr)
    }
}

/// Forward + backward for one sample into gradient buffer `g`; returns loss.
/// The reference for `batch.rs` (and the Metal trainer's gradcheck): the v2
/// training loop ran exactly this per sample.
#[cfg_attr(not(test), allow(dead_code))]
#[inline]
fn train_sample(p: &[f32], sh: Shape, s: &Sample, g: &mut [f32], acc: &mut [f32], dacc: &mut [f32]) -> f32 {
    let h = sh.h;
    let out = forward(p, sh, s, acc);
    let pred = sigmoid(out);
    let err = pred - s.target;
    let grad = 2.0 * err * pred * (1.0 - pred);

    let ow0 = sh.out_w() + s.bucket * 2 * h;
    g[sh.out_b() + s.bucket] += grad;
    let mut scr = [0.0f32; HS];
    if sh.hd > 0 {
        head_fwd_acc(p, sh, s.bucket, acc, None, &mut scr);
        head_backward(p, sh, s.bucket, grad, &mut scr);
        head_small_grads(sh, s.bucket, grad, &scr, g, 0, 0, 1);
    }
    let w1 = head_offs(sh, s.bucket)[0];
    if sh.pw() {
        let ow = &p[ow0..ow0 + 2 * h];
        let dz: &[f32] = &scr[H1 + H2..2 * H1 + H2];
        for i in 0..h {
            let x = pw_at(acc, h, i);
            for k in 0..H1 {
                g[w1 + k * h + i] += dz[k] * x;
            }
        }
        let l1 = ft_l1();
        for i in 0..2 * h {
            let x = acc[i];
            let a = x.clamp(0.0, 1.0);
            if !sh.skip() {
                g[ow0 + i] += grad * a * a;
            }
            let (pi, partner) = pw_lane(h, i);
            let mut e = 0.0f32;
            for k in 0..H1 {
                e += dz[k] * q_w1(p[w1 + k * h + pi]);
            }
            dacc[i] = pw_dacc(x, grad * ow[i] * 2.0 * a, e + l1, acc[partner].clamp(0.0, 1.0));
        }
    } else {
        let ow = &p[ow0..ow0 + 2 * h];
        for i in 0..2 * h {
            let x = acc[i];
            let a = x.clamp(0.0, 1.0);
            g[ow0 + i] += grad * a * a;
            dacc[i] = if sh.hd == 0 {
                if x > 0.0 && x < 1.0 { grad * ow[i] * 2.0 * a } else { 0.0 }
            } else {
                // Head: gW1[k][i] += dz1[k] * a^2; dacc adds sum_k dz1[k] W1[k][i].
                let mut e = 0.0f32;
                for k in 0..H1 {
                    let dz = scr[H1 + H2 + k];
                    g[w1 + k * 2 * h + i] += dz * (a * a);
                    e += dz * p[w1 + k * 2 * h + i];
                }
                if x > 0.0 && x < 1.0 { (grad * ow[i] + e) * 2.0 * a } else { 0.0 }
            };
        }
    }
    let (gw, rest) = g.split_at_mut(sh.ft_b());
    let gb = &mut rest[..h];
    for side in 0..2 {
        let d = &dacc[side * h..(side + 1) * h];
        for (x, y) in gb.iter_mut().zip(d) {
            *x += *y;
        }
        for &f in &s.f[side][..s.n] {
            let row = &mut gw[f as usize * h..f as usize * h + h];
            for (x, y) in row.iter_mut().zip(d) {
                *x += *y;
            }
        }
    }
    err * err
}

fn init_params(sh: Shape, rng: &mut Rng) -> Vec<f32> {
    let mut p = vec![0.0f32; sh.len()];
    let a = 1.0 / (32.0f32).sqrt();
    for x in &mut p[..sh.ft_b()] {
        *x = rng.uniform(a);
    }
    let a = 1.0 / ((2 * sh.h) as f32).sqrt();
    for x in &mut p[sh.out_w()..sh.out_b()] {
        *x = rng.uniform(a);
    }
    // Head (after the base draws, so head-less nets keep their RNG sequence).
    for b in 0..(sh.hd > 0) as usize * sh.buckets {
        let [w1, _, w2, _, w3, _] = head_offs(sh, b);
        for (o, len, fan) in [(w1, H1 * sh.head_in(), sh.head_in()), (w2, H2 * H1, H1), (w3, H2, H2)] {
            let mut a = 1.0 / (fan as f32).sqrt();
            if sh.pw() && o == w1 {
                // `NNUE_PW_W1A`: W1 init amplitude (sparse inputs: the
                // 1/sqrt(fan) default leaves z1 nearly constant).
                a = env_f32("NNUE_PW_W1A", a);
            }
            for x in &mut p[o..o + len] {
                *x = rng.uniform(a);
            }
        }
        if sh.pw() {
            // Pairwise inputs are sparse (~3% of chunks nonzero from a warm
            // start), so with zero biases z1 ~ 0, sq(z1) ~ 0, z2 ~ 0 and
            // every head gradient is ~0 (below Adam's eps): the head never
            // starts learning (seen: 3 x 4.9B positions, W1 still at its
            // init). Biases in the active range keep L1 and L2 alive.
            let [_, b1, _, b2, _, _] = head_offs(sh, b);
            p[b1..b1 + H1].fill(env_f32("NNUE_PW_B1", PW_B1_INIT));
            p[b2..b2 + H2].fill(env_f32("NNUE_PW_B2", PW_B2_INIT));
        }
    }
    if sh.skip() {
        // No linear output (see `add_head`).
        p[sh.out_w()..sh.out_b()].fill(0.0);
    }
    p
}

/// `--init <plain net> --head`: the plain net's params, then a fresh head
/// (`init_params`' draws) with W3 = 0, so the net starts exactly at the
/// plain net's evals and W3's gradient opens the head up.
///
/// Pairwise-skip (`hd` 3) has no linear output: the out weights are
/// zeroed (and stay 0: they get no gradient), and so are the skip neuron's
/// W1 row and bias, so the start is the plain net's output biases alone.
fn add_head(p: &[f32], plain: Shape, hd: usize, rng: &mut Rng) -> Vec<f32> {
    assert_eq!(p.len(), plain.len());
    assert!(hd > 0);
    let sh = Shape { hd, ..plain };
    let fresh = init_params(sh, rng);
    let mut out = p.to_vec();
    out.extend_from_slice(&fresh[sh.head_off()..]);
    for b in 0..sh.buckets {
        let [w1, b1, _, _, w3, _] = head_offs(sh, b);
        // Pairwise heads may start W3 slightly off zero (`NNUE_PW_W3A`), so
        // W1 gets a gradient at once (W3 = 0 blocks it until W3 grows).
        let w3a = if sh.pw() { env_f32("NNUE_PW_W3A", 0.0) } else { 0.0 };
        for x in &mut out[w3..w3 + H2] {
            *x = if w3a > 0.0 { rng.uniform(w3a) } else { 0.0 };
        }
        if sh.skip() {
            let n = sh.head_in();
            out[w1 + (H1 - 1) * n..w1 + H1 * n].fill(0.0);
            out[b1 + H1 - 1] = 0.0;
        }
    }
    if sh.skip() {
        out[sh.out_w()..sh.out_b()].fill(0.0);
    }
    out
}

/// The teacher forward of `label`: `forward` with W1 pre-transposed (the
/// same products in the same order, so the same result) and, unless
/// `exact`, the FT accumulators updated incrementally per colour from the
/// previous record (game-ordered chunks change a few features per ply; a
/// king-bucket change or a new game refreshes). Incremental sums can differ
/// from a fresh sum in the last float bits, so labels may differ by 1 cp.
struct Teacher<'a> {
    p: &'a [f32],
    sh: Shape,
    w1t: &'a [Vec<f32>],
    exact: bool,
    /// Per colour (0 = White): accumulator and its sorted feature list.
    acc: [Vec<f32>; 2],
    feats: [Vec<u16>; 2],
    valid: bool,
    both: Vec<f32>,
}

impl<'a> Teacher<'a> {
    fn new(p: &'a [f32], sh: Shape, w1t: &'a [Vec<f32>], exact: bool) -> Self {
        let h = sh.h;
        Teacher { p, sh, w1t, exact, acc: [vec![0.0; h], vec![0.0; h]], feats: [Vec::new(), Vec::new()], valid: false, both: vec![0.0; 2 * h] }
    }

    /// Side-to-move eval (= `forward`) of record `r`.
    fn eval(&mut self, r: &Rec, kl: &KingLayout) -> f32 {
        let (p, sh, h) = (self.p, self.sh, self.sh.h);
        let s = decode(r, 0.0, sh.buckets, false, kl);
        let fw = &p[..sh.ft_b()];
        let fb = &p[sh.ft_b()..sh.ft_b() + h];
        let stm_black = r[27] == 1;
        for side in 0..2 {
            let colour = (stm_black as usize) ^ side;
            let mut cur: Vec<u16> = s.f[side][..s.n].to_vec();
            if self.exact {
                // `forward`'s order: bias, then the features as decoded.
                let a = &mut self.both[side * h..(side + 1) * h];
                a.copy_from_slice(fb);
                for &f in &cur {
                    for (x, w) in a.iter_mut().zip(&fw[f as usize * h..f as usize * h + h]) {
                        *x += *w;
                    }
                }
                continue;
            }
            cur.sort_unstable();
            let old = &self.feats[colour];
            let (mut rem, mut add) = (Vec::new(), Vec::new());
            let (mut i, mut j) = (0, 0);
            while i < old.len() || j < cur.len() {
                if j == cur.len() || (i < old.len() && old[i] < cur[j]) {
                    rem.push(old[i]);
                    i += 1;
                } else if i == old.len() || cur[j] < old[i] {
                    add.push(cur[j]);
                    j += 1;
                } else {
                    i += 1;
                    j += 1;
                }
            }
            let a = &mut self.acc[colour];
            if !self.valid || rem.len() + add.len() >= cur.len() {
                a.copy_from_slice(fb);
                for &f in &cur {
                    for (x, w) in a.iter_mut().zip(&fw[f as usize * h..f as usize * h + h]) {
                        *x += *w;
                    }
                }
            } else {
                for &f in &rem {
                    for (x, w) in a.iter_mut().zip(&fw[f as usize * h..f as usize * h + h]) {
                        *x -= *w;
                    }
                }
                for &f in &add {
                    for (x, w) in a.iter_mut().zip(&fw[f as usize * h..f as usize * h + h]) {
                        *x += *w;
                    }
                }
            }
            self.feats[colour] = cur;
            self.both[side * h..(side + 1) * h].copy_from_slice(&self.acc[colour]);
        }
        self.valid = !self.exact;
        let acc = &self.both;
        let ow = &p[sh.out_w() + s.bucket * 2 * h..sh.out_w() + (s.bucket + 1) * 2 * h];
        let mut out = p[sh.out_b() + s.bucket];
        let mut sum = 0.0f32;
        for (x, w) in acc.iter().zip(ow) {
            let a = x.clamp(0.0, 1.0);
            sum += a * a * *w;
        }
        out += sum;
        if sh.hd > 0 {
            let mut scr = [0.0f32; HS];
            out += head_fwd_acc(p, sh, s.bucket, acc, Some(&self.w1t[s.bucket]), &mut scr);
        }
        out
    }
}

/// `label --net TEACHER [--buckets B] [--king-buckets L] --data IN --out OUT
/// [--chunk-subset K] [--max-chunks M] [--threads T] [--exact]`: the teacher-labelling
/// pass of distillation. Every record of chunks 0, K, 2K, ... of `IN` (a
/// packed file or a 32-byte `.bin`, read as `train` streams it) gets the
/// teacher net's float eval (as `eval`, White POV cp, = 400 * out) in its
/// score field; board, side to move and result are kept. `OUT` ending in
/// `.rfp` is packed with one output chunk per input chunk, so `train --data
/// OUT` streams in the same order as `train --data IN --chunk-subset K`
/// with the same seed (only the scores differ). Any `OUT` not ending in
/// `.bin` (e.g. `x.rfp.tmp`) is packed; `.bin` gets 32-byte records.
/// `--exact`: no incremental accumulators (bit for bit `eval`'s forward;
/// slower). Prints how far the teacher is from the original scores (|score|
/// < 10000).
fn cmd_label(args: &[String]) {
    let (mut net, mut data, mut out, mut buckets) = (None, None, None, 1usize);
    let (mut k, mut max_chunks, mut threads) = (1usize, usize::MAX, 1usize);
    let mut kl = NO_BUCKETS;
    let mut exact = false;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut v = || it.next().unwrap_or_else(|| panic!("missing value for {a}")).clone();
        match a.as_str() {
            "--net" => net = Some(PathBuf::from(v())),
            "--data" => data = Some(PathBuf::from(v())),
            "--out" => out = Some(PathBuf::from(v())),
            "--buckets" => buckets = v().parse().unwrap(),
            "--king-buckets" => kl = KingLayout::by_name(&v()),
            "--chunk-subset" => k = v().parse().unwrap(),
            "--max-chunks" => max_chunks = v().parse().unwrap(),
            "--threads" => threads = v().parse().unwrap(),
            "--exact" => exact = true,
            other => panic!("unknown option {other}"),
        }
    }
    let (p, sh) = load_net(&net.expect("--net"), buckets, kl.kb());
    let w1t: Vec<Vec<f32>> = (0..sh.buckets)
        .map(|b| {
            let mut t = vec![0.0f32; if sh.hd > 0 { sh.head_in() * H1 } else { 0 }];
            if sh.hd > 0 {
                head_w1t(&p, sh, b, &mut t);
            }
            t
        })
        .collect();
    let data = data.expect("--data");
    let out = out.expect("--out");
    let src = stream::subset(stream::open_sources(std::slice::from_ref(&data)), k).pop().unwrap();
    let n_chunks = src.chunks().min(max_chunks);
    let threads = threads.max(1);
    let file = BufWriter::with_capacity(1 << 22, File::create(&out).unwrap_or_else(|e| panic!("{}: {e}", out.display())));
    // Packed unless the name ends in `.bin` (10 Dec: a `.rfp.tmp` name used
    // to select 32-byte output, ~9x the size, and filled the disk).
    let packed_out = out.extension().and_then(|e| e.to_str()) != Some("bin");
    let (mut pw, mut raw) = if packed_out { (Some(packed::Writer::new(file, packed::CHUNK_TARGET, false)), None) } else { (None, Some(file)) };
    // n, sum |teacher|, n with |score| < 10000, sum |score|, sum |teacher - score|.
    let mut st = [0f64; 5];
    let t0 = Instant::now();
    let mut next = 0usize;
    while next < n_chunks {
        let end = (next + threads).min(n_chunks);
        let done: Vec<(Vec<Rec>, [f64; 5])> = std::thread::scope(|sc| {
            let hs: Vec<_> = (next..end)
                .map(|i| {
                    let src = &src;
                    let (p, w1t) = (&p, &w1t);
                    sc.spawn(move || {
                        let mut recs = Vec::new();
                        src.read_chunk(i, &mut recs).unwrap_or_else(|e| panic!("{e}"));
                        let mut teacher = Teacher::new(p, sh, w1t, exact);
                        let mut st = [0f64; 5];
                        for r in recs.iter_mut() {
                            let o = (teacher.eval(r, kl) * SCALE).round(); // side to move POV
                            let t = (if r[27] == 1 { -o } else { o }).clamp(-32000.0, 32000.0) as i16;
                            let old = i16::from_le_bytes([r[24], r[25]]) as f64;
                            st[0] += 1.0;
                            st[1] += (t as f64).abs();
                            if old.abs() < 10000.0 {
                                st[2] += 1.0;
                                st[3] += old.abs();
                                st[4] += (t as f64 - old).abs();
                            }
                            r[24..26].copy_from_slice(&t.to_le_bytes());
                        }
                        (recs, st)
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (recs, s) in done {
            match (&mut pw, &mut raw) {
                (Some(w), _) => w.write_chunk(&recs),
                (_, Some(w)) => recs.iter().for_each(|r| w.write_all(r).unwrap()),
                _ => unreachable!(),
            }
            for (a, b) in st.iter_mut().zip(s) {
                *a += b;
            }
        }
        next = end;
    }
    if let Some(w) = pw {
        w.finish();
    }
    if let Some(mut w) = raw {
        w.flush().unwrap();
    }
    let secs = t0.elapsed().as_secs_f64();
    println!(
        "label {} chunks ({} positions) of {} (every {k}th chunk) -> {}: {:.0} pos/s; mean|teacher| {:.1}cp; on {} records with |score| < 10000: mean|score| {:.1}cp, mean|teacher - score| {:.1}cp",
        n_chunks,
        st[0],
        data.display(),
        out.display(),
        st[0] / secs.max(1e-9),
        st[1] / st[0].max(1.0),
        st[2],
        st[3] / st[2].max(1.0),
        st[4] / st[2].max(1.0)
    );
}

/// `losses --net N [--buckets B] [--king-buckets L] --data F... [--chunks C]
/// [--every K] [--lambda 0.5] [--threads T] --out ROWS`: per-position
/// training loss of a reference net on a sample of the training stream, for
/// data-selection studies. Of every source (each `--data` file, expanded as
/// `train` does) it reads `C` chunks spread evenly over the file and every
/// `K`-th record of each (offset by the chunk index). Each record writes a
/// 16-byte row to `ROWS`: source index u16, pieces u8, result u8 (White POV
/// 0/1/2), side to move u8, wdl-skip-4 drop probability u8 (x255), stored
/// score i16 (White POV cp), net eval f32 (side-to-move cp), loss f32
/// (`(sigmoid(out) - target)^2` with `--lambda`, as `train`). `ROWS.names`
/// lists `index positions path` per source.
fn cmd_losses(args: &[String]) {
    let (mut net, mut out, mut buckets, mut kl) = (None, None, 1usize, NO_BUCKETS);
    let (mut chunks, mut every, mut lambda, mut threads) = (8usize, 8usize, 0.5f32, 1usize);
    let mut data = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut v = || it.next().unwrap_or_else(|| panic!("missing value for {a}")).clone();
        match a.as_str() {
            "--net" => net = Some(PathBuf::from(v())),
            "--data" => data.push(PathBuf::from(v())),
            "--out" => out = Some(PathBuf::from(v())),
            "--buckets" => buckets = v().parse().unwrap(),
            "--king-buckets" => kl = KingLayout::by_name(&v()),
            "--chunks" => chunks = v().parse().unwrap(),
            "--every" => every = v().parse::<usize>().unwrap().max(1),
            "--lambda" => lambda = v().parse().unwrap(),
            "--threads" => threads = v().parse::<usize>().unwrap().max(1),
            other => panic!("unknown option {other}"),
        }
    }
    let (p, sh) = load_net(&net.expect("--net"), buckets, kl.kb());
    let w1t: Vec<Vec<f32>> = (0..sh.buckets)
        .map(|b| {
            let mut t = vec![0.0f32; if sh.hd > 0 { sh.head_in() * H1 } else { 0 }];
            if sh.hd > 0 {
                head_w1t(&p, sh, b, &mut t);
            }
            t
        })
        .collect();
    let out = out.expect("--out");
    let sources = stream::open_sources(&data);
    assert!(!sources.is_empty(), "--data required");
    let mut names = String::new();
    // (source, chunk) jobs.
    let mut jobs = Vec::new();
    for (s, src) in sources.iter().enumerate() {
        names += &format!("{s} {} {}\n", src.positions(), src.name());
        let nc = src.chunks();
        let k = chunks.min(nc);
        for j in 0..k {
            jobs.push((s, j * nc / k));
        }
    }
    std::fs::write(out.with_extension("names"), names).unwrap();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let rows = std::sync::Mutex::new(vec![Vec::<u8>::new(); jobs.len()]);
    let t0 = Instant::now();
    std::thread::scope(|sc| {
        for _ in 0..threads {
            sc.spawn(|| {
                let mut teacher = Teacher::new(&p, sh, &w1t, false);
                let mut recs = Vec::new();
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&(s, c)) = jobs.get(i) else { return };
                    recs.clear();
                    sources[s].read_chunk(c, &mut recs).unwrap_or_else(|e| panic!("{e}"));
                    let mut buf = Vec::with_capacity(recs.len() / every * 16 + 16);
                    for r in recs.iter().skip(c % every).step_by(every) {
                        let o = teacher.eval(r, &kl);
                        let smp = decode(r, lambda, sh.buckets, false, &kl);
                        let d = sigmoid(o) - smp.target;
                        buf.extend_from_slice(&(s as u16).to_le_bytes());
                        buf.push(smp.n as u8);
                        buf.extend_from_slice(&[r[26], r[27], (wdl_skip_prob(r, 4.0) * 255.0).round() as u8, r[24], r[25]]);
                        buf.extend_from_slice(&(o * SCALE).to_le_bytes());
                        buf.extend_from_slice(&(d * d).to_le_bytes());
                    }
                    rows.lock().unwrap()[i] = buf;
                }
            });
        }
    });
    let rows = rows.into_inner().unwrap();
    let n: usize = rows.iter().map(|r| r.len() / 16).sum();
    let mut w = BufWriter::new(File::create(&out).unwrap_or_else(|e| panic!("{}: {e}", out.display())));
    rows.iter().for_each(|r| w.write_all(r).unwrap());
    w.flush().unwrap();
    println!("losses: {n} positions from {} sources ({} chunks) -> {}: {:.0} pos/s", sources.len(), jobs.len(), out.display(), n as f64 / t0.elapsed().as_secs_f64());
}

/// `fen-eval --net N [--buckets B] [--king-buckets L] --fens FILE`: the
/// float forward (the net file dequantised, as `eval`) of each FEN line, in
/// centipawns from the side to move (= 400 * out). For checking engine
/// inference (`src/nnue_head.rs`) against the trainer.
fn cmd_fen_eval(args: &[String]) {
    let (mut net, mut fens, mut buckets, mut kl) = (None, None, 1usize, NO_BUCKETS);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--net" => net = Some(PathBuf::from(it.next().unwrap())),
            "--fens" => fens = Some(PathBuf::from(it.next().unwrap())),
            "--buckets" => buckets = it.next().unwrap().parse().unwrap(),
            "--king-buckets" => kl = KingLayout::by_name(it.next().unwrap()),
            other => panic!("unknown option {other}"),
        }
    }
    let (p, sh) = load_net(&net.expect("--net"), buckets, kl.kb());
    let text = std::fs::read_to_string(fens.expect("--fens")).unwrap();
    let mut acc = vec![0.0f32; 2 * sh.h];
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
        let r = encode(&format!("{line} | 0 | 0.5")).unwrap_or_else(|| panic!("bad FEN {line}"));
        let s = decode(&r, 0.5, sh.buckets, false, kl);
        println!("{line} | {:.4}", forward(&p, sh, &s, &mut acc) * SCALE);
    }
}

/// `permute --net N [--buckets B] [--king-buckets L] --data F [--n 20000] --out O`:
/// reorder the FT neurons by how often they are active (engine L1 input
/// nonzero) on `--n` positions of `--data`, most active first. The net
/// computes the same function (FT columns, FT bias, output weights and, with
/// a head, W1 columns are permuted together; the engine's integer eval is
/// bit-identical), but active neurons share 4-byte chunks, so the engine's
/// sparse head L1 (`src/nnue_head.rs`) skips more chunks.
/// `pair-order --net N [--buckets B] [--king-buckets L] --data F [--n 20000] --out O`:
/// for a plain (head-less) net used as a pairwise warm start, reorder the
/// FT neurons so that the pairs `(j, j + H/2)` are often active (> 0)
/// together: greedy, most active lane first, partner = the remaining lane
/// with the most co-active positions. Same function (FT columns, FT bias
/// and output weights move together); a warm start from an SCReLU net in
/// file order has only ~3% of pairwise inputs nonzero.
fn cmd_pair_order(args: &[String]) {
    let (mut net, mut data, mut out, mut buckets, mut kl, mut n) = (None, None, None, 1usize, NO_BUCKETS, 20000usize);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--net" => net = Some(PathBuf::from(it.next().unwrap())),
            "--data" => data = Some(PathBuf::from(it.next().unwrap())),
            "--out" => out = Some(PathBuf::from(it.next().unwrap())),
            "--buckets" => buckets = it.next().unwrap().parse().unwrap(),
            "--king-buckets" => kl = KingLayout::by_name(it.next().unwrap()),
            "--n" => n = it.next().unwrap().parse().unwrap(),
            other => panic!("unknown option {other}"),
        }
    }
    let (p, sh) = load_net(&net.expect("--net"), buckets, kl.kb());
    assert_eq!(sh.hd, 0, "pair-order takes a plain net (the warm start)");
    let mut recs = read_recs_n(&data.expect("--data"), n);
    recs.truncate(n);
    let (h, half) = (sh.h, sh.h / 2);
    let words = (2 * recs.len()).div_ceil(64);
    let mut bits = vec![0u64; h * words];
    let mut acc = vec![0.0f32; 2 * h];
    for (r, rec) in recs.iter().enumerate() {
        let s = decode(rec, 0.5, sh.buckets, false, kl);
        forward(&p, sh, &s, &mut acc);
        for side in 0..2 {
            let k = 2 * r + side;
            for j in 0..h {
                // Engine-active: the u8 clamp c >= 1.
                if (acc[side * h + j] * QA).round() >= 1.0 {
                    bits[j * words + k / 64] |= 1 << (k % 64);
                }
            }
        }
    }
    let row = |j: usize| &bits[j * words..(j + 1) * words];
    let pairs_on = |perm: &[usize]| -> f64 {
        let mut c = 0u64;
        for k in 0..half {
            c += row(perm[k]).iter().zip(row(perm[k + half])).map(|(a, b)| (a & b).count_ones() as u64).sum::<u64>();
        }
        c as f64 / (half * 2 * recs.len()) as f64
    };
    let ident: Vec<usize> = (0..h).collect();
    let mut order: Vec<usize> = (0..h).collect();
    order.sort_by_key(|&j| (std::cmp::Reverse(row(j).iter().map(|x| x.count_ones()).sum::<u32>()), j));
    let mut used = vec![false; h];
    let (mut firsts, mut seconds) = (Vec::with_capacity(half), Vec::with_capacity(half));
    for &j in &order {
        if used[j] {
            continue;
        }
        used[j] = true;
        let (mut best, mut bc) = (usize::MAX, 0u64);
        for &k in &order {
            if used[k] {
                continue;
            }
            let c: u64 = row(j).iter().zip(row(k)).map(|(a, b)| (a & b).count_ones() as u64).sum();
            if best == usize::MAX || c > bc {
                (best, bc) = (k, c);
            }
        }
        used[best] = true;
        firsts.push(j);
        seconds.push(best);
    }
    let perm: Vec<usize> = firsts.into_iter().chain(seconds).collect();
    println!("nonzero pairwise inputs: {:.2}% in file order -> {:.2}% after pairing", 100.0 * pairs_on(&ident), 100.0 * pairs_on(&perm));
    let q = permute_neurons(&p, sh, &perm);
    let out = out.expect("--out");
    File::create(&out).unwrap().write_all(&quantize(&q, sh)).unwrap();
    println!("wrote {}", out.display());
}

fn cmd_permute(args: &[String]) {
    let (mut net, mut data, mut out, mut buckets, mut kl, mut n) = (None, None, None, 1usize, NO_BUCKETS, 20000usize);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--net" => net = Some(PathBuf::from(it.next().unwrap())),
            "--data" => data = Some(PathBuf::from(it.next().unwrap())),
            "--out" => out = Some(PathBuf::from(it.next().unwrap())),
            "--buckets" => buckets = it.next().unwrap().parse().unwrap(),
            "--king-buckets" => kl = KingLayout::by_name(it.next().unwrap()),
            "--n" => n = it.next().unwrap().parse().unwrap(),
            other => panic!("unknown option {other}"),
        }
    }
    let (p, sh) = load_net(&net.expect("--net"), buckets, kl.kb());
    let mut recs = read_recs_n(&data.expect("--data"), n);
    recs.truncate(n);
    if sh.pw() {
        return permute_pairwise(&p, sh, kl, &recs, &out.expect("--out"));
    }
    let h = sh.h;
    // Engine L1 input of neuron j is nonzero iff its i16 accumulator >= 16.
    let active = |acc: &[f32], j: usize| (acc[j] * QA).round() >= 16.0;
    let mut freq = vec![0u64; h];
    let mut acts = Vec::with_capacity(recs.len());
    let mut acc = vec![0.0f32; 2 * h];
    for r in &recs {
        let s = decode(r, 0.5, sh.buckets, false, kl);
        forward(&p, sh, &s, &mut acc);
        let mut a = vec![false; 2 * h];
        for side in 0..2 {
            for j in 0..h {
                a[side * h + j] = active(&acc[side * h..], j);
                freq[j] += a[side * h + j] as u64;
            }
        }
        acts.push(a);
    }
    // Most active first. (Greedy co-activation grouping of 4-chunks was
    // tried and lost to this on g7kb8m + head: 50.8% vs 42.2% of chunks.)
    let mut perm: Vec<usize> = (0..h).collect();
    perm.sort_by_key(|&j| (std::cmp::Reverse(freq[j]), j));
    let chunks = |perm: &[usize]| -> f64 {
        let mut c = 0u64;
        for a in &acts {
            for side in 0..2 {
                for q in perm.chunks(4) {
                    c += q.iter().any(|&j| a[side * h + j]) as u64;
                }
            }
        }
        c as f64 / (acts.len() * 2 * h / 4) as f64
    };
    let ident: Vec<usize> = (0..h).collect();
    let el = freq.iter().sum::<u64>() as f64 / (acts.len() * 2 * h) as f64;
    println!("active inputs {:.1}%; nonzero 4-byte chunks {:.1}% -> {:.1}% after the permutation", 100.0 * el, 100.0 * chunks(&ident), 100.0 * chunks(&perm));
    let q = permute_neurons(&p, sh, &perm);
    let out = out.expect("--out");
    File::create(&out).unwrap().write_all(&quantize(&q, sh)).unwrap();
    println!("wrote {}", out.display());
}

/// `permute` for pairwise heads: pairs `(j, j + H/2)` move together,
/// ordered by how often their engine input (`x > 0`) is nonzero, most
/// active first, so active inputs share the engine's 4-byte chunks.
fn permute_pairwise(p: &[f32], sh: Shape, kl: &KingLayout, recs: &[Rec], out: &Path) {
    let (h, half) = (sh.h, sh.h / 2);
    let mut freq = vec![0u64; half];
    let mut acts = Vec::with_capacity(recs.len());
    let mut acc = vec![0.0f32; 2 * h];
    for r in recs {
        let s = decode(r, 0.5, sh.buckets, false, kl);
        forward(p, sh, &s, &mut acc);
        let a: Vec<bool> = (0..h).map(|i| pw_at(&acc, h, i) > 0.0).collect();
        for i in 0..h {
            freq[i % half] += a[i] as u64;
        }
        acts.push(a);
    }
    let mut pp: Vec<usize> = (0..half).collect();
    pp.sort_by_key(|&j| (std::cmp::Reverse(freq[j]), j));
    let chunks = |pp: &[usize]| -> f64 {
        let mut c = 0u64;
        for a in &acts {
            for side in 0..2 {
                for q in pp.chunks(4) {
                    c += q.iter().any(|&j| a[side * half + j]) as u64;
                }
            }
        }
        c as f64 / (acts.len() * h / 4) as f64
    };
    let ident: Vec<usize> = (0..half).collect();
    let el = freq.iter().sum::<u64>() as f64 / (acts.len() * h) as f64;
    println!("active pairwise inputs {:.1}%; nonzero 4-byte chunks {:.1}% -> {:.1}% after the permutation", 100.0 * el, 100.0 * chunks(&ident), 100.0 * chunks(&pp));
    let perm: Vec<usize> = (0..h).map(|k| if k < half { pp[k] } else { pp[k - half] + half }).collect();
    let q = permute_neurons(p, sh, &perm);
    File::create(out).unwrap().write_all(&quantize(&q, sh)).unwrap();
    println!("wrote {}", out.display());
}

/// New neuron `k` = old neuron `perm[k]`, everywhere a neuron index appears
/// (pairwise heads: `perm` must move the pairs `(j, j + H/2)` together).
fn permute_neurons(p: &[f32], sh: Shape, perm: &[usize]) -> Vec<f32> {
    let h = sh.h;
    let mut q = p.to_vec();
    for r in 0..sh.kb * INPUTS + 1 {
        // FT rows, then the FT bias (the row right after them).
        for k in 0..h {
            q[r * h + k] = p[r * h + perm[k]];
        }
    }
    for b in 0..sh.buckets {
        let o = sh.out_w() + b * 2 * h;
        for side in 0..2 {
            for k in 0..h {
                q[o + side * h + k] = p[o + side * h + perm[k]];
            }
        }
        if sh.pw() {
            let half = h / 2;
            assert!((0..half).all(|k| perm[k] < half && perm[k + half] == perm[k] + half), "pairwise permutation must move pairs together");
            let w1 = head_offs(sh, b)[0];
            for m in 0..H1 {
                for side in 0..2 {
                    let o = w1 + m * h + side * half;
                    for k in 0..half {
                        q[o + k] = p[o + perm[k]];
                    }
                }
            }
        } else if sh.hd > 0 {
            let w1 = head_offs(sh, b)[0];
            for m in 0..H1 {
                for side in 0..2 {
                    let o = w1 + m * 2 * h + side * h;
                    for k in 0..h {
                        q[o + k] = p[o + perm[k]];
                    }
                }
            }
        }
    }
    q
}

#[inline(always)]
fn sq01(z: f32) -> f32 {
    let c = z.clamp(0.0, 1.0);
    c * c
}

/// d sq01(z) / dz.
#[inline(always)]
fn dsq01(z: f32) -> f32 {
    if z > 0.0 && z < 1.0 {
        2.0 * z
    } else {
        0.0
    }
}

/// Offsets of output bucket `b`'s head params: (W1, b1, W2, b2, W3, b3).
#[inline(always)]
pub(crate) fn head_offs(sh: Shape, b: usize) -> [usize; 6] {
    let w1 = sh.head_off() + b * sh.head_len();
    let b1 = w1 + H1 * sh.head_in();
    let w2 = b1 + H1;
    let b2 = w2 + H2 * H1;
    let w3 = b2 + H2;
    [w1, b1, w2, b2, w3, w3 + H2]
}

/// The head of output bucket `b` on accumulators `acc` (2H): returns its
/// output and stores z1, z2 in `scr`. `w1t` (optional) is W1 transposed to
/// input-major `[2H][H1]` (the batch kernels keep one; it only changes the
/// memory layout, not the arithmetic): each z1[k] is summed over i in
/// ascending order either way, so reference and batch agree bit for bit.
///
/// `inp(i)` is head input `i` (`head_fwd_acc`). Pairwise heads use W1 as
/// `q_w1(W1)` (a `w1t` holds it already quantised) and, for
/// pairwise-skip, add z1[15] to the output instead of feeding it to L2.
pub(crate) fn head_forward(p: &[f32], sh: Shape, b: usize, inp: impl Fn(usize) -> f32, w1t: Option<&[f32]>, scr: &mut [f32; HS]) -> f32 {
    let n = sh.head_in();
    let [w1, b1, w2, b2, w3, b3] = head_offs(sh, b);
    let mut z = [0.0f32; H1];
    z.copy_from_slice(&p[b1..b1 + H1]);
    match w1t {
        Some(t) => {
            for i in 0..n {
                let a = inp(i);
                let row: &[f32; H1] = t[i * H1..(i + 1) * H1].try_into().unwrap();
                for k in 0..H1 {
                    z[k] += a * row[k];
                }
            }
        }
        None => {
            let w = &p[w1..w1 + H1 * n];
            let pw = sh.pw();
            for i in 0..n {
                let a = inp(i);
                for k in 0..H1 {
                    let wv = w[k * n + i];
                    z[k] += a * if pw { q_w1(wv) } else { wv };
                }
            }
        }
    }
    scr[..H1].copy_from_slice(&z);
    let ka = sh.h1_act();
    let mut out = p[b3];
    for m in 0..H2 {
        let mut zz = p[b2 + m];
        for k in 0..ka {
            zz += sq01(z[k]) * p[w2 + m * H1 + k];
        }
        scr[H1 + m] = zz;
        out += sq01(zz) * p[w3 + m];
    }
    if sh.skip() {
        out += z[H1 - 1];
    }
    out
}

/// W1 of bucket `b` transposed to `[head_in][H1]`, quantised for pairwise
/// heads (what `head_forward` multiplies by).
pub(crate) fn head_w1t(p: &[f32], sh: Shape, b: usize, t: &mut [f32]) {
    let n = sh.head_in();
    let w1 = head_offs(sh, b)[0];
    for k in 0..H1 {
        for i in 0..n {
            let w = p[w1 + k * n + i];
            t[i * H1 + k] = if sh.pw() { q_w1(w) } else { w };
        }
    }
}

/// Given dLoss/dOut `g`, the head's z gradients into `scr` (dz1, dz2).
pub(crate) fn head_backward(p: &[f32], sh: Shape, b: usize, g: f32, scr: &mut [f32; HS]) {
    let [_, _, w2, _, w3, _] = head_offs(sh, b);
    let (z, d) = scr.split_at_mut(H1 + H2);
    for m in 0..H2 {
        d[H1 + m] = g * p[w3 + m] * dsq01(z[H1 + m]);
    }
    for k in 0..sh.h1_act() {
        let mut s = 0.0f32;
        for m in 0..H2 {
            s += d[H1 + m] * p[w2 + m * H1 + k];
        }
        d[k] = s * dsq01(z[k]);
    }
    if sh.skip() {
        // The skip neuron is linear: dLoss/dz1[15] = g.
        d[H1 - 1] = g;
    }
}

/// Head small-layer gradients of one sample for W2 rows `m` with
/// `m % parts == part` (W2, b2, W3); `part == 0` also adds b1 and b3.
/// `gr` holds params from `base` on. Every element gets one add per sample.
pub(crate) fn head_small_grads(sh: Shape, b: usize, g: f32, scr: &[f32; HS], gr: &mut [f32], base: usize, part: usize, parts: usize) {
    let [_, b1, w2, b2, w3, b3] = head_offs(sh, b);
    let (z, d) = scr.split_at(H1 + H2);
    if part == 0 {
        gr[b3 - base] += g;
        for k in 0..H1 {
            gr[b1 + k - base] += d[k];
        }
    }
    let mut m = part;
    while m < H2 {
        gr[w3 + m - base] += g * sq01(z[H1 + m]);
        gr[b2 + m - base] += d[H1 + m];
        for k in 0..sh.h1_act() {
            gr[w2 + m * H1 + k - base] += d[H1 + m] * sq01(z[k]);
        }
        m += parts;
    }
}

/// Is param `i` part of a pairwise head's W1 (exported as `q_w1`)?
fn is_pw_w1(sh: Shape, i: usize) -> bool {
    sh.pw() && i >= sh.head_off() && (i - sh.head_off()) % sh.head_len() < H1 * sh.head_in()
}

fn quantize(p: &[f32], sh: Shape) -> Vec<u8> {
    let mut out = Vec::with_capacity(sh.file_bytes());
    let (fc, ftb) = (ft_clip(), sh.ft_b());
    for (i, &x) in p[..sh.len()].iter().enumerate() {
        let x = if is_pw_w1(sh, i) { q_w1(x) } else { x };
        // `--ft-clip`: training keeps these in the box already (a guard).
        let x = if fc < CLIP && i < ftb { x.clamp(-fc, fc) } else { x };
        let scale = if i < sh.out_w() {
            QA
        } else if i < sh.out_b() {
            QB
        } else if i < sh.head_off() {
            QA * QB
        } else {
            HEAD_Q
        };
        let q = (x * scale).round().clamp(-32768.0, 32767.0) as i16;
        out.extend_from_slice(&q.to_le_bytes());
    }
    out
}

fn dequantize(bytes: &[u8], sh: Shape) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .enumerate()
        .map(|(i, c)| {
            let q = i16::from_le_bytes([c[0], c[1]]) as f32;
            let scale = if i < sh.out_w() {
                QA
            } else if i < sh.out_b() {
                QB
            } else if i < sh.head_off() {
                QA * QB
            } else {
                HEAD_Q
            };
            q / scale
        })
        .collect()
}

fn load_net(path: &Path, buckets: usize, kb: usize) -> (Vec<f32>, Shape) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let sh = Shape::from_file_bytes(bytes.len(), buckets, kb).unwrap_or_else(|| {
        panic!("{}: {} bytes is no ({kb}*768->H)x2->{buckets} net", path.display(), bytes.len())
    });
    (dequantize(&bytes, sh), sh)
}

/// Warm start: a net with `kb` king buckets from `path`, which may also be a
/// one-bucket net; its 768 FT rows are then copied into every bucket.
fn load_init(path: &Path, buckets: usize, kb: usize) -> (Vec<f32>, Shape) {
    let bytes = std::fs::metadata(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())).len() as usize;
    if kb == 1 || Shape::from_file_bytes(bytes, buckets, kb).is_some() {
        return load_net(path, buckets, kb);
    }
    let (p1, s1) = load_net(path, buckets, 1);
    println!("init: {} is a one-bucket net; copying its FT rows into all {kb} king buckets", path.display());
    (expand_buckets(&p1, s1, kb), Shape { kb, ..s1 })
}

/// One-bucket params -> `kb` buckets, each a copy of the 768 FT rows.
fn expand_buckets(p1: &[f32], s1: Shape, kb: usize) -> Vec<f32> {
    assert_eq!(s1.kb, 1);
    let ft = &p1[..s1.ft_b()];
    let mut p = Vec::with_capacity(p1.len() + (kb - 1) * ft.len());
    for _ in 0..kb {
        p.extend_from_slice(ft);
    }
    p.extend_from_slice(&p1[s1.ft_b()..]);
    p
}

/// `--factorise` from scratch: `F` = the one-bucket init (the same RNG draws
/// as a KB=1 net of this shape), `W = 0`.
fn init_factor(sh: Shape, rng: &mut Rng) -> Vec<f32> {
    let s1 = Shape { kb: 1, ..sh };
    let p1 = init_params(s1, rng);
    let mut p = vec![0.0f32; sh.ft_b()];
    p.extend_from_slice(&p1[s1.ft_b()..]);
    factor_vector(p, sh, Some(&p1[..s1.ft_b()]))
}

/// `--factorise --init`: a one-bucket net goes into `F` (`W = 0`, so every
/// bucket starts as that net's rows); a net of the full bucketed shape goes
/// into `W` with `F = 0`.
fn load_init_factor(path: &Path, sh: Shape, rng: &mut Rng) -> Vec<f32> {
    let bytes = std::fs::metadata(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())).len() as usize;
    // `--head` from a plain net: add a head whose output starts at 0 (add_head).
    let mut headed = |p: Vec<f32>, s: Shape| -> Vec<f32> {
        if sh.hd > 0 && s.hd == 0 {
            println!("init: {} has no head; added one whose output starts at 0 (W3 = 0)", path.display());
            add_head(&p, Shape { kb: sh.kb, ..s }, sh.hd, rng)
        } else {
            p
        }
    };
    if Shape::from_file_bytes(bytes, sh.buckets, sh.kb).is_some() {
        let (p, s) = load_net(path, sh.buckets, sh.kb);
        assert_eq!(Shape { hd: sh.hd, ..s }, sh, "init net shape differs from --hidden/--buckets/--king-buckets");
        assert!(s.hd <= sh.hd, "init net has a head; add --head");
        println!("init: {} has all {} king buckets; factoriser starts at 0", path.display(), sh.kb);
        return factor_vector(headed(p, s), sh, None);
    }
    let (p1, s1) = load_net(path, sh.buckets, 1);
    assert_eq!(Shape { kb: sh.kb, hd: sh.hd, ..s1 }, sh, "init net shape differs from --hidden/--buckets");
    assert!(s1.hd <= sh.hd, "init net has a head; add --head");
    println!("init: {} is a one-bucket net; its FT rows become the factoriser, buckets start at 0", path.display());
    let mut p = vec![0.0f32; sh.ft_b()];
    p.extend_from_slice(&p1[s1.ft_b()..]);
    let p = headed(p, s1);
    factor_vector(p, sh, Some(&p1[..s1.ft_b()]))
}

/// A one-bucket `--init` net into a mirrored layout is exact only if that
/// net was trained mirrored (`m1`): a `none` net cannot be expressed (each
/// mirrored bucket serves kings on files x and 7-x with one row per feature),
/// so training starts from its mirrored reading instead.
fn warn_mirrored_init(path: &Path, sh: Shape, kl: &KingLayout) {
    let bytes = std::fs::metadata(path).map(|m| m.len() as usize).unwrap_or(0);
    let one_bucket = Shape::from_file_bytes(bytes, sh.buckets, 1).is_some();
    let full = sh.kb > 1 && Shape::from_file_bytes(bytes, sh.buckets, sh.kb).is_some();
    if kl.mirror && one_bucket && !full {
        println!(
            "init: note: {} is read with mirroring ({}); the start equals it exactly only if it is an m1 net, \
             otherwise the start val loss is its `eval --king-buckets m1` loss",
            path.display(),
            kl.name
        );
    }
}

/// Mean validation loss, plus the mean |eval| in cp as a scale check.
fn validate(p: &[f32], sh: Shape, kl: &KingLayout, val: &[Rec], lambda: f32, threads: usize) -> (f64, f64) {
    if val.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let chunk = val.len().div_ceil(threads);
    let parts: Vec<(f64, f64)> = std::thread::scope(|sc| {
        let hs: Vec<_> = val
            .chunks(chunk)
            .map(|part| {
                sc.spawn(move || {
                    let mut acc = vec![0.0f32; 2 * sh.h];
                    let (mut l, mut e) = (0.0f64, 0.0f64);
                    for r in part {
                        let s = decode(r, lambda, sh.buckets, false, kl);
                        let o = forward(p, sh, &s, &mut acc);
                        let d = sigmoid(o) - s.target;
                        l += (d * d) as f64;
                        e += (o * SCALE).abs() as f64;
                    }
                    (l, e)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let n = val.len() as f64;
    (parts.iter().map(|x| x.0).sum::<f64>() / n, parts.iter().map(|x| x.1).sum::<f64>() / n)
}

// ---------------------------------------------------------------- optimiser

/// A 64-byte aligned `[f32]` (the batch kernels' AdamW writes whole cache
/// lines of the FT with non-temporal stores).
#[derive(Clone)]
pub struct AVec {
    buf: Vec<Line>,
    len: usize,
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Line([f32; 16]);

impl AVec {
    fn zeros(len: usize) -> Self {
        AVec { buf: vec![Line([0.0; 16]); len.div_ceil(16)], len }
    }
}

impl From<Vec<f32>> for AVec {
    fn from(v: Vec<f32>) -> Self {
        let mut a = AVec::zeros(v.len());
        a.copy_from_slice(&v);
        a
    }
}

impl std::ops::Deref for AVec {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        // SAFETY: `Line` is 16 f32 with no padding; `len <= 16 * buf.len()`.
        unsafe { std::slice::from_raw_parts(self.buf.as_ptr() as *const f32, self.len) }
    }
}

impl std::ops::DerefMut for AVec {
    fn deref_mut(&mut self) -> &mut [f32] {
        // SAFETY: as in `deref`.
        unsafe { std::slice::from_raw_parts_mut(self.buf.as_mut_ptr() as *mut f32, self.len) }
    }
}

pub struct Adam {
    pub m: AVec,
    pub v: AVec,
    pub step: u64,
}

/// What `adam_step` needs beyond the plain net: the factoriser block (its
/// gradient is the sum of every bucket's FT-row gradient) and, for
/// `--wd-active-only`, which FT rows occurred in the batch.
struct StepCtx<'a> {
    sh: Shape,
    fac: Fac,
    active: Option<&'a [u8]>,
}

/// Sum the per-thread gradients, then one AdamW step with clipping, in parallel.
/// The v2 step, kept as the reference for `batch.rs` (tests).
#[cfg_attr(not(test), allow(dead_code))]
#[allow(clippy::too_many_arguments)]
fn adam_step(p: &mut [f32], opt: &mut Adam, grads: &[Vec<f32>], lr: f32, wd: f32, inv_batch: f32, threads: usize, cx: &StepCtx) {
    opt.step += 1;
    let (n, fl, h, kb, ft_b, active) = (cx.sh.len(), cx.fac.fl, cx.sh.h, cx.sh.kb, cx.sh.ft_b(), cx.active);
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
    let c1 = 1.0 - b1.powi(opt.step.min(1 << 20) as i32);
    let c2 = 1.0 - b2.powi(opt.step.min(1 << 20) as i32);
    let chunk = p.len().div_ceil(threads);
    std::thread::scope(|sc| {
        for (k, ((pc, mc), vc)) in p.chunks_mut(chunk).zip(opt.m.chunks_mut(chunk)).zip(opt.v.chunks_mut(chunk)).enumerate() {
            let base = k * chunk;
            sc.spawn(move || {
                for i in 0..pc.len() {
                    let gi = base + i;
                    let mut g = 0.0f32;
                    if gi < n {
                        for gr in grads {
                            g += gr[gi];
                        }
                    } else {
                        // Factoriser row element: every bucket's gradient for it.
                        let k = gi - n;
                        for b in 0..kb {
                            for gr in grads {
                                g += gr[b * fl + k];
                            }
                        }
                    }
                    g *= inv_batch;
                    mc[i] = b1 * mc[i] + (1.0 - b1) * g;
                    vc[i] = b2 * vc[i] + (1.0 - b2) * g * g;
                    let upd = (mc[i] / c1) / ((vc[i] / c2).sqrt() + eps);
                    let decay = match active {
                        Some(a) if gi < ft_b && a[gi / h] == 0 => 1.0,
                        _ => 1.0 - lr * wd,
                    };
                    let x = pc[i] * decay - lr * upd;
                    pc[i] = x.clamp(-CLIP, CLIP);
                }
            });
        }
    });
}

/// Header word 1 = output buckets | king layout id << 32 | factoriser << 40
/// (0 for `none`, so one-bucket checkpoints are unchanged). With the
/// factoriser, `p`, `m` and `v` are the training vector (net params + F).
fn ckpt_word1(sh: Shape, kl: &KingLayout, fac: Fac) -> u64 {
    // Bit 48 is the threat id on threat-inputs-v2; the head takes bit 56.
    sh.buckets as u64 | (kl.id() as u64) << 32 | (fac.on() as u64) << 40 | (sh.hd as u64) << 56
}

fn save_ckpt(path: &Path, sh: Shape, kl: &KingLayout, fac: Fac, p: &[f32], opt: &Adam, seen: u64) {
    let mut w = BufWriter::new(File::create(path).unwrap());
    w.write_all(CKPT_MAGIC).unwrap();
    for x in [sh.h as u64, ckpt_word1(sh, kl, fac), opt.step, seen] {
        w.write_all(&x.to_le_bytes()).unwrap();
    }
    for arr in [p, &opt.m[..], &opt.v[..]] {
        for x in arr {
            w.write_all(&x.to_le_bytes()).unwrap();
        }
    }
}

fn load_ckpt(path: &Path, sh: Shape, kl: &KingLayout, fac: Fac) -> (Vec<f32>, Adam, u64) {
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(&bytes[..8], CKPT_MAGIC, "not a v2 checkpoint");
    let word = |i: usize| u64::from_le_bytes(bytes[8 + 8 * i..16 + 8 * i].try_into().unwrap());
    let got = (word(0) as usize, word(1));
    assert_eq!(
        got,
        (sh.h, ckpt_word1(sh, kl, fac)),
        "checkpoint shape (H, buckets | king layout id << 32 | factorise << 40) differs"
    );
    let floats: Vec<f32> = bytes[40..].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
    let n = sh.len() + fac.fl;
    assert_eq!(floats.len(), 3 * n);
    (floats[..n].to_vec(), Adam { m: floats[n..2 * n].to_vec().into(), v: floats[2 * n..].to_vec().into(), step: word(2) }, word(3))
}

// ---------------------------------------------------------------- data feed

/// Streams records from files in order, shuffling within 1M-record chunks.
/// A batch feed for `train`: the pool feed below or `stream::Stream`.
pub trait Feeder: Send {
    fn batch(&mut self, out: &mut Vec<Rec>, n: usize);
}

impl Feeder for Feed {
    fn batch(&mut self, out: &mut Vec<Rec>, n: usize) {
        Feed::batch(self, out, n)
    }
}

struct Feed {
    files: Vec<PathBuf>,
    idx: usize,
    reader: Option<BufReader<File>>,
    buf: Vec<Rec>,
    pos: usize,
    rng: Rng,
}

impl Feed {
    const CHUNK: usize = 1 << 20;

    fn new(files: Vec<PathBuf>, seed: u64) -> Self {
        Self { files, idx: 0, reader: None, buf: Vec::new(), pos: 0, rng: Rng::new(seed) }
    }

    /// Next record, wrapping around to the first file at the end (epochs are
    /// counted in positions, not passes).
    fn refill(&mut self) {
        self.buf.clear();
        self.pos = 0;
        let mut raw = vec![0u8; Self::CHUNK * REC];
        let mut filled = 0;
        while filled < raw.len() {
            if self.reader.is_none() {
                let f = &self.files[self.idx % self.files.len()];
                self.reader = Some(BufReader::with_capacity(1 << 22, File::open(f).unwrap()));
            }
            let n = self.reader.as_mut().unwrap().read(&mut raw[filled..]).unwrap();
            if n == 0 {
                self.reader = None;
                self.idx += 1;
                if filled > 0 {
                    break;
                }
                continue;
            }
            filled += n;
        }
        filled -= filled % REC;
        self.buf.extend(raw[..filled].chunks_exact(REC).map(|c| -> Rec { c.try_into().unwrap() }));
        shuffle(&mut self.buf, &mut self.rng);
    }

    fn batch(&mut self, out: &mut Vec<Rec>, n: usize) {
        out.clear();
        while out.len() < n {
            if self.pos == self.buf.len() {
                self.refill();
            }
            let take = (n - out.len()).min(self.buf.len() - self.pos);
            out.extend_from_slice(&self.buf[self.pos..self.pos + take]);
            self.pos += take;
        }
    }
}

// ---------------------------------------------------------------- commands

fn cmd_convert(args: &[String]) {
    assert!(args.len() == 2, "usage: convert <in.txt|-> <out.bin>");
    let input: Box<dyn BufRead> = if args[0] == "-" {
        Box::new(BufReader::with_capacity(1 << 22, std::io::stdin()))
    } else {
        Box::new(BufReader::with_capacity(1 << 22, File::open(&args[0]).unwrap()))
    };
    let mut out = BufWriter::with_capacity(1 << 22, File::create(&args[1]).unwrap());
    let (mut ok, mut bad) = (0u64, 0u64);
    for line in input.lines() {
        let line = line.unwrap();
        match encode(&line) {
            Some(r) => {
                out.write_all(&r).unwrap();
                ok += 1;
            }
            None => bad += 1,
        }
    }
    out.flush().unwrap();
    eprintln!("{}: {ok} positions, {bad} skipped", args[1]);
}

fn cmd_shuffle(args: &[String]) {
    let mut out_path = None;
    let mut inputs = Vec::new();
    // `--consume <file>`: an input deleted as soon as it has been scattered, so a
    // new pool can be built from the previous one without room for both.
    let mut consume = Vec::new();
    let mut seed = 1u64;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--out" => out_path = Some(PathBuf::from(it.next().unwrap())),
            "--seed" => seed = it.next().unwrap().parse().unwrap(),
            "--consume" => {
                let p = PathBuf::from(it.next().unwrap());
                consume.push(p.clone());
                inputs.push(p);
            }
            _ => inputs.push(PathBuf::from(a)),
        }
    }
    let out_path = out_path.expect("--out required");
    let total: u64 = inputs.iter().map(|p| std::fs::metadata(p).unwrap().len() / REC as u64).sum();
    let buckets = (total / (16 << 20) + 1) as usize; // ~512 MB per bucket in RAM
    let tmp: Vec<PathBuf> = (0..buckets).map(|i| out_path.with_extension(format!("tmp{i}"))).collect();
    let mut rng = Rng::new(seed);
    {
        let mut ws: Vec<BufWriter<File>> =
            tmp.iter().map(|p| BufWriter::with_capacity(1 << 20, File::create(p).unwrap())).collect();
        for inp in &inputs {
            let mut r = BufReader::with_capacity(1 << 22, File::open(inp).unwrap());
            let mut rec = [0u8; REC];
            while r.read_exact(&mut rec).is_ok() {
                ws[rng.below(buckets)].write_all(&rec).unwrap();
            }
            if consume.contains(inp) {
                for w in ws.iter_mut() {
                    w.flush().unwrap();
                }
                std::fs::remove_file(inp).unwrap();
                eprintln!("{}: scattered and removed (--consume)", inp.display());
            }
        }
    }
    let mut out = BufWriter::with_capacity(1 << 22, File::create(&out_path).unwrap());
    for p in &tmp {
        let mut recs = read_recs(p);
        shuffle(&mut recs, &mut rng);
        for r in &recs {
            out.write_all(r).unwrap();
        }
        std::fs::remove_file(p).unwrap();
    }
    out.flush().unwrap();
    eprintln!("{}: {total} positions in {buckets} buckets", out_path.display());
}

fn cmd_eval(args: &[String]) {
    let (mut net, mut val, mut buckets, mut lambda) = (None, None, 1usize, 0.5f32);
    let mut kl = NO_BUCKETS;
    let mut threads = threads_default();
    let mut best_scale = false;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--net" => net = Some(PathBuf::from(it.next().unwrap())),
            "--val" => val = Some(PathBuf::from(it.next().unwrap())),
            "--buckets" => buckets = it.next().unwrap().parse().unwrap(),
            "--king-buckets" => kl = KingLayout::by_name(it.next().unwrap()),
            "--lambda" => lambda = it.next().unwrap().parse().unwrap(),
            "--threads" => threads = it.next().unwrap().parse().unwrap(),
            "--best-scale" => best_scale = true,
            other => panic!("unknown option {other}"),
        }
    }
    let (p, sh) = load_net(&net.expect("--net"), buckets, kl.kb());
    let val = read_recs(&val.expect("--val"));
    let (l, e) = validate(&p, sh, kl, &val, lambda, threads);
    print!("H={} buckets={} ", sh.h, sh.buckets);
    if kl.id() != 0 {
        print!("king-buckets={} ", kl.name);
    }
    println!("val positions {} loss {:.6} mean|eval| {:.1}cp", val.len(), l, e);
    if best_scale {
        let (f, lf) = best_scale_loss(&p, sh, kl, &val, lambda, threads);
        println!("best scale x{f:.4}: loss {lf:.6} mean|eval| {:.1}cp", e * f);
    }
}

/// The output scale `f` minimising validation loss (evals multiplied by `f`,
/// as `rescale --factor f` does up to rounding), and that loss. Comparing
/// nets at their own best scale measures quality with scale profiled out.
fn best_scale_loss(p: &[f32], sh: Shape, kl: &KingLayout, val: &[Rec], lambda: f32, threads: usize) -> (f64, f64) {
    let chunk = val.len().div_ceil(threads.max(1));
    let ot: Vec<(f32, f32)> = std::thread::scope(|sc| {
        let hs: Vec<_> = val
            .chunks(chunk)
            .map(|part| {
                sc.spawn(move || {
                    let mut acc = vec![0.0f32; 2 * sh.h];
                    part.iter()
                        .map(|r| {
                            let s = decode(r, lambda, sh.buckets, false, kl);
                            (forward(p, sh, &s, &mut acc), s.target)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    let loss = |f: f64| {
        ot.iter().map(|&(o, t)| (sigmoid((o as f64 * f) as f32) - t) as f64).map(|d| d * d).sum::<f64>() / ot.len() as f64
    };
    // Golden-section search on [0.5, 2]; the loss is unimodal in f in practice.
    let (mut a, mut b) = (0.5f64, 2.0f64);
    let g = (5f64.sqrt() - 1.0) / 2.0;
    let (mut x1, mut x2) = (b - g * (b - a), a + g * (b - a));
    let (mut f1, mut f2) = (loss(x1), loss(x2));
    while b - a > 1e-4 {
        if f1 < f2 {
            (b, x2, f2) = (x2, x1, f1);
            x1 = b - g * (b - a);
            f1 = loss(x1);
        } else {
            (a, x1, f1) = (x1, x2, f2);
            x2 = a + g * (b - a);
            f2 = loss(x2);
        }
    }
    let f = (a + b) / 2.0;
    (f, loss(f))
}

/// Least-squares slope of `score` on `eval` through the origin
/// (`sum(s*e) / sum(e^2)`), Pearson r, and mean |score|.
fn scale_stats(pairs: &[(f64, f64)]) -> (f64, f64, f64) {
    let n = pairs.len() as f64;
    let (mut ss, mut se, mut sss, mut see, mut sse, mut sa) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for &(s, e) in pairs {
        ss += s;
        se += e;
        sss += s * s;
        see += e * e;
        sse += s * e;
        sa += s.abs();
    }
    let slope = sse / see;
    let cov = sse / n - ss / n * (se / n);
    let r = cov / ((sss / n - (ss / n).powi(2)).sqrt() * (see / n - (se / n).powi(2)).sqrt());
    (slope, r, sa / n)
}

/// (record score, net eval) in cp, both White POV, for each record.
fn score_eval_pairs(p: &[f32], sh: Shape, kl: &KingLayout, recs: &[Rec], threads: usize) -> Vec<(f64, f64)> {
    if recs.is_empty() {
        return Vec::new();
    }
    let chunk = recs.len().div_ceil(threads.max(1));
    std::thread::scope(|sc| {
        let hs: Vec<_> = recs
            .chunks(chunk)
            .map(|part| {
                sc.spawn(move || {
                    let mut acc = vec![0.0f32; 2 * sh.h];
                    part.iter()
                        .map(|r| {
                            let s = decode(r, 0.0, sh.buckets, false, kl);
                            let o = (forward(p, sh, &s, &mut acc) * SCALE) as f64; // side to move POV
                            let e = if r[27] == 1 { -o } else { o };
                            (i16::from_le_bytes([r[24], r[25]]) as f64, e)
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    })
}

/// `scalecheck`: is the data's score scale the same as the net's? Prints
/// `slope` = least-squares slope of record score on net eval (cp, White POV).
/// ~1.0 = net-scale data; ~0.5 = data written at the engine's halved scale.
/// Records with |score| >= --max-score (mates, default 10000) are skipped.
fn cmd_scalecheck(args: &[String]) {
    let (mut net, mut data, mut buckets, mut kl) = (None, None, 1usize, NO_BUCKETS);
    let (mut n, mut threads, mut max_score) = (200_000usize, 2usize, 10_000.0f64);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut v = || it.next().unwrap_or_else(|| panic!("{a} needs a value")).clone();
        match a.as_str() {
            "--net" => net = Some(PathBuf::from(v())),
            "--data" => data = Some(PathBuf::from(v())),
            "--buckets" => buckets = v().parse().unwrap(),
            "--king-buckets" => kl = KingLayout::by_name(&v()),
            "--n" => n = v().parse().unwrap(),
            "--threads" => threads = v().parse().unwrap(),
            "--max-score" => max_score = v().parse().unwrap(),
            other => panic!("unknown option {other}"),
        }
    }
    let (p, sh) = load_net(&net.expect("--net"), buckets, kl.kb());
    let data = data.expect("--data");
    let mut bytes = Vec::new();
    File::open(&data)
        .unwrap_or_else(|e| panic!("{}: {e}", data.display()))
        .take((n * REC) as u64)
        .read_to_end(&mut bytes)
        .unwrap();
    let recs: Vec<Rec> = bytes.chunks_exact(REC).map(|c| c.try_into().unwrap()).collect();
    let all = score_eval_pairs(&p, sh, kl, &recs, threads);
    let pairs: Vec<_> = all.iter().copied().filter(|(s, _)| s.abs() < max_score).collect();
    let (slope, r, mean_abs) = scale_stats(&pairs);
    let mean_eval = pairs.iter().map(|x| x.1.abs()).sum::<f64>() / pairs.len() as f64;
    println!(
        "scalecheck {} positions {} (skipped {} with |score| >= {max_score}) slope {slope:.4} r {r:.4} mean|score| {mean_abs:.1}cp mean|eval| {mean_eval:.1}cp",
        data.display(),
        pairs.len(),
        all.len() - pairs.len(),
    );
}

// ---------------------------------------------------------------- rescale

/// Largest |output weight| the engine's fast i32 output kernel accepts
/// (`Network::small_out` in `src/nnue.rs`); larger weights fall back to the
/// slow i64 path, so `rescale` clips to it.
const OUT_W_FAST: i32 = 127;

/// How `rescale --match` turns (reference, candidate) evals into a factor.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Norm {
    /// `1 / k` with `k` the least-squares slope through 0 of candidate on
    /// reference eval: `k = sum(c*r) / sum(r*r)`. The default; see the README.
    Slope,
    /// `mean|r| / mean|c|`.
    MeanAbs,
}

/// Scale factor that brings the candidate to the reference's scale, from
/// `(reference, candidate)` eval pairs (cp, any common POV). Pairs with
/// |reference| > `max_eval` are left out (selecting on the regressor keeps
/// the slope unbiased); `max_eval <= 0` keeps all.
fn match_factor(pairs: &[(f64, f64)], max_eval: f64, norm: Norm) -> f64 {
    let keep = |r: f64| max_eval <= 0.0 || r.abs() <= max_eval;
    let (mut cr, mut rr, mut ar, mut ac) = (0.0, 0.0, 0.0, 0.0);
    for &(r, c) in pairs.iter().filter(|p| keep(p.0)) {
        cr += c * r;
        rr += r * r;
        ar += r.abs();
        ac += c.abs();
    }
    let f = match norm {
        Norm::Slope => rr / cr,
        Norm::MeanAbs => ar / ac,
    };
    assert!(f.is_finite() && f > 0.0, "cannot match scales (factor {f}): nets uncorrelated or val set empty?");
    f
}

/// Multiplies the output weights and biases of the i16 net in `bytes` by
/// `f` in place. Weights clip to +-`OUT_W_FAST`, biases to i16. Returns the
/// number of clipped (weights, biases).
fn rescale_output(bytes: &mut [u8], sh: Shape, f: f64) -> (usize, usize) {
    let (mut cw, mut cb) = (0, 0);
    for i in sh.out_w()..sh.len() {
        let q = i16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]) as f64;
        let lim = if i < sh.out_b() { OUT_W_FAST as f64 } else { i16::MAX as f64 };
        let x = (q * f).round();
        let y = x.clamp(-lim, lim);
        if y != x {
            if i < sh.out_b() {
                cw += 1;
            } else {
                cb += 1;
            }
        }
        bytes[2 * i..2 * i + 2].copy_from_slice(&(y as i16).to_le_bytes());
    }
    (cw, cb)
}

/// Sensitivities of the least-squares fit "new eval vs this net's eval" to
/// each i16 output parameter. With `c` the net's eval (cp, side to move) and
/// `c'` the eval after replacing the output layer by `q'`,
/// `sum(c' * c) = sum_j gain[j] * q'[j]` exactly (the output is linear in
/// its parameters), so `achieved factor = sum(gain*q') / sum(gain*q)` over
/// the positions used. Index `j` = parameter `out_w() + j`. Positions with
/// |c| > `max_eval` (when > 0) are left out.
fn output_gains(p: &[f32], sh: Shape, kl: &KingLayout, recs: &[Rec], max_eval: f64, threads: usize) -> Vec<f64> {
    let n_out = sh.len() - sh.out_w();
    if recs.is_empty() {
        return vec![0.0; n_out];
    }
    let chunk = recs.len().div_ceil(threads.max(1));
    let parts: Vec<Vec<f64>> = std::thread::scope(|sc| {
        let hs: Vec<_> = recs
            .chunks(chunk)
            .map(|part| {
                sc.spawn(move || {
                    let h2 = 2 * sh.h;
                    let mut g = vec![0.0f64; n_out];
                    let mut acc = vec![0.0f32; h2];
                    for r in part {
                        let s = decode(r, 0.0, sh.buckets, false, kl);
                        let c = (forward(p, sh, &s, &mut acc) * SCALE) as f64;
                        if max_eval > 0.0 && c.abs() > max_eval {
                            continue;
                        }
                        let gw = &mut g[s.bucket * h2..(s.bucket + 1) * h2];
                        for (x, a) in gw.iter_mut().zip(&acc) {
                            let a = a.clamp(0.0, 1.0) as f64;
                            *x += a * a * c;
                        }
                        g[sh.buckets * h2 + s.bucket] += c;
                    }
                    g
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut g = vec![0.0f64; n_out];
    for part in parts {
        for (x, y) in g.iter_mut().zip(part) {
            *x += y;
        }
    }
    let nw = sh.out_b() - sh.out_w();
    for (j, x) in g.iter_mut().enumerate() {
        *x *= SCALE as f64 / if j < nw { QB as f64 } else { (QA * QB) as f64 };
    }
    g
}

/// Output layer of `bytes` as i16.
fn out_params(bytes: &[u8], sh: Shape) -> Vec<i16> {
    bytes[2 * sh.out_w()..2 * sh.len()].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect()
}

/// Rounds `f * q` (the original output layer `q`) to integers so that the
/// net's evals come out at exactly `f` times the original in the
/// least-squares sense of `output_gains`, instead of what plain rounding
/// gives. Plain rounding is biased because output weights are small (g3f:
/// mean |w| 11.5, mode 6; 6 * 0.92 rounds back to 6), so x0.92 by plain
/// rounding gave g3f an effective x0.935. Starting from plain rounding, the
/// cheapest moves (the parameters whose `f*q` lies closest to the rounding
/// midpoint, per unit of gain) are rounded the other way until the
/// achieved factor is as close to `f` as it gets; no parameter ends up more
/// than one unit from `f*q`. Returns (new layer, plain-rounding factor,
/// achieved factor, parameters re-rounded).
fn round_to_factor(q: &[i16], gains: &[f64], f: f64, n_weights: usize) -> (Vec<i16>, f64, f64, usize) {
    let lim = |j: usize| if j < n_weights { OUT_W_FAST as f64 } else { i16::MAX as f64 };
    let t: Vec<f64> = q.iter().map(|&x| x as f64 * f).collect();
    let mut out: Vec<f64> = t.iter().enumerate().map(|(j, x)| x.round().clamp(-lim(j), lim(j))).collect();
    let dot = |v: &[f64]| v.iter().zip(gains).map(|(a, b)| a * b).sum::<f64>();
    let base = q.iter().zip(gains).map(|(&a, b)| a as f64 * b).sum::<f64>();
    let plain = dot(&out) / base;
    let mut d = f * base - dot(&out);
    // (cost per unit gain, index, step)
    let mut moves: Vec<(f64, usize, f64)> = (0..q.len())
        .filter_map(|j| {
            let e = t[j] - out[j];
            let step = if e > 0.0 { 1.0 } else { -1.0 };
            let ok = e != 0.0 && (step * gains[j]).signum() == d.signum() && (out[j] + step).abs() <= lim(j);
            ok.then(|| ((1.0 - 2.0 * e.abs()) / gains[j].abs(), j, step))
        })
        .collect();
    moves.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut flips = 0;
    for (_, j, step) in moves {
        let nd = d - step * gains[j];
        if nd.abs() < d.abs() {
            out[j] += step;
            d = nd;
            flips += 1;
        }
    }
    let achieved = dot(&out) / base;
    (out.into_iter().map(|x| x as i16).collect(), plain, achieved, flips)
}

/// `rescale`: multiply a net's output layer (weights + bias) by `--factor`,
/// or by the factor that matches `--match ref.bin`'s scale on `--val`.
/// Scaling the output layer scales every eval by the same factor (SCReLU
/// feeds the output linearly), up to i16 rounding.
fn cmd_rescale(args: &[String]) {
    let (mut net, mut out, mut buckets, mut kl) = (None::<PathBuf>, None::<PathBuf>, 1usize, NO_BUCKETS);
    let (mut factor, mut reference, mut val) = (None::<f64>, None::<PathBuf>, None::<PathBuf>);
    let (mut ref_buckets, mut ref_kl) = (None::<usize>, None::<&KingLayout>);
    let (mut norm, mut max_eval, mut n, mut threads, mut lambda) = (Norm::Slope, 1500.0f64, 0usize, 2usize, 0.5f32);
    let mut plain = false;
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut v = || it.next().unwrap_or_else(|| panic!("{a} needs a value")).clone();
        match a.as_str() {
            "--net" => net = Some(PathBuf::from(v())),
            "--out" => out = Some(PathBuf::from(v())),
            "--buckets" => buckets = v().parse().unwrap(),
            "--king-buckets" => kl = KingLayout::by_name(&v()),
            "--factor" => factor = Some(v().parse().unwrap()),
            "--match" => reference = Some(PathBuf::from(v())),
            "--val" => val = Some(PathBuf::from(v())),
            "--ref-buckets" => ref_buckets = Some(v().parse().unwrap()),
            "--ref-king-buckets" => ref_kl = Some(KingLayout::by_name(&v())),
            "--norm" => {
                norm = match v().as_str() {
                    "slope" => Norm::Slope,
                    "mean-abs" => Norm::MeanAbs,
                    o => panic!("--norm {o}: one of slope, mean-abs"),
                }
            }
            "--max-eval" => max_eval = v().parse().unwrap(),
            "--n" => n = v().parse().unwrap(),
            "--threads" => threads = v().parse().unwrap(),
            "--lambda" => lambda = v().parse().unwrap(),
            "--plain" => plain = true,
            other => panic!("unknown option {other}"),
        }
    }
    let net = net.expect("--net");
    let out = out.expect("--out");
    assert!(factor.is_some() != reference.is_some(), "pass exactly one of --factor F, --match ref.bin");
    let mut bytes = std::fs::read(&net).unwrap_or_else(|e| panic!("{}: {e}", net.display()));
    let sh = Shape::from_file_bytes(bytes.len(), buckets, kl.kb())
        .unwrap_or_else(|| panic!("{}: {} bytes is no ({}*768->H)x2->{buckets} net", net.display(), bytes.len(), kl.kb()));
    let val = val.map(|path| {
        let mut recs = read_recs(&path);
        if n > 0 {
            recs.truncate(n);
        }
        (path, recs)
    });
    let p = dequantize(&bytes, sh);
    let mut ref_eval = None;
    let f = match (factor, &reference) {
        (Some(f), _) => f,
        (None, Some(rp)) => {
            let (path, recs) = val.as_ref().expect("--match needs --val");
            let rkl = ref_kl.unwrap_or(kl);
            let (rp_, rsh) = load_net(rp, ref_buckets.unwrap_or(buckets), rkl.kb());
            let r = score_eval_pairs(&rp_, rsh, rkl, recs, threads);
            let c = score_eval_pairs(&p, sh, kl, recs, threads);
            let pairs: Vec<(f64, f64)> = r.iter().zip(&c).map(|(r, c)| (r.1, c.1)).collect();
            let (fs, fm) = (match_factor(&pairs, max_eval, Norm::Slope), match_factor(&pairs, max_eval, Norm::MeanAbs));
            let (_, corr, _) = scale_stats(&pairs);
            let kept = pairs.iter().filter(|p| max_eval <= 0.0 || p.0.abs() <= max_eval).count();
            println!(
                "match {} on {} ({kept} of {} positions with |ref| <= {max_eval}cp): r {corr:.4}, slope factor {fs:.4}, mean-abs factor {fm:.4}",
                rp.display(),
                path.display(),
                pairs.len(),
            );
            ref_eval = Some(r);
            if norm == Norm::Slope {
                fs
            } else {
                fm
            }
        }
        _ => unreachable!(),
    };
    let q0 = out_params(&bytes, sh);
    let nw = sh.out_b() - sh.out_w();
    let (cw, cb) = rescale_output(&mut bytes, sh, f);
    match &val {
        Some((path, recs)) if !plain => {
            let gains = output_gains(&p, sh, kl, recs, max_eval, threads);
            let (q1, fp, fa, flips) = round_to_factor(&q0, &gains, f, nw);
            for (j, x) in q1.iter().enumerate() {
                let i = sh.out_w() + j;
                bytes[2 * i..2 * i + 2].copy_from_slice(&x.to_le_bytes());
            }
            println!(
                "rounding on {}: plain rounding gives x{fp:.4}, {flips} parameters re-rounded -> x{fa:.4}",
                path.display()
            );
        }
        _ => println!("plain rounding (no --val, or --plain): the achieved factor can be off by ~1-2%"),
    }
    let maxw = out_params(&bytes, sh)[..nw].iter().map(|w| (*w as i32).abs()).max().unwrap_or(0);
    File::create(&out).unwrap().write_all(&bytes).unwrap();
    println!(
        "wrote {} factor {f:.4}: clipped {cw} of {nw} output weights to +-{OUT_W_FAST} (max |w| now {maxw}), {cb} biases",
        out.display(),
    );
    if cw > 0 {
        println!("warning: {cw} output weights clipped; the achieved scale is below {f:.4}");
    }
    if let Some((path, recs)) = &val {
        let q = dequantize(&bytes, sh);
        let (l0, e0) = validate(&p, sh, kl, recs, lambda, threads);
        let (l1, e1) = validate(&q, sh, kl, recs, lambda, threads);
        print!("{}: loss {l0:.6} -> {l1:.6}, mean|eval| {e0:.1} -> {e1:.1}cp", path.display());
        if let Some(r) = &ref_eval {
            let c = score_eval_pairs(&q, sh, kl, recs, threads);
            let pairs: Vec<(f64, f64)> = r.iter().zip(&c).map(|(r, c)| (r.1, c.1)).collect();
            let er = r.iter().map(|x| x.1.abs()).sum::<f64>() / r.len() as f64;
            // Residual factor after rescaling: 1.0 = scales matched.
            let rs = match_factor(&pairs, max_eval, Norm::Slope);
            let rm = match_factor(&pairs, max_eval, Norm::MeanAbs);
            print!(" (reference {er:.1}cp); residual factor slope {rs:.4} mean-abs {rm:.4}");
        }
        println!();
    }
}

fn cmd_train(args: &[String], gpu: Option<&MakeBackend>) {
    let mut data = Vec::new();
    let mut val_path = None;
    let mut out = PathBuf::from("net.bin");
    let mut sh = Shape { h: 256, buckets: 1, kb: 1, hd: 0 };
    let mut kl = NO_BUCKETS;
    let (mut epochs, mut epoch_size) = (10u64, 0u64);
    let (mut batch, mut lr, mut lr_end, mut wd, mut lambda) = (16384usize, 1e-3f32, 1e-5f32, 0.0f32, 0.5f32);
    let (mut threads, mut seed, mut mirror) = (threads_default(), 1u64, false);
    let (mut init, mut resume, mut ckpt) = (None::<PathBuf>, None::<PathBuf>, None::<PathBuf>);
    let (mut exact, mut sub_batch, mut max_batches) = (false, 0usize, u64::MAX);
    let (mut factorise, mut wd_active, mut keep_best) = (false, None::<bool>, false);
    let mut half = false;
    // Recipe options (off by default = the old behaviour, bit for bit).
    let (mut lambda_end, mut wdl_skip) = (None::<f32>, 0.0f32);
    // Streaming loader (`stream.rs`): packed files, directories, manifests,
    // or any data with `--shuffle-buffer`.
    let (mut shuffle_buffer, mut loader_threads, mut stride) = (None::<usize>, 1usize, 1u64);
    // `--chunk-subset k`: train on every k-th chunk of each source only (the
    // records `label --chunk-subset k` relabels); 1 = all.
    let mut chunk_subset = 1usize;
    // `--loss-select DROP[,FLOOR[,ALPHA]]` (+ `--loss-select-from T`):
    // online data selection by the current model's per-cell loss.
    let (mut loss_select, mut select_from, mut select_warmup) = (None::<SelCfg>, 0.0f32, None::<u64>);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut v = || it.next().unwrap_or_else(|| panic!("missing value for {a}")).clone();
        match a.as_str() {
            "--data" => data.push(PathBuf::from(v())),
            "--val" => val_path = Some(PathBuf::from(v())),
            "--out" => out = PathBuf::from(v()),
            "--hidden" => sh.h = v().parse().unwrap(),
            "--buckets" => sh.buckets = v().parse().unwrap(),
            "--king-buckets" => kl = KingLayout::by_name(&v()),
            "--epochs" => epochs = v().parse().unwrap(),
            "--epoch-size" => epoch_size = v().parse().unwrap(),
            "--batch" => batch = v().parse().unwrap(),
            "--lr" => lr = v().parse().unwrap(),
            "--lr-end" => lr_end = v().parse().unwrap(),
            "--wd" => wd = v().parse().unwrap(),
            "--lambda" => lambda = v().parse().unwrap(),
            "--lambda-end" => lambda_end = Some(v().parse().unwrap()),
            "--wdl-skip" => wdl_skip = v().parse().unwrap(),
            "--threads" => threads = v().parse().unwrap(),
            "--seed" => seed = v().parse().unwrap(),
            "--mirror" => mirror = true,
            "--init" => init = Some(PathBuf::from(v())),
            "--resume" => resume = Some(PathBuf::from(v())),
            "--checkpoint" => ckpt = Some(PathBuf::from(v())),
            "--exact" => exact = true,
            "--sub-batch" => sub_batch = v().parse().unwrap(),
            "--max-batches" => max_batches = v().parse().unwrap(),
            "--factorise" | "--factorize" => factorise = true,
            "--wd-active-only" => wd_active = Some(true),
            "--no-wd-active-only" => wd_active = Some(false),
            "--keep-best" => keep_best = true,
            "--head" => sh.hd = 1,
            "--head-pairwise" => sh.hd = 2,
            "--head-pairwise-skip" => sh.hd = 3,
            "--ft-clip" => {
                let c: f32 = v().parse().unwrap();
                assert!(c > 0.0 && c <= CLIP, "--ft-clip must be in (0, {CLIP}]");
                FT_CLIP.store(c.to_bits(), std::sync::atomic::Ordering::Relaxed)
            }
            "--ft-l1" => FT_L1.store(v().parse::<f32>().unwrap().to_bits(), std::sync::atomic::Ordering::Relaxed),
            "--half" => half = true,
            "--shuffle-buffer" => shuffle_buffer = Some(v().parse().unwrap()),
            "--loader-threads" => loader_threads = v().parse().unwrap(),
            "--stream-stride" => stride = v().parse().unwrap(),
            "--chunk-subset" => chunk_subset = v().parse().unwrap(),
            "--loss-select" => loss_select = Some(SelCfg::parse(&v())),
            "--loss-select-from" => select_from = v().parse().unwrap(),
            "--loss-select-warmup" => select_warmup = Some(v().parse().unwrap()),
            other => panic!("unknown option {other}"),
        }
    }
    assert!(!data.is_empty(), "--data required");
    sh.kb = kl.kb();
    assert!(!factorise || sh.kb > 1, "--factorise needs a king-bucket layout with KB > 1");
    let fac = Fac::new(sh, factorise);
    let wd_active = wd_active.unwrap_or(sh.kb > 1);
    let streaming = shuffle_buffer.is_some() || stride > 1 || chunk_subset > 1 || stream::wanted(&data);
    let sources = if streaming { stream::subset(stream::open_sources(&data), chunk_subset) } else { Vec::new() };
    if epoch_size == 0 {
        epoch_size = if streaming {
            sources.iter().map(|s| s.positions()).sum()
        } else {
            data.iter().map(|p| std::fs::metadata(p).unwrap().len() / REC as u64).sum()
        };
    }
    let total = epochs * epoch_size;
    let ckpt = ckpt.unwrap_or_else(|| out.with_extension("ckpt"));

    let mut rng = Rng::new(seed);
    if let (None, Some(i)) = (&resume, &init) {
        warn_mirrored_init(i, sh, kl);
    }
    let (mut p, mut opt, mut seen) = match (&resume, &init) {
        (Some(r), _) => load_ckpt(r, sh, kl, fac),
        (None, Some(i)) => {
            let p = if fac.on() {
                load_init_factor(i, sh, &mut rng)
            } else {
                let (mut p, s) = load_init(i, sh.buckets, sh.kb);
                if sh.hd > 0 && s.hd == 0 {
                    p = add_head(&p, Shape { hd: 0, ..sh }, sh.hd, &mut rng);
                    println!("init: {} has no head; added one whose output starts at 0 (W3 = 0)", i.display());
                } else {
                    assert_eq!(s, sh, "init net shape differs from --hidden/--buckets/--king-buckets/--head");
                }
                p
            };
            let n = p.len();
            (p.into_iter().map(|x| x.clamp(-CLIP, CLIP)).collect(), Adam { m: AVec::zeros(n), v: AVec::zeros(n), step: 0 }, 0)
        }
        (None, None) => {
            let p = if fac.on() { init_factor(sh, &mut rng) } else { init_params(sh, &mut rng) };
            let n = p.len();
            (p, Adam { m: AVec::zeros(n), v: AVec::zeros(n), step: 0 }, 0)
        }
    };
    if ft_clip() < CLIP {
        clip_ft(&mut p, sh, fac);
        assert!(std::env::var_os("NNUE_PAIR").is_none(), "--ft-clip: NNUE_PAIR is not supported");
        println!("ft-clip {}: exported FT weights within +-{}", ft_clip(), (ft_clip() * QA).round());
    }
    let mut p = AVec::from(p);
    // Effective (merged) net params; only a separate buffer with the factoriser.
    let mut merged = if fac.on() { vec![0.0f32; sh.len()] } else { Vec::new() };
    if fac.on() {
        merge_factor(&p, sh, fac, &mut merged);
    }
    let val = val_path.as_deref().map(read_recs).unwrap_or_default();
    assert!(!keep_best || !val.is_empty(), "--keep-best needs --val");
    let mut kb_note = if kl.id() != 0 { format!(" king-buckets={} (KB={})", kl.name, sh.kb) } else { String::new() };
    if fac.on() {
        kb_note += " factorised";
    }
    if wd_active {
        kb_note += " wd-active-only";
    }
    let mut recipe_note = String::new();
    if let Some(e) = lambda_end {
        recipe_note += &format!(" lambda-end={e} (linear in positions seen; val loss uses --lambda)");
    }
    if wdl_skip > 0.0 {
        recipe_note += &format!(" wdl-skip={wdl_skip}");
    }
    if chunk_subset > 1 {
        recipe_note += &format!(" chunk-subset={chunk_subset}");
    }
    let mut select = loss_select.map(|c| {
        let mut s = LossSelect::new(SelCfg { from: select_from, ..c });
        s.warmup = select_warmup.unwrap_or(s.warmup);
        s
    });
    if let Some(s) = &select {
        let c = s.cfg;
        recipe_note += &format!(" loss-select drop={} floor={} alpha={} from={}", c.drop, c.floor, c.alpha, c.from);
    }
    println!(
        "train H={} buckets={}{kb_note} params={} epochs={epochs} x {epoch_size} batch={batch} lr {lr}->{lr_end} wd={wd} lambda={lambda} mirror={mirror} threads={threads} val={}{recipe_note}",
        sh.h,
        sh.buckets,
        sh.len(),
        val.len()
    );
    let pm0 = if fac.on() { &merged[..] } else { &p[..] };
    let (vl, ve) = validate(pm0, sh, kl, &val, lambda, threads);
    let q0 = quantize(pm0, sh);
    let (ql0, _) = validate(&dequantize(&q0, sh), sh, kl, &val, lambda, threads);
    println!("start val loss {vl:.6} (quantized {ql0:.6}) mean|eval| {ve:.1}cp");
    // --keep-best: (quantized val loss, epoch, net bytes) of the best net so
    // far; the start net (epoch 0: the --init / --resume net) competes too.
    let mut best = keep_best.then(|| (ql0, seen / epoch_size, q0));

    let cfg = BackendCfg { sh, fl: fac.fl, wd_active, exact, sub_batch, batch, half };
    let mut bt: Box<dyn Backend> = match gpu {
        Some(mk) => mk(&cfg),
        None => Box::new(batch::BatchTrainer::with_half(sh, sub_batch, exact, fac.fl, wd_active, half)),
    };
    println!("{}", bt.describe());
    // Loader thread: feed + shuffle + the per-batch mirror flags (the same
    // RNG streams as before: `seed_b` from `rng`, one RNG per 256-record
    // chunk), a few batches ahead of the trainer.
    let (tx, rx) = std::sync::mpsc::sync_channel::<(Vec<Rec>, Vec<bool>)>(4);
    // --wdl-skip counters: records read, records dropped.
    let skip_stats = std::sync::Arc::new([std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)]);
    // --loss-select: records past --wdl-skip, records dropped by selection.
    let sel_stats = std::sync::Arc::new([std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)]);
    let sel_shared = select.as_ref().map(|s| (s.keep.clone(), s.mass.clone()));
    let loader = {
        let mut feed: Box<dyn Feeder> = if streaming {
            let cap = shuffle_buffer.unwrap_or(stream::DEFAULT_BUFFER);
            println!("streaming {} sources, shuffle buffer {cap}, stride {stride}, {loader_threads} decoder threads", sources.len());
            Box::new(stream::Stream::with_stride(sources, cap, loader_threads, seed ^ 0xF00D ^ seen, stride))
        } else {
            Box::new(Feed::new(data, seed ^ 0xF00D ^ seen))
        };
        let mut rng = Rng(rng.0);
        // --wdl-skip: its own RNG stream, so the shuffle and mirror streams
        // are the same as without it; refills until the batch is full.
        let mut skip_rng = Rng::new(seed ^ 0x5EED_D15A_6EE0 ^ seen);
        let skip_stats = skip_stats.clone();
        let sel_stats = sel_stats.clone();
        // --loss-select: another RNG stream of its own.
        let mut sel_rng = Rng::new(seed ^ 0x10_55E1 ^ seen);
        let mut tmp = Vec::new();
        std::thread::spawn(move || loop {
            let mut recs = Vec::with_capacity(batch);
            if let Some((keep, mass)) = &sel_shared {
                use std::sync::atomic::Ordering::Relaxed;
                let (mut read, mut dropped, mut passed, mut sdrop) = (0u64, 0u64, 0u64, 0u64);
                let mut cnt = [0u64; SEL_CELLS];
                while recs.len() < batch {
                    feed.batch(&mut tmp, batch - recs.len());
                    for r in &tmp {
                        read += 1;
                        if wdl_skip > 0.0 {
                            let u = (skip_rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
                            if u < wdl_skip_prob(r, wdl_skip) {
                                dropped += 1;
                                continue;
                            }
                        }
                        passed += 1;
                        let c = sel_cell(r);
                        cnt[c] += 1;
                        let u = (sel_rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
                        if u >= f32::from_bits(keep[c].load(Relaxed)) {
                            sdrop += 1;
                        } else {
                            recs.push(*r);
                        }
                    }
                }
                for (m, c) in mass.iter().zip(cnt) {
                    m.fetch_add(c, Relaxed);
                }
                skip_stats[0].fetch_add(read, Relaxed);
                skip_stats[1].fetch_add(dropped, Relaxed);
                sel_stats[0].fetch_add(passed, Relaxed);
                sel_stats[1].fetch_add(sdrop, Relaxed);
            } else if wdl_skip > 0.0 {
                let (mut read, mut dropped) = (0u64, 0u64);
                while recs.len() < batch {
                    feed.batch(&mut tmp, batch - recs.len());
                    for r in &tmp {
                        read += 1;
                        let u = (skip_rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
                        if u < wdl_skip_prob(r, wdl_skip) {
                            dropped += 1;
                        } else {
                            recs.push(*r);
                        }
                    }
                }
                skip_stats[0].fetch_add(read, std::sync::atomic::Ordering::Relaxed);
                skip_stats[1].fetch_add(dropped, std::sync::atomic::Ordering::Relaxed);
            } else {
                feed.batch(&mut recs, batch);
            }
            let seed_b = rng.next_u64();
            let mut flags = vec![false; recs.len()];
            if mirror {
                for (c, fl) in flags.chunks_mut(256).enumerate() {
                    let mut mr = Rng::new(seed_b ^ c as u64);
                    for x in fl {
                        *x = mr.next_u64() & 1 == 1;
                    }
                }
            }
            if tx.send((recs, flags)).is_err() {
                return;
            }
        })
    };
    let started = Instant::now();
    let start_seen = seen;
    let mut epoch_loss = 0.0f64;
    let mut epoch_n = 0u64;
    let mut ep = seen / epoch_size;
    let mut batches = 0u64;
    let mut sel_recent = std::collections::VecDeque::<(u64, Vec<Rec>)>::new();
    let mut sel_last = u64::MAX;
    batch::Pool::with(threads, |pool| {
        while seen < total && batches < max_batches {
            let t = seen as f64 / total as f64;
            let cur_lr = lr_end + 0.5 * (lr - lr_end) * (1.0 + (std::f64::consts::PI * t).cos() as f32);
            let cur_lambda = lambda_at(lambda, lambda_end, t);
            let (recs, flags) = rx.recv().unwrap();
            let loss = bt.step(pool, &mut p, &mut opt, &recs, &flags, cur_lambda, kl, cur_lr, wd);
            if let Some(s) = select.as_mut() {
                // A pipelined backend returns the losses of an earlier
                // batch: keep the last few batches' records by index.
                sel_recent.push_back((batches, recs.clone()));
                if sel_recent.len() > 4 {
                    sel_recent.pop_front();
                }
                match bt.sample_losses() {
                    Some((i, l)) => {
                        if i != sel_last {
                            sel_last = i;
                            let r = &sel_recent.iter().find(|x| x.0 == i).expect("--loss-select: losses of an unknown batch").1;
                            s.observe(r, l, t);
                        }
                    }
                    None => assert!(batches < 4, "--loss-select needs a backend with per-sample losses (the CUDA trainer)"),
                }
            }
            seen += recs.len() as u64;
            batches += 1;
            epoch_loss += loss;
            epoch_n += recs.len() as u64;

            if seen / epoch_size != (seen - recs.len() as u64) / epoch_size || seen >= total || batches == max_batches {
                ep += 1;
                epoch_loss += bt.flush(&mut p, &mut opt);
                let secs = started.elapsed().as_secs_f64();
                bt.export(&mut p, &mut opt);
                if fac.on() {
                    merge_factor(&p, sh, fac, &mut merged);
                }
                let pm = if fac.on() { &merged[..] } else { &p[..] };
                let (vl, ve) = validate(pm, sh, kl, &val, lambda, threads);
                let q = quantize(pm, sh);
                let (ql, _) = validate(&dequantize(&q, sh), sh, kl, &val, lambda, threads);
                let path = out.with_extension(format!("e{ep}.bin"));
                File::create(&path).unwrap().write_all(&q).unwrap();
                if let Some(b) = best.as_mut().filter(|b| ql < b.0) {
                    *b = (ql, ep, q.clone());
                }
                save_ckpt(&ckpt, sh, kl, fac, &p, &opt, seen);
                let mut extra = String::new();
                if lambda_end.is_some() {
                    extra += &format!(" lambda {cur_lambda:.4}");
                }
                if let Some(s) = &select {
                    let passed = sel_stats[0].load(std::sync::atomic::Ordering::Relaxed);
                    let dropped = sel_stats[1].load(std::sync::atomic::Ordering::Relaxed);
                    extra += &format!(
                        " loss-select dropped {dropped}/{passed} ({:.2}%, now keeping {:.1}%)",
                        100.0 * dropped as f64 / passed.max(1) as f64,
                        100.0 * s.kept_fraction()
                    );
                }
                if wdl_skip > 0.0 {
                    let read = skip_stats[0].load(std::sync::atomic::Ordering::Relaxed);
                    let dropped = skip_stats[1].load(std::sync::atomic::Ordering::Relaxed);
                    extra += &format!(" wdl-skip dropped {dropped}/{read} ({:.2}%)", 100.0 * dropped as f64 / read.max(1) as f64);
                }
                println!(
                    "epoch {ep} lr {cur_lr:.2e} train {:.6} val {vl:.6} (quantized {ql:.6}) mean|eval| {ve:.1}cp {:.0} pos/s -> {}{extra}",
                    epoch_loss / epoch_n as f64,
                    (seen - start_seen) as f64 / secs,
                    path.display()
                );
                epoch_loss = 0.0;
                epoch_n = 0;
            }
        }
    });
    drop(rx);
    loader.join().unwrap();
    if fac.on() {
        merge_factor(&p, sh, fac, &mut merged);
    }
    let mut q = quantize(if fac.on() { &merged } else { &p }, sh);
    if let Some((bl, be, bq)) = best {
        println!("keep-best: epoch {be} (quantized val {bl:.6}) is the output");
        q = bq;
    }
    File::create(&out).unwrap().write_all(&q).unwrap();
    println!("wrote {} ({} bytes, H={} buckets={}{kb_note})", out.display(), q.len(), sh.h, sh.buckets);
}

/// `buckets` statistics of a sample: output-bucket counts, results and
/// the expected `--wdl-skip` drop fraction per strength.
#[derive(Clone, Default)]
struct BucketStats {
    n: u64,
    counts: Vec<u64>,
    /// White wins, draws (White POV).
    wins: u64,
    draws: u64,
    /// Sum of drop probabilities per `--wdl-skip` strength.
    drop: Vec<f64>,
}

impl BucketStats {
    fn new(buckets: usize, strengths: usize) -> Self {
        Self { counts: vec![0; buckets], drop: vec![0.0; strengths], ..Default::default() }
    }
    fn add(&mut self, r: &Rec, strengths: &[f32]) {
        let pieces = u64::from_le_bytes(r[..8].try_into().unwrap()).count_ones() as usize;
        let b = self.counts.len();
        self.counts[out_bucket(pieces, b)] += 1;
        self.n += 1;
        self.wins += (r[26] == 2) as u64;
        self.draws += (r[26] == 1) as u64;
        for (d, &st) in self.drop.iter_mut().zip(strengths) {
            *d += wdl_skip_prob(r, st) as f64;
        }
    }
    fn merge(&mut self, o: &Self) {
        self.n += o.n;
        self.wins += o.wins;
        self.draws += o.draws;
        self.counts.iter_mut().zip(&o.counts).for_each(|(a, b)| *a += b);
        self.drop.iter_mut().zip(&o.drop).for_each(|(a, b)| *a += b);
    }
    fn line(&self, name: &str, strengths: &[f32]) -> String {
        let n = self.n.max(1) as f64;
        let mut l = format!("{name:<40} n={:<11}", self.n);
        for c in &self.counts {
            l += &format!(" {:5.1}", 100.0 * *c as f64 / n);
        }
        let losses = self.n - self.wins - self.draws;
        l += &format!(
            " | W {:4.1} D {:4.1} L {:4.1} |",
            100.0 * self.wins as f64 / n,
            100.0 * self.draws as f64 / n,
            100.0 * losses as f64 / n
        );
        for (d, st) in self.drop.iter().zip(strengths) {
            l += &format!(" skip{st}={:.2}%", 100.0 * d / n);
        }
        l
    }
}

/// Up to about `max` records of `path` spread evenly over the file (whole
/// packed chunks / 1M-record blocks at even spacing), or all of it.
/// Returns the file's total position count.
fn sample_file(path: &Path, max: u64, mut f: impl FnMut(&Rec)) -> u64 {
    if packed::is_packed(path) {
        let pf = packed::PackedFile::open(path).unwrap_or_else(|e| panic!("{e}"));
        let file = File::open(path).unwrap();
        let nc = pf.chunks.len().max(1);
        let avg = (pf.positions / nc as u64).max(1);
        let k = (max.div_ceil(avg).min(nc as u64) as usize).max(1);
        let (mut buf, mut recs) = (Vec::new(), Vec::new());
        for j in 0..k.min(pf.chunks.len()) {
            recs.clear();
            pf.read_chunk(&file, j * nc / k, &mut buf, &mut recs).unwrap_or_else(|e| panic!("{e}"));
            recs.iter().for_each(&mut f);
        }
        pf.positions
    } else if path.extension().and_then(|e| e.to_str()) == Some("bin") {
        use std::io::Seek;
        const BLOCK: u64 = 1 << 20;
        let total = std::fs::metadata(path).unwrap().len() / REC as u64;
        let nb = total.div_ceil(BLOCK).max(1);
        let k = max.div_ceil(BLOCK).clamp(1, nb);
        let mut file = File::open(path).unwrap();
        let mut raw = vec![0u8; (BLOCK as usize) * REC];
        for j in 0..k {
            let start = j * nb / k * BLOCK;
            let n = BLOCK.min(total.saturating_sub(start)) as usize;
            file.seek(std::io::SeekFrom::Start(start * REC as u64)).unwrap();
            file.read_exact(&mut raw[..n * REC]).unwrap();
            raw[..n * REC].chunks_exact(REC).for_each(|c| f(c.try_into().unwrap()));
        }
        total
    } else {
        let mut n = 0;
        packed::for_each_record(path.to_str().unwrap(), |r| {
            n += 1;
            f(r)
        });
        n
    }
}

/// `buckets [--buckets 8] [--max-per-file N] [--wdl-skip s1,s2,..]
/// [--threads 1] ([--source LABEL] --data PATH...)...` (`--source` and
/// `--max-per-file` apply to the `--data` after them): the distribution of
/// positions over the output (material) buckets, by the trainer's bucket
/// function, per file, per source (`--source` labels the `--data` after
/// it; default: the file's parent directory) and overall, with the result
/// mix and the expected `--wdl-skip` drop fraction at each strength (the
/// mean drop probability, no sampling). `--data` takes files, directories
/// and manifests like `train`.
fn cmd_buckets(args: &[String]) {
    let (mut buckets, mut max, mut threads) = (8usize, u64::MAX, 1usize);
    let mut strengths: Vec<f32> = Vec::new();
    let mut label: Option<String> = None;
    let mut files: Vec<(String, PathBuf, u64)> = Vec::new();
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut v = || it.next().unwrap_or_else(|| panic!("missing value for {a}")).clone();
        match a.as_str() {
            "--buckets" => buckets = v().parse().unwrap(),
            "--max-per-file" => max = v().parse().unwrap(),
            "--threads" => threads = v().parse().unwrap(),
            "--wdl-skip" => strengths = v().split(',').map(|x| x.parse().unwrap()).collect(),
            "--source" => label = Some(v()),
            "--data" => {
                for f in stream::expand(&[PathBuf::from(v())]) {
                    let l = label.clone().unwrap_or_else(|| {
                        f.parent().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
                    });
                    files.push((l, f, max));
                }
            }
            other => panic!("unknown option {other}"),
        }
    }
    assert!(!files.is_empty(), "--data required");
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results = std::sync::Mutex::new(vec![None::<(BucketStats, u64)>; files.len()]);
    std::thread::scope(|sc| {
        for _ in 0..threads.max(1) {
            sc.spawn(|| loop {
                let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if i >= files.len() {
                    return;
                }
                let mut st = BucketStats::new(buckets, strengths.len());
                let total = sample_file(&files[i].1, files[i].2, |r| st.add(r, &strengths));
                results.lock().unwrap()[i] = Some((st, total));
            });
        }
    });
    let results = results.into_inner().unwrap();
    let mut head = format!("{:<40} {:<13}", "file / [source]", "sampled");
    for b in 0..buckets {
        head += &format!(" {:>5}", format!("b{b}"));
    }
    println!("{head}  (% of sampled positions per output bucket)");
    let mut sources: Vec<(String, BucketStats, u64)> = Vec::new();
    let mut all = BucketStats::new(buckets, strengths.len());
    for ((l, f, _), r) in files.iter().zip(&results) {
        let (st, total) = r.as_ref().unwrap();
        println!("{}  of {total}", st.line(&f.file_name().unwrap().to_string_lossy(), &strengths));
        match sources.iter_mut().find(|s| &s.0 == l) {
            Some(s) => {
                s.1.merge(st);
                s.2 += total;
            }
            None => sources.push((l.clone(), st.clone(), *total)),
        }
        all.merge(st);
    }
    println!("-- per source");
    for (l, st, total) in &sources {
        println!("{}  of {total}", st.line(&format!("[{l}]"), &strengths));
    }
    println!("{}", all.line("[all]", &strengths));
}

/// The gradient + AdamW implementation behind `train`: the CPU batch
/// kernels here, or a GPU trainer (`tools/nnue-trainer-cuda`). The data
/// feed, init, validation, export, checkpoints and `--keep-best` are shared.
/// `step` may keep the FT state to itself: `p`'s and `opt`'s FT parts are
/// only valid after `export`.
pub trait Backend {
    /// The log line after `start val loss`.
    fn describe(&self) -> String;
    #[allow(clippy::too_many_arguments)]
    fn step(&mut self, pool: &batch::Pool, p: &mut [f32], opt: &mut Adam, recs: &[Rec], mirror: &[bool], lambda: f32, kl: &KingLayout, lr: f32, wd: f32) -> f64;
    fn export(&mut self, p: &mut [f32], opt: &mut Adam);
    /// A pipelined backend's `step` may return the loss of the batch
    /// before; `flush` (epoch ends, before `export`) waits for the last
    /// batch and returns its loss. It may also update the state (`p`,
    /// `opt`: a paired backend averages its devices' copies here).
    fn flush(&mut self, _p: &mut [f32], _opt: &mut Adam) -> f64 {
        0.0
    }
    /// `--loss-select`: the per-sample losses (sample order) of the batch
    /// whose loss the last `step` or `flush` returned, with that batch's
    /// index (0 = this backend's first `step`); `None` if the backend does
    /// not keep them (the CPU trainer) or none was returned yet.
    fn sample_losses(&self) -> Option<(u64, &[f32])> {
        None
    }
}

/// What a backend is built from (`fl`: factoriser block length, 0 = off).
pub struct BackendCfg {
    pub sh: Shape,
    pub fl: usize,
    pub wd_active: bool,
    pub exact: bool,
    pub sub_batch: usize,
    /// `--half`: the forward reads an fp16 copy of the FT rows.
    pub half: bool,
    pub batch: usize,
}

pub type MakeBackend = dyn Fn(&BackendCfg) -> Box<dyn Backend>;

impl Backend for batch::BatchTrainer {
    fn describe(&self) -> String {
        format!(
            "kernels {} sub-batch {}{}{}",
            self.isa.name(),
            self.sub_batch(),
            if self.exact { " exact (v2 --threads 1 summation order)" } else { "" },
            if self.half { ", fp16 forward weights (--half)" } else { "" }
        )
    }
    fn step(&mut self, pool: &batch::Pool, p: &mut [f32], opt: &mut Adam, recs: &[Rec], mirror: &[bool], lambda: f32, kl: &KingLayout, lr: f32, wd: f32) -> f64 {
        batch::BatchTrainer::step(self, pool, p, opt, recs, mirror, lambda, kl, lr, wd)
    }
    fn export(&mut self, p: &mut [f32], opt: &mut Adam) {
        batch::BatchTrainer::export(self, p, opt)
    }
}

/// The command line; `train` uses `gpu` instead of the CPU kernels if given.
/// `--head [dense|pairwise|pairwise-skip]` (the value is optional; bare
/// `--head` is the dense head): `train` gets `--head`, `--head-pairwise` or
/// `--head-pairwise-skip`; other commands read the shape from the file
/// size and only need to know about pairwise-skip (`HEAD_SKIP`).
fn head_args(args: Vec<String>) -> Vec<String> {
    let train = args.first().map(|a| a == "train").unwrap_or(false);
    let mut out = Vec::with_capacity(args.len());
    let mut it = args.into_iter().peekable();
    while let Some(a) = it.next() {
        if a != "--head" {
            out.push(a);
            continue;
        }
        let v = match it.peek().map(|s| s.as_str()) {
            Some(v @ ("dense" | "pairwise" | "pairwise-skip")) => v.to_string(),
            _ => "dense".to_string(),
        };
        if v != "dense" || it.peek().map(|s| s == "dense").unwrap_or(false) {
            it.next();
        }
        if v == "pairwise-skip" {
            HEAD_SKIP.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        if train {
            out.push(match v.as_str() {
                "pairwise" => "--head-pairwise",
                "pairwise-skip" => "--head-pairwise-skip",
                _ => "--head",
            }.to_string());
        }
    }
    out
}

pub fn cli(gpu: Option<&MakeBackend>) {
    let args = head_args(std::env::args().skip(1).collect());
    let usage = "usage: nnue-trainer <convert|shuffle|train|eval|fen-eval|label|losses|permute|scalecheck|rescale|pack|unpack|stream|shuffle-check|buckets> ... (see the module docs)";
    let (cmd, rest) = args.split_first().unwrap_or_else(|| panic!("{usage}"));
    match cmd.as_str() {
        "convert" => cmd_convert(rest),
        "shuffle" => cmd_shuffle(rest),
        "train" => cmd_train(rest, gpu),
        "eval" => cmd_eval(rest),
        "fen-eval" => cmd_fen_eval(rest),
        "label" => cmd_label(rest),
        "losses" => cmd_losses(rest),
        "permute" => cmd_permute(rest),
        "pair-order" => cmd_pair_order(rest),
        "scalecheck" => cmd_scalecheck(rest),
        "rescale" => cmd_rescale(rest),
        "pack" => packed::cmd_pack(rest),
        "unpack" => packed::cmd_unpack(rest),
        "shuffle-check" => stream::cmd_shuffle_check(rest),
        "stream" => stream::cmd_stream(rest),
        "buckets" => cmd_buckets(rest),
        _ => panic!("{usage}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn features_match_runtime_layout() {
        // Startpos, White to move: perspective 0 = White.
        let r = encode("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 10 | 0.5").unwrap();
        let s = decode(&r, 0.5, 1, false, NO_BUCKETS);
        assert_eq!(s.n, 32);
        for side in 0..2 {
            let f = &s.f[side][..32];
            assert!(f.contains(&324), "own king e1/e8 -> 5*64+4");
            assert!(f.contains(&764), "enemy king -> 384+5*64+60");
        }
        // a2 pawn: White persp 8, Black persp 384 + (8^56).
        assert!(s.f[0].contains(&8));
        assert!(s.f[1].contains(&(384 + 48)));
    }

    #[test]
    fn black_to_move_flips_targets_and_perspectives() {
        let r = encode("4k3/8/8/8/8/8/8/4K2R b - - 0 1 | 400 | 1.0").unwrap();
        let s = decode(&r, 1.0, 1, false, NO_BUCKETS);
        assert_eq!(s.target, 0.0, "White won, Black to move");
        // Perspective 0 is Black: its own king on e8 -> 60^56 = 4 -> 324.
        assert!(s.f[0][..s.n].contains(&324));
        // White rook h1 seen from Black: enemy 384 + 3*64 + (7^56=63).
        assert!(s.f[0][..s.n].contains(&(384 + 192 + 63)));
        let s = decode(&r, 0.0, 1, false, NO_BUCKETS);
        assert!((s.target - sigmoid(-1.0)).abs() < 1e-6);
    }

    /// Same cases as `bucketed_feature_indices` in `src/nnue.rs`.
    #[test]
    fn king_bucket_features() {
        // kb8m; White king g1, Black king e8; pawns a2 (White), h7 (Black).
        let r = encode("4k3/7p/8/8/8/8/P7/6K1 w - - 0 1 | 0 | 0.5").unwrap();
        let kl = KingLayout::by_name("kb8m");
        assert_eq!((kl.kb(), kl.mirror), (8, true));
        let s = decode(&r, 0.5, 1, false, kl);
        // Perspective 0 = White: king g1 -> mirrored b1, bucket 1.
        assert!(s.f[0][..s.n].contains(&(768 + 15)), "a2 pawn -> h2 in bucket 1");
        // Perspective 1 = Black: king e8 -> oriented e1 -> mirrored d1, bucket 3.
        assert!(s.f[1][..s.n].contains(&(3 * 768 + 8)), "own h7 pawn -> a2");
        assert!(s.f[1][..s.n].contains(&(3 * 768 + 384 + 55)), "enemy a2 pawn -> a7 -> h7");
        // Own king: White g1 -> b1 (1) in bucket 1; Black e8 -> d1 (3) in bucket 3.
        assert!(s.f[0][..s.n].contains(&(768 + 5 * 64 + 1)));
        assert!(s.f[1][..s.n].contains(&(3 * 768 + 5 * 64 + 3)));
        // Every feature of a perspective sits in that perspective's block.
        for (side, b) in [(0, 1u16), (1, 3)] {
            assert!(s.f[side][..s.n].iter().all(|&f| f / 768 == b));
        }
        // kb4 (no mirror): Black king d7 -> oriented d2 -> bucket 2, no flip.
        let r = encode("8/3k4/8/8/8/8/8/4K3 b - - 0 1 | 0 | 0.5").unwrap();
        let s = decode(&r, 0.5, 1, false, KingLayout::by_name("kb4"));
        assert!(s.f[0][..s.n].contains(&(2 * 768 + 5 * 64 + 11)), "Black (stm) king d7 -> d2");
        assert!(s.f[1][..s.n].contains(&(768 + 5 * 64 + 4)), "White king e1 -> bucket 1");
    }

    /// `none` is bit-for-bit the original encoding; m1 only flips files.
    #[test]
    fn no_buckets_is_legacy_and_m1_mirrors() {
        let fens = [
            "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3 | 35 | 1.0",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 0 1 | -20 | 0.5",
        ];
        for fen in fens {
            let r = encode(fen).unwrap();
            for aug in [false, true] {
                let a = decode(&r, 0.5, 1, aug, NO_BUCKETS);
                // Legacy formula, recomputed here.
                let mut occ = u64::from_le_bytes(r[..8].try_into().unwrap());
                let stm_black = r[27] == 1;
                let mut n = 0;
                while occ != 0 {
                    let sq = occ.trailing_zeros() as u16 ^ if aug { 7 } else { 0 };
                    occ &= occ - 1;
                    let nib = r[8 + n / 2] >> (4 * (n & 1)) & 0xF;
                    for (i, pb) in [stm_black, !stm_black].into_iter().enumerate() {
                        let side = if (nib >> 3 == 1) == pb { 0 } else { 384 };
                        let rel = if pb { sq ^ 56 } else { sq };
                        assert_eq!(a.f[i][n], side + (nib & 7) as u16 * 64 + rel);
                    }
                    n += 1;
                }
                // m1: a perspective whose king is on files e-h sees every file flipped.
                let m = decode(&r, 0.5, 1, aug, KingLayout::by_name("m1"));
                for i in 0..2 {
                    let king = a.f[i][..a.n].iter().find(|&&f| (320..384).contains(&f)).unwrap();
                    let flip = if king % 8 >= 4 { 7 } else { 0 };
                    for k in 0..a.n {
                        assert_eq!(m.f[i][k], a.f[i][k] ^ flip);
                    }
                }
            }
        }
    }

    #[test]
    fn warm_start_copies_rows_into_every_bucket() {
        let s1 = Shape { h: 8, buckets: 2, kb: 1, hd: 0 };
        let mut rng = Rng::new(5);
        let p1 = init_params(s1, &mut rng);
        let p = expand_buckets(&p1, s1, 8);
        let s8 = Shape { kb: 8, ..s1 };
        assert_eq!(p.len(), s8.len());
        for b in 0..8 {
            assert_eq!(&p[b * s1.ft_b()..(b + 1) * s1.ft_b()], &p1[..s1.ft_b()]);
        }
        assert_eq!(&p[s8.ft_b()..], &p1[s1.ft_b()..]);
        // A bucketed net built that way evaluates exactly like the original.
        let r = encode("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3 | 35 | 1.0").unwrap();
        let (mut a1, mut a8) = (vec![0.0; 2 * s1.h], vec![0.0; 2 * s1.h]);
        let o1 = forward(&p1, s1, &decode(&r, 0.5, 2, false, NO_BUCKETS), &mut a1);
        let o8 = forward(&p, s8, &decode(&r, 0.5, 2, false, KingLayout::by_name("kb4")), &mut a8);
        assert_eq!(o1, o8);
        // File sizes: KB=1 unchanged, KB=8 has 8x the FT rows.
        assert_eq!(s1.file_bytes(), (768 * 8 + 8 + 2 * 17) * 2);
        assert_eq!(Shape::from_file_bytes(s8.file_bytes(), 2, 8), Some(s8));
        assert_eq!(Shape::from_file_bytes(s8.file_bytes(), 2, 1), None);
    }

    /// Factoriser: merged rows = W + F, F's gradient = the sum of every
    /// bucket's (checked against finite differences on the training vector),
    /// from-scratch and one-bucket warm starts reproduce the one-bucket net,
    /// and active-only weight decay leaves rows the batch never touched alone.
    #[test]
    fn factoriser_merge_gradient_and_init() {
        let kl = KingLayout::by_name("kb4");
        let sh = Shape { h: 8, buckets: 2, kb: kl.kb(), hd: 0 };
        let fac = Fac::new(sh, true);
        assert_eq!(fac.fl, 768 * 8);
        let mut rng = Rng::new(11);
        // Random W and F, a positive bias so the SCReLU is live.
        let mut p: Vec<f32> = (0..sh.len() + fac.fl).map(|_| rng.uniform(0.1)).collect();
        for x in &mut p[sh.ft_b()..sh.out_w()] {
            *x = 0.3;
        }
        let mut m = vec![0.0f32; sh.len()];
        merge_factor(&p, sh, fac, &mut m);
        assert_eq!(m[3 * fac.fl + 17], (p[3 * fac.fl + 17] + p[sh.len() + 17]).clamp(-CLIP, CLIP));
        assert_eq!(&m[sh.ft_b()..], &p[sh.ft_b()..sh.len()]);

        let fens = [
            "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3 | 35 | 1.0",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 b - - 0 1 | -20 | 0.5",
        ];
        let samples: Vec<Sample> = fens.iter().map(|f| decode(&encode(f).unwrap(), 0.5, 2, false, kl)).collect();
        let mut g = vec![0.0f32; sh.len()];
        let (mut acc, mut dacc) = (vec![0.0; 2 * sh.h], vec![0.0; 2 * sh.h]);
        for s in &samples {
            train_sample(&m, sh, s, &mut g, &mut acc, &mut dacc);
        }
        let loss = |q: &[f32]| {
            let mut mm = vec![0.0f32; sh.len()];
            merge_factor(q, sh, fac, &mut mm);
            let mut acc = vec![0.0; 2 * sh.h];
            samples.iter().map(|s| (sigmoid(forward(&mm, sh, s, &mut acc)) - s.target).powi(2) as f64).sum::<f64>()
        };
        // An F element used by both samples' features (own king row of perspective 0).
        let fk = (samples[0].f[0][0] as usize % 768) * sh.h + 2;
        let gf: f32 = (0..sh.kb).map(|b| g[b * fac.fl + fk]).sum();
        let wi = samples[1].f[1][2] as usize * sh.h + 5;
        for (i, analytic) in [(sh.len() + fk, gf), (wi, g[wi])] {
            let eps = 1e-3;
            let (mut a, mut b) = (p.clone(), p.clone());
            a[i] += eps;
            b[i] -= eps;
            let num = (loss(&a) - loss(&b)) / (2.0 * eps as f64);
            assert!((num - analytic as f64).abs() < 1e-4 + 1e-2 * num.abs(), "param {i}: numeric {num} vs {analytic}");
        }

        // One AdamW step, wd active-only: an untouched bucket row keeps its value exactly.
        let mut active = vec![0u8; sh.kb * 768];
        for s in &samples {
            for side in 0..2 {
                for &f in &s.f[side][..s.n] {
                    active[f as usize] = 1;
                }
            }
        }
        let idle = (0..sh.kb * 768).find(|&r| active[r] == 0).unwrap();
        let n = p.len();
        let mut opt = Adam { m: AVec::zeros(n), v: AVec::zeros(n), step: 0 };
        let mut q = p.clone();
        let cx = StepCtx { sh, fac, active: Some(&active) };
        adam_step(&mut q, &mut opt, std::slice::from_ref(&g), 1e-3, 0.1, 0.5, 2, &cx);
        assert_eq!(&q[idle * sh.h..(idle + 1) * sh.h], &p[idle * sh.h..(idle + 1) * sh.h]);
        assert!(q[sh.len() + fk] != p[sh.len() + fk]);
        let mut q2 = p.clone();
        let mut opt = Adam { m: AVec::zeros(n), v: AVec::zeros(n), step: 0 };
        adam_step(&mut q2, &mut opt, std::slice::from_ref(&g), 1e-3, 0.1, 0.5, 2, &StepCtx { sh, fac, active: None });
        assert_eq!(q2[idle * sh.h], p[idle * sh.h] * (1.0 - 1e-3 * 0.1));

        // From scratch: merged net == the KB=1 init with the same seed, in every bucket.
        let s1 = Shape { kb: 1, ..sh };
        let p1 = init_params(s1, &mut Rng::new(5));
        let pf = init_factor(sh, &mut Rng::new(5));
        assert_eq!(pf.len(), sh.len() + fac.fl);
        merge_factor(&pf, sh, fac, &mut m);
        assert_eq!(m, expand_buckets(&p1, s1, sh.kb));

        // Checkpoint round trip keeps F and the factoriser flag.
        let dir = std::env::temp_dir().join(format!("nnue-fac-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.ckpt");
        let opt = Adam { m: pf.clone().into(), v: pf.clone().into(), step: 9 };
        save_ckpt(&path, sh, kl, fac, &pf, &opt, 1234);
        let (p2, o2, seen) = load_ckpt(&path, sh, kl, fac);
        assert_eq!((p2, o2.step, seen), (pf, 9, 1234));

        // `--init` from a one-bucket net file: merged net == that net (dequantized)
        // in every bucket, so the start is exactly the plain net.
        let init = dir.join("plain.bin");
        File::create(&init).unwrap().write_all(&quantize(&p1, s1)).unwrap();
        let q1 = dequantize(&quantize(&p1, s1), s1);
        let pi = load_init_factor(&init, sh, &mut Rng::new(1));
        merge_factor(&pi, sh, fac, &mut m);
        assert_eq!(m, expand_buckets(&q1, s1, sh.kb));
        assert_eq!(&pi[sh.len()..], &q1[..s1.ft_b()]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn layouts_match_engine_tables() {
        assert_eq!(LAYOUTS[0].name, "none");
        let kb8m = KingLayout::by_name("kb8m");
        assert_eq!(&kb8m.buckets[..16], &[0, 1, 2, 3, 3, 2, 1, 0, 4, 4, 5, 5, 5, 5, 4, 4]);
        for l in &LAYOUTS {
            if l.mirror {
                assert!((0..64).all(|s| l.buckets[s] == l.buckets[s ^ 7]));
            }
        }
        // The engine's tables, parsed from its source, must be identical.
        let src = include_str!("../../../src/nnue.rs");
        let kb16m = KingLayout::by_name("kb16m");
        assert_eq!(kb16m.kb(), 16);
        assert_eq!(&kb16m.buckets[..24], &[0, 1, 2, 3, 3, 2, 1, 0, 4, 5, 6, 7, 7, 6, 5, 4, 8, 8, 9, 9, 9, 9, 8, 8]);
        assert!((0..16).all(|b| kb16m.buckets.contains(&b)));
        // Checkpoint ids of the older layouts are unchanged.
        assert_eq!(["none", "m1", "kb4", "kb4m", "kb8m", "kb16m"].map(|n| KingLayout::by_name(n).id()), [0, 1, 2, 3, 4, 5]);
        for (engine, name) in [("LAYOUT_KB4", "kb4"), ("LAYOUT_KB4M", "kb4m"), ("LAYOUT_KB8M", "kb8m"), ("LAYOUT_KB16M", "kb16m")] {
            let start = src.find(&format!("const {engine}: KingLayout")).unwrap();
            let body = &src[start..start + src[start..].find("};").unwrap()];
            let nums: Vec<u8> = body
                .split(|c: char| !c.is_ascii_digit())
                .filter(|t| !t.is_empty())
                .map(|t| t.parse().unwrap())
                .collect();
            let l = KingLayout::by_name(name);
            // Skip the digits in the constant's name (e.g. "4" of KB4).
            let nums = &nums[nums.len() - if l.mirror { 32 } else { 64 }..];
            let want: Vec<u8> = if l.mirror {
                (0..32).map(|i| l.buckets[(i / 4) * 8 + i % 4]).collect()
            } else {
                l.buckets.to_vec()
            };
            assert_eq!(nums, &want[..], "{name}");
            assert_eq!(body.contains("mirror: true"), l.mirror, "{name}");
        }
    }

    #[test]
    fn quantize_roundtrip_and_shape() {
        let sh = Shape { h: 32, buckets: 8, kb: 1, hd: 0 };
        let mut rng = Rng::new(3);
        let p = init_params(sh, &mut rng);
        let q = quantize(&p, sh);
        assert_eq!(Shape::from_file_bytes(q.len(), 8, 1), Some(sh));
        let d = dequantize(&q, sh);
        for i in 0..p.len() {
            let tol = if i < sh.out_w() { 0.5 / QA } else { 0.5 / QB };
            assert!((p[i] - d[i]).abs() <= tol + 1e-6);
        }
        assert_eq!(Shape::from_file_bytes(394_753 * 2, 1, 1), Some(Shape { h: 512, buckets: 1, kb: 1, hd: 0 }));
    }

    #[test]
    fn scalecheck_slope_detects_halved_scores() {
        let sh = Shape { h: 32, buckets: 1, kb: 1, hd: 0 };
        let mut rng = Rng::new(11);
        let mut p = init_params(sh, &mut rng);
        for x in &mut p[sh.out_w()..] {
            *x *= 8.0; // spread the evals so whole-cp rounding is small
        }
        let p = dequantize(&quantize(&p, sh), sh);
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
            "4k3/8/8/8/8/8/8/4K2R b - - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R b KQ - 1 8",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 b - - 0 10",
            "8/8/4k3/8/2Q5/8/4K3/8 b - - 0 1",
        ];
        // Net evals (White POV), then records scored at k times the net's scale.
        let evals: Vec<f64> = fens
            .iter()
            .map(|f| score_eval_pairs(&p, sh, NO_BUCKETS, &[encode(&format!("{f} | 0 | 0.5")).unwrap()], 1)[0].1)
            .collect();
        assert!(evals.iter().any(|e| e.abs() > 50.0), "test net too flat: {evals:?}");
        for k in [0.5, 1.0, 2.0] {
            let recs: Vec<Rec> = fens
                .iter()
                .zip(&evals)
                .map(|(f, e)| encode(&format!("{f} | {} | 0.5", e * k)).unwrap())
                .collect();
            // Scores are stored as whole cp, so the slope is close, not exact.
            let (slope, r, _) = scale_stats(&score_eval_pairs(&p, sh, NO_BUCKETS, &recs, 2));
            assert!((slope - k).abs() < 0.03 * k, "k {k}: slope {slope} evals {evals:?}");
            assert!(r > 0.99, "k {k}: r {r}");
        }
        let (slope, r, mean) = scale_stats(&[(2.0, 1.0), (-4.0, -2.0), (6.0, 3.0)]);
        assert!((slope - 2.0).abs() < 1e-12 && (r - 1.0).abs() < 1e-12 && (mean - 4.0).abs() < 1e-12);
    }

    const RESCALE_FENS: [&str; 8] = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
        "4k3/8/8/8/8/8/8/4K2R b - - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R b KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 b - - 0 10",
        "8/8/4k3/8/2Q5/8/4K3/8 b - - 0 1",
    ];

    /// A quantised test net with spread-out evals (`out` scales the output layer).
    fn rescale_test_net(sh: Shape, out: f32) -> Vec<u8> {
        let mut rng = Rng::new(11);
        let mut p = init_params(sh, &mut rng);
        for x in &mut p[sh.out_w()..] {
            *x *= 8.0 * out;
        }
        quantize(&p, sh)
    }

    fn evals(bytes: &[u8], sh: Shape) -> Vec<f64> {
        let recs: Vec<Rec> = RESCALE_FENS.iter().map(|f| encode(&format!("{f} | 0 | 0.5")).unwrap()).collect();
        score_eval_pairs(&dequantize(bytes, sh), sh, NO_BUCKETS, &recs, 1).iter().map(|x| x.1).collect()
    }

    #[test]
    fn rescale_scales_evals_and_leaves_ft_alone() {
        let sh = Shape { h: 32, buckets: 2, kb: 1, hd: 0 };
        let net = rescale_test_net(sh, 1.0);
        let mut out = net.clone();
        let (cw, cb) = rescale_output(&mut out, sh, 0.9);
        assert_eq!((cw, cb), (0, 0));
        assert_eq!(&out[..2 * sh.out_w()], &net[..2 * sh.out_w()], "FT untouched");
        let (e0, e1) = (evals(&net, sh), evals(&out, sh));
        assert!(e0.iter().any(|e| e.abs() > 50.0), "test net too flat: {e0:?}");
        for (a, b) in e0.iter().zip(&e1) {
            // i16 rounding of each output weight: a few cp at most.
            assert!((b - 0.9 * a).abs() < 0.01 * a.abs() + 3.0, "{a} -> {b}");
        }
    }

    #[test]
    fn rescale_match_recovers_the_scale() {
        let sh = Shape { h: 32, buckets: 1, kb: 1, hd: 0 };
        let reference = rescale_test_net(sh, 1.0);
        let wide = rescale_test_net(sh, 1.25);
        let pairs: Vec<(f64, f64)> = evals(&reference, sh).into_iter().zip(evals(&wide, sh)).collect();
        for norm in [Norm::Slope, Norm::MeanAbs] {
            let f = match_factor(&pairs, 0.0, norm);
            assert!((f - 0.8).abs() < 0.01, "{norm:?}: {f}");
        }
        let mut out = wide.clone();
        rescale_output(&mut out, sh, match_factor(&pairs, 0.0, Norm::Slope));
        let pairs: Vec<(f64, f64)> = evals(&reference, sh).into_iter().zip(evals(&out, sh)).collect();
        let r = match_factor(&pairs, 0.0, Norm::Slope);
        assert!((r - 1.0).abs() < 0.02, "residual {r} (i16 rounding of a tiny net)");
    }

    /// The reason `slope` is the default: a candidate that knows more than
    /// the reference (`c = k*r + u`, `u` uncorrelated with `r`) is measured
    /// as `k` by the slope, but as wider than `k` by mean|eval|, so
    /// mean-abs matching would shrink the extra signal too.
    #[test]
    fn slope_ignores_signal_the_reference_lacks() {
        let mut rng = Rng::new(3);
        let k = 1.1;
        let pairs: Vec<(f64, f64)> = (0..20000)
            .map(|i| {
                let r = rng.uniform(600.0) as f64;
                let u = if i % 2 == 0 { 150.0 } else { -150.0 }; // independent of r
                (r, k * r + u)
            })
            .collect();
        let fs = match_factor(&pairs, 0.0, Norm::Slope);
        let fm = match_factor(&pairs, 0.0, Norm::MeanAbs);
        assert!((fs - 1.0 / k).abs() < 0.01, "slope {fs}");
        assert!(fm < 1.0 / k - 0.03, "mean-abs {fm} over-shrinks");
        // Filtering on |reference| (the regressor) keeps the slope unbiased.
        assert!((match_factor(&pairs, 300.0, Norm::Slope) - 1.0 / k).abs() < 0.02);
    }

    /// Small weights defeat plain rounding (6 * 0.92 = 5.52 -> 6); re-rounding
    /// hits the factor with every parameter within one unit of `f*q`.
    #[test]
    fn round_to_factor_fixes_plain_rounding_bias() {
        let q: Vec<i16> = (0..1000).map(|i| [-6, 6, 5, -5][i % 4]).collect();
        let mut rng = Rng::new(9);
        let gains: Vec<f64> = q.iter().map(|&w| w as f64 * (1.0 + rng.uniform(0.5) as f64)).collect();
        let (out, plain, achieved, flips) = round_to_factor(&q, &gains, 0.92, q.len());
        assert!((plain - 0.92).abs() > 0.02, "plain {plain}");
        assert!((achieved - 0.92).abs() < 1e-3, "achieved {achieved}");
        assert!(flips > 0);
        for (a, b) in q.iter().zip(&out) {
            assert!((*a as f64 * 0.92 - *b as f64).abs() < 1.0);
        }
        // Exact on a real net's evals: achieved factor == slope of new evals on old ones.
        let sh = Shape { h: 32, buckets: 2, kb: 1, hd: 0 };
        let net = rescale_test_net(sh, 1.0);
        let p = dequantize(&net, sh);
        let recs: Vec<Rec> = RESCALE_FENS.iter().map(|f| encode(&format!("{f} | 0 | 0.5")).unwrap()).collect();
        let gains = output_gains(&p, sh, NO_BUCKETS, &recs, 0.0, 1);
        let (q1, _, achieved, _) = round_to_factor(&out_params(&net, sh), &gains, 0.8, sh.out_b() - sh.out_w());
        let mut net1 = net.clone();
        for (j, x) in q1.iter().enumerate() {
            let i = sh.out_w() + j;
            net1[2 * i..2 * i + 2].copy_from_slice(&x.to_le_bytes());
        }
        let pairs: Vec<(f64, f64)> = evals(&net, sh).into_iter().zip(evals(&net1, sh)).collect();
        let slope = pairs.iter().map(|(a, b)| a * b).sum::<f64>() / pairs.iter().map(|(a, _)| a * a).sum::<f64>();
        assert!((slope - achieved).abs() < 1e-4, "slope {slope} vs achieved {achieved}");
        assert!((achieved - 0.8).abs() < 0.01, "achieved {achieved}");
    }

    #[test]
    fn rescale_clips_output_weights_to_the_fast_path() {
        let sh = Shape { h: 32, buckets: 1, kb: 1, hd: 0 };
        let mut net = rescale_test_net(sh, 1.0);
        net[2 * sh.out_w()..2 * sh.out_w() + 2].copy_from_slice(&120i16.to_le_bytes());
        net[2 * sh.out_w() + 2..2 * sh.out_w() + 4].copy_from_slice(&(-100i16).to_le_bytes());
        let (cw, _) = rescale_output(&mut net, sh, 1.2);
        assert!(cw >= 1);
        let w: Vec<i16> =
            net[2 * sh.out_w()..2 * sh.out_b()].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
        assert_eq!((w[0], w[1]), (127, -120));
        assert!(w.iter().all(|w| w.abs() <= 127));
    }

    #[test]
    fn gradient_matches_finite_difference() {
        let sh = Shape { h: 16, buckets: 2, kb: 1, hd: 0 };
        let mut rng = Rng::new(7);
        let mut p = init_params(sh, &mut rng);
        for x in &mut p[sh.ft_b()..sh.out_w()] {
            *x = 0.3;
        }
        let r = encode("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3 | 35 | 1.0").unwrap();
        let s = decode(&r, 0.5, sh.buckets, false, NO_BUCKETS);
        let mut g = vec![0.0f32; sh.len()];
        let (mut acc, mut dacc) = (vec![0.0; 2 * sh.h], vec![0.0; 2 * sh.h]);
        train_sample(&p, sh, &s, &mut g, &mut acc, &mut dacc);
        let loss = |p: &[f32]| {
            let mut acc = vec![0.0; 2 * sh.h];
            let d = sigmoid(forward(p, sh, &s, &mut acc)) - s.target;
            (d * d) as f64
        };
        let f0 = s.f[0][0] as usize * sh.h;
        for &i in &[f0, f0 + 3, sh.ft_b() + 1, sh.out_w() + s.bucket * 2 * sh.h + 5, sh.out_b() + s.bucket] {
            let eps = 1e-3;
            let mut a = p.clone();
            a[i] += eps;
            let mut b = p.clone();
            b[i] -= eps;
            let num = (loss(&a) - loss(&b)) / (2.0 * eps as f64);
            assert!((num - g[i] as f64).abs() < 1e-4 + 1e-2 * num.abs(), "param {i}: numeric {num} vs analytic {}", g[i]);
        }
    }

    /// Every SIMD implementation this CPU can run.
    fn isas() -> Vec<simd::Isa> {
        let mut v = vec![simd::Isa::Portable];
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx2") {
                v.push(simd::Isa::Avx2);
            }
            if std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512bw") {
                v.push(simd::Isa::Avx512);
            }
        }
        #[cfg(target_arch = "aarch64")]
        v.push(simd::Isa::Neon);
        v
    }

    /// `n` records cycling through a few positions with varied scores/results.
    fn test_recs(n: usize) -> (Vec<Rec>, Vec<bool>) {
        let mut fens = RESCALE_FENS.to_vec();
        fens.push("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
        fens.push("8/8/8/4k3/8/8/2K5/8 w - - 0 1");
        let mut rng = Rng::new(17);
        let recs = (0..n)
            .map(|i| {
                let score = rng.uniform(900.0) as i32;
                let result = ["0", "0.5", "1"][rng.below(3)];
                encode(&format!("{} | {score} | {result}", fens[i % fens.len()])).unwrap()
            })
            .collect();
        let mirror = (0..n).map(|_| rng.next_u64() & 1 == 1).collect();
        (recs, mirror)
    }

    /// v2's per-sample loop (`train_sample` over the batch in order on the
    /// merged net, one thread), its active-row flags and `adam_step`: the
    /// reference for `batch.rs`. `p` is the training vector (net + F).
    #[allow(clippy::too_many_arguments)]
    fn reference_step(
        p: &[f32],
        sh: Shape,
        kl: &KingLayout,
        fac: Fac,
        wd_active: bool,
        recs: &[Rec],
        mirror: &[bool],
        opt: &mut Adam,
    ) -> (Vec<f32>, f64, Vec<f32>) {
        let mut merged = p[..sh.len()].to_vec();
        if fac.on() {
            merge_factor(p, sh, fac, &mut merged);
        }
        let mut g = vec![0.0f32; sh.len()];
        let (mut acc, mut dacc) = (vec![0.0; 2 * sh.h], vec![0.0; 2 * sh.h]);
        let mut active = vec![0u8; sh.kb * INPUTS];
        let mut loss = 0.0f64;
        for (r, &m) in recs.iter().zip(mirror) {
            let s = decode(r, 0.5, sh.buckets, m, kl);
            loss += train_sample(&merged, sh, &s, &mut g, &mut acc, &mut dacc) as f64;
            for side in 0..2 {
                for &f in &s.f[side][..s.n] {
                    active[f as usize] = 1;
                }
            }
        }
        let mut p = p.to_vec();
        let cx = StepCtx { sh, fac, active: wd_active.then_some(&active[..]) };
        adam_step(&mut p, opt, std::slice::from_ref(&g), 1e-3, 0.01, 1.0 / recs.len() as f32, 3, &cx);
        (g, loss, p)
    }

    /// The batch trainer against v2's loop: bit-identical gradients, loss and
    /// AdamW steps with `exact`, ~1e-6 without; for every ISA, several thread
    /// counts, H not a multiple of the 64-float forward tile, partial
    /// sub-batches, king buckets, the factoriser, active-only decay and
    /// mirroring.
    #[test]
    fn batch_trainer_matches_reference() {
        let cases = [
            (48, 8, NO_BUCKETS, false, false),
            (128, 1, KingLayout::by_name("kb4m"), false, true),
            (64, 8, KingLayout::by_name("kb8m"), false, false),
            (64, 8, KingLayout::by_name("kb8m"), true, true),
            (32, 1, KingLayout::by_name("kb4"), true, false),
        ];
        for (h, buckets, kl, factorise, wd_active) in cases {
            let sh = Shape { h, buckets, kb: kl.kb(), hd: 0 };
            let fac = Fac::new(sh, factorise);
            let mut rng = Rng::new(5);
            let mut p = if factorise { init_factor(sh, &mut rng) } else { init_params(sh, &mut rng) };
            if factorise {
                for x in &mut p[..sh.ft_b()] {
                    *x = rng.uniform(0.05); // W != 0, so merging matters
                }
            }
            for x in &mut p[sh.ft_b()..sh.out_w()] {
                *x = 0.2; // keep accumulators inside (0, 1) often
            }
            let (recs, mirror) = test_recs(301);
            let n = p.len();
            let mut ropt = Adam { m: AVec::zeros(n), v: AVec::zeros(n), step: 0 };
            let (gref, lref, pref) = reference_step(&p, sh, kl, fac, wd_active, &recs, &mirror, &mut ropt);
            for isa in isas() {
                for (threads, exact) in [(1, true), (3, true), (4, false), (2, false)] {
                    let mut bt = batch::BatchTrainer::new(sh, 64, exact, fac.fl, wd_active);
                    bt.isa = isa;
                    let mut p2 = p.clone();
                    let mut opt = Adam { m: AVec::zeros(n), v: AVec::zeros(n), step: 0 };
                    batch::Pool::with(threads, |pool| {
                        let loss = bt.batch(pool, &p2, &recs, &mirror, 0.5, kl);
                        let g = bt.gradient();
                        let what = format!("H={h} {} fac={factorise} wda={wd_active} {isa:?} threads={threads} exact={exact}", kl.name);
                        if exact {
                            assert_eq!(loss, lref, "{what}");
                            assert!(g.iter().zip(&gref).all(|(a, b)| a.to_bits() == b.to_bits()), "{what}: gradient differs");
                        } else {
                            assert!((loss - lref).abs() <= 1e-6 * lref, "{what}: loss {loss} vs {lref}");
                            let scale = gref.iter().fold(0.0f32, |m, x| m.max(x.abs()));
                            for (i, (a, b)) in g.iter().zip(&gref).enumerate() {
                                assert!((a - b).abs() <= 1e-5 * scale, "{what}: param {i}: {a} vs {b}");
                            }
                        }
                        bt.adam(pool, &mut p2, &mut opt, 1e-3, 0.01, 1.0 / recs.len() as f32);
                        assert!(bt.gradient().iter().all(|&x| x == 0.0), "{what}: gradient not cleared");
                        if exact {
                            assert!(p2.iter().zip(&pref).all(|(a, b)| a.to_bits() == b.to_bits()), "{what}: Adam step differs");
                            assert!(opt.m.iter().zip(ropt.m.iter()).all(|(a, b)| a.to_bits() == b.to_bits()), "{what}: Adam m");
                            assert!(opt.v.iter().zip(ropt.v.iter()).all(|(a, b)| a.to_bits() == b.to_bits()), "{what}: Adam v");
                            // Second step: the trainer's (merged) FT copy and the
                            // active-row flags must follow the update.
                            let mut ropt2 = Adam { m: ropt.m.clone(), v: ropt.v.clone(), step: ropt.step };
                            let (g2, l2, p3) = reference_step(&pref, sh, kl, fac, wd_active, &recs[..200], &mirror[..200], &mut ropt2);
                            assert_eq!(bt.batch(pool, &p2, &recs[..200], &mirror[..200], 0.5, kl), l2, "{what}: second step loss");
                            assert!(bt.gradient().iter().zip(&g2).all(|(a, b)| a.to_bits() == b.to_bits()), "{what}: second step gradient");
                            bt.adam(pool, &mut p2, &mut opt, 1e-3, 0.01, 1.0 / 200.0);
                            assert!(p2.iter().zip(&p3).all(|(a, b)| a.to_bits() == b.to_bits()), "{what}: second Adam step");
                        }
                    });
                }
            }
        }
    }

    /// Without `exact`, results do not depend on threads or ISA at all.
    #[test]
    fn fused_step_matches_batch_then_adam() {
        let cases = [
            (48, 8, NO_BUCKETS, false, false),
            (128, 1, KingLayout::by_name("kb4m"), false, true),
            (64, 8, KingLayout::by_name("kb8m"), true, true),
            (32, 1, KingLayout::by_name("kb4"), true, false),
        ];
        for (h, buckets, kl, factorise, wd_active) in cases {
            let sh = Shape { h, buckets, kb: kl.kb(), hd: 0 };
            let fac = Fac::new(sh, factorise);
            let mut rng = Rng::new(7);
            let p0 = if factorise { init_factor(sh, &mut rng) } else { init_params(sh, &mut rng) };
            let n = p0.len();
            let (recs, mirror) = test_recs(301);
            let steps: [(usize, usize); 3] = [(0, 301), (0, 200), (37, 290)];
            let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            for isa in isas() {
                for (threads, exact) in [(1, true), (3, false), (4, true)] {
                    let what = format!("H={h} {} fac={factorise} wda={wd_active} {isa:?} threads={threads} exact={exact}", kl.name);
                    let mut want = (AVec::from(p0.clone()), Adam { m: AVec::zeros(n), v: AVec::zeros(n), step: 0 });
                    let mut got = (AVec::from(p0.clone()), Adam { m: AVec::zeros(n), v: AVec::zeros(n), step: 0 });
                    let mut ra = batch::BatchTrainer::new(sh, 64, exact, fac.fl, wd_active);
                    let mut rb = batch::BatchTrainer::new(sh, 64, exact, fac.fl, wd_active);
                    ra.isa = isa;
                    rb.isa = isa;
                    batch::Pool::with(threads, |pool| {
                        for (i, &(a, b)) in steps.iter().enumerate() {
                            let (r, m) = (&recs[a..b], &mirror[a..b]);
                            let la = ra.batch(pool, &want.0, r, m, 0.5, kl);
                            ra.adam(pool, &mut want.0, &mut want.1, 1e-3, 0.01, 1.0 / r.len() as f32);
                            let lb = rb.step(pool, &mut got.0, &mut got.1, r, m, 0.5, kl, 1e-3, 0.01);
                            assert_eq!(la, lb, "{what}: step {i} loss");
                            if i == 1 {
                                rb.export(&mut got.0, &mut got.1); // mid-run export keeps going
                            }
                        }
                        rb.export(&mut got.0, &mut got.1);
                    });
                    assert_eq!(bits(&want.0), bits(&got.0), "{what}: params");
                    assert_eq!(bits(&want.1.m), bits(&got.1.m), "{what}: m");
                    assert_eq!(bits(&want.1.v), bits(&got.1.v), "{what}: v");
                    assert_eq!(want.1.step, got.1.step);
                }
            }
        }
    }

    #[test]
    fn fp16_conversions_match_hardware() {
        use simd::{f16_to_f32, f32_to_f16, Simd};
        // Every half -> f32 -> half round trip (NaNs keep being NaN).
        for h in 0..=u16::MAX {
            let x = f16_to_f32(h);
            if x.is_nan() {
                assert!(f16_to_f32(f32_to_f16(x)).is_nan());
            } else {
                assert_eq!(f32_to_f16(x), h, "{h:#06x}");
            }
        }
        // Software vs the hardware conversions, both directions.
        let mut xs: Vec<f32> = vec![0.0, -0.0, 1.98, -1.98, 65504.0, 65520.0, 1e-8, 6.1e-5, 5.96e-8, 2.98e-8, 70000.0];
        let mut rng = Rng::new(3);
        for _ in 0..200_000 {
            xs.push(f32::from_bits((rng.next_u64() >> 32) as u32 & 0xBFFF_FFFF));
            xs.push(rng.uniform(2.0));
        }
        xs.retain(|x| !x.is_nan());
        xs.truncate(xs.len() / 16 * 16);
        for isa in isas() {
            let mut hw = vec![0u16; xs.len()];
            let mut back = vec![0.0f32; xs.len()];
            unsafe {
                match isa {
                    simd::Isa::Portable => {
                        for i in (0..xs.len()).step_by(8) {
                            simd::Portable::load(xs.as_ptr().add(i)).store_h(hw.as_mut_ptr().add(i));
                            simd::Portable::load_h(hw.as_ptr().add(i)).store(back.as_mut_ptr().add(i));
                        }
                    }
                    #[cfg(target_arch = "x86_64")]
                    simd::Isa::Avx2 => avx2_conv(&xs, &mut hw, &mut back),
                    #[cfg(target_arch = "x86_64")]
                    simd::Isa::Avx512 => avx512_conv(&xs, &mut hw, &mut back),
                    #[allow(unreachable_patterns)]
                    _ => continue,
                }
            }
            for (i, &x) in xs.iter().enumerate() {
                assert_eq!(hw[i], f32_to_f16(x), "{isa:?} f32 {x:e} ({:#010x})", x.to_bits());
                assert_eq!(back[i].to_bits(), f16_to_f32(hw[i]).to_bits(), "{isa:?} half {:#06x}", hw[i]);
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn avx2_conv(xs: &[f32], hw: &mut [u16], back: &mut [f32]) {
        use simd::Simd;
        for i in (0..xs.len()).step_by(8) {
            simd::Avx2::load(xs.as_ptr().add(i)).store_h(hw.as_mut_ptr().add(i));
            simd::Avx2::load_h(hw.as_ptr().add(i)).store(back.as_mut_ptr().add(i));
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2,fma")]
    unsafe fn avx512_conv(xs: &[f32], hw: &mut [u16], back: &mut [f32]) {
        use simd::Simd;
        for i in (0..xs.len()).step_by(16) {
            simd::Avx512::load(xs.as_ptr().add(i)).store_h(hw.as_mut_ptr().add(i));
            simd::Avx512::load_h(hw.as_ptr().add(i)).store(back.as_mut_ptr().add(i));
        }
    }

    #[test]
    fn half_forward_is_deterministic_and_close() {
        let (h, buckets, kl) = (64, 8, KingLayout::by_name("kb8m"));
        let sh = Shape { h, buckets, kb: kl.kb(), hd: 0 };
        let fac = Fac::new(sh, true);
        let mut rng = Rng::new(11);
        let p0 = init_factor(sh, &mut rng);
        let n = p0.len();
        let (recs, mirror) = test_recs(400);
        let run = |isa: simd::Isa, threads: usize, half: bool| {
            let mut p = AVec::from(p0.clone());
            let mut opt = Adam { m: AVec::zeros(n), v: AVec::zeros(n), step: 0 };
            let mut bt = batch::BatchTrainer::with_half(sh, 64, false, fac.fl, true, half);
            bt.isa = isa;
            let mut losses = Vec::new();
            batch::Pool::with(threads, |pool| {
                for (a, b) in [(0, 400), (50, 350), (0, 300)] {
                    losses.push(bt.step(pool, &mut p, &mut opt, &recs[a..b], &mirror[a..b], 0.5, kl, 1e-3, 0.01));
                }
                bt.export(&mut p, &mut opt);
            });
            (losses, p.iter().map(|x| x.to_bits()).collect::<Vec<_>>())
        };
        let first = run(simd::Isa::Portable, 1, true);
        for isa in isas() {
            for threads in [1, 3] {
                let got = run(isa, threads, true);
                assert_eq!(got.0, first.0, "{isa:?} threads={threads}: losses");
                assert!(got.1 == first.1, "{isa:?} threads={threads}: params");
            }
        }
        let full = run(simd::Isa::Portable, 1, false);
        for (a, b) in first.0.iter().zip(&full.0) {
            assert!((a - b).abs() <= 1e-3 * b, "half loss {a} vs f32 {b}");
        }
        assert!(first.1 != full.1, "--half changed nothing");
    }

    #[test]
    fn head_file_shape_warm_start_and_permute() {
      for hd in [1, 2] {
        let kl = KingLayout::by_name("kb4");
        let plain = Shape { h: 32, buckets: 8, kb: kl.kb(), hd: 0 };
        let sh = Shape { hd, ..plain };
        assert_eq!(Shape::from_file_bytes(plain.file_bytes(), 8, kl.kb()), Some(plain));
        assert_eq!(Shape::from_file_bytes(sh.file_bytes(), 8, kl.kb()), Some(sh));
        let mut rng = Rng::new(21);
        let p0 = init_params(plain, &mut rng);
        let p = add_head(&p0, plain, hd, &mut rng);
        assert_eq!(p.len(), sh.len());
        let (recs, _) = test_recs(40);
        let (mut a0, mut a1) = (vec![0.0; 2 * sh.h], vec![0.0; 2 * sh.h]);
        for r in &recs {
            let s = decode(r, 0.5, 8, false, kl);
            // W3 = 0: the warm-started head adds b3 = 0, so evals are the plain net's.
            assert_eq!(forward(&p0, plain, &s, &mut a0), forward(&p, sh, &s, &mut a1));
        }
        // A random head, then a permutation: same evals up to float reassociation.
        let p = init_params(sh, &mut rng);
        let perm: Vec<usize> = if hd == 1 {
            (0..sh.h).map(|k| (k * 7 + 3) % sh.h).collect()
        } else {
            let half = sh.h / 2;
            (0..sh.h).map(|k| (k % half * 7 + 3) % half + k / half * half).collect()
        };
        let q = permute_neurons(&p, sh, &perm);
        for r in &recs {
            let s = decode(r, 0.5, 8, false, kl);
            let (x, y) = (forward(&p, sh, &s, &mut a0), forward(&q, sh, &s, &mut a1));
            assert!((x - y).abs() < 1e-4, "{x} vs {y}");
        }
        // Export: a pairwise W1 is written as its quantised values.
        let back = dequantize(&quantize(&p, sh), sh);
        if hd == 2 {
            let w1 = head_offs(sh, 3)[0];
            for i in w1..w1 + H1 * sh.head_in() {
                assert_eq!(back[i], q_w1(p[i]));
            }
        }
      }
    }

    #[test]
    fn label_relabels_a_chunk_subset_and_keeps_the_chunks() {
        let kl = KingLayout::by_name("kb4");
        let sh = Shape { h: 32, buckets: 8, kb: kl.kb(), hd: 2 };
        let mut rng = Rng::new(5);
        let net = quantize(&init_params(sh, &mut rng), sh);
        let p = dequantize(&net, sh);
        let dir = std::env::temp_dir().join(format!("nnue-label-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (np, ni, no, nb) = (dir.join("t.bin"), dir.join("in.rfp"), dir.join("out.rfp"), dir.join("out.bin"));
        std::fs::write(&np, &net).unwrap();
        let (recs, _) = test_recs(50);
        // Five chunks of 10; --chunk-subset 2 keeps chunks 0, 2, 4.
        let mut w = packed::Writer::new(BufWriter::new(File::create(&ni).unwrap()), 1 << 16, true);
        recs.chunks(10).for_each(|c| w.write_chunk(c));
        w.finish();
        let s = |x: &Path| x.to_str().unwrap().to_string();
        for (out, threads, exact) in [(&no, "2", "--exact"), (&nb, "1", "--exact")] {
            let args: Vec<String> = ["--net", &s(&np), "--buckets", "8", "--king-buckets", "kb4", "--data", &s(&ni), "--out", &s(out), "--chunk-subset", "2", "--threads", threads, exact]
                .iter()
                .map(|x| x.to_string())
                .collect();
            cmd_label(&args);
        }
        let want: Vec<Rec> = recs
            .chunks(10)
            .step_by(2)
            .flatten()
            .map(|r| {
                let mut acc = vec![0.0; 2 * sh.h];
                let o = (forward(&p, sh, &decode(r, 0.0, 8, false, kl), &mut acc) * SCALE).round();
                let t = (if r[27] == 1 { -o } else { o }) as i16;
                let mut q = *r;
                q[24..26].copy_from_slice(&t.to_le_bytes());
                q
            })
            .collect();
        let mut got = Vec::new();
        packed::for_each_record(&s(&no), |r| got.push(*r));
        assert_eq!(got, want);
        let raw = std::fs::read(&nb).unwrap();
        assert_eq!(raw.chunks_exact(REC).map(|c| -> Rec { c.try_into().unwrap() }).collect::<Vec<_>>(), want);
        // Incremental accumulators: within 1 cp of the exact forward.
        let args: Vec<String> = ["--net", &s(&np), "--buckets", "8", "--king-buckets", "kb4", "--data", &s(&ni), "--out", &s(&no), "--chunk-subset", "2", "--threads", "2"]
            .iter()
            .map(|x| x.to_string())
            .collect();
        cmd_label(&args);
        let mut inc = Vec::new();
        packed::for_each_record(&s(&no), |r| inc.push(*r));
        assert_eq!(inc.len(), want.len());
        for (a, b) in inc.iter().zip(&want) {
            assert_eq!(a[..24], b[..24]);
            assert_eq!(a[26..], b[26..]);
            let (x, y) = (i16::from_le_bytes([a[24], a[25]]), i16::from_le_bytes([b[24], b[25]]));
            assert!((x - y).abs() <= 1, "{x} vs {y}");
        }
        // A temporary name (not `.bin`) is still packed: about 1/K of the
        // input's size, not 32 bytes per position.
        let nt = dir.join("out.rfp.tmp");
        let args: Vec<String> = ["--net", &s(&np), "--buckets", "8", "--king-buckets", "kb4", "--data", &s(&ni), "--out", &s(&nt), "--chunk-subset", "2"]
            .iter()
            .map(|x| x.to_string())
            .collect();
        cmd_label(&args);
        assert!(packed::is_packed(&nt));
        let (in_len, t_len) = (std::fs::metadata(&ni).unwrap().len(), std::fs::metadata(&nt).unwrap().len());
        assert!(t_len < (want.len() * REC) as u64 && t_len * 4 < in_len * 3, "{t_len} vs input {in_len}");
        std::fs::remove_file(&nt).unwrap();
        // The relabelled copy has the subset's chunk structure.
        let sub = stream::subset(stream::open_sources(&[ni.clone()]), 2);
        let lab = stream::open_sources(&[no.clone()]);
        assert_eq!(sub[0].chunks(), 3);
        assert_eq!((0..3).map(|i| sub[0].chunk_len(i)).collect::<Vec<_>>(), (0..lab[0].chunks()).map(|i| lab[0].chunk_len(i)).collect::<Vec<_>>());
        for f in [&np, &ni, &no, &nb] {
            std::fs::remove_file(f).unwrap();
        }
        std::fs::remove_dir(&dir).unwrap();
    }

    #[test]
    fn pairwise_skip_warm_start_and_quantisation() {
        let kl = KingLayout::by_name("kb4");
        let plain = Shape { h: 32, buckets: 8, kb: kl.kb(), hd: 0 };
        let sh = Shape { hd: 3, ..plain };
        let mut rng = Rng::new(5);
        let p0 = init_params(plain, &mut rng);
        let p = add_head(&p0, plain, 3, &mut rng);
        assert!(p[sh.out_w()..sh.out_b()].iter().all(|&x| x == 0.0));
        let (recs, _) = test_recs(20);
        let mut a = vec![0.0; 2 * sh.h];
        for r in &recs {
            let s = decode(r, 0.5, 8, false, kl);
            // No linear output and a zero skip neuron: the start is out_b.
            assert_eq!(forward(&p, sh, &s, &mut a), p[sh.out_b() + s.bucket]);
        }
        // Inputs: x / PW_QX with x = the engine's (c1 c2 + 256) >> 9,
        // exact ties (c1 c2 = 512 k + 256) included.
        for c1 in 0..=255 {
          for c2 in 0..=255 {
            let want = ((c1 * c2 + 256) >> 9) as f32 / PW_QX;
            assert_eq!(pw_in(c1 as f32 / 255.0, c2 as f32 / 255.0), want, "{c1} {c2}");
          }
        }
        assert_eq!(q_w1(1.98), 127.0 / 64.0);
        assert_eq!(q_w1(-0.0234), -1.0 / 64.0);
    }

    #[test]
    fn head_gradient_matches_finite_difference() {
      // Pairwise heads with the fake quantisation off (its gradients are
      // straight through by design; `head_batch_matches_reference` covers it).
      NO_QAT.with(|c| c.set(true));
      for hd in [1, 2, 3] {
        let sh = Shape { h: 16, buckets: 2, kb: 1, hd };
        let mut rng = Rng::new(11);
        let mut p = init_params(sh, &mut rng);
        for x in &mut p[sh.ft_b()..sh.out_w()] {
            *x = 0.3;
        }
        let r = encode("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3 | 35 | 1.0").unwrap();
        let s = decode(&r, 0.5, sh.buckets, false, NO_BUCKETS);
        // Pull the head's pre-activations into (0, 1) so every path carries gradient.
        let [w1, b1, w2, b2, w3, b3] = head_offs(sh, s.bucket);
        for k in 0..H1 {
            p[b1 + k] = 0.5;
        }
        for m in 0..H2 {
            p[b2 + m] = 0.5;
        }
        let mut g = vec![0.0f32; sh.len()];
        let (mut acc, mut dacc) = (vec![0.0; 2 * sh.h], vec![0.0; 2 * sh.h]);
        train_sample(&p, sh, &s, &mut g, &mut acc, &mut dacc);
        let loss = |p: &[f32]| {
            let mut acc = vec![0.0; 2 * sh.h];
            let d = sigmoid(forward(p, sh, &s, &mut acc)) - s.target;
            (d * d) as f64
        };
        let f0 = s.f[0][0] as usize * sh.h;
        let n_in = sh.head_in();
        let checks = [f0, f0 + 3, f0 + 11, sh.ft_b() + 1, sh.ft_b() + 9, sh.out_w() + s.bucket * 2 * sh.h + 5, sh.out_b() + s.bucket,
            w1 + 3 * n_in + 5, w1 + 7, w1 + 15 * n_in + 2, b1 + 2, b1 + 15, w2 + 5 * H1 + 3, b2 + 4, w3 + 6, b3];
        for &i in &checks {
            if sh.skip() && i >= sh.out_w() && i < sh.out_b() {
                assert_eq!(g[i], 0.0, "pairwise-skip: no linear output");
                continue;
            }
            let eps = 1e-3;
            let mut a = p.clone();
            a[i] += eps;
            let mut b = p.clone();
            b[i] -= eps;
            let num = (loss(&a) - loss(&b)) / (2.0 * eps as f64);
            assert!((num - g[i] as f64).abs() < 1e-4 + 1e-2 * num.abs(), "hd {hd} param {i}: numeric {num} vs analytic {}", g[i]);
        }
      }
      NO_QAT.with(|c| c.set(false));
    }

    #[test]
    fn head_batch_matches_reference() {
        let cases = [(32, 8, NO_BUCKETS, false, 1), (64, 2, KingLayout::by_name("kb4"), true, 1), (512, 8, NO_BUCKETS, false, 1),
            (32, 8, NO_BUCKETS, false, 2), (64, 2, KingLayout::by_name("kb4"), true, 2), (512, 8, NO_BUCKETS, false, 2), (64, 8, NO_BUCKETS, false, 3)];
        for (h, buckets, kl, factorise, hd) in cases {
            let sh = Shape { h, buckets, kb: kl.kb(), hd };
            let fac = Fac::new(sh, factorise);
            let mut rng = Rng::new(13);
            let mut p = if factorise { init_factor(sh, &mut rng) } else { init_params(sh, &mut rng) };
            for x in &mut p[sh.ft_b()..sh.out_w()] {
                *x = 0.2;
            }
            let (recs, mirror) = test_recs(301);
            let n = p.len();
            let mut ropt = Adam { m: AVec::zeros(n), v: AVec::zeros(n), step: 0 };
            let (gref, lref, pref) = reference_step(&p, sh, kl, fac, false, &recs, &mirror, &mut ropt);
            assert!(gref[sh.head_off()..].iter().any(|&x| x != 0.0), "head got no gradient");
            for isa in isas() {
                for threads in [1, 3] {
                    let what = format!("H={h} hd={hd} {} fac={factorise} {isa:?} threads={threads}", kl.name);
                    let mut bt = batch::BatchTrainer::new(sh, 64, true, fac.fl, false);
                    bt.isa = isa;
                    let mut p2 = p.clone();
                    let mut opt = Adam { m: AVec::zeros(n), v: AVec::zeros(n), step: 0 };
                    batch::Pool::with(threads, |pool| {
                        let loss = bt.batch(pool, &p2, &recs, &mirror, 0.5, kl);
                        assert_eq!(loss, lref, "{what}: loss");
                        let g = bt.gradient();
                        for (i, (a, b)) in g.iter().zip(&gref).enumerate() {
                            assert!(a.to_bits() == b.to_bits(), "{what}: grad {i} (head from {}): {a} vs {b}", sh.head_off());
                        }
                        bt.adam(pool, &mut p2, &mut opt, 1e-3, 0.01, 1.0 / recs.len() as f32);
                    });
                    assert!(p2.iter().zip(&pref).all(|(a, b)| a.to_bits() == b.to_bits()), "{what}: Adam step");
                }
            }
        }
    }

    /// `--ft-clip` sets a process-wide value, so this test runs its body
    /// (`ft_clip_child`) in a child process: the other tests keep CLIP.
    #[test]
    fn ft_clip_exports_an_i8_ft() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "tests::ft_clip_child", "--ignored", "--test-threads", "1"])
            .env("NNUE_FT_CLIP_CHILD", "1")
            .output()
            .unwrap();
        let log = String::from_utf8_lossy(&out.stdout).to_string() + &String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success() && log.contains("1 passed"), "child failed:\n{log}");
    }

    #[test]
    #[ignore = "run by ft_clip_exports_an_i8_ft in a child process"]
    fn ft_clip_child() {
        if std::env::var_os("NNUE_FT_CLIP_CHILD").is_none() {
            return;
        }
        FT_CLIP.store((127.0 / QA).to_bits(), std::sync::atomic::Ordering::Relaxed);
        let (recs, mirror) = test_recs(300);
        for (kl, factorise) in [(NO_BUCKETS, false), (KingLayout::by_name("kb4m"), true)] {
            for fused in [false, true] {
                let sh = Shape { h: 32, buckets: 8, kb: kl.kb(), hd: 0 };
                let fac = Fac::new(sh, factorise);
                let mut rng = Rng::new(5);
                let mut p = if factorise { init_factor(sh, &mut rng) } else { init_params(sh, &mut rng) };
                // A start far outside the i8 box (as an --init net at the
                // 1.98 clip): W and F up to +-CLIP.
                let (n, ftb) = (sh.len(), sh.ft_b());
                for (i, x) in p.iter_mut().enumerate() {
                    if i < ftb || i >= n {
                        *x = (rng.uniform(1.0) * 2.0 * CLIP).clamp(-CLIP, CLIP);
                    }
                }
                clip_ft(&mut p, sh, fac);
                let len = p.len();
                let mut p = AVec::from(p);
                let mut opt = Adam { m: AVec::zeros(len), v: AVec::zeros(len), step: 0 };
                let mut bt = batch::BatchTrainer::new(sh, 64, false, fac.fl, factorise);
                batch::Pool::with(2, |pool| {
                    for k in 0..6 {
                        let (r, m) = (&recs[k * 50..k * 50 + 50], &mirror[k * 50..k * 50 + 50]);
                        if fused {
                            bt.step(pool, &mut p, &mut opt, r, m, 0.5, &kl, 0.05, 0.0);
                        } else {
                            bt.batch(pool, &p, r, m, 0.5, &kl);
                            bt.adam(pool, &mut p, &mut opt, 0.05, 0.0, 1.0 / 50.0);
                        }
                    }
                    bt.export(&mut p, &mut opt);
                });
                let mut merged = vec![0.0f32; n];
                let pm: &[f32] = if factorise {
                    merge_factor(&p, sh, fac, &mut merged);
                    // The projection keeps W + F in the box before the
                    // merge clamp (up to one rounding).
                    let c = ft_clip();
                    for i in 0..ftb {
                        let raw = p[i] + p[n + i % fac.fl];
                        assert!(raw.abs() <= c * (1.0 + 1e-6), "W + F = {raw} at {i}");
                    }
                    &merged
                } else {
                    &p
                };
                let q = quantize(pm, sh);
                let ft = q[..2 * ftb].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]));
                let (max, at) = ft.fold((0, 0), |(m, a), w| (m.max(w.unsigned_abs()), a + (w.unsigned_abs() == 127) as usize));
                assert!(max <= 127, "{} fac={factorise} fused={fused}: max |FT weight| {max}", kl.name);
                assert!(at > 0, "the clip should bind in this test");
                // Biases stay i16 and are not clipped to the FT box.
                assert!(p[ftb..ftb + sh.h].iter().all(|x| x.abs() <= CLIP));
            }
        }
    }

    #[test]
    fn batch_trainer_is_deterministic() {
        let sh = Shape { h: 96, buckets: 8, kb: 1, hd: 0 };
        let mut rng = Rng::new(9);
        let p = init_params(sh, &mut rng);
        let (recs, mirror) = test_recs(500);
        let mut first: Option<(f64, Vec<f32>)> = None;
        for isa in isas() {
            for threads in [1, 2, 5] {
                let mut bt = batch::BatchTrainer::new(sh, 0, false, 0, false);
                bt.isa = isa;
                let got = batch::Pool::with(threads, |pool| (bt.batch(pool, &p, &recs, &mirror, 0.5, NO_BUCKETS), bt.gradient()));
                match &first {
                    None => first = Some(got),
                    Some(f) => {
                        assert_eq!(f.0, got.0, "{isa:?} threads={threads}");
                        assert!(f.1.iter().zip(&got.1).all(|(a, b)| a.to_bits() == b.to_bits()), "{isa:?} threads={threads}");
                    }
                }
            }
        }
    }

    #[test]
    fn out_bucket_matches_decode_and_spans_all_buckets() {
        let r = encode("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 10 | 0.5").unwrap();
        assert_eq!(decode(&r, 0.5, 8, false, NO_BUCKETS).bucket, out_bucket(32, 8));
        assert_eq!(out_bucket(32, 8), 7);
        assert_eq!(out_bucket(2, 8), 0);
        assert_eq!(out_bucket(5, 8), 0);
        assert_eq!(out_bucket(6, 8), 1);
        assert_eq!(out_bucket(20, 1), 0);
        let mut seen = [false; 8];
        for n in 2..=32 {
            seen[out_bucket(n, 8)] = true;
        }
        assert!(seen.iter().all(|&s| s));
    }

    #[test]
    fn sel_cell_bins_phase_score_and_agreement() {
        let rec = |fen: &str, score: &str, res: &str| sel_cell(&encode(&format!("{fen} | {score} | {res}")).unwrap());
        let kk = "4k3/8/8/8/8/8/8/4K3 w - - 0 1";
        assert_eq!(rec(kk, "0", "0.5"), 1, "bucket 0, |score| < 50, draw");
        assert_eq!(rec(kk, "100", "1"), 3, "50..150, agrees");
        assert_eq!(rec(kk, "-100", "1"), 5, "50..150, disagrees");
        assert_eq!(rec(kk, "-2000", "0"), 15, "1200..10000, agrees");
        assert_eq!(rec(kk, "0", "1"), 2, "a level score in a decided game counts as disagreeing");
        assert_eq!(rec(kk, "32000", "1"), 18, "mate scores");
        let start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        assert_eq!(rec(start, "0", "0.5"), 7 * 21 + 1, "32 pieces: last bucket");
        assert!((0..SEL_CELLS).contains(&rec(start, "-32000", "1")));
    }

    #[test]
    fn solve_keep_hits_the_target_and_respects_the_floor() {
        let mass = [1.0, 1.0, 2.0, 0.0, 1.0];
        let loss = [Some(0.001), Some(0.01), Some(0.04), Some(0.0), None];
        let c = SelCfg { drop: 0.3, floor: 0.1, alpha: 0.5, from: 0.0 };
        let k = solve_keep(&mass, &loss, &c);
        let kept: f64 = mass.iter().zip(&k).map(|(m, k)| m * *k as f64).sum::<f64>() / 5.0;
        assert!((kept - 0.7).abs() < 1e-3, "{k:?} keeps {kept}");
        assert!(k[0] <= k[1] && k[1] <= k[2], "{k:?}");
        assert!(k.iter().all(|&x| (0.1..=1.0).contains(&x)));
        assert_eq!(k[4], 1.0, "unknown cell kept");
        assert_eq!(solve_keep(&mass, &loss, &SelCfg { drop: 0.0, ..c }), vec![1.0; 5]);
        // Floor above the target: every known cell at the floor.
        let k = solve_keep(&mass, &loss, &SelCfg { drop: 0.95, floor: 0.2, ..c });
        assert!(k[..4].iter().all(|&x| x == 0.2), "{k:?}");
        assert_eq!(SelCfg::parse("0.4"), SelCfg { drop: 0.4, floor: 0.1, alpha: 1.0, from: 0.0 });
        assert_eq!(SelCfg::parse("0.3,0.25,0.5"), SelCfg { drop: 0.3, floor: 0.25, alpha: 0.5, from: 0.0 });
    }

    #[test]
    fn loss_select_warms_up_then_drops_easy_cells() {
        use std::sync::atomic::Ordering::Relaxed;
        let easy = encode("4k3/8/8/8/8/8/8/4K3 w - - 0 1 | 0 | 0.5").unwrap();
        let hard = encode("4k3/8/8/8/8/8/8/4K3 w - - 0 1 | 300 | 0").unwrap();
        let mut s = LossSelect::new(SelCfg { drop: 0.3, floor: 0.1, alpha: 1.0, from: 0.0 });
        (s.warmup, s.every, s.min_obs) = (1000, 2, 1);
        s.mass[sel_cell(&easy)].store(100, Relaxed);
        s.mass[sel_cell(&hard)].store(100, Relaxed);
        let recs: Vec<Rec> = (0..100).map(|i| if i % 2 == 0 { easy } else { hard }).collect();
        let losses: Vec<f32> = recs.iter().map(|r| if *r == easy { 0.0001 } else { 0.05 }).collect();
        for _ in 0..8 {
            s.observe(&recs, &losses, 0.5);
        }
        assert_eq!(s.kept_fraction(), 1.0, "warm-up: all kept");
        for _ in 0..4 {
            s.observe(&recs, &losses, 0.5);
        }
        let k = |r: &Rec| f32::from_bits(s.keep[sel_cell(r)].load(Relaxed));
        assert!((s.kept_fraction() - 0.7).abs() < 1e-3, "{}", s.kept_fraction());
        assert!(k(&easy) < 0.5 && k(&hard) == 1.0, "{} {}", k(&easy), k(&hard));
        // --loss-select-from: off before that progress.
        let mut s2 = LossSelect::new(SelCfg { from: 0.8, ..s.cfg });
        (s2.warmup, s2.every, s2.min_obs) = (0, 1, 1);
        s2.mass[sel_cell(&easy)].store(100, Relaxed);
        s2.observe(&recs, &losses, 0.5);
        assert_eq!(s2.kept_fraction(), 1.0);
        s2.observe(&recs, &losses, 0.9);
        assert!(s2.kept_fraction() < 1.0);
    }

    /// Host cost of `--loss-select` per trained record (observe) and per read
    /// record (cell + keep draw): `cargo test --release -- --ignored --nocapture loss_select_cost`.
    #[test]
    #[ignore]
    fn loss_select_cost() {
        use std::sync::atomic::Ordering::Relaxed;
        let (recs, _) = test_recs(16384);
        let losses: Vec<f32> = (0..recs.len()).map(|i| (i % 97) as f32 * 1e-4).collect();
        let mut s = LossSelect::new(SelCfg::parse("0.4"));
        s.warmup = 0;
        let t = Instant::now();
        for _ in 0..200 {
            let c = recs.clone();
            s.observe(&c, &losses, 0.5);
        }
        let obs = t.elapsed().as_secs_f64() / (200.0 * recs.len() as f64) * 1e9;
        let mut rng = Rng::new(1);
        let (t, mut kept) = (Instant::now(), 0u64);
        for _ in 0..200 {
            for r in &recs {
                let c = sel_cell(r);
                s.mass[c].fetch_add(0, Relaxed);
                let u = (rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32;
                kept += (u < f32::from_bits(s.keep[c].load(Relaxed))) as u64;
            }
        }
        let read = t.elapsed().as_secs_f64() / (200.0 * recs.len() as f64) * 1e9;
        println!("observe (incl. batch copy) {obs:.1} ns/record, loader filter {read:.1} ns/record, kept {kept}");
    }

    /// A backend that trains nothing: records what it is fed and returns
    /// per-sample losses one batch late (as the CUDA pipeline does): easy
    /// (draw, level score) records have a tiny loss.
    struct SelProbe {
        fed: std::sync::Arc<std::sync::Mutex<Vec<(usize, usize)>>>,
        prev: Option<(u64, Vec<f32>)>,
        cur: Option<(u64, Vec<f32>)>,
        n: u64,
    }

    impl Backend for SelProbe {
        fn describe(&self) -> String {
            "probe".into()
        }
        fn step(&mut self, _: &batch::Pool, _: &mut [f32], _: &mut Adam, recs: &[Rec], _: &[bool], _: f32, _: &KingLayout, _: f32, _: f32) -> f64 {
            let easy = |r: &Rec| r[26] == 1;
            self.fed.lock().unwrap().push((recs.iter().filter(|r| easy(r)).count(), recs.len()));
            self.prev = self.cur.take();
            self.cur = Some((self.n, recs.iter().map(|r| if easy(r) { 1e-5 } else { 0.05 }).collect()));
            self.n += 1;
            0.0
        }
        fn export(&mut self, _: &mut [f32], _: &mut Adam) {}
        fn sample_losses(&self) -> Option<(u64, &[f32])> {
            self.prev.as_ref().map(|(i, l)| (*i, &l[..]))
        }
    }

    #[test]
    fn train_loss_select_feeds_fewer_easy_records() {
        let dir = std::env::temp_dir().join(format!("nnue-losssel-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (recs, _) = test_recs(4096);
        let data = dir.join("d.bin");
        std::fs::write(&data, recs.concat()).unwrap();
        let draws = recs.iter().filter(|r| r[26] == 1).count() as f64 / recs.len() as f64;
        let run = |sel: bool| {
            let fed = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            let f2 = fed.clone();
            let make = move |_: &BackendCfg| -> Box<dyn Backend> { Box::new(SelProbe { fed: f2.clone(), prev: None, cur: None, n: 0 }) };
            let mut args: Vec<String> = ["--data", data.to_str().unwrap(), "--out", dir.join("n.bin").to_str().unwrap(), "--hidden", "8", "--batch", "64", "--epochs", "1", "--epoch-size", "40000", "--threads", "1"]
                .iter()
                .map(|x| x.to_string())
                .collect();
            if sel {
                args.extend(["--loss-select", "0.3,0.05,1", "--loss-select-warmup", "4096"].iter().map(|x| x.to_string()));
            }
            cmd_train(&args, Some(&make));
            let v = fed.lock().unwrap().clone();
            // Draw share of the second half of training.
            let (e, n) = v[v.len() / 2..].iter().fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
            (e as f64 / n as f64, v.len())
        };
        let (base, nb) = run(false);
        let (sel, ns) = run(true);
        assert_eq!(nb, ns, "same number of full batches");
        assert!((base - draws).abs() < 0.05, "control feeds the data's draw share: {base} vs {draws}");
        assert!(sel < base - 0.1, "selection feeds fewer easy records: {sel} vs {base}");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn wdl_skip_prob_grows_with_disagreement() {
        let rec = |score: &str, res: &str| encode(&format!("4k3/8/8/8/8/8/8/4K3 w - - 0 1 | {score} | {res}")).unwrap();
        // Agreeing: level score in a draw, big score in a win.
        assert!(wdl_disagreement(&rec("0", "0.5")) < 1e-6);
        assert!(wdl_disagreement(&rec("2000", "1")) < 0.01);
        // Point-of-view free: a Black-to-move record is stored White POV.
        let b = encode("4k3/8/8/8/8/8/8/4K3 b - - 0 1 | 2000 | 0").unwrap();
        assert!((wdl_disagreement(&b) - wdl_disagreement(&rec("2000", "0"))).abs() < 1e-6);
        // Monotone in the disagreement, 0 at strength 0, capped at 1.
        let ps: Vec<f32> = ["0", "200", "400", "800", "3000"].iter().map(|s| wdl_skip_prob(&rec(s, "0"), 1.0)).collect();
        assert!(ps.windows(2).all(|w| w[0] < w[1]), "{ps:?}");
        assert!((ps[0] - 0.125).abs() < 1e-4, "level score, lost game: d = 0.5 -> s/8");
        assert!(wdl_skip_prob(&rec("3000", "0"), 0.0) == 0.0);
        assert!(wdl_skip_prob(&rec("32000", "0"), 4.0) == 1.0);
    }

    #[test]
    fn lambda_schedule_is_linear_and_constant_when_off() {
        assert_eq!(lambda_at(0.5, None, 0.7), 0.5);
        assert_eq!(lambda_at(0.5, Some(1.0), 0.0), 0.5);
        assert!((lambda_at(0.5, Some(1.0), 0.5) - 0.75).abs() < 1e-6);
        assert!((lambda_at(0.5, Some(0.0), 1.0) - 0.0).abs() < 1e-6);
        assert!((lambda_at(0.5, Some(0.0), 2.0) - 0.0).abs() < 1e-6);
    }
}
