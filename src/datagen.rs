//! Self-play data generation (training data for NNUE and the Texel tuner).
//!
//! `datagen <out.txt> <games> [nodes] [threads] [seed] [first_game] [softnodes=N] [randplies=N] [rule50div=N]`
//! plays fixed-node self-play games from random openings and writes one
//! position per line in the shared training format:
//!
//! `<FEN> | <score_cp from White's view> | <result from White's view: 1.0/0.5/0.0>`
//!
//! Games are numbered `first_game .. first_game + games`, and game `g` depends
//! only on (`seed`, `g`, `nodes`): its RNG is derived from both, and the
//! engine's TT and history tables are cleared before it starts. Output is
//! written in game order, so a run is byte-identical for any thread count, and
//! CI shards that split one seed into disjoint game ranges concatenate into
//! exactly the file a single run would have written.
//!
//! Openings are startpos plus 8 or 9 uniformly random legal plies (`randplies=N`:
//! N or N+1, default 8, so either side can be to move); starts that
//! a short search scores beyond OPENING_MAX_SCORE are rejected. A position is
//! recorded unless the side to move is in check, the search's best move is a
//! capture or promotion, or the score is a mate score. Games end on mate,
//! stalemate, the 50-move rule, threefold repetition or insufficient material,
//! or are adjudicated: a win once |score| >= WIN_SCORE for WIN_PLIES plies in a
//! row (same sign) or on a mate score, a draw once |score| <= DRAW_SCORE for
//! DRAW_PLIES plies in a row after DRAW_MIN_PLY. No effect on normal play.
//!
//! `softnodes=N` (off by default) changes how a move's search ends: iterative
//! deepening stops after the first iteration that completes past N nodes, and
//! `nodes` becomes only the hard cap that aborts an iteration. Without it the
//! search always runs into the `nodes` cap and throws the unfinished
//! iteration away (the score and move come from the last completed one), so a
//! soft limit spends fewer nodes per completed depth. It changes the data
//! (search depth per label), which is why it is opt-in.

use super::*;
use crate::movegen::square_to_string;
use crate::search::{LAST_SEARCH_DEPTH, LAST_SEARCH_SCORE, QUIET_SEARCH, SOFT_NODE_LIMIT};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::BufWriter;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

const RANDOM_PLIES_MIN: usize = 8; // default: 8 or 9, so either side can be to move
const RANDOM_PLIES_MAX: usize = 40;
const OPENING_PROBE_NODES: u64 = 1000;
const OPENING_MAX_SCORE: i32 = 400;
const MAX_GAME_PLIES: usize = 400;
const MATE_THRESHOLD: i32 = MATE_SCORE - 1000;
const WIN_SCORE: i32 = 1000;
const WIN_PLIES: u32 = 4;
const DRAW_SCORE: i32 = 10;
const DRAW_PLIES: u32 = 10;
const DRAW_MIN_PLY: usize = 80; // move 40
const DATAGEN_HASH_MB: usize = 16;
const REPORT_EVERY: u64 = 100;

struct Output {
    out: BufWriter<File>,
    next: u64,                      // next game index to write
    pending: BTreeMap<u64, String>, // finished games waiting for earlier ones
}

struct Shared {
    first_game: u64,
    end_game: u64,
    nodes: u64,
    soft_nodes: Option<u64>,
    rand_plies: usize,
    rule50_div: i32,
    seed: u64,
    next_game: AtomicU64,
    games_done: AtomicU64,
    positions: AtomicU64,
    plies: AtomicU64,
    adjudicated: AtomicU64,
    searches: AtomicU64,      // game-move searches (opening probes excluded)
    search_nodes: AtomicU64,  // their nodes
    search_depth: AtomicU64,  // sum of their completed depths
    results: [AtomicU64; 3], // white wins, draws, black wins
    output: Mutex<Output>,
    start: Instant,
}

pub(crate) fn handle_datagen(cmd: &str) {
    // Positional arguments, then optional `key=value` options in any order.
    let tokens: Vec<&str> = cmd.split_whitespace().filter(|t| !t.contains('=')).collect();
    let mut soft_nodes = None;
    let mut rand_plies = RANDOM_PLIES_MIN;
    // The search's 50-move eval scaling (UCI Rule50Div). Default = the
    // engine's; 2000 makes labels (almost) clock-free, which the net cannot see.
    let mut rule50_div = SearchParams::default().rule50_div;
    for opt in cmd.split_whitespace().filter(|t| t.contains('=')) {
        match opt.split_once('=') {
            Some(("softnodes", v)) => match v.parse::<u64>() {
                Ok(n) if n > 0 => soft_nodes = Some(n),
                _ => {
                    eprintln!("datagen: bad softnodes value {:?}", v);
                    return;
                }
            },
            Some(("randplies", v)) => match v.parse::<usize>() {
                Ok(n) if (1..=RANDOM_PLIES_MAX).contains(&n) => rand_plies = n,
                _ => {
                    eprintln!("datagen: bad randplies value {:?} (1..={})", v, RANDOM_PLIES_MAX);
                    return;
                }
            },
            Some(("rule50div", v)) => match v.parse::<i32>() {
                Ok(n) if (101..=2000).contains(&n) => rule50_div = n,
                _ => {
                    eprintln!("datagen: bad rule50div value {:?} (101..=2000)", v);
                    return;
                }
            },
            _ => {
                eprintln!("datagen: unknown option {:?}", opt);
                return;
            }
        }
    }
    let Some(path) = tokens.get(1) else {
        eprintln!("usage: datagen <out.txt> <games> [nodes] [threads] [seed] [first_game] [softnodes=N] [randplies=N]");
        return;
    };
    let arg = |i: usize, default: u64| tokens.get(i).and_then(|t| t.parse::<u64>().ok()).unwrap_or(default);
    let games = arg(2, 100);
    let nodes = arg(3, 5000).max(1);
    let threads = (arg(4, 1) as usize).clamp(1, 256);
    let seed = arg(5, 1);
    let first_game = arg(6, 0);
    let file = match File::create(path) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("datagen: cannot create {}: {}", path, e);
            return;
        }
    };

    let shared = Arc::new(Shared {
        first_game,
        end_game: first_game.saturating_add(games),
        nodes,
        soft_nodes,
        rand_plies,
        rule50_div,
        seed,
        next_game: AtomicU64::new(first_game),
        games_done: AtomicU64::new(0),
        positions: AtomicU64::new(0),
        plies: AtomicU64::new(0),
        adjudicated: AtomicU64::new(0),
        searches: AtomicU64::new(0),
        search_nodes: AtomicU64::new(0),
        search_depth: AtomicU64::new(0),
        results: [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)],
        output: Mutex::new(Output {
            out: BufWriter::with_capacity(1 << 20, file),
            next: first_game,
            pending: BTreeMap::new(),
        }),
        start: Instant::now(),
    });
    eprintln!(
        "datagen: games {}..{} seed {} nodes {} softnodes {} randplies {} rule50div {} threads {} -> {}",
        first_game,
        shared.end_game,
        seed,
        nodes,
        soft_nodes.map_or("off".to_string(), |n| n.to_string()),
        rand_plies,
        rule50_div,
        threads,
        path
    );

    let handles: Vec<_> = (0..threads)
        .map(|_| {
            let shared = Arc::clone(&shared);
            thread::Builder::new()
                .stack_size(64 * 1024 * 1024)
                .spawn(move || worker(&shared))
                .expect("spawn datagen thread")
        })
        .collect();
    for h in handles {
        let _ = h.join();
    }
    if let Ok(mut o) = shared.output.lock() {
        let _ = o.out.flush();
    }
    report(&shared, true);
}

fn report(shared: &Shared, final_line: bool) {
    let done = shared.games_done.load(Ordering::Relaxed);
    let pos = shared.positions.load(Ordering::Relaxed);
    let plies = shared.plies.load(Ordering::Relaxed);
    let adj = shared.adjudicated.load(Ordering::Relaxed);
    let secs = shared.start.elapsed().as_secs_f64().max(1e-3);
    let r: Vec<u64> = shared.results.iter().map(|a| a.load(Ordering::Relaxed)).collect();
    let searches = shared.searches.load(Ordering::Relaxed).max(1) as f64;
    eprintln!(
        "datagen{}: games {}/{} positions {} ({:.1}/game, {:.1} plies/game, {} adjudicated) \
         {:.0}s {:.2} games/s {:.0} pos/s  W/D/L {}/{}/{}  {:.0} nodes/move depth {:.2}",
        if final_line { " done" } else { "" },
        done,
        shared.end_game - shared.first_game,
        pos,
        pos as f64 / done.max(1) as f64,
        plies as f64 / done.max(1) as f64,
        adj,
        secs,
        done as f64 / secs,
        pos as f64 / secs,
        r[0],
        r[1],
        r[2],
        shared.search_nodes.load(Ordering::Relaxed) as f64 / searches,
        shared.search_depth.load(Ordering::Relaxed) as f64 / searches,
    );
}

#[derive(Default)]
struct Game {
    result: i32,                   // +1 / 0 / -1 from White's side
    positions: Vec<(String, i32)>, // FEN, White-POV score
    plies: usize,
    adjudicated: bool,
    searches: u64,
    search_nodes: u64,
    search_depth: u64,
}

fn worker(shared: &Shared) {
    QUIET_SEARCH.with(|q| q.set(true));
    let soft_nodes = shared.soft_nodes.unwrap_or(u64::MAX);
    let mut board = Board::new();
    let mut engine = EngineState::new();
    engine.set_hash(DATAGEN_HASH_MB);
    engine.own_book = false;
    engine.threads = 1;
    engine.search_params.rule50_div = shared.rule50_div;
    // Opening probes get their own small engine, so the game engine is exactly
    // "freshly cleared" when a game's first real search starts.
    let mut probe = EngineState::new();
    probe.set_hash(1);
    probe.own_book = false;
    probe.threads = 1;
    probe.search_params.rule50_div = shared.rule50_div;
    let go = format!("go nodes {}", shared.nodes);
    let go_probe = format!("go nodes {}", OPENING_PROBE_NODES);

    loop {
        let g = shared.next_game.fetch_add(1, Ordering::Relaxed);
        if g >= shared.end_game {
            break;
        }
        let mut rng = splitmix64(splitmix64(shared.seed) ^ g);
        let mut game = Game::default();
        play_game(&mut board, &mut engine, &mut probe, &go, &go_probe, soft_nodes, shared.rand_plies, &mut rng, &mut game);

        let (res_str, idx) = match game.result {
            r if r > 0 => ("1.0", 0),
            0 => ("0.5", 1),
            _ => ("0.0", 2),
        };
        let mut text = String::with_capacity(game.positions.len() * 80);
        for (fen, score) in &game.positions {
            text.push_str(fen);
            text.push_str(&format!(" | {} | {}\n", score, res_str));
        }
        if let Ok(mut o) = shared.output.lock() {
            o.pending.insert(g, text);
            loop {
                let next = o.next;
                let Some(t) = o.pending.remove(&next) else { break };
                let _ = o.out.write_all(t.as_bytes());
                o.next += 1;
            }
        }
        shared.results[idx].fetch_add(1, Ordering::Relaxed);
        shared.positions.fetch_add(game.positions.len() as u64, Ordering::Relaxed);
        shared.plies.fetch_add(game.plies as u64, Ordering::Relaxed);
        if game.adjudicated {
            shared.adjudicated.fetch_add(1, Ordering::Relaxed);
        }
        shared.searches.fetch_add(game.searches, Ordering::Relaxed);
        shared.search_nodes.fetch_add(game.search_nodes, Ordering::Relaxed);
        shared.search_depth.fetch_add(game.search_depth, Ordering::Relaxed);
        let done = shared.games_done.fetch_add(1, Ordering::Relaxed) + 1;
        if done % REPORT_EVERY == 0 {
            report(shared, false);
        }
    }
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn next_rand(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    splitmix64(*state)
}

fn push_history(board: &Board, engine: &mut EngineState) {
    let h = board_hash(board, &engine.zobrist);
    engine.position_history.push(h);
}

/// Start position plus `rand_plies` or one more random legal plies, retried until the game is
/// still going and a short search does not find it lopsided. Leaves `engine`
/// cleared with the opening in its position history; returns the ply count.
fn random_opening(
    board: &mut Board,
    engine: &mut EngineState,
    probe: &mut EngineState,
    go_probe: &str,
    rand_plies: usize,
    rng: &mut u64,
) -> usize {
    let mut moves = Vec::new();
    'retry: loop {
        let plies = rand_plies + (next_rand(rng) & 1) as usize;
        board.set_startpos();
        probe.clear_for_new_game();
        push_history(board, probe);
        for _ in 0..plies {
            board.generate_legal_moves(false, &mut moves);
            if moves.is_empty() {
                continue 'retry;
            }
            let mv = moves[(next_rand(rng) % moves.len() as u64) as usize];
            let _ = board.make_move(mv);
            push_history(board, probe);
        }
        board.generate_legal_moves(false, &mut moves);
        if moves.is_empty() || handle_go(go_probe, board, probe).is_none() {
            continue;
        }
        if LAST_SEARCH_SCORE.with(|s| s.get()).abs() > OPENING_MAX_SCORE {
            continue;
        }
        engine.clear_for_new_game();
        engine.position_history.extend_from_slice(&probe.position_history);
        return plies;
    }
}

fn insufficient_material(board: &Board) -> bool {
    let mut minors = 0;
    for p in board.squares.iter().flatten() {
        match p.kind {
            PieceType::King => {}
            PieceType::Knight | PieceType::Bishop => minors += 1,
            _ => return false,
        }
    }
    minors <= 1
}

fn threefold(engine: &EngineState, halfmove_clock: u32) -> bool {
    let hist = &engine.position_history;
    let Some(&key) = hist.last() else { return false };
    let window = (halfmove_clock as usize + 1).min(hist.len());
    hist[hist.len() - window..].iter().filter(|&&h| h == key).count() >= 3
}

/// Plays one game into `game` (result, recorded positions, length).
#[allow(clippy::too_many_arguments)]
fn play_game(
    board: &mut Board,
    engine: &mut EngineState,
    probe: &mut EngineState,
    go: &str,
    go_probe: &str,
    soft_nodes: u64,
    rand_plies: usize,
    rng: &mut u64,
    game: &mut Game,
) {
    let start_ply = random_opening(board, engine, probe, go_probe, rand_plies, rng);
    let mut moves = Vec::new();
    let mut win_run = 0u32;
    let mut win_sign = 0i32;
    let mut draw_run = 0u32;
    game.result = 0;

    for ply in start_ply..MAX_GAME_PLIES {
        game.plies = ply;
        let white = board.side_to_move == Color::White;
        board.generate_legal_moves(false, &mut moves);
        let in_check = board.is_in_check(board.side_to_move);
        if moves.is_empty() {
            game.result = match (in_check, white) {
                (false, _) => 0,
                (true, true) => -1,
                (true, false) => 1,
            };
            return;
        }
        if board.halfmove_clock >= 100 || threefold(engine, board.halfmove_clock) || insufficient_material(board) {
            return;
        }

        // The soft limit applies to game moves only, never to opening probes.
        SOFT_NODE_LIMIT.with(|s| s.set(soft_nodes));
        let searched = handle_go(go, board, engine);
        SOFT_NODE_LIMIT.with(|s| s.set(u64::MAX));
        let Some(uci) = searched else { return };
        game.searches += 1;
        game.search_nodes += engine.last_search_nodes;
        game.search_depth += LAST_SEARCH_DEPTH.with(|d| d.get()) as u64;
        let Some(mv) = parse_uci_move(board, &uci) else { return };
        let score = LAST_SEARCH_SCORE.with(|s| s.get());
        let white_score = if white { score } else { -score };

        let noisy = mv.is_en_passant || mv.promotion.is_some() || board.squares[mv.to as usize].is_some();
        if !in_check && !noisy && white_score.abs() < MATE_THRESHOLD {
            // Record in net units (the engine searches in net units / NNUE_EVAL_DIV),
            // so every generation trains on the same score scale.
            let div = if board.nnue.is_some() { crate::eval::NNUE_EVAL_DIV } else { 1 };
            game.positions.push((board_to_fen(board), white_score * div));
        }

        if white_score.abs() >= MATE_THRESHOLD {
            game.result = white_score.signum();
            game.adjudicated = true;
            return;
        }
        if white_score.abs() >= WIN_SCORE {
            let sign = white_score.signum();
            if sign == win_sign {
                win_run += 1;
            } else {
                win_sign = sign;
                win_run = 1;
            }
            if win_run >= WIN_PLIES {
                game.result = sign;
                game.adjudicated = true;
                return;
            }
        } else {
            win_run = 0;
            win_sign = 0;
        }
        if ply >= DRAW_MIN_PLY && white_score.abs() <= DRAW_SCORE {
            draw_run += 1;
            if draw_run >= DRAW_PLIES {
                game.adjudicated = true;
                return;
            }
        } else {
            draw_run = 0;
        }

        let _ = board.make_move(mv);
        push_history(board, engine);
    }
    // Ply cap: scored as a draw.
    game.plies = MAX_GAME_PLIES;
    game.adjudicated = true;
}

fn board_to_fen(board: &Board) -> String {
    let mut s = String::new();
    for rank in (0..8).rev() {
        let mut empty = 0;
        for file in 0..8 {
            match board.squares[rank * 8 + file] {
                None => empty += 1,
                Some(p) => {
                    if empty > 0 {
                        s.push_str(&empty.to_string());
                        empty = 0;
                    }
                    let c = match p.kind {
                        PieceType::Pawn => 'p',
                        PieceType::Knight => 'n',
                        PieceType::Bishop => 'b',
                        PieceType::Rook => 'r',
                        PieceType::Queen => 'q',
                        PieceType::King => 'k',
                    };
                    s.push(if p.color == Color::White { c.to_ascii_uppercase() } else { c });
                }
            }
        }
        if empty > 0 {
            s.push_str(&empty.to_string());
        }
        if rank > 0 {
            s.push('/');
        }
    }
    s.push_str(if board.side_to_move == Color::White { " w " } else { " b " });
    let mut castling = String::new();
    for (bit, c) in [(1, 'K'), (2, 'Q'), (4, 'k'), (8, 'q')] {
        if board.castling & bit != 0 {
            castling.push(c);
        }
    }
    s.push_str(if castling.is_empty() { "-" } else { &castling });
    s.push(' ');
    s.push_str(&board.en_passant.map(square_to_string).unwrap_or_else(|| "-".to_string()));
    s.push_str(&format!(" {} {}", board.halfmove_clock, board.fullmove_number));
    s
}

// ---------------------------------------------------------------- relabel

/// `relabel <in.bin> <out.bin> [nodes] [threads] [twin.bin]`: rescore 32-byte trainer
/// records (`tools/nnue-trainer`, `unpack` output) with this engine's search,
/// the way datagen labels its own positions: `go nodes N` (default 5000),
/// score in net units from White's view, the record's result byte kept.
/// Records whose position is in check, whose best move is a capture or
/// promotion, or whose score is a mate score are dropped (datagen's filter).
/// The records carry no castling, en-passant or move counters: a side may
/// castle if its king and rook stand on their original squares, there is no
/// en-passant square and the move counters are 0 / 1.
///
/// Work is split into chunks of consecutive records (consecutive positions of
/// one game share a TT, as in datagen); each chunk starts from a cleared engine
/// and output is written in chunk order, so a run is byte-identical for any
/// thread count. `twin.bin` (optional) gets the same kept records with their
/// original scores, for a like-for-like A/B. Used for the T80 labels-vs-positions test (plan.md, 4 Dec).
pub(crate) fn handle_relabel(cmd: &str) {
    const REC: usize = 32;
    const CHUNK: usize = 4096;
    let args: Vec<&str> = cmd.split_whitespace().skip(1).collect();
    if args.len() < 2 {
        eprintln!("usage: relabel <in.bin> <out.bin> [nodes] [threads] [twin.bin]");
        return;
    }
    let nodes: u64 = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(5000).max(1);
    let threads: usize = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(1).max(1);
    let data = match std::fs::read(args[0]) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("relabel: cannot read {}: {}", args[0], e);
            return;
        }
    };
    let n = data.len() / REC;
    let chunks = n.div_ceil(CHUNK);
    let out = match File::create(args[1]) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("relabel: cannot create {}: {}", args[1], e);
            return;
        }
    };
    let twin = match args.get(4) {
        Some(p) => match File::create(p) {
            Ok(f) => Some(BufWriter::new(f)),
            Err(e) => {
                eprintln!("relabel: cannot create {}: {}", p, e);
                return;
            }
        },
        None => None,
    };
    eprintln!("relabel: {} records, {} chunks, nodes {}, threads {} -> {}", n, chunks, nodes, threads, args[1]);
    struct Out {
        out: BufWriter<File>,
        twin: Option<BufWriter<File>>,
        next: usize,
        pending: BTreeMap<usize, (Vec<u8>, Vec<u8>)>,
    }
    let data = Arc::new(data);
    let next_chunk = Arc::new(AtomicU64::new(0));
    let kept = Arc::new(AtomicU64::new(0));
    let done_recs = Arc::new(AtomicU64::new(0));
    let output = Arc::new(Mutex::new(Out { out: BufWriter::new(out), twin, next: 0, pending: BTreeMap::new() }));
    let start = std::time::Instant::now();
    let mut handles = Vec::new();
    for _ in 0..threads {
        let (data, next_chunk, kept, done_recs, output) =
            (data.clone(), next_chunk.clone(), kept.clone(), done_recs.clone(), output.clone());
        handles.push(std::thread::Builder::new().stack_size(64 * 1024 * 1024).spawn(move || {
            QUIET_SEARCH.with(|q| q.set(true));
            let mut board = Board::new();
            let mut engine = EngineState::new();
            engine.set_hash(DATAGEN_HASH_MB);
            engine.own_book = false;
            engine.threads = 1;
            let go = format!("go nodes {}", nodes);
            loop {
                let c = next_chunk.fetch_add(1, Ordering::Relaxed) as usize;
                if c >= chunks {
                    break;
                }
                engine.clear_for_new_game();
                let lo = c * CHUNK;
                let hi = ((c + 1) * CHUNK).min(n);
                let mut buf = Vec::with_capacity((hi - lo) * REC);
                let mut tbuf = Vec::with_capacity((hi - lo) * REC);
                for i in lo..hi {
                    let r = &data[i * REC..(i + 1) * REC];
                    let Some(fen) = record_fen(r) else { continue };
                    crate::uci::handle_position(&format!("position fen {}", fen), &mut board, &mut engine);
                    if board.is_in_check(board.side_to_move) {
                        continue;
                    }
                    let Some(uci) = handle_go(&go, &mut board, &mut engine) else { continue };
                    let Some(mv) = parse_uci_move(&mut board, &uci) else { continue };
                    let noisy =
                        mv.is_en_passant || mv.promotion.is_some() || board.squares[mv.to as usize].is_some();
                    let score = LAST_SEARCH_SCORE.with(|s| s.get());
                    let white = board.side_to_move == Color::White;
                    let white_score = if white { score } else { -score };
                    if noisy || white_score.abs() >= MATE_THRESHOLD {
                        continue;
                    }
                    let div = if board.nnue.is_some() { crate::eval::NNUE_EVAL_DIV } else { 1 };
                    let s = (white_score * div).clamp(-32000, 32000) as i16;
                    let mut rec = [0u8; REC];
                    rec.copy_from_slice(r);
                    rec[24..26].copy_from_slice(&s.to_le_bytes());
                    buf.extend_from_slice(&rec);
                    tbuf.extend_from_slice(r);
                }
                kept.fetch_add((buf.len() / REC) as u64, Ordering::Relaxed);
                let d = done_recs.fetch_add((hi - lo) as u64, Ordering::Relaxed) + (hi - lo) as u64;
                if let Ok(mut o) = output.lock() {
                    o.pending.insert(c, (buf, tbuf));
                    loop {
                        let next = o.next;
                        let Some((b, t)) = o.pending.remove(&next) else { break };
                        let _ = o.out.write_all(&b);
                        if let Some(tw) = o.twin.as_mut() {
                            let _ = tw.write_all(&t);
                        }
                        o.next += 1;
                    }
                }
                if c % 256 == 0 {
                    let t = start.elapsed().as_secs_f64();
                    eprintln!(
                        "relabel: {}/{} records ({:.1}%), kept {}, {:.0} rec/s, {:.0}s",
                        d,
                        n,
                        100.0 * d as f64 / n as f64,
                        kept.load(Ordering::Relaxed),
                        d as f64 / t,
                        t
                    );
                }
            }
        }).expect("spawn a relabel thread"));
    }
    for h in handles {
        let _ = h.join();
    }
    if let Ok(mut o) = output.lock() {
        let _ = o.out.flush();
        if let Some(tw) = o.twin.as_mut() {
            let _ = tw.flush();
        }
    }
    eprintln!(
        "relabel done: {} records, kept {}, {:.0}s",
        n,
        kept.load(Ordering::Relaxed),
        start.elapsed().as_secs_f64()
    );
}

/// FEN of a 32-byte trainer record (see `handle_relabel`), or None if it is malformed.
fn record_fen(r: &[u8]) -> Option<String> {
    let mut occ = u64::from_le_bytes(r[..8].try_into().ok()?);
    let mut sq = [None::<u8>; 64];
    let mut i = 0usize;
    while occ != 0 {
        let s = occ.trailing_zeros() as usize;
        occ &= occ - 1;
        if i >= 32 {
            return None;
        }
        let nib = r[8 + i / 2] >> (4 * (i & 1)) & 0xF;
        if nib & 7 > 5 {
            return None;
        }
        sq[s] = Some(nib);
        i += 1;
    }
    let mut fen = String::new();
    for rank in (0..8).rev() {
        let mut empty = 0;
        for file in 0..8 {
            match sq[rank * 8 + file] {
                None => empty += 1,
                Some(p) => {
                    if empty > 0 {
                        fen.push((b'0' + empty) as char);
                        empty = 0;
                    }
                    let c = b"pnbrqk"[(p & 7) as usize] as char;
                    fen.push(if p & 8 != 0 { c } else { c.to_ascii_uppercase() });
                }
            }
        }
        if empty > 0 {
            fen.push((b'0' + empty) as char);
        }
        if rank > 0 {
            fen.push('/');
        }
    }
    let at = |s: usize, p: u8| sq[s] == Some(p);
    let (wk, wr, bk, br) = (5u8, 3u8, 13u8, 11u8);
    let mut castle = String::new();
    if at(4, wk) && at(7, wr) {
        castle.push('K');
    }
    if at(4, wk) && at(0, wr) {
        castle.push('Q');
    }
    if at(60, bk) && at(63, br) {
        castle.push('k');
    }
    if at(60, bk) && at(56, br) {
        castle.push('q');
    }
    if castle.is_empty() {
        castle.push('-');
    }
    let stm = if r[27] == 1 { 'b' } else { 'w' };
    Some(format!("{} {} {} - 0 1", fen, stm, castle))
}

#[cfg(test)]
mod relabel_tests {
    #[test]
    fn record_fen_startpos() {
        // Encode the start position as the trainer does (square order a1..h8).
        let fen_board = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR";
        let mut squares = [0xFFu8; 64];
        let (mut rank, mut file) = (7i32, 0i32);
        for c in fen_board.chars() {
            match c {
                '/' => {
                    rank -= 1;
                    file = 0;
                }
                '1'..='8' => file += c as i32 - '0' as i32,
                _ => {
                    let kind = "pnbrqk".find(c.to_ascii_lowercase()).unwrap() as u8;
                    squares[(rank * 8 + file) as usize] = (c.is_ascii_lowercase() as u8) << 3 | kind;
                    file += 1;
                }
            }
        }
        let mut rec = [0u8; 32];
        let (mut occ, mut n) = (0u64, 0usize);
        for (s, &p) in squares.iter().enumerate() {
            if p != 0xFF {
                occ |= 1 << s;
                rec[8 + n / 2] |= p << (4 * (n & 1));
                n += 1;
            }
        }
        rec[..8].copy_from_slice(&occ.to_le_bytes());
        assert_eq!(
            super::record_fen(&rec).unwrap(),
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        );
    }
}
