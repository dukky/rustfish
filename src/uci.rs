use super::*;
use crate::search::{ACTIVE_GO, GO_ISSUED, STOP_UPTO};
use std::sync::atomic::Ordering;
use std::sync::mpsc;

/// Bring the loaded net's feature-weight storage in line with `FtStore`
/// (evaluation is identical for every layout; only memory use changes).
/// Nets load in the auto layout, so the default changes nothing.
fn apply_ft_store(engine: &mut EngineState) {
    let Some(net) = engine.nnue_net.as_ref() else { return };
    let kind = net.ft_kind_for(engine.ft_store);
    if net.ft_kind() == kind {
        return;
    }
    match net.with_ft_kind(kind) {
        Ok(n) => {
            println!("info string FtStore: feature weights {:.1} MB", n.ft_bytes() as f64 / 1e6);
            engine.nnue_net = Some(std::sync::Arc::new(n));
        }
        Err(e) => println!("info string FtStore not applied: {e}"),
    }
    flush_stdout();
}

pub(crate) fn flush_stdout() {
    let _ = io::stdout().flush();
}

/// Read stdin on its own thread so `stop` and `isready` are handled while a
/// search runs on the main thread. Everything except `stop` (and `isready`
/// mid-search) is forwarded in order; the channel closes at EOF.
pub(crate) fn spawn_input_reader() -> mpsc::Receiver<String> {
    let (tx, rx) = mpsc::channel();
    thread::spawn(move || {
        for line in io::stdin().lock().lines() {
            let Ok(line) = line else { break };
            let cmd = line.trim();
            if cmd == "stop" {
                STOP_UPTO.store(GO_ISSUED.load(Ordering::SeqCst), Ordering::SeqCst);
                continue;
            }
            if cmd == "isready" && ACTIVE_GO.load(Ordering::SeqCst) != 0 {
                println!("readyok");
                flush_stdout();
                continue;
            }
            if cmd == "go" || cmd.starts_with("go ") {
                GO_ISSUED.fetch_add(1, Ordering::SeqCst);
            }
            if cmd == "quit" {
                crate::search::QUIT_SEEN.store(true, Ordering::SeqCst);
            }
            if tx.send(line).is_err() {
                break;
            }
        }
    });
    rx
}

pub(crate) fn handle_setoption(cmd: &str, engine: &mut EngineState) {
    let tokens: Vec<&str> = cmd.split_whitespace().collect();
    if tokens.len() < 3 {
        return;
    }

    let mut name = String::new();
    let mut value = String::new();
    let mut i = 1;
    while i < tokens.len() {
        match tokens[i] {
            "name" => {
                i += 1;
                while i < tokens.len() && tokens[i] != "value" {
                    if !name.is_empty() {
                        name.push(' ');
                    }
                    name.push_str(tokens[i]);
                    i += 1;
                }
            }
            "value" => {
                // Take the rest of the line verbatim, so a path such as
                // `C:\Chess  Tables\syzygy` keeps its exact spacing.
                let start = tokens[i].as_ptr() as usize - cmd.as_ptr() as usize + "value".len();
                value = cmd[start..].trim().to_string();
                break;
            }
            _ => i += 1,
        }
    }

    let n = name.to_ascii_lowercase();
    if n == "clear hash" {
        engine.tt.clear();
        return;
    }
    if n == "syzygypath" {
        let v = value.trim();
        if v.is_empty() || v == "<empty>" {
            engine.syzygy = None;
        } else {
            let tb = crate::syzygy::Tablebases::open(v);
            println!("info string syzygy: {} tables found (up to {} pieces)", tb.num_files(), tb.max_pieces);
            engine.syzygy = if tb.num_files() > 0 { Some(std::sync::Arc::new(tb)) } else { None };
        }
        return;
    }
    if n == "syzygyprobelimit" {
        if let Ok(v) = value.trim().parse::<u32>() {
            engine.syzygy_probe_limit = v.min(7);
        }
        return;
    }
    if n == "move overhead" {
        if let Ok(ms) = value.trim().parse::<u64>() {
            engine.move_overhead = ms.min(5000);
        }
        return;
    }
    if n == "hash" {
        if let Ok(mb) = value.trim().parse::<usize>() {
            engine.set_hash(mb);
        }
        return;
    }
    if n == "threads" {
        if let Ok(threads) = value.trim().parse::<usize>() {
            engine.set_threads(threads);
        }
        return;
    }
    if n == "ownbook" {
        let v = value.trim().to_ascii_lowercase();
        engine.own_book = v == "true" || v == "1" || v == "on";
        return;
    }
    if n == "bookstyle" {
        let style = match value.trim().to_ascii_lowercase().as_str() {
            "grinder" | "solid" => Some(BookStyle::Grinder),
            "chaos" | "sharp" => Some(BookStyle::Chaos),
            "normal" | "" => Some(BookStyle::Normal),
            _ => None,
        };
        if let Some(style) = style {
            engine.set_book_style(style);
        }
        return;
    }
    if n == "bookfile" {
        let path = value.trim();
        if path.is_empty() || path.eq_ignore_ascii_case("none") || path == "-" {
            engine.set_book_file(None);
        } else {
            engine.set_book_file(Some(path.to_string()));
        }
        return;
    }

    if n == "ftstore" {
        engine.ft_store = match value.trim().to_ascii_lowercase().as_str() {
            "i16" => crate::nnue::ROW_I16,
            "i8" => crate::nnue::ROW_I8,
            "i8x4" => crate::nnue::ROW_I8X4,
            _ => crate::nnue::FT_AUTO,
        };
        apply_ft_store(engine);
        engine.eval_cache.clear();
        engine.helpers.clear();
        engine.tt.clear();
        return;
    }

    if n == "evalfile" {
        let path = value.trim();
        let embedded = || Some(std::sync::Arc::new(crate::nnue::Network::from_bytes(crate::EMBEDDED_NET).expect("embedded NNUE net")));
        if path.eq_ignore_ascii_case("none") || path == "-" {
            engine.nnue_net = None;
        } else if path.is_empty() || path == "<empty>" {
            // GUIs send the (empty) default back; that means the embedded net.
            engine.nnue_net = embedded();
        } else {
            match crate::nnue::Network::load(path) {
                Ok(net) => {
                    let ft = crate::nnue::ft_kind_name(net.ft_kind());
                    engine.nnue_net = Some(std::sync::Arc::new(net));
                    println!("info string loaded NNUE {path} (feature weights {ft})");
                }
                Err(e) => {
                    engine.nnue_net = embedded();
                    println!("info string EvalFile error: {e}; using the embedded net");
                }
            }
            flush_stdout();
        }
        apply_ft_store(engine);
        // Cached static evals belong to the previous evaluator.
        engine.eval_cache.clear();
        engine.helpers.clear();
        engine.tt.clear();
        return;
    }
    if n == "usennue" {
        let v = value.trim().to_ascii_lowercase();
        engine.use_nnue = v == "true" || v == "1" || v == "on";
        if engine.use_nnue && engine.nnue_net.is_none() {
            println!("info string UseNNUE set but no EvalFile loaded; using HCE");
            flush_stdout();
        }
        engine.eval_cache.clear();
        engine.helpers.clear();
        engine.tt.clear();
        return;
    }

    if n == "threathistory" {
        let v = value.trim().to_ascii_lowercase();
        engine.search_params.threat_history = v == "true" || v == "1" || v == "on";
        return;
    }

    if let Ok(v) = value.trim().parse::<i32>() {
        match n.as_str() {
            "senegativeextension" => engine.search_params.se_negative_extension = v.clamp(0, 3),
            "futilitymargind1" => engine.search_params.futility_margin_d1 = v.clamp(0, 500),
            "futilitymargind2" => engine.search_params.futility_margin_d2 = v.clamp(0, 700),
            "lmrcutnode" => engine.search_params.lmr_cut_node = v.clamp(0, 4),
            "lmrpvnode" => engine.search_params.lmr_pv_node = v.clamp(0, 4),
            "reversefutilitymargind1" => {
                engine.search_params.reverse_futility_margin_d1 = v.clamp(0, 500)
            }
            "reversefutilitymargind2" => {
                engine.search_params.reverse_futility_margin_d2 = v.clamp(0, 700)
            }
            "reversefutilitymargind3" => {
                engine.search_params.reverse_futility_margin_d3 = v.clamp(0, 900)
            }
            "nullreductionbase" => engine.search_params.null_reduction_base = v.clamp(0, 6),
            "threatescapebonus" => engine.search_params.threat_escape_bonus = v.clamp(0, 30_000),
            "nullreductiondepthdiv" => engine.search_params.null_reduction_depth_div = v.clamp(1, 12),
            "lmrnotimproving" => engine.search_params.lmr_not_improving = v.clamp(0, 3),
            "lmrmindepth" => engine.search_params.lmr_min_depth = v.clamp(1, 12),
            "lmrextradepth" => engine.search_params.lmr_extra_depth = v.clamp(1, 16),
            "rule50div" => engine.search_params.rule50_div = v.clamp(101, 2000),
            _ => {
                // SPSA builds (`--features tune`): the table depends on two of them.
                if crate::tunables::set(n.as_str(), v) {
                    engine.lmr_table = crate::search::build_lmr_table();
                }
            }
        }
    }

    if let Ok(v) = value.trim().parse::<usize>() {
        match n.as_str() {
            "lmplimitd1" => engine.search_params.lmp_limit_d1 = v.clamp(0, 24),
            "lmplimitd2" => engine.search_params.lmp_limit_d2 = v.clamp(0, 32),
            "lmplimitd3" => engine.search_params.lmp_limit_d3 = v.clamp(0, 40),
            "lmrminmoveindex" => engine.search_params.lmr_min_move_index = v.clamp(1, 24),
            "lmrextramoveindex" => engine.search_params.lmr_extra_move_index = v.clamp(1, 32),
            "nodetmbase" => engine.search_params.node_tm_base = (v.max(0) as u64).clamp(110, 300),
            "nodetmscale" => engine.search_params.node_tm_scale = (v.max(0) as u64).clamp(50, 300),
            _ => {}
        }
    }
}

pub(crate) fn handle_position(cmd: &str, board: &mut Board, engine: &mut EngineState) {
    let tokens: Vec<&str> = cmd.split_whitespace().collect();
    if tokens.len() < 2 {
        return;
    }

    let mut i = 1;
    if tokens[i] == "startpos" {
        board.set_startpos();
        i += 1;
    } else if tokens[i] == "fen" {
        i += 1;
        let mut fen_parts = Vec::new();
        while i < tokens.len() && tokens[i] != "moves" {
            fen_parts.push(tokens[i]);
            i += 1;
        }
        let fen = fen_parts.join(" ");
        board.set_fen(&fen);
    }

    engine.position_history.clear();
    engine.position_history.push(board_hash(board, &engine.zobrist));

    if i < tokens.len() && tokens[i] == "moves" {
        i += 1;
        while i < tokens.len() {
            if let Some(mv) = parse_uci_move(board, tokens[i]) {
                let _ = board.make_move(mv);
                engine.position_history.push(board_hash(board, &engine.zobrist));
            }
            i += 1;
        }
    }
}

pub(crate) fn handle_perft(cmd: &str, board: &mut Board) {
    let tokens: Vec<&str> = cmd.split_whitespace().collect();
    let depth: i32 = if tokens.len() >= 2 {
        tokens[1].parse().unwrap_or(1)
    } else {
        1
    };
    let start = Instant::now();
    let nodes = perft(board, depth.max(0));
    let ms = start.elapsed().as_millis() as u64;
    println!("info string perft depth {} nodes {} time {}", depth.max(0), nodes, ms);
    flush_stdout();
}

pub(crate) fn handle_divide(cmd: &str, board: &mut Board) {
    let tokens: Vec<&str> = cmd.split_whitespace().collect();
    let depth: i32 = if tokens.len() >= 2 {
        tokens[1].parse().unwrap_or(1)
    } else {
        1
    };
    let d = depth.max(1);
    let start = Instant::now();
    let mut total = 0u64;

    let mut root = Vec::new();
    board.generate_legal_moves(false, &mut root);
    root.sort_by_key(|m| move_to_uci(*m));
    for mv in root {
        let undo = board.make_move(mv);
        let n = perft(board, d - 1);
        board.undo_move(mv, undo);
        total += n;
        println!("{} {}", move_to_uci(mv), n);
    }

    let ms = start.elapsed().as_millis() as u64;
    println!("info string divide depth {} total {} time {}", d, total, ms);
    flush_stdout();
}

pub(crate) fn perft(board: &mut Board, depth: i32) -> u64 {
    if depth <= 0 {
        return 1;
    }
    let mut moves = Vec::new();
    board.generate_legal_moves(false, &mut moves);
    if depth == 1 {
        return moves.len() as u64;
    }

    let mut nodes = 0u64;
    for mv in moves {
        let undo = board.make_move(mv);
        nodes += perft(board, depth - 1);
        board.undo_move(mv, undo);
    }
    nodes
}

pub(crate) fn handle_perft_test(board: &mut Board) {
    let tests: [(&str, i32, u64); 8] = [
        (
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            1,
            20,
        ),
        (
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            2,
            400,
        ),
        (
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            3,
            8902,
        ),
        (
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            4,
            197281,
        ),
        (
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
            1,
            26,
        ),
        (
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
            2,
            568,
        ),
        (
            "8/8/8/3pP3/8/8/8/8 w - d6 0 1",
            1,
            2,
        ),
        (
            "8/P7/8/8/8/8/7p/7k w - - 0 1",
            1,
            4,
        ),
    ];

    let old = board.clone();
    let mut ok = 0usize;
    let start = Instant::now();
    for (idx, (fen, depth, expected)) in tests.iter().enumerate() {
        board.set_fen(fen);
        let got = perft(board, *depth);
        if got == *expected {
            ok += 1;
            println!("info string perfttest {} ok depth {} nodes {}", idx + 1, depth, got);
        } else {
            println!(
                "info string perfttest {} FAIL depth {} got {} expected {} fen {}",
                idx + 1,
                depth,
                got,
                expected,
                fen
            );
        }
    }
    *board = old;

    let ms = start.elapsed().as_millis() as u64;
    println!(
        "info string perfttest summary {}/{} passed in {} ms",
        ok,
        tests.len(),
        ms
    );
    flush_stdout();
}

fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

fn check_legal_move_regression(
    board: &mut Board,
    fen: &str,
    required: &[&str],
    forbidden: &[&str],
) -> Result<(), String> {
    board.set_fen(fen);
    let mut legal = Vec::new();
    board.generate_legal_moves(false, &mut legal);
    let legal_uci: Vec<String> = legal.into_iter().map(move_to_uci).collect();

    for mv in required {
        if !legal_uci.iter().any(|legal_mv| legal_mv == mv) {
            return Err(format!(
                "missing required move {} in fen {} legal {:?}",
                mv, fen, legal_uci
            ));
        }
    }

    for mv in forbidden {
        if legal_uci.iter().any(|legal_mv| legal_mv == mv) {
            return Err(format!(
                "found forbidden move {} in fen {} legal {:?}",
                mv, fen, legal_uci
            ));
        }
    }

    Ok(())
}

pub(crate) fn handle_selftest(cmd: &str, board: &mut Board) {
    let tokens: Vec<&str> = cmd.split_whitespace().collect();
    let iters: usize = if tokens.len() >= 2 {
        tokens[1].parse().unwrap_or(200)
    } else {
        200
    };

    let old = board.clone();
    let mut rng = 0x1234_5678_9abc_def0u64;
    let mut tests_done = 0usize;
    let edge_fens = [
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "8/8/8/3pP3/8/8/8/8 w - d6 0 1",
        "8/P7/8/8/8/8/7p/7k w - - 0 1",
        "4k3/8/8/8/8/8/4r3/4K3 w - - 0 1",
    ];
    let regression_suites = [
        (
            "4r1k1/8/8/8/8/8/4N3/4K3 w - - 0 1",
            &[][..],
            &["e2c1", "e2c3", "e2d4", "e2f4", "e2g3", "e2g1"][..],
        ),
        (
            "4r1k1/8/8/8/8/8/3B4/4K3 w - - 0 1",
            &["d2e3"][..],
            &["d2c3", "d2b4", "d2a5", "d2f4"][..],
        ),
        (
            "4k3/8/8/8/1b6/8/4r3/3QK3 w - - 0 1",
            &[][..],
            &["d1d8", "d1e2", "d1h5"][..],
        ),
    ];

    let mut legal = Vec::new();
    for fen in edge_fens {
        board.set_fen(fen);
        let baseline = board.clone();
        board.generate_legal_moves(false, &mut legal);
        for mv in legal.iter().copied() {
            let undo = board.make_move(mv);
            let acc_ok = board.eval_acc == board.recompute_eval_acc()
                && board.bb == board.recompute_bb();
            board.undo_move(mv, undo);
            if *board != baseline
                || !acc_ok
                || board.eval_acc != baseline.eval_acc
                || board.bb != baseline.bb
            {
                println!(
                    "info string selftest FAIL edge make/undo mismatch at move {} fen {}",
                    move_to_uci(mv),
                    fen
                );
                *board = old;
                flush_stdout();
                return;
            }
            tests_done += 1;
        }
    }

    for (fen, required, forbidden) in regression_suites {
        match check_legal_move_regression(board, fen, required, forbidden) {
            Ok(()) => tests_done += required.len() + forbidden.len(),
            Err(err) => {
                println!("info string selftest FAIL regression {}", err);
                *board = old;
                flush_stdout();
                return;
            }
        }
    }

    for _ in 0..iters {
        board.set_startpos();
        let plies = (xorshift64(&mut rng) % 40) as usize;
        for _ in 0..plies {
            board.generate_legal_moves(false, &mut legal);
            if legal.is_empty() {
                break;
            }
            let idx = (xorshift64(&mut rng) as usize) % legal.len();
            let _ = board.make_move(legal[idx]);
        }

        let baseline = board.clone();
        board.generate_legal_moves(false, &mut legal);
        for mv in legal.iter().copied() {
            let undo = board.make_move(mv);
            if board.eval_acc != board.recompute_eval_acc() || board.bb != board.recompute_bb() {
                println!(
                    "info string selftest FAIL incremental eval_acc/bb mismatch after move {}",
                    move_to_uci(mv)
                );
                *board = old;
                flush_stdout();
                return;
            }
            board.undo_move(mv, undo);
            if *board != baseline
                || board.eval_acc != baseline.eval_acc
                || board.bb != baseline.bb
            {
                println!("info string selftest FAIL make/undo mismatch at move {}", move_to_uci(mv));
                *board = old;
                flush_stdout();
                return;
            }
            tests_done += 1;
        }
    }

    *board = old;
    println!("info string selftest ok positions {} makeundo_checks {}", iters, tests_done);
    flush_stdout();
}

const BENCH_DEPTH: i32 = 9;
const BENCH_HASH_MB: usize = 16;
pub(crate) const BENCH_FENS: [&str; 13] = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r1bq1rk1/pppn1ppp/3bpn2/3p4/2PP4/2N1PN2/PPQ2PPP/R1B1KB1R w KQ - 2 8",
    "r3k2r/p1ppqpb1/bn2pnp1/2pP4/1p2P3/2N2N2/PPQBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3pk1/4P1p1/5P2/8 w - - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
    "4rrk1/pp1n3p/3q2pQ/2p1pb2/2PP4/2P3N1/P2B2PP/4RRK1 b - - 7 19",
    "r3r1k1/2p2ppp/p1p1bn2/8/1q2P3/2NPQN2/PPP3PP/R4RK1 b - - 2 15",
    "6k1/6p1/6Pp/ppp5/3pn2P/1P3K2/1PP2P2/8 b - - 0 1",
    "8/8/8/8/5kp1/P7/8/1K1N4 w - - 0 80",
];

/// Fixed-depth search over BENCH_FENS with fresh state per position, one
/// thread, and a fixed hash size, so the node total is a signature of search
/// behavior: CI rejects a commit whose total changes without a `Bench:` line.
pub(crate) fn handle_bench(cmd: &str, board: &mut Board, engine: &mut EngineState) {
    let depth = cmd
        .split_whitespace()
        .nth(1)
        .and_then(|d| d.parse().ok())
        .unwrap_or(BENCH_DEPTH);
    let (saved_book, saved_threads, saved_hash) = (engine.own_book, engine.threads, engine.hash_mb);
    engine.own_book = false;
    engine.threads = 1;
    engine.set_hash(BENCH_HASH_MB);

    let start = Instant::now();
    let mut total_nodes = 0u64;
    for fen in BENCH_FENS {
        engine.clear_for_new_game();
        handle_position(&format!("position fen {}", fen), board, engine);
        handle_go(&format!("go depth {}", depth), board, engine);
        total_nodes += engine.last_search_nodes;
    }
    let ms = (start.elapsed().as_millis() as u64).max(1);

    engine.own_book = saved_book;
    engine.threads = saved_threads;
    engine.set_hash(saved_hash);
    engine.clear_for_new_game();
    board.set_startpos();

    println!("Total time (ms) : {}", ms);
    println!("Nodes searched  : {}", total_nodes);
    println!("Nodes/second    : {}", total_nodes * 1000 / ms);
    println!("NNUE SIMD       : {}", crate::nnue::simd_name());
    flush_stdout();
}

/// Hash of the static eval over a fixed, deterministic set of positions: seeded
/// random walks from BENCH_FENS, evaluating every legal child along the way.
/// Bench node counts only show search behaviour at bench depth; this shows
/// the eval itself is unchanged, which is what an exact speedup must keep.
/// `evalhash [walks_per_fen] [plies]`; the merge queue compares candidate and
/// main with the defaults.
pub(crate) fn handle_evalhash(cmd: &str, board: &mut Board, net: Option<std::sync::Arc<crate::nnue::Network>>) {
    let mut args = cmd.split_whitespace().skip(1).map(|a| a.parse::<usize>().ok());
    let walks = args.next().flatten().unwrap_or(8);
    let plies = args.next().flatten().unwrap_or(60);
    let has_nnue = net.is_some();
    // The NNUE accumulators are refreshed only by set_fen; every other
    // position is reached by incremental make/undo, so the NNUE hash covers
    // the update and output kernels exactly as search uses them.
    board.attach_nnue(net);
    let mut seed = 0x5eed_e7a1_u64;
    let fnv = |h: u64, v: i32| (h ^ (v as u32 as u64)).wrapping_mul(0x0100_0000_01b3);
    let (mut hash, mut nnue_hash) = (0xcbf2_9ce4_8422_2325_u64, 0xcbf2_9ce4_8422_2325_u64);
    let mut count = 0u64;
    let mut mix = |b: &Board| {
        hash = fnv(hash, eval::hce_for_side(b));
        if has_nnue {
            nnue_hash = fnv(nnue_hash, eval::eval_for_side(b));
        }
        count += 1;
    };
    let mut moves = Vec::new();
    let mut children = Vec::new();
    for fen in BENCH_FENS {
        for _ in 0..walks {
            board.set_fen(fen);
            for _ in 0..plies {
                mix(board);
                board.generate_legal_moves(false, &mut moves);
                if moves.is_empty() {
                    break;
                }
                children.clear();
                children.extend_from_slice(&moves);
                for &mv in &children {
                    let undo = board.make_move(mv);
                    mix(board);
                    board.undo_move(mv, undo);
                }
                let mv = children[(tt::splitmix64(&mut seed) % children.len() as u64) as usize];
                board.make_move(mv);
            }
        }
    }
    board.attach_nnue(None);
    board.set_startpos();
    println!("Evals hashed    : {}", count);
    println!("Eval hash       : {:016x}", hash);
    if has_nnue {
        println!("NNUE evals      : {}", count);
        println!("NNUE eval hash  : {:016x}", nnue_hash);
    }
    flush_stdout();
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn setoption_paths_and_gui_defaults() {
        thread::Builder::new().stack_size(8 * 1024 * 1024).spawn(setoption_paths_body).unwrap().join().unwrap();
    }

    fn setoption_paths_body() {
        let mut engine = EngineState::new();
        handle_setoption("setoption name BookFile value C:\\Chess  Books\\my book.txt ", &mut engine);
        assert_eq!(engine.book_file.as_deref(), Some("C:\\Chess  Books\\my book.txt"));
        // A GUI echoing the empty EvalFile default, or a bad path, keeps a net.
        handle_setoption("setoption name EvalFile value", &mut engine);
        assert!(engine.nnue_net.is_some());
        handle_setoption("setoption name EvalFile value <empty>", &mut engine);
        assert!(engine.nnue_net.is_some());
        handle_setoption("setoption name EvalFile value no/such/net.bin", &mut engine);
        assert!(engine.nnue_net.is_some());
        handle_setoption("setoption name EvalFile value none", &mut engine);
        assert!(engine.nnue_net.is_none());
    }

    #[test]
    fn position_moves_preserve_repetition_history() {
        thread::Builder::new()
            .stack_size(8 * 1024 * 1024)
            .spawn(|| {
                let mut board = Board::new();
                let mut engine = EngineState::new();
                handle_position(
                    "position startpos moves g1f3 g8f6 f3g1 f6g8",
                    &mut board,
                    &mut engine,
                );

                let key = board_hash(&board, &engine.zobrist);
                assert_eq!(engine.position_history.first().copied(), Some(key));
                assert_eq!(engine.position_history.last().copied(), Some(key));
                assert!(crate::search::is_repetition(
                    &engine.position_history,
                    key,
                    board.halfmove_clock,
                ));
            })
            .unwrap()
            .join()
            .unwrap();
    }
}

/// Research diagnostic (scripts/diag/eval_vs_clover.py): `evalfens <path>`
/// prints, for each FEN line of `path`, `<static eval stm cp> <in check 0/1>
/// <tactical 0/1>`: the raw static eval (net output, no correction history,
/// no rule-50 scaling, no search) and whether the side to move has a capture
/// or promotion with SEE >= 0 (so the position is not quiet).
pub(crate) fn handle_evalfens(cmd: &str, board: &mut Board, net: Option<std::sync::Arc<crate::nnue::Network>>) {
    let Some(path) = cmd.split_whitespace().nth(1) else { return };
    let Ok(text) = std::fs::read_to_string(path) else {
        println!("info string cannot read {path}");
        return;
    };
    let mut moves = Vec::new();
    for line in text.lines().filter(|l| !l.trim().is_empty()) {
        board.set_fen(line.trim());
        board.attach_nnue(net.clone());
        let ev = eval::eval_for_side(board);
        let check = board.is_in_check(board.side_to_move);
        board.generate_legal_moves(true, &mut moves);
        let tactical = moves.iter().any(|&m| crate::search::see_ge(board, m, 0));
        println!("{} {} {}", ev, check as u8, tactical as u8);
    }
    board.attach_nnue(None);
    board.set_startpos();
    flush_stdout();
}
