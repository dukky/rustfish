# Research 2026-12-11: is our static eval better than Clover 9.1's?

Question (owner, 11 Dec): rustfish's NNUE eval alone vs Clover 9.1's eval
alone. The 19 Nov depth-1 games (+91 for us) included each engine's qsearch,
so they were not a pure eval test. This one is.

## Method

- **Pure static evals, both sides, no proxy.** Ours: a new diagnostic UCI
  command `evalfens <file>` (this branch only; src/uci.rs) prints the raw net
  output of main's embedded net (g18) for the side to move: no correction
  history, no rule-50 scaling, no search. Clover 9.1 has its own `eval` UCI
  command (found by black-box probing: `eval` prints one integer; it is side-to-move
  relative, e.g. White a knight down to move -925, Black to move +1014). Binary: the
  desktop's v9.1 build (~/agent-runs/search-depth/clover). Both read the same
  FENs (no castling/ep rights, halfmove 0, as stored in the records).
- **Positions:** held-out T80 March 2024 (`t80/val-t80-mar.bin`, Lc0
  self-play): 6 blocks of 20k consecutive records spread over the file,
  segmented into games (1906 whole games, 119,654 positions). Quiet filter by
  our engine: side to move not in check and no capture/promotion with
  SEE >= 0: **88,746 quiet positions**. Rustfish never trained on this month,
  but it did train on other T80 months, so T80 games/results are in-distribution
  for us; whether Clover's training data includes Lc0 data is unknown to us.
  This leans the game-result metric (a) our way; (b)/(c) use a neutral reference.
- **Reference:** Stockfish 19, 1 thread, 400k nodes per position (Hash 64,
  ucinewgame each), score cp plus its WDL expectation. 500 random games x up
  to 10 quiet positions were queued; the run was stopped at 2,907 labelled
  positions (2,932 rows after matching) to deliver on time.
- **Fairness:** each engine gets its own 1-parameter logistic scale
  E = sigmoid(eval/k), fitted on half the games (split by game hash) and
  scored on the other half; k vs game result: rustfish 188.0, Clover 192.6;
  k vs SF expected score: 155.6 / 158.0. CIs: 95%, game-cluster bootstrap, 200
  reps. Phase = non-pawn material (N/B 1, R 2, Q 4; opening >= 18, endgame < 8).
  Pairwise: all pairs of positions from the same game with |SF gap| >= 25 cp,
  compared in White's view.
- Script: `scripts/diag/eval_vs_clover.py` (sample / rustfish / peer / sf /
  analyze; stdlib only).

## Results (test half; diff = rustfish - Clover)

(a) vs game results, 43,333 quiet positions (lower is better)

| subset | n | rustfish | Clover | diff [95% CI] |
|---|---|---|---|---|
| log-loss all | 43333 | 0.6310 | 0.6389 | -0.0079 [-0.0101, -0.0057] |
| log-loss opening (phase>=18) | 19118 | 0.6608 | 0.6654 | -0.0046 [-0.0065, -0.0026] |
| log-loss middlegame (8-17) | 10078 | 0.5952 | 0.6033 | -0.0081 [-0.0125, -0.0039] |
| log-loss endgame (<8) | 14137 | 0.6162 | 0.6285 | -0.0123 [-0.0176, -0.0081] |
| log-loss abs(T80 cp)<150 | 30181 | 0.6993 | 0.7013 | -0.0021 [-0.0034, -0.0009] |
| log-loss abs(T80 cp) 150-400 | 6939 | 0.6334 | 0.6318 | 0.0016 [-0.0033, 0.0064] |
| log-loss abs(T80 cp)>=400 | 6213 | 0.2965 | 0.3435 | -0.0470 [-0.0555, -0.0397] |
| Brier all | 43333 | 0.0747 | 0.0777 | -0.0030 [-0.0039, -0.0022] |
| Brier opening (phase>=18) | 19118 | 0.1146 | 0.1166 | -0.0020 [-0.0028, -0.0011] |
| Brier middlegame (8-17) | 10078 | 0.0625 | 0.0654 | -0.0029 [-0.0045, -0.0014] |
| Brier endgame (<8) | 14137 | 0.0294 | 0.0338 | -0.0044 [-0.0062, -0.0029] |
| Brier abs(T80 cp)<150 | 30181 | 0.0731 | 0.0743 | -0.0012 [-0.0018, -0.0007] |
| Brier abs(T80 cp) 150-400 | 6939 | 0.0982 | 0.0981 | 0.0001 [-0.0020, 0.0021] |
| Brier abs(T80 cp)>=400 | 6213 | 0.0562 | 0.0715 | -0.0153 [-0.0183, -0.0128] |

(b) vs Stockfish reference, 1,374 quiet positions (Spearman: higher is better; MSE of calibrated E vs SF expected score: lower is better)

| subset | n | rustfish | Clover | diff [95% CI] |
|---|---|---|---|---|
| Spearman all | 1374 | 0.7840 | 0.7668 | 0.0172 [-0.0047, 0.0395] |
| Spearman opening (phase>=18) | 830 | 0.7190 | 0.7024 | 0.0166 [-0.0195, 0.0538] |
| Spearman middlegame (8-17) | 307 | 0.8423 | 0.8208 | 0.0215 [-0.0012, 0.0476] |
| Spearman endgame (<8) | 237 | 0.8851 | 0.8461 | 0.0390 [0.0043, 0.0862] |
| Spearman abs(SF cp)<150 (near-equal) | 1122 | 0.6360 | 0.6142 | 0.0218 [-0.0133, 0.0596] |
| Spearman abs(SF cp) 150-400 | 195 | 0.8021 | 0.7917 | 0.0104 [-0.0210, 0.0420] |
| calib. MSE all | 1374 | 0.0177 | 0.0207 | -0.0030 [-0.0053, -0.0014] |
| calib. MSE opening (phase>=18) | 830 | 0.0145 | 0.0157 | -0.0012 [-0.0023, -0.0002] |
| calib. MSE middlegame (8-17) | 307 | 0.0212 | 0.0244 | -0.0033 [-0.0061, -0.0006] |
| calib. MSE endgame (<8) | 237 | 0.0245 | 0.0336 | -0.0091 [-0.0164, -0.0030] |
| calib. MSE abs(SF cp)<150 (near-equal) | 1122 | 0.0100 | 0.0111 | -0.0011 [-0.0023, -0.0002] |
| calib. MSE abs(SF cp) 150-400 | 195 | 0.0596 | 0.0697 | -0.0101 [-0.0157, -0.0058] |

(c) same-game pairwise ranking accuracy vs SF (higher is better)

| subset | pairs | rustfish | Clover | diff [95% CI] |
|---|---|---|---|---|
| pairs all | 3625 | 0.7801 | 0.7833 | -0.0032 [-0.0247, 0.0193] |
| pairs both abs(SF cp)<150 | 2108 | 0.7600 | 0.7536 | 0.0064 [-0.0251, 0.0406] |

(|SF cp| >= 400 had too few positions for its own row; |T80 cp| bands use the
record's stored Lc0-derived score.)

## Verdict

On quiet positions our static eval is **at least as good as Clover 9.1's,
and somewhat better where it is measurable**: better calibrated against game
results (log-loss -0.008 [-0.010, -0.006]) and against Stockfish (MSE -0.0030
[-0.0053, -0.0014]); the advantage is largest in endgames and in decided
positions (|eval| >= 400) and smallest, though still significant, in
near-equal positions. On ordering alone it is a tie: Spearman vs SF +0.017
[-0.005, +0.040], same-game pairwise accuracy -0.003 [-0.025, +0.019].
In short, much of our edge is calibration and scale shape (decided and
endgame positions) rather than better ordering of near-equal middlegames. So the
-115 at 200k nodes against Clover is a search gap, not an eval gap; the
19 Nov depth-1 +91 overstated the eval edge (it also measured qsearch). Caveat:
the game-result metric favours us (we train on other T80 months); the neutral
SF metrics agree in direction but with a 2.9k-position reference and wider CIs.

## Neutral source rerun (12 Dec): CCRL Blitz 2026 games

The T80 test had a spoiler: our nets train on other T80 months, so Lc0 positions
and results are in-distribution for us. This rerun uses games neither engine
trained on.

- **Source:** CCRL Blitz games from computerchess.org.uk ("games by engine"
  archives of Reckless 0.9.0, PlentyChess 8.0.0, Integral 8, Viridithas 20.0.0
  and Stormphrax 8.0.0; all games are dated 2026). After removing duplicates
  (the same game appears in both players' archives) and dropping every game
  with Stockfish, Clover, rustfish or rustduck as a player (1,548 dropped; no
  rustfish games were present), **14,288 games** remain.
- **Why neutral:** g18 trains on our own self-play plus Lc0 T80 2024 Jan, Feb,
  Apr, May and Jun (`net/experiments.jsonl` train_data). Clover, per its public
  docs, trains on its own self-play (about 50% DFRC). Neither has seen
  third-party engine-vs-engine games at the CCRL time control, and these games
  are between other engines.
- **Positions:** a stdlib SAN replayer (`pgn` subcommand). It was checked
  against our movegen: legal-move counts matched rustfish `perft 1` on 7,897
  positions from 300 games, with no mismatches, and no game failed to parse.
  From each game, 8 positions are sampled evenly from ply 16 on (the first 16
  plies are skipped as the opening book), giving 114,304 positions. The same
  quiet filter as before leaves **60,884 quiet positions**. FENs carry the
  real castling and en passant rights; the halfmove clock is 0.
- **Reference:** Stockfish 19 (official linux universal build), 1 thread per
  process, 2 processes at nice 19 on the desktop, 400k nodes, Hash 64,
  ucinewgame before each position. Up to 3 random quiet positions per game:
  **40,042 positions labelled** (all of the sample). Note: 23% of the labels
  are exactly 0 cp. These games are drawish, and SF scores fortresses and
  repetitions as 0.
- **Third engine (result metrics only):** Stockfish 19's own static eval: the
  raw NNUE line of its `eval` command (side to move, internal units). It
  cannot be scored against SF search labels, so it appears only in (a).
- Everything else (per-engine logistic scale fitted on half the games, game
  split by hash, 200-rep game-cluster bootstrap) is unchanged. Bands in (a)
  use the SF label, so those rows cover labelled positions only. 93% of the
  labelled positions are near-equal (|SF cp| < 150): top-engine games rarely
  reach decided quiet positions.
- Scales: k vs result is rustfish 292.8, Clover 295.4, SF static 482.6
  (internal units); k vs SF expected score is 309.4 / 309.3.

### Results (test half; diff = rustfish - other)

(a) vs game results, 30,492 quiet positions (lower is better)

| subset | n | rustfish | Clover | diff vs Clover [95% CI] | SF static | diff vs SF static [95% CI] |
|---|---|---|---|---|---|---|
| log-loss all | 30492 | 0.6704 | 0.6740 | -0.0036 [-0.0041, -0.0031] | 0.6640 | +0.0064 [0.0057, 0.0070] |
| log-loss opening | 10964 | 0.6860 | 0.6868 | -0.0008 [-0.0014, -0.0002] | 0.6814 | +0.0045 [0.0036, 0.0055] |
| log-loss middlegame | 9167 | 0.6666 | 0.6711 | -0.0045 [-0.0054, -0.0035] | 0.6588 | +0.0078 [0.0066, 0.0089] |
| log-loss endgame | 10361 | 0.6574 | 0.6630 | -0.0057 [-0.0066, -0.0047] | 0.6502 | +0.0071 [0.0062, 0.0080] |
| log-loss abs(SF cp)<150 | 18778 | 0.6964 | 0.6965 | -0.0002 [-0.0005, 0.0002] | 0.6946 | +0.0018 [0.0012, 0.0023] |
| log-loss abs(SF cp) 150-400 | 737 | 0.3991 | 0.4456 | -0.0465 [-0.0533, -0.0394] | 0.3269 | +0.0722 [0.0623, 0.0796] |
| log-loss abs(SF cp)>=400 | 603 | 0.1626 | 0.2221 | -0.0595 [-0.0645, -0.0541] | 0.0824 | +0.0801 [0.0736, 0.0864] |
| Brier all | 30492 | 0.0180 | 0.0193 | -0.0013 [-0.0016, -0.0011] | 0.0157 | +0.0024 [0.0021, 0.0026] |
| Brier endgame | 10361 | 0.0103 | 0.0123 | -0.0020 [-0.0023, -0.0016] | 0.0081 | +0.0022 [0.0019, 0.0026] |
| Brier abs(SF cp)<150 | 18778 | 0.0147 | 0.0148 | -0.0001 [-0.0003, 0.0000] | 0.0137 | +0.0010 [0.0007, 0.0012] |

(b) vs Stockfish reference, 20,118 quiet positions (Spearman: higher is better; calibrated MSE: lower is better)

| subset | n | rustfish | Clover | diff [95% CI] |
|---|---|---|---|---|
| Spearman all | 20118 | 0.6916 | 0.6336 | +0.0580 [0.0515, 0.0653] |
| Spearman opening | 7414 | 0.6854 | 0.6430 | +0.0424 [0.0335, 0.0517] |
| Spearman middlegame | 6176 | 0.6627 | 0.6401 | +0.0226 [0.0138, 0.0331] |
| Spearman endgame | 6528 | 0.7428 | 0.6155 | +0.1272 [0.1153, 0.1411] |
| Spearman near-equal (abs(SF cp)<150) | 18778 | 0.6322 | 0.5646 | +0.0676 [0.0609, 0.0753] |
| Spearman abs(SF cp) 150-400 | 737 | 0.8447 | 0.8235 | +0.0212 [0.0090, 0.0340] |
| Spearman abs(SF cp)>=400 | 603 | 0.9132 | 0.9252 | -0.0120 [-0.0202, -0.0038] |
| calib. MSE all | 20118 | 0.0099 | 0.0115 | -0.0016 [-0.0017, -0.0014] |
| calib. MSE middlegame | 6176 | 0.0122 | 0.0141 | -0.0019 [-0.0023, -0.0015] |
| calib. MSE endgame | 6528 | 0.0089 | 0.0115 | -0.0027 [-0.0031, -0.0023] |
| calib. MSE near-equal | 18778 | 0.0054 | 0.0058 | -0.0003 [-0.0005, -0.0002] |
| calib. MSE abs(SF cp)>=400 | 603 | 0.0334 | 0.0520 | -0.0186 [-0.0203, -0.0167] |

(c) same-game pairwise ranking accuracy vs SF (|SF gap| >= 25 cp; higher is better)

| subset | pairs | rustfish | Clover | diff [95% CI] |
|---|---|---|---|---|
| pairs all | 6405 | 0.7219 | 0.6878 | +0.0340 [0.0233, 0.0438] |
| pairs both near-equal | 4674 | 0.6696 | 0.6302 | +0.0394 [0.0237, 0.0531] |

### Verdict (neutral source)

Without the T80 spoiler, the T80 conclusion holds, and the ranking result
gets stronger. Against game results our eval is still better calibrated than
Clover's (log-loss -0.0036 [-0.0041, -0.0031], about half the T80 gap of
-0.0079). The gain comes from decided and endgame positions; near-equal
positions are a tie. Against the SF reference, which is now 14x larger than
the T80 reference (20k test positions vs 1.4k), we win on every metric:
calibrated MSE -0.0016 [-0.0017, -0.0014], Spearman +0.058 [+0.052, +0.065]
(T80: +0.017, not significant), and same-game pairwise accuracy +0.034
[+0.023, +0.044] (T80: -0.003, a tie). On T80 the ordering was a tie; on
neutral games ours is better, including near-equal positions (Spearman
+0.068, pairs +0.039). The only reversal is a small one in Spearman on
decided positions (|SF cp| >= 400, -0.012). So our static eval is better
than Clover 9.1's on positions neither engine trained on. The -115 at 200k
nodes is a search gap, not an eval gap.

Stockfish 19's own static eval (shown only as a calibration ceiling) beats ours
against results: log-loss +0.0064 [0.0057, 0.0070] in its favour, mostly on
decided positions. Near-equal positions show a small gap (+0.0018). That puts
our eval between Clover 9.1 and SF 19 on this data, closer to Clover in
near-equal positions.

Script additions: `pgn` (PGN -> positions TSV, stdlib SAN replayer, engine
exclusion list), `sfeval` (SF static eval), `analyze --result-only`, and SF
label bands for sources with no stored score.
