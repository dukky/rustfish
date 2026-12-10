# Ladder games analysis (2026-12-10)

Where rustfish loses points against strong peers, read from its own CCRL-ladder
games. The aim is a ranked list of testable hypotheses, not verdicts. Other
engines appear only as opponents, and their printed evals are used as a second
opinion on positions. No other engine's code or constants were read.

## Data

| run | date | commit | games | rating |
|---|---|---|---|---|
| 47279664336 (q-ladder-1204-0613) | 4 Dec | 04861b6 | 440 | 3648 |
| 47522812236 | 5 Dec | 1de3037 | 440 | 3671 |
| 47637868714 | 6 Dec | 18c3fc5 | 440 | 3666 |
| 47839701497 (q-ladder-1207-1415) | 7 Dec | cb856fa | 440 | 3669 |
| 47890534325 peer match vs Clover 9.1 | 7 Dec | 792b77f | 792 | -107 vs Clover |

- **Ladder:** fastchess, 120+1, `8moves_v3.pgn` (8-move book, random order,
  each opening played with both colours), Hash 64, 1 thread, 11 anchors rated
  CCRL 3487-3773, 160 games per anchor in total. Adjudication: a draw after
  move 40 once both evals stay within 0.10 for 8 moves, and a resignation once
  an eval stays beyond 6.00 for 3 moves. 0 time losses.
- **Clover:** 10+0.1, a FEN book that starts at move 8 and gives one side a
  clearly better position (UHO-style). It is a secondary source: a different
  time control, and the book decides many games.
- The two 7 Dec `ladder-delta` runs had only 8 games each and were skipped.
- **PGN comments** (fastchess): `{+0.63/22 3.434s}` is the mover's own score
  (in pawns, from the mover's point of view), its depth and its think time.
  `M` marks a mate score, `{book}` a book move. The scripts rebuild clocks as
  start + increment - think time, and replay every game with a stdlib SAN
  board to get material and FENs. Each of our evals is paired with the
  opponent's eval on the next ply, negated (our point of view), so the
  opponent acts as a second judge of each position.
- **Opponent groups:** low = koivisto-6.0, reckless-0.7.0, carp-3.0.1,
  berserk-8 (3487-3553). mid = altair-7.0.0, koivisto-8.0, koivisto-9.0
  (3579-3631). top4 = rubichess, halogen-16, obsidian-16.0, plentychess-8.0.0
  (3692-3773).
- **Scripts:** they were scratch files and are not in the repo. They can be
  rebuilt from this description: parse, replay SAN, pair evals, group.

## 1. Score by colour and opponent (ladder, 1760 games)

| split | N | W | D | L | score |
|---|---|---|---|---|---|
| all | 1760 | 391 | 1196 | 173 | 56.2% |
| as White | 880 | 249 | 575 | 56 | 61.0% |
| as Black | 880 | 142 | 621 | 117 | 51.4% |
| Clover 10+0.1, all | 792 | 96 | 363 | 333 | 35.0% |
| Clover as White / as Black | 396 / 396 | 50 / 46 | 208 / 155 | 138 / 195 | 38.9% / 31.2% |

| opponent | CCRL | score | as W | as B | losses W / B | perf |
|---|---|---|---|---|---|---|
| koivisto-6.0 | 3487 | 77.2% | 85.0% | 69.4% | 0 / 0 | 3699 |
| reckless-0.7.0 | 3491 | 73.1% | 76.9% | 69.4% | 1 / 0 | 3665 |
| carp-3.0.1 | 3525 | 69.1% | 75.0% | 63.1% | 0 / 4 | 3665 |
| berserk-8 | 3553 | 66.9% | 71.2% | 62.5% | 1 / 1 | 3675 |
| altair-7.0.0 | 3579 | 66.2% | 73.8% | 58.8% | 1 / 0 | 3696 |
| koivisto-8.0 | 3590 | 57.5% | 63.1% | 51.9% | 1 / 7 | 3643 |
| koivisto-9.0 | 3631 | 53.4% | 53.1% | 53.8% | 4 / 4 | 3655 |
| rubichess-20240817 | 3692 | 45.6% | 48.8% | 42.5% | 4 / 12 | 3662 |
| halogen-16 | 3721 | 40.6% | 43.1% | 38.1% | 11 / 19 | 3655 |
| obsidian-16.0 | 3747 | 35.3% | 41.9% | 28.7% | 15 / 34 | 3642 |
| plentychess-8.0.0 | 3773 | 33.1% | 38.8% | 27.5% | 18 / 36 | 3651 |

**Black leak? Not identifiable here, and nothing beyond the book's bias.**
Every opening is played with both colours against the same opponent. In that
design, "rustfish is worse as Black" cannot be told apart from "the opponent is
better as White" or from the book's White bias. The White-minus-Black split is
identical for both players by construction. What the data does show:

- The book favours White. Both engines' first out-of-book evals average +0.25
  (ours) and +0.23 (opponents), from White's point of view.
- The White advantage, (Elo(score as W) - Elo(score as B)) / 2, varies by
  opponent from -2 to 80 Elo, with a mean of about 39. It shows no trend with
  opponent strength.
- Of the 173 losses, 117 were as Black. Of the 69 losses already lost at book
  exit (section 3), 56 were as Black, and 60 of those 69 started from a
  position both engines rated -0.4 or worse for us.

Checking for a real colour asymmetry needs a control: a self-play colour test
on the same book. The Lichess games, which are unpaired, remain the only
evidence for a Black leak.

## 2. Time

Average think time (s), average clock before the move (s) and average depth,
by move number. Ladder, 120+1, non-book moves only.

| moves | our t | opp t | our clock | opp clock | our depth | opp depth |
|---|---|---|---|---|---|---|
| 9-10 | 5.41 | 5.98 | 117.9 | 117.1 | 22.2 | 23.5 |
| 11-20 | 4.80 | 4.71 | 92.8 | 92.4 | 22.7 | 23.9 |
| 21-30 | 3.40 | 3.57 | 61.7 | 60.8 | 23.0 | 24.5 |
| 31-40 | 2.51 | 2.68 | 42.2 | 39.7 | 24.0 | 25.3 |
| 41-50 | 1.95 | 2.05 | 30.1 | 26.4 | 25.7 | 26.1 |
| 51-60 | 1.58 | 1.62 | 22.6 | 18.8 | 27.4 | 26.9 |
| 61-80 | 1.31 | 1.32 | 16.4 | 13.6 | 29.2 | 27.7 |
| 81+ | 1.06 | 1.07 | 10.2 | 10.0 | 31.8 | 29.8 |

- **No time losses, and no time-trouble leak.** In games of 60 or more moves,
  we finish with 14.6 s on the clock against the opponents' 10.7 s. We drop
  under 10 s on 3-14% of our moves; opponents do on 0-46% (Halogen 46%).
  Games where we dipped under 5 s scored 0.478, against 0.562 overall, but
  those are long, hard games, so the gap is confounded.
- **We use slightly less time.** Our total think per game is 145-170 s, the
  opponents' 147-178 s, about 3-5% more. Against the top4, opponents spend
  0.2-0.6 s more per move from move 17 to 24.
- **First move out of book:** opponents think 6.81 s (top4: 7.77 s), we think
  5.21 s. From move 10 on, the two sides are level.
- **Increment:** used. From move 60 on, think time per move is 1.2-1.4 s
  against the 1 s increment.

## 3. Where games are lost

**Phase bleed** is the change in eval between checkpoints, measured from our
point of view and clipped to ±3. The opponent's eval is the judge; ours is in
brackets. Each 9-13, 13-17, 17-21 and 21-25 interval covers about 4 own moves.

| group | 9-13 | 13-17 | 17-21 | 21-25 | 25-30 | 30-40 | 40-50 | 50-60 |
|---|---|---|---|---|---|---|---|---|
| low | +0.014 [+0.099] | +0.053 [+0.128] | +0.104 [+0.133] | +0.127 [+0.156] | +0.169 | +0.354 | +0.246 | +0.217 |
| mid | -0.055 [+0.042] | +0.017 [+0.068] | +0.045 [+0.064] | +0.058 [+0.080] | +0.073 | +0.112 | +0.104 | +0.146 |
| top4 | -0.049 [-0.003] | -0.065 [-0.031] | -0.058 [-0.058] | -0.072 [-0.093] | -0.104 | -0.182 | -0.126 | -0.086 |
| Clover (10+0.1) | -0.116 [-0.035] | -0.132 [-0.094] | -0.150 [-0.133] | -0.138 [-0.137] | -0.167 | -0.215 | -0.023 | +0.086 |

- **The top4 take a steady 0.015 pawns per own move from book exit to move
  40, and less after.** Clover takes 0.035 per move up to move 40 and nothing
  after. The late intervals are survivor-biased, because lost games leave the
  sample.
- **Moves 9-13 are the one interval where the two judges disagree** by 0.05 to
  0.10, in every group. The opponent says we lost ground; our own eval says we
  did not. From move 17 on, the judges agree within 0.03.

**Losses (173).** The decisive point is our first own move after which the
opponent's eval stays at or below -1.0 for us:

- **By phase:** middlegame 137, endgame 24, opening (move 15 or earlier) 12.
  Median move 30.
- **Our eval at that point:**
  - Agreed (below -0.8): 107.
  - Partial (-0.3 to -0.8): 49.
  - Misevaluation (-0.3 or better): only 17.
- **We notice quickly:** our own eval reaches -1.0 a median of 1 move later
  (mean 1.3).
- **Clock is not the cause:** a mean of 50 s left at the decisive point, under
  10 s in only 1% of cases.
- **Where it starts drifting:** the first point where the opponent's eval goes
  to -0.5 and stays at or below -0.3. Quartiles are moves 9, 17 and 30. In 69
  losses this point came by move 13, and 60 of those were already -0.4 or
  worse at book exit by both engines' evals. The book decided those games.
- **Position type:** 86% of these drift-start positions have 12 or more
  pawns, against a 76% baseline at the same move numbers. Queens are off in
  9% against 20%, and the position is an endgame in 4% against 13%. Losses
  start in queen-on middlegames with most pawns still on the board.
- **Blind spots are rare** (strict test: we said +0.2 or better while the
  opponent said -1.0 or worse on two moves in a row). Only 2 of 173 losses had
  one. Both were rechecked with the 7 Dec release binary, 1 thread, 8 s:
  - `r5rk/1ppq1pNn/3p1P1Q/2bP3P/p1P1PRb1/P1N3K1/6B1/1R6 b` (vs koivisto-8.0):
    in the game we played Be3 at depth 21, +1.40. At depth 24 the search
    switches to Bd4 at -1.09.
  - `4Bk2/pp4pp/8/4q3/3QP3/2n5/PP2KP2/8 w` (vs berserk-8): in the game we
    played bxc3 at depth 20, +0.56. At depth 20+ the search prefers Qxc3, and
    0.00 at depth 28.

  Both are horizon problems that deeper search fixes, not eval holes.

**Conversion and defence.** Judged by the mean of both evals, held for 3
consecutive own moves:

| group | win rate when +1.0 | hold rate when -1.0 | win rate when +1.5 | hold rate when -1.5 |
|---|---|---|---|---|
| low | 0.88 (n319) | 0.84 (n43) | 0.96 (n293) | 0.65 (n20) |
| mid | 0.74 (n141) | 0.67 (n51) | 0.94 (n111) | 0.37 (n27) |
| top4 | 0.22 (n18) | 0.12 (n169) | 0.57 (n7) | 0.03 (n154) |
| Clover 10+0.1 | 0.29 (n327) | 0.20 (n416) | 0.65 (n147) | 0.09 (n366) |

- **In the ladder, +2.0 held for 5 own moves converted 388 of 395 times (98%).**
  The 7 failures are long endgames (200-460 plies).
- **Defence:** -2.0 held for 5 own moves was saved 12 of 176 times.
- Win and hold rates move together with the strength gap in every group, and
  the endgame and middlegame splits do not differ. Nothing points to a
  conversion-specific or endgame-specific weakness.

## 4. Draws

| termination | n | our last eval | opp last eval (our POV) |
|---|---|---|---|
| adjudication | 505 | +0.01 | -0.01 |
| 3-fold repetition | 543 | 0.00 | median 0.00 |
| insufficient material | 117 | 0.00 | (TB outliers) |
| fifty-move rule | 21 | 0.00 | -0.01 |
| stalemate | 10 | 0.00 | +0.06 |

- **We do not repeat when better:** only 2 of 542 repetitions had our eval at
  +0.5 or more four moves earlier (10 by the opponent's eval). We do not
  avoid draws when worse either: 3 repetitions had our eval at -0.5 or lower.
- **Early repetitions:** 31% of repetitions end by move 40 (median move 49).
  That is 7.2% of all games against the low group, 8.8% against mid and 12.7%
  against top4. In every early repetition our eval three moves before was
  0.00: a forced or agreed line, not one we steered into from an advantage.
- **Possible missed wins:** in 69 draws the opponent rated us +1.0 or better
  for 3 moves, and the game was drawn. In 118 draws the opponent rated us -1.0
  or worse and we held. Net saves exceed net misses.

## 5. Opening families (ladder, score residual against the same-opponent, same-colour mean)

| family | n | residual | se |
|---|---|---|---|
| e4 misc / Caro-Kann / Pirc | 242 | -0.019 | 0.014 |
| flank / English / Reti | 352 | -0.015 | 0.013 |
| Sicilian | 264 | +0.001 | 0.014 |
| d4 misc / Dutch / Benoni | 198 | +0.006 | 0.016 |
| QG / QGD / Slav | 198 | +0.006 | 0.016 |
| King's Indian | 66 | +0.006 | 0.023 |
| open games 1.e4 e5 | 132 | +0.006 | 0.019 |
| Catalan / Nimzo / QID | 176 | +0.009 | 0.016 |
| French | 88 | +0.023 | 0.030 |
| Ruy Lopez | 44 | +0.052 | 0.032 |

- **Opening families:** no family is more than 1.6 se from zero, so there is
  no gross opening-type weakness.
- **Structure at move 20, ladder:** the number of locked pawn pairs (0 / 1-2 /
  3+), opposite-side kings, pawn count and queens on/off all have residuals
  within ±0.03 of zero. None is significant.
- **Structure at move 20, Clover:** locked pawns 1+ score -0.03, against +0.04
  with no locked pawns (about 2.7 se apart). Queens off score +0.07 (2.5 se).
  These are endogenous: they partly reflect our own move-9-to-20 choices.

## 6. Eval scale (context for the numbers above)

Our eval and the opponent's eval for the same position, both from our point of
view, positions from move 16 on:

- **Positive side:** when the opponent says +0.5 to +3.0, our eval is about
  1.45-1.6 times theirs.
- **Negative side:** when the opponent says -0.5 to -3.0, ours is about 0.85
  times theirs.
- **Near zero:** we sit about +0.13 above them. The near-zero gap is +0.06 to
  +0.08 against the top4 and +0.19 to +0.23 against the low group.
- **Calibration at move 30:** when our eval is +0.25 to +0.75 we score 63%;
  when the opponent's eval is in that range we score 71%.
- **Reading:** our numbers run optimistic and wide. That matters only through
  margins tuned on our own scale and the fixed adjudication thresholds. It is
  not in itself a loss source.
- **Imbalances:** the gap is largest in Q-vs-pieces positions (+0.40; +0.45
  when the opponent holds the queen) and when we are up the exchange (+0.29).
  The base gap is +0.19. These games still score normally (0.64 when the
  opponent has the queen), so this is noted, not ranked.

## Ranked hypotheses

1. **Moderate-to-deep middlegame search in queen-on, pawn-rich positions is
   where the Elo goes.**
   - *Evidence (strong for location, weak for mechanism):*
     - The top4 take a steady 0.015 pawns per own move from move 9 to 40;
       Clover takes 0.035 per move. Endgames are near neutral.
     - 137 of 173 losses were decided in the middlegame; 86% of drift starts
       had 12 or more pawns (76% baseline), and queens were off in only 9%
       (20% baseline).
     - Losses are gradual, not blunders: 107 of 173 were "both agreed" at the
       decisive point, we noticed within a median of 1 move, and there were 2
       strict blind spots, both fixed by 3 more plies.
   - *What it implies:* this matches the plan's "search per node" gap (-115 vs
     Clover at 200k nodes). It argues against spending on endgame, TB,
     conversion or draw handling.
   - *Cheap test:* build a fixed-node suite of the ~170 drift-start positions
     (moves 13-40) from these 1760 games. Our own game evals plus the stronger
     side's continuation give a "move the stronger opponent chose" label.
     Track, per search change, the node count needed to reach the opponent's
     eval sign or move. It is a diagnostic to steer pruning and LMR work in
     closed, quiet middlegames, not an acceptance gate.
   - *Expected size:* this is the whole gap (tens of Elo), reached only through
     many search changes.

2. **The first 3-5 moves after book are our weakest relative stretch, and we
   misjudge them.**
   - *Evidence (moderate):*
     - Moves 9-13 are the only interval where the opponent's eval and ours
       disagree systematically, by 0.05 to 0.10 pawns, in all four groups.
       Even against the low group we gain only +0.014 there, against +0.05 to
       +0.17 per later interval.
     - Opponents spend 30-50% more on the first move out of book (6.8 s, top4
       7.8 s, against our 5.2 s).
   - *Tests:*
     - (a) Time management: give the first search after `ucinewgame` (the
       first out-of-book move in all testing) a 1.5-2x budget. Run an STC
       SPRT, then LTC. Cheap, about 1 CI slot. Expected +1 to +3 Elo.
     - (b) Net: compare validation loss on ply 16-30 positions against all
       plies in `val-current.bin`, with no training. If early-middlegame loss
       is clearly worse, weight or oversample those plies in the next run.
       Expected unknown; the GPU cost only comes later.

3. **Total time use is about 3-5% below the opponents'.**
   - *Evidence (moderate, small effect):* totals 145-170 s against 147-178 s
     per game. We end long games with 14.6 s against 10.7 s. Opponents spend
     0.2-0.6 s more per move at moves 17-24 against the top4. There have been
     no time losses with this margin.
   - *Test:* scale the base allocation +7%, and/or lower the reserve kept for
     late game. Use an LTC SPRT, because STC exaggerates TM changes.
   - *Expected size:* +1 to +3 Elo.

4. **Sharp or unbalanced openings amplify the deficit against the strongest
   engines.**
   - *Evidence (weak, about 2 se, top4 only):*
     - Against the top4, pairs whose book exit is 0.35 or more off balance
       score 0.345, against 0.416 for balanced pairs (about -50 Elo). There
       were 132 unbalanced pairs.
     - The effect is absent against mid (0.586 vs 0.595) and low (0.723 vs
       0.711).
     - In the UHO-style Clover match we hold the worse side 12% of the time;
       Clover holds it 42%.
     - It can also be just the draw-rate effect of unbalanced books.
   - *Test:* two peer matches vs Clover 9.1 at the same TC, one with
     `8moves_v3` and one with the UHO book (already played), compared in
     normalized Elo. That needs about 800 more games of CI; queue it only when
     a lane is free.
   - *Expected size:* diagnostic only.

5. **The Black leak is not confirmed. Treat it as the book's White bias until a
   control says otherwise.**
   - *Evidence:*
     - Both engines' book-exit evals average +0.23 to +0.25 for White.
     - The White advantage, 18-80 Elo by opponent, shows no trend with
       opponent strength.
     - 117 of 173 losses were as Black; 56 of 69 "lost from book" games were
       as Black, from positions already at -0.4 or worse.
   - *Test:* if the Lichess Black leak still matters, measure the book's
     White bias in self-play (main vs main, same book and TC). Then compare
     the ladder's per-colour Elo with it: any excess is a colour effect.
     This costs no extra games if recent SPRT game logs contain both engines'
     per-colour results.
   - *Expected size:* probably 0.

**Not supported (checked and dropped):**
- Time losses or time-trouble collapses.
- Failed conversions (98% at +2.0).
- Accepting repetitions when better (2 of 542).
- Avoiding draws when worse.
- Endgame weakness: neutral or positive bleed after move 40, normal hold rates.
- Any opening family (all within 1.6 se).
- Closed or locked structures in the ladder (within ±0.03; only the Clover
  match shows about 2.7 se, endogenous).
- Contempt against weaker anchors: 7% early repetitions, all at 0.00.
  Self-play SPRT could not measure it anyway, and it would cost against
  stronger opponents.
