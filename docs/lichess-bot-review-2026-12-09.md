# Lichess bot review — 9 December 2026

Status: operational review of the deployed bot, not an engine-strength result.

## Method

Pulled the **200 most recent public games** for `rustduck` from the Lichess API
(4 Dec 2026 05:15 – 9 Dec 2026 16:23 UTC). All 200 were `source=friend`.
The deployment under test was `rustfish-bot` at `86113db`, older than current
`main`, with Hash 256, one thread and Move Overhead 400.

The normal ladder and peer matches use fixed openings and controlled clocks.
This review does not: it includes the bot's own book, challenge pool and clock
behaviour, so it answers a different question from either.

## Headline

- Score: **44.2%** — 37 wins, 101 draws, 60 losses, 2 games without a result.
- Draw rate: **50.5%**; average game length **136 moves**.
- Opponent average rating: **~2832** (blitz/bullet pool).
- Bot ratings at the time: bullet 2783, blitz 2785 (Lichess, not CCRL).

## Colour split

| Colour | Games | Score |
|---|---:|---:|
| White | 101 | **54.5%** |
| Black | 99 | **33.7%** |

Opposition strength was essentially identical (2835 white / 2829 black), so
the split is not a pairing artefact. It is the main finding.

## Opening breakdown

Lichess opening labels, grouped by the bot's colour. Small samples are noisy;
the large Black rows are the actionable ones.

### Black

| Opening | Games | Score |
|---|---:|---:|
| French Classical, Steinitz | 29 | **21%** |
| French Advance | 10 | 45% |
| Dutch Hopton Attack | 8 | **12%** |
| English Symmetrical | 7 | 79% |
| French Exchange | 7 | 43% |
| Dutch | 7 | **7%** |
| French Classical, Burn | 6 | 42% |
| Dutch Fianchetto Attack | 4 | 25% |

### White

| Opening | Games | Score |
|---|---:|---:|
| Colle System | 37 | 49% |
| English Anglo-Indian, King's Knight | 12 | 45% |
| Zukertort | 9 | 61% |
| Slav Quiet | 5 | 20% |
| English Symmetrical, Three Knights | 4 | 75% |
| English Symmetrical, Four Knights | 4 | 62% |

## Timeouts

**8 of 200 games (4%) ended on time:** six losses and two wins. Most were
Black and several were French lines. This is a bot time-management issue that
the 120+1 ladder and fixed-node peer matches do not expose.

## Actions

1. **Fix the Black book first.** Drop or replace the French Steinitz and Dutch
   Hopton lines; run a small Black-repertoire bot match before changing the
   engine.
2. **Review time management / Move Overhead** after the book, using the timeout
   games as the evidence set.
3. **Update the bot** from `86113db` to current approved `main` only after those
   fixes.
4. **Do not change engine search on this evidence.** This is a product-quality
   signal, not a CCRL data point.
