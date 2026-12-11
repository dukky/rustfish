#!/usr/bin/env python3
"""Tests for scripts/ladder_delta.py: PGN extraction, pairing checks and the
paired CI on synthetic data with a known delta."""
import json
import os
import random
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO

import ladder_delta as ld
from fit_rating import expected

HERE = os.path.dirname(os.path.abspath(__file__))
CCRL = {"a1": 3600, "a2": 3700, "a3": 3750}


def game(rnd, white, black, result, opening="d4"):
    return (f'[Event "ladder"]\n[White "{white}"]\n[Black "{black}"]\n[Result "{result}"]\n'
            f'[Round "{rnd}"]\n\n1. {opening} {{book}} Nf6 {{book}} 2. c4 {{-0.10/20 1.0s}} e6 {result}\n\n')


def synth(r_old, r_new, rounds, seed, rho=0.0, draw=0.0):
    """Two seeded ladder runs. Each game has a latent opening factor u shared
    by both runs with weight rho, so paired scores correlate."""
    rng = random.Random(seed)
    old, new = [], []
    for anchor, ccrl in CCRL.items():
        for shard in range(2):
            for rnd in range(1, rounds + 1):
                for k, colour in ((1, "white"), (2, "black")):
                    u = rng.random()
                    row = {"shard": shard, "game": f"{rnd}.{k}", "anchor": anchor,
                           "opening": f"op{shard}-{rnd}", "colour": colour}
                    for r, out in ((r_old, old), (r_new, new)):
                        v = u if rng.random() < rho else rng.random()
                        p = expected(r, ccrl)
                        if v < p - draw / 2:
                            sc = 1.0
                        elif v < p + draw / 2:
                            sc = 0.5
                        else:
                            sc = 0.0
                        out.append(dict(row, score=sc, result="*"))
    return old, new


class Extract(unittest.TestCase):
    def test_rows_and_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "games-a1-1.pgn")
            with open(path, "w") as fh:
                fh.write(game(1, "a1", "rustduck", "0-1", "e4") + game(1, "rustduck", "a1", "1/2-1/2", "e4")
                         + game(2, "rustduck", "a1", "0-1"))
            rows = ld.extract([path])
        self.assertEqual([(r["game"], r["colour"], r["score"], r["opening"], r["shard"]) for r in rows],
                         [("1.2", "black", 1.0, "e4 Nf6", 1), ("1.1", "white", 0.5, "e4 Nf6", 1),
                          ("2.1", "white", 0.0, "d4 Nf6", 1)])

    def test_wrong_opponent_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "games-a1-0.pgn")
            with open(path, "w") as fh:
                fh.write(game(1, "a2", "rustduck", "0-1"))
            with self.assertRaises(SystemExit):
                ld.extract([path])


class Pairing(unittest.TestCase):
    def test_pairs_and_counts_unpaired(self):
        old, new = synth(3650, 3650, 3, seed=1)
        new = new[:-1]
        pairs, only_old, only_new = ld.pair(old, new)
        self.assertEqual((len(pairs), only_old, only_new), (len(old) - 1, 1, 0))

    def test_opening_mismatch_fails_loudly(self):
        old, new = synth(3650, 3650, 3, seed=1)
        new[5] = dict(new[5], opening="other")
        with self.assertRaises(SystemExit) as cm:
            ld.pair(old, new)
        self.assertIn("opening", str(cm.exception))

    def test_colour_and_anchor_mismatch_fail(self):
        for field, value in (("colour", "black"), ("anchor", "zz")):
            old, new = synth(3650, 3650, 2, seed=2)
            new[0] = dict(new[0], **{field: value})
            if field == "anchor":  # anchor is part of the key: no pairs differ, but the key is unpaired
                pairs, only_old, only_new = ld.pair(old, new)
                self.assertEqual((only_old, only_new), (1, 1))
                continue
            with self.assertRaises(SystemExit):
                ld.pair(old, new)

    def test_duplicate_key_fails(self):
        old, new = synth(3650, 3650, 2, seed=3)
        with self.assertRaises(SystemExit):
            ld.pair(old + old[:1], new)


class Delta(unittest.TestCase):
    def test_identical_runs_give_zero_delta(self):
        old, _ = synth(3650, 3650, 40, seed=4)
        res = ld.compare(old, old, CCRL, boot=300)
        self.assertEqual(res["delta"], 0.0)
        self.assertEqual(res["ci95"], [0.0, 0.0])
        self.assertEqual(res["correlation"], 1.0)

    def test_known_delta_is_recovered(self):
        old, new = synth(3650, 3690, 400, seed=5, rho=0.7, draw=0.3)
        res = ld.compare(old, new, CCRL, boot=400)
        lo, hi = res["ci95"]
        self.assertLess(lo, 40)
        self.assertGreater(hi, 40)
        self.assertLess(hi - lo, 40)
        self.assertGreater(res["correlation"], 0.3)
        # Pairing helps when the results correlate.
        self.assertLess(res["sd_paired"], res["sd_unpaired"])
        self.assertGreater(res["variance_reduction"], 0.2)
        self.assertAlmostEqual(res["new"]["rating"] - res["old"]["rating"], res["delta"], delta=0.2)

    def test_ci_coverage(self):
        """The 95% CI covers the true delta in most of 20 synthetic ladders."""
        cover = 0
        for s in range(20):
            old, new = synth(3640, 3660, 60, seed=100 + s, rho=0.5, draw=0.3)
            lo, hi = ld.compare(old, new, CCRL, boot=200, seed=s)["ci95"]
            cover += lo <= 20 <= hi
        self.assertGreaterEqual(cover, 16)

    def test_cli_roundtrip(self):
        old, new = synth(3650, 3670, 20, seed=6, rho=0.5)
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for name, rows in (("old", old), ("new", new)):
                paths.append(os.path.join(tmp, f"{name}.jsonl"))
                with open(paths[-1], "w") as fh:
                    fh.write("".join(json.dumps(r) + "\n" for r in rows))
            out = os.path.join(tmp, "delta.json")
            anchors = os.path.join(tmp, "anchors.json")
            with open(anchors, "w") as fh:
                json.dump({"anchors": [{"name": n, "ccrl": c} for n, c in CCRL.items()]}, fh)
            import sys
            argv = sys.argv
            sys.argv = ["ladder_delta.py", "compare", *paths, "--anchors", anchors, "--boot", "100",
                        "--json", out]
            try:
                with redirect_stdout(StringIO()) as buf:
                    ld.main()
            finally:
                sys.argv = argv
            self.assertIn("delta new - old", buf.getvalue())
            with open(out) as fh:
                self.assertIn("ci95", json.load(fh))


class DefaultAnchors(unittest.TestCase):
    def test_window_around_current(self):
        names = ld.delta_anchors(os.path.join(HERE, "anchors-elite.json"))
        with open(os.path.join(HERE, "anchors-elite.json")) as fh:
            ccrl = {a["name"]: a["ccrl"] for a in json.load(fh)["anchors"]}
        self.assertTrue(names)
        self.assertTrue(all(abs(ccrl[n] - ld.CURRENT_CCRL) <= ld.WINDOW for n in names))


if __name__ == "__main__":
    unittest.main()
