"""
Tests for material_head_fit.py, which fits the material head alone on fixed inputs.

Run with plain Python (no pytest needed):

    python tests/test_material_head_fit.py

A small labels database made by the labeller on a small position cache, in a temporary folder, on the CPU.
They check that the answers a head is fitted to are the model's own (labyrinth_jepa_encoder.material_counts
on the board's one-hot form, the same as on the graphs); that the answer which looks at no position is the
commonest count of every cell; that the head fits every input and is scored on held-out positions (database
positions held out, and validation positions searched on the spot when the compiled search is built); that a
head can learn a small set of positions by heart, so the fitting itself works; and that the table shows every
score.
"""
import os
import sys
import tempfile
import traceback
from typing import Callable, List

import torch

import repo_root  # noqa: F401  (first: it puts the repo's root folder, where the code under test is, on sys.path)
import labyrinth_data as ld
import labyrinth_jepa_encoder as lje
import material_head_fit as mhf
import piece_reach as pr
import probe_heads as ph
import threat_head_fit as thf
from test_threat_head_fit import labelled, quiet


# ##### ##### ##### ##### #####
#   Tests


def test_the_answers_are_the_models_own_and_the_blind_guess_is_each_cells_commonest_count():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        _, db = labelled(tmp, plies=2)
        fens, labels = thf.stored_positions(db, 2, 40)
        onehot = ph.encode_inputs({}, fens, "cpu")[ph.ONEHOT]
        kinds = mhf.kinds_of(onehot)
        none = torch.zeros(64, dtype=torch.bool)
        graphs = ld.pack_views([ld.build_views(f, none)[0] for f in fens])
        assert torch.equal(kinds, lje.piece_kinds(graphs)), "the board's one-hot form names the same pieces as the graphs"
        counts = mhf.answers(labels, kinds, 3, False, "cpu")
        assert counts.shape == (40, 3, 64, 12)
        assert torch.equal(counts, lje.material_counts(ld.ThreatBatch.pack(labels), lje.piece_kinds(graphs), 3))
        assert torch.equal(mhf.answers(labels, kinds, 2, True, "cpu"),
                           lje.material_counts(ld.ThreatBatch.pack(labels), kinds, 2, exact=True))

        guess = mhf.commonest(labels, kinds, 3, False, "cpu", chunk=16)
        assert guess.shape == (3, 64, 12) and torch.equal(guess, counts.long().mode(0).values.float())
        scores = mhf.score(lambda rows: guess.expand(len(rows), -1, -1, -1), labels, kinds, 3, False, "cpu", chunk=16)
        assert abs(scores["wrong_2"] - float((counts[:, 1] != guess[1]).sum((1, 2)).float().mean())) < 1e-3
        assert abs(scores["error_3"] - float((counts[:, 2] - guess[2]).abs().mean())) < 1e-6
        perfect = mhf.score(lambda rows: counts[rows.start:rows.stop], labels, kinds, 3, False, "cpu", chunk=16)
        assert perfect["loss"] == 0 and perfect["wrong"] == 0 and perfect["squares_3"] == 1.0


def test_the_head_fits_every_input_and_is_scored_on_held_out_positions():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        cache, db = labelled(tmp, plies=2)
        torch.manual_seed(0)
        tiny = lje.JEPAConfig(token_variant="squares", gat_dim=16, gat_heads=2, gat_layers=2, d_model=16,
                              transformer_layers=0, readout="mean", z_dim=16, zmaterial_hidden=24, zmaterial_dim=8)
        encoders = {"untrained": lje.LabyrinthEncoder(tiny).eval()}
        messages = []
        results = mhf.run(encoders, db, "", 3, positions=120, test_positions=20, steps=3, device="cpu", config=tiny,
                          log=messages.append)
        assert list(results) == [mhf.NO_INPUT, ph.ONEHOT, ph.RAW, "untrained"]
        assert any("108 positions to fit on" in m and "the last tenth" in m for m in messages)
        assert sum("counts wrong a position" in m for m in messages) == 4, "a line for each input"
        for source, scores in results.items():
            assert {"loss", "error", "wrong", "squares", "error_1", "wrong_2", "squares_3", "labelled"} <= set(scores), source
            assert scores["labelled"] == 1.0 and 0 <= scores["squares_1"] <= 1 and 0 <= scores["wrong_3"] <= 768
            assert ("params" in scores) == (source != mhf.NO_INPUT)
        h, d, name = 24, 8, lje.ZMaterialHead.NAME_DIM
        rest = 2 * h + (h * 12 * d + 12 * d) + (3 * name * h + h) + 2 * h + (h * (d + 12) + d + 12) + (8 + 8 + 3) * name
        assert results[ph.ONEHOT]["params"] == (64 * lje.SQUARE_CLASSES * h + h) + rest, "sized by its input"
        assert results["untrained"]["params"] == (16 * h + h) + rest
        table = mhf.table(results, 3)
        assert table.count("\n") == 1 + 4 and "| no input |" in table and "| one-hot board |" in table
        assert "within 3: off by" in table and "within 4" not in table
        lines = []
        several = mhf.run({}, db, "", 2, positions=60, test_positions=10, steps=2, device="cpu", config=tiny, seeds=3, log=lines.append)
        for source in (ph.ONEHOT, ph.RAW):
            losses = several[source]["loss_by_seed"]
            assert len(losses) == 3 and len(set(losses)) == 3 and several[source]["loss"] == min(losses), "the best start counts"
        assert sum("the best of 3 starts" in m for m in lines) == 2 and len(results[ph.ONEHOT]["loss_by_seed"]) == 1
        exact = mhf.run({}, db, "", 2, positions=60, test_positions=10, steps=2, device="cpu", exact=True, config=tiny, log=quiet)
        assert list(exact) == [mhf.NO_INPUT, ph.ONEHOT, ph.RAW] and "wrong_2" in exact[ph.RAW] and "wrong_3" not in exact[ph.RAW]
        if pr.USING_C:              # with the search at hand, scored on validation positions instead
            mhf.run({}, db, cache, 3, positions=60, test_positions=10, steps=2, device="cpu", config=tiny, log=messages.append)
            assert any("validation positions" in m and "60 positions to fit on" in m for m in messages)
        try:
            mhf.run({}, db, "", 4, positions=10, test_positions=2, steps=1, device="cpu", log=quiet)
            raise AssertionError("no labels three plies deep: it should say so")
        except ValueError:
            pass


def test_a_head_can_learn_a_few_positions_by_heart():
    """Fitted and scored on the same 24 positions, a head gets them right: the fitting and the scoring agree."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        _, db = labelled(tmp)
        fens, labels = thf.stored_positions(db, 1, 24)
        inputs = ph.encode_inputs({}, fens, "cpu")[ph.ONEHOT]
        kinds = mhf.kinds_of(inputs)
        guess = mhf.commonest(labels, kinds, 2, False, "cpu")
        blind = mhf.score(lambda rows: guess.expand(len(rows), -1, -1, -1), labels, kinds, 2, False, "cpu")
        small = lje.JEPAConfig(zmaterial_hidden=256, zmaterial_dim=64)
        scores = mhf.fit(inputs, kinds, labels, inputs, kinds, labels, 2, "cpu", steps=400, batch_size=24, lr=3e-3,
                         weight_decay=0.0, config=small)
        assert scores["wrong_1"] < 0.2 * blind["wrong_1"] and scores["wrong_2"] < 0.2 * blind["wrong_2"], (scores, blind)
        # (the loss, not "error": a fitted head is a little off on every count, the blind guess a whole piece off on few)
        assert scores["squares_1"] > 0.95 and scores["loss"] < 0.2 * blind["loss"], (scores, blind)


# ##### ##### ##### ##### #####
#   Runner

def main() -> int:
    tests: List[Callable[[], None]] = [
        obj for name, obj in sorted(globals().items()) if name.startswith("test_") and callable(obj)
    ]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"  PASS  {test.__name__}")
        except Exception:
            failed += 1
            print(f"  FAIL  {test.__name__}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
