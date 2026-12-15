"""
How much of the material head's answers can be read from the board itself, and from a frozen z?

    python material_head_fit.py [name=run_folder:snapshot_step ...] [--plies 4] [--exact] [--positions 60000]
        [--steps 4000] [--seeds 4] [--db minotaur_reach.db] [--cache labyrinth_data_cache] [--out fit.json]

labyrinth_jepa_encoder.ZMaterialHead is fitted alone, on inputs that stay fixed, to its answers (for every
square and k = 1, ..., plies: how many pieces of each of the twelve kinds could legally move to the square
within k plies; labyrinth_jepa_encoder.material_counts reads them off the legal-threat labels), and scored on
positions it was not fitted on. The inputs:

    no input        not a head: for every square, kind and k, the commonest count among the positions fitted
                    on, whatever the position. What a head scores beyond this, it reads from its input.
    one-hot board   for each of the 64 squares, which of 14 things stands on it: a plain copy of the position.
                    What a head scores on it, the head works out by itself.
    raw board       the 64 squares' node features as the encoder is given them
    name=run:step   the z of a trained encoder (that snapshot's target encoder; --online: its online encoder):
                    how much of the answers z makes readable for this head. On the z of a run that never had
                    the head, this is what the run's other losses put there by themselves.

The head reads its input the way it reads z in training (layer-normalized, nothing else), at JEPAConfig's
sizes (zmaterial_hidden, zmaterial_dim).

--seeds: every input is fitted from this many starts and the best of them (lowest loss) is the input's score;
"loss_by_seed" keeps them all. One start is not enough: in a short fit about every other start gets stuck in a
solution that uses few of the vectors' dimensions, with half as many counts wrong again (on one z 35.8, 20.6,
36.4 and 20.4 wrong within 1 ply from four starts; on the one-hot board 31.3, 44.6, 24.5 and 47.3).

Positions are threat_head_fit.py's: fitted on labelled positions of the training split, taken from the labels
database in the order reach_labeler.py wrote them; scored on positions of the validation split, their labels
searched on the spot (that needs the compiled search, build_fast_reach.py; without it, or with --cache "", the
last tenth of the database's positions is held out instead). The labels must be plies - 1 deep.

Scores, for each k and on the held-out positions: "error", how far off a count is on average, in pieces;
"wrong", the counts whose rounded answer is not the truth, per position (of 64 squares x 12 kinds = 768);
"squares", the share of squares with all twelve counts right. ("error" is the one score on which the answer
that looks at nothing is hard to beat early on: it is a whole piece off on few counts and exactly right on the
rest, where a head that has just begun to learn is a little off on every count.)
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
from typing import Callable, Dict, Optional, Sequence, Tuple

import torch

import labyrinth_data as ld
import labyrinth_jepa_encoder as lje
import piece_reach as pr
import probe_heads as ph
import probe_labyrinth as pl
import threat_head_fit as thf

Log = Callable[[str], None]
NO_INPUT = "no input"
MOST = 32                           # no count is above this (a side has 16 pieces)


def kinds_of(onehot: torch.Tensor) -> torch.Tensor:
    """probe_heads' one-hot boards [N, 64 * 14] -> [N, 64, 12] float: which kind of piece stands where
    (labyrinth_jepa_encoder.piece_kinds, from the board's one-hot form)."""
    return onehot.view(onehot.size(0), 64, lje.SQUARE_CLASSES)[:, :, 1:1 + lje.MATERIAL_KINDS].float()


def answers(labels: Sequence[ld.PositionThreats], kinds: torch.Tensor, plies: int, exact: bool, device) -> torch.Tensor:
    """material_counts for these positions, on the device: [len(labels), plies, 64, 12]."""
    return lje.material_counts(ld.ThreatBatch.pack(list(labels)).to(device), kinds.to(device), plies, exact)


def commonest(labels: Sequence[ld.PositionThreats], kinds: torch.Tensor, plies: int, exact: bool, device,
              chunk: int = 2048) -> torch.Tensor:
    """[plies, 64, 12] the commonest count of every cell among these positions (float, whole numbers)."""
    seen = torch.zeros(plies, 64, lje.MATERIAL_KINDS, MOST + 1, device=device)
    for lo in range(0, len(labels), chunk):
        counts = answers(labels[lo:lo + chunk], kinds[lo:lo + chunk], plies, exact, device)
        for value in range(int(counts.max()) + 1):
            seen[..., value] += (counts == value).sum(0)
    return seen.argmax(-1).float()


def score(predict: Callable[[range], torch.Tensor], labels: Sequence[ld.PositionThreats], kinds: torch.Tensor,
          plies: int, exact: bool, device, chunk: int = 512) -> Dict[str, float]:
    """material_scores' loss and scores of predict(rows) -> [len(rows), plies, 64, 12], averaged over the positions."""
    sums: Dict[str, float] = {}
    with torch.no_grad():
        for lo in range(0, len(labels), chunk):
            rows = range(lo, min(lo + chunk, len(labels)))
            counts = answers(labels[rows.start:rows.stop], kinds[rows.start:rows.stop], plies, exact, device)
            graded = torch.ones(len(rows), dtype=torch.bool, device=device)
            loss, scores = lje.material_scores(predict(rows), counts, graded)
            for key, value in {"loss": float(loss), **scores}.items():
                sums[key] = sums.get(key, 0.0) + value * len(rows)
    return {key: value / max(len(labels), 1) for key, value in sums.items()}


def fit(x: torch.Tensor, kinds: torch.Tensor, labels: Sequence[ld.PositionThreats], test_x: torch.Tensor,
        test_kinds: torch.Tensor, test_labels: Sequence[ld.PositionThreats], plies: int, device, exact: bool = False,
        steps: int = 4000, batch_size: int = 256, lr: float = 1e-3, weight_decay: float = 0.01, seed: int = 0,
        config: Optional[lje.JEPAConfig] = None) -> Dict[str, float]:
    """
    Fit one ZMaterialHead on (x, labels) and score it on the test positions. x [N, dim] (any float type), kinds
    [N, 64, 12] (kinds_of). AdamW, one cycle of the learning rate, `steps` batches drawn at random. Returns
    material_scores' loss and scores averaged over the test positions, with "params" and "seconds". config: the
    head's sizes (zmaterial_hidden, zmaterial_dim) are taken from it.
    """
    torch.manual_seed(seed)
    base = config if config is not None else lje.JEPAConfig()
    cfg = dataclasses.replace(base, z_dim=x.size(1), zmaterial_weight=1.0, zmaterial_plies=plies, zmaterial_exact=exact)
    model = lje.ZMaterialHead(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    generator = torch.Generator().manual_seed(seed)
    started = time.time()
    everyone = None
    for _ in range(steps):
        rows = torch.randint(len(labels), (batch_size,), generator=generator)
        counts = answers([labels[i] for i in rows.tolist()], kinds[rows], plies, exact, device)
        if everyone is None:
            everyone = torch.ones(batch_size, dtype=torch.bool, device=device)
        loss, _ = lje.material_scores(model(x[rows].to(device).float()), counts, everyone, with_scores=False)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    result = score(lambda rows: model(test_x[rows.start:rows.stop].to(device).float()), test_labels, test_kinds,
                   plies, exact, device)
    result.update(params=float(lje.count_parameters(model)), seconds=time.time() - started)
    return result


def table(results: Dict[str, Dict[str, float]], plies: int) -> str:
    """{input: scores} as a markdown table, a row per input."""
    columns = []
    for k in range(1, plies + 1):
        columns += [(f"error_{k}", f"within {k}: off by"), (f"wrong_{k}", "wrong"), (f"squares_{k}", "squares right")]
    lines = ["| input | " + " | ".join(title for _, title in columns) + " |", "|---|" + "---|" * len(columns)]
    for source, scores in results.items():
        cells = [f"{scores[key]:.1%}" if key.startswith("squares") else f"{scores[key]:.1f}" if key.startswith("wrong")
                 else f"{scores[key]:.3f}" for key, _ in columns]
        lines.append(f"| {source} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run(encoders: Dict[str, torch.nn.Module], db_path: str, cache_dir: Optional[str], plies: int, positions: int,
        test_positions: int, steps: int, device, exact: bool = False, seed: int = 0,
        config: Optional[lje.JEPAConfig] = None, log: Log = print, seeds: int = 1) -> Dict[str, Dict[str, float]]:
    """{input name: scores} for no input at all, the two boards and every encoder's z, each the best of `seeds`
    fits (from seed, seed + 1, ...). See the top of the file."""
    started = time.time()
    deep = plies - 1
    fens, labels = thf.stored_positions(db_path, deep, positions)
    if not fens:
        raise ValueError(f"{db_path} holds no legal-threat labels {deep} plies deep (reach_labeler.py makes them)")
    if cache_dir and pr.USING_C:
        test_fens, test_labels = thf.searched_positions(cache_dir, "val", deep, test_positions, seed)
        where = "validation positions, labels searched on the spot"
    else:
        cut = len(fens) - max(1, len(fens) // 10)
        fens, labels, test_fens, test_labels = fens[:cut], labels[:cut], fens[cut:], labels[cut:]
        where = "the last tenth of the database's positions"
    log(f"{len(fens):,} positions to fit on (the database's first), {len(test_fens):,} to score on ({where}); "
        f"{time.time() - started:.0f}s")
    inputs, test_inputs = ph.encode_inputs(encoders, fens, device), ph.encode_inputs(encoders, test_fens, device)
    kinds, test_kinds = kinds_of(inputs[ph.ONEHOT]), kinds_of(test_inputs[ph.ONEHOT])
    log(f"inputs encoded; {time.time() - started:.0f}s")

    def line(source: str, scores: Dict[str, float]) -> None:
        log(f"{source}: " + ", ".join(f"within {k} {scores[f'error_{k}']:.3f} / {scores[f'wrong_{k}']:.1f} / "
                                      f"{scores[f'squares_{k}']:.1%}" for k in range(1, plies + 1))
            + " (off by, in pieces / counts wrong a position / squares right"
            + (f"; {scores['params'] / 1e6:.1f}M weights, {scores['seconds']:.0f}s)" if "params" in scores else ")"))

    guess = commonest(labels, kinds, plies, exact, device)
    results = {NO_INPUT: score(lambda rows: guess.expand(len(rows), -1, -1, -1), test_labels, test_kinds, plies, exact, device)}
    line(NO_INPUT, results[NO_INPUT])
    for source, x in inputs.items():
        fits = [fit(x, kinds, labels, test_inputs[source], test_kinds, test_labels, plies, device, exact=exact,
                    steps=steps, seed=seed + i, config=config) for i in range(seeds)]
        results[source] = {**min(fits, key=lambda scores: scores["loss"]), "loss_by_seed": [scores["loss"] for scores in fits]}
        line(source, results[source])
        if seeds > 1:
            log(f"    the best of {seeds} starts; counts wrong within 1 ply from each: "
                + ", ".join(f"{scores['wrong_1']:.1f}" for scores in fits))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("encoders", nargs="*", help="name=run_folder:snapshot_step")
    parser.add_argument("--plies", type=int, default=4, help="the head answers for k = 1, ..., this many (labels this - 1 deep)")
    parser.add_argument("--exact", action="store_true", help="the pieces that could move there after exactly k - 1 plies")
    parser.add_argument("--positions", type=int, default=60_000, help="positions to fit on")
    parser.add_argument("--test-positions", type=int, default=5_000, help="validation positions to score on")
    parser.add_argument("--steps", type=int, default=4_000, help="batches of 256 a head is fitted for")
    parser.add_argument("--seeds", type=int, default=4, help="starts each input is fitted from; the best one counts")
    parser.add_argument("--db", default="minotaur_reach.db", help="the labels database")
    parser.add_argument("--cache", default=ld.DEFAULT_CACHE_DIR, help='the position cache ("": hold out database positions)')
    parser.add_argument("--online", action="store_true", help="the online encoder instead of the target encoder")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None, help="write the results as JSON")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoders = {}
    for spec in args.encoders:
        name, _, where = spec.partition("=")
        folder, _, snap = where.rpartition(":")
        path = os.path.join(folder, "snapshots", f"step_{int(snap):07d}.pt")
        encoders[name] = pl.load_encoder(path, device, "online" if args.online else "target")
    results = run(encoders, args.db, args.cache, args.plies, args.positions, args.test_positions, args.steps, device,
                  exact=args.exact, seed=args.seed, seeds=args.seeds)
    print()
    print(table(results, args.plies), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump({"results": results, "args": vars(args)}, f, indent=2)


if __name__ == "__main__":
    main()
