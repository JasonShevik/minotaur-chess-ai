"""
Trains Minotaur (minotaur.py), the player, by self-play.

    python train_minotaur.py --out runs/minotaur/board --input board --cache <labyrinth_ssl_cache> --steps 20000
    python train_minotaur.py --out runs/minotaur/z --input z --encoder <run>/snapshots/step_0350000.pt
                             --cache <labyrinth_ssl_cache> --steps 20000

By default the player may name any two squares and a move against the rules loses the game. --mask-illegal
lets it name legal moves only. --legal-entropy-weight W (with --entropy-weight lowered or 0) keeps the answer
unmasked but spreads the player's choice among the legal moves only. --draw-result C makes a drawn game worth
C to both sides (a win is 1, a loss -1; -0.3333 is the 0 / 1 / 3 scoring). --think-random LO HI has the
player take a number of steps drawn from LO..HI on every position of the games it learns from, and grades it
on the move it names after that many; in its evaluations it halts when its state settles, as ever.

--input board gives the player the board itself, written out (the baseline); --input z gives it a frozen
Labyrinth encoder's z (--encoder: a training checkpoint or snapshot; its target encoder unless
--encoder-which online). Everything else is the same for both, so two runs of the same number of steps played
the same number of games from the same starting positions and differ only in what the player is shown.

A step: `positions` starting positions drawn from the cache's training positions (any with a move to make),
a group of `group` games of self-play from each, and one update of the player from their results (see
minotaur.py for the rules: a move against the rules loses on the spot, each game is judged against its own
group). Early games last one move, so a step is quick; a step slows down as the games get longer.

What it logs (and keeps in <out>/history.jsonl):
  every --log-every steps, over the games since the last line: how many of the moves made were legal (and of
  the first moves alone), how long the games were, how they ended, how many groups had games that ended
  differently (only those teach), how many steps the player thought. (Of the moves made, the later ones are
  made in positions the player's own play led to, where it does better than in the positions it is handed:
  "first moves" and the evaluation's numbers are the ones to judge it by.)
  every --eval-every steps, on fixed validation positions, without drawing: how much of the player's
  probability lies on legal moves, how often its likeliest move is legal, and games against an opponent that
  makes any legal move at random (two a position, one moving first and one second).

Press q in the window to stop: the run saves and closes, and the same command carries on from <out>/last.pt.
--start-from CHECKPOINT begins a new run where another run stands (its player, its optimizer, its step count)
under this run's own settings: a run carried on with something changed, kept apart from the run it came from.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence

import chess
import numpy as np
import torch

import minotaur as mn


@dataclass
class RunConfig:
    out_dir: str
    cache_dir: str
    input: str = "board"             # "board" (the baseline) or "z" (a frozen Labyrinth encoder)
    encoder: Optional[str] = None    # for "z": a Labyrinth checkpoint or snapshot
    encoder_which: str = "target"    # its "target" encoder (the one kept) or its "online" one
    steps: int = 20_000
    positions: int = 128             # starting positions a step
    group: int = 16                  # games from each
    max_plies: int = 300
    temperature: float = 1.0
    normalize_advantages: bool = True
    mask_illegal: bool = False       # the player can only name legal moves: it never fouls, and its entropy bonus
                                     # is over the legal moves by construction
    legal_entropy_weight: float = 0.0    # a bonus on the entropy over the legal moves alone, with no mask: it spreads
                                     # the choice among legal moves and gives nothing for weight on the others
    per_game: bool = False           # every game weighs the same in the loss, instead of every move
    credit_decay: float = 1.0        # below 1: a move answers for its game's result less the further it was from the
                                     # game's end (this to the power of the moves that followed it)
    draw_result: float = 0.0         # what a drawn game is worth to each side (a win 1, a loss -1). Below 0 a draw is
                                     # worse than the middle for both sides: -1/3 is the 0 / 1 / 3 scoring
    think_random_low: int = 0        # both above 0: in the games it learns from, the player takes a number of steps
    think_random_high: int = 0       # drawn evenly from low..high on every position, instead of halting when its
                                     # state settles, and is graded on the move named after that many
    entropy_weight: float = 0.1      # the bonus on the entropy of the player's choices. On the board, 128 x 16 games
                                     # a step: 0.05 and under, the player settles on one move for every position
                                     # within 100 steps and stops learning; 0.1 reaches 93% legal moves in 600 steps
                                     # and then creeps; 0.2 and 0.3 are still climbing at 1,500 steps but slower
    lr: float = 3e-4
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    hidden: int = 1024
    think_max: int = 16
    think_tolerance: float = 0.02
    to_given_from: bool = True
    seed: int = 0
    log_every: int = 50
    eval_every: int = 1000
    eval_positions: int = 2000       # validation positions the legality measures use
    eval_games: int = 200            # games against the random mover (two a position)
    checkpoint_every: int = 500
    snapshot_every: int = 0          # above 0: keep the player of every that many steps in <out>/snapshots
    workers: int = 0                 # for "z": processes that build the graphs
    device: Optional[str] = None
    stop_at_step: Optional[int] = None   # save and close at this step; the same command with a later one carries on
    start_from: Optional[str] = None     # another run's checkpoint (its last.pt) or snapshot: this run begins as that
                                     # one stands, at its step, under its own settings (the player must be the same size)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# What may differ between a run and its continuation
CHANGEABLE = {"steps", "log_every", "eval_every", "eval_positions", "eval_games", "checkpoint_every", "snapshot_every",
              "workers", "device", "stop_at_step", "out_dir", "cache_dir"}


def make_inputs(run: RunConfig, device):
    if run.input == "board":
        return mn.BoardInput(device)
    if run.input == "z":
        if not run.encoder:
            raise ValueError("--input z needs --encoder: a Labyrinth checkpoint or snapshot")
        return mn.LabyrinthInput.from_checkpoint(run.encoder, device, run.encoder_which, workers=run.workers)
    raise ValueError(f"input must be 'board' or 'z', not {run.input!r}")


def draw_starts(positions: np.ndarray, rng: random.Random, count: int) -> List[str]:
    """`count` positions of the cache that have a move to make and are not already drawn, at random."""
    starts: List[str] = []
    while len(starts) < count:
        fen = positions[rng.randrange(len(positions))].decode("utf-8")
        if mn.ending(chess.Board(fen, chess960=True)) is None:
            starts.append(fen)
    return starts


def load_player(path: str, device) -> mn.Minotaur:
    """The player of a checkpoint or snapshot."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = mn.Minotaur(mn.MinotaurConfig.from_dict(ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device)


def _percent(x: float) -> str:
    return f"{100 * x:.1f}%"


def train_line(m: Dict[str, float]) -> str:
    draws = sum(m["end_" + name] for name in ("stalemate", "bare_material", "fifty_move_rule"))
    return (f"moves legal {_percent(m['moves_legal'])} (first moves {_percent(m['first_move_legal'])})  "
            f"{m['plies_per_game']:.2f} plies a game  ends: illegal move {_percent(m['end_illegal_move'])}, "
            f"checkmate {100 * m['end_checkmate']:.2f}%, repetition {_percent(m['end_repetition'])}, other draws "
            f"{_percent(draws)}, still going {_percent(m['end_still_going'])}  "
            f"groups that teach {_percent(m['groups_with_signal'])}  entropy {m['entropy']:.2f}  thinks "
            f"{m['think_steps']:.1f} steps ({_percent(m.get('think_at_cap', 0.0))} at the limit)  "
            f"{m['games_per_second']:.0f} games/s")


def eval_line(m: Dict[str, float]) -> str:
    return (f"legal moves hold {_percent(m['legal_mass'])} of its probability, its likeliest move is legal "
            f"{_percent(m['greedy_legal'])}  against the random mover: won {_percent(m['random_won'])} "
            f"(by checkmate {_percent(m['random_won_by_checkmate'])}), drawn {_percent(m['random_drawn'])}, "
            f"lost {_percent(m['random_lost'])} (by an illegal move {_percent(m['random_lost_by_illegal_move'])})")


def evaluate(model: mn.Minotaur, inputs, boards: Sequence[chess.Board], starts: Sequence[str], run: RunConfig) -> Dict[str, float]:
    out = mn.legality(model, inputs, boards) if boards else {}
    if starts:
        against = mn.play_random_mover(model, inputs, starts, random.Random(run.seed + 7), run.max_plies,
                                       mask=run.mask_illegal)
        out.update({"random_" + key: value for key, value in against.items()})
    return out


def train(run: RunConfig, log: Callable[[str], None] = print, stop: Optional[Callable[[], bool]] = None) -> Dict[str, Any]:
    device = torch.device(run.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    os.makedirs(run.out_dir, exist_ok=True)
    last_path = os.path.join(run.out_dir, "last.pt")
    history_path = os.path.join(run.out_dir, "history.jsonl")
    torch.manual_seed(run.seed)
    inputs = make_inputs(run, device)
    try:
        config = mn.MinotaurConfig(inputs.dim, run.hidden, run.think_max, run.think_tolerance, run.to_given_from)
        model = mn.Minotaur(config).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=run.lr, weight_decay=run.weight_decay)
        generator = torch.Generator(device=device).manual_seed(run.seed)
        step, games_played, moves_made = 0, 0, 0
        if os.path.exists(last_path):
            ckpt = torch.load(last_path, map_location="cpu", weights_only=False)
            before = {k: v for k, v in {**RunConfig("", "").to_dict(), **ckpt["run"]}.items() if k not in CHANGEABLE}
            now = {k: v for k, v in run.to_dict().items() if k not in CHANGEABLE}
            if before != now:
                changed = sorted(k for k in now if before.get(k) != now[k])
                raise ValueError(f"{last_path} is a run with other settings ({', '.join(changed)}): use another --out")
            model.load_state_dict(ckpt["model"])
            opt.load_state_dict(ckpt["optimizer"])
            generator.set_state(ckpt["generator"])
            step, games_played, moves_made = ckpt["step"], ckpt["games"], ckpt["moves"]
            log(f"carrying on from step {step} ({games_played:,} games played)")
        elif run.start_from:
            ckpt = torch.load(run.start_from, map_location="cpu", weights_only=False)
            if ckpt["config"] != config.to_dict():
                raise ValueError(f"{run.start_from} holds a player of another make: {ckpt['config']} against {config.to_dict()}")
            model.load_state_dict(ckpt["model"])
            if "optimizer" in ckpt:                                # (a snapshot holds the player alone)
                opt.load_state_dict(ckpt["optimizer"])
                for group in opt.param_groups:
                    group["lr"], group["weight_decay"] = run.lr, run.weight_decay
                generator.set_state(ckpt["generator"])
            step, games_played, moves_made = ckpt["step"], ckpt["games"], ckpt["moves"]
            log(f"starting from {run.start_from}: step {step} ({games_played:,} games played), under this run's settings")
            if step >= run.steps:
                raise ValueError(f"{run.start_from} is already at step {step}: --steps must be later")
        with open(os.path.join(run.out_dir, "run_config.json"), "w") as f:
            json.dump({"run": run.to_dict(), "config": config.to_dict()}, f, indent=2)

        positions = np.load(os.path.join(run.cache_dir, "positions_train.npy"), mmap_mode="r")
        held_out = np.load(os.path.join(run.cache_dir, "positions_val.npy"), mmap_mode="r")
        eval_rng = random.Random(run.seed + 1)
        eval_boards = [chess.Board(fen, chess960=True) for fen in draw_starts(held_out, eval_rng, run.eval_positions)]
        eval_starts = draw_starts(held_out, eval_rng, (run.eval_games + 1) // 2)
        if (run.think_random_low > 0) != (run.think_random_high > 0):
            raise ValueError("--think-random takes two numbers above 0: the fewest and the most steps")
        depths = (run.think_random_low, run.think_random_high) if run.think_random_high > 0 else None
        play = mn.PlayConfig(run.group, run.max_plies, run.temperature, mask=run.mask_illegal,
                             legal_squares=run.legal_entropy_weight > 0, think_random=depths)
        parameters = sum(p.numel() for p in model.parameters())
        log(f"Minotaur on {inputs.name} ({inputs.dim} values a position), {parameters:,} weights, {device}: "
            f"{run.steps:,} steps of {run.positions} positions x {run.group} games "
            f"({len(positions):,} positions to start from)")

        def record(entry: Dict[str, Any]) -> None:
            with open(history_path, "a") as f:
                f.write(json.dumps(entry) + "\n")

        def save(path: str, whole: bool = True) -> None:
            state = {"model": model.state_dict(), "config": config.to_dict(), "run": run.to_dict(), "step": step,
                     "games": games_played, "moves": moves_made}
            if whole:
                state.update(optimizer=opt.state_dict(), generator=generator.get_state())
            torch.save(state, path + ".tmp")
            os.replace(path + ".tmp", path)

        def run_eval() -> Dict[str, float]:
            metrics = evaluate(model, inputs, eval_boards, eval_starts, run)
            log(f"[{step:7d}] eval  {eval_line(metrics)}")
            record({"kind": "eval", "step": step, "games": games_played, **metrics})
            return metrics

        final: Dict[str, float] = {}
        if step == 0 or not os.path.exists(last_path):
            final = run_eval()
            if step > 0:
                save(last_path)                                    # (a run begun from another's checkpoint is its own from here)
        window: List[Dict[str, float]] = []
        window_start = time.time()
        stopped = False
        end_step = run.steps if run.stop_at_step is None else min(run.steps, run.stop_at_step)
        while step < end_step:
            starts = draw_starts(positions, random.Random(run.seed * 1_000_003 + step), run.positions)
            games = mn.play_games(model, inputs, starts, play, generator)
            opt.zero_grad(set_to_none=True)
            learned = mn.learn_from(model, games, run.normalize_advantages, run.entropy_weight, run.temperature,
                                    legal_entropy_weight=run.legal_entropy_weight, per_game=run.per_game,
                                    credit_decay=run.credit_decay, draw_result=run.draw_result)
            if learned["moves_with_signal"] > 0:
                if run.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), run.grad_clip)
                opt.step()
            step += 1
            games_played += games.result.numel()
            moves_made += games.moves
            window.append({**mn.summary(games, run.think_max), **learned})
            if step % run.log_every == 0 or step == end_step:
                mean = {key: float(np.mean([w[key] for w in window])) for key in window[0]}
                mean["games_per_second"] = sum(w["games"] for w in window) / max(time.time() - window_start, 1e-9)
                log(f"[{step:7d}] {games_played:,} games  {train_line(mean)}")
                record({"kind": "train", "step": step, "games": games_played, "moves_made": moves_made, **mean})
                window, window_start = [], time.time()
            if step % run.eval_every == 0 or step == end_step:
                final = run_eval()
                window_start = time.time()
            if run.snapshot_every > 0 and step % run.snapshot_every == 0:
                os.makedirs(os.path.join(run.out_dir, "snapshots"), exist_ok=True)
                save(os.path.join(run.out_dir, "snapshots", f"step_{step:07d}.pt"), whole=False)
            if step % run.checkpoint_every == 0 or step == end_step:
                save(last_path)
            if stop is not None and stop():
                save(last_path)
                stopped = True
                break
        if step >= end_step and step < run.steps and not stopped:
            log(f"[{step:7d}] stopped at step {step} as planned: the same command with a later --stop-at, or none, carries on")
            stopped = True
        return {"final": final, "steps": step, "games": games_played, "stopped": stopped}
    finally:
        inputs.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, dest="out_dir")
    parser.add_argument("--cache", required=True, dest="cache_dir", help="Labyrinth's position cache (positions_train.npy, positions_val.npy)")
    parser.add_argument("--input", default="board", choices=("board", "z"))
    parser.add_argument("--encoder", default=None)
    parser.add_argument("--encoder-which", default="target", choices=("target", "online"))
    parser.add_argument("--steps", type=int, default=RunConfig.steps)
    parser.add_argument("--stop-at", type=int, default=None, dest="stop_at_step")
    parser.add_argument("--start-from", default=None,
                        help="another run's last.pt or snapshot: begin as that run stands, at its step, under this run's settings")
    parser.add_argument("--positions", type=int, default=RunConfig.positions)
    parser.add_argument("--group", type=int, default=RunConfig.group)
    parser.add_argument("--max-plies", type=int, default=RunConfig.max_plies)
    parser.add_argument("--temperature", type=float, default=RunConfig.temperature)
    parser.add_argument("--plain-advantages", action="store_false", dest="normalize_advantages",
                        help="a game's result minus its group's mean, not divided by the group's spread")
    parser.add_argument("--entropy-weight", type=float, default=RunConfig.entropy_weight)
    parser.add_argument("--credit-decay", type=float, default=RunConfig.credit_decay,
                        help="below 1: a move answers for its game's result less the further it was from the game's end "
                             "(this to the power of the moves that followed it), e.g. 0.97")
    parser.add_argument("--draw-result", type=float, default=RunConfig.draw_result,
                        help="what a drawn game is worth to each side, a win being 1 and a loss -1 (0); "
                             "-0.3333 is the 0 / 1 / 3 scoring")
    parser.add_argument("--think-random", type=int, nargs=2, default=None, metavar=("LO", "HI"),
                        help="in the games it learns from, the player takes a number of steps drawn from LO..HI on "
                             "every position instead of halting when its state settles, e.g. 1 16")
    parser.add_argument("--legal-entropy-weight", type=float, default=RunConfig.legal_entropy_weight,
                        help="a bonus on the entropy over the legal moves alone (no mask: a foul still loses)")
    parser.add_argument("--mask-illegal", action="store_true", help="the player can only name legal moves")
    parser.add_argument("--per-game", action="store_true", help="every game weighs the same in the loss, not every move")
    parser.add_argument("--lr", type=float, default=RunConfig.lr)
    parser.add_argument("--weight-decay", type=float, default=RunConfig.weight_decay)
    parser.add_argument("--grad-clip", type=float, default=RunConfig.grad_clip)
    parser.add_argument("--hidden", type=int, default=RunConfig.hidden)
    parser.add_argument("--think-max", type=int, default=RunConfig.think_max)
    parser.add_argument("--think-tolerance", type=float, default=RunConfig.think_tolerance)
    parser.add_argument("--separate-squares", action="store_false", dest="to_given_from",
                        help="choose the square a piece goes to without knowing the square it leaves")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=RunConfig.log_every)
    parser.add_argument("--eval-every", type=int, default=RunConfig.eval_every)
    parser.add_argument("--eval-positions", type=int, default=RunConfig.eval_positions)
    parser.add_argument("--eval-games", type=int, default=RunConfig.eval_games)
    parser.add_argument("--checkpoint-every", type=int, default=RunConfig.checkpoint_every)
    parser.add_argument("--snapshot-every", type=int, default=RunConfig.snapshot_every)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default=None)
    options = vars(parser.parse_args())
    depths = options.pop("think_random")
    if depths is not None:
        options["think_random_low"], options["think_random_high"] = depths
    run = RunConfig(**options)
    from train_labyrinth_jepa import stop_switch
    result = train(run, stop=stop_switch(run.out_dir))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
