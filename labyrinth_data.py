"""
Training data for the Labyrinth encoder: positions from any source, split by hash, prepared in
DataLoader worker processes so the GPU never waits.

    build_position_cache_from_fens(fens, cache_dir, labels=None)
        The generic step: normalizes every FEN through python-chess, drops invalid and duplicate
        positions, assigns each to train / val / test by a hash of the position, and writes one
        memory-mappable file per split, plus engine labels when the source has them (for the probe
        benchmark only, never for training). Two sources feed it:
          build_position_cache(db_path, cache_dir, table)  a table of the database: the self-supervised
                                                           positions (db_tools.SSL_TABLE), or the
                                                           engine-labeled table with its labels
          build_position_cache_from_file(path, cache_dir)  a text file with one FEN per line
        (python labyrinth_data.py build --db ... [--table ...] / --fens ...). Because the split depends only on the
        position, a position lands in the same split whichever source it comes from, so positions held
        out for evaluation in one dataset stay held out of training in another.

    PositionDataset(cache_dir, split, ...)
        One item per position: a JEPASample with
          * the full board's graph (what the target encoder sees),
          * a masked view of it (what the context encoder sees for masked-square prediction),
          * a rollout of up to rollout_steps random legal moves and the graphs of the positions they lead
            to (for predicting positions one, two, ... moves ahead): of every one, or only of the target
            steps set with set_rollout_steps (long rollouts need far fewer graphs than moves). Every move is
            described by squares of the STARTING position's graph, so a model rolling the moves forward in
            latent space never sees the intermediate positions,
          * optionally (siblings > 1) other legal first moves from the same position and the positions
            they lead to: several different moves to predict from one board,
          * optionally (branches) other lines of play from the same position, each with a first move of its
            own and random moves after it: a tree of positions to predict instead of one path,
          * or, in place of all three (tree: a RolloutTree), a random tree of positions of its own: grown one
            position at a time, each either a ply further along the current line or another move from a
            position the tree has already moved on from, so samples range from one long line to nothing but
            different first moves,
          * the position's legal moves, as from/to square pairs of its graph: labels the rules give, for
            heads graded against the board itself instead of against the target encoder,
          * optionally (threats: a ThreatLabels) the position's legal-threat labels, and those of the positions
            after its first rollout moves: what every piece could legally move to after 0, 1, 2, ... plies of
            play, and after how many of the sequences (piece_reach.threat_counts). They come from the labels
            database reach_labeler.py fills, or are searched on the spot, and are turned into the graph's
            frame here: the labels are kept by the board's real squares, a graph shows the side to move at
            the bottom.
        Every random choice comes from a generator seeded by (seed, epoch, index), so a run is
        reproducible whatever the number of workers.

    collate_jepa(samples) -> JEPABatch
        Packs samples into PyTorch Geometric style batches (one disconnected graph per view).

    JEPALoader(...)
        A DataLoader wrapper with set_epoch(), so each epoch draws new masks and moves.

Conventions shared with chess_graph.py: every graph shows the side to move at the bottom, node
features are [hostile, pawn, knight, bishop, rook, queen, king, en passant], and castling rook
squares come from python-chess, for the position and its successor alike, so both graphs agree on
which rook castles.

Masking never leaks the hidden squares. The masked view is built from the input, before any model
layer sees it:
  * masked squares' node features are zeroed (the model adds its own mask token on top);
  * a castling right whose king or rook stands on a masked square loses both of its edges, since
    those edges exist only because of what stands on those squares;
  * the en passant flag is cleared when the square, the pawn that just moved two squares, or a pawn
    that could capture it is masked. Positions are written in X-FEN (see normalize_fen), where the flag
    appears exactly when a pawn could capture, so it depends only on those squares.
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import itertools
import json
import os
import pathlib
import random
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, Iterator, List, NamedTuple, Optional, Sequence, Tuple

import chess
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

import chess_graph as cg
import piece_reach as pr

SPLITS = ("train", "val", "test")
DEFAULT_DB = "minotaur_data.db"
DEFAULT_CACHE_DIR = "labyrinth_data_cache"
TABLE = "960_position_data"


# ##### ##### ##### ##### #####
#       Splits


def position_key(fen: str) -> str:
    """The position part of a FEN (board, side to move, castling, en passant), without the move counters."""
    return " ".join(fen.split()[:4])


def split_of(fen: str, val_fraction: float = 0.01, test_fraction: float = 0.01) -> str:
    """
    "train", "val" or "test", decided by a hash of the position (move counters ignored). The same
    position always lands in the same split, however the database is ordered or grows.
    """
    digest = hashlib.blake2b(position_key(fen).encode(), digest_size=8).digest()
    u = int.from_bytes(digest, "big") / 2 ** 64
    if u < test_fraction:
        return "test"
    if u < test_fraction + val_fraction:
        return "val"
    return "train"


def fen_of(board: chess.Board) -> str:
    """The FEN of a board in the convention every graph uses (see normalize_fen)."""
    return board.fen(en_passant="xfen")


def normalize_fen(fen: str) -> Optional[str]:
    """
    The FEN as python-chess writes it in X-FEN (Chess960 castling letters, and the en passant square
    whenever a pawn could capture there, pins ignored), or None when python-chess cannot read it or the
    position is not valid. The move sampler writes positions the same way, so every graph follows one
    convention. X-FEN rather than python-chess's default matters for masking: the default writes the en
    passant square only when the capture is fully legal, which depends on pins anywhere on the board, so
    the flag could reveal masked squares; under X-FEN it depends only on the squares the masking rule covers.
    """
    try:
        board = chess.Board(fen, chess960=True)
    except ValueError:
        return None
    if not board.is_valid():
        return None
    return fen_of(board)


# ##### ##### ##### ##### #####
#       The position cache


class LabeledPositions(NamedTuple):
    """Engine labels of the analyzed positions in one split (numpy arrays, aligned)."""
    fen: np.ndarray                  # normalized FEN
    engine_name: np.ndarray
    depth: np.ndarray                # int
    score: np.ndarray                # as stored: centipawns or "#+N" / "#-N", from WHITE's point of view
    is_forced_checkmate: np.ndarray  # bool
    best_move: np.ndarray            # UCI


class EngineLabel(NamedTuple):
    """One position's engine analysis, as the database stores it."""
    engine_name: str
    depth: int
    score: str                 # centipawns or "#+N" / "#-N", from WHITE's point of view
    is_forced_checkmate: bool
    best_move: str             # UCI


def _position_digest(norm: str) -> int:
    """64-bit hash of the position key: the same digest split_of uses, so it also decides the split."""
    return int.from_bytes(hashlib.blake2b(position_key(norm).encode(), digest_size=8).digest(), "big")


def _normalize_chunk(job: Tuple[List[str], float, float]) -> List[Optional[Tuple[str, int, int]]]:
    """For each FEN: None if invalid, else (normalized FEN, position digest, split index)."""
    fens, val_fraction, test_fraction = job
    out: List[Optional[Tuple[str, int, int]]] = []
    for fen in fens:
        norm = normalize_fen(fen.strip())
        if norm is None:
            out.append(None)
            continue
        digest = _position_digest(norm)
        u = digest / 2 ** 64
        split = 2 if u < test_fraction else 1 if u < test_fraction + val_fraction else 0
        out.append((norm, digest, split))
    return out


def _chunks(fens: Iterable[str], size: int) -> Iterator[List[str]]:
    chunk: List[str] = []
    for fen in fens:
        chunk.append(fen)
        if len(chunk) >= size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def build_position_cache_from_fens(
    fens: Iterable[str],
    cache_dir: str = DEFAULT_CACHE_DIR,
    labels: Optional[Iterable[Optional[EngineLabel]]] = None,
    val_fraction: float = 0.01,
    test_fraction: float = 0.01,
    source: str = "",
    verbose: bool = True,
    workers: int = 1,
    chunk_size: int = 20_000,
) -> Dict[str, object]:
    """
    Normalize every FEN, drop invalid positions and duplicates (the same position with different move
    counters counts once; the first one seen is kept), split by hash, and write:
        positions_<split>.npy   fixed-width byte strings, opened memory-mapped by PositionDataset
        labels_<split>.npz      engine labels of the labeled positions in that split (may be empty)
        meta.json               the source, the fractions used and the counts
    labels: one EngineLabel or None per FEN, in the same order, when the source has engine analysis.
    Returns the contents of meta.json.

    Streaming, so it scales to hundreds of millions of positions: FENs are normalized in `workers`
    processes, chunk by chunk, and written straight to temporary per-split files along with a 64-bit
    hash of each position. Duplicates are then found from the hashes alone (8 bytes per position, about
    25 bytes at peak while they are sorted), and the kept positions are copied into the final files. Two
    different positions share a 64-bit hash with probability about n^2 / 2^65 (under 0.1% for 150
    million positions, and then only one position would be dropped). Labels are held in memory, which
    suits sources whose labeled positions number in the millions or fewer.
    """
    t0 = time.time()
    os.makedirs(cache_dir, exist_ok=True)
    tmp_dir = os.path.join(cache_dir, "_building")
    os.makedirs(tmp_dir, exist_ok=True)
    text_files = [open(os.path.join(tmp_dir, f"{name}.txt"), "w", encoding="utf-8", newline="\n") for name in SPLITS]
    hash_files = [open(os.path.join(tmp_dir, f"{name}.u64"), "wb") for name in SPLITS]
    counts = [0, 0, 0]                  # rows written to each split's temporary file
    widths = [1, 1, 1]                  # longest FEN in each split, in bytes
    pending_labels: List[List[Tuple[int, str, EngineLabel]]] = [[], [], []]   # (row in split, fen, label)
    read = invalid = 0

    label_iter = iter(labels) if labels is not None else None
    chunk_labels: List[List[Optional[EngineLabel]]] = []

    def jobs() -> Iterator[Tuple[List[str], float, float]]:
        for chunk in _chunks(fens, chunk_size):
            chunk_labels.append([next(label_iter) for _ in chunk] if label_iter is not None else [])
            yield chunk, val_fraction, test_fraction

    def results() -> Iterator[List[Optional[Tuple[str, int, int]]]]:
        """Chunk results in input order, so first occurrences stay first. The input is read here, in the
        main thread (a SQLite cursor must be), with at most 2 * workers chunks in flight, so memory stays
        bounded however large the input."""
        if workers <= 1:
            yield from map(_normalize_chunk, jobs())
            return
        from collections import deque
        from multiprocessing import Pool
        pool = Pool(workers)
        in_flight: deque = deque()
        try:
            for job in jobs():
                in_flight.append(pool.apply_async(_normalize_chunk, (job,)))
                if len(in_flight) >= 2 * workers:
                    yield in_flight.popleft().get()
            while in_flight:
                yield in_flight.popleft().get()
        finally:
            pool.terminate()
            pool.join()

    try:
        for n_chunk, result in enumerate(results()):
            labs = chunk_labels.pop(0)
            hashes: List[List[int]] = [[], [], []]
            for i, item in enumerate(result):
                read += 1
                if item is None:
                    invalid += 1
                    continue
                norm, digest, split = item
                text_files[split].write(norm + "\n")
                hashes[split].append(digest)
                widths[split] = max(widths[split], len(norm))
                if labs and labs[i] is not None:
                    pending_labels[split].append((counts[split], norm, labs[i]))
                counts[split] += 1
            for split in range(3):
                if hashes[split]:
                    np.asarray(hashes[split], dtype=np.uint64).tofile(hash_files[split])
            if verbose and n_chunk % 50 == 49:
                print(f"  {read:,} read, {sum(counts):,} valid ({time.time() - t0:.0f}s)")
    finally:
        for f in text_files + hash_files:
            f.close()

    kept_counts, label_counts, duplicates = {}, {}, 0
    for split, name in enumerate(SPLITS):
        hashes = np.fromfile(os.path.join(tmp_dir, f"{name}.u64"), dtype=np.uint64)
        if hashes.size:
            _, first = np.unique(hashes, return_index=True)       # index of each position's first occurrence
            del _
            keep = np.zeros(hashes.size, dtype=bool)
            keep[first] = True
            del first
        else:
            keep = np.zeros(0, dtype=bool)
        del hashes
        n_keep = int(keep.sum())
        duplicates += counts[split] - n_keep
        kept_counts[name] = n_keep

        out_path = os.path.join(cache_dir, f"positions_{name}.npy")
        if n_keep == 0:
            np.save(out_path, np.array([], dtype=np.bytes_))
        else:
            out = np.lib.format.open_memmap(out_path, mode="w+", dtype=f"S{widths[split]}", shape=(n_keep,))
            j = 0
            buffer: List[bytes] = []
            with open(os.path.join(tmp_dir, f"{name}.txt"), encoding="utf-8") as f:
                for row, line in enumerate(f):
                    if keep[row]:
                        buffer.append(line.rstrip("\n").encode("utf-8"))
                        if len(buffer) >= 100_000:
                            out[j:j + len(buffer)] = buffer
                            j += len(buffer)
                            buffer.clear()
            if buffer:
                out[j:j + len(buffer)] = buffer
                j += len(buffer)
            out.flush()
            del out

        lab = [(fen, label) for row, fen, label in pending_labels[split] if keep[row]]
        label_counts[name] = len(lab)
        np.savez(
            os.path.join(cache_dir, f"labels_{name}.npz"),
            fen=np.array([f for f, _ in lab], dtype=np.bytes_),
            engine_name=np.array([l.engine_name for _, l in lab], dtype=np.bytes_),
            depth=np.array([l.depth for _, l in lab], dtype=np.int32),
            score=np.array([l.score for _, l in lab], dtype=np.bytes_),
            is_forced_checkmate=np.array([l.is_forced_checkmate for _, l in lab], dtype=bool),
            best_move=np.array([l.best_move for _, l in lab], dtype=np.bytes_),
        )
        os.remove(os.path.join(tmp_dir, f"{name}.txt"))
        os.remove(os.path.join(tmp_dir, f"{name}.u64"))
    os.rmdir(tmp_dir)

    meta = {
        "source": source,
        "val_fraction": val_fraction,
        "test_fraction": test_fraction,
        "rows_read": read,
        "invalid": invalid,
        "duplicates": duplicates,
        "positions": kept_counts,
        "labeled": label_counts,
        "built_unix": time.time(),
    }
    with open(os.path.join(cache_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    if verbose:
        print(f"done in {time.time() - t0:.1f}s: {json.dumps(meta['positions'])} positions, "
              f"{json.dumps(meta['labeled'])} labeled, {invalid:,} invalid, {duplicates:,} duplicates")
    return meta


LABEL_COLUMNS = ("is_analyzed", "engine_name", "depth", "score", "is_forced_checkmate", "best_move")


def build_position_cache(
    db_path: str = DEFAULT_DB,
    cache_dir: str = DEFAULT_CACHE_DIR,
    val_fraction: float = 0.01,
    test_fraction: float = 0.01,
    limit: Optional[int] = None,
    verbose: bool = True,
    table: str = TABLE,
    workers: int = 1,
) -> Dict[str, object]:
    """
    The position cache of one table of the database. A table with engine-label columns (the default
    "960_position_data") contributes its analyzed rows' labels, read first so a duplicate keeps its
    label; any other table with a fen column (such as db_tools.SSL_TABLE) contributes positions only.
    Rows are streamed from the database, never all held in memory.
    """
    if not table or '"' in table:
        raise ValueError(f"invalid table name: {table!r}")
    uri = "file:" + os.path.abspath(db_path).replace("\\", "/") + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    try:
        columns = {row[1] for row in conn.execute(f'PRAGMA table_info("{table}")')}
        if "fen" not in columns:
            raise ValueError(f'table "{table}" in {db_path} does not exist or has no fen column')
        labeled = set(LABEL_COLUMNS) <= columns
        if labeled:
            query = f'SELECT fen, {", ".join(LABEL_COLUMNS)} FROM "{table}" ORDER BY is_analyzed DESC'
        else:
            query = f'SELECT fen FROM "{table}"'
        if limit is not None:
            query += f" LIMIT {int(limit)}"
        if verbose:
            print(f"reading {table} from {db_path}...")
        # One pass over the cursor feeds both the FENs and their labels; tee buffers at most one chunk
        rows_for_fens, rows_for_labels = itertools.tee(conn.execute(query))
        fens = (row[0] for row in rows_for_fens)
        labels = None
        if labeled:
            labels = (EngineLabel(engine_name or "", int(depth or 0), str(score), bool(is_mate), best_move or "")
                      if is_analyzed else None
                      for _, is_analyzed, engine_name, depth, score, is_mate, best_move in rows_for_labels)
        return build_position_cache_from_fens(fens, cache_dir, labels, val_fraction, test_fraction,
                                              source=f"{os.path.abspath(db_path)}:{table}", verbose=verbose,
                                              workers=workers)
    finally:
        conn.close()


def build_position_cache_from_file(
    path: str,
    cache_dir: str = DEFAULT_CACHE_DIR,
    val_fraction: float = 0.01,
    test_fraction: float = 0.01,
    verbose: bool = True,
    workers: int = 1,
) -> Dict[str, object]:
    """The position cache of a text file with one FEN per line (blank lines and lines starting with # are skipped)."""
    def lines() -> Iterator[str]:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    yield line
    return build_position_cache_from_fens(lines(), cache_dir, None, val_fraction, test_fraction,
                                          source=os.path.abspath(path), verbose=verbose, workers=workers)


def load_labels(cache_dir: str, split: str) -> LabeledPositions:
    """The engine labels of the analyzed positions in a split, as decoded numpy arrays."""
    with np.load(os.path.join(cache_dir, f"labels_{split}.npz")) as data:
        def text(name: str) -> np.ndarray:
            return np.char.decode(data[name], "utf-8")
        return LabeledPositions(
            fen=text("fen"), engine_name=text("engine_name"), depth=data["depth"].copy(),
            score=text("score"), is_forced_checkmate=data["is_forced_checkmate"].copy(),
            best_move=text("best_move"),
        )


# ##### ##### ##### ##### #####
#       Masks and views


@dataclass
class MaskConfig:
    """
    Masks are unions of square blocks: a random square and every square within a random Chebyshev
    radius of it (radius 0 is one square, 1 a 3x3 block, 2 a 5x5 block), added until the mask
    covers a random fraction of the board between min_ratio and max_ratio.
    max_block_side > 0 sets the blocks by their side instead: a side from 1 to that many squares (1x1, 2x2,
    ...), the whole block somewhere on the board; max_block_radius then plays no part.
    """
    min_ratio: float = 0.15
    max_ratio: float = 0.40
    max_block_radius: int = 1
    max_block_side: int = 0


def sample_mask(rng: random.Random, config: MaskConfig) -> torch.Tensor:
    """A [64] bool mask over the squares of the oriented board."""
    target = max(1, round(rng.uniform(config.min_ratio, config.max_ratio) * 64))
    masked: set = set()
    while len(masked) < target:
        if config.max_block_side > 0:
            side = rng.randint(1, config.max_block_side)
            top, left = rng.randrange(9 - side), rng.randrange(9 - side)
            block = [(top + a) * 8 + left + b for a in range(side) for b in range(side)]
        else:
            centre = rng.randrange(64)
            r = rng.randint(0, config.max_block_radius)
            cr, cf = divmod(centre, 8)
            block = [rr * 8 + ff for rr in range(max(0, cr - r), min(8, cr + r + 1))
                     for ff in range(max(0, cf - r), min(8, cf + r + 1))]
        rng.shuffle(block)
        for sq in block:
            if len(masked) >= target:
                break
            masked.add(sq)
    mask = torch.zeros(64, dtype=torch.bool)
    mask[list(masked)] = True
    return mask


def _orient(board: chess.Board):
    return (lambda sq: sq) if board.turn == chess.WHITE else (lambda sq: sq ^ 56)


def masked_castling_rook_squares(board: chess.Board, rook_squares: Tuple[int, int, int, int],
                                 mask: torch.Tensor) -> Tuple[int, int, int, int]:
    """The rook squares with every right removed whose king or rook stands on a masked square."""
    orient = _orient(board)
    out = list(rook_squares)
    for slot, color in ((0, chess.WHITE), (1, chess.WHITE), (2, chess.BLACK), (3, chess.BLACK)):
        rook = out[slot]
        king = board.king(color)
        if rook >= 0 and king is not None and (mask[orient(rook)] or mask[orient(king)]):
            out[slot] = -1
    return out[0], out[1], out[2], out[3]


def _clear_hidden_en_passant(x: torch.Tensor, mask: torch.Tensor) -> None:
    """Clear the en passant flag when its square, the pawn that moved, or a possible capturer is masked."""
    flagged = (x[:, 7] > 0).nonzero().flatten().tolist()
    for ep in flagged:
        pawn = ep - 8                                  # the opponent's pawn, one rank below on the oriented board
        related = [ep, pawn] + [pawn + d for d in (-1, 1) if 0 <= (pawn % 8) + d < 8]
        if any(bool(mask[s]) for s in related if 0 <= s < 64):
            x[ep, 7] = 0


# ##### ##### ##### ##### #####
#       Samples


@dataclass
class GraphView:
    """
    One chess graph as the models read it (chess_graph.to_single_graph): x [64, F], edge_index [2, E]
    with one edge per square pair, edge_attr [E, NUM_EDGE_TYPES] the multi-hot of its relation types.
    """
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor

    @classmethod
    def from_edge_lists(cls, edges: Sequence[torch.Tensor], x: torch.Tensor) -> "GraphView":
        return cls(*cg.to_single_graph(edges, x))


# ##### ##### ##### ##### #####
#       Legal-threat labels


THREAT_TABLE = "threat_counts"          # the table reach_labeler.py keeps them in
THREATS_NONE, THREATS_STORED, THREATS_COMPUTED = 0, 1, 2     # where a position's label came from


@dataclass
class PositionThreats:
    """
    One position's legal-threat labels (piece_reach.threat_counts) as a training step takes them: only the
    cells with a count above 0.
      codes    [M] int32, each cell as (ply * 64 + piece square) * 64 + target square: after `ply` plies of
               play, the piece that stands on `piece square` now could legally move to `target square`.
               Squares are in the position's own frame, its side to move at the bottom, like everything else
               a model is given (the labels themselves go by the board's real squares: for black to move both
               squares are turned over, square ^ 56)
      logs     [M] float32, log(1 + the number of sequences after which it could)
      origin   THREATS_NONE: the position has no label (codes and logs are empty; nothing of it is graded);
               THREATS_STORED: from the labels database; THREATS_COMPUTED: searched on the spot
      layers   plies + 1: the label covers 0, 1, ..., plies plies of play
    """
    codes: np.ndarray
    logs: np.ndarray
    origin: int
    layers: int


def threat_cells(counts: np.ndarray, white_to_move: bool) -> Tuple[np.ndarray, np.ndarray]:
    """piece_reach.threat_counts' array [layers, 64, 64] -> PositionThreats' codes and logs."""
    ply, piece, target = np.nonzero(counts)
    logs = np.log1p(counts[ply, piece, target].astype(np.float64)).astype(np.float32)
    if not white_to_move:
        piece, target = piece ^ 56, target ^ 56
    return ((ply * 64 + piece) * 64 + target).astype(np.int32), logs


class ThreatLabels:
    """
    Where a loader gets positions' legal-threat labels, to `plies` plies of play:
      * the labels database reach_labeler.py fills (db_path), for every position it holds at least that deep;
      * for any other position, with compute set and the compiled search built (piece_reach.USING_C), the
        search itself: about 0.1 ms a position at 2 plies, 2 ms at 3. The Python search is never run here: at
        70 ms to seconds a position it would stall training;
      * failing both, the position goes without a label and whatever is graded against threats leaves it out.
    rollout_steps: the positions after this many of a sample's first rollout moves get labels too (the
    labeller labels reach_labeler.ROLLOUT_PLIES of them); 0 when nothing judges those positions.
    branches: whether the positions on a sample's other branches (build_sample's `branches`) get labels as well,
    to the same depth; without it they go unlabelled and ungraded, and a sample costs the same searches as
    without branches.
    tree_labels: for a sample that is a random tree (build_sample's `tree`), how many of the tree's positions
    within rollout_steps plies of the start get a label, drawn evenly among them; the others go unlabelled and
    ungraded. -1: all of them. Each label past what the database holds is a search, so this is what a tree costs:
    3 is the cost of one line of play labelled to 3 plies.
    It can be pickled: each loader worker opens the database for itself.
    """

    def __init__(self, plies: int, db_path: Optional[str] = None, compute: bool = True, rollout_steps: int = 2,
                 branches: bool = False, tree_labels: int = -1):
        if plies < 0 or rollout_steps < 0:
            raise ValueError("need plies >= 0 and rollout_steps >= 0")
        if tree_labels < -1:
            raise ValueError("tree_labels must be -1 (every position in the window) or a number of positions")
        self.plies, self.db_path, self.compute, self.rollout_steps = int(plies), db_path, bool(compute), int(rollout_steps)
        self.branches = bool(branches)
        self.tree_labels = int(tree_labels)
        self._conn: Optional[sqlite3.Connection] = None
        self._looked = False

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_conn"], state["_looked"] = None, False     # the connection is each process's own
        return state

    @property
    def layers(self) -> int:
        return self.plies + 1

    @property
    def connection(self) -> Optional[sqlite3.Connection]:
        """The labels database, read-only, or None when there is none."""
        if not self._looked:
            self._looked = True
            if self.db_path and os.path.exists(self.db_path):
                self._conn = sqlite3.connect(pathlib.Path(self.db_path).resolve().as_uri() + "?mode=ro", uri=True)
        return self._conn

    @property
    def searches(self) -> bool:
        """Whether a position without a stored label is searched on the spot."""
        return self.compute and pr.USING_C

    def close(self) -> None:
        """Let go of the database (it is opened again when next needed)."""
        if self._conn is not None:
            self._conn.close()
        self._conn, self._looked = None, False

    def stored_samples(self, split: str, seed: int, epoch: int = 0) -> int:
        """
        How many samples at the start of a training run's order (this split, seed and epoch, default masks) the
        database holds labels for, deep enough and with the rollout positions this source asks for: the
        furthest any of the labeller's walks that fit has got.
        """
        conn, best = self.connection, 0
        if conn is None:
            return 0
        try:
            walks = conn.execute("SELECT walk, done FROM reach_progress").fetchall()
        except sqlite3.OperationalError:
            return 0
        for walk, done in walks:        # reach_labeler.walk_name: "<split> seed <s> epoch <e> rollout <r> threats <d>"
            words = walk.split()
            if (len(words) == 9 and words[0] == split and words[1:8:2] == ["seed", "epoch", "rollout", "threats"]
                    and int(words[2]) == seed and int(words[4]) == epoch and int(words[6]) >= self.rollout_steps
                    and int(words[8]) >= self.plies):
                best = max(best, int(done))
        return best

    def counts(self, fen: str) -> Tuple[Optional[np.ndarray], int]:
        """([plies + 1, 64, 64] counts by the board's real squares, where they came from), or (None, THREATS_NONE)."""
        conn = self.connection
        if conn is not None:
            try:
                row = conn.execute(f"SELECT depth, counts FROM {THREAT_TABLE} WHERE position = ?", (position_key(fen),)).fetchone()
            except sqlite3.OperationalError:        # a database from before the threat labels
                row = None
            if row is not None and row[0] >= self.plies:
                return pr.unpack_counts(row[1])[:self.layers], THREATS_STORED
        if self.searches:
            return pr.threat_counts(fen, self.plies), THREATS_COMPUTED
        return None, THREATS_NONE

    def of(self, fen: str, white_to_move: bool) -> PositionThreats:
        """The position's labels in its own frame (fen as fen_of writes it: what the labels are stored under)."""
        counts, origin = self.counts(fen)
        if counts is None:
            return self.none()
        return PositionThreats(*threat_cells(counts, white_to_move), origin, self.layers)

    def none(self) -> PositionThreats:
        """A position without a label: it keeps its row in a batch, and nothing of it is graded."""
        return PositionThreats(np.zeros(0, np.int32), np.zeros(0, np.float32), THREATS_NONE, self.layers)


@dataclass
class ThreatBatch:
    """
    The legal-threat labels of R positions, for the cells with a count above 0 (see PositionThreats):
      index    [M] each cell as ((row * layers + ply) * 64 + piece square) * 64 + target square
      value    [M] log(1 + count)
      origin   [R] THREATS_NONE (the position has no label: none of its cells are here, and nothing of it is
               to be graded), THREATS_STORED or THREATS_COMPUTED
      layers   plies + 1
    """
    index: torch.Tensor
    value: torch.Tensor
    origin: torch.Tensor
    layers: int

    @classmethod
    def pack(cls, items: Sequence[PositionThreats]) -> "ThreatBatch":
        layers = items[0].layers
        index = np.concatenate([row * layers * 4096 + item.codes.astype(np.int64) for row, item in enumerate(items)])
        return cls(torch.from_numpy(index), torch.from_numpy(np.concatenate([item.logs for item in items])),
                   torch.tensor([item.origin for item in items], dtype=torch.uint8), layers)

    def dense(self) -> torch.Tensor:
        """[R, layers, 64, 64] log(1 + count) at [row, ply, piece square, target square]; 0 where there is no threat."""
        rows = self.origin.numel()
        out = torch.zeros(rows * self.layers * 4096, dtype=self.value.dtype, device=self.value.device)
        out[self.index] = self.value
        return out.view(rows, self.layers, 64, 64)

    def _map(self, fn) -> "ThreatBatch":
        return ThreatBatch(fn(self.index), fn(self.value), fn(self.origin), self.layers)

    def to(self, device, non_blocking: bool = False) -> "ThreatBatch":
        return self._map(lambda t: t.to(device, non_blocking=non_blocking))

    def pin_memory(self) -> "ThreatBatch":
        return self._map(lambda t: t.pin_memory())


@dataclass
class NextPosition:
    """One move of a rollout and the position it leads to."""
    move: str
    next_fen: str
    from_square: int       # node index in the STARTING position's graph (that board's orientation, whoever moves)
    to_square: int         # likewise (the rook's square for castling)
    piece: int             # the python-chess type of the moving piece (the king, for castling)
    promotion: int         # 0, or the python-chess piece type promoted to
    flags: Tuple[bool, bool, bool]   # (is_castling, is_capture, is_en_passant)
    view: Optional[GraphView]        # the next position's graph; None when this step is not a target
    legal: List[int] = field(default_factory=list)   # the next position's legal moves, as JEPASample.legal lists
                                                     # the starting position's, in the NEXT position's own frame
                                                     # (its side to move at the bottom); only for target steps
    threats: Optional[PositionThreats] = None        # the next position's legal-threat labels, in its own frame:
                                                     # for the target steps a ThreatLabels covers, else None


@dataclass
class JEPASample:
    fen: str
    full: GraphView        # the whole board: what the target encoder sees
    context: GraphView     # the masked board: what the context encoder sees for masked-square prediction
    mask: torch.Tensor     # [64] bool, True on the masked squares
    rollout: List[NextPosition]   # up to rollout_steps moves; shorter when the game ends (mate or stalemate)
    siblings: List[NextPosition] = field(default_factory=list)   # other first moves from the same position
    legal: List[int] = field(default_factory=list)   # the position's legal moves, each as from * 64 + to in its
                                                     # graph's frame (the rook's square for castling; the
                                                     # promotions of one pawn move count once), sorted
    threats: Optional[PositionThreats] = None        # its legal-threat labels (None: the loader has no ThreatLabels)
    branches: List[List[NextPosition]] = field(default_factory=list)   # other lines of play from the same position:
                                                     # each starts with a first move of its own and goes on from there
    forks: List[Tuple[int, int]] = field(default_factory=list)   # where each branch leaves the tree, as (line, plies):
                                                     # the position `plies` plies from the start on that line (0: the
                                                     # rollout, b + 1: branches[b]); plies 0 is the starting position.
                                                     # Empty: every branch starts at the starting position

    @property
    def next(self) -> Optional[NextPosition]:
        """The first move of the rollout, or None when the position has no legal move."""
        return self.rollout[0] if self.rollout else None

    def starts(self) -> List[int]:
        """How many plies from the starting position each line of play begins: the rollout, then the branches."""
        return [0] + ([plies for _, plies in self.forks] if self.forks else [0] * len(self.branches))


@dataclass(frozen=True)
class RolloutTree:
    """
    A random tree of positions for each sample to predict, in place of one line of play (build_sample's `tree`).
    It grows one position at a time, up to `positions` of them. The first is one move from the starting position.
    Every one after it either goes one ply on from the position added last, or (with the sample's branch
    probability) BRANCHES: it is another move from a position a move was already played from (the starting
    position among them, each as likely as the next), a move nothing else was played with from there. So a
    branch always starts a new line of play, and a tree has one line more than it has branches: 1 + 9 times the
    probability, on average, for ten positions. branch_probability 0 gives one line of `positions` plies (the
    tallest tree), and 1 nothing but different first moves from the starting position (the widest).
    Where the rule cannot be followed: no position lies more than max_depth plies from the start, and a line that
    long (or one whose game is over) is not continued: the next position branches. When no position already moved
    from has a move left (the starting position of a wide tree with few legal moves), the end of one of the
    lines, any as likely as the next, goes one ply on, and later branches can start there too.

    per_sample: every sample draws its own branch probability, from a Beta distribution whose mean is
    branch_probability (Beta(2p, 2(1 - p)): at 0.5 it is even between 0 and 1, so a tree is about as likely to
    have one line as ten or any number between; nearer 0 most samples are single lines and a few are bushy).
    False: every sample uses the number itself.
    """
    positions: int
    max_depth: int
    branch_probability: float = 0.5
    per_sample: bool = True

    def __post_init__(self):
        if self.positions < 1 or self.max_depth < 1:
            raise ValueError("a rollout tree needs at least one position and a depth of at least 1")
        if not 0.0 <= self.branch_probability <= 1.0:
            raise ValueError("branch_probability must be between 0 and 1")

    def probability(self, rng: random.Random) -> float:
        """One sample's chance, at each position, of branching."""
        p = self.branch_probability
        if not self.per_sample or p <= 0.0 or p >= 1.0:
            return p
        return rng.betavariate(2.0 * p, 2.0 * (1.0 - p))


class _TreeNode:
    """A position of a tree being grown: its board, what can still be played from it, and where it sits."""
    __slots__ = ("board", "rooks", "free", "depth", "line", "step", "moved")

    def __init__(self, board, rooks, free, depth: int, line: int, step: Optional[NextPosition]):
        self.board, self.rooks = board, rooks
        self.free = free           # the legal moves not yet played from it (None: not listed yet)
        self.depth, self.line, self.step = depth, line, step
        self.moved = False         # whether a move was played from it: if not, it is the end of its line


def legal_codes(board: chess.Board, moves: Optional[Sequence[chess.Move]] = None) -> List[int]:
    """
    The board's legal moves (or `moves`, when they are already listed), each as from * 64 + to in the board's
    graph's frame (the side to move at the bottom; the rook's square for castling; the promotions of one
    pawn move count once), sorted.
    """
    orient = (lambda sq: sq) if board.turn == chess.WHITE else (lambda sq: sq ^ 56)
    return sorted({orient(m.from_square) * 64 + orient(m.to_square) for m in (board.legal_moves if moves is None else moves)})


def build_views(fen: str, mask: torch.Tensor) -> Tuple[GraphView, GraphView, chess.Board, Tuple[int, int, int, int]]:
    """
    The full graph of a position and its masked view (see the module docstring for the masking rules).
    Returns (full, context, board, castling rook squares).
    """
    board = chess.Board(fen, chess960=True)
    rook_squares = cg.castling_rook_squares_from_board(board)
    edges, x = cg.create_filled_chess_graphs(fen, rook_squares)
    full = GraphView.from_edge_lists(edges, x)

    context_x = x.clone()
    context_x[mask] = 0
    _clear_hidden_en_passant(context_x, mask)
    ctx_rooks = masked_castling_rook_squares(board, rook_squares, mask)
    context_edges = edges if ctx_rooks == rook_squares else cg.create_filled_chess_graphs(fen, ctx_rooks)[0]
    return full, GraphView.from_edge_lists(context_edges, context_x), board, rook_squares


def build_sample(fen: str, rng: random.Random, mask_config: MaskConfig = MaskConfig(),
                 mask: Optional[torch.Tensor] = None, rollout_steps: int = 1,
                 target_steps: Optional[Sequence[int]] = None, siblings: int = 1,
                 threats: Optional[ThreatLabels] = None, branches: Sequence[int] = (),
                 tree: Optional[RolloutTree] = None) -> JEPASample:
    """
    Everything one position contributes to a training step. fen should be normalized (normalize_fen);
    the cache already is. mask: use this mask instead of sampling one. rollout_steps: how many random
    legal moves to play from the position (fewer if the game ends first). target_steps: the steps
    (1 = the first move) whose positions get a graph, as prediction targets; None: every step.
    siblings: how many different first moves the position gets in all: the rollout's own, and
    siblings - 1 other legal moves drawn without repeats (fewer when the position has fewer moves),
    each with its position as a target when step 1 is one. A target step also lists the legal moves of
    the position it leads to. threats: where to get legal-threat labels: the position's own, and those of the
    positions its first threats.rollout_steps target steps lead to.
    branches: other lines of play from the same position, one for each number given: a first move no other
    line starts with, then random legal moves up to that many plies in all (never more than rollout_steps;
    fewer branches when the position has too few moves, a shorter one when its game ends). Their positions are
    targets at the same steps as the rollout's. They carry legal-threat labels only when threats.branches is
    set; otherwise they are marked unlabelled, and only the rollout's own positions are graded on threats.
    tree: the sample's positions to predict are a random tree instead (see RolloutTree), in place of the rollout,
    the siblings and the branches: its first line of play is returned as the rollout, the others as branches,
    with `forks` saying where each one leaves the tree. The tree is always grown whole, to tree.max_depth; what
    lies more than rollout_steps plies from the start is then left out, so a tree cut short by the curriculum
    is the full tree's upper part. Legal-threat labels: the tree and the positions that get one are chosen
    first (threats.tree_labels of those within threats.rollout_steps plies of the start, drawn evenly; the
    others are marked unlabelled), and only then are the labels fetched, the deepest positions first and the
    starting position last.

    The random draws come in a fixed order (mask, then move 1, move 2, ..., then the sibling moves, then the
    branches one after the other), so for a given rng the mask and the rollout's moves are the same whatever
    rollout_steps, siblings and branches are. (With a tree: mask, the sample's branch probability, the tree
    position by position, the positions to label; the same whatever rollout_steps is.)
    """
    if tree is not None and (siblings > 1 or branches):
        raise ValueError("a random tree takes the place of the sibling moves and the branches: give one or the other")
    if mask is None:
        mask = sample_mask(rng, mask_config)
    full, context, board, rook_squares = build_views(fen, mask)

    # Every move is described in the starting position's frame (side to move at the bottom), so a model
    # rolling the moves forward never needs the intermediate positions' graphs, only their targets.
    orient = (lambda sq: sq) if board.turn == chess.WHITE else (lambda sq: sq ^ 56)
    rollout: List[NextPosition] = []
    targets = None if target_steps is None else set(target_steps)

    def play(current: chess.Board, move: chess.Move, rooks, k: int, labelled: bool = True, built: bool = True):
        """Move k, played from `current`: its NextPosition, the board and the castling rook squares after
        it, and that board's legal moves when the step is a target (else None: not listed yet). labelled
        False: where the position would get a legal-threat label it is marked as having none. built False:
        the position is no target whatever its step (no graph, no legal moves, no label)."""
        t = cg.move_transition(current, move, rooks)
        after = current.copy(stack=False)
        after.push(move)
        view, after_moves, after_threats = None, None, None
        if built and (targets is None or k in targets):
            view = GraphView.from_edge_lists(*cg.create_filled_chess_graphs(t.next_fen, t.next_castling_rook_squares))
            after_moves = list(after.legal_moves)
            if threats is not None and k <= threats.rollout_steps:
                after_threats = threats.of(fen_of(after), after.turn == chess.WHITE) if labelled else threats.none()
        step = NextPosition(t.move, t.next_fen, orient(move.from_square), orient(move.to_square),
                            current.piece_type_at(move.from_square), t.promotion,
                            (t.is_castling, t.is_capture, t.is_en_passant), view,
                            legal_codes(after, after_moves) if after_moves is not None else [], after_threats)
        return step, after, t.next_castling_rook_squares, after_moves

    current, current_rooks = board, rook_squares
    first_moves = list(board.legal_moves)
    legal = legal_codes(board, first_moves)
    if tree is not None:
        # ---- a random tree: grown whole, cut to rollout_steps plies, then labelled ----
        chance = tree.probability(rng)
        nodes = [_TreeNode(board, rook_squares, list(first_moves), 0, 0, None)]     # the starting position first
        grown: List[List[_TreeNode]] = []              # the tree's lines of play, in the order they were started
        left: List[Tuple[int, int]] = []               # where each one leaves the tree: (line, plies from the start)

        def open_(node: _TreeNode) -> bool:
            """Whether another move can be played from the position."""
            if node.depth >= tree.max_depth:
                return False
            if node.free is None:
                node.free = list(node.board.legal_moves)
            return bool(node.free)

        tip = nodes[0]
        for _ in range(tree.positions):
            fork = len(nodes) > 1 and rng.random() < chance
            source = tip if not fork and open_(tip) else None
            if source is None:                         # a branch (also when the current line cannot go on): another
                pool = [node for node in nodes if node.moved and open_(node)]   # move from a position moved from ...
                if not pool:                           # ... or, when none has a move left, the end of a line goes on
                    pool = [node for node in nodes if not node.moved and open_(node)]
                source = rng.choice(pool) if pool else None
            if source is None:
                break                                  # every game in the tree is over, or every line at full depth
            move = source.free.pop(rng.randrange(len(source.free)))
            k = source.depth + 1
            step, after, after_rooks, after_moves = play(source.board, move, source.rooks, k, labelled=False,
                                                         built=k <= rollout_steps)
            if source.depth > 0 and not source.moved:  # the end of a line: the line goes on
                line = source.line
            else:                                      # a position already moved from, or the starting one: a new line
                line = len(grown)
                grown.append([])
                left.append((source.line, source.depth))
            source.moved = True
            node = _TreeNode(after, after_rooks, after_moves, k, line, step)
            grown[line].append(node)
            nodes.append(node)
            tip = node
        if threats is not None:
            # The positions to label, chosen on the whole tree (so the choice does not depend on rollout_steps);
            # then the labels, deepest first. One that the cut leaves out keeps its draw and is not searched.
            window = [node for node in nodes[1:] if node.depth <= threats.rollout_steps
                      and (targets is None or node.depth in targets)]
            wanted = threats.tree_labels
            chosen = window if wanted < 0 or wanted >= len(window) else rng.sample(window, wanted)
            for node in sorted(chosen, key=lambda node: -node.depth):
                if node.depth <= rollout_steps:
                    node.step.threats = threats.of(fen_of(node.board), node.board.turn == chess.WHITE)
        lines, forks, renumbered = [], [], {}
        for number, (line, (from_line, plies)) in enumerate(zip(grown, left)):
            line = [node.step for node in line if node.depth <= rollout_steps]
            if line:                                   # (a line that starts below the cut is left out whole)
                renumbered[number] = len(lines)
                lines.append(line)
                forks.append((renumbered[from_line] if plies > 0 else 0, plies))
        own_threats = threats.of(fen, board.turn == chess.WHITE) if threats is not None else None
        return JEPASample(fen, full, context, mask, lines[0] if lines else [], [], legal, own_threats, lines[1:], forks[1:])
    other_first_moves: List[chess.Move] = []
    moves: Optional[List[chess.Move]] = first_moves
    for k in range(1, rollout_steps + 1):
        if moves is None:
            moves = list(current.legal_moves)
        if not moves:
            break
        move = rng.choice(moves)
        if k == 1:
            other_first_moves = [m for m in moves if m != move]
        step, current, current_rooks, moves = play(current, move, current_rooks, k)
        rollout.append(step)
    extra: List[NextPosition] = []
    sibling_moves: List[chess.Move] = []
    if siblings > 1:
        sibling_moves = rng.sample(other_first_moves, min(siblings - 1, len(other_first_moves)))
        extra = [play(board, move, rook_squares, 1)[0] for move in sibling_moves]
    lines: List[List[NextPosition]] = []
    if branches and rollout:
        free = [m for m in other_first_moves if m not in sibling_moves]
        labelled = threats is not None and threats.branches
        for length, move in zip(branches, rng.sample(free, min(len(branches), len(free)))):
            step, current, current_rooks, moves = play(board, move, rook_squares, 1, labelled)
            line = [step]
            for k in range(2, min(int(length), rollout_steps) + 1):
                if moves is None:
                    moves = list(current.legal_moves)
                if not moves:
                    break
                step, current, current_rooks, moves = play(current, rng.choice(moves), current_rooks, k, labelled)
                line.append(step)
            lines.append(line)
    own_threats = threats.of(fen, board.turn == chess.WHITE) if threats is not None else None
    return JEPASample(fen, full, context, mask, rollout, extra, legal, own_threats, lines)


# ##### ##### ##### ##### #####
#       Batches


@dataclass
class GraphBatch:
    """Several chess graphs as one disconnected graph, the PyTorch Geometric way."""
    x: torch.Tensor            # [B*64, F]
    edge_index: torch.Tensor   # [2, E]
    edge_attr: torch.Tensor    # [E, NUM_EDGE_TYPES] multi-hot relation types, one edge per square pair
    batch: torch.Tensor        # [B*64] which graph each node belongs to
    num_graphs: int

    def to(self, device, non_blocking: bool = False) -> "GraphBatch":
        return GraphBatch(self.x.to(device, non_blocking=non_blocking),
                          self.edge_index.to(device, non_blocking=non_blocking),
                          self.edge_attr.to(device, non_blocking=non_blocking),
                          self.batch.to(device, non_blocking=non_blocking), self.num_graphs)


def pack_views(views: Sequence[GraphView]) -> GraphBatch:
    n = views[0].x.size(0)
    offsets = torch.arange(len(views)) * n
    x = torch.cat([v.x for v in views])
    edge_index = torch.cat([v.edge_index + off for v, off in zip(views, offsets.tolist())], dim=1)
    edge_attr = torch.cat([v.edge_attr for v in views])
    batch = torch.arange(len(views)).repeat_interleave(n)
    return GraphBatch(x, edge_index, edge_attr, batch, len(views))


@dataclass
class CompactGraphs:
    """
    Several chess graphs in the form a loader hands them over in: what pack_views makes, without what every
    graph repeats. Every chess graph has the same edges (one per square pair that a queen or a knight joins,
    and a self-loop per square), and all their edge features but a few are the same too (they say how two
    squares lie; only the castling flags depend on the position), yet those two tensors are 98% of a
    GraphBatch's 106 kB a graph. A batch with ten-move rollouts holds some 3,000 graphs, and a loader keeps
    dozens of batches ready, each once in the workers' shared memory and once pinned: tens of GB of the same
    numbers. Here the edges are kept once, the edge features once (the first graph's) with a list of where
    the other graphs differ, and the 0 / 1 values as bytes: under 1 kB a graph.

      x           [B*64, F] uint8
      edge_index  [2, E] int16: one graph's edges, with its own node numbers 0..63
      edge_attr   [E, T] uint8: the first graph's edge features
      changed     [M] int32: every edge feature of any graph that differs from the first graph's, as
                  (graph * E + edge) * T + column
      value       [M] uint8: what it is instead
    to(device) moves these and expands them there into the GraphBatch pack_views would have made (the same
    values, types and order), so whatever reads a batch after moving it sees no difference.
    """
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    changed: torch.Tensor
    value: torch.Tensor
    num_graphs: int

    def expand(self) -> GraphBatch:
        """The GraphBatch these graphs are, on the device they are on."""
        B, E = self.num_graphs, self.edge_index.size(1)
        n = self.x.size(0) // B
        graph = torch.arange(B, device=self.x.device)
        edge_index = self.edge_index.long().repeat(1, B) + (graph * n).repeat_interleave(E)
        edge_attr = self.edge_attr.float().repeat(B, 1)
        edge_attr.view(-1)[self.changed.long()] = self.value.float()
        return GraphBatch(self.x.float(), edge_index, edge_attr, graph.repeat_interleave(n), B)

    def _map(self, fn) -> "CompactGraphs":
        return CompactGraphs(fn(self.x), fn(self.edge_index), fn(self.edge_attr), fn(self.changed), fn(self.value),
                             self.num_graphs)

    def to(self, device, non_blocking: bool = False) -> GraphBatch:
        return self._map(lambda t: t.to(device, non_blocking=non_blocking)).expand()

    def pin_memory(self) -> "CompactGraphs":
        return self._map(lambda t: t.pin_memory())


def pack_views_compact(views: Sequence[GraphView]):
    """
    pack_views(views) as CompactGraphs. Should the views not all have the same edges, or hold values that are
    not whole numbers a byte holds, the plain GraphBatch is returned instead: nothing is assumed about the
    graphs that is not checked here.
    """
    first = views[0]
    if any(v.edge_index.shape != first.edge_index.shape or not torch.equal(v.edge_index, first.edge_index)
           or v.edge_attr.shape != first.edge_attr.shape for v in views[1:]) or int(first.edge_index.max()) > 32767:
        return pack_views(views)
    x = torch.cat([v.x for v in views])
    attr = torch.stack([v.edge_attr for v in views])
    x8, attr8 = x.to(torch.uint8), attr.to(torch.uint8)
    if not (torch.equal(x8.to(x.dtype), x) and torch.equal(attr8.to(attr.dtype), attr)) \
            or x.dtype != torch.float32 or attr.dtype != torch.float32 or attr8.numel() >= 2 ** 31:
        return pack_views(views)
    changed = (attr8 != attr8[0]).view(-1).nonzero().flatten()
    return CompactGraphs(x8, first.edge_index.to(torch.int16), attr8[0].clone(), changed.to(torch.int32),
                         attr8.view(-1)[changed], len(views))


@dataclass
class RolloutStep:
    """
    Move k of the rollouts in a batch, for the B_k positions whose rollout reaches it (B_k shrinks when
    games end). Move 1 may carry more rows after those: the positions' sibling moves (other first moves
    from the same position, see build_sample), which no later move continues from. With branches or random
    trees a step holds every position that many plies from the start, several a sample or none.
      graphs     GraphBatch of the positions after move k (the targets); None when move k is not a target step
      index      [B_k] which of the batch's B positions each row belongs to
      parent     [B_k] the row each one continues from: for move 1 an index into the B positions, for
                 move k > 1 a row of move k - 1
      move_from, move_to   [B_k] the move's squares as node indices into full / context (b*64 + square,
                 in the starting position's frame)
      promotion  [B_k] 0, or the piece type promoted to
      flags      [B_k, 3] (is_castling, is_capture, is_en_passant) as floats
      piece      [B_k] the moving piece's type (python-chess: 1 pawn ... 6 king)
      legal      [M] the legal moves of the positions after move k, each as row * 4096 + from * 64 + to (row:
                 which of the B_k rows; squares of that position's own graph); None when move k is not a
                 target step, or for a step put together without them
      threats    the legal-threat labels of the positions after move k (a ThreatBatch over the B_k rows, each
                 position in its own frame); None unless the loader has a ThreatLabels that covers this step
    """
    graphs: Optional[GraphBatch]
    index: torch.Tensor
    parent: torch.Tensor
    move_from: torch.Tensor
    move_to: torch.Tensor
    promotion: torch.Tensor
    flags: torch.Tensor
    piece: torch.Tensor
    legal: Optional[torch.Tensor] = None
    threats: Optional[ThreatBatch] = None

    def _map(self, fn, graph_fn) -> "RolloutStep":
        graphs = graph_fn(self.graphs) if self.graphs is not None else None
        return RolloutStep(graphs, fn(self.index), fn(self.parent), fn(self.move_from),
                           fn(self.move_to), fn(self.promotion), fn(self.flags), fn(self.piece),
                           fn(self.legal) if self.legal is not None else None,
                           self.threats._map(fn) if self.threats is not None else None)

    def to(self, device, non_blocking: bool = False) -> "RolloutStep":
        return self._map(lambda t: t.to(device, non_blocking=non_blocking), lambda g: g.to(device, non_blocking))

    def pin_memory(self) -> "RolloutStep":
        return self._map(lambda t: t.pin_memory(), _pin_graphs)


def _pin_graphs(g):
    if isinstance(g, CompactGraphs):
        return g.pin_memory()
    return GraphBatch(g.x.pin_memory(), g.edge_index.pin_memory(), g.edge_attr.pin_memory(), g.batch.pin_memory(),
                      g.num_graphs)


@dataclass
class JEPABatch:
    """
    A training batch of B positions.
      full, context     GraphBatch of all B positions (whole board / masked board)
      mask              [B*64] bool, aligned with the nodes of full and context
      rollout           one RolloutStep per move ahead (empty when no position has a legal move)
      fens, moves       for inspection (moves: each position's rollout moves, in UCI)
      legal             [M] every position's legal moves, each as b * 4096 + from * 64 + to (squares of
                        full / context's graphs); None for a batch put together without them
      threats           the B positions' legal-threat labels (a ThreatBatch); None unless the loader has a
                        ThreatLabels
    next, next_index, move_from, move_to, promotion and move_flags are the first move's, as before rollouts.
    """
    full: GraphBatch
    context: GraphBatch
    mask: torch.Tensor
    rollout: List[RolloutStep]
    fens: List[str] = field(default_factory=list)
    moves: List[List[str]] = field(default_factory=list)
    legal: Optional[torch.Tensor] = None
    threats: Optional[ThreatBatch] = None

    @property
    def num_graphs(self) -> int:
        return self.full.num_graphs

    def _first(self, name: str, empty_shape=(0,), dtype=torch.long) -> torch.Tensor:
        if self.rollout:
            return getattr(self.rollout[0], name)
        return torch.zeros(empty_shape, dtype=dtype, device=self.mask.device)

    @property
    def next(self) -> Optional[GraphBatch]:
        return self.rollout[0].graphs if self.rollout else None

    @property
    def next_index(self) -> torch.Tensor:
        return self._first("index")

    @property
    def move_from(self) -> torch.Tensor:
        return self._first("move_from")

    @property
    def move_to(self) -> torch.Tensor:
        return self._first("move_to")

    @property
    def promotion(self) -> torch.Tensor:
        return self._first("promotion")

    @property
    def move_flags(self) -> torch.Tensor:
        return self._first("flags", (0, 3), torch.float32)

    def to(self, device, non_blocking: bool = False) -> "JEPABatch":
        return JEPABatch(self.full.to(device, non_blocking), self.context.to(device, non_blocking),
                         self.mask.to(device, non_blocking=non_blocking),
                         [step.to(device, non_blocking) for step in self.rollout], self.fens, self.moves,
                         self.legal.to(device, non_blocking=non_blocking) if self.legal is not None else None,
                         self.threats.to(device, non_blocking) if self.threats is not None else None)

    def pin_memory(self) -> "JEPABatch":
        return JEPABatch(_pin_graphs(self.full), _pin_graphs(self.context), self.mask.pin_memory(),
                         [step.pin_memory() for step in self.rollout], self.fens, self.moves,
                         self.legal.pin_memory() if self.legal is not None else None,
                         self.threats.pin_memory() if self.threats is not None else None)


def collate_jepa(samples: Sequence[JEPASample], compact: bool = False) -> JEPABatch:
    """
    compact: the batch's graphs as CompactGraphs (see there), for handing between processes and to the GPU;
    batch.to(device) then gives the same batch as without it. Before that its graphs are not GraphBatches.
    """
    pack = pack_views_compact if compact else pack_views
    steps: List[RolloutStep] = []
    # A step's rows: the rollouts' own moves first, then (step 1 only) the sibling moves, then the branches',
    # so the rows a rollout continues from are where they are without siblings and branches. A row is known by
    # (its sample, its line of play): line 0 is the rollout, 1, 2, ... the branches. A branch that leaves the
    # tree below the starting position (JEPASample.forks) has its first row at the step after the position it
    # leaves from, and that row continues from the row of the line it leaves.
    previous: Dict[Tuple[int, int], int] = {}
    starts = [s.starts() for s in samples]
    depth = max((max([len(s.rollout)] + [start + len(line) for start, line in zip(begin[1:], s.branches)])
                 for s, begin in zip(samples, starts)), default=0)
    for k in range(depth):
        rows = [(i, 0, s.rollout[k]) for i, s in enumerate(samples) if len(s.rollout) > k]
        if k == 0:
            rows += [(i, -1, m) for i, s in enumerate(samples) for m in s.siblings]
        rows += [(i, b + 1, line[k - starts[i][b + 1]]) for i, s in enumerate(samples) for b, line in enumerate(s.branches)
                 if 0 <= k - starts[i][b + 1] < len(line)]
        moves = [m for _, _, m in rows]
        index = torch.tensor([i for i, _, _ in rows], dtype=torch.long)
        # (a line's first row below the starting position: the row of the line it leaves, one step up)
        parent = index.clone() if k == 0 else torch.tensor(
            [previous[i, samples[i].forks[line - 1][0] if line > 0 and k == starts[i][line] else line]
             for i, line, _ in rows], dtype=torch.long)
        steps.append(RolloutStep(
            graphs=pack([m.view for m in moves]) if moves[0].view is not None else None,
            index=index,
            parent=parent,
            move_from=index * 64 + torch.tensor([m.from_square for m in moves], dtype=torch.long),
            move_to=index * 64 + torch.tensor([m.to_square for m in moves], dtype=torch.long),
            promotion=torch.tensor([m.promotion for m in moves], dtype=torch.long),
            flags=torch.tensor([m.flags for m in moves], dtype=torch.float32).reshape(-1, 3),
            piece=torch.tensor([m.piece for m in moves], dtype=torch.long),
            legal=torch.tensor([row * 4096 + code for row, m in enumerate(moves) for code in m.legal],
                               dtype=torch.long) if moves[0].view is not None else None,
            threats=ThreatBatch.pack([m.threats for m in moves]) if moves[0].threats is not None else None,
        ))
        previous = {(i, line): row for row, (i, line, _) in enumerate(rows) if line >= 0}
    return JEPABatch(
        full=pack([s.full for s in samples]),
        context=pack([s.context for s in samples]),
        mask=torch.cat([s.mask for s in samples]),
        rollout=steps,
        fens=[s.fen for s in samples],
        moves=[[m.move for m in s.rollout] for s in samples],
        legal=torch.tensor([b * 4096 + code for b, s in enumerate(samples) for code in s.legal], dtype=torch.long),
        threats=ThreatBatch.pack([s.threats for s in samples]) if samples[0].threats is not None else None,
    )


# ##### ##### ##### ##### #####
#       Dataset and loader


class PositionDataset(Dataset):
    """
    The positions of one split, each turned into a JEPASample on demand. The positions file is opened
    memory-mapped in each worker, so workers share it through the OS page cache instead of copying it.
    indices: use only these positions of the split (e.g. a subset for small runs).
    """

    def __init__(self, cache_dir: str, split: str, mask_config: MaskConfig = MaskConfig(), seed: int = 0,
                 indices: Optional[Sequence[int]] = None):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        self.path = os.path.join(cache_dir, f"positions_{split}.npy")
        self.mask_config = mask_config
        self.seed = int(seed)
        self.epoch = 0
        self.rollout_steps = 1
        self.rollout_targets: Optional[List[int]] = None     # None: every step is a target
        self.siblings = 1                                     # different first moves per position (build_sample)
        self.branches: Tuple[int, ...] = ()                   # other lines of play per position, by length (build_sample)
        self.tree: Optional[RolloutTree] = None               # a random tree per position instead (build_sample)
        self.threats: Optional[ThreatLabels] = None           # where legal-threat labels come from (None: no labels)
        self._positions: Optional[np.ndarray] = None
        total = len(np.load(self.path, mmap_mode="r"))
        self.indices = None if indices is None else np.asarray(indices, dtype=np.int64)
        self._len = total if self.indices is None else len(self.indices)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_positions"] = None        # reopened in each worker, never pickled
        return state

    @property
    def positions(self) -> np.ndarray:
        if self._positions is None:
            self._positions = np.load(self.path, mmap_mode="r")
        return self._positions

    def __len__(self) -> int:
        return self._len

    def fen(self, i: int) -> str:
        j = int(self.indices[i]) if self.indices is not None else i
        return self.positions[j].decode("utf-8")

    def rng_for(self, i: int) -> random.Random:
        return random.Random((self.seed * 1_000_003 + self.epoch) * 10_000_019 + i)

    def __getitem__(self, i: int) -> JEPASample:
        return build_sample(self.fen(i), self.rng_for(i), self.mask_config, rollout_steps=self.rollout_steps,
                            target_steps=self.rollout_targets, siblings=self.siblings, threats=self.threats,
                            branches=self.branches, tree=self.tree)


class _EpochShuffle(Sampler):
    """A shuffled order that depends only on (seed, epoch), starting `start` positions into it."""

    def __init__(self, dataset: PositionDataset, shuffle: bool):
        self.dataset, self.shuffle = dataset, shuffle
        self.start = 0

    def __len__(self) -> int:
        return max(0, len(self.dataset) - self.start)

    def __iter__(self) -> Iterator[int]:
        if not self.shuffle:
            yield from range(self.start, len(self.dataset))
            return
        g = torch.Generator().manual_seed(self.dataset.seed * 7919 + self.dataset.epoch)
        # The permutation stays a tensor (8 bytes per position) and is handed out a million at a time:
        # as one Python list it would cost several GB for a dataset of a hundred million positions.
        order = torch.randperm(len(self.dataset), generator=g)
        for start in range(self.start, order.numel(), 1_000_000):
            yield from order[start:start + 1_000_000].tolist()


class JEPALoader:
    """
    Batches of JEPASamples from one split, prepared by worker processes. Call set_epoch(e) before
    each epoch: the order, masks and moves then depend only on (seed, epoch). threats: a ThreatLabels, for
    batches that carry legal-threat labels. compact: the batches' graphs come as CompactGraphs (a fraction of
    the size to hand over and to keep ready; batch.to(device) gives the same batch either way).
    tree: every position's moves to predict are a random tree (a RolloutTree) instead of a rollout with
    siblings and branches; set_rollout_steps then says how many plies of each tree the batches keep.
    A loader keeps prefetch_factor batches ready per worker, each held twice with pin_memory (once in the
    workers' shared memory, once pinned): with long rollouts and without compact that is 0.4 GB a batch.
    """

    def __init__(self, cache_dir: str, split: str, batch_size: int, *, num_workers: int = 4,
                 mask_config: MaskConfig = MaskConfig(), seed: int = 0, shuffle: bool = True,
                 drop_last: bool = False, indices: Optional[Sequence[int]] = None, pin_memory: bool = False,
                 prefetch_factor: int = 4, siblings: int = 1, threats: Optional[ThreatLabels] = None,
                 compact: bool = False, branches: Sequence[int] = (), tree: Optional[RolloutTree] = None):
        self.dataset = PositionDataset(cache_dir, split, mask_config, seed, indices)
        self.dataset.siblings = int(siblings)
        self.dataset.branches = tuple(int(length) for length in branches)
        self.dataset.tree = tree
        self.dataset.threats = threats
        self.sampler = _EpochShuffle(self.dataset, shuffle)
        self.loader_kwargs = dict(batch_size=batch_size, sampler=self.sampler, num_workers=num_workers,
                                  collate_fn=functools.partial(collate_jepa, compact=True) if compact
                                  else collate_jepa, drop_last=drop_last, pin_memory=pin_memory)
        if num_workers > 0:
            self.loader_kwargs["prefetch_factor"] = prefetch_factor

    def set_epoch(self, epoch: int) -> None:
        """Start epoch `epoch` from its beginning: a new order, new masks and new moves."""
        self.dataset.epoch = int(epoch)
        self.sampler.start = 0

    def set_rollout_steps(self, steps: int, targets: Optional[Sequence[int]] = None) -> None:
        """
        How many moves ahead each sample's rollout goes, and which of its steps get a graph as a target
        (None: every step). Takes effect for the next iterator.
        """
        self.dataset.rollout_steps = int(steps)
        self.dataset.rollout_targets = None if targets is None else sorted(int(k) for k in targets)

    def resume_at(self, positions_into_epoch: int) -> None:
        """Make the next iterator continue the current epoch after this many positions, without repeats."""
        self.sampler.start = int(positions_into_epoch)

    def __len__(self) -> int:
        bs = self.loader_kwargs["batch_size"]
        n = len(self.dataset)
        return n // bs if self.loader_kwargs["drop_last"] else -(-n // bs)

    def __iter__(self) -> Iterator[JEPABatch]:
        # A fresh DataLoader each time, so the workers see the current epoch, rollout length and start
        return iter(DataLoader(self.dataset, **self.loader_kwargs))


# ##### ##### ##### ##### #####
#       Command line: build the cache, measure throughput


def _benchmark(cache_dir: str, split: str, batch_size: int, workers: Sequence[int], n_batches: int) -> None:
    for nw in workers:
        loader = JEPALoader(cache_dir, split, batch_size, num_workers=nw, seed=0)
        it = iter(loader)
        next(it)                     # worker start-up is not part of the steady state
        t = time.perf_counter()
        for _ in range(n_batches):
            next(it)
        dt = time.perf_counter() - t
        print(f"{nw} workers: {n_batches * batch_size / dt:8.0f} positions/s  ({1000 * dt / n_batches:.1f} ms per batch of {batch_size})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="build the position cache from the database or a FEN file")
    source = b.add_mutually_exclusive_group()
    source.add_argument("--db", default=None, help=f"SQLite database (default {DEFAULT_DB})")
    source.add_argument("--fens", default=None, help="text file with one FEN per line")
    b.add_argument("--table", default=TABLE, help=f'database table (default "{TABLE}"; '
                                                   'the self-supervised positions are in "ssl_positions")')
    b.add_argument("--out", default=DEFAULT_CACHE_DIR)
    b.add_argument("--val", type=float, default=0.01)
    b.add_argument("--test", type=float, default=0.01)
    b.add_argument("--limit", type=int, default=None)
    b.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)),
                   help="processes normalizing positions")
    m = sub.add_parser("bench", help="measure how many positions per second the loader prepares")
    m.add_argument("--cache", default=DEFAULT_CACHE_DIR)
    m.add_argument("--split", default="train")
    m.add_argument("--batch-size", type=int, default=256)
    m.add_argument("--workers", type=int, nargs="+", default=[0, 2, 4, 8])
    m.add_argument("--batches", type=int, default=20)
    args = parser.parse_args()
    if args.command == "build" and args.fens:
        build_position_cache_from_file(args.fens, args.out, args.val, args.test, workers=args.workers)
    elif args.command == "build":
        build_position_cache(args.db or DEFAULT_DB, args.out, args.val, args.test, args.limit, table=args.table,
                             workers=args.workers)
    else:
        _benchmark(args.cache, args.split, args.batch_size, args.workers, args.batches)
