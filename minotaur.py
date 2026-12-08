"""
Minotaur: a player that reads one vector for a position and names a move.

What it is given
    One vector for the position, seen from the side to move (that side at the bottom, as Labyrinth sees every
    position). It comes from an `inputs` object, one of two:

      BoardInput      the board itself, written out: for each of the 64 squares, which of the 14 things
                      Labyrinth's position decoder tells apart stands on it (one-hot), and the four castling
                      rights. The baseline: everything the position holds, nothing made explicit.
      LabyrinthInput  a frozen Labyrinth encoder's z.

    Nothing else: no square tokens, no list of legal moves, no mask on what it may answer.

What it does with it
    A recurrent cell refines a hidden state on the SAME position, step after step, and halts when a step no
    longer changes the state (or after think_max steps), each position on its own count. From the final state
    it names a move as two choices among the 64 squares of its frame: the square a piece leaves, then the
    square it goes to (castling is the king to its own rook's square, as in Labyrinth's graphs), and, when the
    move is a pawn reaching the last rank, a third choice among the four pieces it can become. By default the
    second choice is made knowing the first (to_given_from): two separate choices cannot hold "this piece
    there OR that piece elsewhere" without also giving weight to the two mixed-up moves, which are mostly
    against the rules. to_given_from False makes the two choices separately.

How it learns
    Only from results. Self-play, both sides played by the same network, from given starting positions; a
    GROUP of games from each (PlayConfig.group). A move the rules do not allow loses the game on the spot;
    checkmate wins it; stalemate, bare material, the fifty-move rule and a position repeated three times
    draw it (so does a game still going after max_plies plies, which is counted apart). There is no value
    function: a game is judged against the mean result of its own group (group-relative advantages, as in
    GRPO), from the side that moved first; every move of a game takes the game's advantage, with the sign of
    the side that made it. A group whose games all end alike teaches nothing.

    That last point makes a second term necessary: a bonus on the entropy of the player's choices (GRPO's
    penalty for straying from a reference player, the reference here being the player that knows nothing and
    chooses evenly). Without it the player settles within a hundred updates on ONE move that it names in
    every position; from then on the games of a group are copies of each other and nothing more is learned.
    The bonus keeps the choices broad enough for the games of a group to differ, and so it also sets how
    often the player tries a move outside the ones it knows, most of which are against the rules.

train_minotaur.py runs it.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import chess
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import labyrinth_data as ld
import labyrinth_jepa_encoder as lje

PROMOTIONS = (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)     # the third choice, in this order
BOARD_DIM = 64 * lje.SQUARE_CLASSES + 4

# How a game can end
ENDS = ("illegal move", "checkmate", "stalemate", "bare material", "fifty-move rule", "repetition", "still going")
ILLEGAL, CHECKMATE, STALEMATE, MATERIAL, FIFTY, REPETITION, CAP = range(len(ENDS))


# ##### ##### ##### ##### #####
#       The rules: moves named by two squares, and how a game ends


def named_move(board: chess.Board, from_square: int, to_square: int, promotion: int = 0) -> Tuple[Optional[chess.Move], bool]:
    """
    The move two squares name on `board` (which must be in Chess960 mode, as every board here is), and whether
    the promotion choice counted. The squares are in the side to move's frame (a1 = 0, that side at the
    bottom); castling is the king to its own rook's square; `promotion` (0-3: queen, rook, bishop, knight) says
    what a pawn reaching the last rank becomes and is ignored otherwise. None when the rules do not allow it.
    """
    flip = 0 if board.turn == chess.WHITE else 56
    a, b = from_square ^ flip, to_square ^ flip
    if a == b:
        return None, False
    promotes = board.piece_type_at(a) == chess.PAWN and chess.square_rank(b) in (0, 7)
    move = chess.Move(a, b, promotion=PROMOTIONS[promotion] if promotes else None)
    if board.is_legal(move):
        return move, promotes
    return None, False


def ending(board: chess.Board) -> Optional[int]:
    """How the game on `board` has ended for the side now to move (one of ENDS), or None while it goes on."""
    if board.is_checkmate():
        return CHECKMATE
    if board.is_stalemate():
        return STALEMATE
    if board.is_insufficient_material():
        return MATERIAL
    if board.is_fifty_moves():
        return FIFTY
    if board.is_repetition(3):
        return REPETITION
    return None


# ##### ##### ##### ##### #####
#       Inputs: the position as one vector


def square_classes_of(board: chess.Board) -> np.ndarray:
    """
    [64] what stands on each square in the side to move's frame, numbered as lje.square_classes numbers it:
    0 nothing; 1-6 the side to move's pawn, knight, bishop, rook, queen, king; 7-12 the other side's; 13 the en
    passant square (written whenever a pawn could capture there, pins ignored: the X-FEN rule the graphs use).
    """
    flip = 0 if board.turn == chess.WHITE else 56
    classes = np.zeros(64, dtype=np.int64)
    for square, piece in board.piece_map().items():
        classes[square ^ flip] = piece.piece_type + (0 if piece.color == board.turn else 6)
    if board.ep_square is not None and board.has_pseudo_legal_en_passant():
        classes[board.ep_square ^ flip] = lje.SQUARE_CLASSES - 1
    return classes


def castling_rights_of(board: chess.Board) -> np.ndarray:
    """[4] may the side to move still castle with its a-side rook, with its h-side rook; may the other side."""
    us, them = board.turn, not board.turn
    return np.array([board.has_queenside_castling_rights(us), board.has_kingside_castling_rights(us),
                     board.has_queenside_castling_rights(them), board.has_kingside_castling_rights(them)], dtype=np.float32)


class BoardInput:
    """The board itself as the vector: 64 squares x 14 classes, one-hot, and the four castling rights."""

    name = "board"
    dim = BOARD_DIM

    def __init__(self, device):
        self.device = torch.device(device)

    def __call__(self, boards: Sequence[chess.Board]) -> torch.Tensor:
        classes = torch.from_numpy(np.stack([square_classes_of(b) for b in boards])).to(self.device)
        rights = torch.from_numpy(np.stack([castling_rights_of(b) for b in boards])).to(self.device)
        return torch.cat([F.one_hot(classes, lje.SQUARE_CLASSES).flatten(1).float(), rights], dim=1)

    def close(self) -> None:
        pass


_NO_MASK = torch.zeros(64, dtype=torch.bool)


def _packed_graphs(fens: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """The positions' graphs as one batch, in numpy (what a worker process hands back)."""
    g = ld.pack_views([ld.build_views(fen, _NO_MASK)[0] for fen in fens])
    return g.x.numpy(), g.edge_index.numpy(), g.edge_attr.numpy(), g.num_graphs


class LabyrinthInput:
    """
    A frozen Labyrinth encoder's z as the vector. The graphs are built on the processor, `batch_size` positions
    at a time; workers > 0 builds them in that many processes (a graph costs about a millisecond, so one
    process supplies under a thousand positions a second).
    """

    name = "z"

    def __init__(self, encoder: lje.LabyrinthEncoder, device, batch_size: int = 256, workers: int = 0):
        self.device = torch.device(device)
        self.encoder = encoder.to(self.device).eval()
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        self.dim = int(encoder.config.z_dim)
        self.batch_size = int(batch_size)
        self.pool = None
        if workers > 0:
            import multiprocessing
            self.pool = multiprocessing.get_context("spawn").Pool(workers)

    @classmethod
    def from_checkpoint(cls, path: str, device, which: str = "target", **kwargs) -> "LabyrinthInput":
        """From a training checkpoint or snapshot: its "target" encoder (the moving average, the one kept) or its "online" one."""
        import probe_labyrinth as pl
        return cls(pl.load_encoder(path, device, which), device, **kwargs)

    @torch.no_grad()
    def __call__(self, boards: Sequence[chess.Board]) -> torch.Tensor:
        fens = [ld.fen_of(b) for b in boards]
        chunks = [fens[lo:lo + self.batch_size] for lo in range(0, len(fens), self.batch_size)]
        packed = self.pool.map(_packed_graphs, chunks) if self.pool is not None and len(chunks) > 1 \
            else [_packed_graphs(chunk) for chunk in chunks]
        out = []
        for x, edge_index, edge_attr, n in packed:
            graphs = ld.GraphBatch(torch.from_numpy(x), torch.from_numpy(edge_index), torch.from_numpy(edge_attr),
                                   torch.arange(n).repeat_interleave(x.shape[0] // n), n).to(self.device)
            out.append(self.encoder(graphs).z.float())
        return torch.cat(out)

    def close(self) -> None:
        if self.pool is not None:
            self.pool.terminate()
            self.pool = None


# ##### ##### ##### ##### #####
#       The player


@dataclass
class MinotaurConfig:
    input_dim: int                   # the size of the position vector (BoardInput.dim, or the encoder's z_dim)
    hidden: int = 1024               # the hidden state the cell refines
    think_max: int = 16              # the most refinement steps on one position
    think_tolerance: float = 0.02    # a position halts once a step moves its state by less than this (root mean
                                     # square over the state, whose values lie between -1 and 1)
    to_given_from: bool = True       # the square a piece goes to is chosen knowing the square it leaves
    square_dim: int = 64             # how a chosen square is told to the next choice
    head_hidden: int = 512

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MinotaurConfig":
        return cls(**d)


@dataclass
class Choice:
    """Moves as the player names them, one row a position: the two squares and the promotion piece (0-3)."""
    from_square: torch.Tensor
    to_square: torch.Tensor
    promotion: torch.Tensor


class Minotaur(nn.Module):
    def __init__(self, config: MinotaurConfig):
        super().__init__()
        c = self.config = config
        self.norm = nn.LayerNorm(c.input_dim)
        self.enter = nn.Sequential(nn.Linear(c.input_dim, c.hidden), nn.GELU())     # the position, as the cell reads it at every step
        self.start = nn.Linear(c.hidden, c.hidden)                                    # the state before the first step
        self.cell = nn.GRUCell(c.hidden, c.hidden)
        told = c.square_dim if c.to_given_from else 0
        self.from_head = nn.Linear(c.hidden, 64)
        self.from_name = nn.Embedding(64, c.square_dim) if c.to_given_from else None
        self.to_name = nn.Embedding(64, c.square_dim) if c.to_given_from else None
        self.to_head = nn.Sequential(nn.Linear(c.hidden + told, c.head_hidden), nn.GELU(), nn.Linear(c.head_hidden, 64))
        self.promotion_head = nn.Sequential(nn.Linear(c.hidden + 2 * told, c.head_hidden), nn.GELU(),
                                            nn.Linear(c.head_hidden, len(PROMOTIONS)))

    # ----- thinking -----

    def think(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x [N, input_dim] -> the refined hidden states [N, hidden] and how many steps each position took.
        Every position takes at least one step and stops once a step moves its state by less than
        think_tolerance; a stopped position keeps its state while the others go on.
        """
        c = self.config
        position = self.enter(self.norm(x))
        h = torch.tanh(self.start(position))
        steps = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        going = torch.ones(x.size(0), dtype=torch.bool, device=x.device)
        for _ in range(c.think_max):
            refined = self.cell(position, h)
            moved = (refined - h).detach().pow(2).mean(-1).sqrt()
            h = torch.where(going[:, None], refined, h)
            steps = steps + going
            going = going & (moved >= c.think_tolerance)
            if not bool(going.any()):
                break
        return h, steps

    # ----- naming a move -----

    def from_logits(self, h: torch.Tensor) -> torch.Tensor:
        return self.from_head(h)

    def to_logits(self, h: torch.Tensor, from_square: torch.Tensor) -> torch.Tensor:
        if self.config.to_given_from:
            h = torch.cat([h, self.from_name(from_square)], dim=-1)
        return self.to_head(h)

    def promotion_logits(self, h: torch.Tensor, from_square: torch.Tensor, to_square: torch.Tensor) -> torch.Tensor:
        if self.config.to_given_from:
            h = torch.cat([h, self.from_name(from_square), self.to_name(to_square)], dim=-1)
        return self.promotion_head(h)

    @torch.no_grad()
    def choose(self, h: torch.Tensor, generator: Optional[torch.Generator] = None, greedy: bool = False,
               temperature: float = 1.0) -> Choice:
        """A move for each state: drawn from its distributions (at `temperature`), or the likeliest (greedy)."""
        def pick(logits: torch.Tensor) -> torch.Tensor:
            if greedy:
                return logits.argmax(-1)
            return torch.multinomial(F.softmax(logits / temperature, dim=-1), 1, generator=generator).squeeze(1)

        a = pick(self.from_logits(h))
        b = pick(self.to_logits(h, a))
        return Choice(a, b, pick(self.promotion_logits(h, a, b)))

    def log_prob(self, h: torch.Tensor, choice: Choice, promoted: torch.Tensor,
                 temperature: float = 1.0) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        The log-probability of each row's move as it was drawn (the promotion choice counted only where
        `promoted`), and the entropy of the two square choices (the second for the first as made).
        """
        a = F.log_softmax(self.from_logits(h) / temperature, dim=-1)
        b = F.log_softmax(self.to_logits(h, choice.from_square) / temperature, dim=-1)
        p = F.log_softmax(self.promotion_logits(h, choice.from_square, choice.to_square) / temperature, dim=-1)
        log_prob = a.gather(1, choice.from_square[:, None]).squeeze(1) + b.gather(1, choice.to_square[:, None]).squeeze(1) \
            + p.gather(1, choice.promotion[:, None]).squeeze(1) * promoted.to(a.dtype)
        entropy = -(a.exp() * a).sum(-1) - (b.exp() * b).sum(-1)
        return log_prob, entropy

    @torch.no_grad()
    def move_table(self, h: torch.Tensor) -> torch.Tensor:
        """[N, 4096] the probability of every pair of squares, as from * 64 + to (each row sums to 1)."""
        n = h.size(0)
        first = F.softmax(self.from_logits(h), dim=-1)
        squares = torch.arange(64, device=h.device)
        second = F.softmax(self.to_logits(h.repeat_interleave(64, dim=0), squares.repeat(n)), dim=-1).view(n, 64, 64)
        return (first[:, :, None] * second).view(n, 64 * 64)


# ##### ##### ##### ##### #####
#       Self-play


@dataclass
class PlayConfig:
    group: int = 16                  # games played from each starting position
    max_plies: int = 300             # a game still going after this many plies stops as a draw (counted apart)
    temperature: float = 1.0         # of the distributions the moves are drawn from


@dataclass
class Games:
    """
    What a batch of self-play left behind. P starting positions, G games each; game g of position p is game
    p * G + g. One row a move made (S in all), in the order they were played.
    """
    features: torch.Tensor           # [U, D] the distinct positions the player was shown, a row each
    think_steps: torch.Tensor        # [U] how many steps it took on each
    row: torch.Tensor                # [S] the move's position: its row of features
    choice: Choice                   # [S] the move as named
    promoted: torch.Tensor           # [S] bool: the promotion choice counted
    game: torch.Tensor               # [S] which game
    starter: torch.Tensor            # [S] bool: made by the side that moved first in its game
    legal: torch.Tensor              # [S] bool
    result: torch.Tensor             # [P, G] for the side that moved first: 1 won, 0 drew, -1 lost
    end: torch.Tensor                # [P, G] how it ended: an index into ENDS
    plies: torch.Tensor              # [P, G] moves made in it, the losing illegal one included

    @property
    def moves(self) -> int:
        return int(self.row.numel())


def _distinct(boards: Sequence[chess.Board]) -> Tuple[List[chess.Board], List[int]]:
    """The different positions among `boards` (counters aside), and for each board which of them it is."""
    seen: Dict[str, int] = {}
    distinct: List[chess.Board] = []
    which: List[int] = []
    for board in boards:
        key = board.epd(en_passant="xfen")
        at = seen.get(key)
        if at is None:
            at = seen[key] = len(distinct)
            distinct.append(board)
        which.append(at)
    return distinct, which


@torch.no_grad()
def play_games(model: Minotaur, inputs, starts: Sequence[str], config: PlayConfig,
               generator: Optional[torch.Generator] = None) -> Games:
    """
    A group of games of self-play from each starting position (FENs with a legal move to make), played to the
    end side by side. Positions that several games share (every game's first, to begin with) are shown to the
    player once.
    """
    device = inputs.device
    groups, size = len(starts), config.group
    boards = [chess.Board(fen, chess960=True) for fen in starts for _ in range(size)]
    n = len(boards)
    result, end, plies = np.zeros(n, dtype=np.float32), np.full(n, CAP, dtype=np.int64), np.full(n, config.max_plies, dtype=np.int64)
    features, thinking = [], []
    rows, firsts, seconds, thirds, promoted, games, starter, legal = [], [], [], [], [], [], [], []
    shown = 0
    going = list(range(n))
    was_training = model.training
    model.eval()
    for ply in range(config.max_plies):
        if not going:
            break
        distinct, which = _distinct([boards[g] for g in going])
        x = inputs(distinct)
        h, steps = model.think(x)
        at = torch.tensor(which, device=device)
        choice = model.choose(h[at], generator, temperature=config.temperature)
        a, b, c = choice.from_square.tolist(), choice.to_square.tolist(), choice.promotion.tolist()
        features.append(x)
        thinking.append(steps)
        by_starter = ply % 2 == 0
        still = []
        for i, g in enumerate(going):
            board = boards[g]
            move, promotes = named_move(board, a[i], b[i], c[i])
            rows.append(shown + which[i]), firsts.append(a[i]), seconds.append(b[i]), thirds.append(c[i])
            promoted.append(promotes), games.append(g), starter.append(by_starter), legal.append(move is not None)
            if move is None:                                   # against the rules: the game is lost on the spot
                result[g], end[g], plies[g] = (-1.0 if by_starter else 1.0), ILLEGAL, ply + 1
                continue
            board.push(move)
            how = ending(board)
            if how is None:
                still.append(g)
                continue
            end[g], plies[g] = how, ply + 1
            if how == CHECKMATE:
                result[g] = 1.0 if by_starter else -1.0
        going = still
        shown += len(distinct)
    model.train(was_training)

    def tensor(values, dtype) -> torch.Tensor:
        return torch.tensor(values, dtype=dtype, device=device)

    return Games(features=torch.cat(features) if features else torch.zeros(0, model.config.input_dim, device=device),
                 think_steps=torch.cat(thinking) if thinking else torch.zeros(0, dtype=torch.long, device=device),
                 row=tensor(rows, torch.long),
                 choice=Choice(tensor(firsts, torch.long), tensor(seconds, torch.long), tensor(thirds, torch.long)),
                 promoted=tensor(promoted, torch.bool), game=tensor(games, torch.long),
                 starter=tensor(starter, torch.bool), legal=tensor(legal, torch.bool),
                 result=torch.from_numpy(result).to(device).view(groups, size),
                 end=torch.from_numpy(end).to(device).view(groups, size),
                 plies=torch.from_numpy(plies).to(device).view(groups, size))


def group_advantages(result: torch.Tensor, normalize: bool = True) -> torch.Tensor:
    """
    result [P, G] -> each game's result against the mean of its group, divided by the group's spread
    (normalize; as GRPO does). A group whose games all ended alike gets zeros: it teaches nothing.
    """
    centred = result - result.mean(dim=1, keepdim=True)
    if not normalize:
        return centred
    spread = result.std(dim=1, unbiased=False, keepdim=True)
    return torch.where(spread > 0, centred / spread.clamp_min(1e-8), torch.zeros_like(centred))


def learn_from(model: Minotaur, games: Games, normalize: bool = True, entropy_weight: float = 0.0,
               temperature: float = 1.0, chunk: int = 4096) -> Dict[str, float]:
    """
    The policy-gradient loss of a batch of games, sent backward (the caller clears the gradients before and
    steps the optimizer after): minus each move's log-probability times its game's group-relative advantage,
    with the sign of the side that made it, averaged over the moves; minus entropy_weight times the mean
    entropy of the choices (see the module docstring for why that term is needed). The player thinks again
    about every position, this time with gradients, `chunk` distinct positions at a time. Returns what there
    is to log.
    """
    advantage = group_advantages(games.result, normalize).flatten()[games.game]
    advantage = torch.where(games.starter, advantage, -advantage)
    moves = games.moves
    stats = {"loss": 0.0, "entropy": 0.0, "moves_with_signal": float((advantage != 0).float().mean()) if moves else 0.0}
    if moves == 0:
        return stats
    order = torch.argsort(games.row, stable=True)
    row_sorted = games.row[order]
    for lo in range(0, games.features.size(0), chunk):
        hi = min(lo + chunk, games.features.size(0))
        first, last = torch.searchsorted(row_sorted, torch.tensor([lo, hi], device=row_sorted.device)).tolist()
        if first == last:
            continue
        take = order[first:last]
        h, _ = model.think(games.features[lo:hi])
        choice = Choice(games.choice.from_square[take], games.choice.to_square[take], games.choice.promotion[take])
        log_prob, entropy = model.log_prob(h[games.row[take] - lo], choice, games.promoted[take], temperature)
        loss = -(advantage[take] * log_prob).sum() / moves
        (loss - entropy_weight * entropy.sum() / moves).backward()
        stats["loss"] += float(loss.detach())
        stats["entropy"] += float(entropy.detach().sum()) / moves
    return stats


def summary(games: Games, think_max: Optional[int] = None) -> Dict[str, float]:
    """A batch of games in numbers: how legal the moves were, how long the games, how they ended."""
    result, end = games.result, games.end
    count = result.numel()
    spread = result.std(dim=1, unbiased=False)
    steps = games.think_steps.float()
    out = {
        "games": float(count),
        "moves": float(games.moves),
        "plies_per_game": float(games.plies.float().mean()),
        "moves_legal": float(games.legal.float().mean()) if games.moves else 0.0,
        # (rows come ply by ply and every game makes a first move, so the first `count` rows are the first moves)
        "first_move_legal": float(games.legal[:count].float().mean()) if games.moves else 0.0,
        "groups_with_signal": float((spread > 0).float().mean()),
        "decisive": float((result != 0).float().mean()),
        "think_steps": float(steps.mean()) if steps.numel() else 0.0,
    }
    if think_max is not None and steps.numel():
        out["think_at_cap"] = float((games.think_steps >= think_max).float().mean())
    for index, name in enumerate(ENDS):
        out["end_" + name.replace(" ", "_").replace("-", "_")] = float((end == index).float().mean())
    return out


# ##### ##### ##### ##### #####
#       Measures that need no self-play


@torch.no_grad()
def legality(model: Minotaur, inputs, boards: Sequence[chess.Board], chunk: int = 256) -> Dict[str, float]:
    """
    On fixed positions: the share of the player's probability that lies on moves the rules allow (what a move
    drawn from it has of being legal), how often its likeliest move is legal, and how long it thinks.
    """
    was_training = model.training
    model.eval()
    mass, greedy, steps = [], [], []
    for lo in range(0, len(boards), chunk):
        part = boards[lo:lo + chunk]
        h, took = model.think(inputs(part))
        allowed = torch.zeros(len(part), 64 * 64, dtype=torch.bool, device=h.device)
        for i, board in enumerate(part):
            allowed[i, torch.tensor(ld.legal_codes(board), device=h.device)] = True
        mass.append((model.move_table(h) * allowed).sum(-1))
        pick = model.choose(h, greedy=True)
        greedy.append(allowed.gather(1, (pick.from_square * 64 + pick.to_square)[:, None]).squeeze(1).float())
        steps.append(took.float())
    model.train(was_training)
    return {"legal_mass": float(torch.cat(mass).mean()), "greedy_legal": float(torch.cat(greedy).mean()),
            "think_steps": float(torch.cat(steps).mean())}


@torch.no_grad()
def play_random_mover(model: Minotaur, inputs, starts: Sequence[str], rng, max_plies: int = 300,
                      greedy: bool = True, generator: Optional[torch.Generator] = None) -> Dict[str, float]:
    """
    The player against an opponent that makes any legal move at random, two games from each starting
    position: one in which the player moves first, one in which the random mover does, so a lopsided position
    cancels out. The player plays its likeliest move (greedy) and loses on the spot if that is against the
    rules. -> the shares of games won, drawn and lost, the score (won minus lost), and how the games ended.
    """
    was_training = model.training
    model.eval()
    boards = [chess.Board(fen, chess960=True) for fen in starts for _ in range(2)]
    players_turn = [i % 2 == 0 for i in range(len(boards))]
    n = len(boards)
    result, end = np.zeros(n), np.full(n, CAP)                 # result for the player
    going = list(range(n))
    for _ in range(max_plies):
        if not going:
            break
        mine = [g for g in going if players_turn[g]]
        moves: Dict[int, Optional[chess.Move]] = {}
        if mine:
            distinct, which = _distinct([boards[g] for g in mine])
            h, _ = model.think(inputs(distinct))
            choice = model.choose(h[torch.tensor(which, device=h.device)], generator, greedy=greedy)
            for g, a, b, c in zip(mine, choice.from_square.tolist(), choice.to_square.tolist(), choice.promotion.tolist()):
                moves[g] = named_move(boards[g], a, b, c)[0]
        still = []
        for g in going:
            board, player = boards[g], players_turn[g]
            move = moves[g] if player else rng.choice(list(board.legal_moves))
            players_turn[g] = not player
            if move is None:
                result[g], end[g] = -1.0, ILLEGAL
                continue
            board.push(move)
            how = ending(board)
            if how is None:
                still.append(g)
                continue
            end[g] = how
            if how == CHECKMATE:
                result[g] = 1.0 if player else -1.0
        going = still
    model.train(was_training)
    out = {"won": float((result > 0).mean()), "drawn": float((result == 0).mean()), "lost": float((result < 0).mean()),
           "score": float(result.mean()), "lost_by_illegal_move": float((end == ILLEGAL).mean()),
           "won_by_checkmate": float(((end == CHECKMATE) & (result > 0)).mean()),
           "lost_by_checkmate": float(((end == CHECKMATE) & (result < 0)).mean())}
    return out
