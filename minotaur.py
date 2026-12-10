"""
Minotaur: a player that reads one vector for a position and names a move.

What it is given
    One vector for the position, seen from the side to move (that side at the bottom, as Labyrinth sees every
    position). It comes from an `inputs` object, one of two:

      BoardInput      the board itself, written out: for each of the 64 squares, which of the 14 things
                      Labyrinth's position decoder tells apart stands on it (one-hot), and the four castling
                      rights. The baseline: everything the position holds, nothing made explicit.
      LabyrinthInput  a frozen Labyrinth encoder's z.

    Nothing else: no square tokens, no list of legal moves, and by default no mask on what it may answer
    (PlayConfig.mask is the other way: then it can only name moves the rules allow, and never fouls).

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
    often the player tries a move outside the ones it knows, most of which are against the rules. A second
    form of it (legal_entropy_weight) counts only the squares the rules allow: it spreads the choice among the
    legal moves and gives nothing for weight on the others. The rules then enter the loss, never the answer:
    the player can still name any square, and a foul still loses.

    Two more ways to set it up, both off unless asked for:
      draw_result (learn_from)      what a drawn game is worth to each side, where a win is 1 and a loss -1.
                                    0 is the usual; below 0 a draw is worse than the middle for BOTH sides
                                    (-1/3 is the 0 / 1 / 3 scoring of football), so that the two sides can no
                                    longer both be content with one.
      think_random (PlayConfig)     in the games it learns from, the player takes a number of steps drawn at
                                    random for each position instead of halting when its state settles, and
                                    is graded on the move it names after exactly that many. The cell cannot
                                    know which step will be asked for, so every step has to leave a state a
                                    good move can be named from. Everywhere else it halts as before.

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

import chess_graph as cg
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


def legal_table(board: chess.Board) -> np.ndarray:
    """[64, 64] bool: [from, to] is True where the two squares name a legal move (the side to move's frame)."""
    table = np.zeros(64 * 64, dtype=bool)
    table[ld.legal_codes(board)] = True
    return table.reshape(64, 64)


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


def whole_view(fen: str) -> ld.GraphView:
    """The graph of a position with nothing hidden: ld.build_views' first, without building the masked one."""
    board = chess.Board(fen, chess960=True)
    edges, x = cg.create_filled_chess_graphs(fen, cg.castling_rook_squares_from_board(board))
    return ld.GraphView.from_edge_lists(edges, x)


def _packed_graphs(fens: Sequence[str]) -> Tuple:
    """
    The positions' graphs as one batch, in numpy (what a worker process hands back): in labyrinth_data's compact
    form (the edges once, the edge features as the first graph's and where the others differ: about a hundredth
    of the bytes), or as they are should the graphs not allow that.
    """
    g = ld.pack_views_compact([whole_view(fen) for fen in fens])
    if isinstance(g, ld.CompactGraphs):
        return ("compact", g.x.numpy(), g.edge_index.numpy(), g.edge_attr.numpy(), g.changed.numpy(), g.value.numpy(), g.num_graphs)
    return ("plain", g.x.numpy(), g.edge_index.numpy(), g.edge_attr.numpy(), g.num_graphs)


def _one_thread() -> None:
    """For a worker process: one thread each, or a dozen workers fight over the processor's threads."""
    torch.set_num_threads(1)


def _on_device(part: Tuple, device) -> ld.GraphBatch:
    """What _packed_graphs handed back, as a GraphBatch on the device."""
    arrays = [torch.from_numpy(a) for a in part[1:-1]]
    if part[0] == "compact":
        return ld.CompactGraphs(*arrays, part[-1]).to(device)
    n = part[-1]
    return ld.GraphBatch(*arrays, torch.arange(n).repeat_interleave(arrays[0].size(0) // n), n).to(device)


def _joined(batches: Sequence[ld.GraphBatch]) -> ld.GraphBatch:
    """Several batches of graphs as one."""
    if len(batches) == 1:
        return batches[0]
    edges, index, nodes, graphs = [], [], 0, 0
    for g in batches:
        edges.append(g.edge_index + nodes)
        index.append(g.batch + graphs)
        nodes += g.x.size(0)
        graphs += g.num_graphs
    return ld.GraphBatch(torch.cat([g.x for g in batches]), torch.cat(edges, dim=1),
                         torch.cat([g.edge_attr for g in batches]), torch.cat(index), graphs)


class LabyrinthInput:
    """
    A frozen Labyrinth encoder's z as the vector. The graphs are built on the processor, `batch_size` positions
    at a time; workers > 0 builds them in that many processes (a graph costs about half a millisecond, so one
    process supplies under two thousand positions a second).
    """

    name = "z"

    def __init__(self, encoder: lje.LabyrinthEncoder, device, batch_size: int = 256, workers: int = 0):
        self.device = torch.device(device)
        self.encoder = encoder.to(self.device).eval()
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        self.dim = int(encoder.config.z_dim)
        self.batch_size = int(batch_size)
        self.pool, self.workers = None, int(workers)
        if workers > 0:
            import multiprocessing
            self.pool = multiprocessing.get_context("spawn").Pool(workers, initializer=_one_thread)

    @classmethod
    def from_checkpoint(cls, path: str, device, which: str = "target", **kwargs) -> "LabyrinthInput":
        """From a training checkpoint or snapshot: its "target" encoder (the moving average, the one kept) or its "online" one."""
        import probe_labyrinth as pl
        return cls(pl.load_encoder(path, device, which), device, **kwargs)

    @torch.no_grad()
    def __call__(self, boards: Sequence[chess.Board]) -> torch.Tensor:
        fens = [ld.fen_of(b) for b in boards]
        if self.pool is not None and len(fens) >= 4 * self.workers:
            share = -(-len(fens) // self.workers)             # every worker a share of the positions
            parts = self.pool.map(_packed_graphs, [fens[lo:lo + share] for lo in range(0, len(fens), share)])
        else:
            parts = [_packed_graphs(fens[lo:lo + self.batch_size]) for lo in range(0, len(fens), self.batch_size)]
        out, group, held = [], [], 0
        for i, part in enumerate(parts):                     # the encoder takes them batch_size positions at a time
            group.append(_on_device(part, self.device))
            held += part[-1]
            if held >= self.batch_size or i == len(parts) - 1:
                out.append(self.encoder(_joined(group)).z.float())
                group, held = [], 0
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

    def think(self, x: torch.Tensor, steps: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x [N, input_dim] -> the refined hidden states [N, hidden] and how many steps each position took.
        Every position takes at least one step and stops once a step moves its state by less than
        think_tolerance; a stopped position keeps its state while the others go on.
        steps [N] (optional): each position takes exactly that many steps instead (0: the state before any
        step), whatever its state does and whatever think_max says.
        """
        c = self.config
        position = self.enter(self.norm(x))
        h = torch.tanh(self.start(position))
        if steps is not None:
            steps = steps.to(device=x.device, dtype=torch.long)
            few = x.size(0) <= 512          # (a game's batch: picking out the positions with steps left costs more than it saves)
            for taken in range(int(steps.max()) if steps.numel() else 0):
                going = steps > taken
                if few or bool(going.all()):
                    h = torch.where(going[:, None], self.cell(position, h), h)
                else:                       # a batch to learn from: only the positions with steps left are worked on
                    rows = going.nonzero().squeeze(1)
                    h = h.index_copy(0, rows, self.cell(position[rows], h[rows]))
            return h, steps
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
               temperature: float = 1.0, allowed: Optional[torch.Tensor] = None) -> Choice:
        """
        A move for each state: drawn from its distributions (at `temperature`), or the likeliest (greedy).
        allowed [N, 64, 64] bool (each position's legal_table): the mask. Only squares a piece may leave can be
        chosen first, and only squares that piece may go to second, so the move is always legal.
        """
        def pick(logits: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
            if mask is not None:
                logits = logits.masked_fill(~mask, float("-inf"))
            if greedy:
                return logits.argmax(-1)
            return torch.multinomial(F.softmax(logits / temperature, dim=-1), 1, generator=generator).squeeze(1)

        a = pick(self.from_logits(h), None if allowed is None else allowed.any(-1))
        b = pick(self.to_logits(h, a), None if allowed is None else allowed[torch.arange(h.size(0), device=h.device), a])
        return Choice(a, b, pick(self.promotion_logits(h, a, b)))

    def log_prob(self, h: torch.Tensor, choice: Choice, promoted: torch.Tensor, temperature: float = 1.0,
                 from_allowed: Optional[torch.Tensor] = None, to_allowed: Optional[torch.Tensor] = None,
                 masked: bool = False) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        -> the log-probability of each row's move as it was drawn (the promotion choice counted only where
        `promoted`); the entropy of the two square choices (the second for the first as made); and that entropy
        over the legal squares alone (None unless the legal squares are given).
        from_allowed [N, 64] bool: the squares a piece may leave. to_allowed [N, 64] bool: the squares the
        piece on the chosen square may go to (none when it may not move). Over the legal squares alone, a choice
        is the distribution's weight on them, scaled to sum to 1: weight elsewhere neither adds nor takes away.
        masked: the moves were drawn with the mask on, so their distributions are those, and the two entropies
        are the same.
        """
        first, second = self.from_logits(h) / temperature, self.to_logits(h, choice.from_square) / temperature
        legal = None
        if from_allowed is not None:
            movable = to_allowed.any(-1)
            a_legal = _log_softmax_over(first, from_allowed)
            b_legal = _log_softmax_over(second, to_allowed | ~movable[:, None])
            legal = _entropy(a_legal) + _entropy(b_legal) * movable
        if masked:
            if legal is None:
                raise ValueError("moves drawn with the mask on are scored with the legal squares they were drawn from")
            a, b, entropy = a_legal, b_legal, legal
        else:
            a, b = F.log_softmax(first, dim=-1), F.log_softmax(second, dim=-1)
            entropy = _entropy(a) + _entropy(b)
        p = F.log_softmax(self.promotion_logits(h, choice.from_square, choice.to_square) / temperature, dim=-1)
        log_prob = a.gather(1, choice.from_square[:, None]).squeeze(1) + b.gather(1, choice.to_square[:, None]).squeeze(1) \
            + p.gather(1, choice.promotion[:, None]).squeeze(1) * promoted.to(p.dtype)
        return log_prob, entropy, legal

    @torch.no_grad()
    def move_table(self, h: torch.Tensor) -> torch.Tensor:
        """[N, 4096] the probability of every pair of squares, as from * 64 + to, with no mask (each row sums to 1)."""
        n = h.size(0)
        first = F.softmax(self.from_logits(h), dim=-1)
        squares = torch.arange(64, device=h.device)
        second = F.softmax(self.to_logits(h.repeat_interleave(64, dim=0), squares.repeat(n)), dim=-1).view(n, 64, 64)
        return (first[:, :, None] * second).view(n, 64 * 64)


def _log_softmax_over(logits: torch.Tensor, allowed: torch.Tensor) -> torch.Tensor:
    """The log of the distribution over the allowed entries alone (-inf elsewhere)."""
    return F.log_softmax(logits.masked_fill(~allowed, float("-inf")), dim=-1)


def _entropy(log_p: torch.Tensor) -> torch.Tensor:
    p = log_p.exp()
    return -(p * torch.where(p > 0, log_p, torch.zeros_like(log_p))).sum(-1)


# ##### ##### ##### ##### #####
#       Self-play


@dataclass
class PlayConfig:
    group: int = 16                  # games played from each starting position
    max_plies: int = 300             # a game still going after this many plies stops as a draw (counted apart)
    temperature: float = 1.0         # of the distributions the moves are drawn from
    mask: bool = False               # the player can only name moves the rules allow (it never fouls)
    legal_squares: bool = False      # note every position's legal squares in the record (the mask does anyway):
                                     # what an entropy bonus over the legal moves needs
    think_random: Optional[Tuple[int, int]] = None    # (fewest, most): every position shown takes a number of steps
                                     # drawn evenly from fewest..most instead of halting when its state settles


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
    from_allowed: Optional[torch.Tensor] = None   # [U, 64] bool: the squares a piece may leave (when noted)
    to_allowed: Optional[torch.Tensor] = None     # [S, 64] bool: where the piece on the chosen square may go
    masked: bool = False             # the moves were drawn with the mask on
    think_given: bool = False        # think_steps were set from outside (drawn at random), not by halting: to
                                     # learn from these games the player takes the same number on each again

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


def _legal_tables(boards: Sequence[chess.Board], device) -> torch.Tensor:
    return torch.from_numpy(np.stack([legal_table(b) for b in boards])).to(device)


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
    if config.think_random is not None:
        fewest, most = config.think_random
        if not 1 <= fewest <= most:
            raise ValueError(f"think_random is (fewest, most) with 1 <= fewest <= most, not {config.think_random}")
    boards = [chess.Board(fen, chess960=True) for fen in starts for _ in range(size)]
    n = len(boards)
    result, end, plies = np.zeros(n, dtype=np.float32), np.full(n, CAP, dtype=np.int64), np.full(n, config.max_plies, dtype=np.int64)
    features, thinking, may_leave, may_reach = [], [], [], []
    rows, firsts, seconds, thirds, promoted, games, starter, legal = [], [], [], [], [], [], [], []
    noted = config.mask or config.legal_squares
    shown = 0
    going = list(range(n))
    was_training = model.training
    model.eval()
    for ply in range(config.max_plies):
        if not going:
            break
        distinct, which = _distinct([boards[g] for g in going])
        x = inputs(distinct)
        if config.think_random is None:
            h, steps = model.think(x)
        else:
            drawn = torch.randint(fewest, most + 1, (x.size(0),), generator=generator,
                                  device=x.device if generator is None else generator.device)
            h, steps = model.think(x, drawn)
        at = torch.tensor(which, device=device)
        tables = _legal_tables(distinct, device) if noted else None
        if config.mask:
            choice = model.choose(h[at], generator, temperature=config.temperature, allowed=tables[at])
        else:
            choice = model.choose(h[at], generator, temperature=config.temperature)
        if noted:
            may_leave.append(tables.any(-1))
            may_reach.append(tables[at, choice.from_square.to(device)])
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
                 plies=torch.from_numpy(plies).to(device).view(groups, size),
                 from_allowed=torch.cat(may_leave) if may_leave else None,
                 to_allowed=torch.cat(may_reach) if may_reach else None, masked=config.mask,
                 think_given=config.think_random is not None)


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


def moves_to_end(games: Games) -> torch.Tensor:
    """[S] how many more moves each move's game went on for after it: 0 for a game's last move."""
    order = torch.argsort(games.game, stable=True)              # each game's moves together, in the order played
    game = games.game[order]
    count = torch.bincount(game, minlength=games.result.numel())
    index = torch.empty_like(games.game)
    index[order] = torch.arange(game.numel(), device=game.device) - (torch.cumsum(count, 0) - count)[game]
    return count[games.game] - 1 - index


def side_advantages(games: Games, normalize: bool = True, draw_result: float = 0.0) -> torch.Tensor:
    """
    [S] each move's advantage: its game's result for the side that made it, against the mean of its group (and
    over the group's spread: normalize). draw_result: what a draw is worth to each side, a win being 1 and a
    loss -1. At 0 the two sides' results mirror each other, and the second side's advantage is the first's
    with the other sign. Otherwise a draw is the same for both, the results no longer mirror, and each side's
    are set against that side's own group mean and spread: with a draw below 0, a decisive game stands above
    its group for both sides by more (the winner) or below it by less (the loser) the more of its group drew.
    """
    if draw_result == 0.0:
        advantage = group_advantages(games.result, normalize).flatten()[games.game]
        return torch.where(games.starter, advantage, -advantage)
    drawn = games.result == 0
    worth = torch.full_like(games.result, float(draw_result))
    first = group_advantages(torch.where(drawn, worth, games.result), normalize).flatten()[games.game]
    second = group_advantages(torch.where(drawn, worth, -games.result), normalize).flatten()[games.game]
    return torch.where(games.starter, first, second)


def learn_from(model: Minotaur, games: Games, normalize: bool = True, entropy_weight: float = 0.0,
               temperature: float = 1.0, chunk: int = 4096, legal_entropy_weight: float = 0.0,
               per_game: bool = False, credit_decay: float = 1.0, draw_result: float = 0.0) -> Dict[str, float]:
    """
    The policy-gradient loss of a batch of games, sent backward (the caller clears the gradients before and
    steps the optimizer after): minus each move's log-probability times its game's group-relative advantage,
    with the sign of the side that made it, averaged over the moves; minus entropy_weight times the mean
    entropy of the choices (see the module docstring for why that term is needed), and minus
    legal_entropy_weight times their mean entropy over the legal squares alone (the games must have noted
    them: PlayConfig.legal_squares). per_game: every GAME weighs the same instead of every move, a move
    counting one over its game's length (GRPO's rule for answers of different lengths; the plain average is
    the gradient of the expected result, this one leans toward what short games say).
    credit_decay below 1: a move's share of its game's result falls off with its distance from the game's end,
    credit_decay ** (moves the game went on for after it), scaled so that the moves' shares average 1: the last
    moves of a game, which settled it, answer for it more than its first (the discount of reinforcement
    learning, on a result that comes only at the end). 1: every move of a game answers for it alike.
    draw_result: what a drawn game is worth to each side (see side_advantages); 0 is the usual.
    The player thinks again about every position, this time with gradients, `chunk` distinct positions at a
    time: until its state settles, or, for games played at steps set from outside (games.think_given), for
    the number of steps it took on each in the game. Returns what there is to log.
    """
    advantage = side_advantages(games, normalize, draw_result)
    moves = games.moves
    if credit_decay < 1.0 and moves:
        share = float(credit_decay) ** moves_to_end(games).float()
        advantage = advantage * share * (moves / share.sum())
    stats = {"loss": 0.0, "entropy": 0.0, "moves_with_signal": float((advantage != 0).float().mean()) if moves else 0.0}
    noted = games.from_allowed is not None
    if noted:
        stats["legal_entropy"] = 0.0
    if legal_entropy_weight > 0 and not noted:
        raise ValueError("an entropy bonus over the legal moves needs games that noted them (PlayConfig.legal_squares)")
    if moves == 0:
        return stats
    if per_game:
        weight = 1.0 / (games.plies.flatten()[games.game].float() * games.result.numel())
    else:
        weight = torch.full((moves,), 1.0 / moves, device=games.row.device)
    order = torch.argsort(games.row, stable=True)
    row_sorted = games.row[order]
    for lo in range(0, games.features.size(0), chunk):
        hi = min(lo + chunk, games.features.size(0))
        first, last = torch.searchsorted(row_sorted, torch.tensor([lo, hi], device=row_sorted.device)).tolist()
        if first == last:
            continue
        take = order[first:last]
        local = games.row[take] - lo
        h, _ = model.think(games.features[lo:hi], games.think_steps[lo:hi] if games.think_given else None)
        choice = Choice(games.choice.from_square[take], games.choice.to_square[take], games.choice.promotion[take])
        log_prob, entropy, legal = model.log_prob(
            h[local], choice, games.promoted[take], temperature,
            games.from_allowed[lo:hi][local] if noted else None, games.to_allowed[take] if noted else None, games.masked)
        w = weight[take]
        loss = -(w * advantage[take] * log_prob).sum()
        total = loss - entropy_weight * (w * entropy).sum()
        if legal_entropy_weight > 0:
            total = total - legal_entropy_weight * (w * legal).sum()
        total.backward()
        stats["loss"] += float(loss.detach())
        stats["entropy"] += float((w * entropy).sum().detach())
        if noted:
            stats["legal_entropy"] += float((w * legal).sum().detach())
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
                      greedy: bool = True, generator: Optional[torch.Generator] = None, mask: bool = False) -> Dict[str, float]:
    """
    The player against an opponent that makes any legal move at random, two games from each starting
    position: one in which the player moves first, one in which the random mover does, so a lopsided position
    cancels out. The player plays its likeliest move (greedy) and loses on the spot if that is against the
    rules (mask: its likeliest legal move). -> the shares of games won, drawn and lost, the score (won minus
    lost), and how the games ended.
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
            at = torch.tensor(which, device=h.device)
            if mask:
                choice = model.choose(h[at], generator, greedy=greedy, allowed=_legal_tables(distinct, h.device)[at])
            else:
                choice = model.choose(h[at], generator, greedy=greedy)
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
