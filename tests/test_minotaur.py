"""
Tests for minotaur.py (the player and its self-play) and train_minotaur.py (its training run).

Run with plain Python (no pytest needed):

    python tests/test_minotaur.py

Small players on the CPU. They check that two squares name exactly the moves the rules allow, in Labyrinth's
frame; that the board vector is the one Labyrinth's decoder is graded against; that thinking halts each
position on its own; that the moves drawn and their log-probabilities agree; that self-play follows the rules
(scripted games: a checkmate, a move against the rules, a draw, a game cut short) and records every move;
that the group-relative loss is the one written down; that with the mask on only legal moves are named and
scored, and that the entropy over the legal moves alone is what it says; that a draw can be made to cost both
sides; that steps drawn at random are the steps the player is graded on; that a player learns legal moves from
results alone; that the critic is taught how games ended and how far off, that a move's advantage from it is the
one written down, and that a later pass over the same games counts a move by how its probability has moved; and
that a run logs, saves and carries on, on the board and on a Labyrinth encoder's z, with a critic and without.
"""
import json
import os
import random
import sys
import tempfile
import traceback
from typing import Callable, List

import chess
import numpy as np
import torch

import repo_root  # noqa: F401  (first: it puts the repo's root folder, where the code under test is, on sys.path)
import labyrinth_data as ld
import labyrinth_jepa_encoder as lje
import minotaur as mn
import train_minotaur as tm

NONE = torch.zeros(64, dtype=torch.bool)


def random_boards(n: int, seed: int = 0, most: int = 120) -> List[chess.Board]:
    """Positions from random play, from the usual start and from Chess960 starts, each with a move to make."""
    rnd = random.Random(seed)
    boards = []
    while len(boards) < n:
        board = chess.Board(chess960=True) if rnd.random() < 0.6 else chess.Board.from_chess960_pos(rnd.randrange(960))
        board.chess960 = True
        for _ in range(rnd.randrange(0, most)):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rnd.choice(moves))
        if board.legal_moves.count():
            boards.append(chess.Board(ld.fen_of(board), chess960=True))
    return boards


def special_boards() -> List[chess.Board]:
    """Castling both ways for both sides, a capture en passant on offer, a pawn about to promote, a Chess960 castle."""
    fens = ["r3k2r/pppq1ppp/2n2n2/3pp3/3PP3/2N2N2/PPPQ1PPP/R3K2R w KQkq - 4 8",
            "r3k2r/pppq1ppp/2n2n2/3pp3/3PP3/2N2N2/PPPQ1PPP/R3K2R b KQkq - 4 8",
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
            "rnbqkbnr/pppp1ppp/8/8/3Pp3/5N2/PPP1PPPP/RNBQKB1R b KQkq d3 0 2",
            "4k3/P7/8/8/8/8/7p/4K3 w - - 0 1",
            "4k3/P7/8/8/8/8/7p/4K3 b - - 0 1",
            "bnrqkrnb/pppppppp/8/8/8/8/PPPPPPPP/BNRQKRNB w KQkq - 0 1",
            "1r2k1r1/8/8/8/8/8/8/1R2K1R1 w KQkq - 0 1"]
    return [chess.Board(ld.normalize_fen(fen), chess960=True) for fen in fens]


class Scripted:
    """A stand-in for the player that names the moves it is told to, ply by ply (one list of moves a ply:
    one move for every game, or one a game)."""

    def __init__(self, script):
        self.script = list(script)
        self.config = mn.MinotaurConfig(mn.BOARD_DIM)
        self.training = False
        self.ply = 0

    def eval(self):
        return self

    def train(self, mode: bool = True):
        return self

    def think(self, x):
        return x, torch.full((x.size(0),), 3, dtype=torch.long)

    def choose(self, h, generator=None, greedy=False, temperature=1.0, allowed=None):
        moves = self.script[self.ply]
        self.ply += 1
        if len(moves) == 1:
            moves = moves * h.size(0)
        assert len(moves) == h.size(0), "one move a game still going"
        a, b, c = zip(*moves)
        return mn.Choice(torch.tensor(a), torch.tensor(b), torch.tensor(c))


def sq(name: str, white: bool = True) -> int:
    """A square by name, in the frame of the side to move."""
    return chess.parse_square(name) ^ (0 if white else 56)


# ##### ##### ##### ##### #####
#   Tests


def test_two_squares_name_exactly_the_legal_moves():
    boards = random_boards(150, seed=3) + special_boards()
    seen = {"castling": 0, "promotion": 0, "en passant": 0}
    for board in boards:
        legal = set(ld.legal_codes(board))
        named = {a * 64 + b for a in range(64) for b in range(64) if mn.named_move(board, a, b)[0] is not None}
        assert named == legal, board.fen()
        for move in board.legal_moves:
            seen["castling"] += board.is_castling(move)
            seen["promotion"] += move.promotion is not None
            seen["en passant"] += board.is_en_passant(move)
        assert mn.named_move(board, 12, 12) == (None, False), "a square to itself is no move"
    assert min(seen.values()) > 0, seen
    # a promotion: the third choice picks the piece, and counts only there
    board = chess.Board("4k3/P7/8/8/8/8/7p/4K3 w - - 0 1", chess960=True)
    for i, piece in enumerate(mn.PROMOTIONS):
        move, promotes = mn.named_move(board, sq("a7"), sq("a8"), i)
        assert promotes and move == chess.Move(chess.A7, chess.A8, promotion=piece)
    assert mn.named_move(board, sq("e1"), sq("e2"), 2) == (chess.Move(chess.E1, chess.E2), False)
    black = chess.Board("4k3/P7/8/8/8/8/7p/4K3 b - - 0 1", chess960=True)
    move, promotes = mn.named_move(black, sq("h2", False), sq("h1", False), 3)
    assert promotes and move == chess.Move(chess.H2, chess.H1, promotion=chess.KNIGHT), "the other side's frame is the board upside down"
    # castling is the king to its own rook's square; the king's two-square step is not a move here
    board = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", chess960=True)
    assert board.is_castling(mn.named_move(board, sq("e1"), sq("h1"))[0]) and board.is_castling(mn.named_move(board, sq("e1"), sq("a1"))[0])
    assert mn.named_move(board, sq("e1"), sq("g1"))[0] is None and mn.named_move(board, sq("e1"), sq("c1"))[0] is None
    # an empty square, the other side's piece
    assert mn.named_move(board, sq("d4"), sq("d5"))[0] is None and mn.named_move(board, sq("e8"), sq("e7"))[0] is None


def test_the_board_vector_is_what_the_decoder_is_graded_on():
    boards = random_boards(120, seed=5) + special_boards()
    graphs = ld.pack_views([ld.build_views(ld.fen_of(b), NONE)[0] for b in boards])
    classes = torch.from_numpy(np.stack([mn.square_classes_of(b) for b in boards]))
    assert torch.equal(classes, lje.square_classes(graphs)), "square for square, the graph's node features"
    assert int((classes == lje.SQUARE_CLASSES - 1).sum()) == 2, "the two en passant squares on offer"
    # a pawn that moved two squares with nothing able to capture it leaves no en passant square
    board = chess.Board(chess960=True)
    board.push_san("e4")
    assert board.ep_square is not None and (mn.square_classes_of(board) == lje.SQUARE_CLASSES - 1).sum() == 0
    x = mn.BoardInput("cpu")(boards)
    assert x.shape == (len(boards), mn.BOARD_DIM) == (len(boards), 64 * 14 + 4)
    assert torch.equal(x[:, :-4].view(len(boards), 64, 14).argmax(-1), classes) and torch.all(x[:, :-4].sum(1) == 64)
    both = chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w Kq - 0 1", chess960=True)
    assert mn.castling_rights_of(both).tolist() == [0, 1, 1, 0]
    both.turn = chess.BLACK
    assert mn.castling_rights_of(both).tolist() == [1, 0, 0, 1], "the side to move first"


def test_thinking_halts_each_position_on_its_own():
    torch.manual_seed(0)
    x = mn.BoardInput("cpu")(random_boards(24, seed=7))
    config = mn.MinotaurConfig(mn.BOARD_DIM, hidden=64, think_max=12, think_tolerance=0.02, head_hidden=32)
    model = mn.Minotaur(config)
    h, steps = model.think(x)
    assert h.shape == (24, 64) and steps.min() >= 1 and steps.max() < 12, "an untrained player settles within a few steps"
    for i in (0, 5, 23):                                    # alone or in a batch: the same state after the same steps
        alone, took = model.think(x[i:i + 1])
        assert int(took) == int(steps[i]) and torch.allclose(alone[0], h[i], atol=1e-5)
    # the tolerance decides: one step when anything counts as settled, every step when nothing does
    model.config.think_tolerance = 1e9
    assert model.think(x)[1].tolist() == [1] * 24
    model.config.think_tolerance = 0.0
    never, steps = model.think(x)
    assert steps.tolist() == [12] * 24
    # stopping at a looser tolerance is the same state as running that many steps
    model.config.think_tolerance = 0.05
    loose, took = model.think(x)
    assert took.max() < 12 and len(set(took.tolist())) >= 1
    model.config.think_tolerance = 0.0
    for count in set(took.tolist()):
        model.config.think_max = count
        rows = took == count
        assert torch.allclose(model.think(x[rows])[0], loose[rows], atol=1e-5)
    # the refined state carries gradient back to every part that made it
    model.config.think_max, model.config.think_tolerance = 12, 0.02
    model.think(x)[0].sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in list(model.cell.parameters()) + list(model.enter.parameters()))
    # steps set from outside: exactly that many on each position, whatever its state does or think_max says
    with torch.no_grad():
        settled, took = model.think(x)
        again, given = model.think(x, took)
        assert torch.equal(given, took) and torch.allclose(again, settled, atol=1e-5), "the steps it halts at, asked for outright"
        counts = torch.tensor([0, 1, 2, 5, 20, 3] * 4)
        forced, given = model.think(x, counts)
        assert torch.equal(given, counts)
        position = model.enter(model.norm(x))
        for i in range(6):
            h = torch.tanh(model.start(position[i:i + 1]))
            for _ in range(int(counts[i])):
                h = model.cell(position[i:i + 1], h)
            assert torch.allclose(forced[i], h[0], atol=1e-5), "each position on its own count"
        assert not torch.allclose(forced[4], forced[3], atol=1e-4), "twenty steps, past think_max, are not five"
        many = torch.randn(600, mn.BOARD_DIM)                   # a large batch works only on the positions with steps left
        counts = torch.randint(0, 9, (600,), generator=torch.Generator().manual_seed(1))
        whole = model.think(many, counts)[0]
        assert torch.allclose(whole[:300], model.think(many[:300], counts[:300])[0], atol=1e-5)
        assert torch.allclose(whole[300:], model.think(many[300:], counts[300:])[0], atol=1e-5)
    model.zero_grad()
    model.think(many, counts)[0].sum().backward()
    assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) and p.grad.abs().sum() > 0 for p in model.cell.parameters())
    counts = torch.tensor([0, 1, 2, 5, 20, 3] * 4)
    model.zero_grad()
    model.think(x, counts)[0].sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.cell.parameters())


def test_moves_are_drawn_from_the_distributions_they_are_scored_by():
    torch.manual_seed(1)
    x = mn.BoardInput("cpu")(random_boards(40, seed=9))
    for given in (True, False):
        model = mn.Minotaur(mn.MinotaurConfig(mn.BOARD_DIM, hidden=64, head_hidden=32, to_given_from=given))
        h, _ = model.think(x)
        table = model.move_table(h)
        assert table.shape == (40, 4096) and torch.allclose(table.sum(1), torch.ones(40), atol=1e-5)
        first = torch.softmax(model.from_logits(h), -1)
        assert torch.allclose(table.view(40, 64, 64).sum(2), first, atol=1e-5)
        if not given:                                       # separate choices: the table is their product
            second = torch.softmax(model.to_logits(h, torch.zeros(40, dtype=torch.long)), -1)
            assert torch.allclose(table.view(40, 64, 64), first[:, :, None] * second[:, None, :], atol=1e-6)
        else:                                               # the second choice depends on the first
            assert not torch.allclose(model.to_logits(h, torch.zeros(40, dtype=torch.long)),
                                      model.to_logits(h, torch.full((40,), 9)))
        g = torch.Generator().manual_seed(4)
        drawn = model.choose(h, g)
        again = model.choose(h, torch.Generator().manual_seed(4))
        assert torch.equal(drawn.from_square, again.from_square) and torch.equal(drawn.to_square, again.to_square)
        nothing = torch.zeros(40, dtype=torch.bool)
        log_prob, entropy, legal = model.log_prob(h, drawn, nothing)
        assert legal is None, "no legal squares given, no entropy over them"
        pair = (drawn.from_square * 64 + drawn.to_square)[:, None]
        assert torch.allclose(log_prob, table.gather(1, pair).squeeze(1).log(), atol=1e-4), "the table's probability of the pair"
        with_piece = model.log_prob(h, drawn, ~nothing)[0]
        piece = torch.log_softmax(model.promotion_logits(h, drawn.from_square, drawn.to_square), -1).gather(1, drawn.promotion[:, None]).squeeze(1)
        assert torch.allclose(with_piece, log_prob + piece, atol=1e-5), "the promotion choice counts only where it was used"
        assert entropy.shape == (40,) and bool((entropy > 0).all()) and bool((entropy <= 2 * np.log(64) + 1e-4).all())
        likeliest = model.choose(h, greedy=True)
        assert torch.equal(likeliest.from_square, model.from_logits(h).argmax(-1))
        assert torch.equal(likeliest.to_square, model.to_logits(h, likeliest.from_square).argmax(-1))
        # drawn often enough, the first squares follow their distribution
        many = torch.cat([model.choose(h[:1].expand(4000, -1), g).from_square for _ in range(5)])
        share = torch.bincount(many, minlength=64).float() / many.numel()
        assert (share - first[0]).abs().max() < 0.02
        # a temperature sharpens or flattens them
        cold = model.log_prob(h, likeliest, nothing, temperature=0.25)[0]
        assert bool((cold >= model.log_prob(h, likeliest, nothing)[0] - 1e-5).all())


def test_self_play_follows_the_rules_and_records_every_move():
    inputs = mn.BoardInput("cpu")
    start = chess.Board(chess960=True)
    fen = ld.fen_of(start)

    # ---- the fool's mate, in every game of the group: the side that moved first is mated ----
    mate = [[(sq("f2"), sq("f3"), 0)], [(sq("e7", False), sq("e5", False), 0)],
            [(sq("g2"), sq("g4"), 0)], [(sq("d8", False), sq("h4", False), 0)]]
    games = mn.play_games(Scripted(mate), inputs, [fen], mn.PlayConfig(group=3, max_plies=50))
    assert games.result.tolist() == [[-1.0] * 3] and games.end.tolist() == [[mn.CHECKMATE] * 3] and games.plies.tolist() == [[4] * 3]
    assert games.moves == 12 and bool(games.legal.all()) and not bool(games.promoted.any())
    assert games.features.shape == (4, mn.BOARD_DIM), "three games in the same position: the player is shown it once"
    assert games.row.tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3] and games.game.tolist() == [0, 1, 2] * 4
    assert games.starter.tolist() == [True] * 3 + [False] * 3 + [True] * 3 + [False] * 3
    board = start.copy()
    for ply, row in enumerate(games.features):              # each row is the position as it stood before the move
        assert torch.equal(row, inputs([board])[0])
        board.push(mn.named_move(board, *mate[ply][0])[0])
    assert games.think_steps.tolist() == [3] * 4

    # ---- a move against the rules loses on the spot: here the second player's, so the first one wins ----
    foul = [[(sq("e2"), sq("e4"), 0)], [(sq("e7", False), sq("e4", False), 0)]]
    games = mn.play_games(Scripted(foul), inputs, [fen], mn.PlayConfig(group=2, max_plies=50))
    assert games.result.tolist() == [[1.0, 1.0]] and games.end.tolist() == [[mn.ILLEGAL] * 2] and games.plies.tolist() == [[2, 2]]
    assert games.legal.tolist() == [True, True, False, False]

    # ---- games of one group part ways: one fouls at once, one fouls later, one is cut short ----
    apart = [[(0, 0, 0), (sq("e2"), sq("e4"), 0), (sq("d2"), sq("d4"), 0)],
             [(sq("e7", False), sq("e5", False), 0), (sq("d7", False), sq("d5", False), 0)],
             [(sq("a1"), sq("a5"), 0), (sq("c2"), sq("c4"), 0)],
             [(sq("d5", False), sq("c4", False), 0)]]
    games = mn.play_games(Scripted(apart), inputs, [fen], mn.PlayConfig(group=3, max_plies=4))
    assert games.result.tolist() == [[-1.0, -1.0, 0.0]]
    assert games.end.tolist() == [[mn.ILLEGAL, mn.ILLEGAL, mn.CAP]] and games.plies.tolist() == [[1, 3, 4]]
    assert games.game.tolist() == [0, 1, 2, 1, 2, 1, 2, 2] and games.legal.tolist() == [False, True, True, True, True, False, True, True]
    assert games.features.size(0) == 1 + 2 + 2 + 1, "the games stand in different positions after the first move"
    s = mn.summary(games, think_max=3)
    assert s["games"] == 3 and s["moves"] == 8 and abs(s["plies_per_game"] - 8 / 3) < 1e-6
    assert abs(s["first_move_legal"] - 2 / 3) < 1e-6 and abs(s["moves_legal"] - 6 / 8) < 1e-6
    assert abs(s["end_illegal_move"] - 2 / 3) < 1e-6 and abs(s["end_still_going"] - 1 / 3) < 1e-6
    assert s["groups_with_signal"] == 1.0 and s["think_at_cap"] == 1.0 and abs(s["decisive"] - 2 / 3) < 1e-6

    # ---- draws: stalemate, and a position repeated three times ----
    stale = ld.fen_of(chess.Board("7k/5K2/8/6Q1/8/8/8/8 w - - 0 1", chess960=True))
    games = mn.play_games(Scripted([[(sq("g5"), sq("g6"), 0)]]), inputs, [stale], mn.PlayConfig(group=1, max_plies=10))
    assert games.result.tolist() == [[0.0]] and games.end.tolist() == [[mn.STALEMATE]]
    shuffle = [[(sq("g1"), sq("f3"), 0)], [(sq("g8", False), sq("f6", False), 0)],
               [(sq("f3"), sq("g1"), 0)], [(sq("f6", False), sq("g8", False), 0)]] * 2
    games = mn.play_games(Scripted(shuffle), inputs, [fen], mn.PlayConfig(group=1, max_plies=50))
    assert games.result.tolist() == [[0.0]] and games.end.tolist() == [[mn.REPETITION]] and games.plies.tolist() == [[8]]

    # ---- two starting positions, the second with the other side to move: groups stay apart ----
    black = ld.fen_of(chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1", chess960=True))
    two = [[(sq("e2"), sq("e4"), 0)] * 2 + [(sq("e7", False), sq("e5", False), 0)] * 2, [(0, 0, 0)]]
    games = mn.play_games(Scripted(two), inputs, [fen, black], mn.PlayConfig(group=2, max_plies=10))
    assert games.result.tolist() == [[1.0, 1.0], [1.0, 1.0]] and games.features.size(0) == 2 + 2

    # ---- an untrained player, drawing its own moves: nearly every game is lost by its first move ----
    torch.manual_seed(0)
    model = mn.Minotaur(mn.MinotaurConfig(mn.BOARD_DIM, hidden=32, head_hidden=32))
    starts = [ld.fen_of(b) for b in random_boards(6, seed=11)]
    games = mn.play_games(model, inputs, starts, mn.PlayConfig(group=8, max_plies=6), torch.Generator().manual_seed(0))
    assert games.result.shape == (6, 8) and games.features.size(0) >= 6
    lost_at_once = (games.end == mn.ILLEGAL) & (games.plies == 1)
    assert bool((games.result[lost_at_once] == -1).all()) and float(lost_at_once.float().mean()) > 0.8
    assert model.training, "the player is handed back in training mode"
    # replayed from the record, every game is what the record says
    for g in range(48):
        board = chess.Board(starts[g // 8], chess960=True)
        rows = (games.game == g).nonzero().squeeze(1).tolist()
        assert len(rows) == int(games.plies.flatten()[g])
        for count, r in enumerate(rows):
            assert torch.equal(games.features[games.row[r]], inputs([board])[0]) and bool(games.starter[r]) == (count % 2 == 0)
            move, promotes = mn.named_move(board, int(games.choice.from_square[r]), int(games.choice.to_square[r]), int(games.choice.promotion[r]))
            assert (move is not None) == bool(games.legal[r]) and promotes == bool(games.promoted[r])
            if move is None:
                assert r == rows[-1] and int(games.end.flatten()[g]) == mn.ILLEGAL
                assert float(games.result.flatten()[g]) == (-1.0 if count % 2 == 0 else 1.0)
            else:
                board.push(move)


def test_a_game_is_judged_against_its_own_group():
    result = torch.tensor([[-1.0, -1.0, -1.0, 1.0], [0.0, 0.0, 0.0, 0.0], [1.0, 0.0, -1.0, 0.0]])
    plain = mn.group_advantages(result, normalize=False)
    assert torch.allclose(plain, torch.tensor([[-0.5, -0.5, -0.5, 1.5], [0.0] * 4, [1.0, 0.0, -1.0, 0.0]]))
    scaled = mn.group_advantages(result)
    assert torch.allclose(scaled.mean(1), torch.zeros(3), atol=1e-6) and torch.all(scaled[1] == 0), "a group that ended alike teaches nothing"
    assert torch.allclose(scaled[[0, 2]].std(1, unbiased=False), torch.ones(2), atol=1e-5)
    assert torch.allclose(scaled[0], torch.tensor([-1.0, -1.0, -1.0, 3.0]) / 3 ** 0.5, atol=1e-5), "the one game that won stands out"

    # the loss: minus log-probability times the game's advantage, with the sign of the side that moved
    torch.manual_seed(2)
    model = mn.Minotaur(mn.MinotaurConfig(mn.BOARD_DIM, hidden=48, head_hidden=32))
    features = mn.BoardInput("cpu")(random_boards(5, seed=13))
    rows = torch.tensor([0, 0, 1, 2, 3, 3, 4])
    choice = mn.Choice(torch.tensor([8, 9, 52, 12, 1, 6, 48]), torch.tensor([16, 25, 36, 28, 18, 21, 56]), torch.tensor([0, 1, 2, 3, 0, 1, 2]))
    games = mn.Games(features=features, think_steps=torch.full((5,), 2), row=rows, choice=choice,
                     promoted=torch.tensor([False] * 6 + [True]), game=torch.tensor([0, 1, 0, 1, 2, 3, 3]),
                     starter=torch.tensor([True, True, False, False, True, True, False]), legal=torch.ones(7, dtype=torch.bool),
                     result=torch.tensor([[1.0, -1.0], [0.0, 1.0]]), end=torch.zeros(2, 2, dtype=torch.long),
                     plies=torch.tensor([[2, 2], [1, 2]]))
    h, _ = model.think(features)
    log_prob = model.log_prob(h[rows], choice, games.promoted)[0]
    advantage = torch.tensor([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0])       # games 0-3: +1, -1, -1, +1; the second player's negated
    wanted = -(advantage * log_prob).sum() / 7
    target = float(wanted.detach())
    expected = torch.autograd.grad(wanted, list(model.parameters()), allow_unused=True)
    for chunk in (4096, 2, 1):
        model.zero_grad()
        stats = mn.learn_from(model, games, chunk=chunk)
        assert abs(stats["loss"] - target) < 1e-5 and stats["moves_with_signal"] == 1.0
        for p, e in zip(model.parameters(), expected):
            if e is not None:
                assert torch.allclose(p.grad, e, atol=1e-5), "the same gradient however the positions are split up"
    model.zero_grad()
    bonus = mn.learn_from(model, games, entropy_weight=0.1)
    assert bonus["entropy"] > 0 and abs(bonus["loss"] - target) < 1e-5
    # games that all ended alike leave no gradient
    games.result = torch.zeros(2, 2)
    model.zero_grad()
    assert mn.learn_from(model, games)["moves_with_signal"] == 0.0
    assert all(p.grad is None or float(p.grad.abs().sum()) == 0 for p in model.parameters())


def two_move_games(result: torch.Tensor, features: torch.Tensor) -> mn.Games:
    """Games of two moves each, one by either side, every move made in the one position of `features`."""
    count = result.numel()
    game = torch.arange(count).repeat(2)                        # ply by ply: every game's first move, then its second
    choice = mn.Choice((torch.arange(2 * count) * 5) % 64, (torch.arange(2 * count) * 11 + 3) % 64, torch.zeros(2 * count, dtype=torch.long))
    return mn.Games(features=features, think_steps=torch.full((features.size(0),), 2), row=torch.zeros(2 * count, dtype=torch.long),
                    choice=choice, promoted=torch.zeros(2 * count, dtype=torch.bool), game=game,
                    starter=torch.arange(2 * count) < count, legal=torch.ones(2 * count, dtype=torch.bool), result=result,
                    end=torch.zeros_like(result, dtype=torch.long), plies=torch.full_like(result, 2, dtype=torch.long))


def test_a_draw_can_be_made_to_cost_both_sides():
    torch.manual_seed(5)
    model = mn.Minotaur(mn.MinotaurConfig(mn.BOARD_DIM, hidden=48, head_hidden=32))
    features = mn.BoardInput("cpu")(random_boards(1, seed=31))
    # for the side that moved first: a win, two draws and a loss; four draws; two wins and two draws
    result = torch.tensor([[1.0, 0.0, 0.0, -1.0], [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]])
    games = two_move_games(result, features)
    first, second = games.starter, ~games.starter

    # at 0, as ever: the second side's advantage is the first side's with the other sign
    usual = mn.group_advantages(result).flatten()[games.game]
    assert torch.equal(mn.side_advantages(games), torch.where(first, usual, -usual))
    assert torch.equal(mn.side_advantages(games, draw_result=0.0), mn.side_advantages(games))

    # a draw worth -1/3 to both: each side's results against that side's own group mean
    plain = mn.side_advantages(games, normalize=False, draw_result=-1 / 3)
    wanted_first = torch.tensor([7 / 6, -1 / 6, -1 / 6, -5 / 6, 0, 0, 0, 0, 2 / 3, 2 / 3, -2 / 3, -2 / 3])
    wanted_second = torch.tensor([-5 / 6, -1 / 6, -1 / 6, 7 / 6, 0, 0, 0, 0, -1 / 3, -1 / 3, 1 / 3, 1 / 3])
    assert torch.allclose(plain[first], wanted_first, atol=1e-6) and torch.allclose(plain[second], wanted_second, atol=1e-6)
    assert float(plain[first][1]) < 0 and float(plain[second][1]) < 0, "the same draw is below its group for both sides"
    assert float(plain[second][10]) > 0, "and still better than the losses around it"
    zero_sum = mn.side_advantages(games, normalize=False)
    assert torch.allclose((plain - zero_sum)[first][[0, 3]], torch.full((2,), 1 / 6), atol=1e-6), "decisive games gain what the draws lose"

    # over the group's spread, it is the 0 / 1 / 3 scoring exactly, counted for each side
    scaled = mn.side_advantages(games, draw_result=-1 / 3)
    points_first = torch.where(result > 0, 3.0, torch.where(result == 0, 1.0, 0.0))
    points_second = torch.where(result < 0, 3.0, torch.where(result == 0, 1.0, 0.0))
    assert torch.allclose(scaled[first], mn.group_advantages(points_first).flatten(), atol=1e-5)
    assert torch.allclose(scaled[second], mn.group_advantages(points_second).flatten(), atol=1e-5)
    assert torch.all(scaled[4:8] == 0) and torch.all(scaled[16:20] == 0), "a group that ended alike still teaches nothing"

    # the loss is the one written down, with the decay of a move's share on top
    h, _ = model.think(features)
    log_prob = model.log_prob(h[games.row], games.choice, games.promoted)[0]
    wanted = float((-(scaled * log_prob).sum() / games.moves).detach())
    share = 0.9 ** mn.moves_to_end(games).float()
    assert sorted(set(mn.moves_to_end(games).tolist())) == [0, 1]
    decayed = float((-(scaled * share * games.moves / share.sum() * log_prob).sum() / games.moves).detach())
    for chunk in (4096, 1):
        model.zero_grad()
        assert abs(mn.learn_from(model, games, chunk=chunk, draw_result=-1 / 3)["loss"] - wanted) < 1e-5
        model.zero_grad()
        assert abs(mn.learn_from(model, games, chunk=chunk, draw_result=-1 / 3, credit_decay=0.9)["loss"] - decayed) < 1e-5
    model.zero_grad()
    usual_loss = float((-(mn.side_advantages(games) * log_prob).sum() / games.moves).detach())
    assert abs(mn.learn_from(model, games)["loss"] - usual_loss) < 1e-5 and abs(usual_loss - wanted) > 1e-4


def games_of(lengths: List[int], result: List[float], dim: int = 8) -> mn.Games:
    """Made-up games of one group with the given numbers of moves, recorded ply by ply as self-play does, a position of its own for every move."""
    game, starter = [], []
    for ply in range(max(lengths)):
        for g, moves in enumerate(lengths):
            if moves > ply:
                game.append(g)
                starter.append(ply % 2 == 0)
    s = len(game)
    return mn.Games(features=torch.randn(s, dim), think_steps=torch.full((s,), 2), row=torch.arange(s),
                    choice=mn.Choice((torch.arange(s) * 5) % 64, (torch.arange(s) * 11 + 3) % 64, torch.zeros(s, dtype=torch.long)),
                    promoted=torch.zeros(s, dtype=torch.bool), game=torch.tensor(game), starter=torch.tensor(starter),
                    legal=torch.ones(s, dtype=torch.bool), result=torch.tensor([result]),
                    end=torch.zeros(1, len(lengths), dtype=torch.long), plies=torch.tensor([lengths]))


def test_the_critic_is_taught_how_games_ended_and_how_far_off():
    # the classes of distance: move by move to 32, in twos to 64, in fours to 128, in eights to 256, then one for the rest
    assert mn.DISTANCES == 81 and (mn.LOSS, mn.DRAW, mn.WIN) == (0, 1, 2)
    edges = torch.tensor(mn.DISTANCE_EDGES)
    for distance, wanted in ((1, 0), (2, 1), (32, 31), (33, 32), (34, 32), (35, 33), (64, 47), (65, 48), (68, 48), (69, 49),
                             (128, 63), (129, 64), (136, 64), (137, 65), (256, 79), (257, 80), (300, 80)):
        assert int(torch.bucketize(torch.tensor(distance), edges)) == wanted, distance
    worth = mn.distance_discounts(0.9)
    assert worth.shape == (81,) and abs(float(worth[0]) - 1) < 1e-6 and abs(float(worth[1]) - 0.9) < 1e-6
    assert abs(float(worth[31]) - 0.9 ** 31) < 1e-7 and abs(float(worth[32]) - (0.9 ** 32 + 0.9 ** 33) / 2) < 1e-7
    assert abs(float(worth[80]) - 0.9 ** 256) < 1e-9 and torch.all(mn.distance_discounts(1.0) == 1)

    # what it is taught: three games of 3, 2 and 1 moves; the first mover won the first, lost the second, drew the third
    torch.manual_seed(8)
    games = games_of([3, 2, 1], [1.0, -1.0, 0.0])
    assert games.game.tolist() == [0, 1, 2, 0, 1, 0] and mn.moves_to_end(games).tolist() == [2, 1, 0, 1, 0, 0]
    outcome, distance = mn.critic_labels(games)
    assert outcome.tolist() == [mn.WIN, mn.LOSS, mn.DRAW, mn.LOSS, mn.WIN, mn.WIN], "each move by how its game ended for the side that made it"
    assert distance.tolist() == [2, 1, 0, 1, 0, 0]

    # a value from its answer: wins less losses, each discounted by how far off; a draw is worth nothing
    def sure(how: int, far: int) -> torch.Tensor:
        logits = torch.full((3, mn.DISTANCES), -50.0)
        logits[how, far] = 50.0
        return logits

    answers = torch.stack([sure(mn.WIN, 2), sure(mn.LOSS, 1), sure(mn.DRAW, 5), sure(mn.WIN, 0), torch.zeros(3, mn.DISTANCES)])
    assert torch.allclose(mn.critic_value(answers, 0.9), torch.tensor([0.81, -0.9, 0.0, 1.0, 0.0]), atol=1e-6)
    assert torch.allclose(mn.critic_value(answers, 1.0), torch.tensor([1.0, -1.0, 0.0, 1.0, 0.0]), atol=1e-6)
    half = sure(mn.WIN, 0)
    half[mn.LOSS, 3] = 50.0                                       # as likely won at once as lost in four moves
    assert abs(float(mn.critic_value(half[None], 0.9)) - (1 - 0.9 ** 3) / 2) < 1e-6

    # a critic that knows nothing: no values, so each move gets its game's result, discounted
    critic = mn.Critic(8, hidden=16)
    assert critic(games.features).shape == (6, 3, mn.DISTANCES) and (critic.input_dim, critic.hidden) == (8, 16)
    with torch.no_grad():
        critic.head.weight.zero_(), critic.head.bias.zero_()
    advantage, facts = mn.judged(critic, games, 0.9, 1.0)
    assert torch.allclose(advantage, torch.tensor([0.81, -0.9, 0.0, -0.9, 1.0, 1.0]), atol=1e-6)
    assert abs(facts["critic_loss"] - float(np.log(3 * mn.DISTANCES))) < 1e-5 and abs(facts["critic_explains"]) < 1e-6

    # taught those games until it knows how each ends, nothing is left to credit: every move led where it was expected to
    torch.manual_seed(9)
    critic = mn.Critic(8, hidden=32)
    optimizer = torch.optim.Adam(critic.parameters(), lr=0.01)
    before = mn.judged(critic, games, 0.9, 0.7)[1]
    fit = mn.fit_critic(critic, optimizer, games, passes=300)
    advantage, after = mn.judged(critic, games, 0.9, 0.7)
    assert fit["critic_fit"] < before["critic_loss"] and after["critic_loss"] < 0.05 < before["critic_loss"]
    assert after["critic_right"] == 1.0 and after["critic_explains"] > 0.99 and float(advantage.abs().max()) < 0.05
    assert after["advantage_spread"] < 0.05 < before["advantage_spread"]
    # the order its moves are gone over in comes from the generator given: the same generator, the same critic
    twins = []
    for _ in range(2):
        torch.manual_seed(9)
        twin = mn.Critic(8, hidden=32)
        mn.fit_critic(twin, torch.optim.Adam(twin.parameters(), lr=0.01), games, passes=3, batch=2, generator=torch.Generator().manual_seed(4))
        twins.append(twin.state_dict())
    assert all(torch.equal(twins[0][k], twins[1][k]) for k in twins[0])


def test_a_move_is_judged_by_what_it_did_to_the_critics_value():
    torch.manual_seed(10)
    games = games_of([5, 2, 4, 3], [1.0, -1.0, 0.0, 0.0])
    s, count = games.moves, 4
    value = torch.rand(s) * 2 - 1
    left = mn.moves_to_end(games).float()
    result = games.result.flatten()[games.game]
    mine = torch.where(games.starter, result, -result)

    def by_hand(discount: float, trace: float) -> torch.Tensor:
        out = torch.zeros(s)
        for g in range(count):
            rows = [i for i in range(s) if int(games.game[i]) == g]              # the game's moves in the order made
            steps = []
            for t, i in enumerate(rows):
                after = float(mine[i]) if t == len(rows) - 1 else -discount * float(value[rows[t + 1]])
                steps.append(after - float(value[i]))
            for t, i in enumerate(rows):
                out[i] = sum((-discount * trace) ** more * steps[t + more] for more in range(len(rows) - t))
        return out

    for discount, trace in ((0.99, 0.9), (0.9, 1.0), (1.0, 0.0), (0.97, 0.5), (1.0, 1.0)):
        advantage, came = mn.critic_advantages(games, value, discount, trace)
        assert torch.allclose(advantage, by_hand(discount, trace), atol=1e-5), (discount, trace)
        assert torch.allclose(came, discount ** left * mine, atol=1e-6)
        if trace == 1.0:
            assert torch.allclose(advantage, came - value, atol=1e-5), "a baseline only: the discounted result less the value"
        # a critic that knows nothing leaves the rule of credit_decay; one that knows every result leaves nothing
        nothing = mn.critic_advantages(games, torch.zeros(s), discount, trace)[0]
        assert torch.allclose(nothing, (discount * trace) ** left * mine, atol=1e-6)
        assert float(mn.critic_advantages(games, came, discount, trace)[0].abs().max()) < 1e-6
    # trace 0: a move's own step, the next position being the other side's
    own = mn.critic_advantages(games, value, 0.9, 0.0)[0]
    assert abs(float(own[0]) - (-0.9 * float(value[4]) - float(value[0]))) < 1e-6        # (game 0's second move is row 4)
    last = int((left == 0).nonzero()[0])
    assert abs(float(own[last]) - (float(mine[last]) - float(value[last]))) < 1e-6

    # on the scale of the group rule: with no values, and a group whose results average 0, the two rules are one
    scale = mn.credit_scale(games, 0.9)
    assert abs(scale - s / float((0.9 ** left).sum())) < 1e-6 and mn.credit_scale(games, 1.0) == 1.0
    nothing = mn.critic_advantages(games, torch.zeros(s), 0.9, 1.0)[0]
    assert torch.allclose(nothing * scale, mn.game_advantages(games, normalize=False, credit_decay=0.9), atol=1e-5)
    assert torch.allclose(mn.move_weights(games), torch.full((s,), 1 / s))
    assert torch.allclose(mn.move_weights(games, per_game=True), 1 / (games.plies.flatten()[games.game].float() * count))


def test_a_later_pass_counts_a_move_by_how_its_probability_has_moved():
    torch.manual_seed(11)
    model = mn.Minotaur(mn.MinotaurConfig(mn.BOARD_DIM, hidden=48, head_hidden=32))
    features = mn.BoardInput("cpu")(random_boards(5, seed=13))
    rows = torch.tensor([0, 0, 1, 2, 3, 3, 4])
    choice = mn.Choice(torch.tensor([8, 9, 52, 12, 1, 6, 48]), torch.tensor([16, 25, 36, 28, 18, 21, 56]), torch.tensor([0, 1, 2, 3, 0, 1, 2]))
    games = mn.Games(features=features, think_steps=torch.full((5,), 2), row=rows, choice=choice,
                     promoted=torch.tensor([False] * 6 + [True]), game=torch.tensor([0, 1, 0, 1, 2, 3, 3]),
                     starter=torch.tensor([True, True, False, False, True, True, False]), legal=torch.ones(7, dtype=torch.bool),
                     result=torch.tensor([[1.0, -1.0], [0.0, 1.0]]), end=torch.zeros(2, 2, dtype=torch.long),
                     plies=torch.tensor([[2, 2], [1, 2]]))
    advantage = torch.tensor([0.7, -1.2, 0.4, 2.0, -0.3, 0.9, -1.5])
    weight = mn.move_weights(games)
    parameters = list(model.parameters())

    def gradient_of(wanted: torch.Tensor):
        return torch.autograd.grad(wanted, parameters, allow_unused=True)

    def same(expected) -> bool:
        return all(e is None or torch.allclose(p.grad, e, atol=1e-5) for p, e in zip(parameters, expected))

    def now() -> torch.Tensor:
        h, _ = model.think(features)
        return model.log_prob(h[rows], choice, games.promoted)[0]

    # the first pass: advantage times log-probability, and the log-probabilities handed back
    first = gradient_of(-(weight * advantage * now()).sum())
    model.zero_grad()
    stats, played_with = mn.policy_pass(model, games, advantage, weight)
    assert same(first) and torch.allclose(played_with, now().detach(), atol=1e-6) and not played_with.requires_grad
    assert abs(stats["loss"] + float((weight * advantage * played_with).sum())) < 1e-5 and "moved" not in stats

    # a later pass before anything has moved: the same gradient
    for chunk in (4096, 2, 1):
        model.zero_grad()
        stats, again = mn.policy_pass(model, games, advantage, weight, old_log_prob=played_with, chunk=chunk)
        assert same(first), "at a ratio of 1 a later pass is the first"
        assert abs(stats["loss"] + float((weight * advantage).sum())) < 1e-5 and abs(stats["moved"]) < 1e-6 and stats["clipped"] == 0.0
        assert torch.allclose(again, played_with, atol=1e-6)

    # once it has moved: four moves now twice as likely as when played, three half as likely, all past a clip of 0.2.
    # A move pushed further the way it has already gone too far counts no more: likelier and still wanted, or
    # less likely and still unwanted. The others count by their ratio.
    shift = torch.tensor([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0]) * float(np.log(2.0))
    then = played_with - shift
    ratio = (now() - then).exp()
    assert torch.allclose(ratio.detach(), torch.tensor([2.0, 2.0, 2.0, 2.0, 0.5, 0.5, 0.5]), atol=1e-5)
    counts = torch.tensor([False, True, False, False, False, True, False])      # likelier but unwanted; less likely but wanted
    expected = gradient_of(-(weight * advantage * ratio)[counts].sum())
    wanted_loss = -float((weight * advantage * torch.tensor([1.2, 2.0, 1.2, 1.2, 0.8, 0.5, 0.8])).sum())
    for chunk in (4096, 2):
        model.zero_grad()
        stats, _ = mn.policy_pass(model, games, advantage, weight, old_log_prob=then, clip=0.2, chunk=chunk)
        assert same(expected)
        assert abs(stats["loss"] - wanted_loss) < 1e-5 and abs(stats["clipped"] - 1.0) < 1e-6
        assert abs(stats["moved"] - float((weight * -shift).sum())) < 1e-5
    # with a clip wide enough to hold them all, every move counts by its ratio
    model.zero_grad()
    stats, _ = mn.policy_pass(model, games, advantage, weight, old_log_prob=then, clip=1.5)
    assert same(gradient_of(-(weight * advantage * (now() - then).exp()).sum())) and stats["clipped"] == 0.0
    # the entropy bonus rides on every pass
    model.zero_grad()
    plain = mn.policy_pass(model, games, advantage, weight, old_log_prob=then)[0]
    model.zero_grad()
    bonus = mn.policy_pass(model, games, advantage, weight, entropy_weight=0.1, old_log_prob=then)[0]
    assert bonus["entropy"] > 0 and abs(bonus["loss"] - plain["loss"]) < 1e-6


def test_steps_drawn_at_random_are_the_steps_graded():
    torch.manual_seed(6)
    boards = random_boards(4, seed=37)
    starts = [ld.fen_of(b) for b in boards]
    inputs = mn.BoardInput("cpu")
    model = mn.Minotaur(mn.MinotaurConfig(mn.BOARD_DIM, hidden=48, think_max=6, head_hidden=32))
    play = mn.PlayConfig(group=4, max_plies=8, mask=True, think_random=(2, 9))
    games = mn.play_games(model, inputs, starts, play, torch.Generator().manual_seed(0))
    steps = games.think_steps
    assert games.think_given and int(steps.min()) >= 2 and int(steps.max()) <= 9 and len(set(steps.tolist())) > 3
    assert int(steps.max()) > 6, "the range is the range asked for, past think_max too"
    assert steps.numel() == games.features.size(0) and bool(games.legal.all())
    again = mn.play_games(model, inputs, starts, play, torch.Generator().manual_seed(0))
    assert torch.equal(again.think_steps, steps) and torch.equal(again.choice.to_square, games.choice.to_square)
    usual = mn.play_games(model, inputs, starts, mn.PlayConfig(group=4, max_plies=8, mask=True), torch.Generator().manual_seed(0))
    assert not usual.think_given and int(usual.think_steps.max()) <= 6

    # the loss scores every move from the state after the steps its position took in the game
    games.result = torch.tensor([[1.0, -1.0, 0.0, 1.0]] * 4)    # (games cut short all end alike: give them results to learn from)
    with torch.no_grad():
        h, _ = model.think(games.features, steps)
        settled, _ = model.think(games.features)
        assert not torch.allclose(h, settled, atol=1e-4)
        log_prob = model.log_prob(h[games.row], games.choice, games.promoted, 1.0, games.from_allowed[games.row], games.to_allowed, True)[0]
        halted = model.log_prob(settled[games.row], games.choice, games.promoted, 1.0, games.from_allowed[games.row], games.to_allowed, True)[0]
        advantage = mn.side_advantages(games)
        wanted, other = float(-(advantage * log_prob).sum() / games.moves), float(-(advantage * halted).sum() / games.moves)
    assert abs(wanted - other) > 1e-6
    for chunk in (4096, 3):
        model.zero_grad()
        assert abs(mn.learn_from(model, games, chunk=chunk)["loss"] - wanted) < 1e-5
    assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.cell.parameters())

    # the moves themselves are named from those states: drawn almost without chance, they are the likeliest there
    sharp = mn.play_games(model, inputs, starts, mn.PlayConfig(group=2, max_plies=6, mask=True, temperature=1e-4, think_random=(3, 3)),
                          torch.Generator().manual_seed(1))
    assert sharp.think_steps.tolist() == [3] * sharp.features.size(0)
    with torch.no_grad():
        h3, _ = model.think(sharp.features, sharp.think_steps)
        best = model.from_logits(h3).masked_fill(~sharp.from_allowed, float("-inf")).argmax(-1)
    assert torch.equal(best[sharp.row], sharp.choice.from_square)

    # a player given a set depth takes it on every position when no steps are given; steps given still count before it;
    # and it halts again once the depth is taken away
    with torch.no_grad():
        settled, took = model.think(games.features)
        model.think_fixed = 4
        held, given = model.think(games.features)
        assert given.tolist() == [4] * games.features.size(0)
        assert torch.allclose(held, model.think(games.features, torch.full_like(took, 4))[0], atol=1e-6)
        assert torch.allclose(model.think(games.features, took)[0], settled, atol=1e-5)
        fixed = mn.play_games(model, inputs, starts, mn.PlayConfig(group=2, max_plies=4, mask=True), torch.Generator().manual_seed(2))
        assert not fixed.think_given and fixed.think_steps.tolist() == [4] * fixed.features.size(0)
        model.think_fixed = None
        assert torch.equal(model.think(games.features)[1], took)
    assert (mn.played_depth(8, 16), mn.played_depth(1, 16), mn.played_depth(3, 3), mn.played_depth(0, 0)) == (12, 8, 3, None)
    for wrong in ((0, 3), (4, 2)):
        try:
            mn.play_games(model, inputs, starts, mn.PlayConfig(group=2, max_plies=2, think_random=wrong))
            raise AssertionError("a range of steps that is none")
        except ValueError:
            pass


def test_the_mask_and_the_entropy_over_legal_moves():
    torch.manual_seed(3)
    boards = random_boards(30, seed=31) + special_boards()
    n = len(boards)
    x = mn.BoardInput("cpu")(boards)
    tables = torch.from_numpy(np.stack([mn.legal_table(b) for b in boards]))
    for board, table in zip(boards, tables):
        assert sorted(table.flatten().nonzero().squeeze(1).tolist()) == ld.legal_codes(board)
    model = mn.Minotaur(mn.MinotaurConfig(mn.BOARD_DIM, hidden=64, head_hidden=32))
    h, _ = model.think(x)
    rows = torch.arange(n)

    # ---- with the mask on, only legal moves are named: drawn or likeliest ----
    for greedy in (False, True):
        for seed in range(3):
            pick = model.choose(h, torch.Generator().manual_seed(seed), greedy=greedy, allowed=tables)
            assert bool(tables[rows, pick.from_square, pick.to_square].all())
            assert all(mn.named_move(b, int(a), int(c), int(d))[0] is not None
                       for b, a, c, d in zip(boards, pick.from_square, pick.to_square, pick.promotion))
    free = model.choose(h, torch.Generator().manual_seed(0))
    assert not bool(tables[rows, free.from_square, free.to_square].all()), "without it an untrained player fouls"

    # ---- and scored: a position's legal moves share all the probability, as the two choices divide it ----
    nothing = torch.zeros(1, dtype=torch.bool)
    for i in (0, 7, n - 4, n - 1):
        pairs = tables[i].nonzero()
        one = mn.Choice(pairs[:, 0], pairs[:, 1], torch.zeros(len(pairs), dtype=torch.long))
        log_prob, entropy, legal = model.log_prob(h[i:i + 1].expand(len(pairs), -1), one, nothing.expand(len(pairs)),
                                                  from_allowed=tables[i].any(-1).expand(len(pairs), -1),
                                                  to_allowed=tables[i][pairs[:, 0]], masked=True)
        assert abs(float(log_prob.exp().sum()) - 1.0) < 1e-4 and torch.equal(entropy, legal)
        q_from = torch.softmax(model.from_logits(h[i:i + 1]).masked_fill(~tables[i].any(-1), float("-inf")), -1)[0]
        for j, (a, b) in enumerate(pairs.tolist()):
            q_to = torch.softmax(model.to_logits(h[i:i + 1], torch.tensor([a])).masked_fill(~tables[i][a], float("-inf")), -1)[0]
            assert abs(float(log_prob[j]) - float((q_from[a] * q_to[b]).log())) < 1e-4
            wanted = -(q_from[q_from > 0] * q_from[q_from > 0].log()).sum() - (q_to[q_to > 0] * q_to[q_to > 0].log()).sum()
            assert abs(float(entropy[j]) - float(wanted)) < 1e-4
    try:
        model.log_prob(h, free, nothing.expand(n), masked=True)
        raise AssertionError("masked moves scored without their legal squares")
    except ValueError:
        pass

    # ---- without the mask: the same log-probabilities as ever, and the entropy over the legal squares beside them ----
    plain = model.log_prob(h, free, nothing.expand(n))
    may_leave, may_reach = tables.any(-1), tables[rows, free.from_square]
    log_prob, entropy, legal = model.log_prob(h, free, nothing.expand(n), from_allowed=may_leave, to_allowed=may_reach)
    assert torch.allclose(log_prob, plain[0]) and torch.allclose(entropy, plain[1]), "the legal squares change nothing in the answer"
    stuck = ~may_reach.any(-1)
    assert bool(stuck.any()) and bool((~stuck).any()), "some chosen squares hold nothing that may move, some do"
    for i in range(n):
        q_from = torch.softmax(model.from_logits(h[i:i + 1]).masked_fill(~may_leave[i], float("-inf")), -1)[0]
        wanted = -(q_from[q_from > 0] * q_from[q_from > 0].log()).sum()
        if not bool(stuck[i]):
            q_to = torch.softmax(model.to_logits(h[i:i + 1], free.from_square[i:i + 1]).masked_fill(~may_reach[i], float("-inf")), -1)[0]
            wanted = wanted - (q_to[q_to > 0] * q_to[q_to > 0].log()).sum()
        assert abs(float(legal[i]) - float(wanted)) < 1e-4, "nothing for the second choice when the first is no piece that may move"
    assert bool((legal <= entropy + 1e-4).all()), "fewer squares to spread over"
    # it spreads the choice among the legal squares and moves no weight toward or away from the others
    model.zero_grad()
    model.log_prob(h[:1], mn.Choice(free.from_square[:1], free.to_square[:1], free.promotion[:1]), nothing,
                   from_allowed=may_leave[:1], to_allowed=may_reach[:1])[2].sum().backward()
    pull = model.from_head.bias.grad
    assert bool(torch.isfinite(pull).all()) and float(pull[~may_leave[0]].abs().max()) == 0.0 and float(pull[may_leave[0]].abs().max()) > 0
    assert abs(float(pull.sum())) < 1e-5

    # ---- self-play with the mask on never fouls, and its record holds the legal squares ----
    inputs = mn.BoardInput("cpu")
    starts = [ld.fen_of(b) for b in boards[:4]]
    games = mn.play_games(model, inputs, starts, mn.PlayConfig(group=4, max_plies=10, mask=True), torch.Generator().manual_seed(0))
    assert games.masked and bool(games.legal.all()) and not bool((games.end == mn.ILLEGAL).any())
    assert games.from_allowed.shape == (games.features.size(0), 64) and games.to_allowed.shape == (games.moves, 64)
    assert bool(games.to_allowed.gather(1, games.choice.to_square[:, None]).all())
    for g in range(16):
        board = chess.Board(starts[g // 4], chess960=True)
        for r in (games.game == g).nonzero().squeeze(1).tolist():
            table = torch.from_numpy(mn.legal_table(board))
            assert torch.equal(games.from_allowed[games.row[r]], table.any(-1))
            assert torch.equal(games.to_allowed[r], table[int(games.choice.from_square[r])])
            board.push(mn.named_move(board, int(games.choice.from_square[r]), int(games.choice.to_square[r]), int(games.choice.promotion[r]))[0])
    out = mn.play_random_mover(model, inputs, starts, random.Random(0), max_plies=12, mask=True)
    assert out["lost_by_illegal_move"] == 0.0

    # the loss of masked games is scored under the mask; every game can weigh the same instead of every move
    h2, _ = model.think(games.features)
    log_prob, entropy, legal = model.log_prob(h2[games.row], games.choice, games.promoted, 1.0,
                                              games.from_allowed[games.row], games.to_allowed, True)
    advantage = mn.group_advantages(games.result).flatten()[games.game]
    advantage = torch.where(games.starter, advantage, -advantage)
    per_move = float((-(advantage * log_prob).sum() / games.moves).detach())
    weights = 1.0 / (games.plies.flatten()[games.game].float() * 16)
    assert abs(float(weights.sum()) - 1.0) < 1e-5
    per_game = float((-(weights * advantage * log_prob).sum()).detach())
    for chunk in (4096, 3):
        model.zero_grad()
        stats = mn.learn_from(model, games, entropy_weight=0.1, chunk=chunk)
        assert abs(stats["loss"] - per_move) < 1e-5 and abs(stats["entropy"] - float(entropy.mean())) < 1e-5
        assert abs(stats["legal_entropy"] - stats["entropy"]) < 1e-6, "under the mask the two are one"
        model.zero_grad()
        assert abs(mn.learn_from(model, games, chunk=chunk, per_game=True)["loss"] - per_game) < 1e-5

    # a move's share of its game's result can fall off with its distance from the game's end
    to_end = mn.moves_to_end(games)
    for g in range(games.result.numel()):
        mine = (games.game == g).nonzero().flatten()           # a game's moves, in the order played
        assert to_end[mine].tolist() == list(range(len(mine) - 1, -1, -1)) and len(mine) == int(games.plies.flatten()[g])
    share = 0.9 ** to_end.float()
    share = share * games.moves / share.sum()
    assert abs(float(share.mean()) - 1.0) < 1e-5 and float(share.max()) > 1.0
    decayed = float((-(share * advantage * log_prob).sum() / games.moves).detach())
    for chunk in (4096, 3):
        model.zero_grad()
        assert abs(mn.learn_from(model, games, chunk=chunk, credit_decay=0.9)["loss"] - decayed) < 1e-5
    model.zero_grad()
    assert abs(mn.learn_from(model, games, credit_decay=1.0)["loss"] - per_move) < 1e-5
    assert all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters())

    # ---- without the mask the legal squares can be noted all the same, for the entropy over them ----
    noted = mn.play_games(model, inputs, starts, mn.PlayConfig(group=4, max_plies=4, legal_squares=True), torch.Generator().manual_seed(0))
    plain = mn.play_games(model, inputs, starts, mn.PlayConfig(group=4, max_plies=4), torch.Generator().manual_seed(0))
    assert not noted.masked and torch.equal(noted.choice.from_square, plain.choice.from_square) and plain.from_allowed is None
    assert not bool(noted.legal.all()) and bool((noted.to_allowed.any(-1) | ~noted.legal).all()), "a legal move left a square that may be left"
    model.zero_grad()
    with_bonus = mn.learn_from(model, noted, legal_entropy_weight=0.1)
    assert with_bonus["legal_entropy"] > 0 and with_bonus["legal_entropy"] < with_bonus["entropy"]
    try:
        mn.learn_from(model, plain, legal_entropy_weight=0.1)
        raise AssertionError("an entropy over legal moves without the legal moves")
    except ValueError:
        pass

    # ---- the whole board's graph, built once, is the one the encoder is trained on ----
    for board in boards[:10]:
        a, b = mn.whole_view(ld.fen_of(board)), ld.build_views(ld.fen_of(board), NONE)[0]
        assert torch.equal(a.x, b.x) and torch.equal(a.edge_index, b.edge_index) and torch.equal(a.edge_attr, b.edge_attr)


def test_a_player_learns_legal_moves_from_results_alone():
    torch.manual_seed(0)
    inputs = mn.BoardInput("cpu")
    boards = random_boards(4, seed=17, most=30)
    starts = [ld.fen_of(b) for b in boards]
    model = mn.Minotaur(mn.MinotaurConfig(mn.BOARD_DIM, hidden=64, head_hidden=64))
    before = mn.legality(model, inputs, boards)
    assert before["legal_mass"] < 0.05, "an untrained player rarely names a legal move"
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    generator = torch.Generator().manual_seed(0)
    play = mn.PlayConfig(group=32, max_plies=4)
    for _ in range(400):
        games = mn.play_games(model, inputs, starts, play, generator)
        opt.zero_grad()
        if mn.learn_from(model, games)["moves_with_signal"] > 0:
            opt.step()
    after = mn.legality(model, inputs, boards)
    assert after["legal_mass"] > 0.5 and after["legal_mass"] > 10 * before["legal_mass"], (before, after)
    assert set(after) == {"legal_mass", "greedy_legal", "think_steps"} and 0 <= after["greedy_legal"] <= 1


def test_the_random_mover_is_a_fair_yardstick():
    inputs = mn.BoardInput("cpu")
    torch.manual_seed(0)
    model = mn.Minotaur(mn.MinotaurConfig(mn.BOARD_DIM, hidden=32, head_hidden=32))
    starts = [ld.fen_of(b) for b in random_boards(10, seed=19)]
    out = mn.play_random_mover(model, inputs, starts, random.Random(0), max_plies=20)
    assert abs(out["won"] + out["drawn"] + out["lost"] - 1) < 1e-9 and abs(out["score"] - (out["won"] - out["lost"])) < 1e-9
    assert out["lost_by_illegal_move"] > 0.8 and out["lost"] >= out["lost_by_illegal_move"], "an untrained player fouls"
    # a player that mates in one wins the game it starts and can still be beaten in the other
    mate_in_one = ld.fen_of(chess.Board("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1", chess960=True))
    script = [[(sq("a1"), sq("a8"), 0)], [(0, 0, 0)]]
    out = mn.play_random_mover(Scripted(script), inputs, [mate_in_one], random.Random(0), max_plies=20)
    assert out["won"] == 0.5 and out["won_by_checkmate"] == 0.5 and out["lost_by_illegal_move"] == 0.5


def make_cache(folder: str) -> str:
    fens = sorted({ld.fen_of(b) for b in random_boards(300, seed=23, most=60)})
    path = os.path.join(folder, "fens.txt")
    with open(path, "w") as f:
        f.write("\n".join(fens))
    cache = os.path.join(folder, "cache")
    ld.build_position_cache_from_file(path, cache, val_fraction=0.3, test_fraction=0.0, verbose=False)
    return cache


def test_a_run_logs_saves_and_carries_on():
    with tempfile.TemporaryDirectory() as folder:
        cache = make_cache(folder)
        out = os.path.join(folder, "run")
        lines: List[str] = []
        base = dict(out_dir=out, cache_dir=cache, positions=6, group=4, max_plies=6, hidden=32, think_max=6, steps=6,
                    log_every=2, eval_every=3, eval_positions=20, eval_games=6, checkpoint_every=2, snapshot_every=3, device="cpu")
        first = tm.train(tm.RunConfig(**base, stop_at_step=3), log=lines.append)
        assert first["steps"] == 3 and first["stopped"] and first["games"] == 3 * 24
        assert any("stopped at step 3 as planned" in line for line in lines)
        history = [json.loads(line) for line in open(os.path.join(out, "history.jsonl"))]
        assert [(e["kind"], e["step"]) for e in history] == [("eval", 0), ("train", 2), ("train", 3), ("eval", 3)]
        for key in ("moves_legal", "first_move_legal", "plies_per_game", "groups_with_signal", "think_steps", "think_at_cap",
                    "end_illegal_move", "end_checkmate", "end_repetition", "loss", "entropy", "games_per_second"):
            assert key in history[1], key
        for key in ("legal_mass", "greedy_legal", "random_won", "random_lost_by_illegal_move", "random_score"):
            assert key in history[0], key
        assert os.path.exists(os.path.join(out, "snapshots", "step_0000003.pt"))
        player = tm.load_player(os.path.join(out, "last.pt"), "cpu")
        assert player.config.input_dim == mn.BOARD_DIM and player.config.hidden == 32

        # the same command carries on, and ends where one uninterrupted run ends
        second = tm.train(tm.RunConfig(**base), log=lines.append)
        assert second["steps"] == 6 and not second["stopped"] and second["games"] == 6 * 24
        assert any("carrying on from step 3" in line for line in lines)
        whole = tm.train(tm.RunConfig(**{**base, "out_dir": os.path.join(folder, "whole")}), log=lambda line: None)
        a = tm.load_player(os.path.join(out, "last.pt"), "cpu").state_dict()
        b = tm.load_player(os.path.join(folder, "whole", "last.pt"), "cpu").state_dict()
        assert all(torch.allclose(a[k], b[k], atol=1e-6) for k in a), "stopping and carrying on changes nothing"
        assert whole["final"].keys() == second["final"].keys()
        # a finished run started again does nothing; other settings are refused
        assert tm.train(tm.RunConfig(**base), log=lines.append)["steps"] == 6
        try:
            tm.train(tm.RunConfig(**{**base, "group": 8}), log=lines.append)
            raise AssertionError("another group size carried on in the same folder")
        except ValueError as error:
            assert "group" in str(error)
        # the other ways to run it: the mask; the entropy over legal moves with every game weighing the same
        small = {**base, "steps": 2, "eval_every": 2, "snapshot_every": 0}
        masked = tm.train(tm.RunConfig(**{**small, "out_dir": os.path.join(folder, "masked"), "mask_illegal": True}), log=lines.append)
        assert masked["final"]["random_lost_by_illegal_move"] == 0.0 and masked["steps"] == 2
        rows = [json.loads(line) for line in open(os.path.join(folder, "masked", "history.jsonl"))]
        assert rows[-2]["moves_legal"] == 1.0 and rows[-2]["end_illegal_move"] == 0.0 and rows[-2]["plies_per_game"] > 3
        spread = tm.train(tm.RunConfig(**{**small, "out_dir": os.path.join(folder, "spread"), "entropy_weight": 0.02,
                                          "legal_entropy_weight": 0.1, "per_game": True}), log=lines.append)
        rows = [json.loads(line) for line in open(os.path.join(folder, "spread", "history.jsonl"))]
        assert spread["steps"] == 2 and rows[-2]["legal_entropy"] > 0 and rows[-2]["end_illegal_move"] > 0.5
        # a draw that costs both sides, steps drawn at random, a share that decays: one run with all three
        deep = {**small, "out_dir": os.path.join(folder, "deep"), "mask_illegal": True, "draw_result": -1 / 3, "credit_decay": 0.9,
                "think_random_low": 2, "think_random_high": 4}
        done = tm.train(tm.RunConfig(**deep), log=lines.append)
        rows = [json.loads(line) for line in open(os.path.join(folder, "deep", "history.jsonl"))]
        assert done["steps"] == 2 and 2 <= rows[-2]["think_steps"] <= 4 and rows[-2]["moves_legal"] == 1.0
        kept = json.load(open(os.path.join(folder, "deep", "run_config.json")))["run"]
        assert abs(kept["draw_result"] + 1 / 3) < 1e-9 and (kept["think_random_low"], kept["think_random_high"]) == (2, 4)
        assert tm.train(tm.RunConfig(**deep), log=lines.append)["steps"] == 2, "the same settings carry on"
        for other in ({"draw_result": 0.0}, {"think_random_low": 1}):
            try:
                tm.train(tm.RunConfig(**{**deep, **other}), log=lines.append)
                raise AssertionError("other settings carried on in the same folder")
            except ValueError as error:
                assert list(other)[0] in str(error)
        try:
            tm.train(tm.RunConfig(**{**small, "out_dir": os.path.join(folder, "half"), "think_random_high": 4}), log=lines.append)
            raise AssertionError("a range of steps with one end")
        except ValueError:
            pass
        # a run begun where another stands: its player, optimizer and step, under its own settings
        onward = {**base, "out_dir": os.path.join(folder, "onward"), "start_from": os.path.join(out, "last.pt"), "steps": 8,
                  "credit_decay": 0.95, "snapshot_every": 0}
        went = tm.train(tm.RunConfig(**onward, stop_at_step=7), log=lines.append)
        assert went["steps"] == 7 and went["games"] == 7 * 24 and any("starting from" in line and "step 6" in line for line in lines)
        rows = [json.loads(line) for line in open(os.path.join(folder, "onward", "history.jsonl"))]
        assert (rows[0]["kind"], rows[0]["step"]) == ("eval", 6) and rows[1]["step"] == 7
        assert tm.train(tm.RunConfig(**onward), log=lines.append)["steps"] == 8, "and carries on as its own run"
        assert json.load(open(os.path.join(out, "run_config.json")))["run"]["credit_decay"] == 1.0, "the run it came from is as it was"
        same = tm.load_player(os.path.join(out, "last.pt"), "cpu").state_dict()
        assert all(torch.equal(a[k], same[k]) for k in a)
        try:
            tm.train(tm.RunConfig(**{**onward, "out_dir": os.path.join(folder, "late"), "steps": 6}), log=lines.append)
            raise AssertionError("started from a run already past its last step")
        except ValueError:
            pass
        try:
            tm.train(tm.RunConfig(**{**onward, "out_dir": os.path.join(folder, "wide"), "hidden": 48}), log=lines.append)
            raise AssertionError("started from a player of another size")
        except ValueError:
            pass
        # the stop switch saves and closes
        stopped = tm.train(tm.RunConfig(**{**base, "out_dir": os.path.join(folder, "stopped")}), log=lines.append, stop=lambda: True)
        assert stopped["stopped"] and stopped["steps"] == 1 and os.path.exists(os.path.join(folder, "stopped", "last.pt"))


def test_a_run_with_a_critic_and_more_than_one_pass():
    with tempfile.TemporaryDirectory() as folder:
        cache = make_cache(folder)
        out = os.path.join(folder, "run")
        lines: List[str] = []
        base = dict(out_dir=out, cache_dir=cache, positions=6, group=4, max_plies=8, hidden=32, think_max=6, steps=6, log_every=2,
                    eval_every=3, eval_positions=20, eval_games=6, checkpoint_every=2, snapshot_every=3, device="cpu", mask_illegal=True,
                    critic=True, critic_hidden=24, discount=0.97, gae_lambda=0.8, passes=3)
        first = tm.train(tm.RunConfig(**base, stop_at_step=3), log=lines.append)
        assert first["steps"] == 3 and first["stopped"]
        assert any("a critic of" in line and "discount 0.97, lambda 0.8" in line for line in lines)
        assert any("learned from 3 times (clip 0.2)" in line for line in lines)
        assert any("critic: accounts for" in line and "later passes: moved" in line for line in lines)
        history = [json.loads(line) for line in open(os.path.join(out, "history.jsonl"))]
        assert [(e["kind"], e["step"]) for e in history] == [("eval", 0), ("train", 2), ("train", 3), ("eval", 3)]
        for key in ("critic_loss", "critic_right", "critic_explains", "critic_fit", "advantage_spread", "moved", "clipped", "loss",
                    "entropy", "legal_entropy", "moves_with_signal"):
            assert key in history[1], key
        assert history[1]["moves_with_signal"] == 1.0 and history[1]["moved"] > 0, "every move has an advantage, and the passes move the player"
        for path in (os.path.join(out, "last.pt"), os.path.join(out, "snapshots", "step_0000003.pt")):
            critic = tm.load_critic(path, "cpu")
            assert (critic.input_dim, critic.hidden) == (mn.BOARD_DIM, 24) and tm.load_player(path, "cpu").config.hidden == 32

        # the same command carries on, and ends where one uninterrupted run ends: the player and the critic
        second = tm.train(tm.RunConfig(**base), log=lines.append)
        assert second["steps"] == 6 and not second["stopped"]
        tm.train(tm.RunConfig(**{**base, "out_dir": os.path.join(folder, "whole")}), log=lambda line: None)
        for load in (tm.load_player, tm.load_critic):
            a = load(os.path.join(out, "last.pt"), "cpu").state_dict()
            b = load(os.path.join(folder, "whole", "last.pt"), "cpu").state_dict()
            assert all(torch.allclose(a[k], b[k], atol=1e-6) for k in a), "stopping and carrying on changes nothing"
        # what has no place beside a critic, and settings that mean nothing
        for other in ({"credit_decay": 0.9}, {"draw_result": -0.3}, {"per_game": True}, {"discount": 0.0}, {"gae_lambda": 1.5},
                      {"passes": 0}, {"clip": 0.0}):
            try:
                tm.train(tm.RunConfig(**{**base, "out_dir": os.path.join(folder, "refused"), **other}), log=lines.append)
                raise AssertionError(f"ran with {other}")
            except ValueError:
                pass
        assert not os.path.exists(os.path.join(folder, "refused", "last.pt"))
        try:
            tm.train(tm.RunConfig(**{**base, "critic": False}), log=lines.append)
            raise AssertionError("carried on without its critic")
        except ValueError as error:
            assert "critic" in str(error)

        # a baseline only, one pass; and more than one pass with no critic, by the group rule
        small = {**base, "steps": 2, "eval_every": 2, "snapshot_every": 0}
        only = tm.train(tm.RunConfig(**{**small, "out_dir": os.path.join(folder, "only"), "discount": 0.9, "gae_lambda": 1.0, "passes": 1}),
                        log=lines.append)
        rows = [json.loads(line) for line in open(os.path.join(folder, "only", "history.jsonl"))]
        assert only["steps"] == 2 and any("(a baseline only)" in line for line in lines) and "critic_explains" in rows[-2] and "moved" not in rows[-2]
        twice = tm.train(tm.RunConfig(**{**small, "out_dir": os.path.join(folder, "twice"), "critic": False, "credit_decay": 0.9, "passes": 2}),
                         log=lines.append)
        rows = [json.loads(line) for line in open(os.path.join(folder, "twice", "history.jsonl"))]
        assert twice["steps"] == 2 and "moved" in rows[-2] and "critic_loss" not in rows[-2]
        assert tm.load_critic(os.path.join(folder, "twice", "last.pt"), "cpu") is None

        # begun where another run stands: its critic comes with it; from a run without one, the critic has yet to learn
        onward = {**base, "out_dir": os.path.join(folder, "onward"), "start_from": os.path.join(out, "last.pt"), "steps": 8, "snapshot_every": 0}
        went = tm.train(tm.RunConfig(**onward), log=lines.append)
        assert went["steps"] == 8 and any("starting from" in line and "with its critic" in line for line in lines)
        fresh = {**base, "out_dir": os.path.join(folder, "fresh"), "start_from": os.path.join(folder, "twice", "last.pt"), "steps": 3,
                 "snapshot_every": 0}
        went = tm.train(tm.RunConfig(**fresh), log=lines.append)
        assert went["steps"] == 3 and any("a critic that has yet to learn" in line for line in lines)

        # with steps drawn at random as well: the run is evaluated, and its player loaded, at the middle of them, and stopping
        # and carrying on still changes nothing
        deep = {**base, "out_dir": os.path.join(folder, "deep"), "steps": 4, "think_random_low": 2, "think_random_high": 6}
        assert tm.train(tm.RunConfig(**deep, stop_at_step=2), log=lines.append)["stopped"]
        assert tm.train(tm.RunConfig(**deep), log=lines.append)["steps"] == 4
        tm.train(tm.RunConfig(**{**deep, "out_dir": os.path.join(folder, "deep_whole")}), log=lambda line: None)
        rows = [json.loads(line) for line in open(os.path.join(folder, "deep", "history.jsonl"))]
        assert [r["think_steps"] for r in rows if r["kind"] == "eval"] == [4.0] * sum(r["kind"] == "eval" for r in rows)
        trained = [r for r in rows if r["kind"] == "train"]
        assert all(2 < r["think_steps"] < 6 and r["moved"] > 0 for r in trained), "the games it learns from take 2 to 6 steps"
        player = tm.load_player(os.path.join(folder, "deep", "snapshots", "step_0000003.pt"), "cpu")
        assert player.think_fixed == 4 and tm.load_player(os.path.join(out, "last.pt"), "cpu").think_fixed is None
        for load in (tm.load_player, tm.load_critic):
            a = load(os.path.join(folder, "deep", "last.pt"), "cpu").state_dict()
            b = load(os.path.join(folder, "deep_whole", "last.pt"), "cpu").state_dict()
            assert all(torch.allclose(a[k], b[k], atol=1e-6) for k in a), "stopping and carrying on changes nothing at set depths either"


def test_a_run_on_a_labyrinth_encoders_z():
    import test_jepa_encoder as tje
    with tempfile.TemporaryDirectory() as folder:
        cache = make_cache(folder)
        torch.manual_seed(0)
        config = tje.small_config("squares")
        jepa = lje.LabyrinthJEPA(config)
        snapshot = os.path.join(folder, "labyrinth.pt")
        torch.save({"jepa_config": config.to_dict(), "model": jepa.state_dict()}, snapshot)
        boards = random_boards(9, seed=29)
        inputs = mn.LabyrinthInput.from_checkpoint(snapshot, "cpu", batch_size=4)
        z = inputs(boards)
        graphs = ld.pack_views([ld.build_views(ld.fen_of(b), NONE)[0] for b in boards])
        jepa.eval()
        with torch.no_grad():
            assert torch.allclose(z, jepa.target(graphs).z, atol=1e-5), "the target encoder's z, whatever the batches"
            online = mn.LabyrinthInput.from_checkpoint(snapshot, "cpu", which="online")(boards)
            assert torch.allclose(online, jepa.encoder(graphs).z, atol=1e-5)
        assert z.shape == (9, config.z_dim) == (9, inputs.dim) and not any(p.requires_grad for p in inputs.encoder.parameters())
        # graphs built by worker processes, handed back in the compact form and joined: the same z
        shared = mn.LabyrinthInput.from_checkpoint(snapshot, "cpu", batch_size=4, workers=2)
        try:
            assert torch.allclose(shared(boards), z, atol=1e-5) and torch.allclose(shared(boards[:3]), z[:3], atol=1e-5)
        finally:
            shared.close()
        parts = [mn._packed_graphs([ld.fen_of(b) for b in boards[lo:lo + 3]]) for lo in (0, 3, 6)]
        joined = mn._joined([mn._on_device(part, "cpu") for part in parts])
        assert joined.num_graphs == 9 and all(torch.equal(getattr(joined, k), getattr(graphs, k)) for k in ("x", "edge_index", "edge_attr", "batch"))
        assert {part[0] for part in parts} <= {"compact", "plain"}
        lines: List[str] = []
        run = tm.RunConfig(out_dir=os.path.join(folder, "run"), cache_dir=cache, input="z", encoder=snapshot, positions=4,
                           group=4, max_plies=4, hidden=32, think_max=6, steps=2, log_every=1, eval_every=2,
                           eval_positions=10, eval_games=4, device="cpu")
        done = tm.train(run, log=lines.append)
        assert done["steps"] == 2 and "legal_mass" in done["final"] and any("Minotaur on z (64 values" in line for line in lines)
        assert tm.load_player(os.path.join(folder, "run", "last.pt"), "cpu").config.input_dim == config.z_dim
        try:
            tm.train(tm.RunConfig(out_dir=os.path.join(folder, "none"), cache_dir=cache, input="z"), log=lines.append)
            raise AssertionError("z without an encoder")
        except ValueError:
            pass


def test_a_cell_that_cannot_fill_up():
    torch.manual_seed(0)
    x = mn.BoardInput("cpu")(random_boards(24, seed=7))
    kinds = dict(hidden=64, think_max=12, think_tolerance=0.02, head_hidden=32)
    # the switch is off unless asked for, and a player without it is built weight for weight as it always was
    torch.manual_seed(3)
    plain = mn.Minotaur(mn.MinotaurConfig(mn.BOARD_DIM, **kinds))
    older = {k: v for k, v in plain.config.to_dict().items() if k != "cell_norm"}        # a settings dict from before the switch
    assert plain.config.cell_norm is False and mn.MinotaurConfig.from_dict(older) == plain.config
    torch.manual_seed(3)
    again = mn.Minotaur(mn.MinotaurConfig.from_dict(older))
    assert list(plain.state_dict()) == list(again.state_dict()) and isinstance(plain.cell, torch.nn.GRUCell)
    assert all(torch.equal(a, b) for a, b in zip(plain.state_dict().values(), again.state_dict().values()))
    assert plain.enter_norm is None and plain.start_norm is None and not any("norm" in k and k not in ("norm.weight", "norm.bias") for k in plain.state_dict())

    torch.manual_seed(3)
    model = mn.Minotaur(mn.MinotaurConfig(mn.BOARD_DIM, cell_norm=True, **kinds))
    assert isinstance(model.cell, mn.NormedCell) and model.cell.weight_ih.shape == (192, 64) and model.cell.weight_hh.shape == (192, 64)
    h, steps = model.think(x)
    assert h.shape == (24, 64) and steps.min() >= 1 and steps.max() <= 12 and float(h.detach().abs().max()) <= 1.0
    for i in (0, 5, 23):                                    # alone or in a batch: the same state after the same steps
        alone, took = model.think(x[i:i + 1])
        assert int(took) == int(steps[i]) and torch.allclose(alone[0], h[i], atol=1e-5)
    with torch.no_grad():
        # steps set from outside are begin() and that many refine()s; the cell called whole is the same step
        counts = torch.tensor([0, 1, 2, 5, 20, 3] * 4)
        forced, given = model.think(x, counts)
        read, first = model.begin(x)
        assert torch.equal(given, counts) and read.shape == (24, 192)
        for i in range(6):
            state = first[i:i + 1]
            for _ in range(int(counts[i])):
                state = model.refine(read[i:i + 1], state)
            assert torch.allclose(forced[i], state[0], atol=1e-5), "each position on its own count"
        position = model.enter_norm(model.enter(model.norm(x)))
        assert torch.allclose(model.cell(position, first), model.refine(read, first), atol=1e-6)
        assert torch.allclose(first, torch.tanh(model.start_norm(model.start(position))), atol=1e-6)
        # what the tools look at inside a step is the step, for both kinds of cell
        for player in (model, plain):
            read, state = player.begin(x)
            before = player.entering(x)[1]
            reset, keep, into = player.cell_parts(read, state)
            assert torch.allclose(torch.tanh(before), state) and float(reset.min()) >= 0 and float(keep.max()) <= 1
            assert torch.allclose((1 - keep) * torch.tanh(into) + keep * state, player.refine(read, state), atol=1e-5)
        many = torch.randn(600, mn.BOARD_DIM)                   # a large batch works only on the positions with steps left
        counts = torch.randint(0, 9, (600,), generator=torch.Generator().manual_seed(1))
        whole = model.think(many, counts)[0]
        assert torch.allclose(whole[:300], model.think(many[:300], counts[:300])[0], atol=1e-5)
    # the refined state carries gradient back to every part that made it, the norms too
    model.think(x)[0].sum().backward()
    made = list(model.cell.parameters()) + list(model.enter.parameters()) + list(model.start.parameters()) + \
        list(model.enter_norm.parameters()) + list(model.start_norm.parameters())
    assert len(list(model.cell.parameters())) == 14 and all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in made)
    assert all(p.grad.abs().sum() > 0 for p in list(model.cell.parameters()) + list(model.enter.parameters()))
    model.zero_grad()

    # WEIGHTS THAT GROW. The same growth in both players: every weight before the cell's tanhs twenty times as large
    def grown(player: mn.Minotaur) -> mn.Minotaur:
        big = mn.Minotaur(player.config)
        big.load_state_dict(player.state_dict())
        with torch.no_grad():
            for name, value in big.named_parameters():
                if name.split(".")[0] in ("enter", "start") or name in ("cell.weight_ih", "cell.weight_hh", "cell.bias_ih", "cell.bias_hh",
                                                                         "cell.from_input.weight", "cell.from_state.weight"):
                    value.mul_(20.0)
        return big

    def full(player: mn.Minotaur) -> float:
        with torch.no_grad():
            return float((player.think(x, torch.full((24,), 8))[0].abs() > 0.95).float().mean())

    assert full(plain) < 0.05 and full(grown(plain)) > 0.6, "a plain cell is filled by weights that grow"
    before, after = full(model), full(grown(model))
    assert before < 0.25 and after < 0.25 and abs(after - before) < 0.1, f"a normed cell is not ({before:.3f} -> {after:.3f})"
    with torch.no_grad():                                   # larger weights inside the cell and before the starting state change nothing at all
        scaled = mn.Minotaur(model.config)
        scaled.load_state_dict(model.state_dict())
        for value in (scaled.cell.from_input.weight, scaled.cell.from_state.weight, scaled.start.weight, scaled.start.bias):
            value.mul_(20.0)
        counts = torch.full((24,), 5)
        assert torch.allclose(scaled.think(x, counts)[0], model.think(x, counts)[0], atol=1e-4)
        read, state = model.begin(x)
        assert float(model.cell_parts(read, state)[2].pow(2).mean().sqrt()) < 2.0 and float(model.entering(x)[1].pow(2).mean().sqrt()) < 1.01

    # it plays and learns as any player does, and a run with it is kept, loaded and carried on as any run is
    with tempfile.TemporaryDirectory() as folder:
        cache = make_cache(folder)
        out = os.path.join(folder, "run")
        lines: List[str] = []
        base = dict(out_dir=out, cache_dir=cache, positions=6, group=4, max_plies=8, hidden=32, think_max=6, steps=4, log_every=2,
                    eval_every=2, eval_positions=20, eval_games=6, checkpoint_every=2, snapshot_every=2, device="cpu", mask_illegal=True,
                    critic=True, critic_hidden=24, passes=3, cell_norm=True)
        first = tm.train(tm.RunConfig(**base, stop_at_step=2), log=lines.append)
        assert first["steps"] == 2 and first["stopped"] and any("its cell cannot fill up" in line for line in lines)
        for path in (os.path.join(out, "last.pt"), os.path.join(out, "snapshots", "step_0000002.pt")):
            player = tm.load_player(path, "cpu")
            assert player.config.cell_norm and isinstance(player.cell, mn.NormedCell) and player.think_fixed is None
            assert player.think(x[:4])[0].shape == (4, 32)
        assert json.load(open(os.path.join(out, "run_config.json")))["config"]["cell_norm"] is True
        tm.train(tm.RunConfig(**base), log=lines.append)
        tm.train(tm.RunConfig(**{**base, "out_dir": os.path.join(folder, "whole")}), log=lambda line: None)
        a = tm.load_player(os.path.join(out, "last.pt"), "cpu").state_dict()
        b = tm.load_player(os.path.join(folder, "whole", "last.pt"), "cpu").state_dict()
        assert all(torch.allclose(a[k], b[k], atol=1e-6) for k in a), "stopping and carrying on changes nothing"
        moved = tm.load_player(os.path.join(out, "snapshots", "step_0000002.pt"), "cpu").state_dict()
        assert any(not torch.equal(a[k], moved[k]) for k in a if k.startswith("cell.")), "the cell learns"
        # the same settings without the switch are another run, and a player of the other make cannot be started from
        try:
            tm.train(tm.RunConfig(**{**base, "cell_norm": False, "steps": 6}), log=lines.append)
            raise AssertionError("carried on a run with a cell of the other kind")
        except ValueError as error:
            assert "cell_norm" in str(error)
        try:
            tm.train(tm.RunConfig(**{**base, "cell_norm": False, "steps": 6, "out_dir": os.path.join(folder, "other"),
                                     "start_from": os.path.join(out, "last.pt")}), log=lines.append)
            raise AssertionError("started a plain player from a normed one")
        except ValueError as error:
            assert "another make" in str(error)
        # a run from before the switch (its checkpoint's settings do not name it) is started from and carried on as before
        plain_base = {**base, "cell_norm": False, "out_dir": os.path.join(folder, "plain")}
        del lines[:]
        tm.train(tm.RunConfig(**{**plain_base, "stop_at_step": 2}), log=lines.append)
        assert not any("its cell cannot fill up" in line for line in lines)
        last = os.path.join(folder, "plain", "last.pt")
        ckpt = torch.load(last, map_location="cpu", weights_only=False)
        del ckpt["config"]["cell_norm"], ckpt["run"]["cell_norm"]
        torch.save(ckpt, last)
        assert tm.load_player(last, "cpu").config.cell_norm is False
        onward = tm.train(tm.RunConfig(**plain_base), log=lines.append)
        assert onward["steps"] == 4 and not onward["stopped"]
        started = tm.train(tm.RunConfig(**{**plain_base, "out_dir": os.path.join(folder, "from_plain"), "start_from": last, "steps": 6}), log=lines.append)
        assert started["steps"] == 6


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
