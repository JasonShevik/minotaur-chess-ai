"""
The Labyrinth position encoder, trained as a JEPA (joint-embedding predictive architecture).

One encoder turns a chess position into a position vector z. A second copy of it, the target
encoder, is a slow moving average of the first and receives no gradients; its outputs are the
answers the predictors are graded against. Two predictors give the training signal:

    masked squares   The encoder sees the board with some squares hidden (labyrinth_data builds
                     that masked view leak-free). A small GAT on the chess graph predicts what the
                     target encoder, seeing the whole board, makes of each hidden square.
    next positions   From z of a position and a move (its from/to squares, the promotion piece and
                     the move flags), predict the target encoder's z of the position the
                     move leads to; then, from that prediction and the next move, the position after
                     that, and so on: a rollout in latent space, with a loss at every step. Moves are
                     always described in the STARTING position's terms, so the rollout never sees an
                     intermediate position, only predicts it. move_encoding says how: by that
                     position's from/to square tokens, or by the squares' names (learned embeddings of
                     the squares, or of their files and ranks; move_frame = "mover" gives the names
                     in the frame of the side making each move instead, the frame of the z the move
                     is applied to); move_piece adds the moving piece's type. predictor_input_norm
                     layer-normalizes z where it enters a predictor: the form the targets have, and
                     what a rollout's later steps are fed anyway. A curriculum lengthens it:
                     rollout_start_steps moves (plies) ahead at first, one more every
                     rollout_stage_positions training positions, up to rollout_max_steps (see
                     rollout_schedule). With rollout_targets = "log" only a few steps are graded (see
                     rollout_target_steps), so a long rollout needs few target encodings.
                     rollout_siblings > 1 adds other first moves from the same position (one ply each).
                     rollout_branches adds other lines of play from it, each a first move of its own and
                     random moves after it for the number of plies given: a tree of positions to predict
                     (the legal-threat head judges only the rollout's own, unless zthreat_branches).
                     rollout_tree > 0 makes each sample's positions a random tree instead, of that many
                     positions: tall (one line) to wide (nothing but different first moves) by
                     rollout_branch_probability; the legal-threat head judges zthreat_tree_labels of the
                     positions within its plies of the start.
    whole board      (zpred_weight > 0) From z of the masked board, predict the target encoder's z of
                     the whole board: the masked-square task at the level of the position vector. (The
                     predictor is also built, without this loss, when a head judges its output.)
    the move         (inverse_weight > 0) From z of a position and the target encoder's z of the position
                     after the rollout's first move, name the move's from and to squares (inverse
                     dynamics: a classification, nothing is reconstructed).

Every target above is something the target encoder makes, so the encoder is only ever asked to agree
with a copy of itself, and it can meet that by keeping less. Three optional heads are graded against the
board instead, with answers the rules of chess give (no engine, no game results):

    piece counts     (count_weight > 0) From z of the whole board, how many pawns, knights, bishops,
                     rooks, queens and kings each side has: a decoder of the part of the position
                     that needs no square names.
    legal moves      (legal_weight > 0) For every edge of the chess graph that leaves one of the mover's
                     pieces, from the square tokens at its two ends and the edge's relation types: does
                     a legal move go along it? This grades the square tokens, and z only through them.
    the position     (decode_weight > 0) From z of the whole board, what stands on each of the 64 squares:
                     a decoder of the whole position. Its outputs are in board order, so z has to say
                     where every piece is, left and right included (a mirror-blind z cannot).

Four heads read nothing but z, as whatever uses the trained encoder will, and can judge a PREDICTED z by the
board it should stand for: the position decoder above, a legal-move head (given z and a move named by
its squares' files and ranks: is the move legal?), and the legal-threat head and the material head described
further down. Each can be asked about three z:

    the position's own z      decode_weight, zlegal_weight, zthreat_weight, zmaterial_weight: the online encoder's
                              z of the whole board. The loss trains the head and the encoder together (not a
                              prediction).
    the predicted next z      decode_next_weight, zlegal_next_weight, zthreat_next_weight, zmaterial_next_weight:
                              the next-position predictor's output, judged against the position the move leads to.
    the predicted whole z     decode_masked_weight, zlegal_masked_weight, zthreat_masked_weight,
                              zmaterial_masked_weight: the whole-board predictor's output from the masked board's
                              z, judged against the whole board (with zpred_weight 0 the predictor learns from
                              these heads alone).

For the two predicted z the head learns only from the target encoder's z of real positions (no gradient
reaches the encoder that way) and is held fixed while it judges a prediction, so that loss moves the
predictor and the encoder, never the head: the board reaches the encoder only through a prediction made
in latent space. The heads read z layer-normalized, the form the predictors are trained to produce.
Heads alone: with mask_weight, next_weight and zpred_weight at 0 and zhead_fit "online", every loss that
reaches the encoder is graded by the board (plus the anti-collapse term). The target encoder then plays no
part in training; it still follows the online encoder by moving average, and evaluations read it.
zhead_fit = "online" has a head that judges predictions learn instead from the online encoder's z of the
whole board, with the gradient on (the own-z term, weight 1), so the board also reaches the encoder
directly; it is still held fixed while it judges a prediction.

The legal-threat head (zthreat_*) is graded against labels worked out ahead of training
(piece_reach.threat_counts, handed over by labyrinth_data.ThreatLabels). For every piece on the board, of
either side, and every square: after k plies of legal play (k = 0: as the position stands), could the piece
legally move to the square, were it its side's turn, and after how many of the k-ply sequences? A pinned
piece threatens nothing off the line of its pin, and a piece another piece's move frees threatens its new
squares from that ply on, so these are relations between pieces, not facts about single squares, and every
ply adds some for both sides.

    zthreat_plies   the head answers for 0, 1, ..., this many plies. zthreat_start_plies and
                    zthreat_stage_positions make that a curriculum, shallow plies first (threat_schedule).
    zthreat_mode    "binary": can the threat arise? A logit per ply, piece square and target square. A few
                    cells in a hundred are threats, so threats and non-threats weigh the same in the loss.
                    "count": also in how many sequences, as log(1 + count), graded where there is a threat
                    (the counts span five orders of magnitude; most sequences change nothing for a given
                    piece, so raw counts would mostly measure how many sequences there are).
    zthreat_head    how much the head may work out for itself. The encoder is to be frozen and read by
                    trained heads, so the question is what z makes easy to read; a head strong enough to work
                    threats out from a plain copy of the board asks nothing of z. Weakest first:
                      "linear"     every answer is a linear function of z
                      "bilinear"   z gives every piece square a vector and every target square a vector,
                                   each linear in z; an answer is a product of the two
                      "piece_mlp"  every piece square has a hidden layer of its own on z
                    (One hidden layer shared by all 64 piece squares would be no stronger than its width
                    allows a single vector per position to be: the pieces need their own.)
                    threat_head_fit.py fits each form alone on the board itself, to show what it does unaided.

Only pieces' rows are graded (an empty square has nothing to threaten with), and only positions that have a
label; squares are in the graph's frame, the side to move at the bottom.

The material head (zmaterial_*) is graded against the same labels read the other way round: not where a piece
could go, but what could come to a square. For every square of the board, with a piece on it or not, and for
k = 1, ..., zmaterial_plies: how many of the side to move's pawns, knights, bishops, rooks, queens and kings,
then of the other side's (twelve counts, in piece_counts' order), could legally move to the square within k
plies: after at most k - 1 plies of legal play, the move to the square being one more. As for the threats,
both sides' pieces are asked after every sequence, each as if it were its side's turn, so at k = 1 the counts
are of the pieces of either side that could move there as the position stands. A piece counts once, however
many sequences bring it there, and as the kind it is now; the piece that stands on the square is not counted
for it (a piece of its own side comes there only in the lines where it has left or been taken, by the rules
alone). zmaterial_exact asks instead for the pieces that could move there after exactly k - 1 plies.

    zmaterial_plies   the head answers for k = 1, ..., this many; the labels must be this - 1 plies deep, so
                      beside a threat head at zthreat_plies, up to zthreat_plies + 1 asks for no deeper search.
    the head          an MLP turns z into one vector for each of the twelve kinds, another turns a square's file
                      and rank and k into one vector, and a count is their product (plus a bias per count, which
                      the second MLP gives): one pass answers for every square and every k. The counts are whole
                      numbers and the loss is the smooth L1 loss on them. material_head_fit.py fits the head
                      alone on the board itself and on a frozen z.

Every square of every position that has a label is graded. The positions that have labels are the threat
head's (zthreat_rollout_steps, zthreat_branches, zthreat_tree_labels), whether or not the model has one.

The encoder:

    squares    the 64 square features are embedded (hidden squares get a learned mask token) and
               refined by gat_layers GAT layers on the chess graph: 64 square tokens. gat_style
               "split" divides each layer's width among its heads and adds the result back to the
               input; "concat" gives every head the full width, places the heads side by side with
               the square's own features, and a per-square MLP (gat_mlp_layers hidden layers) reduces
               them to gat_growth times the layer's input width, so the tokens widen layer by layer.
               Either way each head
               averages over the squares it attends to; gat_sum adds a branch that sums the
               neighbours' messages instead, which can count them ("split": a linear map of the
               sum joins the heads' output; "concat": the sum is one more part beside the heads).
               The branch's weights are drawn from their own random numbers, so every other weight
               starts as without it. gat_residual adds each concat layer's input to the first
               channels of its output, as the split layers do
    extras     token_variant decides what joins the square tokens:
                 "squares"    nothing
                 "registers"  num_registers learned tokens, the same for every position
                 "unpool"     the nodes of an enlarged graph: unpool_layers Guo et al. unpooling
                              layers, each followed by a GAT, grown from the square tokens
    transformer  all tokens of a position attend to each other (no positional encodings: tokens
               are an unordered set, so the unpooled nodes' arbitrary order cannot matter)
    readout    readout_queries learned queries attend over the final tokens; their outputs are
               concatenated and projected to z (z_dim). readout = "mean": the tokens' mean, projected.
               "mean_max": their mean and per-dimension maximum side by side, projected (a mean
               dilutes what a single square holds, such as a king in check). readout_hidden > 0
               makes the projection an MLP (readout_layers hidden layers). "concat": the 64 square
               tokens side by side, in board order (a1 first, the side to move at the bottom), through
               that MLP or one linear layer: every square keeps a slot of its own in what z is made
               from, so nothing is averaged away, and z can tell a position from its mirror image by
               construction. Registers have no slots of their own. Unpooled nodes do, through the
               squares they descend from: every node of the enlarged graph comes from exactly one
               square, by a path of splits (a kept node, a first child or a second child at each
               unpooling layer), so each square gets 2 ** unpool_layers slots, one per path, and a
               node always lands in its path's slot (descendant_slots). The slots (unpool_slot_dim
               wide, zero where no node fell) go into the readout MLP beside the 64 square tokens.
               The unpooling then works at a width of its own (unpool_dim), fed by a linear map of
               the square stage's output, so it also follows gat_style "concat"; this form has no
               transformer.
    transformer_layers = 0 leaves the transformer out (the square tokens are then only as global as the
    GAT layers make them); pred_transformer_layers puts attention in the masked-square predictor instead.
    token_mixer swaps the transformer's attention for MLPs: "mlp" keeps only the per-token MLPs (depth
    without mixing), "mixer" mixes across the tokens with an MLP (MLP-Mixer; fixed token slots).

Left and right. Every relation in the chess graph is symmetric under swapping the a and h files (the
four pawn edge types fix up and down, nothing fixes the sides), so without castling rights a position
and its mirror image get the same z, and mirrored square tokens. Two options break that tie at a1 (a1
of the oriented board: the a-file corner of the side to move's back rank), after which the GAT layers
can tell every square's side. orientation_anchor = True adds one edge feature, set only on a1's
self-loop; it is weak, since an edge feature only shifts attention weights. orientation_flag = True adds
a learned vector to a1's input, which reaches every square through the GAT layers' messages. The flag
starts like the input weights of one more node feature, drawn from its own random numbers, so every
other weight starts as without it and runs with and without it stay paired. (Starting it at zero would
leave the model at the mirror-symmetric point, where to first order a flag on a1 acts like one on h1 and
no weight is rewarded for telling them apart.) Nothing makes the model use either while moves are
described by square tokens, which mirror with the board. Naming the squares instead (move_encoding
"squares" or "rank_file", or the move predictor) does: on a lopsided position, "b1 to c3" and "g1 to f3"
lead to different places, so z must know which side is which. Both of these mark one square, and the
rest of the board has to work its side out from there through layers that average their neighbours.
orientation_files = True tells every square its file outright instead: a learned vector per file, added
to the input of every square on it (started and seeded as the flag is). It is the strongest signal of
the three and the least in keeping with the rule that a square's place comes only from the graph; the
ranks still come from the pawn edges. orientation_edges = True keeps to that rule: every edge that runs
across the board gets two more features, one set when the square the message comes from stands to the
right of the square receiving it and one when it stands to the left, so a head can attend to one side
only. (Edge features only steer attention here, so what the marks give depends on what the heads learn
to do with them.) The square GAT layers and the masked-square predictor's read them; the unpooling layers
do not, since they merge an edge's two directions. The weights reading the marks are drawn from their own
random numbers, so every other weight starts as without them. mark_init_scale multiplies the encoder's
(not the predictor's) starting weights on the marks, the same draw made larger: a stronger left / right
signal from the first step, and still every other weight as without it.

Spreading the embeddings. Without negatives, nothing in the prediction losses makes different
positions get different vectors: the untrained encoder already maps every position to nearly the same
z, and the predictors then win by learning that shared vector. An anti-collapse term on z fixes this:
  "sigreg"  LeJEPA's SIGReg (Balestriero & LeCun, 2025), the default: random 1-D projections of the
            batch of embeddings are each tested against a standard normal (Epps-Pulley statistic), which
            pushes the embeddings towards an isotropic Gaussian, with no shared component and every
            direction used;
  "vicreg"  VICReg's variance and covariance terms: every dimension keeps a spread of at least 1 across
            the batch, and dimensions are decorrelated.
It acts on z of the masked and / or the whole board (anticollapse_views), or, with projector_layers > 0,
on an MLP head's output: pushing a vector towards a fixed distribution costs the layers nearest to it
information (guillotine regularization), so the head takes that cost and z, before it, is the
representation. anticollapse_square_mean also regularizes each view's mean square token: in a mean
readout over the squares and the unpooled nodes, z can otherwise take all its spread from the nodes
while the square tokens, which the masked-square loss reads, collapse onto one vector.

The three variants share everything else, so comparing them answers whether the unpooling layers
earn their place. The unpooling decisions are sampled everywhere, in the target encoder too; their
log-probability is returned per position and trained with REINFORCE, with a learned baseline. The
reward of the decisions made while encoding a view is minus what the losses charged that view's z,
each position its own: for the whole board its rollout and the heads' reading of its own z, for the
masked board the whole-board prediction made from its z and the heads' judgement of it. The
masked-square loss reads the square tokens, which the decisions reach only through a transformer;
without one it is left out of the reward.

Everything is in JEPAConfig. The search over it (DEHB) is in train_labyrinth_jepa.py, with its
objective: the heads' losses on a fixed exam. Label-free measures of z are reported alongside as
diagnostics (representation_report): LiDAR (Thilak et al., ICLR 2024), the effective rank of the linear
discriminant matrix whose classes are positions and whose members are several random encodings of each
position, which weighs every direction of the embedding by how much positions differ along it relative
to how much one position's encodings differ; RankMe; and the self-consistency ratio. None of them is
the objective: in our runs LiDAR fell while decoding, the threat head and the probes all improved.
"""
from __future__ import annotations

import copy
import dataclasses
import math
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv

import chess_graph as cg
import guo_et_al_unpooling_v2 as unpool
import labyrinth_data as ld

TOKEN_VARIANTS = ("squares", "registers", "unpool")
ANTICOLLAPSE = ("sigreg", "vicreg", "none")
ANTICOLLAPSE_VIEWS = ("both", "full", "masked")
READOUTS = ("attention", "mean", "mean_max", "concat")
GAT_STYLES = ("split", "concat")
TOKEN_MIXERS = ("attention", "mlp", "mixer")
ZHEAD_FITS = ("target", "online")
THREAT_HEADS = ("linear", "bilinear", "piece_mlp")     # the legal-threat head, weakest first
THREAT_MODES = ("binary", "count")
MOVE_ENCODINGS = ("tokens", "squares", "rank_file")
MOVE_FRAMES = ("start", "mover")
ROLLOUT_TARGETS = ("all", "log")


# ##### ##### ##### ##### #####
#       Configuration


@dataclass
class JEPAConfig:
    """
    Every knob for the encoder, the predictors and the training signal. Field names are the
    ConfigSpace hyperparameter names, so a DEHB sample becomes a config with JEPAConfig.from_dict.
    """
    # ----- Graph (fixed by chess_graph) -----
    node_feature_dim: int = cg.NUM_NODE_FEATURES
    num_edge_types: int = cg.NUM_EDGE_TYPES
    orientation_anchor: bool = False # one more edge feature, on a1's self-loop only, so left and right differ
    orientation_flag: bool = False   # a learned vector added to a1's input (one more node feature), so left and right differ
    orientation_files: bool = False  # a learned vector per file (a to h) added to every square's input: each square is
                                     # told its file, the one thing about where it is that the graph does not say
    orientation_edges: bool = False  # two more edge features, on the edges that run across the board: whether the
                                     # sending square stands to the right of the receiving one, or to its left
    mark_init_scale: float = 1.0     # the encoder's starting weights on those marks, times this (the same draw)

    # ----- Square stage: GAT layers on the chess graph -----
    gat_dim: int = 128
    gat_heads: int = 4
    gat_layers: int = 3              # at least 2, so every square can tell which way the board faces
    gat_dropout: float = 0.0
    gat_style: str = "split"         # "split": the heads share the layer's width, added back to the input (residual);
                                     # "concat": every head sees and returns the full width, the heads sit side by
                                     # side with the square's own features, and a per-square MLP reduces them to a
                                     # width gat_growth times the layer's input
    gat_growth: float = 1.5          # (concat) each layer's output width over its input width
    gat_mlp_layers: int = 1          # (concat) hidden layers of each layer's per-square MLP, each as wide as its output
    gat_sum: bool = False            # also sum the neighbours' edge-aware messages: the heads average over the
                                     # squares they attend to, a sum can count them
    gat_residual: bool = False       # (concat) add the layer's input to the first channels of its output, so what a
                                     # layer does not change passes through (training cannot simply drop it)

    # ----- Extra tokens -----
    token_variant: str = "unpool"    # "squares" | "registers" | "unpool"
    num_registers: int = 32
    unpool_layers: int = 2
    unpool_hidden: int = 128         # hidden width of the MLPs inside each unpooling layer
    unpool_edge_dim: int = 16        # width of the edge features the unpooling layers produce
    unpool_dim: int = 0              # (readout "concat") the width the unpooling layers and their GATs work at: a
                                     # linear map brings the square tokens to it first. 0: the square tokens' own width
    unpool_slot_dim: int = 64        # (readout "concat") the width of each unpooled node's slot in what z is made from

    # ----- Transformer over the tokens -----
    d_model: int = 256
    transformer_layers: int = 4      # 0: no transformer, the square tokens go straight to the readout
    transformer_heads: int = 8
    transformer_ff_mult: int = 4
    transformer_dropout: float = 0.0
    token_mixer: str = "attention"   # what mixes the tokens in each of those layers: "attention" (a transformer),
                                     # "mlp" (nothing: each token through the per-token MLP only, the same depth
                                     # without mixing) or "mixer" (MLP-Mixer: an MLP across the tokens, then the
                                     # per-token MLP; its weights belong to token slots, so it tells the squares
                                     # apart, and it cannot take the unpooled nodes)
    mixer_hidden: int = 256          # hidden width of the MLP-Mixer's across-tokens MLP

    # ----- Readout -----
    readout: str = "attention"       # "attention": learned queries attend over the tokens; "mean": their mean;
                                     # "mean_max": their mean and per-dimension maximum side by side; "concat":
                                     # the 64 square tokens side by side, each in its own slot
    readout_queries: int = 8
    readout_hidden: int = 0          # > 0: an MLP with this hidden width turns the pooled tokens into z (0: one linear layer)
    readout_layers: int = 1          # that MLP's hidden layers
    z_dim: int = 1024                # (LiDAR and RankMe grow with it: they only compare at one z_dim)

    # ----- Masked-square predictor (a GAT on the chess graph) -----
    pred_dim: int = 128
    pred_gat_layers: int = 3
    pred_heads: int = 4
    pred_transformer_layers: int = 0 # transformer layers over the 64 squares after the predictor's GATs

    # ----- Next-position predictor -----
    move_dim: int = 128
    next_hidden: int = 1024
    next_layers: int = 2
    next_residual: bool = True       # the next-position predictor adds its output to z (it predicts the change).
                                     # False: it outputs the next z outright. Boards are seen from the side to move,
                                     # so whatever says which side is better off changes sign every ply, and
                                     # "no change" is as wrong as can be for it
    move_encoding: str = "tokens"    # how it is told the move's from/to squares: "tokens" (the starting position's
                                     # square tokens, which mirror with the board), "squares" (a learned embedding
                                     # per from square and per to square) or "rank_file" (learned embeddings of
                                     # their files and ranks); the last two name squares in the side to move's frame
    move_piece: bool = False         # also tell it the moving piece's type
    move_frame: str = "start"        # the frame named squares ("squares" / "rank_file") are given in: "start" (the
                                     # starting position's, at every step, so on the other side's moves the ranks
                                     # run against the z the move is applied to) or "mover" (the side making the
                                     # move: the frame of that z, and one rule for every step)
    predictor_input_norm: bool = False   # layer-normalize z where it enters the next-position, whole-board and
                                         # move predictors. Their targets are layer-normalized and a rollout's later
                                         # steps are fed the previous prediction, so with raw z the first step alone
                                         # reads another scale and the "+ z" of a residual predictor starts off it

    # ----- Move predictor (inverse dynamics): z before and after a move -> the move's from/to squares -----
    inverse_weight: float = 0.0      # its loss weight; 0 leaves the predictor out
    inverse_hidden: int = 1024

    # ----- Whole-board predictor: the target's z of the whole board from z of the masked board -----
    zpred_weight: float = 0.0        # its loss weight; 0 leaves the predictor out
    zpred_hidden: int = 1024
    zpred_layers: int = 2

    # ----- Heads graded against the board (the rules' answers, not the target encoder's) -----
    count_weight: float = 0.0        # piece-count decoder's loss weight; 0 leaves it out. From z of the whole
                                     # board: how many of each piece type each side has (12 numbers)
    count_hidden: int = 1024
    legal_weight: float = 0.0        # legal-move head's loss weight; 0 leaves it out. For each edge of the chess
                                     # graph leaving one of the mover's pieces, from the square tokens at its two
                                     # ends: whether a legal move goes along it
    legal_hidden: int = 256
    decode_weight: float = 0.0       # position decoder's loss weight; 0 leaves it out. From z of the whole board:
                                     # what stands on each of the 64 squares (see square_classes)
    decode_hidden: int = 1024

    # ----- The heads that read only z, judging predicted z (see the module docstring) -----
    decode_next_weight: float = 0.0     # the decoder on the predicted next z, against the next position
    decode_masked_weight: float = 0.0   # the decoder on the whole-board z predicted from the masked board's z
    zlegal_weight: float = 0.0          # the z-level legal-move head on the position's own (online) z
    zlegal_next_weight: float = 0.0     # ... on the predicted next z, against the next position's legal moves
    zlegal_masked_weight: float = 0.0   # ... on the whole-board z predicted from the masked board's z
    zlegal_hidden: int = 1024           # the head's two MLPs (one for z, one for the move) have this hidden width
    zlegal_dim: int = 512               # and compare vectors of this size
    zhead_fit: str = "target"           # what a head judging predictions learns from: "target" (the target
                                        # encoder's z of real positions, no gradient into the encoder) or
                                        # "online" (the online encoder's z of the whole board, gradient on)

    # ----- The legal-threat head (reads only z too; see the module docstring) -----
    zthreat_weight: float = 0.0         # on the position's own (online) z; with all three at 0 there is no head
    zthreat_next_weight: float = 0.0    # ... on the predicted next z, against the next position's threats
    zthreat_masked_weight: float = 0.0  # ... on the whole-board z predicted from the masked board's z
    zthreat_fit_weight: float = 1.0     # with zhead_fit "online": the weight of the head's own learning from the
                                        # position's z, which trains the encoder too (gradient on). Lowered together
                                        # with the two above, the whole head pulls less on the encoder
    zthreat_plies: int = 2              # the head answers for 0, 1, ..., this many plies of play (the labels
                                        # must be at least this deep)
    zthreat_rollout_steps: int = 2      # the predicted next z is judged on the positions after this many of the
                                        # rollout's first moves (those that are graded at all): each needs a label,
                                        # so past what the labels database holds each costs a search
    zthreat_branches: bool = False      # also judge the predicted z of the positions on rollout_branches (to the
                                        # same number of plies): each needs a label, so each costs a search
    zthreat_tree_labels: int = 3        # (rollout_tree) how many of a tree's positions within zthreat_rollout_steps
                                        # plies of the start get a label and are judged, drawn evenly among them;
                                        # -1: all of them. Each costs a search: 3 is what one line labelled to 3
                                        # plies costs, -1 up to rollout_tree searches a sample
    zthreat_head: str = "linear"        # "linear" | "bilinear" | "piece_mlp": how much the head works out itself
    zthreat_mode: str = "binary"        # "binary": can the threat arise; "count": also in how many sequences
    zthreat_count_weight: float = 1.0   # ("count") the count term's weight beside the yes/no term
    zthreat_dim: int = 128              # ("bilinear") the size of the piece and target-square vectors
    zthreat_hidden: int = 256           # ("piece_mlp") the width of each piece square's hidden layer
    zthreat_start_plies: int = 1        # the curriculum: plies 0 to this are graded from the start, and one
    zthreat_stage_positions: int = 0    # more every this many training positions (0: all of them from the start)

    # ----- The material head (reads only z too, graded against the legal-threat labels; see the module docstring) -----
    zmaterial_weight: float = 0.0       # on the position's own (online) z; with all three at 0 there is no head
    zmaterial_next_weight: float = 0.0  # ... on the predicted next z, against the next position's labels (the
                                        # positions the threat labels cover: zthreat_rollout_steps and the two below it)
    zmaterial_masked_weight: float = 0.0  # ... on the whole-board z predicted from the masked board's z
    zmaterial_fit_weight: float = 1.0   # with zhead_fit "online": the weight of the head's own learning from the
                                        # position's z, which trains the encoder too (as zthreat_fit_weight)
    zmaterial_plies: int = 2            # the head answers for k = 1, ..., this many plies (the labels must be this - 1
                                        # plies deep: beside a threat head, up to zthreat_plies + 1 costs no more search)
    zmaterial_exact: bool = False       # False: the pieces that could come to a square within k plies; True: those
                                        # that could move there after exactly k - 1 plies of play
    zmaterial_hidden: int = 1024        # the head's two MLPs (one for z, one for the square and k) have this hidden
    zmaterial_dim: int = 128            # width, and compare vectors of this size, one per piece kind from z

    # ----- Objectives -----
    mask_weight: float = 1.0
    next_weight: float = 1.0
    loss_type: str = "smooth_l1"     # "smooth_l1" | "mse", on layer-normalized targets

    # ----- Anti-collapse regularization on z -----
    anticollapse: str = "sigreg"     # "sigreg" | "vicreg" | "none"
    sigreg_weight: float = 0.05      # LeJEPA's default lambda
    vicreg_weight: float = 1.0       # VICReg's variance weight equals its invariance weight; our losses play that role
    anticollapse_squares: bool = False   # also regularize the square tokens (not only z)
    anticollapse_square_mean: bool = False  # also regularize each regularized view's mean square token, at the same
                                            # weight as its z: when unpooled nodes join a mean readout, z can take
                                            # all its spread from them while the square tokens collapse
    sigreg_slices: int = 256         # random 1-D projections per step
    sigreg_points: int = 17          # quadrature points of the Epps-Pulley integral on [0, sigreg_t_max]
    sigreg_t_max: float = 3.0
    sigreg_unbiased: bool = True     # finite-sample-unbiased Epps-Pulley statistic (see sigreg)
    vicreg_cov_ratio: float = 0.04   # covariance weight relative to the variance term (VICReg's 1 : 25)
    decorrelation_weight: float = 0.0  # adds VICReg's covariance (decorrelation) term on top of SIGReg: SIGReg's
                                       # random 1-D projections barely see a few strong factors spread across all
                                       # dimensions, which correlated dimensions are; 0 turns it off
    anticollapse_views: str = "both" # which views' z are regularized: "both", "full" or "masked"
    projector_layers: int = 0        # > 0: the regularizers act on an MLP head's output instead of on z itself, so
    projector_hidden: int = 2048     # the head, not z, bends to fit the target distribution (z is the
    projector_dim: int = 256         # representation; the head is only used in training)

    # ----- Rollout curriculum (predicting several moves ahead; a "move" is one ply) -----
    rollout_start_steps: int = 1     # the rollout's length at the start of training
    rollout_max_steps: int = 4       # the longest rollout
    rollout_stage_positions: int = 250_000   # training positions per curriculum stage (0: full length from the start)
    rollout_ramp_fraction: float = 0.25      # a newly added step's weight ramps from 0 to 1 over this part of its stage
    rollout_step_decay: float = 1.0  # step k's loss weight is decay ** (k - 1)
    rollout_targets: str = "all"     # which steps get a loss (and a target graph): "all", or "log" (1, 2, 3, every
                                     # power of two and the step after it, and the last two), so long rollouts need
                                     # few target encodings
    rollout_siblings: int = 1        # different first moves predicted from each position: the rollout's own and
                                     # this many less one other legal moves (one ply each, graded as step 1), so a
                                     # batch asks what tells the moves of one board apart
    rollout_branches: Tuple[int, ...] = ()   # other lines of play predicted from each position, one for each number:
                                     # a first move no other line starts with, then random moves, that many plies
                                     # in all (at most rollout_max_steps; a step is graded with the rollout's step
                                     # of the same number). (4-ply rollout, branches (3, 3): ten positions a sample)
    rollout_tree: int = 0            # above 0: every sample's positions to predict are a random TREE of this many
                                     # instead (ld.RolloutTree), in place of the rollout, siblings and branches. It
                                     # grows a position at a time: a ply on from the last one, or another move from
                                     # a position already moved from (the starting one included). No position is deeper
                                     # than rollout_max_steps; the curriculum cuts the trees by depth as it does
                                     # rollouts. Every predicted position then counts the same in the losses
                                     # (losses' per_position), whatever its depth holds in a batch
    rollout_branch_probability: float = 0.5  # (trees) the chance, at each position, of branching (another move from
                                     # a position already moved from) instead of going on with the current line: a
                                     # tree of ten has 1 + 9 times this many lines on average. 0 is one line of
                                     # rollout_tree plies (tall), 1 is rollout_tree different first moves (wide)
    rollout_branch_per_sample: bool = True   # (trees) each sample draws its own chance, from a Beta distribution with
                                     # rollout_branch_probability as its mean, so one batch holds tall and wide
                                     # trees alike; False: every sample uses that number itself

    # ----- Unpooling decisions (REINFORCE) -----
    unpool_rl: bool = True           # False freezes the decision policy; everything else still trains
    rl_coef: float = 0.01
    rl_entropy_coef: float = 1e-3

    # ----- Target encoder -----
    ema_start: float = 0.996         # moving-average momentum, raised to ema_end over training
    ema_end: float = 1.0

    # ----- Masks (passed to the data pipeline) -----
    mask_min_ratio: float = 0.15
    mask_max_ratio: float = 0.40
    mask_max_block_radius: int = 1
    mask_max_block_side: int = 0     # above 0: blocks of side 1 to this (1x1, 2x2, ...) instead of blocks by radius
    masked_ramp_positions: int = 0   # above 0: everything that reads the masked board comes in gradually (for a run
                                     # that starts from one trained without it): its losses and the regularizer's
                                     # share for it count masked_ramp_floor until masked_ramp_start positions have
                                     # been seen, then rise in a straight line to 1 over this many (masked_schedule)
    masked_ramp_start: int = 0
    masked_ramp_floor: float = 0.01

    # ----- Optimizer (read by the training loop) -----
    lr: float = 3e-4
    weight_decay: float = 0.05

    @classmethod
    def from_dict(cls, values: Dict[str, Any]) -> "JEPAConfig":
        """Build a config from a (possibly partial) dict such as a DEHB sample; unknown keys are ignored."""
        names = {f.name for f in dataclasses.fields(cls)}
        clean = {k: (v.item() if hasattr(v, "item") else v) for k, v in values.items() if k in names}
        if "rollout_branches" in clean:                 # (a list in a JSON file)
            clean["rollout_branches"] = tuple(int(length) for length in clean["rollout_branches"])
        return cls(**clean)

    def to_dict(self) -> Dict[str, Any]:
        """The settings as JSON holds them (a list for rollout_branches), so a dict read back from a file is
        equal to the one written; from_dict takes either."""
        values = dataclasses.asdict(self)
        values["rollout_branches"] = list(self.rollout_branches)
        return values

    def mask_config(self) -> ld.MaskConfig:
        return ld.MaskConfig(self.mask_min_ratio, self.mask_max_ratio, self.mask_max_block_radius, self.mask_max_block_side)

    def rollout_tree_spec(self) -> Optional[ld.RolloutTree]:
        """The random tree each sample's positions to predict form (for the loaders), or None without one."""
        if self.rollout_tree <= 0:
            return None
        return ld.RolloutTree(int(self.rollout_tree), self.rollout_max_steps, float(self.rollout_branch_probability),
                              bool(self.rollout_branch_per_sample))

    @property
    def uses_unpool(self) -> bool:
        return self.token_variant == "unpool"

    @property
    def edge_dim(self) -> int:
        """Width of the chess graph's edge features as the GAT layers read them."""
        return self.num_edge_types + int(self.orientation_anchor)

    @property
    def uses_masked_view(self) -> bool:
        """Whether anything reads the masked board: the masked-square loss, the whole-board prediction or a head
        judging it, or the regularizer. When nothing does (all four weights 0 and anticollapse_views "full"),
        the masked board is not encoded at all."""
        regularized = self.anticollapse != "none" and (self.anticollapse_views in ("both", "masked")
                                                       or self.anticollapse_squares)
        return (self.mask_weight > 0 or self.zpred_weight > 0 or self.decode_masked_weight > 0
                or self.zlegal_masked_weight > 0 or self.zthreat_masked_weight > 0
                or self.zmaterial_masked_weight > 0 or regularized)

    @property
    def decodes_predictions(self) -> bool:
        return self.decode_next_weight > 0 or self.decode_masked_weight > 0

    @property
    def zlegal_judges_predictions(self) -> bool:
        return self.zlegal_next_weight > 0 or self.zlegal_masked_weight > 0

    @property
    def zthreat_judges_predictions(self) -> bool:
        return self.zthreat_next_weight > 0 or self.zthreat_masked_weight > 0

    @property
    def uses_threats(self) -> bool:
        """Whether the model has the legal-threat head (and its batches must carry threat labels)."""
        return self.zthreat_weight > 0 or self.zthreat_judges_predictions

    @property
    def zmaterial_judges_predictions(self) -> bool:
        return self.zmaterial_next_weight > 0 or self.zmaterial_masked_weight > 0

    @property
    def uses_material(self) -> bool:
        """Whether the model has the material head (its batches must carry threat labels too: its answers are read off them)."""
        return self.zmaterial_weight > 0 or self.zmaterial_judges_predictions

    @property
    def threat_label_plies(self) -> int:
        """How many plies deep the batches' legal-threat labels must be for the heads graded against them
        (-1: the model has no such head, and its batches need no labels)."""
        return max(self.zthreat_plies if self.uses_threats else -1,
                   self.zmaterial_plies - 1 if self.uses_material else -1)

    @property
    def mark_dim(self) -> int:
        """How many left / right mark features the square GAT layers and the masked-square predictor's read
        on top of edge_dim (the unpooling layers do not get them)."""
        return 2 * int(self.orientation_edges)

    @property
    def gat_widths(self) -> List[int]:
        """Width of the square tokens entering each square GAT layer, then leaving the last one."""
        widths = [self.gat_dim]
        for _ in range(self.gat_layers):
            widths.append(widths[-1] if self.gat_style == "split" else int(round(widths[-1] * self.gat_growth)))
        return widths

    @property
    def unpool_slots(self) -> bool:
        """Whether the unpooled nodes reach z through slots anchored to the squares they descend from."""
        return self.uses_unpool and self.readout == "concat"

    @property
    def unpool_width(self) -> int:
        """The width the unpooling layers and their GATs work at."""
        return self.unpool_dim if self.unpool_dim > 0 else self.gat_widths[-1]

    @property
    def max_tokens(self) -> int:
        if self.token_variant == "registers":
            return 64 + self.num_registers
        if self.token_variant == "unpool":
            return 64 + 64 * 2 ** self.unpool_layers
        return 64

    def validate(self) -> None:
        if self.token_variant not in TOKEN_VARIANTS:
            raise ValueError(f"token_variant must be one of {TOKEN_VARIANTS}")
        if self.gat_layers < 1 or self.pred_gat_layers < 1:
            raise ValueError("gat_layers and pred_gat_layers must be at least 1")
        if self.d_model % self.transformer_heads:
            raise ValueError("d_model must be divisible by transformer_heads")
        if self.gat_dim % self.gat_heads or self.pred_dim % self.pred_heads:
            raise ValueError("gat_dim and pred_dim must be divisible by their head counts")
        if self.uses_unpool and (self.unpool_layers < 1 or self.gat_dim < 4):
            raise ValueError("the unpool variant needs unpool_layers >= 1 and gat_dim >= 4")
        if self.token_variant == "registers" and self.num_registers < 1:
            raise ValueError("the registers variant needs num_registers >= 1")
        if self.loss_type not in ("smooth_l1", "mse"):
            raise ValueError("loss_type must be smooth_l1 or mse")
        if self.anticollapse not in ANTICOLLAPSE:
            raise ValueError(f"anticollapse must be one of {ANTICOLLAPSE}")
        if self.rollout_max_steps < 1 or self.rollout_stage_positions < 0:
            raise ValueError("need rollout_max_steps >= 1 and rollout_stage_positions >= 0")
        if not 1 <= self.rollout_start_steps <= self.rollout_max_steps:
            raise ValueError("need 1 <= rollout_start_steps <= rollout_max_steps")
        if self.rollout_targets not in ROLLOUT_TARGETS:
            raise ValueError(f"rollout_targets must be one of {ROLLOUT_TARGETS}")
        if self.rollout_siblings < 1:
            raise ValueError("rollout_siblings must be at least 1")
        if any(int(length) != length or not 1 <= length <= self.rollout_max_steps for length in self.rollout_branches):
            raise ValueError("rollout_branches must be whole numbers of plies from 1 to rollout_max_steps")
        if self.rollout_tree < 0 or int(self.rollout_tree) != self.rollout_tree:
            raise ValueError("rollout_tree must be 0 (no tree) or a whole number of positions")
        if self.rollout_tree > 0 and (self.rollout_siblings > 1 or self.rollout_branches):
            raise ValueError("rollout_tree takes the place of rollout_siblings and rollout_branches: leave those at "
                             "1 and ()")
        if not 0.0 <= self.rollout_branch_probability <= 1.0:
            raise ValueError("rollout_branch_probability must be between 0 and 1")
        if self.zthreat_tree_labels < -1 or int(self.zthreat_tree_labels) != self.zthreat_tree_labels:
            raise ValueError("zthreat_tree_labels must be -1 (every position in the window) or a whole number of positions")
        if self.mark_init_scale <= 0:
            raise ValueError("mark_init_scale must be positive")
        if self.anticollapse_views not in ANTICOLLAPSE_VIEWS:
            raise ValueError(f"anticollapse_views must be one of {ANTICOLLAPSE_VIEWS}")
        if self.gat_style not in GAT_STYLES:
            raise ValueError(f"gat_style must be one of {GAT_STYLES}")
        if self.gat_style == "concat" and self.uses_unpool and self.readout != "concat":
            raise ValueError("unpooling after gat_style 'concat' needs readout 'concat': the other readouts put the "
                             "unpooled nodes through the square tokens' projection, at the square stage's first width")
        if self.unpool_dim < 0 or self.unpool_slot_dim < 1:
            raise ValueError("need unpool_dim >= 0 and unpool_slot_dim >= 1")
        if self.unpool_dim > 0 and not self.unpool_slots:
            raise ValueError("unpool_dim needs token_variant 'unpool' with readout 'concat'")
        if self.unpool_slots and self.transformer_layers > 0:
            raise ValueError("unpooling into slots (readout 'concat') has no transformer: transformer_layers must be 0")
        if self.unpool_slots and (self.unpool_width < 4 or self.unpool_width % self.gat_heads):
            raise ValueError("the unpooling layers' width (unpool_dim, or the square tokens' final width) must be at "
                             "least 4 and divisible by gat_heads")
        if self.gat_growth < 1:
            raise ValueError("gat_growth must be at least 1")
        if self.gat_mlp_layers < 1 or self.readout_layers < 1:
            raise ValueError("gat_mlp_layers and readout_layers must be at least 1")
        if self.zthreat_rollout_steps < 0:
            raise ValueError("zthreat_rollout_steps must be at least 0")
        if self.gat_residual and self.gat_style != "concat":
            raise ValueError("gat_residual needs gat_style 'concat' (the split layers always add their input)")
        if self.readout not in READOUTS:
            raise ValueError(f"readout must be one of {READOUTS}")
        if self.readout_hidden < 0:
            raise ValueError("readout_hidden must be at least 0")
        if self.readout == "concat" and self.token_variant == "registers":
            raise ValueError("readout 'concat' gives the 64 squares (and the nodes unpooled from them) slots of their "
                             "own: it takes token_variant 'squares' or 'unpool', not registers")
        if self.token_mixer not in TOKEN_MIXERS:
            raise ValueError(f"token_mixer must be one of {TOKEN_MIXERS}")
        if self.token_mixer == "mixer" and self.uses_unpool:
            raise ValueError("token_mixer 'mixer' needs a fixed number of tokens, so not the unpool variant")
        if self.transformer_layers < 0 or self.pred_transformer_layers < 0:
            raise ValueError("transformer_layers and pred_transformer_layers must be at least 0")
        if self.zpred_weight < 0 or self.zpred_layers < 1 or self.projector_layers < 0:
            raise ValueError("need zpred_weight >= 0, zpred_layers >= 1 and projector_layers >= 0")
        if self.move_encoding not in MOVE_ENCODINGS:
            raise ValueError(f"move_encoding must be one of {MOVE_ENCODINGS}")
        if self.move_encoding == "rank_file" and self.d_model % 2:
            raise ValueError("move_encoding 'rank_file' needs an even d_model")
        if self.move_frame not in MOVE_FRAMES:
            raise ValueError(f"move_frame must be one of {MOVE_FRAMES}")
        if self.move_frame == "mover" and self.move_encoding == "tokens":
            raise ValueError("move_frame 'mover' needs named squares (move_encoding 'squares' or 'rank_file'): "
                             "the square tokens exist only in the starting position's frame")
        if self.inverse_weight < 0:
            raise ValueError("inverse_weight must be at least 0")
        if self.count_weight < 0 or self.legal_weight < 0 or self.decode_weight < 0:
            raise ValueError("count_weight, legal_weight and decode_weight must be at least 0")
        if min(self.decode_next_weight, self.decode_masked_weight, self.zlegal_weight, self.zlegal_next_weight,
               self.zlegal_masked_weight) < 0:
            raise ValueError("the z heads' weights must be at least 0")
        if self.zhead_fit not in ZHEAD_FITS:
            raise ValueError(f"zhead_fit must be one of {ZHEAD_FITS}")
        if self.zhead_fit == "online" and ((self.decodes_predictions and self.decode_weight > 0)
                                           or (self.zlegal_judges_predictions and self.zlegal_weight > 0)
                                           or (self.zthreat_judges_predictions and self.zthreat_weight > 0)
                                           or (self.zmaterial_judges_predictions and self.zmaterial_weight > 0)):
            raise ValueError("with zhead_fit 'online' a head judging predictions already learns from the online z "
                             "of the whole board: leave decode_weight / zlegal_weight / zthreat_weight / "
                             "zmaterial_weight at 0")
        if min(self.zthreat_weight, self.zthreat_next_weight, self.zthreat_masked_weight, self.zthreat_count_weight) < 0:
            raise ValueError("the legal-threat head's weights must be at least 0")
        if self.zthreat_fit_weight <= 0:
            raise ValueError("zthreat_fit_weight must be above 0: it is what the head itself learns from")
        if self.zthreat_head not in THREAT_HEADS:
            raise ValueError(f"zthreat_head must be one of {THREAT_HEADS}")
        if self.zthreat_mode not in THREAT_MODES:
            raise ValueError(f"zthreat_mode must be one of {THREAT_MODES}")
        if not 0 <= self.zthreat_start_plies <= self.zthreat_plies or self.zthreat_stage_positions < 0:
            raise ValueError("need 0 <= zthreat_start_plies <= zthreat_plies and zthreat_stage_positions >= 0")
        if self.zthreat_dim < 1 or self.zthreat_hidden < 1:
            raise ValueError("zthreat_dim and zthreat_hidden must be at least 1")
        if min(self.zmaterial_weight, self.zmaterial_next_weight, self.zmaterial_masked_weight) < 0:
            raise ValueError("the material head's weights must be at least 0")
        if self.zmaterial_fit_weight <= 0:
            raise ValueError("zmaterial_fit_weight must be above 0: it is what the head itself learns from")
        if self.zmaterial_plies < 1 or self.zmaterial_hidden < 1 or self.zmaterial_dim < 1:
            raise ValueError("zmaterial_plies, zmaterial_hidden and zmaterial_dim must be at least 1")
        if not 0 < self.rollout_ramp_fraction <= 1 or self.rollout_step_decay <= 0:
            raise ValueError("need 0 < rollout_ramp_fraction <= 1 and rollout_step_decay > 0")
        if not 0 <= self.mask_min_ratio <= self.mask_max_ratio <= 1:
            raise ValueError("need 0 <= mask_min_ratio <= mask_max_ratio <= 1")
        if not 0 <= self.mask_max_block_side <= 8:
            raise ValueError("mask_max_block_side must be from 0 (blocks by radius) to 8")
        if self.masked_ramp_positions < 0 or self.masked_ramp_start < 0 or not 0 < self.masked_ramp_floor <= 1:
            raise ValueError("need masked_ramp_positions >= 0, masked_ramp_start >= 0 and 0 < masked_ramp_floor <= 1")


def _mlp(sizes: Sequence[int]) -> nn.Sequential:
    """Linear -> LayerNorm -> GELU between every pair of sizes; the last layer is linear."""
    layers: List[nn.Module] = []
    for i in range(len(sizes) - 2):
        layers += [nn.Linear(sizes[i], sizes[i + 1]), nn.LayerNorm(sizes[i + 1]), nn.GELU()]
    layers.append(nn.Linear(sizes[-2], sizes[-1]))
    return nn.Sequential(*layers)


class _NoTransformer(nn.Module):
    """Stands in for the transformer when transformer_layers = 0: the tokens pass through unchanged."""

    def forward(self, tokens: torch.Tensor, src_key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        return tokens


class _MLPBlocks(nn.Module):
    """
    Stands in for the transformer when token_mixer is "mlp" or "mixer": transformer_layers pre-norm residual
    blocks shaped like the transformer's, with the attention replaced. "mlp": by nothing, so each block is
    only the per-token MLP (the transformer's depth without its mixing). "mixer": by an MLP across the
    tokens, the same for every channel (MLP-Mixer, Tolstikhin et al. 2021); its weights belong to token
    slots, so the tokens must come in a fixed number and order.
    """

    def __init__(self, config: JEPAConfig, num_tokens: int):
        super().__init__()
        c = config
        d, ff = c.d_model, c.transformer_ff_mult * c.d_model
        self.token_mix = nn.ModuleList(
            nn.ModuleDict({"norm": nn.LayerNorm(d), "mlp": nn.Sequential(
                nn.Linear(num_tokens, c.mixer_hidden), nn.GELU(), nn.Linear(c.mixer_hidden, num_tokens))})
            for _ in range(c.transformer_layers)) if c.token_mixer == "mixer" else None
        self.channel = nn.ModuleList(nn.Sequential(nn.LayerNorm(d), nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
                                     for _ in range(c.transformer_layers))

    def forward(self, tokens: torch.Tensor, src_key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        for k, channel in enumerate(self.channel):
            if self.token_mix is not None:
                mix = self.token_mix[k]
                tokens = tokens + mix["mlp"](mix["norm"](tokens).transpose(1, 2)).transpose(1, 2)
            tokens = tokens + channel(tokens)
        return tokens


def with_orientation_anchor(edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
    """
    edge_attr with one more column, 1 only on a1's self-loop (node 0 of each 64-node graph; every square
    has a self-loop, see chess_graph.to_single_graph). It depends on nothing in the position, so a hidden
    a1 keeps it like it keeps its other static edges.
    """
    anchor = (edge_index[0] == edge_index[1]) & (edge_index[0] % 64 == 0)
    return torch.cat([edge_attr, anchor.unsqueeze(-1).to(edge_attr.dtype)], dim=-1)


def with_orientation_edges(edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
    """
    edge_attr with two more columns that say which way an edge runs across the board. For the edge that
    carries a message from one square to another (edge_index[0] to edge_index[1]): the first is 1 when the
    sending square stands to the right of the receiving one (on a later file), the second when it stands to
    its left. Edges along a file and self-loops get neither. Like the anchor, the marks depend on nothing in
    the position, so hidden squares keep them. (Node = 64 * graph + 8 * rank + file, and turning the board
    for the side to move flips the ranks only, so right is always towards the h file.)
    """
    across = edge_index[0] % 8 - edge_index[1] % 8
    marks = torch.stack([across > 0, across < 0], dim=-1).to(edge_attr.dtype)
    return torch.cat([edge_attr, marks], dim=-1)


def _own_generator(offset: int) -> torch.Generator:
    """
    The random numbers an option's own weights start from (the left / right marks', the sum branch's): the
    run's seed, but a stream of their own, so every other weight starts as it would without the option.
    """
    return torch.Generator().manual_seed(torch.initial_seed() + offset)


def _add_inputs(linear: nn.Module, extra: int, generator: Optional[torch.Generator], scale: float = 1.0) -> None:
    """
    Give a linear layer (weight [out, in]) `extra` more inputs, in place. The new columns come last and are
    drawn from `generator`, uniformly within the range of the existing ones (times `scale`), so the existing
    weights and the global random stream are what they would be without the new inputs.
    """
    if extra <= 0:
        return
    weight = linear.weight.data
    bound = float(weight.abs().max())
    new = (torch.rand(weight.size(0), extra, generator=generator) * 2 - 1) * bound * scale
    linear.weight = nn.Parameter(torch.cat([weight, new.to(weight)], dim=1))
    # The layer's recorded input size is left alone: PyG's Linear re-draws a weight of that size from the global
    # stream whenever it is deep-copied (as the target encoder is), so changing it would shift every later weight


def _mlp_from(generator: Optional[torch.Generator], sizes: Sequence[int]) -> nn.Sequential:
    """_mlp(sizes) with its linear layers drawn from `generator` (None: the global stream)."""
    layers: List[nn.Module] = []
    for i in range(len(sizes) - 2):
        layers += [_linear_from(generator, sizes[i], sizes[i + 1]), nn.LayerNorm(sizes[i + 1]), nn.GELU()]
    layers.append(_linear_from(generator, sizes[-2], sizes[-1]))
    return nn.Sequential(*layers)


def _linear_from(generator: Optional[torch.Generator], in_dim: int, out_dim: int, bias: bool = True) -> nn.Linear:
    """nn.Linear(in_dim, out_dim) in its usual starting range, drawn from `generator` (None: the global stream)."""
    layer = nn.utils.skip_init(nn.Linear, in_dim, out_dim, bias=bias)
    bound = in_dim ** -0.5
    with torch.no_grad():
        layer.weight.copy_((torch.rand(out_dim, in_dim, generator=generator) * 2 - 1) * bound)
        if bias:
            layer.bias.copy_((torch.rand(out_dim, generator=generator) * 2 - 1) * bound)
    return layer


MEAN_NEIGHBOURS = 29.0                                              # of a square in the chess graph, self-loop included


def _summed_messages(h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor, edge: nn.Module) -> torch.Tensor:
    """
    gat_sum's branch: for every square, the sum over the squares it hears of GELU(neighbour + edge(what the
    edge says)): what each neighbour is and how it relates, added up, so two attackers weigh twice one. The
    chess graph's edges are fixed movement patterns, so a square has 24-36 neighbours, most of them empty;
    the sum is divided by their average count (a constant, so counts survive), or it would be some 30 times
    the size of what it joins and drown it in the LayerNorm.
    """
    source, target = edge_index
    messages = F.gelu(h[source] + edge(edge_attr))
    return messages.new_zeros(h.shape).index_add_(0, target, messages) / MEAN_NEIGHBOURS


class _GATBlock(nn.Module):
    """
    A residual GAT layer, h + GELU(LayerNorm(GAT(h))), its width split across the heads.
    add_self_loops=False for the chess graph, which brings its own self-loops (some carry castling
    flags; see chess_graph.to_single_graph); True for unpooled graphs, which have none.
    marks > 0: the edge features carry that many more columns (with_orientation_edges), read by weights
    drawn from mark_generator, times mark_scale.
    summed: a branch beside the heads (for the chess graph), h + GELU(LayerNorm(GAT(h) + W sum)), where sum is
    _summed_messages: each head averages over the squares it attends to, so only the sum can tell one
    attacker from two. The branch's weights are drawn from sum_generators[0], those reading its marks from
    sum_generators[1], so the heads' weights (marks included) are those of a layer without the branch.
    """

    def __init__(self, dim: int, heads: int, edge_dim: int, dropout: float, add_self_loops: bool = True,
                 marks: int = 0, mark_generator: Optional[torch.Generator] = None, summed: bool = False,
                 sum_generators: Sequence[Optional[torch.Generator]] = (None, None), mark_scale: float = 1.0):
        super().__init__()
        self.gat = GATConv(dim, dim // heads, heads=heads, concat=True, dropout=dropout, edge_dim=edge_dim,
                           add_self_loops=add_self_loops)
        _add_inputs(self.gat.lin_edge, marks, mark_generator, mark_scale)
        self.edge = self.sum_out = None
        if summed:
            self.edge = _linear_from(sum_generators[0], edge_dim, dim)
            _add_inputs(self.edge, marks, sum_generators[1], mark_scale)
            self.sum_out = _linear_from(sum_generators[0], dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        out = self.gat(h, edge_index, edge_attr)
        if self.edge is not None:
            out = out + self.sum_out(_summed_messages(h, edge_index, edge_attr, self.edge))
        return h + F.gelu(self.norm(out))


class _ConcatGATBlock(nn.Module):
    """
    A GAT layer whose heads each see and return the full width, placed side by side with the square's own
    features (and, with summed = True, the sum of the neighbours' edge-aware messages), then a per-square MLP
    that reduces them to out_dim (with residual = True, the input is added to its first in_dim channels).
    Each head still averages over the squares it attends to, so heads can specialize in kinds of
    relations; only the sum (_summed_messages) can tell one attacker from two. For the chess graph,
    which brings its own self-loops.
    The sum's weights (its edge layer and its columns of the MLP's first layer) are drawn from
    sum_generators[0] and those reading its marks from sum_generators[1], so every other weight is that of
    a layer without the sum.
    The heads are GATConv's, computed densely (see _attend): GATConv itself builds a full-width message
    per edge and head, some 30 times the memory, more than the GPU holds at batch 256.
    """

    MEAN_NEIGHBOURS = MEAN_NEIGHBOURS

    def __init__(self, in_dim: int, out_dim: int, heads: int, edge_dim: int, dropout: float, summed: bool,
                 residual: bool = False, marks: int = 0, mark_generator: Optional[torch.Generator] = None,
                 sum_generators: Sequence[Optional[torch.Generator]] = (None, None), mark_scale: float = 1.0,
                 mlp_layers: int = 1):
        super().__init__()
        self.residual = residual
        self.gat = GATConv(in_dim, in_dim, heads=heads, concat=True, dropout=dropout, edge_dim=edge_dim,
                           add_self_loops=False)
        _add_inputs(self.gat.lin_edge, marks, mark_generator, mark_scale)     # (as _GATBlock's marks)
        self.edge = None
        if summed:
            self.edge = _linear_from(sum_generators[0], edge_dim, in_dim)
            _add_inputs(self.edge, marks, sum_generators[1], mark_scale)
        width = (heads + 1) * in_dim
        self.norm = nn.LayerNorm(width + int(summed) * in_dim)
        self.mlp = _mlp([width] + [out_dim] * mlp_layers + [out_dim])
        if summed:
            _add_inputs(self.mlp[0], in_dim, sum_generators[0])     # the sum's part comes last

    def _attend(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        """
        self.gat(h, edge_index, edge_attr) for graphs of 64 nodes (node = 64 * graph + square) with at most
        one edge per square pair and an edge into every square: each head's attention as a [64, 64] matrix
        per graph (-inf off the edges), applied by a matmul, so nothing is kept per edge but the logits.
        """
        gat = self.gat
        H, C, B = gat.heads, gat.out_channels, h.size(0) // 64
        x = gat.lin(h).view(B * 64, H, C)
        node_src, node_dst = (x * gat.att_src).sum(-1), (x * gat.att_dst).sum(-1)              # [B*64, H]
        edge = (gat.lin_edge.weight.view(H, C, -1) * gat.att_edge.view(H, C, 1)).sum(1)          # [H, edge_dim]
        source, target = edge_index
        logits = F.leaky_relu(node_src[source] + node_dst[target] + edge_attr @ edge.t(), gat.negative_slope)
        dense = h.new_full((B, 64, 64, H), float("-inf")).index_put((target // 64, target % 64, source % 64), logits)
        alpha = F.dropout(torch.softmax(dense.permute(0, 3, 1, 2), -1), gat.dropout, self.training)  # [B, H, to, from]
        out = alpha @ x.view(B, 64, H, C).transpose(1, 2)                                        # [B, H, 64, C]
        return out.transpose(1, 2).reshape(B * 64, H * C) + gat.bias

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        parts = [h, self._attend(h, edge_index, edge_attr)]
        if self.edge is not None:
            parts.append(_summed_messages(h, edge_index, edge_attr, self.edge))
        out = self.mlp(self.norm(torch.cat(parts, dim=-1)))
        return out + F.pad(h, (0, out.size(-1) - h.size(-1))) if self.residual else out


# ##### ##### ##### ##### #####
#       The encoder


def descendant_slots(parent_map: Dict[str, torch.Tensor], square: torch.Tensor, place: torch.Tensor,
                     nodes_out: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    One unpooling layer further down the family tree of the 64 squares. square / place [N]: for each node
    going into the layer, the square it descends from and its place among that square's descendants.
    parent_map: the layer's (guo v2: "f" the node a kept node becomes, "f1" / "f2" a split node's two
    children, -1 where absent). Returns the same two for the layer's nodes_out nodes: a kept node and a
    first child take place 2 * place, a second child 2 * place + 1. So after k layers a square's descendants
    sit at places below 2 ** k, each place meaning one way through the splits, and the same node of the same
    position lands in the same place whatever the rest of the board did.
    """
    new_square, new_place = square.new_empty(nodes_out), place.new_empty(nodes_out)
    for key, second in (("f", 0), ("f1", 0), ("f2", 1)):
        target = parent_map[key]
        has = target >= 0
        new_square[target[has]] = square[has]
        new_place[target[has]] = 2 * place[has] + second
    return new_square, new_place


@dataclass
class EncoderOutput:
    """
    z          [B, z_dim]    the position vectors
    squares    [B, 64, d_model]  the final square tokens (the masked-square targets / predictor inputs)
    log_prob   [B]  log-probability of each position's sampled unpooling decisions (0 without unpooling)
    entropy    [B]  their entropy
    num_tokens [B]  tokens each position had in the transformer
    num_decisions [B]  how many unpooling decisions each position's log_prob sums over (0 without unpooling)
    actions    one guo v2 UnpoolActions record per unpooling layer (empty without unpooling); pass back
               as actions_to_replay to rebuild the same enlarged graphs
    """
    z: torch.Tensor
    squares: torch.Tensor
    log_prob: torch.Tensor
    entropy: torch.Tensor
    num_tokens: torch.Tensor
    num_decisions: torch.Tensor
    actions: List[unpool.UnpoolActions]


class LabyrinthEncoder(nn.Module):
    """Chess graphs -> position vectors. See the module docstring for the structure."""

    def __init__(self, config: JEPAConfig):
        super().__init__()
        config.validate()
        self.config = c = config

        self.input_proj = nn.Linear(c.node_feature_dim, c.gat_dim)
        self.mask_token = nn.Parameter(torch.randn(c.gat_dim) * 0.02)
        self.a1_flag = None
        if c.orientation_flag:
            # Like one more node feature, 1 on a1, and initialized as input_proj's columns are, but from its own
            # generator (seeded from the run's seed): every other weight starts as it would without the flag
            g = torch.Generator().manual_seed(torch.initial_seed() + 1)
            self.a1_flag = nn.Parameter((torch.rand(c.gat_dim, generator=g) * 2 - 1) * c.node_feature_dim ** -0.5)
        self.file_marks = None
        if c.orientation_files:
            # Like eight more node features, one per file, set on every square of that file: the flag's idea
            # without the relay from a1 across the board. Also from its own generator, so runs stay paired
            g = torch.Generator().manual_seed(torch.initial_seed() + 2)
            self.file_marks = nn.Parameter((torch.rand(8, c.gat_dim, generator=g) * 2 - 1) * c.node_feature_dim ** -0.5)
        widths = c.gat_widths
        marks = dict(marks=c.mark_dim, mark_generator=_own_generator(3) if c.mark_dim else None,
                     mark_scale=c.mark_init_scale)
        # The sum branch's weights, and those reading its left / right marks, each from a stream of their own:
        # a run with the branch starts from the other weights of the run without it, marks or no marks
        sums = dict(summed=c.gat_sum,
                    sum_generators=(_own_generator(5), _own_generator(6)) if c.gat_sum else (None, None))
        if c.gat_style == "split":
            self.square_gats = nn.ModuleList(_GATBlock(c.gat_dim, c.gat_heads, c.edge_dim, c.gat_dropout,
                                                       add_self_loops=False, **marks, **sums)
                                             for _ in range(c.gat_layers))
        else:
            self.square_gats = nn.ModuleList(_ConcatGATBlock(widths[i], widths[i + 1], c.gat_heads, c.edge_dim,
                                                             c.gat_dropout, residual=c.gat_residual,
                                                             mlp_layers=c.gat_mlp_layers, **marks, **sums)
                                             for i in range(c.gat_layers))

        self.unpool_layers = nn.ModuleList()
        self.unpool_gats = nn.ModuleList()
        self.unpool_in = self.slot_proj = self.slot_norm = None
        if c.uses_unpool:
            # With the slots (readout "concat") the unpooling works at a width of its own; otherwise at the
            # square stage's first width, as its nodes then go through the square tokens' projection
            width = c.unpool_width if c.unpool_slots else c.gat_dim
            if c.unpool_slots and c.unpool_dim > 0:
                self.unpool_in = nn.Linear(widths[-1], width)
            edge_in = c.edge_dim
            for _ in range(c.unpool_layers):
                self.unpool_layers.append(unpool.GuoUnpool(
                    dx=width, dw=edge_in, dy=width, du=c.unpool_edge_dim,
                    kv=c.unpool_hidden, kia=c.unpool_hidden, kie=c.unpool_hidden, kw=c.unpool_hidden))
                self.unpool_gats.append(_GATBlock(width, c.gat_heads, c.unpool_edge_dim, c.gat_dropout))
                edge_in = c.unpool_edge_dim
            if c.unpool_slots:
                self.slot_proj = nn.Linear(width, c.unpool_slot_dim)
                self.slot_norm = nn.LayerNorm(c.unpool_slot_dim)
        self.registers = nn.Parameter(torch.randn(c.num_registers, c.d_model) * 0.02) \
            if c.token_variant == "registers" else None

        self.token_proj = nn.Linear(widths[-1], c.d_model)
        # Token types (square / extra), not positions: tokens stay an unordered set
        self.token_type = nn.Parameter(torch.randn(2, c.d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(c.d_model, c.transformer_heads, c.transformer_ff_mult * c.d_model,
                                           dropout=c.transformer_dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        if c.transformer_layers == 0:
            self.transformer = _NoTransformer()
        elif c.token_mixer == "attention":
            self.transformer = nn.TransformerEncoder(layer, c.transformer_layers, enable_nested_tensor=False)
        else:
            self.transformer = _MLPBlocks(c, 64 + (c.num_registers if c.token_variant == "registers" else 0))
        self.final_norm = nn.LayerNorm(c.d_model)

        if c.readout == "attention":
            self.queries = nn.Parameter(torch.randn(c.readout_queries, c.d_model) * 0.02)
            self.readout_attn = nn.MultiheadAttention(c.d_model, c.transformer_heads, batch_first=True)
            self.readout_norm = nn.LayerNorm(c.d_model)
        if c.readout == "concat":
            # The slots' weights come from a stream of their own, and the global stream advances as it does
            # for a mean readout with one linear layer: everything built after the readout (the predictors,
            # the heads) then starts exactly as in that model
            nn.Linear(c.d_model, c.z_dim)
            # With unpooling, every square also has 2 ** unpool_layers slots for the nodes that descend from it
            slots = 64 * 2 ** c.unpool_layers * c.unpool_slot_dim if c.unpool_slots else 0
            sizes = [64 * c.d_model + slots] + [c.readout_hidden] * (c.readout_layers if c.readout_hidden else 0) + [c.z_dim]
            self.readout_proj = _mlp_from(_own_generator(7), sizes)
        else:
            pooled = {"attention": c.readout_queries, "mean": 1, "mean_max": 2}[c.readout] * c.d_model
            self.readout_proj = nn.Linear(pooled, c.z_dim) if c.readout_hidden == 0 else \
                _mlp([pooled] + [c.readout_hidden] * c.readout_layers + [c.z_dim])

    def forward(
        self,
        graphs: ld.GraphBatch,
        mask: Optional[torch.Tensor] = None,
        rng: Optional[torch.Generator] = None,
        actions_to_replay: Optional[List[unpool.UnpoolActions]] = None,
    ) -> EncoderOutput:
        """
        graphs: B chess graphs of 64 nodes each (labyrinth_data.GraphBatch).
        mask: [B*64] bool, True on hidden squares; they get the mask token instead of their features.
        rng: generator for the unpooling decisions. actions_to_replay: rebuild recorded decisions.
        """
        c = self.config
        B = graphs.num_graphs
        square_edges, square_attr = graphs.edge_index, graphs.edge_attr     # one multi-hot edge per square pair
        if c.orientation_anchor:
            square_attr = with_orientation_anchor(square_edges, square_attr)
        h = self.input_proj(graphs.x)
        if mask is not None:
            h = torch.where(mask.unsqueeze(-1), self.mask_token.expand_as(h), h)
        if self.a1_flag is not None:
            # After the mask: the flag says nothing about the position, so a hidden a1 keeps it
            a1 = torch.arange(h.size(0), device=h.device) % 64 == 0
            h = h + a1.unsqueeze(-1).to(h.dtype) * self.a1_flag
        if self.file_marks is not None:
            # Also after the mask: a hidden square still knows where it is. Node = b * 64 + rank * 8 + file,
            # and turning the board for the side to move flips the ranks only, so a file keeps its mark
            h = h + self.file_marks[torch.arange(h.size(0), device=h.device) % 8]
        # The left / right marks are for the square GAT layers only: the unpooling layers merge an edge's two
        # directions, which the marks tell apart
        gat_attr = with_orientation_edges(square_edges, square_attr) if c.orientation_edges else square_attr
        for block in self.square_gats:
            h = block(h, square_edges, gat_attr)
        square_tokens = self.token_proj(h).view(B, 64, c.d_model) + self.token_type[0]

        log_prob = h.new_zeros(B)
        entropy = h.new_zeros(B)
        num_decisions = torch.zeros(B, dtype=torch.long, device=h.device)
        actions: List[unpool.UnpoolActions] = []
        slots = unpooled_nodes = None
        if c.token_variant == "unpool":
            x, edge_index, edge_attr, batch = h, square_edges, square_attr, graphs.batch
            if self.unpool_in is not None:
                x = self.unpool_in(x)
            # (slots) the square each node descends from, and its place among that square's descendants
            square = torch.arange(h.size(0), device=h.device) % 64
            place = torch.zeros_like(square)
            for k, (layer, block) in enumerate(zip(self.unpool_layers, self.unpool_gats)):
                replay = actions_to_replay[k] if actions_to_replay is not None else None
                out = layer(x, edge_index, edge_attr, actions_to_replay=replay, rng=rng, batch=batch, num_graphs=B)
                if c.unpool_slots:
                    square, place = descendant_slots(out.parent_map, square, place, out.y.size(0))
                x, edge_index, edge_attr, batch = out.y, out.edge_index, out.edge_attr, out.batch
                log_prob = log_prob + out.log_prob
                entropy = entropy + out.entropy
                actions.append(out.actions)
                num_decisions = num_decisions + out.actions.counts.sum(0)
                x = block(x, edge_index, edge_attr)
            if c.unpool_slots:
                # Every square has 2 ** unpool_layers slots, one per way its node could have been split; a slot
                # no node fell into stays at zero (a filled one is layer-normalized, so never zero)
                slots = h.new_zeros(B, 64, 2 ** c.unpool_layers, c.unpool_slot_dim).index_put(
                    (batch, square, place), self.slot_norm(self.slot_proj(x)).to(h.dtype))
                unpooled_nodes = torch.bincount(batch, minlength=B)
                extra = h.new_zeros(B, 0, c.d_model)
                extra_pad = torch.zeros(B, 0, dtype=torch.bool, device=h.device)
            else:
                extra, extra_pad = self._pad_by_graph(self.token_proj(x) + self.token_type[1], batch, B)
        elif c.token_variant == "registers":
            extra = (self.registers + self.token_type[1]).unsqueeze(0).expand(B, -1, -1)
            extra_pad = torch.zeros(B, c.num_registers, dtype=torch.bool, device=h.device)
        else:
            extra = h.new_zeros(B, 0, c.d_model)
            extra_pad = torch.zeros(B, 0, dtype=torch.bool, device=h.device)

        tokens = torch.cat([square_tokens, extra], dim=1)                          # [B, T, d]
        pad = torch.cat([torch.zeros(B, 64, dtype=torch.bool, device=h.device), extra_pad], dim=1)
        tokens = self.final_norm(self.transformer(tokens, src_key_padding_mask=pad))

        if c.readout == "attention":
            queries = self.queries.unsqueeze(0).expand(B, -1, -1)
            read, _ = self.readout_attn(queries, tokens, tokens, key_padding_mask=pad, need_weights=False)
            z = self.readout_proj(self.readout_norm(read).reshape(B, -1))
        elif c.readout == "concat":
            flat = tokens[:, :64].reshape(B, -1)
            z = self.readout_proj(flat if slots is None else torch.cat([flat, slots.reshape(B, -1)], dim=1))
        else:
            keep = (~pad).unsqueeze(-1).to(tokens.dtype)
            pooled = (tokens * keep).sum(1) / keep.sum(1)
            if c.readout == "mean_max":
                # a mean dilutes what one square holds (a king in check); the maximum keeps it
                pooled = torch.cat([pooled, tokens.masked_fill(pad.unsqueeze(-1), float("-inf")).max(1).values], -1)
            z = self.readout_proj(pooled)
        num_tokens = (~pad).sum(1) if unpooled_nodes is None else 64 + unpooled_nodes
        return EncoderOutput(z, tokens[:, :64], log_prob, entropy, num_tokens, num_decisions, actions)

    @staticmethod
    def _pad_by_graph(x: torch.Tensor, batch: torch.Tensor, B: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Nodes grouped by graph -> ([B, max_nodes, d] zero-padded, [B, max_nodes] True where padding)."""
        counts = torch.bincount(batch, minlength=B)
        width = int(counts.max()) if counts.numel() else 0
        slot = torch.arange(x.size(0), device=x.device) - (torch.cumsum(counts, 0) - counts)[batch]
        padded = x.new_zeros(B, width, x.size(1)).index_put((batch, slot), x)
        pad = torch.arange(width, device=x.device).unsqueeze(0) >= counts.unsqueeze(1)
        return padded, pad


# ##### ##### ##### ##### #####
#       Predictors


class MaskPredictor(nn.Module):
    """
    Predicts the target encoder's square tokens on the hidden squares from the context encoder's
    square tokens, with a GAT on the chess graph (the masked view's graph, so the hidden squares'
    castling edges stay hidden). Hidden squares are told apart by a learned flag, not by an ID:
    where a square is comes only from the graph, as everywhere else in the model.
    """

    def __init__(self, config: JEPAConfig):
        super().__init__()
        self.config = c = config
        self.inp = nn.Linear(c.d_model, c.pred_dim)
        self.target_flag = nn.Parameter(torch.randn(c.pred_dim) * 0.02)
        marks = _own_generator(4) if c.mark_dim else None
        self.gats = nn.ModuleList(_GATBlock(c.pred_dim, c.pred_heads, c.edge_dim, 0.0, add_self_loops=False,
                                            marks=c.mark_dim, mark_generator=marks)
                                  for _ in range(c.pred_gat_layers))
        # Optional attention across the whole board, after the local GAT steps (the squares stay an unordered set)
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(c.pred_dim, c.pred_heads, 4 * c.pred_dim, dropout=0.0, activation="gelu",
                                       batch_first=True, norm_first=True),
            c.pred_transformer_layers, enable_nested_tensor=False) if c.pred_transformer_layers > 0 else None
        self.out = nn.Sequential(nn.LayerNorm(c.pred_dim), nn.Linear(c.pred_dim, c.d_model))

    def forward(self, squares: torch.Tensor, graphs: ld.GraphBatch, mask: torch.Tensor) -> torch.Tensor:
        """squares [B, 64, d_model], mask [B*64] -> predictions [B*64, d_model] (meaningful on masked squares)."""
        h = self.inp(squares.reshape(-1, squares.size(-1)))
        h = h + mask.unsqueeze(-1).to(h.dtype) * self.target_flag
        edge_index, edge_attr = graphs.edge_index, graphs.edge_attr
        if self.config.orientation_anchor:
            edge_attr = with_orientation_anchor(edge_index, edge_attr)
        if self.config.orientation_edges:
            edge_attr = with_orientation_edges(edge_index, edge_attr)
        for block in self.gats:
            h = block(h, edge_index, edge_attr)
        if self.transformer is not None:
            h = self.transformer(h.view(squares.size(0), 64, -1)).reshape(-1, h.size(-1))
        return self.out(h)


class NextPredictor(nn.Module):
    """
    Predicts the target encoder's z of the position a move leads to, from z (encoded, or predicted by
    the previous rollout step) and the move. The move's squares are described in the starting position's
    terms (move_encoding: its square tokens, or the squares' names), and a learned embedding of the step
    number tells the predictor which side is moving and how far the board has drifted from that position.
    With move_frame "mover" the names are in the moving side's frame instead: ranks flipped on even steps.
    """

    def __init__(self, config: JEPAConfig):
        super().__init__()
        self.config = c = config
        self.promotion = nn.Embedding(7, c.move_dim)          # 0 = none, else the python-chess piece type
        self.piece = nn.Embedding(7, c.move_dim) if c.move_piece else None
        self.step = nn.Embedding(c.rollout_max_steps + 1, c.move_dim)
        # Square names, each as wide as a square token: from and to squares, or from file, from rank, to file, to rank
        if c.move_encoding == "squares":
            self.names = nn.ModuleList(nn.Embedding(64, c.d_model) for _ in range(2))
        elif c.move_encoding == "rank_file":
            self.names = nn.ModuleList(nn.Embedding(8, c.d_model // 2) for _ in range(4))
        self.move = _mlp([2 * c.d_model + 3, c.move_dim, c.move_dim])
        self.body = _mlp([c.z_dim + c.move_dim] + [c.next_hidden] * c.next_layers + [c.z_dim])

    def describe_squares(self, squares: torch.Tensor, move_from: torch.Tensor,
                         move_to: torch.Tensor, step: int = 1) -> Tuple[torch.Tensor, torch.Tensor]:
        """squares [B*64, d_model] (the starting positions' tokens), move_from / move_to [B_k] node indices
        (b*64 + square, in the starting position's frame), step: which rollout step the move is
        -> the from and to squares as the predictor reads them, [B_k, d_model] each."""
        encoding = self.config.move_encoding
        if encoding == "tokens":
            return squares[move_from], squares[move_to]
        a, b = move_from % 64, move_to % 64
        if self.config.move_frame == "mover" and step % 2 == 0:     # the other side's move: its ranks run the other way
            a, b = a ^ 56, b ^ 56
        if encoding == "squares":
            return self.names[0](a), self.names[1](b)
        return (torch.cat([self.names[0](a % 8), self.names[1](a // 8)], dim=-1),
                torch.cat([self.names[2](b % 8), self.names[3](b // 8)], dim=-1))

    def forward(self, z: torch.Tensor, from_square: torch.Tensor, to_square: torch.Tensor,
                promotion: torch.Tensor, flags: torch.Tensor, piece: Optional[torch.Tensor] = None,
                step: int = 1) -> torch.Tensor:
        move = self.move(torch.cat([from_square, to_square, flags], dim=-1)) + self.promotion(promotion)
        if self.piece is not None:
            move = move + self.piece(piece)
        move = move + self.step.weight[step]
        if self.config.predictor_input_norm:
            z = F.layer_norm(z, z.shape[-1:])
        change = self.body(torch.cat([z, move], dim=-1))
        return z + change if self.config.next_residual else change      # residual: predict the change


class FullPredictor(nn.Module):
    """
    Predicts the target encoder's z of the whole board from the online encoder's z of the masked board:
    the position-level counterpart of the masked-square predictor. Without it, z of a masked board is
    graded by nothing but the anti-collapse term, so the readout is free to make it depend on which
    squares happen to be hidden.
    """

    def __init__(self, config: JEPAConfig):
        super().__init__()
        c = config
        self.normalize = c.predictor_input_norm
        self.body = _mlp([c.z_dim] + [c.zpred_hidden] * (c.zpred_layers - 1) + [c.z_dim])

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        if self.normalize:
            z = F.layer_norm(z, z.shape[-1:])
        return z + self.body(z)                                # residual: predict what the mask hid


class MovePredictor(nn.Module):
    """
    Inverse dynamics: from the online encoder's z of a position and the target encoder's z of the
    position after a move, which squares the move went from and to (two 64-way classifications, in the
    starting position's frame; the rook's square for castling). The answer names squares, so a lopsided
    position and its mirror image need different z.
    """

    def __init__(self, config: JEPAConfig):
        super().__init__()
        c = config
        self.normalize = c.predictor_input_norm
        self.body = _mlp([2 * c.z_dim, c.inverse_hidden, 128])

    def forward(self, z: torch.Tensor, z_next: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """-> logits over the from square and over the to square, [B, 64] each."""
        if self.normalize:
            z = F.layer_norm(z, z.shape[-1:])
        logits = self.body(torch.cat([z, F.layer_norm(z_next, z_next.shape[-1:])], dim=-1))
        return logits[:, :64], logits[:, 64:]


class CountDecoder(nn.Module):
    """
    Reads from z how many pawns, knights, bishops, rooks, queens and kings each side has (piece_counts
    gives the answers). Unlike the predictors above, it is graded against the board, so the encoder
    cannot make its job easier by keeping less.
    """

    def __init__(self, config: JEPAConfig):
        super().__init__()
        c = config
        self.body = _mlp([c.z_dim, c.count_hidden, 12])

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.body(z)


def piece_counts(graphs: ld.GraphBatch) -> torch.Tensor:
    """[B, 12]: the side to move's pawns, knights, bishops, rooks, queens and kings, then the other side's."""
    x = graphs.x.view(graphs.num_graphs, 64, -1)
    hostile, pieces = x[..., :1], x[..., 1:7]
    return torch.cat([(pieces * (1 - hostile)).sum(1), (pieces * hostile).sum(1)], dim=-1)


SQUARE_CLASSES = 14


class BoardDecoder(nn.Module):
    """
    Reads from z what stands on each of the 64 squares (square_classes gives the answers): an MLP from z to
    64 x SQUARE_CLASSES logits, in the graph's square order (a1 first, the side to move at the bottom). Like
    the count decoder it is graded against the board; unlike it, it has to place the pieces.
    """

    def __init__(self, config: JEPAConfig):
        super().__init__()
        c = config
        self.body = _mlp([c.z_dim, c.decode_hidden, 64 * SQUARE_CLASSES])
        # When it judges predicted z it reads every z layer-normalized: the form the predictors are trained to
        # produce (their targets are layer-normalized)
        self.normalize = c.decodes_predictions

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """-> [B, 64, SQUARE_CLASSES] logits."""
        if self.normalize:
            z = F.layer_norm(z, z.shape[-1:])
        return self.body(z).view(z.size(0), 64, SQUARE_CLASSES)


def square_classes(graphs: ld.GraphBatch) -> torch.Tensor:
    """
    [B, 64] what stands on each square, as the node features say it: 0 nothing; 1-6 the side to move's pawn,
    knight, bishop, rook, queen, king; 7-12 the other side's; 13 the en passant square (which is empty).
    Castling rights are not among the node features (they sit on self-loops) and are not decoded.
    """
    x = graphs.x.view(graphs.num_graphs, 64, -1)
    pieces = x[..., 1:7]
    occupied = pieces.sum(-1) > 0
    classes = torch.where(occupied, 1 + pieces.argmax(-1) + 6 * (x[..., 0] > 0).long(), 0)
    return torch.where(~occupied & (x[..., 7] > 0), SQUARE_CLASSES - 1, classes)


def decode_scores(logits: torch.Tensor, classes: torch.Tensor,
                  with_scores: bool = True) -> Tuple[torch.Tensor, Dict[str, float]]:
    """The decoder's cross-entropy against square_classes, and the shares of all squares, of the occupied
    squares and of whole boards it gets right (with_scores False: the loss alone, and no scores)."""
    loss = F.cross_entropy(logits.reshape(-1, SQUARE_CLASSES), classes.reshape(-1))
    if not with_scores:
        return loss, {}
    with torch.no_grad():
        right = logits.argmax(-1) == classes
        occupied = (classes > 0) & (classes < SQUARE_CLASSES - 1)
        scores = {"squares": float(right.float().mean()),
                  "pieces": float((right & occupied).sum() / occupied.sum().clamp_min(1)),
                  "exact": float(right.all(-1).float().mean())}
    return loss, scores


@torch.no_grad()
def decode_row_losses(logits: torch.Tensor, classes: torch.Tensor) -> torch.Tensor:
    """[R] each position's own share of decode_scores' loss (their mean is that loss)."""
    per = F.cross_entropy(logits.reshape(-1, SQUARE_CLASSES), classes.reshape(-1), reduction="none")
    return per.view(classes.size(0), -1).mean(1)


def move_pairs() -> torch.Tensor:
    """
    [1792, 2] every ordered pair of different squares a queen or a knight could travel between on an empty
    board (from, to; square = 8 * rank + file): the pairs the chess graph has an edge for. Every legal move
    is one of them (castling is the king to its rook's square, along the rank).
    """
    pairs = []
    for a in range(64):
        for b in range(64):
            files, ranks = abs(a % 8 - b % 8), abs(a // 8 - b // 8)
            if a != b and (files == 0 or ranks == 0 or files == ranks or {files, ranks} == {1, 2}):
                pairs.append((a, b))
    return torch.tensor(pairs, dtype=torch.long)


class ZLegalHead(nn.Module):
    """
    Is a move legal? From z of a position (layer-normalized) and the move, named by the files and ranks of
    its from and to squares in the position's frame (the side to move at the bottom). An MLP turns z into
    a vector, another turns the move's name into a vector, and their dot product (plus a bias the move's
    MLP gives) is the logit, so one pass answers for every one of move_pairs()'s moves. Nothing but z says
    what the position is. Graded against the rules (the batch's legal moves).
    """

    NAME_DIM = 32

    def __init__(self, config: JEPAConfig):
        super().__init__()
        c = config
        self.names = nn.ModuleList(nn.Embedding(8, self.NAME_DIM) for _ in range(4))   # from file, from rank, to file, to rank
        self.position = _mlp([c.z_dim, c.zlegal_hidden, c.zlegal_dim])
        self.move = _mlp([4 * self.NAME_DIM, c.zlegal_hidden, c.zlegal_dim + 1])
        pairs = move_pairs()
        a, b = pairs[:, 0], pairs[:, 1]
        pair_of = torch.full((4096,), -1, dtype=torch.long)
        pair_of[a * 64 + b] = torch.arange(pairs.size(0))
        self.register_buffer("parts", torch.stack([a % 8, a // 8, b % 8, b // 8]), persistent=False)
        self.register_buffer("pair_of", pair_of, persistent=False)      # from * 64 + to -> its row, or -1

    @property
    def num_pairs(self) -> int:
        return self.parts.size(1)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z [R, z_dim] -> [R, num_pairs] logits, one per move of move_pairs()."""
        move = self.move(torch.cat([names(part) for names, part in zip(self.names, self.parts)], dim=-1))
        position = self.position(F.layer_norm(z, z.shape[-1:]))
        return position @ move[:, :-1].t() * position.size(-1) ** -0.5 + move[:, -1]

    def labels(self, legal: torch.Tensor, rows: int) -> torch.Tensor:
        """legal: moves as row * 4096 + from * 64 + to (JEPABatch.legal, RolloutStep.legal) -> [rows, num_pairs] bool."""
        pair = self.pair_of[legal % 4096]
        if bool((pair < 0).any()):
            raise ValueError("a legal move that is not among move_pairs()")
        labels = torch.zeros(rows * self.num_pairs, dtype=torch.bool, device=legal.device)
        labels[torch.div(legal, 4096, rounding_mode="floor") * self.num_pairs + pair] = True
        return labels.view(rows, self.num_pairs)


def legal_scores(logits: torch.Tensor, labels: torch.Tensor,
                 with_scores: bool = True) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    Binary cross-entropy with the legal moves and the illegal ones weighing the same (some 30 of the 1,792
    pairs are legal in a position), and the shares of legal moves found and of illegal ones rejected
    (with_scores False: the loss alone).
    """
    per = F.binary_cross_entropy_with_logits(logits, labels.to(logits.dtype), reduction="none")
    n_legal, n_illegal = labels.sum().clamp_min(1), (~labels).sum().clamp_min(1)
    loss = 0.5 * (per[labels].sum() / n_legal + per[~labels].sum() / n_illegal)
    if not with_scores:
        return loss, {}
    with torch.no_grad():
        said = logits > 0
        scores = {"found": float((said & labels).sum() / n_legal), "rejected": float((~said & ~labels).sum() / n_illegal)}
    return loss, scores


def held_fixed(head: nn.Module, *inputs: torch.Tensor) -> torch.Tensor:
    """head(*inputs) with the head's weights held fixed: the gradient reaches the inputs, not the head."""
    return torch.func.functional_call(head, {name: p.detach() for name, p in head.named_parameters()}, inputs)


class ZThreatHead(nn.Module):
    """
    Legal threats, from z alone (layer-normalized): for each of 0 to zthreat_plies plies of play, each of the 64
    squares a piece may stand on and each of the 64 squares it may threaten, a logit (can the piece now on the
    first square legally move to the second after that many plies, were it its side's turn?) and, with
    zthreat_mode "count", log(1 + the number of sequences after which it can). Squares are in the position's
    frame, the side to move at the bottom; rows of empty squares mean nothing and are never graded.

    zthreat_head says what stands between z and the answers (the module docstring says why it matters):
      "linear"     one linear map from z to all of them
      "bilinear"   two linear maps make a vector per piece square and a vector per target square
                   (zthreat_dim each); an answer is the piece's vector, through a matrix of its ply and
                   output, times the target's vector: products of pairs of z's coordinates, nothing more
      "piece_mlp"  a hidden layer (zthreat_hidden wide, layer norm, GELU) for every piece square, then a
                   linear map of its own to that piece's answers
    """

    def __init__(self, config: JEPAConfig):
        super().__init__()
        c = config
        self.kind = c.zthreat_head
        self.layers = c.zthreat_plies + 1
        self.outputs = 2 if c.zthreat_mode == "count" else 1        # the yes/no logit, then the log count
        groups = self.layers * self.outputs
        if self.kind == "linear":
            self.readout = nn.Linear(c.z_dim, groups * 4096)
        elif self.kind == "bilinear":
            d = c.zthreat_dim
            self.piece = nn.Linear(c.z_dim, 64 * d)
            self.square = nn.Linear(c.z_dim, 64 * d)
            self.mix = nn.Parameter(torch.eye(d).repeat(groups, 1, 1) * d ** -0.5)
            self.bias = nn.Parameter(torch.zeros(groups))
        elif self.kind == "piece_mlp":
            h = c.zthreat_hidden
            self.hidden = nn.Linear(c.z_dim, 64 * h)
            self.norm = nn.LayerNorm(h)
            self.out_weight = nn.Parameter(torch.empty(64, h, groups * 64).uniform_(-h ** -0.5, h ** -0.5))
            self.out_bias = nn.Parameter(torch.zeros(64, groups * 64))
        else:
            raise ValueError(f"zthreat_head must be one of {THREAT_HEADS}, not {self.kind!r}")

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """z [R, z_dim] -> (logits, log counts or None), each [R, layers, 64, 64]: [row, ply, piece square, target square]."""
        R = z.size(0)
        z = F.layer_norm(z, z.shape[-1:])
        if self.kind == "linear":
            out = self.readout(z).view(R, self.layers, self.outputs, 64, 64)
        elif self.kind == "bilinear":
            piece = self.piece(z).view(R, 64, -1)
            square = self.square(z).view(R, 64, -1)
            mixed = torch.einsum("rpi,gij->rgpj", piece, self.mix)                      # [R, groups, 64, d]
            out = mixed @ square.transpose(1, 2).unsqueeze(1) + self.bias.view(1, -1, 1, 1)
            out = out.view(R, self.layers, self.outputs, 64, 64)
        else:
            hidden = F.gelu(self.norm(self.hidden(z).view(R, 64, -1)))
            out = torch.einsum("rph,pho->rpo", hidden, self.out_weight) + self.out_bias  # [R, 64, groups * 64]
            out = out.view(R, 64, self.layers, self.outputs, 64).permute(0, 2, 3, 1, 4)
        return out[:, :, 0], (out[:, :, 1] if self.outputs == 2 else None)

    def targets(self, threats: ld.ThreatBatch, graphs: ld.GraphBatch) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        What the head is graded against for the positions of `graphs` (whole boards, never a masked view):
        (log(1 + count) [R, layers, 64, 64], 0 where there is no threat; graded [R, 64], True on the squares
        whose row counts: a piece stands there and the position has a label).
        """
        if threats.layers < self.layers:
            raise ValueError(f"the head answers for {self.layers - 1} plies but the labels reach {threats.layers - 1}")
        pieces = graphs.x.view(graphs.num_graphs, 64, -1)[..., 1:7].sum(-1) > 0
        return threats.dense()[:, :self.layers], pieces & (threats.origin != ld.THREATS_NONE)[:, None]


THREAT_CLOSE = math.log(1.1)        # a count is "close" when 1 + count is within 10% of the truth


def threat_scores(outputs: Tuple[torch.Tensor, Optional[torch.Tensor]], target: torch.Tensor, graded: torch.Tensor,
                  weights: Optional[Sequence[float]] = None, count_weight: float = 1.0,
                  with_scores: bool = True) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    The legal-threat head's loss against ZThreatHead.targets' (target, graded), and its scores. weights: one per
    ply's layer (threat_schedule's); a layer at 0 is not graded. Per layer:
      * the yes/no logits: binary cross-entropy with threats and non-threats weighing the same;
      * the log counts (count mode, from 1 ply on; after 0 plies every count is 1): smooth L1 where there is a
        threat, times count_weight.
    The loss is the layers' weighted mean. Scores, each as the same mean and per ply ("_k"):
      "found"     threats said yes to; "rejected": non-threats said no to. (Some nine cells in ten are
                  non-threats, so a few in a hundred of them wrong outnumber the threats missed.)
      "new"       found, among the threats that were not there a ply earlier: what play brings about, as
                  against what merely stays
      "wrong"     cells answered wrongly, per position and ply (of the 64 answers of each of its pieces)
      "exact"     positions with every cell right
      "close"     counts within 10% of the truth; "count_error": the mean error of the log count (a factor of
                  e ** count_error)
    and "labelled", the share of the positions that have a label. with_scores False: the loss alone, and no
    scores (they take most of this function's time, and a training step that is not logged has no use for them).
    """
    logits, counts = outputs
    weights = list(weights) if weights is not None else [1.0] * logits.size(1)
    cells = graded[:, :, None]
    loss, scale = logits.new_zeros(()), 0.0
    scores: Dict[str, float] = {}
    means: Dict[str, List[Tuple[float, float]]] = {key: [] for key in ("found", "rejected", "new", "wrong", "exact",
                                                                       "close", "count_error")}
    rows = graded.any(1)
    n_rows = rows.sum().clamp_min(1)
    for k, w in enumerate(weights[:logits.size(1)]):
        if w <= 0:
            continue
        yes = target[:, k] > 0
        pos, neg = yes & cells, ~yes & cells
        n_pos, n_neg = pos.sum().clamp_min(1), neg.sum().clamp_min(1)
        per = F.binary_cross_entropy_with_logits(logits[:, k], yes.to(logits.dtype), reduction="none")
        layer = 0.5 * ((per * pos).sum() / n_pos + (per * neg).sum() / n_neg)
        results: Dict[str, float] = {}
        if with_scores:
            with torch.no_grad():
                said = logits[:, k] > 0
                mistakes = ((said != yes) & cells).sum((1, 2))
                results = {"found": float((said & pos).sum() / n_pos), "rejected": float((~said & neg).sum() / n_neg),
                           "wrong": float(mistakes.sum() / n_rows), "exact": float(((mistakes == 0) & rows).sum() / n_rows)}
                if k > 0:
                    new = pos & ~(target[:, k - 1] > 0)
                    results["new"] = float((said & new).sum() / new.sum().clamp_min(1))
        if counts is not None and k > 0:
            layer = layer + count_weight * (F.smooth_l1_loss(counts[:, k], target[:, k], reduction="none") * pos).sum() / n_pos
            if with_scores:
                with torch.no_grad():
                    off = (counts[:, k] - target[:, k]).abs()
                    results["close"] = float(((off < THREAT_CLOSE) & pos).sum() / n_pos)
                    results["count_error"] = float((off * pos).sum() / n_pos)
        loss, scale = loss + w * layer, scale + w
        for key, value in results.items():
            scores[f"{key}_{k}"] = value
            means[key].append((w, value))
    for key, parts in means.items():
        if parts:
            scores[key] = sum(w * v for w, v in parts) / sum(w for w, _ in parts)
    if with_scores:
        scores["labelled"] = float(rows.float().mean())
    return loss / max(scale, 1e-12), scores


@torch.no_grad()
def threat_row_losses(outputs: Tuple[torch.Tensor, Optional[torch.Tensor]], target: torch.Tensor, graded: torch.Tensor,
                      weights: Optional[Sequence[float]] = None, count_weight: float = 1.0) -> torch.Tensor:
    """
    [R] each position's own share of threat_scores' loss (their mean is that loss; a position without a label
    has 0): the same sums, kept apart by position. For the unpooling decisions' reward.
    """
    logits, counts = outputs
    weights = list(weights) if weights is not None else [1.0] * logits.size(1)
    cells = graded[:, :, None]
    rows, scale = logits.new_zeros(logits.size(0)), 0.0
    for k, w in enumerate(weights[:logits.size(1)]):
        if w <= 0:
            continue
        yes = target[:, k] > 0
        pos, neg = yes & cells, ~yes & cells
        n_pos, n_neg = pos.sum().clamp_min(1), neg.sum().clamp_min(1)
        per = F.binary_cross_entropy_with_logits(logits[:, k], yes.to(logits.dtype), reduction="none")
        layer = 0.5 * ((per * pos).sum((1, 2)) / n_pos + (per * neg).sum((1, 2)) / n_neg)
        if counts is not None and k > 0:
            off = F.smooth_l1_loss(counts[:, k], target[:, k], reduction="none")
            layer = layer + count_weight * (off * pos).sum((1, 2)) / n_pos
        rows, scale = rows + w * layer, scale + w
    return rows * logits.size(0) / max(scale, 1e-12)


def threat_schedule(config: JEPAConfig, positions_seen: int) -> List[float]:
    """
    The loss weight of each ply's layer of the legal-threat head (plies 0 to zthreat_plies) after positions_seen
    training positions. Plies 0 to zthreat_start_plies count from the start; one more joins every
    zthreat_stage_positions positions, its weight rising from 0 to 1 over the first rollout_ramp_fraction of its
    stage; the plies not reached yet are at 0 (not graded). zthreat_stage_positions = 0: all of them from the start.
    """
    c = config
    if c.zthreat_stage_positions <= 0 or c.zthreat_start_plies >= c.zthreat_plies:
        return [1.0] * (c.zthreat_plies + 1)
    deepest = min(c.zthreat_plies, c.zthreat_start_plies + positions_seen // c.zthreat_stage_positions)
    weights = [1.0] * (deepest + 1) + [0.0] * (c.zthreat_plies - deepest)
    if deepest > c.zthreat_start_plies:
        progress = positions_seen / c.zthreat_stage_positions - (deepest - c.zthreat_start_plies)
        weights[deepest] = min(1.0, progress / c.rollout_ramp_fraction)
    return weights


MATERIAL_KINDS = 12      # the side to move's pawns, knights, bishops, rooks, queens and kings, then the other side's


def piece_kinds(graphs: ld.GraphBatch) -> torch.Tensor:
    """[B, 64, MATERIAL_KINDS] which kind of piece stands on each square, one-hot in piece_counts' order (all 0: none)."""
    x = graphs.x.view(graphs.num_graphs, 64, -1).float()
    hostile, pieces = x[..., :1], x[..., 1:7]
    return torch.cat([pieces * (1 - hostile), pieces * hostile], dim=-1)


def material_counts(threats: ld.ThreatBatch, kinds: torch.Tensor, plies: int, exact: bool = False) -> torch.Tensor:
    """
    The material head's answers for R positions, read off their legal-threat labels: [R, plies, 64, MATERIAL_KINDS]
    (float, whole numbers). [r, k - 1, s, c]: how many pieces of kind c could legally move to square s within k
    plies, that is after at most k - 1 plies of play (exact: after exactly k - 1). kinds: piece_kinds of the same
    positions (or the same thing from another source: [R, 64, MATERIAL_KINDS], 1 where a piece of the kind stands).
    A piece is not counted for the square it stands on. A position without a label has 0 everywhere, and is not
    to be graded (threats.origin says which those are).
    """
    if threats.layers < plies:
        raise ValueError(f"the material head answers for {plies} plies, which takes labels {plies - 1} plies deep; "
                         f"these reach {threats.layers - 1}")
    can = threats.dense()[:, :plies] > 0                         # [R, k - 1, piece square, target square]
    if not exact:
        can = can.cumsum(1) > 0                                  # ... after at most k - 1 plies
    can = can & ~torch.eye(64, dtype=torch.bool, device=can.device)
    return torch.einsum("rkps,rpc->rksc", can.to(kinds.dtype), kinds)


class ZMaterialHead(nn.Module):
    """
    What could come to a square? From z of a position (layer-normalized), a square named by its file and rank in
    the position's frame (the side to move at the bottom) and a number of plies k: how many of the side to move's
    pawns, knights, bishops, rooks, queens and kings, then of the other side's (MATERIAL_KINDS numbers, in
    piece_counts' order), could legally move to the square within k plies (material_counts has the rules; the
    module docstring says more).

    An MLP turns z into one vector per piece kind, another turns the square's name and k into one vector, and
    their dot products (plus a bias per count, which the second MLP gives) are the counts, so one pass answers
    for every square and every k from 1 to zmaterial_plies. Nothing but z says what the position is.
    """

    NAME_DIM = 32

    def __init__(self, config: JEPAConfig):
        super().__init__()
        c = config
        self.plies, self.exact = c.zmaterial_plies, c.zmaterial_exact
        self.names = nn.ModuleList([nn.Embedding(8, self.NAME_DIM), nn.Embedding(8, self.NAME_DIM),
                                    nn.Embedding(self.plies, self.NAME_DIM)])            # file, rank, k
        self.position = _mlp([c.z_dim, c.zmaterial_hidden, MATERIAL_KINDS * c.zmaterial_dim])
        self.query = _mlp([3 * self.NAME_DIM, c.zmaterial_hidden, c.zmaterial_dim + MATERIAL_KINDS])
        square = torch.arange(64).repeat(self.plies)                    # query (k - 1) * 64 + square
        k = torch.arange(self.plies).repeat_interleave(64)
        self.register_buffer("parts", torch.stack([square % 8, square // 8, k]), persistent=False)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """z [R, z_dim] -> [R, plies, 64, MATERIAL_KINDS]: [row, k - 1, square, kind], the counts as real numbers."""
        query = self.query(torch.cat([names(part) for names, part in zip(self.names, self.parts)], dim=-1))
        position = self.position(F.layer_norm(z, z.shape[-1:])).view(z.size(0), MATERIAL_KINDS, -1)
        counts = (torch.einsum("rcd,qd->rqc", position, query[:, :-MATERIAL_KINDS]) * position.size(-1) ** -0.5
                  + query[:, -MATERIAL_KINDS:])
        return counts.view(z.size(0), self.plies, 64, MATERIAL_KINDS)

    def targets(self, threats: ld.ThreatBatch, graphs: ld.GraphBatch) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        What the head is graded against for the positions of `graphs` (whole boards, never a masked view):
        (material_counts [R, plies, 64, MATERIAL_KINDS]; graded [R], True for the positions that have a label).
        """
        return (material_counts(threats, piece_kinds(graphs), self.plies, self.exact),
                threats.origin != ld.THREATS_NONE)


def material_scores(predicted: torch.Tensor, counts: torch.Tensor, graded: torch.Tensor,
                    with_scores: bool = True) -> Tuple[torch.Tensor, Dict[str, float]]:
    """
    The material head's loss against ZMaterialHead.targets' (counts, graded): the smooth L1 loss, averaged over
    every count of the positions that have a label (every k weighs the same). Scores, each over all k and for
    each k by itself ("_k", k from 1):
      "error"     how far off a count is on average, in pieces
      "wrong"     the counts whose rounded answer is not the truth, per position (of 64 squares x 12 kinds = 768)
      "squares"   the share of squares with all twelve counts right
    and "labelled", the share of the positions that have a label. with_scores False: the loss alone, and no scores.
    """
    rows = graded.to(predicted.dtype)
    n_rows = rows.sum().clamp_min(1)
    per = F.smooth_l1_loss(predicted, counts, reduction="none").mean((1, 2, 3))          # [R]
    loss = (per * rows).sum() / n_rows
    scores: Dict[str, float] = {}
    if with_scores:
        with torch.no_grad():
            keep = rows[:, None]
            off = (predicted - counts).abs().mean((2, 3))                                # [R, plies]
            right = predicted.round() == counts                                          # [R, plies, 64, kinds]
            wrong = (~right).sum((2, 3)).to(predicted.dtype)
            squares = right.all(-1).to(predicted.dtype).mean(-1)
            for key, value in (("error", off), ("wrong", wrong), ("squares", squares)):
                by_k = (value * keep).sum(0) / n_rows
                scores[key] = float(by_k.mean())
                scores.update({f"{key}_{k}": float(v) for k, v in enumerate(by_k, start=1)})
            scores["labelled"] = float(rows.mean())
    return loss, scores


@torch.no_grad()
def material_row_losses(predicted: torch.Tensor, counts: torch.Tensor, graded: torch.Tensor) -> torch.Tensor:
    """
    [R] each position's own share of material_scores' loss (their mean is that loss; a position without a label
    has 0). For the unpooling decisions' reward.
    """
    rows = graded.to(predicted.dtype)
    per = F.smooth_l1_loss(predicted, counts, reduction="none").mean((1, 2, 3))
    return per * rows * predicted.size(0) / rows.sum().clamp_min(1)


def masked_schedule(config: JEPAConfig, positions_seen: int) -> float:
    """
    What everything that reads the masked board counts after positions_seen training positions, as a factor on
    its weights: 1 without a ramp (masked_ramp_positions = 0); with one, masked_ramp_floor up to masked_ramp_start
    positions, then a straight line to 1 over masked_ramp_positions.
    """
    c = config
    if c.masked_ramp_positions <= 0:
        return 1.0
    progress = min(1.0, max(0.0, (positions_seen - c.masked_ramp_start) / c.masked_ramp_positions))
    return c.masked_ramp_floor + (1.0 - c.masked_ramp_floor) * progress


class LegalMoveHead(nn.Module):
    """
    For an edge of the chess graph: does a legal move go from its first square to its second? It reads
    the square tokens at the two ends and the edge's relation types, so where the squares are comes only
    from the graph, as everywhere else in the model. Graded against the rules (legal_move_edges).
    """

    def __init__(self, config: JEPAConfig):
        super().__init__()
        c = config
        self.body = _mlp([2 * c.d_model + c.num_edge_types, c.legal_hidden, 1])

    def forward(self, squares: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        """squares [B*64, d_model], edge_index [2, E] node indices, edge_attr [E, num_edge_types] -> logits [E]."""
        return self.body(torch.cat([squares[edge_index[0]], squares[edge_index[1]], edge_attr], dim=-1)).squeeze(-1)


def legal_move_edges(batch: ld.JEPABatch) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    For every edge of batch.full, two [E] bool tensors:
      graded   the edge leaves a square holding one of the side to move's pieces, and is not a self-loop.
               Every legal move runs along such an edge: the graph joins all queen-move and knight-move
               pairs of squares, which also covers a castling king's square and its rook's.
      legal    a legal move goes from the edge's first square to its second.
    """
    g = batch.full
    src, dst = g.edge_index
    own = (g.x[:, 1:7].sum(-1) > 0) & (g.x[:, 0] == 0)
    legal = torch.zeros(g.num_graphs * 4096, dtype=torch.bool, device=g.x.device)
    legal[batch.legal] = True
    return own[src] & (src != dst), legal[src * 64 + dst % 64]      # src = b * 64 + from


# ##### ##### ##### ##### #####
#       Anti-collapse regularizers


def sigreg(z: torch.Tensor, generator: Optional[torch.Generator] = None, slices: int = 256, points: int = 17,
           t_max: float = 3.0, unbiased: bool = True) -> torch.Tensor:
    """
    SIGReg, the regularizer of LeJEPA (Balestriero & LeCun, 2025). z [N, D] is projected onto `slices`
    random unit directions; each 1-D projection is compared with a standard normal by the Epps-Pulley
    statistic, N times the integral of |empirical characteristic function - exp(-t^2/2)|^2 under a
    Gaussian window, computed with the trapezoid rule on [0, t_max] (the integrand is even). The mean
    over directions is 0 for an isotropic standard Gaussian and grows with any shared offset, collapsed
    or unused direction, or non-Gaussian shape. New directions every call.

    unbiased=True (the default here) estimates the squared characteristic-function gap without its
    finite-sample bias, which matters most at small batches: the plain form (unbiased=False, as in the
    LeJEPA paper) has an expected extra term that nudges embeddings to narrow. Unbiased, a standard
    Gaussian scores about 0 on average (single values can be slightly negative).
    """
    N, D = z.shape
    dirs = torch.randn(D, slices, device=z.device, dtype=z.dtype, generator=generator)
    dirs = dirs / dirs.norm(dim=0, keepdim=True)
    proj = z @ dirs                                                     # [N, slices]
    t = torch.linspace(0, t_max, points, device=z.device, dtype=z.dtype)
    phi = torch.exp(-0.5 * t ** 2)                                      # characteristic function of N(0, 1)
    dt = t_max / (points - 1)
    weights = torch.full_like(t, 2 * dt)                                # trapezoid on [0, t_max], doubled for [-t_max, t_max]
    weights[0] = weights[-1] = dt
    weights = weights * phi                                             # Gaussian window
    xt = proj.unsqueeze(-1) * t                                         # [N, slices, points]
    cos_mean, sin_mean = torch.cos(xt).mean(0), torch.sin(xt).mean(0)
    if unbiased and N > 1:
        # |phi_hat - phi|^2 = |phi_hat|^2 - 2 phi Re(phi_hat) + phi^2, but E|phi_hat|^2 = |phi_X|^2 + (1 - |phi_X|^2) / N:
        # the plain statistic carries an extra (1 - |phi_X|^2), which does not shrink with N and whose gradient
        # favours narrower distributions. (N |phi_hat|^2 - 1) / (N - 1) estimates |phi_X|^2 without that bias.
        sq = (N * (cos_mean ** 2 + sin_mean ** 2) - 1) / (N - 1)
        err = sq - 2 * phi * cos_mean + phi ** 2
    else:
        err = (cos_mean - phi) ** 2 + sin_mean ** 2
    return (err @ weights).mean() * N


def vicreg_terms(z: torch.Tensor, eps: float = 1e-4) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    VICReg's (Bardes, Ponce & LeCun, 2022) variance and covariance terms for z [N, D]: the mean hinge
    loss keeping every dimension's standard deviation across the batch at 1 or more, and the sum of
    squared off-diagonal covariances divided by D.
    """
    N, D = z.shape
    z = z - z.mean(0)
    std = torch.sqrt(z.var(0) + eps)
    variance = F.relu(1 - std).mean()
    cov = (z.t() @ z) / max(1, N - 1)
    off_diagonal = cov - torch.diag(torch.diag(cov))
    return variance, off_diagonal.pow(2).sum() / D


# ##### ##### ##### ##### #####
#       The JEPA


@dataclass
class JEPALosses:
    total: torch.Tensor
    mask: torch.Tensor          # mean masked-square loss
    next: torch.Tensor          # mean next-position loss
    rl: torch.Tensor            # REINFORCE + baseline + entropy terms (0 without unpooling or with unpool_rl off)
    anticollapse: torch.Tensor  # the SIGReg / VICReg term (0 with anticollapse = "none")
    stats: Dict[str, float]     # diagnostics for logging
    # Each term's weighted share of total, which they add up to: "mask", "next", "zpred", "inverse", "count",
    # "legal", "decode", "decode_fit", "decode_next", "decode_masked", "zlegal", "zlegal_fit", "zlegal_next",
    # "zlegal_masked", "zthreat", "zthreat_fit", "zthreat_next", "zthreat_masked", "zmaterial", "zmaterial_fit",
    # "zmaterial_next", "zmaterial_masked", "anticollapse_<embedding>" (masked, full, squares), "decorrelation", "rl".
    # For measuring what each term alone does to the gradient.
    terms: Dict[str, torch.Tensor] = dataclasses.field(default_factory=dict)


class LabyrinthJEPA(nn.Module):
    """The encoder, its moving-average target, the predictors and optional heads, and the training losses."""

    def __init__(self, config: JEPAConfig):
        super().__init__()
        config.validate()
        self.config = config
        self.encoder = LabyrinthEncoder(config)
        self.target = copy.deepcopy(self.encoder)
        for p in self.target.parameters():
            p.requires_grad_(False)
        self.mask_predictor = MaskPredictor(config)
        self.next_predictor = NextPredictor(config)
        self.full_predictor = FullPredictor(config) \
            if (config.zpred_weight > 0 or config.decode_masked_weight > 0 or config.zlegal_masked_weight > 0
                or config.zthreat_masked_weight > 0 or config.zmaterial_masked_weight > 0) else None
        self.move_predictor = MovePredictor(config) if config.inverse_weight > 0 else None
        # The head the anti-collapse terms act on (none: they act on z itself); never part of the encoder
        self.projector = _mlp([config.z_dim] + [config.projector_hidden] * (config.projector_layers - 1)
                              + [config.projector_dim]) if config.projector_layers > 0 else None
        # Learned baselines for the unpooling rewards: each position's expected loss, from its z
        self.baselines = nn.ModuleDict({k: _mlp([config.z_dim, 256, 1]) for k in ("mask", "next")}) \
            if config.uses_unpool else None
        # The heads graded against the board. Built last, so every weight above starts as it would without them
        self.count_decoder = CountDecoder(config) if config.count_weight > 0 else None
        self.legal_head = LegalMoveHead(config) if config.legal_weight > 0 else None
        self.board_decoder = BoardDecoder(config) \
            if config.decode_weight > 0 or config.decodes_predictions else None              # (after the two above)
        self.zlegal_head = ZLegalHead(config) \
            if config.zlegal_weight > 0 or config.zlegal_judges_predictions else None        # (and after that)
        self.zthreat_head = ZThreatHead(config) if config.uses_threats else None             # (then this one)
        self.zmaterial_head = ZMaterialHead(config) if config.uses_material else None        # (last of all)

    def trainable_parameters(self) -> List[nn.Parameter]:
        return [p for n, p in self.named_parameters() if not n.startswith("target.")]

    def momentum_at(self, step: int, total_steps: int) -> float:
        """Moving-average momentum, raised from ema_start to ema_end on a cosine schedule."""
        c = self.config
        t = min(1.0, step / max(1, total_steps))
        return c.ema_end - (c.ema_end - c.ema_start) * (math.cos(math.pi * t) + 1) / 2

    @torch.no_grad()
    def update_target(self, momentum: float) -> None:
        for p_t, p_c in zip(self.target.parameters(), self.encoder.parameters()):
            p_t.mul_(momentum).add_(p_c.detach(), alpha=1 - momentum)
        for b_t, b_c in zip(self.target.buffers(), self.encoder.buffers()):
            b_t.copy_(b_c)

    def predict_rollout(self, z: torch.Tensor, squares: torch.Tensor, steps: Sequence[ld.RolloutStep]) -> List[torch.Tensor]:
        """
        Latent rollout: z [B, z_dim] and squares [B, 64, d_model] of the starting positions (online
        encoder) -> one prediction per step, [B_k, z_dim], each from the previous step's prediction
        (step 1's rows may include sibling moves: other first moves from the same positions).
        Uses only the starting positions and the moves; the steps' graphs (the intermediate positions)
        are never read here, only encoded as targets elsewhere.
        """
        flat = squares.reshape(-1, squares.size(-1))
        source, predictions = z, []
        for k, step in enumerate(steps, start=1):
            from_square, to_square = self.next_predictor.describe_squares(flat, step.move_from, step.move_to, k)
            pred = self.next_predictor(source[step.parent], from_square, to_square, step.promotion, step.flags,
                                       step.piece, k)
            predictions.append(pred)
            source = pred
        return predictions

    def _distance(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Per-row loss against a layer-normalized target."""
        target = F.layer_norm(target, target.shape[-1:])
        if self.config.loss_type == "mse":
            return F.mse_loss(pred, target, reduction="none").mean(-1)
        return F.smooth_l1_loss(pred, target, reduction="none").mean(-1)

    def losses(self, batch: ld.JEPABatch, rng: Optional[torch.Generator] = None,
               rollout_weights: Optional[Sequence[float]] = None,
               threat_weights: Optional[Sequence[float]] = None, with_scores: bool = True,
               masked_scale: float = 1.0, per_position: bool = False) -> JEPALosses:
        """
        All training losses for one batch (already on the model's device). rollout_weights: the loss
        weight of each rollout step (rollout_schedule gives them); its length is how many moves ahead to
        predict, and the batch must reach at least that far where games allow. Default: one move. Steps
        the batch has no target graphs for (rollout_targets = "log") are predicted but not graded.
        threat_weights: the legal-threat head's weight for each ply (threat_schedule gives them; default:
        every ply at 1). with_scores False leaves the z heads' scores (boards decoded, threats found, ...) out
        of stats: the same losses and gradients without the work of scoring, which a step that is not logged
        has no use for.
        masked_scale: a factor on the weight of every term that reads the masked board (masked_schedule gives it):
        the masked-square loss, the whole-board prediction, the heads judging that prediction, and the masked
        board's share of the regularizer, which the whole board's share makes up for. 1: as the config says.
        per_position: how the rollout's steps are put together, in the next-position loss and in the heads'
        judgement of the predictions. False: each step is the mean of its rows and the steps are averaged by
        their weights, so a step counts the same however many rows it has (one line of play a position: the
        same thing either way). True: every predicted position counts the same (times its step's weight). For
        random trees (rollout_tree), where a deep step may hold two rows and the first one hundreds: by step,
        those two would weigh as much as all the others. The threat head counts the positions that have labels.
        """
        c = self.config
        B = batch.num_graphs
        stats: Dict[str, float] = {}
        weights = list(rollout_weights) if rollout_weights is not None else [1.0]
        steps = batch.rollout[:len(weights)]
        # For the unpooling decisions' reward: what the losses that read a view's z charged it, per position
        rl_on = c.uses_unpool and c.unpool_rl
        charged: Dict[str, List[torch.Tensor]] = {"masked": [], "full": []}

        with torch.no_grad():
            self.target.eval()
            target_full = self.target(batch.full, rng=rng)
            target_steps = [self.target(step.graphs, rng=rng).z if step.graphs is not None else None
                            for step in steps]

        # ---- masked squares ----
        # (With nothing reading the masked board it is left out: no encoder pass, a masked-square loss of 0.)
        if c.uses_masked_view:
            ctx_masked = self.encoder(batch.context, mask=batch.mask, rng=rng)
            pred = self.mask_predictor(ctx_masked.squares, batch.context, batch.mask)
            per_square = self._distance(pred[batch.mask], target_full.squares.reshape(B * 64, -1)[batch.mask])
            owner = batch.full.batch[batch.mask]
            n_masked = torch.bincount(owner, minlength=B).clamp_min(1)
            mask_per_pos = torch.zeros(B, device=per_square.device).index_add(0, owner, per_square) / n_masked
            mask_loss = mask_per_pos.mean()
        else:
            ctx_masked, mask_per_pos, mask_loss = None, None, target_full.z.new_zeros(())

        # ---- next positions: a latent rollout, a loss at every step ----
        predictions: List[torch.Tensor] = []
        if steps:
            ctx_full = self.encoder(batch.full, rng=rng)
            predictions = self.predict_rollout(ctx_full.z, ctx_full.squares, steps)
            loss_sum = mask_loss.new_zeros(B)
            weight_sum = mask_loss.new_zeros(B)
            weighted, total_weight = mask_loss.new_zeros(()), 0.0
            for k, (step, pred, target_z, w) in enumerate(zip(steps, predictions, target_steps, weights), start=1):
                if target_z is None:
                    continue
                per = self._distance(pred, target_z)
                loss_sum = loss_sum.index_add(0, step.index, w * per)
                weight_sum = weight_sum.index_add(0, step.index, torch.full_like(per, w))
                if per_position:                       # every row counts once, a step as many times as it has rows
                    weighted = weighted + w * per.sum()
                    total_weight += w * per.numel()
                else:
                    weighted = weighted + w * per.mean()
                    total_weight += w
                stats[f"loss_next_{k}"] = float(per.detach().mean())
            next_loss = weighted / max(total_weight, 1e-12)
            first = steps[0].index
            next_per_pos = loss_sum[first] / weight_sum[first].clamp_min(1e-12)   # each position's weighted rollout loss
        else:
            ctx_full, next_per_pos, next_loss = None, None, mask_loss.new_zeros(())
        stats["rollout_steps"] = float(len(steps))
        stats["rollout_positions"] = sum(step.index.numel() for step in steps) / max(B, 1)   # predicted, a position

        contributions = {"mask": c.mask_weight * masked_scale * mask_loss, "next": c.next_weight * next_loss}
        total = contributions["mask"] + contributions["next"]

        # ---- the whole board's z from the masked board's z ----
        whole_pred = None
        if self.full_predictor is not None:
            whole_pred = self.full_predictor(ctx_masked.z)
            zpred_rows = self._distance(whole_pred, target_full.z)
            zpred_loss = zpred_rows.mean()
            if rl_on and c.zpred_weight > 0:
                charged["masked"].append(c.zpred_weight * zpred_rows.detach())
            contributions["zpred"] = c.zpred_weight * masked_scale * zpred_loss
            total = total + contributions["zpred"]
            stats["loss_zpred"] = float(zpred_loss.detach())

        # ---- the first move, named from z before and after it ----
        if self.move_predictor is not None and steps and target_steps[0] is not None:
            first = steps[0]
            from_logits, to_logits = self.move_predictor(ctx_full.z[first.index], target_steps[0])
            from_square, to_square = first.move_from % 64, first.move_to % 64
            inverse_loss = (F.cross_entropy(from_logits, from_square) + F.cross_entropy(to_logits, to_square)) / 2
            contributions["inverse"] = c.inverse_weight * inverse_loss
            total = total + contributions["inverse"]
            stats["loss_inverse"] = float(inverse_loss.detach())
            stats["inverse_accuracy"] = float(((from_logits.argmax(-1) == from_square)
                                               & (to_logits.argmax(-1) == to_square)).float().mean())

        # ---- the board's own facts, from the online encoder's reading of the whole board ----
        online_fit = c.zhead_fit == "online" and (c.decodes_predictions or c.zlegal_judges_predictions
                                                  or c.zthreat_judges_predictions or c.zmaterial_judges_predictions)
        if (self.count_decoder is not None or self.legal_head is not None or c.decode_weight > 0 or c.zlegal_weight > 0
                or c.zthreat_weight > 0 or c.zmaterial_weight > 0 or online_fit):
            whole = ctx_full if ctx_full is not None else self.encoder(batch.full, rng=rng)
        if self.count_decoder is not None:
            counts = piece_counts(batch.full)
            predicted = self.count_decoder(whole.z)
            count_loss = F.smooth_l1_loss(predicted, counts)
            contributions["count"] = c.count_weight * count_loss
            total = total + contributions["count"]
            with torch.no_grad():
                stats["loss_count"] = float(count_loss)
                stats["count_error"] = float((predicted - counts).abs().mean())       # pieces, per count
                stats["count_exact"] = float((predicted.round() == counts).all(-1).float().mean())  # all 12 right
        if self.legal_head is not None:
            if batch.legal is None:
                raise ValueError("the legal-move head needs the batch's legal moves (collate_jepa adds them)")
            graded, legal = legal_move_edges(batch)
            logits = self.legal_head(whole.squares.reshape(B * 64, -1), batch.full.edge_index[:, graded],
                                     batch.full.edge_attr[graded])
            labels = legal[graded]
            legal_loss = F.binary_cross_entropy_with_logits(logits, labels.to(logits.dtype))
            contributions["legal"] = c.legal_weight * legal_loss
            total = total + contributions["legal"]
            with torch.no_grad():
                said = logits > 0
                stats["loss_legal"] = float(legal_loss)
                stats["legal_rate"] = float(labels.float().mean())                    # the share of graded edges that are moves
                stats["legal_precision"] = float((said & labels).sum() / said.sum().clamp_min(1))
                stats["legal_recall"] = float((said & labels).sum() / labels.sum().clamp_min(1))
        if c.decode_weight > 0:
            classes = square_classes(batch.full)
            logits = self.board_decoder(whole.z)
            decode_loss = F.cross_entropy(logits.reshape(-1, SQUARE_CLASSES), classes.reshape(-1))
            if rl_on:
                charged["full"].append(c.decode_weight * decode_row_losses(logits, classes))
            contributions["decode"] = c.decode_weight * decode_loss
            total = total + contributions["decode"]
            with torch.no_grad():
                right = logits.argmax(-1) == classes
                occupied = (classes > 0) & (classes < SQUARE_CLASSES - 1)
                stats["loss_decode"] = float(decode_loss)
                stats["decode_squares"] = float(right.float().mean())                  # squares right, of all 64
                stats["decode_pieces"] = float((right & occupied).sum() / occupied.sum().clamp_min(1))   # of the occupied
                stats["decode_exact"] = float(right.all(-1).float().mean())            # whole boards right

        # ---- the heads that read only z, judging predicted z ----
        # The real positions a head learns from: the target encoder's z of the whole board and of the graded
        # rollout positions (no gradient reaches the encoder), or with zhead_fit "online" the online encoder's
        # z of the whole board (gradient on). A prediction is judged with the head held fixed.
        graded = [(k, step, pred, w) for k, (step, pred, target_z, w)
                  in enumerate(zip(steps, predictions, target_steps, weights), start=1) if target_z is not None]
        real_z = whole.z if online_fit else torch.cat([target_full.z] + [target_steps[k - 1] for k, _, _, _ in graded])
        fit_steps = [] if online_fit else graded

        def add(name: str, weight: float, loss: torch.Tensor, scores: Dict[str, float]) -> None:
            nonlocal total
            contributions[name] = weight * loss
            total = total + contributions[name]
            stats[f"loss_{name}"] = float(loss.detach())
            stats.update({f"{name}_{key}": value for key, value in scores.items()})

        def over_steps(judge, among=None, rows=None) -> Tuple[torch.Tensor, Dict[str, float]]:
            """judge(step, prediction) -> (loss, scores), averaged over the graded steps (or those `among`
            them) by the rollout weights. A step's own scores are kept as "<score>_step<k>". With per_position
            a step counts as many times as it has rows (rows(step): how many of them the judge grades, when
            not all)."""
            among = graded if among is None else among
            results = [judge(step, pred) for _, step, pred, _ in among]
            ws = [w for _, _, _, w in among]
            if per_position:
                ws = [w * (rows(step) if rows is not None else pred.size(0)) for w, (_, step, pred, _) in zip(ws, among)]
            scale = max(sum(ws), 1e-12)
            loss = sum(w * r[0] for w, r in zip(ws, results)) / scale
            scores = {key: sum(w * r[1][key] for w, r in zip(ws, results)) / scale for key in results[0][1]}
            for (k, _, _, _), r in zip(among, results):
                scores.update({f"{key}_{k}" if among is graded else f"{key}_step{k}": value for key, value in r[1].items()})
            return loss, scores

        if c.decodes_predictions:
            decoder = self.board_decoder
            real_classes = torch.cat([square_classes(batch.full)] + [square_classes(step.graphs) for _, step, _, _ in fit_steps])
            fit_logits = decoder(real_z)
            add("decode_fit", 1.0, *decode_scores(fit_logits, real_classes, with_scores))
            if rl_on and online_fit:                    # (the fit reads the online z of the whole board: real_z's B rows)
                charged["full"].append(decode_row_losses(fit_logits, real_classes))
            if c.decode_next_weight > 0 and graded:
                add("decode_next", c.decode_next_weight, *over_steps(
                    lambda step, pred: decode_scores(held_fixed(decoder, pred), square_classes(step.graphs), with_scores)))
            if c.decode_masked_weight > 0:
                masked_logits = held_fixed(decoder, whole_pred)
                add("decode_masked", c.decode_masked_weight * masked_scale,
                    *decode_scores(masked_logits, square_classes(batch.full), with_scores))
                if rl_on:
                    charged["masked"].append(c.decode_masked_weight
                                             * decode_row_losses(masked_logits, square_classes(batch.full)))

        if self.zlegal_head is not None:
            head = self.zlegal_head
            if batch.legal is None or (c.zlegal_judges_predictions and any(step.legal is None for _, step, _, _ in graded)):
                raise ValueError("the z-level legal-move head needs the batch's legal moves (collate_jepa adds them)")
            now = head.labels(batch.legal, B)
            if c.zlegal_weight > 0:
                add("zlegal", c.zlegal_weight, *legal_scores(head(whole.z), now, with_scores))
            if c.zlegal_judges_predictions:
                after = [head.labels(step.legal, pred.size(0)) for _, step, pred, _ in graded]
                add("zlegal_fit", 1.0, *legal_scores(head(real_z), torch.cat([now] + after[:len(fit_steps)]), with_scores))
                if c.zlegal_next_weight > 0 and graded:
                    by_step = {id(step): labels for (_, step, _, _), labels in zip(graded, after)}
                    add("zlegal_next", c.zlegal_next_weight, *over_steps(
                        lambda step, pred: legal_scores(held_fixed(head, pred), by_step[id(step)], with_scores)))
                if c.zlegal_masked_weight > 0:
                    add("zlegal_masked", c.zlegal_masked_weight * masked_scale,
                        *legal_scores(held_fixed(head, whole_pred), now, with_scores))

        if self.zthreat_head is not None:
            head = self.zthreat_head
            if batch.threats is None:
                raise ValueError("the legal-threat head needs the batch's threat labels (give the loader a ThreatLabels)")

            def judge(outputs, wanted) -> Tuple[torch.Tensor, Dict[str, float]]:
                return threat_scores(outputs, *wanted, threat_weights, c.zthreat_count_weight, with_scores)

            def charge(view: str, weight: float, outputs) -> None:
                if rl_on:
                    charged[view].append(weight * threat_row_losses(outputs, *now, threat_weights, c.zthreat_count_weight))

            now = head.targets(batch.threats, batch.full)
            if c.zthreat_weight > 0:
                own = head(whole.z)
                add("zthreat", c.zthreat_weight, *judge(own, now))
                charge("full", c.zthreat_weight, own)
            if c.zthreat_judges_predictions:
                # Among the graded rollout steps, those whose positions have labels (the first few)
                labelled = [entry for entry in graded if entry[1].threats is not None]
                after = {id(step): head.targets(step.threats, step.graphs) for _, step, _, _ in labelled}
                if online_fit:
                    own = head(whole.z)
                    add("zthreat_fit", c.zthreat_fit_weight, *judge(own, now))
                    charge("full", c.zthreat_fit_weight, own)
                else:
                    real = torch.cat([target_full.z] + [target_steps[k - 1] for k, _, _, _ in labelled])
                    wanted = [now] + [after[id(step)] for _, step, _, _ in labelled]
                    add("zthreat_fit", 1.0, *judge(head(real), tuple(torch.cat(parts) for parts in zip(*wanted))))
                if c.zthreat_next_weight > 0 and labelled:
                    add("zthreat_next", c.zthreat_next_weight, *over_steps(
                        lambda step, pred: judge(held_fixed(head, pred), after[id(step)]), labelled,
                        rows=lambda step: int((step.threats.origin != ld.THREATS_NONE).sum())))
                if c.zthreat_masked_weight > 0:
                    from_masked = held_fixed(head, whole_pred)
                    add("zthreat_masked", c.zthreat_masked_weight * masked_scale, *judge(from_masked, now))
                    charge("masked", c.zthreat_masked_weight, from_masked)

        if self.zmaterial_head is not None:
            head = self.zmaterial_head
            if batch.threats is None:
                raise ValueError("the material head needs the batch's threat labels (give the loader a ThreatLabels)")

            def judge(outputs, wanted) -> Tuple[torch.Tensor, Dict[str, float]]:
                return material_scores(outputs, *wanted, with_scores)

            def charge(view: str, weight: float, outputs) -> None:
                if rl_on:
                    charged[view].append(weight * material_row_losses(outputs, *now))

            now = head.targets(batch.threats, batch.full)
            if c.zmaterial_weight > 0:
                own = head(whole.z)
                add("zmaterial", c.zmaterial_weight, *judge(own, now))
                charge("full", c.zmaterial_weight, own)
            if c.zmaterial_judges_predictions:
                # Among the graded rollout steps, those whose positions have labels (as for the threat head)
                labelled = [entry for entry in graded if entry[1].threats is not None]
                after = {id(step): head.targets(step.threats, step.graphs) for _, step, _, _ in labelled}
                if online_fit:
                    own = head(whole.z)
                    add("zmaterial_fit", c.zmaterial_fit_weight, *judge(own, now))
                    charge("full", c.zmaterial_fit_weight, own)
                else:
                    real = torch.cat([target_full.z] + [target_steps[k - 1] for k, _, _, _ in labelled])
                    wanted = [now] + [after[id(step)] for _, step, _, _ in labelled]
                    add("zmaterial_fit", 1.0, *judge(head(real), tuple(torch.cat(parts) for parts in zip(*wanted))))
                if c.zmaterial_next_weight > 0 and labelled:
                    add("zmaterial_next", c.zmaterial_next_weight, *over_steps(
                        lambda step, pred: judge(held_fixed(head, pred), after[id(step)]), labelled,
                        rows=lambda step: int((step.threats.origin != ld.THREATS_NONE).sum())))
                if c.zmaterial_masked_weight > 0:
                    from_masked = held_fixed(head, whole_pred)
                    add("zmaterial_masked", c.zmaterial_masked_weight * masked_scale, *judge(from_masked, now))
                    charge("masked", c.zmaterial_masked_weight, from_masked)

        # ---- anti-collapse regularization on the online encoder's embeddings ----
        anticollapse = total.new_zeros(())
        if c.anticollapse != "none":
            views = []
            if c.anticollapse_views in ("both", "masked"):
                views.append(("masked", ctx_masked))
            if c.anticollapse_views in ("both", "full") and ctx_full is not None:
                views.append(("full", ctx_full))
            embeddings = [(name, out.z) for name, out in views]
            if self.projector is not None:
                embeddings = [(name, self.projector(e)) for name, e in embeddings]
            if c.anticollapse_squares:
                squares = ctx_masked.squares.reshape(-1, c.d_model)
                if squares.size(0) > 4096:     # a random subset keeps the cost bounded
                    keep = torch.randperm(squares.size(0), device=squares.device, generator=rng)[:4096]
                    squares = squares[keep]
                embeddings.append(("squares", squares))
            # each term above counts 1 / their number; a mean square token counts as much as its view's z
            scales = [1.0 / len(embeddings)] * len(embeddings) if embeddings else []
            if c.anticollapse_square_mean:
                for name, out in views:
                    embeddings.append((f"square_mean_{name}", out.squares.mean(1)))
                    scales.append(scales[0])
            if masked_scale != 1.0 and scales:
                # The masked board's share comes in with the ramp; the other embeddings make up the rest, so the
                # regularizer weighs the same in all
                factors = [masked_scale if name in ("masked", "squares", "square_mean_masked") else 1.0 for name, _ in embeddings]
                renorm = sum(scales) / max(sum(s * f for s, f in zip(scales, factors)), 1e-12)
                scales = [s * f * renorm for s, f in zip(scales, factors)]
            terms = []
            # Measured on the current batch only. (A queue of recent embeddings was tried, to give the
            # statistic more samples: the queue's centre lags the encoder, so the cheapest way to lower
            # the statistic became moving the whole batch away from it, and training collapsed.)
            for name, e in embeddings:
                if c.anticollapse == "sigreg":
                    terms.append(sigreg(e, rng, c.sigreg_slices, c.sigreg_points, c.sigreg_t_max, c.sigreg_unbiased))
                else:
                    variance, covariance = vicreg_terms(e)
                    terms.append(variance + c.vicreg_cov_ratio * covariance)
            if terms:                          # (none when the regularized view is absent from this batch)
                anticollapse = sum(scale * term for scale, term in zip(scales, terms))
                reg_weight = c.sigreg_weight if c.anticollapse == "sigreg" else c.vicreg_weight
                total = total + reg_weight * anticollapse
                for (name, _), scale, term in zip(embeddings, scales, terms):
                    contributions[f"anticollapse_{name}"] = reg_weight * scale * term
                    stats[f"anticollapse_{name}"] = float(term.detach())
                if c.decorrelation_weight > 0 and c.anticollapse == "sigreg":
                    decorrelation = torch.stack([vicreg_terms(e)[1] for _, e in embeddings]).mean()
                    contributions["decorrelation"] = c.decorrelation_weight * decorrelation
                    total = total + contributions["decorrelation"]
                    stats["decorrelation"] = float(decorrelation.detach())

        # ---- unpooling decisions: REINFORCE with learned baselines ----
        # A position involves thousands of decisions, so its log-probability and entropy are averaged per
        # decision: the same gradient direction, on a scale comparable with the prediction losses.
        # A view's decisions are rewarded with minus what the losses charged that view's z, each position its
        # own: the masked board's with the whole-board prediction made from its z and the heads' judgement of
        # it, the whole board's with its rollout and the heads' reading of its own z. The masked-square loss
        # reads the square tokens, which the decisions reach only through a transformer: without one it would
        # be noise in the reward, so it is left out.
        rl = total.new_zeros(())
        if rl_on:
            terms = []
            masked = ([c.mask_weight * mask_per_pos] if c.transformer_layers > 0 and ctx_masked is not None
                      else []) + charged["masked"]
            if masked:
                terms.append(("mask", ctx_masked, sum(masked), slice(None)))
            if ctx_full is not None:
                rows = steps[0].index
                terms.append(("next", ctx_full, c.next_weight * next_per_pos + sum(t[rows] for t in charged["full"]), rows))
            elif charged["full"]:
                terms.append(("next", whole, sum(charged["full"]), slice(None)))
            for name, out, loss_per_pos, rows in terms:
                reward = -loss_per_pos.detach()
                baseline = self.baselines[name](out.z[rows].detach()).squeeze(-1)
                advantage = reward - baseline.detach()
                if advantage.numel() > 1:      # centred and scaled per batch, so a baseline that is still
                    advantage = (advantage - advantage.mean()) / advantage.std().clamp_min(1e-6)  # off by a constant cannot dominate
                per_decision = out.num_decisions[rows].clamp_min(1).to(out.log_prob.dtype)
                rl = rl - (advantage * out.log_prob[rows] / per_decision).mean() + F.mse_loss(baseline, reward)
                rl = rl - c.rl_entropy_coef * (out.entropy[rows] / per_decision).mean()
                stats[f"{name}_reward_std"] = float(reward.std()) if reward.numel() > 1 else 0.0
            contributions["rl"] = c.rl_coef * rl
            total = total + contributions["rl"]

        with torch.no_grad():
            # The online encoder's reading the figures below describe: the masked board's, or without one the
            # whole board's (the target encoder's when the online encoder read nothing at all).
            shown = ctx_masked if ctx_masked is not None else ctx_full if ctx_full is not None else target_full
            z = shown.z
            stats.update({
                "loss_mask": float(mask_loss), "loss_next": float(next_loss),
                "z_std": float(z.std(0).mean()),                         # falls toward 0 on collapse
                "z_mean_cosine": float(F.cosine_similarity(z, z.mean(0, keepdim=True)).mean()),  # near 1: all z alike
                "anticollapse": float(anticollapse),
                "target_z_std": float(target_full.z.std(0).mean()),
                "tokens": float(shown.num_tokens.float().mean()),
                "unpool_entropy_per_decision": float((shown.entropy / shown.num_decisions.clamp_min(1)).mean()),
            })
        return JEPALosses(total, mask_loss, next_loss, rl, anticollapse, stats, contributions)


def build_jepa(config: JEPAConfig) -> LabyrinthJEPA:
    return LabyrinthJEPA(config)


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def describe(config: JEPAConfig) -> Dict[str, Any]:
    """Sizes worth looking at before committing to a configuration."""
    model = LabyrinthJEPA(config)
    return {
        "encoder_params": count_parameters(model.encoder),
        "mask_predictor_params": count_parameters(model.mask_predictor),
        "next_predictor_params": count_parameters(model.next_predictor),
        "full_predictor_params": count_parameters(model.full_predictor) if model.full_predictor is not None else 0,
        "move_predictor_params": count_parameters(model.move_predictor) if model.move_predictor is not None else 0,
        "count_decoder_params": count_parameters(model.count_decoder) if model.count_decoder is not None else 0,
        "legal_head_params": count_parameters(model.legal_head) if model.legal_head is not None else 0,
        "board_decoder_params": count_parameters(model.board_decoder) if model.board_decoder is not None else 0,
        "zlegal_head_params": count_parameters(model.zlegal_head) if model.zlegal_head is not None else 0,
        "zthreat_head_params": count_parameters(model.zthreat_head) if model.zthreat_head is not None else 0,
        "zmaterial_head_params": count_parameters(model.zmaterial_head) if model.zmaterial_head is not None else 0,
        "projector_params": count_parameters(model.projector) if model.projector is not None else 0,
        "max_tokens": config.max_tokens,
        "z_dim": config.z_dim,
    }


def rollout_schedule(config: JEPAConfig, positions_seen: int) -> List[float]:
    """
    The loss weight of each rollout step after positions_seen training positions; the list's length is
    how many moves ahead to predict. rollout_start_steps moves at first, one more every
    rollout_stage_positions positions, up to rollout_max_steps. A newly added step's weight rises
    linearly from 0 to its full value over the first rollout_ramp_fraction of its stage. Step k's full
    weight is rollout_step_decay ** (k - 1). Which steps are graded at all: rollout_target_steps.
    """
    c = config
    if c.rollout_stage_positions <= 0 or c.rollout_max_steps == c.rollout_start_steps:
        steps, ramp = c.rollout_max_steps, 1.0
    else:
        grown = positions_seen // c.rollout_stage_positions
        steps = min(c.rollout_max_steps, c.rollout_start_steps + grown)
        added_at = (steps - c.rollout_start_steps) * c.rollout_stage_positions
        progress = (positions_seen - added_at) / c.rollout_stage_positions
        ramp = 1.0 if steps == c.rollout_start_steps else min(1.0, progress / c.rollout_ramp_fraction)
    weights = [c.rollout_step_decay ** k for k in range(steps)]
    weights[-1] *= ramp
    return weights


def rollout_target_steps(config: JEPAConfig, steps: int) -> Optional[List[int]]:
    """
    The steps of a rollout of this length that get a target graph and a loss: None for every step
    (rollout_targets = "all"), or ("log") steps 1, 2 and 3, every power of two from 4 and the step after
    it, and the last two steps. Every scale gets an odd and an even step: boards are drawn from the side
    to move, so after an odd number of plies the board is seen from the other side, a different task
    from an even number. The rest are still predicted (the rollout passes through them), just not graded.
    """
    if config.rollout_targets == "all":
        return None
    targets = {1, 2, 3, steps - 1, steps}
    k = 4
    while k <= steps:
        targets.update((k, k + 1))
        k *= 2
    return sorted(t for t in targets if 1 <= t <= steps)


# ##### ##### ##### ##### #####
#       Representation metrics (label-free)


def rankme(z: torch.Tensor, eps: float = 1e-7) -> float:
    """
    RankMe (Garrido et al. 2023): exp of the entropy of the normalized singular values of the
    embedding matrix z [N, D]. Between 1 and min(N, D). Rewards using many dimensions, including
    noise, which is why it is a diagnostic here and not the objective.
    """
    s = torch.linalg.svdvals(z.double())
    p = s / s.sum() + eps
    return float(torch.exp(-(p * torch.log(p)).sum()))


def lidar(z: torch.Tensor, delta: float = 1e-4, eps: float = 1e-7) -> float:
    """
    LiDAR (Thilak et al., ICLR 2024). z [N, q, D]: q random encodings (members) of each of N positions
    (classes). The effective rank of Sw^-1/2 Sb Sw^-1/2, where Sb is the covariance of the class means
    and Sw the average within-class covariance plus delta * I. Each direction counts by its ratio of
    between-position to within-position variance: directions that only carry sampling noise add almost
    nothing, while noise mixed into informative directions dilutes them.
    """
    z = z.double()
    N, q, D = z.shape
    means = z.mean(1)                                             # [N, D]
    centered_means = means - means.mean(0)
    sb = centered_means.t() @ centered_means / max(1, N - 1)
    within = z - means.unsqueeze(1)
    sw = torch.einsum("nqd,nqe->de", within, within) / max(1, N * (q - 1)) + delta * torch.eye(D, dtype=z.dtype, device=z.device)
    evals, evecs = torch.linalg.eigh(sw)
    inv_sqrt = evecs @ torch.diag(evals.clamp_min(1e-12).rsqrt()) @ evecs.t()
    lam = torch.linalg.eigvalsh(inv_sqrt @ sb @ inv_sqrt).clamp_min(0)
    p = lam / lam.sum() + eps
    return float(torch.exp(-(p * torch.log(p)).sum()))


def self_consistency(z: torch.Tensor) -> float:
    """
    z [N, q, D]: mean distance between two encodings of the same position, divided by the mean distance
    between encodings of different positions. 0 = perfectly consistent; about 1 = no better than chance.
    """
    N, q, _ = z.shape
    within = torch.cdist(z, z).sum() / max(1, N * q * (q - 1))
    means = z.mean(1)
    between = torch.cdist(means, means).sum() / max(1, N * (N - 1))
    return float(within / between.clamp_min(1e-12))


@torch.no_grad()
def encode_positions(encoder: LabyrinthEncoder, fens: Sequence[str], *, samples: int = 4,
                     mask_config: Optional[ld.MaskConfig] = None, batch_size: int = 256,
                     seed: int = 0, device: Optional[torch.device] = None) -> torch.Tensor:
    """
    [N, samples, z_dim]: each position encoded `samples` times, with fresh unpooling decisions each
    time and, if mask_config is given, a fresh light mask (as LiDAR does for I-JEPA). Without
    unpooling or masks the encodings of a position are identical.
    """
    device = device or next(encoder.parameters()).device
    was_training = encoder.training
    encoder.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    rnd = random.Random(seed)
    out = torch.empty(len(fens), samples, encoder.config.z_dim, device=device)
    for s in range(samples):
        for lo in range(0, len(fens), batch_size):
            chunk = fens[lo:lo + batch_size]
            views, masks = [], []
            for fen in chunk:
                m = ld.sample_mask(rnd, mask_config) if mask_config is not None else torch.zeros(64, dtype=torch.bool)
                full, context, _, _ = ld.build_views(fen, m)
                views.append(context if mask_config is not None else full)
                masks.append(m)
            graphs = ld.pack_views(views).to(device)
            mask = torch.cat(masks).to(device) if mask_config is not None else None
            out[lo:lo + len(chunk), s] = encoder(graphs, mask=mask, rng=gen).z
    encoder.train(was_training)
    return out


def representation_report(encoder: LabyrinthEncoder, fens: Sequence[str], *, samples: int = 4,
                          mask_config: Optional[ld.MaskConfig] = None, seed: int = 0,
                          batch_size: int = 256) -> Dict[str, float]:
    """
    LiDAR (the DEHB objective), RankMe and the self-consistency ratio of the encoder on these positions.
    Use a fixed set of held-out positions (the val split) so scores are comparable between runs; LiDAR
    needs more positions than z_dim to reach its full range.
    """
    z = encode_positions(encoder, fens, samples=samples, mask_config=mask_config, seed=seed, batch_size=batch_size)
    return {
        "lidar": lidar(z),
        "rankme": rankme(z.mean(1)),
        "rankme_centered": rankme(z.mean(1) - z.mean(1).mean(0)),   # without the component every position shares
        "rankme_single_sample": rankme(z[:, 0]),
        "self_consistency": self_consistency(z),
    }


# ----- ----- -----
# Program Body

if __name__ == "__main__":
    import json

    config = JEPAConfig()
    print("Default configuration:")
    print(json.dumps(config.to_dict(), indent=2))
    print("\nSizes:")
    print(json.dumps(describe(config), indent=2))

    rnd = random.Random(0)
    fens = ["1q1rkr2/pp3pnp/2pn2pQ/3p4/3Pb3/2P2NP1/PP2P2P/3RKRNB b - - 1 15",
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"]
    batch = ld.collate_jepa([ld.build_sample(ld.normalize_fen(f), rnd, config.mask_config()) for f in fens])
    model = LabyrinthJEPA(config)
    out = model.losses(batch, rng=torch.Generator().manual_seed(0))
    out.total.backward()
    print(f"\nlosses: total={float(out.total):.4f} mask={float(out.mask):.4f} next={float(out.next):.4f} rl={float(out.rl):.2f}")
    print(json.dumps(out.stats, indent=2))
