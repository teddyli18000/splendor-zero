"""Set-attention policy/value network over the M1 actor observation ABI."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from splendor_zero.data import CARDS, NOBLES


@dataclass(frozen=True)
class ModelConfig:
    d_model: int = 192
    layers: int = 4
    heads: int = 6


def card_table():
    table = torch.zeros(256, 13)
    for i, (tier, bonus, points, cost) in enumerate(CARDS):
        table[i, :5] = torch.tensor(cost) / 7
        table[i, 5 + bonus] = 1
        table[i, 10:13] = torch.tensor([tier / 3, points / 5, 1])
    return table


def noble_table():
    table = torch.zeros(256, 6)
    for i, (points, req) in enumerate(NOBLES):
        table[i, :5] = torch.tensor(req) / 4
        table[i, 5] = points / 3
    return table


def relative_players(obs):
    """Return seat blocks in actor-first clockwise order and a live-seat mask."""
    n = obs[:, 0].long()
    actor = obs[:, 1].long()
    slots = torch.arange(4, device=obs.device)
    seats = (actor[:, None] + slots) % n[:, None]
    blocks = obs[:, 34:].reshape(-1, 4, 115)
    blocks = blocks.gather(1, seats[:, :, None].expand(-1, -1, 115))
    return blocks, slots[None, :] < n[:, None]


class SetAttention(nn.Module):
    def __init__(self, config=ModelConfig()):
        super().__init__()
        self.config = config
        d = config.d_model
        self.register_buffer("cards", card_table(), persistent=False)
        self.register_buffer("nobles", noble_table(), persistent=False)
        self.register_buffer("seat_eye", torch.eye(4), persistent=False)
        self.card_encoder = nn.Sequential(nn.Linear(19, d), nn.GELU(), nn.Linear(d, d))
        self.noble_encoder = nn.Sequential(nn.Linear(6, d), nn.GELU(), nn.Linear(d, d))
        self.player_encoder = nn.Sequential(nn.Linear(18, d), nn.GELU(), nn.Linear(d, d))
        self.global_encoder = nn.Sequential(nn.Linear(16, d), nn.GELU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(
            d, config.heads, dim_feedforward=4*d, dropout=0,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, config.layers, norm=nn.LayerNorm(d), enable_nested_tensor=False,
        )
        self.buy = nn.Linear(d, 1)
        self.reserve = nn.Linear(d, 1)
        self.claim = nn.Linear(d, 1)
        self.global_policy = nn.Linear(d, 117)
        self.value = nn.Linear(2*d, 1)
        self.aux = nn.Linear(d, 2)
        # Mild learnable initial preference for productive purchases/takes.
        # No heuristic override of search or targets.
        nn.init.constant_(self.buy.bias, 1.5)
        nn.init.zeros_(self.global_policy.bias)
        with torch.no_grad():
            self.global_policy.bias[3:33] = 0.5

    def forward(self, obs, mask):
        b = obs.shape[0]
        blocks, live = relative_players(obs)
        board_ids = obs[:, 22:34].long()
        board = self.cards[board_ids]
        board_owner = board.new_zeros((b, 12, 6))
        board_owner[:, :, 0] = 1  # public board, not a seat
        board = self.card_encoder(torch.cat((board, board_owner), dim=-1))

        reserves = blocks[:, :, 103:112].reshape(b, 4, 3, 3)
        ids, tier, hidden = reserves.unbind(-1)
        # The ABI provides 255 for an opponent blind reservation. Explicitly
        # suppress the ID here too, even if an input caller populated it.
        visible = (ids != 255) & ((hidden == 0) | (self.seat_eye[0, :, None] == 1))
        feats = self.cards[torch.where(visible, ids, 255).long()].clone()
        feats[..., 10] = tier.float() / 3
        owners = feats.new_zeros((b, 4, 3, 6))
        owners[..., 1:5] = self.seat_eye[None, :, None, :]
        owners[..., 5] = hidden.float()
        reserve_tokens = self.card_encoder(torch.cat((feats, owners), -1)).reshape(b, 12, -1)

        noble_ids = obs[:, 17:22].long()
        noble = self.noble_encoder(self.nobles[noble_ids])
        p = blocks[:, :, :13].float()
        p = torch.cat((
            p[..., :6] / 10, p[..., 6:11] / 18,
            p[..., 11:12] / 15, p[..., 12:13] / 30,
            (tier != 0).sum(-1, keepdim=True).float() / 3,
            self.seat_eye.expand(b, -1, -1),
        ), -1)
        players = self.player_encoder(p)
        turn = (obs[:, 4:8].long() * obs.new_tensor([1, 256, 65536, 16777216], dtype=torch.long)).sum(-1)
        glob = torch.cat((
            obs[:, 8:14].float() / 7, obs[:, 14:17].float() / 40,
            F.one_hot(obs[:, 2].long(), 4).float(),
            obs[:, 3:4].float(), turn[:, None].float() / 100,
            obs[:, 0:1].float() / 4,
        ), -1)
        global_token = self.global_encoder(glob).unsqueeze(1)
        tokens = torch.cat((global_token, board, reserve_tokens, noble, players), 1)
        padding = torch.cat((
            torch.zeros(b, 1, dtype=torch.bool, device=obs.device),
            board_ids == 255,
            ((tier == 0) | ~live[:, :, None]).reshape(b, 12),
            noble_ids == 255, ~live,
        ), 1)
        out = self.encoder(tokens, src_key_padding_mask=padding)
        g, board, own, noble, players = out[:, 0], out[:, 1:13], out[:, 13:16], out[:, 25:30], out[:, 30:34]
        logits = torch.cat((
            self.buy(board).squeeze(-1), self.buy(own).squeeze(-1),
            self.reserve(board).squeeze(-1), self.global_policy(g),
            self.claim(noble).squeeze(-1),
        ), -1).float()
        logits = logits.masked_fill(~mask.bool(), -1e9)
        value_logits = self.value(torch.cat((players, g[:, None, :].expand(-1, 4, -1)), -1)).squeeze(-1).float()
        value_logits = value_logits.masked_fill(~live, -1e9)
        value = value_logits.softmax(-1)
        aux = self.aux(g).float()
        return logits, value, F.softplus(aux[:, 0]) * 100, aux[:, 1] * 15
