"""Fixed-shape v3 color entities, scalar attention relations and gem policy."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from splendor_zero import _engine


class RelationLayer(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.width = d // heads
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3*d)
        self.project = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(), nn.Linear(4*d, d))

    def forward(self, x, bias, padding):
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).reshape(b, t, 3, self.heads, self.width).permute(2, 0, 3, 1, 4).unbind(0)
        scores = (q @ k.transpose(-1, -2)).float() / math.sqrt(self.width)
        weights = (scores + bias).masked_fill(padding[:, None, None, :], -1e9).softmax(-1).to(v.dtype)
        x = x + self.project((weights @ v).transpose(1, 2).reshape(b, t, d))
        return x + self.ffn(self.norm2(x))


class Relations(nn.Module):
    def __init__(self, heads):
        super().__init__()
        # Separate directional weights for cost, bonus and missing color,
        # and one each for card-chain, own-noble, opponent-noble relations.
        self.weights = nn.Parameter(torch.full((9, heads), 0.1))

    def forward(self, cost, bonus, shortfall, noble_own, noble_other, visible, noble_live):
        # cost/bonus/shortfall: B x 24 x 5, already visibility-masked.
        w = self.weights
        def weighted(matrix, i):
            return matrix[:, None] * w[i][None, :, None, None]
        card_color = weighted(cost, 0) + weighted(bonus, 1) + weighted(shortfall, 2)
        color_card = weighted(cost.transpose(1, 2), 3) + weighted(bonus.transpose(1, 2), 4) + weighted(shortfall.transpose(1, 2), 5)
        card_card = weighted(bonus @ shortfall.transpose(1, 2), 6)
        card_noble = weighted(bonus @ noble_own.transpose(1, 2), 7) + weighted(bonus @ noble_other.transpose(1, 2), 8)
        # Token groups: global(1), cards(24), nobles(5), players(4), colors(5).
        card_card = card_card * (visible[:, None, :, None] & visible[:, None, None, :])
        card_noble = card_noble * (visible[:, None, :, None] & noble_live[:, None, None, :])
        card = torch.cat((F.pad(card_card, (1, 0)), card_noble,
                          card_card.new_zeros((*card_card.shape[:2], 24, 4)), card_color), -1)
        color = F.pad(color_card, (1, 14))
        return torch.cat((card.new_zeros((*card.shape[:2], 1, 39)),
                          card, card.new_zeros((*card.shape[:2], 9, 39)), color), -2)


def color_features(obs, blocks, live, board_feats):
    # Five colored entities, with no sixth discount color for gold.
    seats = blocks.float() * live[..., None]
    gems = seats[..., :5].transpose(1, 2) / 10
    discounts = seats[..., 6:11].transpose(1, 2) / 18
    cost = board_feats[..., :5]
    high = (board_feats[..., 10:11] > 0.5).float()
    demand = (cost * high).sum(1) / 8
    maximum = cost.amax(1)
    supply = board_feats[..., 5:10].sum(1) / 12
    return torch.cat((obs[:, 8:13, None].float()/7, gems, discounts,
                      demand[..., None], maximum[..., None], supply[..., None]), -1)


class GemPolicy(nn.Module):
    """Incidence-weighted linear and pair scores; no B x action x d tensor."""
    def __init__(self, d):
        super().__init__()
        counts = torch.tensor(_engine.gem_action_counts(), dtype=torch.float32)
        colored = counts[:, :5]
        # 30 take rows followed by 83 discard rows. Symmetric unordered pairs.
        pairs = colored[:, :, None] * colored[:, None, :]
        pairs = torch.triu(pairs, diagonal=1).reshape(113, 25)
        self.register_buffer("counts", colored, persistent=False)
        self.register_buffer("repeats", colored * (colored-1)/2, persistent=False)
        self.register_buffer("pairs", pairs, persistent=False)
        kind = torch.cat((torch.zeros(30), torch.ones(83)))
        stats = torch.stack((torch.ones(113), kind, counts.sum(-1)/3,
                             (counts > 0).sum(-1)/3, counts.amax(-1)/3,
                             counts[:, 5]/3, kind*counts.sum(-1)/3), -1)
        self.register_buffer("stats", stats, persistent=False)
        self.linear = nn.Linear(d, 2)
        self.repeat = nn.Linear(d, 2)
        self.pair = nn.Linear(d, 16, bias=False)
        self.context = nn.Linear(d, 7)
        self.special = nn.Linear(d, 4)  # blind reserve 3 + pass
        self.gold = nn.Linear(d, 1)
        self.register_buffer("gold_counts", counts[:, 5], persistent=False)

    def forward(self, colors, g):
        base = self.linear(colors).transpose(1, 2)
        repeat = self.repeat(colors).transpose(1, 2)
        def aggregate(x, matrix):
            return torch.cat((x[:, 0] @ matrix[:30].T, x[:, 1] @ matrix[30:].T), -1)
        pair = self.pair(colors).reshape(-1, 5, 2, 8).permute(0, 2, 1, 3)
        interaction = (pair @ pair.transpose(-1,-2)).reshape(-1, 2, 25) / math.sqrt(8)
        gems = (aggregate(base, self.counts) + aggregate(repeat, self.repeats) +
                aggregate(interaction, self.pairs) + self.context(g) @ self.stats.T +
                self.gold(g) * self.gold_counts)
        special = self.special(g)
        return torch.cat((special[:, :3], gems[:, :30], special[:, 3:], gems[:, 30:]), -1)
