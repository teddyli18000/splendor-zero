"""Set-attention policy/value network over the M1 actor observation ABI."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from splendor_zero.data import CARDS, NOBLES
from splendor_zero.nn.relations import RelationLayer, Relations, GemPolicy, color_features
from splendor_zero.nn.v4 import Domain, ECRA, RMSNorm, ActionHead, winner_tables, winner_probabilities, group_pool, TURN_BINS, MARGIN_BINS


@dataclass(frozen=True)
class ModelConfig:
    d_model: int = 192
    layers: int = 4
    heads: int = 6
    arch_version: int = 1
    activation: str = 'gelu'

    @classmethod
    def from_checkpoint(cls, config):
        return cls(**config)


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


def card_shortfalls(cost, blocks):
    """Integer deficits before gold, then total deficit after shared gold."""
    colored = (cost - blocks[..., 6:11].long() - blocks[..., :5].long()).clamp_min(0)
    total = (colored.sum(-1) - blocks[..., 5].long()).clamp_min(0)
    return torch.cat((colored.float() / 7, total[..., None].float() / 35,
                      (total == 0)[..., None].float()), -1), total


def opponent_features(total, live):
    minimum = total.masked_fill(~live, 100).amin(-1)
    return torch.stack((minimum.float() / 35, (minimum == 0).float()), -1)


def deck_features(obs, blocks, live, visible_ids, groups):
    """Composition of actor-unknown candidates, not actual hidden deck."""
    b = obs.shape[0]
    known = ((blocks[..., 13:103] != 0) & live[..., None]).any(1)
    ids = torch.cat((obs[:, 22:34].long(), visible_ids.reshape(b, 12).long()), -1)
    # 255 is a sentinel; use slot 90 for missing/unknown cards.
    indices = ids.clamp_max(90)
    seen = torch.zeros(b, 91, device=obs.device, dtype=torch.long)
    seen = seen.scatter(1, indices, torch.ones_like(indices))
    unknown = ~(known | (seen[:, :90] != 0))
    counts = (unknown.float() @ groups).reshape(b, 3, 7)
    # Each tier has five colors, high-points, and total count.
    proportions = counts[..., :6] / counts[..., 6:7].clamp_min(1)
    return (proportions * (obs[:, 14:17] != 0)[..., None]).reshape(b, 18)


class SetAttention(nn.Module):
    def __init__(self, config=ModelConfig()):
        super().__init__()
        self.config = config
        d = config.d_model
        self.register_buffer("cards", card_table(), persistent=False)
        self.register_buffer("nobles", noble_table(), persistent=False)
        self.register_buffer("seat_eye", torch.eye(4), persistent=False)
        v2 = config.arch_version >= 2
        v3 = config.arch_version >= 3
        v4 = config.arch_version == 4
        if config.arch_version not in (1, 2, 3, 4) or config.activation not in ('gelu','relu2'):
            raise ValueError("unknown architecture version")
        if v2:
            costs = torch.zeros(256, 5, dtype=torch.long)
            reqs = torch.zeros(256, 5, dtype=torch.long)
            groups = torch.zeros(90, 21)
            for i, (tier, bonus, points, cost) in enumerate(CARDS):
                costs[i] = torch.tensor(cost)
                offset = (tier - 1) * 7
                groups[i, offset + bonus] = 1
                groups[i, offset + 5] = float(points >= 3)
                groups[i, offset + 6] = 1
            for i, (_, req) in enumerate(NOBLES):
                reqs[i] = torch.tensor(req)
            self.register_buffer("costs", costs, persistent=False)
            self.register_buffer("requirements", reqs, persistent=False)
            self.register_buffer("deck_groups", groups, persistent=False)
        self.card_encoder = nn.Sequential(nn.Linear(19 + (9 if v2 else 0), d), nn.GELU(), nn.Linear(d, d))
        self.noble_encoder = nn.Sequential(nn.Linear(6 + (4 if v2 else 0), d), nn.GELU(), nn.Linear(d, d))
        self.player_encoder = nn.Sequential(nn.Linear(18, d), nn.GELU(), nn.Linear(d, d))
        self.global_encoder = nn.Sequential(nn.Linear(16 + (18 if v2 else 0), d), nn.GELU(), nn.Linear(d, d))
        layer = nn.TransformerEncoderLayer(
            d, config.heads, dim_feedforward=4*d, dropout=0,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer, config.layers, norm=nn.LayerNorm(d), enable_nested_tensor=False,
        )
        if v3:
            self.encoder = nn.ModuleList(RelationLayer(d, config.heads) for _ in range(config.layers))
            self.final_norm = nn.LayerNorm(d)
            self.relations = Relations(config.heads)
            self.color_encoder = nn.Sequential(nn.Linear(12, d), nn.GELU(), nn.Linear(d, d))
            self.gem_policy = GemPolicy(d)
            self.card_ownership = nn.Linear(d, 9)
            self.noble_ownership = nn.Linear(d, 5)
        if v4:
            self.encoder = nn.ModuleList(ECRA(d,config.heads,config.activation) for _ in range(config.layers))
            self.final_norm = RMSNorm(d)
            del self.relations, self.color_encoder
            self.domain = Domain(d)
            membership, shares = winner_tables()
            self.register_buffer('winner_membership',membership,persistent=False)
            self.register_buffer('winner_shares',shares,persistent=False)
            self.winner = nn.Linear(d,15)
            self.turn_head = nn.Linear(d,TURN_BINS)
            self.margin_head = nn.Linear(d,MARGIN_BINS)
            self.action_q = ActionHead(d)
            self.short_value = nn.Linear(d,4)
            self.opp_policy = ActionHead(d,opponent=True)
        self.buy = nn.Linear(d, 1)
        self.reserve = nn.Linear(d, 1)
        self.claim = nn.Linear(d, 1)
        if not v3:
            self.global_policy = nn.Linear(d, 117)
        self.value = nn.Linear(2*d, 1)
        self.aux = nn.Linear(d, 2)
        if v4:
            del self.value, self.aux
        # Mild learnable initial preference for productive purchases/takes.
        # No heuristic override of search or targets.
        nn.init.constant_(self.buy.bias, 1.5)
        if not v3:
            nn.init.zeros_(self.global_policy.bias)
            with torch.no_grad():
                self.global_policy.bias[3:33] = 0.5

    def forward(self, obs, mask, ownership=False, dense=False):
        b = obs.shape[0]
        blocks, live = relative_players(obs)
        board_ids = obs[:, 22:34].long()
        board = self.cards[board_ids]
        board_owner = board.new_zeros((b, 12, 6))
        board_owner[:, :, 0] = 1  # public board, not a seat
        board_feats = torch.cat((board, board_owner), dim=-1)
        if self.config.arch_version >= 2:
            tactical, total = card_shortfalls(self.costs[board_ids][:, :, None, :], blocks[:, None, :, :])
            opponent = opponent_features(total[..., 1:], live[:, None, 1:])
            extra = torch.cat((tactical[:, :, 0], opponent), -1)
            board_feats = torch.cat((board_feats, extra * (board_ids != 255)[..., None]), -1)
        board = self.card_encoder(board_feats)

        reserves = blocks[:, :, 103:112].reshape(b, 4, 3, 3)
        ids, tier, hidden = reserves.unbind(-1)
        # The ABI provides 255 for an opponent blind reservation. Explicitly
        # suppress the ID here too, even if an input caller populated it.
        visible = (ids != 255) & ((hidden == 0) | (self.seat_eye[0, :, None] == 1))
        visible_ids = torch.where(visible, ids, 255).long()
        feats = self.cards[visible_ids].clone()
        feats[..., 10] = tier.float() / 3
        owners = feats.new_zeros((b, 4, 3, 6))
        owners[..., 1:5] = self.seat_eye[None, :, None, :]
        owners[..., 5] = hidden.float()
        reserve_feats = torch.cat((feats, owners), -1)
        if self.config.arch_version >= 2:
            visible = visible & live[:, :, None] & (tier != 0)
            visible_ids = torch.where(visible, ids, 255).long()
            tactical, _ = card_shortfalls(self.costs[visible_ids], blocks[:, :, None, :])
            extra = torch.cat((tactical, tactical.new_zeros((b, 4, 3, 2))), -1)
            reserve_feats = torch.cat((reserve_feats, extra * visible[..., None]), -1)
        reserve_tokens = self.card_encoder(reserve_feats).reshape(b, 12, -1)

        noble_ids = obs[:, 17:22].long()
        noble_feats = self.nobles[noble_ids]
        if self.config.arch_version >= 2:
            missing = (self.requirements[noble_ids][:, :, None, :] -
                       blocks[:, None, :, 6:11].long()).clamp_min(0).sum(-1)
            own = missing[..., 0]
            opponent = missing[..., 1:].masked_fill(~live[:, None, 1:], 100).amin(-1)
            extra = torch.stack((own.float()/20, (own == 0).float(),
                                 opponent.float()/20, (opponent == 0).float()), -1)
            noble_feats = torch.cat((noble_feats, extra * (noble_ids != 255)[..., None]), -1)
        noble = self.noble_encoder(noble_feats)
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
        if self.config.arch_version >= 2:
            glob = torch.cat((glob, deck_features(obs, blocks, live, visible_ids, self.deck_groups)), -1)
        global_token = self.global_encoder(glob).unsqueeze(1)
        tokens = torch.cat((global_token, board, reserve_tokens, noble, players), 1)
        padding = torch.cat((
            torch.zeros(b, 1, dtype=torch.bool, device=obs.device),
            board_ids == 255,
            ((tier == 0) | ~live[:, :, None]).reshape(b, 12),
            noble_ids == 255, ~live,
        ), 1)
        if self.config.arch_version == 4:
            padding = F.pad(padding,(0,5),value=False)
            ids_all = torch.cat((board_ids,visible_ids.reshape(b,12)),1)
            colors, extra, card_extra, phi, groups = self.domain(
                obs,blocks,live,ids_all,tier,noble_ids,self.cards,self.costs,self.requirements,padding)
            out = torch.cat((tokens[:,:1]+extra[:,None],tokens[:,1:25]+card_extra,tokens[:,25:],colors),1)
            out = out+self.domain.pre(group_pool(out,groups).flatten(1))[:,None]
            for layer in self.encoder:
                out = layer(out,phi,groups,padding)
            out = self.final_norm(out)
        elif self.config.arch_version == 3:
            colors = self.color_encoder(color_features(obs, blocks, live, self.cards[board_ids]))
            tokens = torch.cat((tokens, colors), 1)
            padding = F.pad(padding, (0, 5), value=False)
            ids_all = torch.cat((board_ids, visible_ids.reshape(b, 12)), 1)
            present = ids_all != 255
            card_data = self.cards[ids_all]
            cost = card_data[..., :5]
            bonus = card_data[..., 5:10]
            short = (self.costs[ids_all] - blocks[:, :1, 6:11].long() -
                     blocks[:, :1, :5].long()).clamp_min(0).float() / 7
            noble_def = (self.requirements[noble_ids][:, :, None, :] -
                         blocks[:, None, :, 6:11].long()).clamp_min(0)
            own_need = (noble_def[:, :, 0] > 0).float() * (noble_ids != 255)[..., None]
            other_need = ((noble_def[:, :, 1:] > 0) & live[:, None, 1:, None]).any(2).float()
            other_need = other_need * (noble_ids != 255)[..., None]
            bias = self.relations(cost, bonus, short, own_need, other_need, present, noble_ids != 255)
            out = tokens
            for layer in self.encoder:
                out = layer(out, bias, padding)
            out = self.final_norm(out)
        else:
            out = self.encoder(tokens, src_key_padding_mask=padding)
        g, board, own, noble, players = out[:, 0], out[:, 1:13], out[:, 13:16], out[:, 25:30], out[:, 30:34]
        global_policy = self.gem_policy(out[:, 34:39], g) if self.config.arch_version >= 3 else self.global_policy(g)
        logits = torch.cat((
            self.buy(board).squeeze(-1), self.buy(own).squeeze(-1),
            self.reserve(board).squeeze(-1), global_policy,
            self.claim(noble).squeeze(-1),
        ), -1).float()
        logits = logits.masked_fill(~mask.bool(), -1e9)
        if self.config.arch_version == 4:
            win_logits = winner_probabilities(self.winner(g),live,self.winner_membership)
            value = (win_logits.softmax(-1)[:,:,None] * self.winner_shares.float()[None]).sum(1)
            turn_logits, margin_logits = self.turn_head(g).float(), self.margin_head(g).float()
            turn_bins = torch.cat((torch.arange(33,device=obs.device,dtype=torch.float32),g.new_tensor([48.]).float()))
            turns = (turn_logits.softmax(-1)*turn_bins).sum(-1)
            margin = (margin_logits.softmax(-1)*torch.arange(-24,25,device=obs.device)).sum(-1)
            result = logits,value.float(),turns,margin
            if ownership or dense:
                valid = F.pad(live,(0,1),value=True)
                card_valid = torch.cat((live,live,valid[:,4:]),-1)
                result = (*result,self.card_ownership(board).float().masked_fill(~card_valid[:,None],-1e9),
                          self.noble_ownership(noble).float().masked_fill(~valid[:,None],-1e9))
            if dense:
                result = (*result,win_logits,turn_logits,margin_logits,self.action_q(out),
                          self.short_value(g).float().masked_fill(~live,-1e9),self.opp_policy(out,opponent=True))
            return result
        value_logits = self.value(torch.cat((players, g[:, None, :].expand(-1, 4, -1)), -1)).squeeze(-1).float()
        value_logits = value_logits.masked_fill(~live, -1e9)
        value = value_logits.softmax(-1)
        aux = self.aux(g).float()
        result = logits, value, F.softplus(aux[:, 0]) * 100, aux[:, 1] * 15
        if ownership and self.config.arch_version == 3:
            valid = F.pad(live, (0, 1), value=True)
            card_valid = torch.cat((live, live, valid[:, 4:]), -1)
            return (*result, self.card_ownership(board).float().masked_fill(~card_valid[:, None], -1e9),
                    self.noble_ownership(noble).float().masked_fill(~valid[:, None], -1e9))
        return result
