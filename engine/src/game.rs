//! Environment state and the only agent-facing view.

use crate::actions::{gems_taken, ACTION_COUNT, DISCARDS, DISCARD_START, NOBLE_START, PASS, TAKES};
use crate::catalog::{CARDS, NOBLES};
use crate::rng::Rng;

pub const EMPTY: u8 = 255;
pub const OBS_SIZE: usize = 34 + 4 * 115;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Phase {
    Main,
    Discard,
    Noble,
    Done,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Reserved {
    id: u8,
    hidden: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ReserveView {
    pub id: Option<u8>,
    pub tier: u8,
    pub hidden: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Player {
    gems: [u8; 6],
    bought: Vec<u8>,
    nobles: Vec<u8>,
    reserved: [Option<Reserved>; 3],
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PlayerView {
    pub gems: [u8; 6],
    pub bought: Vec<u8>,
    pub nobles: Vec<u8>,
    pub reserved: [Option<ReserveView>; 3],
}

impl PlayerView {
    pub fn bonuses(&self) -> [u8; 5] {
        bonuses(&self.bought)
    }

    pub fn score(&self) -> u8 {
        score(&self.bought, &self.nobles)
    }
}

fn bonuses(bought: &[u8]) -> [u8; 5] {
    let mut result = [0; 5];
    for &id in bought {
        result[CARDS[id as usize].bonus as usize] += 1;
    }
    result
}

fn score(bought: &[u8], nobles: &[u8]) -> u8 {
    bought
        .iter()
        .map(|&id| CARDS[id as usize].points)
        .sum::<u8>()
        + nobles
            .iter()
            .map(|&id| NOBLES[id as usize].points)
            .sum::<u8>()
}

pub fn total(gems: &[u8; 6]) -> u8 {
    gems.iter().sum()
}

/// V1 frozen policy: spend matching colored tokens first, gold on shortfalls.
pub fn payment(id: u8, gems: &[u8; 6], discount: &[u8; 5]) -> Option<[u8; 6]> {
    let mut pay = [0; 6];
    for c in 0..5 {
        let need = CARDS[id as usize].cost[c].saturating_sub(discount[c]);
        pay[c] = need.min(gems[c]);
        pay[5] += need - pay[c];
    }
    (pay[5] <= gems[5]).then_some(pay)
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ActorObservation {
    pub actor: usize,
    pub phase: Phase,
    pub turns: u32,
    pub final_round: bool,
    pub bank: [u8; 6],
    pub board: [u8; 12],
    pub deck_counts: [u8; 3],
    pub nobles: [u8; 5],
    pub players: Vec<PlayerView>,
}

impl ActorObservation {
    pub fn own(&self) -> &PlayerView {
        &self.players[self.actor]
    }

    pub fn buy_id(&self, action: u8) -> Option<u8> {
        match action {
            0..=11 => (self.board[action as usize] != EMPTY).then_some(self.board[action as usize]),
            12..=14 => self.own().reserved[(action - 12) as usize].and_then(|r| r.id),
            _ => None,
        }
    }

    pub fn legal_actions(&self) -> Vec<u8> {
        let mut legal = Vec::with_capacity(40);
        let player = self.own();
        let discount = player.bonuses();
        match self.phase {
            Phase::Done => (),
            Phase::Main => {
                for a in 0..15 {
                    if self
                        .buy_id(a)
                        .is_some_and(|id| payment(id, &player.gems, &discount).is_some())
                    {
                        legal.push(a);
                    }
                }
                if player.reserved.iter().any(Option::is_none) {
                    for (i, &id) in self.board.iter().enumerate() {
                        if id != EMPTY {
                            legal.push(15 + i as u8);
                        }
                    }
                    for (i, &count) in self.deck_counts.iter().enumerate() {
                        if count != 0 {
                            legal.push(27 + i as u8);
                        }
                    }
                }
                let count = self.bank[..5].iter().filter(|&&n| n > 0).count().min(3);
                for (i, take) in TAKES.iter().enumerate() {
                    if total(take) as usize == count && (0..5).all(|c| take[c] <= self.bank[c]) {
                        legal.push(30 + i as u8);
                    }
                }
                for (c, &available) in self.bank[..5].iter().enumerate() {
                    if available >= 4 {
                        legal.push(55 + c as u8);
                    }
                }
                if legal.is_empty() {
                    legal.push(PASS);
                }
            }
            Phase::Discard => {
                let excess = total(&player.gems) - 10;
                for (i, discard) in DISCARDS.iter().enumerate() {
                    if total(discard) == excess && (0..6).all(|c| discard[c] <= player.gems[c]) {
                        legal.push(DISCARD_START + i as u8);
                    }
                }
            }
            Phase::Noble => {
                for (i, &id) in self.nobles.iter().enumerate() {
                    if eligible(id, &discount) {
                        legal.push(NOBLE_START + i as u8);
                    }
                }
            }
        }
        legal
    }

    pub fn mask(&self) -> [u8; ACTION_COUNT] {
        let mut mask = [0; ACTION_COUNT];
        for id in self.legal_actions() {
            mask[id as usize] = 1;
        }
        mask
    }

    /// Fixed-size public/actor-visible bytes; no deck order or hidden card IDs.
    pub fn encode(&self) -> [u8; OBS_SIZE] {
        let mut row = [0; OBS_SIZE];
        row[0] = self.players.len() as u8;
        row[1] = self.actor as u8;
        row[2] = self.phase as u8;
        row[3] = self.final_round as u8;
        row[4..8].copy_from_slice(&self.turns.to_le_bytes());
        row[8..14].copy_from_slice(&self.bank);
        row[14..17].copy_from_slice(&self.deck_counts);
        row[17..22].copy_from_slice(&self.nobles);
        row[22..34].copy_from_slice(&self.board);
        for (seat, p) in self.players.iter().enumerate() {
            let base = 34 + 115 * seat;
            row[base..base + 6].copy_from_slice(&p.gems);
            row[base + 6..base + 11].copy_from_slice(&p.bonuses());
            row[base + 11] = p.score();
            row[base + 12] = p.bought.len() as u8;
            for &id in &p.bought {
                row[base + 13 + id as usize] = 1;
            }
            for (slot, r) in p.reserved.iter().enumerate() {
                let offset = base + 103 + slot * 3;
                row[offset..offset + 3].copy_from_slice(&match r {
                    Some(r) => [r.id.unwrap_or(EMPTY), r.tier, r.hidden as u8],
                    None => [EMPTY, 0, 0],
                });
            }
            // Claimed noble identities need 10 bits.
            let claimed = p.nobles.iter().fold(0u16, |bits, &id| bits | (1 << id));
            row[base + 112..base + 114].copy_from_slice(&claimed.to_le_bytes());
        }
        row
    }
}

pub(crate) fn eligible(id: u8, discount: &[u8; 5]) -> bool {
    id != EMPTY && (0..5).all(|c| discount[c] >= NOBLES[id as usize].requirements[c])
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WorldState {
    players: Vec<Player>,
    actor: usize,
    phase: Phase,
    turns: u32,
    final_round: bool,
    bank: [u8; 6],
    board: [u8; 12],
    decks: [Vec<u8>; 3],
    nobles: [u8; 5],
}

impl WorldState {
    pub fn new(n: usize, seed: u64) -> Self {
        assert!((2..=4).contains(&n));
        Self::setup(n, seed)
    }

    pub(crate) fn solo(seed: u64) -> Self {
        Self::setup(1, seed)
    }

    fn setup(n: usize, seed: u64) -> Self {
        let mut rng = Rng(seed);
        let mut decks: [Vec<u8>; 3] = std::array::from_fn(|tier| {
            CARDS
                .iter()
                .enumerate()
                .filter_map(|(id, c)| (c.tier as usize == tier + 1).then_some(id as u8))
                .collect()
        });
        for deck in &mut decks {
            rng.shuffle(deck);
        }
        let board = std::array::from_fn(|i| decks[i / 4].pop().unwrap());
        let mut tiles: Vec<u8> = (0..10).collect();
        rng.shuffle(&mut tiles);
        let mut nobles = [EMPTY; 5];
        for slot in nobles.iter_mut().take(n.max(2) + 1) {
            *slot = tiles.pop().unwrap();
        }
        let mut bank = [bank_size(n); 6];
        bank[5] = 5;
        Self {
            players: vec![Player::default(); n],
            actor: 0,
            phase: Phase::Main,
            turns: 0,
            final_round: false,
            bank,
            board,
            decks,
            nobles,
        }
    }

    pub fn observation(&self) -> ActorObservation {
        ActorObservation {
            actor: self.actor,
            phase: self.phase,
            turns: self.turns,
            final_round: self.final_round,
            bank: self.bank,
            board: self.board,
            deck_counts: std::array::from_fn(|i| self.decks[i].len() as u8),
            nobles: self.nobles,
            players: self
                .players
                .iter()
                .enumerate()
                .map(|(seat, p)| PlayerView {
                    gems: p.gems,
                    bought: p.bought.clone(),
                    nobles: p.nobles.clone(),
                    reserved: p.reserved.map(|r| {
                        r.map(|r| ReserveView {
                            id: (!r.hidden || seat == self.actor).then_some(r.id),
                            tier: CARDS[r.id as usize].tier,
                            hidden: r.hidden,
                        })
                    }),
                })
                .collect(),
        }
    }

    pub fn turns(&self) -> u32 {
        self.turns
    }

    pub fn actor(&self) -> usize {
        self.actor
    }

    pub fn done(&self) -> bool {
        self.phase == Phase::Done
    }

    pub fn scores(&self) -> Vec<u8> {
        self.players
            .iter()
            .map(|p| score(&p.bought, &p.nobles))
            .collect()
    }

    /// Winner shares, or None if the game has not ended.
    pub fn outcome(&self) -> Option<Vec<f64>> {
        if !self.done() {
            return None;
        }
        let best = self
            .players
            .iter()
            .map(|p| (score(&p.bought, &p.nobles), 90 - p.bought.len()))
            .max()
            .unwrap();
        let mut result: Vec<f64> = self
            .players
            .iter()
            .map(|p| {
                if (score(&p.bought, &p.nobles), 90 - p.bought.len()) == best {
                    1.0
                } else {
                    0.0
                }
            })
            .collect();
        let winners: f64 = result.iter().sum();
        for v in &mut result {
            *v /= winners;
        }
        Some(result)
    }

    pub fn step(&mut self, action: u8) -> Result<(), &'static str> {
        if !self.observation().legal_actions().contains(&action) {
            return Err("illegal action");
        }
        self.apply_legal(action);
        Ok(())
    }

    /// Internal hot path: callers must select from the current legal list.
    pub(crate) fn apply_legal(&mut self, action: u8) {
        match self.phase {
            Phase::Main => {
                match action {
                    0..=14 => {
                        let id = if action < 12 {
                            let slot = action as usize;
                            let id = self.board[slot];
                            self.board[slot] = self.decks[slot / 4].pop().unwrap_or(EMPTY);
                            id
                        } else {
                            self.players[self.actor].reserved[(action - 12) as usize]
                                .take()
                                .unwrap()
                                .id
                        };
                        let p = &mut self.players[self.actor];
                        let pay = payment(id, &p.gems, &bonuses(&p.bought)).unwrap();
                        for (c, amount) in pay.into_iter().enumerate() {
                            p.gems[c] -= amount;
                            self.bank[c] += amount;
                        }
                        p.bought.push(id);
                    }
                    15..=29 => {
                        let hidden = action >= 27;
                        let id = if hidden {
                            self.decks[(action - 27) as usize].pop().unwrap()
                        } else {
                            let slot = (action - 15) as usize;
                            let id = self.board[slot];
                            self.board[slot] = self.decks[slot / 4].pop().unwrap_or(EMPTY);
                            id
                        };
                        let p = &mut self.players[self.actor];
                        let slot = p.reserved.iter_mut().find(|r| r.is_none()).unwrap();
                        *slot = Some(Reserved { id, hidden });
                        if self.bank[5] > 0 {
                            self.bank[5] -= 1;
                            p.gems[5] += 1;
                        }
                    }
                    30..=59 => {
                        for (c, amount) in gems_taken(action).into_iter().enumerate() {
                            self.bank[c] -= amount;
                            self.players[self.actor].gems[c] += amount;
                        }
                    }
                    PASS => (),
                    _ => unreachable!(),
                }
                if total(&self.players[self.actor].gems) > 10 {
                    self.phase = Phase::Discard;
                } else {
                    self.check_nobles();
                }
            }
            Phase::Discard => {
                for (c, amount) in DISCARDS[(action - DISCARD_START) as usize]
                    .into_iter()
                    .enumerate()
                {
                    self.players[self.actor].gems[c] -= amount;
                    self.bank[c] += amount;
                }
                self.check_nobles();
            }
            Phase::Noble => {
                self.claim((action - NOBLE_START) as usize);
                self.commit_turn();
            }
            Phase::Done => unreachable!(),
        }
    }

    fn claim(&mut self, slot: usize) {
        self.players[self.actor].nobles.push(self.nobles[slot]);
        self.nobles[slot] = EMPTY;
    }

    fn check_nobles(&mut self) {
        let discount = bonuses(&self.players[self.actor].bought);
        let mut slots = self
            .nobles
            .iter()
            .enumerate()
            .filter_map(|(i, &id)| eligible(id, &discount).then_some(i));
        if let Some(first) = slots.next() {
            if slots.next().is_some() {
                self.phase = Phase::Noble;
                return;
            }
            self.claim(first);
        }
        self.commit_turn();
    }

    fn commit_turn(&mut self) {
        let p = &self.players[self.actor];
        self.final_round |= score(&p.bought, &p.nobles) >= 15;
        self.turns += 1;
        self.actor = (self.actor + 1) % self.players.len();
        self.phase = if self.final_round && self.actor == 0 {
            Phase::Done
        } else {
            Phase::Main
        };
    }

    /// Sample from the actor's information set, not the live environment.
    pub fn determinize(o: &ActorObservation, rng: &mut Rng) -> Self {
        let mut known = [false; 90];
        for id in o.board.into_iter().filter(|&id| id != EMPTY) {
            known[id as usize] = true;
        }
        for p in &o.players {
            for &id in &p.bought {
                known[id as usize] = true;
            }
            for id in p.reserved.iter().flatten().filter_map(|r| r.id) {
                known[id as usize] = true;
            }
        }
        let mut decks: [Vec<u8>; 3] = std::array::from_fn(|tier| {
            CARDS
                .iter()
                .enumerate()
                .filter_map(|(id, c)| {
                    (!known[id] && c.tier as usize == tier + 1).then_some(id as u8)
                })
                .collect()
        });
        for deck in &mut decks {
            rng.shuffle(deck);
        }
        let players = o
            .players
            .iter()
            .map(|p| Player {
                gems: p.gems,
                bought: p.bought.clone(),
                nobles: p.nobles.clone(),
                reserved: p.reserved.map(|r| {
                    r.map(|r| Reserved {
                        id: r
                            .id
                            .unwrap_or_else(|| decks[(r.tier - 1) as usize].pop().unwrap()),
                        hidden: r.hidden,
                    })
                }),
            })
            .collect();
        debug_assert_eq!(o.deck_counts, std::array::from_fn(|i| decks[i].len() as u8));
        Self {
            players,
            actor: o.actor,
            phase: o.phase,
            turns: o.turns,
            final_round: o.final_round,
            bank: o.bank,
            board: o.board,
            decks,
            nobles: o.nobles,
        }
    }

    #[cfg(test)]
    pub(crate) fn tiny_world(o: &ActorObservation, decks: [Vec<u8>; 3], hidden: [u8; 3]) -> Self {
        let players = o
            .players
            .iter()
            .map(|p| Player {
                gems: p.gems,
                bought: p.bought.clone(),
                nobles: p.nobles.clone(),
                reserved: std::array::from_fn(|i| {
                    p.reserved[i].map(|r| Reserved {
                        id: r.id.unwrap_or(hidden[i]),
                        hidden: r.hidden,
                    })
                }),
            })
            .collect();
        Self {
            players,
            decks,
            actor: o.actor,
            phase: o.phase,
            turns: o.turns,
            final_round: o.final_round,
            bank: o.bank,
            board: o.board,
            nobles: o.nobles,
        }
    }

    pub fn check_invariants(&self) {
        let mut counts = [0; 90];
        for (tier, deck) in self.decks.iter().enumerate() {
            for &id in deck {
                assert_eq!(CARDS[id as usize].tier as usize, tier + 1);
                counts[id as usize] += 1;
            }
        }
        for (slot, &id) in self.board.iter().enumerate() {
            if id != EMPTY {
                assert_eq!(CARDS[id as usize].tier as usize, slot / 4 + 1);
                counts[id as usize] += 1;
            } else {
                assert!(self.decks[slot / 4].is_empty());
            }
        }
        let mut gems = self.bank.map(u16::from);
        let mut seen_nobles = [false; 10];
        for &id in &self.nobles {
            if id != EMPTY {
                assert!(!seen_nobles[id as usize]);
                seen_nobles[id as usize] = true;
            }
        }
        for (seat, p) in self.players.iter().enumerate() {
            for &id in &p.bought {
                counts[id as usize] += 1;
            }
            for r in p.reserved.iter().flatten() {
                counts[r.id as usize] += 1;
            }
            for &id in &p.nobles {
                assert!(!seen_nobles[id as usize]);
                seen_nobles[id as usize] = true;
            }
            for (sum, &n) in gems.iter_mut().zip(&p.gems) {
                *sum += u16::from(n);
            }
            if seat != self.actor || self.phase != Phase::Discard {
                assert!(total(&p.gems) <= 10);
            } else {
                assert!((11..=13).contains(&total(&p.gems)));
            }
        }
        assert!(counts.iter().all(|&n| n == 1));
        assert_eq!(
            seen_nobles.iter().filter(|&&x| x).count(),
            self.players.len().max(2) + 1
        );
        let mut initial = [u16::from(bank_size(self.players.len())); 6];
        initial[5] = 5;
        assert_eq!(gems, initial);
        assert_eq!(self.actor, self.turns as usize % self.players.len());
    }
}

fn bank_size(n: usize) -> u8 {
    match n {
        1 | 2 => 4,
        3 => 5,
        4 => 7,
        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests;
