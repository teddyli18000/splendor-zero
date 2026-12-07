use super::*;
use crate::bots::rollout_action;
use std::collections::HashSet;

fn transfer(w: &mut WorldState, seat: usize, gems: [u8; 6]) {
    for (c, n) in gems.into_iter().enumerate() {
        w.bank[c] -= n;
        w.players[seat].gems[c] += n;
    }
}

fn discard_id(gems: [u8; 6]) -> u8 {
    DISCARD_START + DISCARDS.iter().position(|d| *d == gems).unwrap() as u8
}

fn own_card(w: &mut WorldState, seat: usize, id: u8) {
    let tier = (CARDS[id as usize].tier - 1) as usize;
    if let Some(i) = w.decks[tier].iter().position(|&x| x == id) {
        w.decks[tier].remove(i);
    } else {
        let i = w.board.iter().position(|&x| x == id).unwrap();
        w.board[i] = w.decks[tier].pop().unwrap_or(EMPTY);
    }
    w.players[seat].bought.push(id);
}

#[test]
fn setup_and_determinism() {
    for n in 2..=4 {
        let w = WorldState::new(n, 17);
        assert_eq!(w, WorldState::new(n, 17));
        assert_ne!(w.board, WorldState::new(n, 18).board);
        assert_eq!(w.observation().deck_counts, [36, 26, 16]);
        assert_eq!(w.nobles.iter().filter(|&&id| id != EMPTY).count(), n + 1);
        w.check_invariants();
    }
}

#[test]
fn action_encoding() {
    assert_eq!(DISCARDS.iter().collect::<HashSet<_>>().len(), 83);
    assert_eq!(TAKES.iter().collect::<HashSet<_>>().len(), 25);
    for (n, expected) in [(1, 6), (2, 21), (3, 56)] {
        assert_eq!(DISCARDS.iter().filter(|d| total(d) == n).count(), expected);
    }
}

#[test]
fn taking_and_gold_discard_and_newly_taken_gems() {
    let mut w = WorldState::new(2, 0);
    transfer(&mut w, 0, [1, 1, 1, 1, 1, 5]);
    let action = 30 + TAKES.iter().position(|x| *x == [1, 1, 1, 0, 0, 0]).unwrap() as u8;
    assert!(!w.observation().legal_actions().contains(&55));
    w.step(action).unwrap();
    assert_eq!(w.phase, Phase::Discard);
    assert_eq!(w.turns, 0);
    assert_eq!(w.actor, 0);
    w.check_invariants();
    assert!(w.step(discard_id([0, 0, 0, 0, 0, 1])).is_err());
    w.step(discard_id([1, 1, 0, 0, 0, 1])).unwrap();
    assert_eq!(w.players[0].gems, [1, 1, 2, 1, 1, 4]);
    assert_eq!(w.actor, 1);
    assert_eq!(w.turns, 1);
    w.check_invariants();
}

#[test]
fn take_fewer_only_when_supply_short_and_two_same_threshold() {
    let mut w = WorldState::new(2, 0);
    assert!(w.observation().legal_actions().contains(&55));
    assert!(!w.observation().legal_actions().contains(&30));
    transfer(&mut w, 0, [0, 4, 4, 0, 0, 0]);
    transfer(&mut w, 1, [0, 0, 0, 4, 0, 0]);
    let actions = w.observation().legal_actions();
    let two = 30 + TAKES.iter().position(|x| *x == [1, 0, 0, 0, 1, 0]).unwrap() as u8;
    assert!(actions.contains(&two));
    assert!(!actions.contains(&30));
    assert!(!actions.contains(&56));
    w.step(two).unwrap();
    w.check_invariants();
}

#[test]
fn reserve_reveal_and_observation_boundary() {
    let mut w = WorldState::new(2, 25);
    transfer(&mut w, 0, [2, 2, 2, 2, 2, 0]);
    let hidden = *w.decks[0].last().unwrap();
    w.step(27).unwrap();
    let own = w.observation();
    assert_eq!(own.phase, Phase::Discard);
    assert_eq!(own.own().reserved[0].unwrap().id, Some(hidden));
    w.step(discard_id([0, 0, 0, 0, 0, 1])).unwrap();
    let rival = w.observation();
    assert_eq!(
        rival.players[0].reserved[0],
        Some(ReserveView {
            id: None,
            tier: 1,
            hidden: true
        })
    );
    let mut alternative = w.clone();
    let id = alternative.decks[0][0];
    alternative.decks[0][0] = hidden;
    alternative.players[0].reserved[0].as_mut().unwrap().id = id;
    assert_eq!(rival, alternative.observation());
    assert_eq!(rival.encode(), alternative.observation().encode());
    assert_eq!(rival.mask(), alternative.observation().mask());
    let mut rng = Rng(99);
    for _ in 0..64 {
        let sample = WorldState::determinize(&rival, &mut rng);
        assert_eq!(sample.observation(), rival);
        sample.check_invariants();
    }
    let old = w.board[0];
    let replacement = *w.decks[0].last().unwrap();
    w.step(15).unwrap();
    assert_eq!(w.board[0], replacement);
    assert_eq!(
        w.observation().players[1].reserved[0].unwrap().id,
        Some(old)
    );
    w.check_invariants();
}

#[test]
fn reserve_without_gold_and_capacity() {
    let mut w = WorldState::new(2, 9);
    transfer(&mut w, 1, [0, 0, 0, 0, 0, 5]);
    for _ in 0..3 {
        w.step(27).unwrap();
        assert_eq!(w.players[0].gems[5], 0);
        let action = w
            .observation()
            .legal_actions()
            .into_iter()
            .find(|a| (30..60).contains(a))
            .unwrap();
        w.step(action).unwrap();
        if w.phase == Phase::Discard {
            w.step(w.observation().legal_actions()[0]).unwrap();
        }
    }
    assert!(w
        .observation()
        .legal_actions()
        .iter()
        .all(|a| !(15..30).contains(a)));
    w.check_invariants();
}

#[test]
fn payment_discounts_and_gold_and_buy_replacement() {
    let mut w = WorldState::new(2, 10);
    let id = w.board[0];
    let cost = CARDS[id as usize].cost;
    let mut hand = [0; 6];
    hand[..5].copy_from_slice(&cost);
    let c = cost.iter().position(|&n| n > 0).unwrap();
    hand[c] -= 1;
    hand[5] = 1;
    transfer(&mut w, 0, hand);
    assert_eq!(payment(id, &hand, &[0; 5]), Some(hand));
    assert!(payment(id, &[0; 6], &[0; 5]).is_none());
    assert_eq!(payment(id, &[0; 6], &cost), Some([0; 6]));
    let replacement = *w.decks[0].last().unwrap();
    w.step(0).unwrap();
    assert_eq!(w.board[0], replacement);
    assert_eq!(w.players[0].bought, vec![id]);
    assert_eq!(w.players[0].gems, [0; 6]);
    w.check_invariants();
}

#[test]
fn depleted_deck_and_buy_reserved() {
    let mut w = WorldState::new(2, 11);
    // Move the rest of tier one into an existing purchase pile.
    w.players[1].bought.append(&mut w.decks[0]);
    let id = w.board[0];
    w.step(15).unwrap();
    assert_eq!(w.board[0], EMPTY);
    assert!(!w.observation().legal_actions().contains(&27));
    // Give seat zero sufficient discounts using other tiers.
    let cost = CARDS[id as usize].cost;
    for (c, n) in cost.into_iter().enumerate() {
        let ids: Vec<_> = CARDS
            .iter()
            .enumerate()
            .filter(|(_, card)| card.tier > 1 && card.bonus as usize == c)
            .take(n as usize)
            .map(|(i, _)| i as u8)
            .collect();
        for id in ids {
            own_card(&mut w, 0, id);
        }
    }
    // Test fixture may already make player 1 eligible for nobles, so set the
    // actor explicitly at the next turn before testing the reserved purchase.
    w.actor = 0;
    w.turns = 2;
    w.phase = Phase::Main;
    w.step(12).unwrap();
    assert!(w.players[0].reserved[0].is_none());
    assert!(w.players[0].bought.contains(&id));
    w.check_invariants();
}

#[test]
fn nobles_at_every_turn_and_one_choice_then_next_turn() {
    let mut w = WorldState::new(2, 32);
    w.nobles = [0, 1, 2, EMPTY, EMPTY];
    for c in 0..5 {
        let ids: Vec<_> = CARDS
            .iter()
            .enumerate()
            .filter(|(_, card)| card.tier == 1 && card.points == 0 && card.bonus as usize == c)
            .take(4)
            .map(|(id, _)| id as u8)
            .collect();
        for id in ids {
            own_card(&mut w, 0, id);
        }
    }
    w.step(55).unwrap();
    assert_eq!(w.phase, Phase::Noble);
    assert_eq!(w.turns, 0);
    w.step(144).unwrap();
    assert_eq!(w.players[0].nobles, vec![0]);
    let a = w
        .observation()
        .legal_actions()
        .into_iter()
        .find(|a| (30..60).contains(a))
        .unwrap();
    w.step(a).unwrap();
    let a = w
        .observation()
        .legal_actions()
        .into_iter()
        .find(|a| (30..60).contains(a))
        .unwrap();
    w.step(a).unwrap();
    assert_eq!(w.phase, Phase::Noble);
    w.step(145).unwrap();
    assert_eq!(w.players[0].nobles, vec![0, 1]);
    w.check_invariants();
}

#[test]
fn final_round_and_fewest_cards_and_draw() {
    let mut w = WorldState::new(3, 33);
    // Reach 15 with three 5-point cards.
    let ids: Vec<_> = CARDS
        .iter()
        .enumerate()
        .filter(|(_, c)| c.points == 5)
        .map(|(i, _)| i as u8)
        .collect();
    for &id in &ids[..3] {
        own_card(&mut w, 0, id);
    }
    w.step(55).unwrap();
    assert!(w.final_round && !w.done());
    assert_eq!(w.turns, 1);
    for _ in 0..2 {
        let a = w
            .observation()
            .legal_actions()
            .into_iter()
            .find(|a| (30..60).contains(a))
            .unwrap();
        w.step(a).unwrap();
    }
    assert!(w.done());
    assert_eq!(w.turns, 3);
    assert!(w.observation().legal_actions().is_empty());
    assert_eq!(w.outcome().unwrap(), vec![1.0, 0.0, 0.0]);
    // Independent terminal tie fixtures (scores and card counts only).
    w.players[1].bought = w.players[0].bought.clone();
    assert_eq!(w.outcome().unwrap(), vec![0.5, 0.5, 0.0]);
    w.players[1].bought.push(0);
    assert_eq!(w.outcome().unwrap(), vec![1.0, 0.0, 0.0]);
}

#[test]
fn random_legal_games() {
    let games: u64 = std::env::var("SPLENDOR_FUZZ_GAMES")
        .ok()
        .map(|s| s.parse().unwrap())
        .unwrap_or(1000);
    let mut truncated = 0;
    let mut decisions = 0;
    let mut completed = 0;
    let mut seed = 0;
    while completed < games {
        assert!(seed < games + 100, "too many nonterminating fuzz games");
        let mut w = WorldState::new(2 + (seed % 3) as usize, seed);
        let mut rng = Rng(seed ^ 0x1234);
        while !w.done() && w.turns() < 1000 {
            w.check_invariants();
            let obs = w.observation();
            let mask = obs.mask();
            let action = rollout_action(&obs, &mut rng);
            assert_eq!(mask[action as usize], 1);
            if let Some(invalid) = (0..ACTION_COUNT).find(|&a| mask[a] == 0) {
                let before = w.clone();
                assert!(w.step(invalid as u8).is_err());
                assert_eq!(w, before);
            }
            w.step(action).unwrap();
            decisions += 1;
        }
        w.check_invariants();
        if w.done() {
            completed += 1;
        } else {
            assert!(w.outcome().is_none());
            truncated += 1;
        }
        seed += 1;
    }
    println!("fuzz: {completed} completed, {decisions} decisions, {truncated} truncated");
}
