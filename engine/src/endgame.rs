//! Conservative, observation-only certificates for a single remaining round.
use std::cmp::Reverse;

use crate::catalog::{CARDS, NOBLES};
use crate::game::{payment, ActorObservation, Phase, EMPTY};

type Rank = (u16, Reverse<usize>);

fn noble_points(o: &ActorObservation, discount: &[u8; 5]) -> u16 {
    o.nobles
        .iter()
        .filter(|&&id| id != EMPTY)
        .filter(|&&id| {
            NOBLES[id as usize]
                .requirements
                .iter()
                .zip(discount)
                .all(|(&need, &have)| have >= need)
        })
        .map(|&id| u16::from(NOBLES[id as usize].points))
        .max()
        .unwrap_or(0)
}

fn own_rank(o: &ActorObservation, action: u8) -> Rank {
    let p = o.own();
    let mut discount = p.bonuses();
    let mut points = u16::from(p.score());
    let mut count = p.bought.len();
    if o.phase == Phase::Main {
        if let Some(id) = o.buy_id(action) {
            let c = CARDS[id as usize];
            discount[c.bonus as usize] += 1;
            points += u16::from(c.points);
            count += 1;
        }
    }
    // Taking/discarding tokens or reserving does not affect bonuses.
    // All eligible nobles have the same points and at most one is claimed.
    points += if o.phase == Phase::Noble {
        u16::from(NOBLES[o.nobles[(action - 144) as usize] as usize].points)
    } else {
        noble_points(o, &discount)
    };
    (points, Reverse(count))
}

fn opponent_bound(o: &ActorObservation, action: u8) -> Rank {
    let other = &o.players[1];
    let discount = other.bonuses();
    let points = u16::from(other.score());
    let count = other.bought.len();
    let mut known = [false; 90];
    let mut candidates = [false; 90];
    let mut unknown_tiers = [false; 3];
    for (slot, &id) in o.board.iter().enumerate() {
        if id == EMPTY {
            continue;
        }
        known[id as usize] = true;
        let removed =
            o.phase == Phase::Main && (action as usize == slot || action as usize == slot + 15);
        if removed {
            if o.deck_counts[slot / 4] > 0 {
                unknown_tiers[slot / 4] = true;
            }
        } else {
            candidates[id as usize] = true;
        }
    }
    for (seat, p) in o.players.iter().enumerate() {
        for &id in &p.bought {
            known[id as usize] = true;
        }
        for r in p.reserved.iter().flatten() {
            if let Some(id) = r.id {
                known[id as usize] = true;
                if seat == 1 {
                    candidates[id as usize] = true;
                }
            } else if seat == 1 {
                unknown_tiers[(r.tier - 1) as usize] = true;
            }
        }
    }
    // Overapproximate possible refills/hidden reserves, even if mutually
    // incompatible or a noble is taken by us. Never omit a legal response.
    let mut best = (points + noble_points(o, &discount), Reverse(count));
    for (id, c) in CARDS.iter().enumerate() {
        if !(candidates[id] || (!known[id] && unknown_tiers[(c.tier - 1) as usize]))
            || payment(id as u8, &other.gems, &discount).is_none()
        {
            continue;
        }
        let mut after = discount;
        after[c.bonus as usize] += 1;
        best = best.max((
            points + u16::from(c.points) + noble_points(o, &after),
            Reverse(count + 1),
        ));
    }
    best
}

/// Some(action) proves a unique win against every compatible hidden world
/// and opponent response; None is Unknown, not a claim of defeat.
pub fn proven_win(o: &ActorObservation) -> Option<u8> {
    if o.players.len() != 2 || o.phase == Phase::Done || (!o.final_round && o.own().score() < 7) {
        return None;
    }
    for action in o.legal_actions() {
        let rank = own_rank(o, action);
        if !o.final_round && rank.0 < 15 {
            continue;
        }
        let other = if o.actor == 1 {
            let p = &o.players[0];
            (u16::from(p.score()), Reverse(p.bought.len()))
        } else {
            opponent_bound(o, action)
        };
        if rank > other {
            return Some(action);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::{PlayerView, ReserveView, WorldState};

    fn player(bought: Vec<u8>, gems: [u8; 6]) -> PlayerView {
        PlayerView {
            bought,
            gems,
            nobles: vec![],
            reserved: [None; 3],
        }
    }

    fn fixture(actor: usize) -> ActorObservation {
        // Reduced inventory isolates the final round; real catalog and engine
        // transitions are used by the oracle. Two possible tier-3 refills.
        let mut o = WorldState::new(2, 42).observation();
        o.actor = actor;
        o.turns = 30 + actor as u32;
        o.final_round = actor == 1;
        o.board = [EMPTY; 12];
        o.board[8] = 71; // four points, black cost seven
        o.deck_counts = [0, 0, 0];
        o.nobles = [EMPTY; 5];
        o.bank = [0; 6];
        o.players = vec![
            player(vec![73, 77, 70, 40, 32, 33], [0, 0, 0, 0, 2, 3]), // 14 points
            player(vec![81, 85, 86], [0, 0, 0, 0, 0, 0]),             // 13 points
        ];
        o
    }

    // Exact complete-turn oracle over a tiny explicitly enumerated set
    // of worlds. Own follow-up choices must not depend on hidden IDs.
    fn all_responses_win(world: &WorldState, actor: usize) -> bool {
        if let Some(outcome) = world.outcome() {
            return outcome[actor] == 1.0;
        }
        if world.turns() > 32 {
            return false;
        }
        let obs = world.observation();
        // For this fixture, enumerate ALL followups, even ours, a stricter
        // condition than existence of one correct observation-based choice.
        obs.legal_actions().into_iter().all(|a| {
            let mut next = world.clone();
            next.apply_legal(a);
            all_responses_win(&next, actor)
        })
    }

    fn verify(o: &ActorObservation, worlds: &[WorldState]) {
        if let Some(a) = proven_win(o) {
            for world in worlds {
                assert_eq!(world.observation(), *o);
                let mut next = world.clone();
                next.apply_legal(a);
                assert!(all_responses_win(&next, o.actor), "false certificate {a}");
            }
        }
    }

    #[test]
    fn last_seat_tiebreak_and_noble() {
        let mut o = fixture(1);
        o.players[1].gems = [0, 0, 0, 0, 4, 3];
        assert_eq!(proven_win(&o), Some(8));
        verify(
            &o,
            &[WorldState::tiny_world(
                &o,
                [vec![], vec![], vec![]],
                [EMPTY; 3],
            )],
        );
        // Equal points with fewer cards wins; exact equal rank is not a win.
        o.board[8] = EMPTY;
        o.players[1].bought = vec![81, 85, 73, 40]; // 16 points
        o.players[0].bought = vec![77, 89, 70, 41, 46, 47]; // 16
        assert!(proven_win(&o).is_some());
        verify(
            &o,
            &[WorldState::tiny_world(
                &o,
                [vec![], vec![], vec![]],
                [EMPTY; 3],
            )],
        );
        o.players[0].bought = vec![77, 89, 79, 42]; // 16, same count
        assert_eq!(proven_win(&o), None);
        // Explicit noble phase; exactly one of multiple nobles may be taken.
        let mut o = fixture(1);
        o.phase = Phase::Noble;
        o.players[1].bought = vec![0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 81, 85, 86];
        o.nobles = [4, 7, 9, EMPTY, EMPTY];
        assert!(proven_win(&o).is_some());
        verify(
            &o,
            &[WorldState::tiny_world(
                &o,
                [vec![], vec![], vec![]],
                [EMPTY; 3],
            )],
        );
    }

    #[test]
    fn first_seat_refill_and_blind_reserve_counterplay() {
        let mut o = fixture(0);
        assert_eq!(proven_win(&o), Some(8));
        verify(
            &o,
            &[WorldState::tiny_world(
                &o,
                [vec![], vec![], vec![]],
                [EMPTY; 3],
            )],
        );
        // Opponent has 14 points and can purchase a 5-point refill.
        o.players[1].bought = vec![81, 85, 86, 41];
        o.players[1].gems = [0, 0, 0, 4, 2, 2];
        o.deck_counts[2] = 2;
        assert_eq!(proven_win(&o), None);
        let worlds = [vec![74, 89], vec![89, 74]]
            .map(|d| WorldState::tiny_world(&o, [vec![], vec![], d], [EMPTY; 3]));
        verify(&o, &worlds);
        assert!(worlds.iter().any(|w| {
            let mut next = w.clone();
            next.apply_legal(8);
            !all_responses_win(&next, 0)
        }));
        o.deck_counts[2] = 0;
        o.players[1].reserved[0] = Some(ReserveView {
            id: None,
            tier: 3,
            hidden: true,
        });
        assert_eq!(proven_win(&o), None);
        let worlds = [74, 89]
            .map(|id| WorldState::tiny_world(&o, [vec![], vec![], vec![]], [id, EMPTY, EMPTY]));
        verify(&o, &worlds);
        assert!(worlds.iter().any(|w| {
            let mut next = w.clone();
            next.apply_legal(8);
            !all_responses_win(&next, 0)
        }));
    }

    #[test]
    fn fifteen_is_not_necessarily_a_win_and_discard_is_certified() {
        let mut o = fixture(0);
        o.board[0] = 7;
        o.players[0].gems = [0, 0, 4, 0, 0, 0];
        o.players[1].bought = vec![81, 85, 86, 41];
        o.players[1].gems = [0, 0, 0, 0, 4, 3];
        assert_eq!(own_rank(&o, 0).0, 15);
        assert_eq!(proven_win(&o), None);
        let mut w = WorldState::tiny_world(&o, [vec![], vec![], vec![]], [EMPTY; 3]);
        w.apply_legal(0);
        assert!(!all_responses_win(&w, 0));

        let mut o = fixture(1);
        o.phase = Phase::Discard;
        o.players[1].bought = vec![81, 85, 86, 75];
        o.players[1].gems = [2, 2, 2, 2, 2, 1];
        assert!(proven_win(&o).is_some());
        verify(
            &o,
            &[WorldState::tiny_world(
                &o,
                [vec![], vec![], vec![]],
                [EMPTY; 3],
            )],
        );
    }
}
