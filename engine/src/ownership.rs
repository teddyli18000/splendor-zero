//! Training-only public first-departure targets over four complete turns.
use crate::actions::gems_taken;
use crate::catalog::CARDS;
use crate::game::{eligible, EMPTY, OBS_SIZE};

pub const LABELS: usize = 17;
pub const CARD_NONE: u8 = 8;
pub const NOBLE_NONE: u8 = 4;

// Mirror the point at which the engine calls check_nobles, using only
// the deterministic public consequences of a legal action. A purchase
// cannot increase the hand size; a reserve may add gold, a take adds gems.
fn auto_claim(row: &[u8; OBS_SIZE], action: u8) -> Option<u8> {
    let base = 34 + 115 * row[1] as usize;
    let mut discount: [u8; 5] = row[base + 6..base + 11].try_into().unwrap();
    match row[2] {
        0 => {
            let held: u16 = row[base..base + 6].iter().map(|&x| u16::from(x)).sum();
            match action {
                0..=14 => {
                    let id = if action < 12 {
                        row[22 + action as usize]
                    } else {
                        row[base + 103 + 3 * (action - 12) as usize]
                    };
                    discount[CARDS[id as usize].bonus as usize] += 1;
                }
                15..=29 if held + u16::from(row[13] > 0) > 10 => return None,
                30..=59
                    if held
                        + gems_taken(action)
                            .iter()
                            .map(|&x| u16::from(x))
                            .sum::<u16>()
                        > 10 =>
                {
                    return None
                }
                _ => (),
            }
        }
        1 => (), // A legal discard finishes the overflow phase.
        _ => return None,
    }
    let mut ids = row[17..22]
        .iter()
        .copied()
        .filter(|&id| eligible(id, &discount));
    let first = ids.next()?;
    ids.next().is_none().then_some(first)
}

/// Each row is the observation immediately before its action. The horizon
/// includes the current turn and the next three, regardless of microsteps.
pub fn labels(
    rows: impl DoubleEndedIterator<Item = ([u8; OBS_SIZE], u8)> + ExactSizeIterator,
) -> Vec<[u8; LABELS]> {
    let mut result = vec![[EMPTY; LABELS]; rows.len()];
    let mut cards = [None; 90];
    let mut nobles = [None; 10];
    for (i, (row, action)) in rows.enumerate().rev() {
        let turn = u32::from_le_bytes(row[4..8].try_into().unwrap());
        let actor = row[1];
        let players = row[0];
        // Register the action before computing targets: current event counts.
        match action {
            0..=11 => cards[row[22 + action as usize] as usize] = Some((turn, actor, 0)),
            15..=26 => cards[row[22 + (action - 15) as usize] as usize] = Some((turn, actor, 4)),
            144..=148 => nobles[row[17 + (action - 144) as usize] as usize] = Some((turn, actor)),
            _ => (),
        }
        if let Some(id) = auto_claim(&row, action) {
            nobles[id as usize] = Some((turn, actor));
        }
        let relative = |seat| (seat + players - actor) % players;
        for (slot, &id) in row[22..34].iter().enumerate() {
            if id != EMPTY {
                result[i][slot] = cards[id as usize]
                    .filter(|(t, _, _)| *t - turn < 4)
                    .map_or(CARD_NONE, |(_, seat, kind)| relative(seat) + kind);
            }
        }
        for (slot, &id) in row[17..22].iter().enumerate() {
            if id != EMPTY {
                result[i][12 + slot] = nobles[id as usize]
                    .filter(|(t, _)| *t - turn < 4)
                    .map_or(NOBLE_NONE, |(_, seat)| relative(seat));
            }
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(turn: u32, actor: u8, card: u8) -> [u8; OBS_SIZE] {
        let mut row = [0; OBS_SIZE];
        row[0] = 3;
        row[1] = actor;
        row[4..8].copy_from_slice(&turn.to_le_bytes());
        row[17..34].fill(EMPTY);
        row[22] = card;
        row[17] = 1;
        row
    }

    #[test]
    fn identity_horizon_and_relative_seats() {
        let rows = vec![
            (row(0, 0, 2), 60),
            (row(1, 1, 2), 15),
            (row(1, 1, 3), 61),
            (row(1, 1, 3), 144),
            (row(4, 1, 3), 0),
        ];
        let result = labels(rows.into_iter());
        assert_eq!(result[0][0], 5); // seat 1 reserves card 2
        assert_eq!(result[1][0], 4); // own reserve
        assert_eq!(result[2][0], 0); // own purchase of different card in same slot
        assert_eq!(result[0][12], 1);
        assert_eq!(result[2][12], 0);
        assert_eq!(result[0][1], EMPTY);
        let result = labels(vec![(row(0, 0, 3), 60), (row(4, 1, 3), 0)].into_iter());
        assert_eq!(result[0][0], CARD_NONE);
    }

    #[test]
    fn automatic_noble_after_buy_and_discard_matches_engine() {
        use crate::game::{Phase, ReserveView, WorldState};

        let mut o = WorldState::new(2, 42).observation();
        o.actor = 1;
        o.turns = 5;
        o.board = [EMPTY; 12];
        o.board[0] = 24;
        o.deck_counts = [0; 3];
        o.nobles = [0, EMPTY, EMPTY, EMPTY, EMPTY];
        o.players[1].bought = vec![25, 26, 27, 32, 33, 34, 35];
        o.players[1].gems = [0, 2, 1, 0, 0, 0];

        // Normal purchase and purchase of own reserved card both reach
        // four red/four black, automatically claiming noble 0.
        for action in [0, 12] {
            let mut obs = o.clone();
            if action == 12 {
                obs.board[0] = EMPTY;
                obs.players[1].reserved[0] = Some(ReserveView {
                    id: Some(24),
                    tier: 1,
                    hidden: true,
                });
            }
            let mut world = WorldState::tiny_world(&obs, [vec![], vec![], vec![]], [EMPTY; 3]);
            assert!(obs.legal_actions().contains(&action));
            let before = world.observation().encode();
            world.apply_legal(action);
            let after = world.observation();
            assert_eq!(after.nobles[0], EMPTY);
            assert_eq!(after.turns, obs.turns + 1);
            assert_eq!(labels([(before, action)].into_iter())[0][12], 0);

            let mut previous = before;
            previous[1] = 0;
            previous[4..8].copy_from_slice(&4u32.to_le_bytes());
            assert_eq!(
                labels([(previous, 60), (before, action)].into_iter())[0][12],
                1
            );
        }

        // An already-qualified actor overflows on a take; the noble is
        // claimed only after the mandatory discard, not before it.
        o.players[1].bought.push(24);
        o.board[0] = EMPTY;
        o.players[1].gems = [2, 2, 2, 2, 2, 0];
        o.bank = [2, 2, 2, 2, 2, 5];
        let mut world = WorldState::tiny_world(&o, [vec![], vec![], vec![]], [EMPTY; 3]);
        let before = world.observation().encode();
        let take = 45;
        assert!(o.legal_actions().contains(&take));
        world.apply_legal(take);
        let discard = world.observation();
        assert_eq!(discard.phase, Phase::Discard);
        assert_eq!(discard.nobles[0], 0);
        let action = discard.legal_actions()[0];
        let row = discard.encode();
        assert_eq!(auto_claim(&before, take), None);
        world.apply_legal(action);
        assert_eq!(world.observation().nobles[0], EMPTY);
        let result = labels([(before, take), (row, action)].into_iter());
        assert_eq!(result[0][12], 0);
        assert_eq!(result[1][12], 0);

        // Multiple eligible nobles still require the explicit choice.
        o.players[1].bought.extend([16, 17, 18]);
        o.nobles[1] = 1;
        o.players[1].gems = [0; 6];
        let mut world = WorldState::tiny_world(&o, [vec![], vec![], vec![]], [EMPTY; 3]);
        let before = world.observation().encode();
        world.apply_legal(take);
        let choice = world.observation();
        assert_eq!(choice.phase, Phase::Noble);
        assert_eq!(auto_claim(&before, take), None);
        world.apply_legal(145);
        assert_eq!(world.observation().nobles[1], EMPTY);
        let result = labels([(before, take), (choice.encode(), 145)].into_iter());
        assert_eq!(&result[0][12..14], &[NOBLE_NONE, 0]);
    }
}
