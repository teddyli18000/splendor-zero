//! Training-only public first-departure targets over four complete turns.
use crate::game::{EMPTY, OBS_SIZE};

pub const LABELS: usize = 17;
pub const CARD_NONE: u8 = 8;
pub const NOBLE_NONE: u8 = 4;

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
}
