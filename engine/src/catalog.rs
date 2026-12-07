//! Classic base-game inventory. Array indices are stable zero-based IDs.
//! Colors: white, blue, green, red, black (gold is not a card color).

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Card {
    pub tier: u8,
    pub bonus: u8,
    pub points: u8,
    pub cost: [u8; 5],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Noble {
    pub points: u8,
    pub requirements: [u8; 5],
}

const fn card(tier: u8, bonus: u8, points: u8, cost: [u8; 5]) -> Card {
    Card {
        tier,
        bonus,
        points,
        cost,
    }
}

const fn noble(points: u8, requirements: [u8; 5]) -> Noble {
    Noble {
        points,
        requirements,
    }
}

pub const CARDS: [Card; 90] = [
    card(1, 0, 0, [0, 0, 0, 2, 1]),
    card(1, 0, 0, [0, 1, 1, 1, 1]),
    card(1, 0, 0, [0, 1, 2, 1, 1]),
    card(1, 0, 0, [0, 2, 0, 0, 2]),
    card(1, 0, 0, [0, 2, 2, 0, 1]),
    card(1, 0, 0, [0, 3, 0, 0, 0]),
    card(1, 0, 0, [3, 1, 0, 0, 1]),
    card(1, 0, 1, [0, 0, 4, 0, 0]),
    card(1, 1, 0, [0, 0, 0, 0, 3]),
    card(1, 1, 0, [0, 0, 2, 0, 2]),
    card(1, 1, 0, [0, 1, 3, 1, 0]),
    card(1, 1, 0, [1, 0, 0, 0, 2]),
    card(1, 1, 0, [1, 0, 1, 1, 1]),
    card(1, 1, 0, [1, 0, 1, 2, 1]),
    card(1, 1, 0, [1, 0, 2, 2, 0]),
    card(1, 1, 1, [0, 0, 0, 4, 0]),
    card(1, 2, 0, [0, 0, 0, 3, 0]),
    card(1, 2, 0, [0, 1, 0, 2, 2]),
    card(1, 2, 0, [0, 2, 0, 2, 0]),
    card(1, 2, 0, [1, 1, 0, 1, 1]),
    card(1, 2, 0, [1, 1, 0, 1, 2]),
    card(1, 2, 0, [1, 3, 1, 0, 0]),
    card(1, 2, 0, [2, 1, 0, 0, 0]),
    card(1, 2, 1, [0, 0, 0, 0, 4]),
    card(1, 3, 0, [0, 2, 1, 0, 0]),
    card(1, 3, 0, [1, 0, 0, 1, 3]),
    card(1, 3, 0, [1, 1, 1, 0, 1]),
    card(1, 3, 0, [2, 0, 0, 2, 0]),
    card(1, 3, 0, [2, 0, 1, 0, 2]),
    card(1, 3, 0, [2, 1, 1, 0, 1]),
    card(1, 3, 0, [3, 0, 0, 0, 0]),
    card(1, 3, 1, [4, 0, 0, 0, 0]),
    card(1, 4, 0, [0, 0, 1, 3, 1]),
    card(1, 4, 0, [0, 0, 2, 1, 0]),
    card(1, 4, 0, [0, 0, 3, 0, 0]),
    card(1, 4, 0, [1, 1, 1, 1, 0]),
    card(1, 4, 0, [1, 2, 1, 1, 0]),
    card(1, 4, 0, [2, 0, 2, 0, 0]),
    card(1, 4, 0, [2, 2, 0, 1, 0]),
    card(1, 4, 1, [0, 4, 0, 0, 0]),
    card(2, 0, 1, [0, 0, 3, 2, 2]),
    card(2, 0, 1, [2, 3, 0, 3, 0]),
    card(2, 0, 2, [0, 0, 0, 5, 0]),
    card(2, 0, 2, [0, 0, 0, 5, 3]),
    card(2, 0, 2, [0, 0, 1, 4, 2]),
    card(2, 0, 3, [6, 0, 0, 0, 0]),
    card(2, 1, 1, [0, 2, 2, 3, 0]),
    card(2, 1, 1, [0, 2, 3, 0, 3]),
    card(2, 1, 2, [0, 5, 0, 0, 0]),
    card(2, 1, 2, [2, 0, 0, 1, 4]),
    card(2, 1, 2, [5, 3, 0, 0, 0]),
    card(2, 1, 3, [0, 6, 0, 0, 0]),
    card(2, 2, 1, [2, 3, 0, 0, 2]),
    card(2, 2, 1, [3, 0, 2, 3, 0]),
    card(2, 2, 2, [0, 0, 5, 0, 0]),
    card(2, 2, 2, [0, 5, 3, 0, 0]),
    card(2, 2, 2, [4, 2, 0, 0, 1]),
    card(2, 2, 3, [0, 0, 6, 0, 0]),
    card(2, 3, 1, [0, 3, 0, 2, 3]),
    card(2, 3, 1, [2, 0, 0, 2, 3]),
    card(2, 3, 2, [0, 0, 0, 0, 5]),
    card(2, 3, 2, [1, 4, 2, 0, 0]),
    card(2, 3, 2, [3, 0, 0, 0, 5]),
    card(2, 3, 3, [0, 0, 0, 6, 0]),
    card(2, 4, 1, [3, 0, 3, 0, 2]),
    card(2, 4, 1, [3, 2, 2, 0, 0]),
    card(2, 4, 2, [0, 0, 5, 3, 0]),
    card(2, 4, 2, [0, 1, 4, 2, 0]),
    card(2, 4, 2, [5, 0, 0, 0, 0]),
    card(2, 4, 3, [0, 0, 0, 0, 6]),
    card(3, 0, 3, [0, 3, 3, 5, 3]),
    card(3, 0, 4, [0, 0, 0, 0, 7]),
    card(3, 0, 4, [3, 0, 0, 3, 6]),
    card(3, 0, 5, [3, 0, 0, 0, 7]),
    card(3, 1, 3, [3, 0, 3, 3, 5]),
    card(3, 1, 4, [6, 3, 0, 0, 3]),
    card(3, 1, 4, [7, 0, 0, 0, 0]),
    card(3, 1, 5, [7, 3, 0, 0, 0]),
    card(3, 2, 3, [5, 3, 0, 3, 3]),
    card(3, 2, 4, [0, 7, 0, 0, 0]),
    card(3, 2, 4, [3, 6, 3, 0, 0]),
    card(3, 2, 5, [0, 7, 3, 0, 0]),
    card(3, 3, 3, [3, 5, 3, 0, 3]),
    card(3, 3, 4, [0, 0, 7, 0, 0]),
    card(3, 3, 4, [0, 3, 6, 3, 0]),
    card(3, 3, 5, [0, 0, 7, 3, 0]),
    card(3, 4, 3, [3, 3, 5, 3, 0]),
    card(3, 4, 4, [0, 0, 0, 7, 0]),
    card(3, 4, 4, [0, 0, 3, 6, 3]),
    card(3, 4, 5, [0, 0, 0, 7, 3]),
];

pub const NOBLES: [Noble; 10] = [
    noble(3, [0, 0, 0, 4, 4]),
    noble(3, [0, 0, 3, 3, 3]),
    noble(3, [0, 0, 4, 4, 0]),
    noble(3, [0, 3, 3, 3, 0]),
    noble(3, [0, 4, 4, 0, 0]),
    noble(3, [3, 0, 0, 3, 3]),
    noble(3, [3, 3, 0, 0, 3]),
    noble(3, [3, 3, 3, 0, 0]),
    noble(3, [4, 0, 0, 0, 4]),
    noble(3, [4, 4, 0, 0, 0]),
];

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn inventory_is_complete() {
        assert_eq!(CARDS.iter().collect::<HashSet<_>>().len(), 90);
        assert_eq!(NOBLES.iter().collect::<HashSet<_>>().len(), 10);
        for (tier, count) in [(1, 8), (2, 6), (3, 4)] {
            for bonus in 0..5 {
                assert_eq!(
                    CARDS
                        .iter()
                        .filter(|c| c.tier == tier && c.bonus == bonus)
                        .count(),
                    count
                );
            }
        }
        assert!(NOBLES.iter().all(|n| n.points == 3));
    }
}
