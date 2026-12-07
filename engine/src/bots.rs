//! Observation-only tempo heuristic and multi-observer information-set MCTS.

use std::collections::HashMap;

use crate::actions::{gems_taken, DISCARDS, DISCARD_START, NOBLE_START};
use crate::catalog::{CARDS, NOBLES};
use crate::game::{total, ActorObservation, PlayerView, WorldState, EMPTY};
use crate::rng::Rng;

fn deficit(id: u8, p: &PlayerView, gems: &[u8; 6]) -> u8 {
    let discount = p.bonuses();
    let missing: u8 = (0..5)
        .map(|c| CARDS[id as usize].cost[c].saturating_sub(discount[c] + gems[c]))
        .sum();
    missing.saturating_sub(gems[5])
}

fn targets(o: &ActorObservation) -> Vec<u8> {
    o.board
        .iter()
        .copied()
        .filter(|&id| id != EMPTY)
        .chain(o.own().reserved.iter().flatten().filter_map(|r| r.id))
        .collect()
}

fn value_of_card(o: &ActorObservation, id: u8) -> f64 {
    let p = o.own();
    let card = CARDS[id as usize];
    let bonus = card.bonus as usize;
    let discounts = p.bonuses();
    let noble_gain = o
        .nobles
        .iter()
        .copied()
        .filter(|&n| n != EMPTY)
        .map(|n| {
            let req = NOBLES[n as usize].requirements;
            let missing: u8 = (0..5).map(|c| req[c].saturating_sub(discounts[c])).sum();
            if discounts[bonus] < req[bonus] {
                3.0 / f64::from(missing.max(1))
            } else {
                0.0
            }
        })
        .fold(0.0, f64::max);
    let engine = if p.bought.len() < 8 { 2.5 } else { 0.8 };
    1.0 + f64::from(card.points) * 2.0 + engine + noble_gain
}

fn potential(o: &ActorObservation, gems: &[u8; 6], cards: &[(u8, f64)]) -> f64 {
    cards
        .iter()
        .map(|&(id, quality)| quality / (1.0 + f64::from(deficit(id, o.own(), gems))))
        .fold(0.0, f64::max)
}

fn blocking(o: &ActorObservation, id: u8) -> f64 {
    o.players
        .iter()
        .enumerate()
        .filter(|(seat, _)| *seat != o.actor)
        .map(|(_, p)| {
            let d = deficit(id, p, &p.gems);
            let points = CARDS[id as usize].points;
            if d == 0 && p.score() + points >= 15 {
                18.0
            } else {
                f64::from(points) / (1.0 + f64::from(d))
            }
        })
        .fold(0.0, f64::max)
}

/// Tempo heuristic with opponent denial, noble progress and hand management.
pub fn l1(o: &ActorObservation, rng: &mut Rng) -> u8 {
    let actions = o.legal_actions();
    let p = o.own();
    let cards: Vec<_> = targets(o)
        .into_iter()
        .map(|id| (id, value_of_card(o, id)))
        .collect();
    let current = potential(o, &p.gems, &cards);
    let mut best = f64::NEG_INFINITY;
    let mut choice = actions[0];
    for a in actions {
        let mut merit = match a {
            0..=14 => {
                let id = o.buy_id(a).unwrap();
                if p.score() + CARDS[id as usize].points >= 15 {
                    100.0 + f64::from(CARDS[id as usize].points)
                } else {
                    20.0 + value_of_card(o, id) + blocking(o, id) * 0.5
                }
            }
            15..=29 => {
                let gold = if o.bank[5] > 0 { 1.0 } else { -3.0 };
                if a < 27 {
                    let id = o.board[(a - 15) as usize];
                    gold + blocking(o, id) * 0.8
                        + 0.25 * value_of_card(o, id) / (1.0 + f64::from(deficit(id, p, &p.gems)))
                        - p.reserved.iter().flatten().count() as f64 * 0.6
                } else {
                    gold - 1.5 - p.reserved.iter().flatten().count() as f64
                }
            }
            30..=59 => {
                let mut gems = p.gems;
                for (held, take) in gems.iter_mut().zip(gems_taken(a)) {
                    *held += take;
                }
                let overflow = total(&gems).saturating_sub(10);
                let future = if overflow == 0 {
                    potential(o, &gems, &cards)
                } else {
                    DISCARDS
                        .iter()
                        .filter(|d| total(d) == overflow && (0..6).all(|c| d[c] <= gems[c]))
                        .map(|d| {
                            let kept = std::array::from_fn(|c| gems[c] - d[c]);
                            potential(o, &kept, &cards)
                        })
                        .fold(0.0, f64::max)
                };
                3.0 * (future - current) + f64::from(total(&gems).min(10) - total(&p.gems)) * 0.3
            }
            DISCARD_START..=143 => {
                let d = DISCARDS[(a - DISCARD_START) as usize];
                let kept = std::array::from_fn(|c| p.gems[c] - d[c]);
                potential(o, &kept, &cards) + f64::from(kept[5]) * 0.1
            }
            NOBLE_START..=148 => {
                let id = o.nobles[(a - NOBLE_START) as usize];
                o.players
                    .iter()
                    .enumerate()
                    .filter(|(seat, _)| *seat != o.actor)
                    .map(|(_, rival)| {
                        let b = rival.bonuses();
                        let missing: u8 = (0..5)
                            .map(|c| NOBLES[id as usize].requirements[c].saturating_sub(b[c]))
                            .sum();
                        1.0 / (1.0 + f64::from(missing))
                    })
                    .sum()
            }
            _ => -10.0,
        };
        // Seeded tie breaking; far smaller than a strategic score difference.
        merit += rng.index(1024) as f64 * 1e-7;
        if merit > best {
            best = merit;
            choice = a;
        }
    }
    choice
}

/// Fast stochastic rollout: prefer purchases, otherwise sample a legal action.
pub fn rollout_action(o: &ActorObservation, rng: &mut Rng) -> u8 {
    let actions = o.legal_actions();
    let buys = actions.iter().take_while(|&&a| a < 15).count();
    if buys != 0 && rng.index(4) != 0 {
        actions[rng.index(buys)]
    } else {
        actions[rng.index(actions.len())]
    }
}

#[derive(Clone)]
struct Edge {
    action: u8,
    visits: u32,
    sum: f64,
}

/// A multi-observer IS-MCTS tree indexed by the acting player's information
/// set. Each iteration jointly samples hidden reserves and decks at the root.
/// UCT and rollout decisions never inspect unrevealed sampled cards.
pub fn l2(root: &ActorObservation, simulations: u32, rng: &mut Rng) -> u8 {
    let mut tree: HashMap<ActorObservation, Vec<Edge>> = HashMap::new();
    for _ in 0..simulations.max(1) {
        let mut world = WorldState::determinize(root, rng);
        let mut path = Vec::new();
        let horizon = world.turns() + 64;
        while !world.done() && world.turns() < horizon {
            let o = world.observation();
            let edges = tree.entry(o.clone()).or_insert_with(|| {
                o.legal_actions()
                    .into_iter()
                    .map(|action| Edge {
                        action,
                        visits: 0,
                        sum: 0.0,
                    })
                    .collect()
            });
            let unvisited: Vec<usize> = edges
                .iter()
                .enumerate()
                .filter_map(|(i, e)| (e.visits == 0).then_some(i))
                .collect();
            let fresh = !unvisited.is_empty();
            let i = if fresh {
                unvisited[rng.index(unvisited.len())]
            } else {
                let log_n = f64::from(edges.iter().map(|e| e.visits).sum::<u32>()).ln();
                let uct = |e: &Edge| {
                    e.sum / f64::from(e.visits) + (2.0 * log_n / f64::from(e.visits)).sqrt()
                };
                (0..edges.len())
                    .max_by(|&a, &b| uct(&edges[a]).total_cmp(&uct(&edges[b])))
                    .unwrap()
            };
            world.apply_legal(edges[i].action);
            path.push((o, i));
            if fresh {
                break;
            }
        }
        while !world.done() && world.turns() < horizon {
            let o = world.observation();
            world.apply_legal(rollout_action(&o, rng));
        }
        let values = world.outcome().unwrap_or_else(|| {
            // Search-only horizon bootstrap, not an Arena game result.
            let scores = world.scores();
            let max = *scores.iter().max().unwrap();
            let count = scores.iter().filter(|&&s| s == max).count();
            scores
                .iter()
                .map(|&s| if s == max { 1.0 / count as f64 } else { 0.0 })
                .collect()
        });
        for (o, i) in path {
            let actor = o.actor;
            let edge = &mut tree.get_mut(&o).unwrap()[i];
            edge.visits += 1;
            edge.sum += values[actor];
        }
    }
    root_action(tree.get(root).unwrap(), rng)
}

fn root_action(edges: &[Edge], rng: &mut Rng) -> u8 {
    let best = edges
        .iter()
        .max_by(|a, b| {
            a.visits
                .cmp(&b.visits)
                .then_with(|| a.sum.total_cmp(&b.sum))
        })
        .unwrap();
    let ties: Vec<_> = edges
        .iter()
        .filter(|e| e.visits == best.visits && e.sum == best.sum)
        .collect();
    ties[rng.index(ties.len())].action
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_visit_ties_prefer_better_mean_value() {
        let edges = [
            Edge {
                action: 1,
                visits: 1,
                sum: 1.0,
            },
            Edge {
                action: 55,
                visits: 1,
                sum: 0.0,
            },
        ];
        assert_eq!(root_action(&edges, &mut Rng(0)), 1);
    }
}

