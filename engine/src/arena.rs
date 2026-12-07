//! Native deterministic matches. Search and heuristic RNGs are per agent.

use std::time::Instant;

use crate::bots::{l1, l2};
use crate::game::WorldState;
use crate::rng::Rng;

pub struct MatchResult {
    pub outcome: Option<Vec<f64>>,
    pub scores: Vec<u8>,
    pub turns: u32,
    pub seconds: [f64; 2],
}

pub fn play(
    seed: u64,
    agent_seeds: [u64; 2],
    search: [bool; 2],
    sims: u32,
    limit: u32,
) -> MatchResult {
    let mut world = WorldState::new(2, seed);
    let mut rng = agent_seeds.map(Rng);
    let mut seconds = [0.0; 2];
    while !world.done() && world.turns() < limit {
        let actor = world.actor();
        let start = Instant::now();
        let o = world.observation();
        let action = if search[actor] {
            l2(&o, sims, &mut rng[actor])
        } else {
            l1(&o, &mut rng[actor])
        };
        world.apply_legal(action);
        seconds[actor] += start.elapsed().as_secs_f64();
    }
    MatchResult {
        outcome: world.outcome(),
        scores: world.scores(),
        turns: world.turns(),
        seconds,
    }
}

pub fn solo(seed: u64, limit: u32) -> Option<u32> {
    let mut world = WorldState::solo(seed);
    let mut rng = Rng(seed ^ 0xa5a5a5a5a5a5a5a5);
    while !world.done() && world.turns() < limit {
        let o = world.observation();
        world.apply_legal(l1(&o, &mut rng));
    }
    world.done().then_some(world.turns())
}
