//! Batched neural information-set search: sampled chance, Gumbel halving or PUCT.
use std::collections::HashMap;

use crate::actions::ACTION_COUNT;
use crate::game::{ActorObservation, WorldState};
use crate::rng::Rng;

pub type Policy = [f32; ACTION_COUNT];
pub type Values = [f32; 4];

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Gumbel,
    Puct,
}

struct Edge {
    action: u8,
    logit: f32,
    prior: f32,
    visits: u32,
    sum: f32,
}

struct Node {
    edges: Vec<Edge>,
    value: f32,
}

fn softmax(xs: &[f32]) -> Vec<f32> {
    let max = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut ys: Vec<_> = xs.iter().map(|x| (x - max).exp()).collect();
    let sum: f32 = ys.iter().sum();
    for y in &mut ys {
        *y /= sum;
    }
    ys
}

impl Node {
    fn new(o: &ActorObservation, logits: &Policy, value: f32) -> Self {
        let actions = o.legal_actions();
        let ls: Vec<_> = actions.iter().map(|&a| logits[a as usize]).collect();
        let priors = softmax(&ls);
        Self {
            edges: actions
                .into_iter()
                .zip(ls)
                .zip(priors)
                .map(|((action, logit), prior)| Edge {
                    action,
                    logit,
                    prior,
                    visits: 0,
                    sum: 0.0,
                })
                .collect(),
            value,
        }
    }

    fn improved_logits(&self) -> Vec<f32> {
        let n: u32 = self.edges.iter().map(|e| e.visits).sum();
        let max_n = self.edges.iter().map(|e| e.visits).max().unwrap_or(0);
        let mut weighted_q = 0.0;
        let mut weight = 0.0;
        for e in &self.edges {
            if e.visits > 0 {
                weighted_q += e.prior * e.sum / e.visits as f32;
                weight += e.prior;
            }
        }
        let mixed = if weight > 0.0 {
            (self.value + n as f32 * weighted_q / weight) / (1.0 + n as f32)
        } else {
            self.value
        };
        self.edges
            .iter()
            .map(|e| {
                let q = if e.visits > 0 {
                    e.sum / e.visits as f32
                } else {
                    mixed
                };
                e.logit + (50.0 + max_n as f32) * 0.1 * q
            })
            .collect()
    }

    fn select(&self, mode: Mode) -> usize {
        let n: u32 = self.edges.iter().map(|e| e.visits).sum();
        let scores: Vec<_> = if mode == Mode::Gumbel {
            softmax(&self.improved_logits())
                .into_iter()
                .zip(&self.edges)
                .map(|(p, e)| p - e.visits as f32 / (1 + n) as f32)
                .collect()
        } else {
            self.edges
                .iter()
                .map(|e| {
                    let q = if e.visits > 0 {
                        e.sum / e.visits as f32
                    } else {
                        self.value
                    };
                    q + 1.5 * e.prior * ((1 + n) as f32).sqrt() / (1 + e.visits) as f32
                })
                .collect()
        };
        (0..scores.len())
            .max_by(|&a, &b| scores[a].total_cmp(&scores[b]))
            .unwrap()
    }
}

struct Halving {
    noise: Vec<f32>,
    candidates: Vec<usize>,
    queue: Vec<usize>,
    cursor: usize,
}

impl Halving {
    fn new(node: &Node, budget: u32, rng: &mut Rng) -> Self {
        let noise: Vec<_> = node
            .edges
            .iter()
            .map(|_| {
                let u = ((rng.next_u64() >> 12) as f64 + 0.5) / (1u64 << 52) as f64;
                (-(-u.ln()).ln()) as f32
            })
            .collect();
        let mut candidates: Vec<_> = (0..noise.len()).collect();
        candidates.sort_by(|&a, &b| {
            (node.edges[b].logit + noise[b]).total_cmp(&(node.edges[a].logit + noise[a]))
        });
        candidates.truncate(16.min(budget as usize));
        let mut result = Self {
            noise,
            candidates,
            queue: Vec::new(),
            cursor: 0,
        };
        result.schedule(budget);
        result
    }

    fn schedule(&mut self, remaining: u32) {
        let k = self.candidates.len();
        let rounds = k.next_power_of_two().trailing_zeros().max(1);
        let each = (remaining / (k as u32 * rounds)).max(1);
        self.queue.clear();
        for _ in 0..each {
            self.queue.extend(&self.candidates);
        }
        self.queue.truncate(remaining as usize);
        self.cursor = 0;
    }

    fn next(&mut self, node: &Node, remaining: u32) -> usize {
        if self.cursor == self.queue.len() {
            self.reduce(node);
            self.schedule(remaining);
        }
        let index = self.queue[self.cursor];
        self.cursor += 1;
        index
    }

    fn reduce(&mut self, node: &Node) {
        let logits = node.improved_logits();
        self.candidates
            .sort_by(|&a, &b| (logits[b] + self.noise[b]).total_cmp(&(logits[a] + self.noise[a])));
        self.candidates.truncate(self.candidates.len().div_ceil(2));
    }

    fn winner(&self, node: &Node) -> usize {
        let logits = node.improved_logits();
        *self
            .candidates
            .iter()
            .max_by(|&&a, &&b| (logits[a] + self.noise[a]).total_cmp(&(logits[b] + self.noise[b])))
            .unwrap()
    }
}

pub struct Search {
    root: ActorObservation,
    nodes: HashMap<ActorObservation, Node>,
    rng: Rng,
    mode: Mode,
    budget: u32,
    completed: u32,
    halving: Option<Halving>,
    pending: Option<ActorObservation>,
    path: Vec<(ActorObservation, usize)>,
}

impl Search {
    pub fn new(root: ActorObservation, budget: u32, mode: Mode, seed: u64) -> Self {
        assert!(budget > 0 && !root.legal_actions().is_empty());
        Self {
            root,
            nodes: HashMap::new(),
            rng: Rng(seed),
            mode,
            budget,
            completed: 0,
            halving: None,
            pending: None,
            path: Vec::new(),
        }
    }

    pub fn done(&self) -> bool {
        self.completed == self.budget
    }

    /// One outstanding leaf per search. Terminal simulations are backed up locally.
    pub fn request(&mut self) -> Option<ActorObservation> {
        assert!(self.pending.is_none());
        if self.nodes.is_empty() {
            self.pending = Some(self.root.clone());
            return self.pending.clone();
        }
        while !self.done() {
            let mut world = WorldState::determinize(&self.root, &mut self.rng);
            loop {
                if let Some(outcome) = world.outcome() {
                    let values =
                        std::array::from_fn(|i| outcome.get(i).copied().unwrap_or(0.0) as f32);
                    self.backup(values);
                    break;
                }
                let o = world.observation();
                let Some(node) = self.nodes.get(&o) else {
                    self.pending = Some(o);
                    return self.pending.clone();
                };
                let i = if self.path.is_empty() && self.mode == Mode::Gumbel {
                    self.halving
                        .as_mut()
                        .unwrap()
                        .next(node, self.budget - self.completed)
                } else {
                    node.select(self.mode)
                };
                world.apply_legal(node.edges[i].action);
                self.path.push((o, i));
            }
        }
        None
    }

    /// Network values are relative-seat; back up absolute-seat outcome shares.
    pub fn accept(&mut self, logits: &Policy, relative: Values) {
        let o = self.pending.take().unwrap();
        let n = o.players.len();
        let absolute = std::array::from_fn(|i| {
            if i < n {
                relative[(i + n - o.actor) % n]
            } else {
                0.0
            }
        });
        let node = Node::new(&o, logits, relative[0]);
        if self.nodes.is_empty() && self.mode == Mode::Gumbel {
            self.halving = Some(Halving::new(&node, self.budget, &mut self.rng));
        }
        self.nodes.insert(o, node);
        if !self.path.is_empty() {
            self.backup(absolute);
        }
    }

    fn backup(&mut self, absolute: Values) {
        for (o, i) in self.path.drain(..) {
            let edge = &mut self.nodes.get_mut(&o).unwrap().edges[i];
            edge.visits += 1;
            edge.sum += absolute[o.actor];
        }
        self.completed += 1;
    }

    pub fn result(&self) -> (u8, Policy) {
        assert!(self.done());
        let node = &self.nodes[&self.root];
        let chosen = if self.mode == Mode::Gumbel {
            self.halving.as_ref().unwrap().winner(node)
        } else {
            (0..node.edges.len())
                .max_by_key(|&i| node.edges[i].visits)
                .unwrap()
        };
        let probs = if self.mode == Mode::Gumbel {
            softmax(&node.improved_logits())
        } else {
            node.edges
                .iter()
                .map(|e| e.visits as f32 / self.budget as f32)
                .collect()
        };
        let mut target = [0.0; ACTION_COUNT];
        for (edge, p) in node.edges.iter().zip(probs) {
            target[edge.action as usize] = p;
        }
        (node.edges[chosen].action, target)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budgets_and_targets() {
        for mode in [Mode::Gumbel, Mode::Puct] {
            for budget in [1, 3, 16, 33, 128] {
                let o = WorldState::new(2, 12).observation();
                let mut search = Search::new(o.clone(), budget, mode, 44);
                while let Some(leaf) = search.request() {
                    assert!(!leaf.legal_actions().is_empty());
                    search.accept(&[0.0; ACTION_COUNT], [0.5, 0.5, 0.0, 0.0]);
                }
                let (a, p) = search.result();
                assert!(o.legal_actions().contains(&a));
                assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-5);
                assert_eq!(
                    search.nodes[&o].edges.iter().map(|e| e.visits).sum::<u32>(),
                    budget
                );
                for (i, x) in p.iter().enumerate() {
                    if o.mask()[i] == 0 {
                        assert_eq!(*x, 0.0);
                    }
                }
            }
        }
    }

    #[test]
    fn relative_backup_and_completed_q() {
        let mut o = WorldState::new(3, 12).observation();
        o.actor = 1;
        let mut s = Search::new(o.clone(), 1, Mode::Gumbel, 3);
        s.request().unwrap();
        s.accept(&[0.0; ACTION_COUNT], [0.2, 0.3, 0.5, 0.0]);
        let leaf = s.request().unwrap();
        let relative = [0.1, 0.2, 0.7, 0.0];
        let expected = relative[(o.actor + 3 - leaf.actor) % 3];
        s.accept(&[0.0; ACTION_COUNT], relative);
        let node = &s.nodes[&o];
        assert!((node.edges.iter().map(|e| e.sum).sum::<f32>() - expected).abs() < 1e-6);
        let logits = node.improved_logits();
        assert!(logits.iter().all(|x| x.is_finite()));
    }
}
