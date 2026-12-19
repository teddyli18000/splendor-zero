//! Batched neural information-set search: sampled chance, Gumbel halving or PUCT.
use std::collections::HashMap;
use std::time::Instant;

use crate::actions::ACTION_COUNT;
use crate::game::{ActorObservation, WorldState};
use crate::rng::Rng;

pub type Policy = [f32; ACTION_COUNT];
pub type Values = [f32; 4];

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Gumbel,
    Puct,
    Bifv,
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub c_visit: f32,
    pub c_scale: f32,
    pub q_norm: bool,
    pub max_considered: usize,
    pub gumbel_scale: f32,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            c_visit: 50.0,
            c_scale: 0.5,
            q_norm: false,
            max_considered: 16,
            gumbel_scale: 1.0,
        }
    }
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

fn bifv_c(n: f32, actions: usize, root_progress: Option<f32>) -> f32 {
    (1.25 + 0.25 * (n / 19652.).ln_1p())
        * (1. + 0.05 * (actions as f32).ln())
        * 1.25
        * root_progress.map_or(1., |t| 1. + 0.20 * (1. - t.clamp(0., 1.)))
}

fn bifv_fpu(value: f32, prior: f32, n: f32) -> f32 {
    value - (1. - prior).sqrt() * (0.05 + 0.20 * n / (100. + n))
}

pub(crate) fn bifv_score(visits: u64, sum: f64) -> f64 {
    visits as f64 + 0.1 * sum / visits.max(1) as f64
}

impl Edge {
    fn final_score(&self) -> f64 {
        // Centering Q changes every score by the same constant.
        bifv_score(self.visits.into(), self.sum.into())
    }
}

impl Node {
    fn bifv(&self, progress: Option<f32>) -> usize {
        let n = self.edges.iter().map(|e| e.visits).sum::<u32>() as f32;
        let c = bifv_c(n, self.edges.len(), progress) * (1. + n).sqrt();
        self.edges
            .iter()
            .enumerate()
            .map(|(i, e)| {
                let q = if e.visits == 0 {
                    bifv_fpu(self.value, e.prior, n)
                } else {
                    e.sum / e.visits as f32
                };
                (i, q + c * e.prior / (1. + e.visits as f32))
            })
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap()
            .0
    }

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

    fn improved_logits(&self, config: Config) -> Vec<f32> {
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
        let qs: Vec<_> = self
            .edges
            .iter()
            .map(|e| {
                if e.visits > 0 {
                    e.sum / e.visits as f32
                } else {
                    mixed
                }
            })
            .collect();
        let min = qs.iter().copied().fold(f32::INFINITY, f32::min);
        let max = qs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        self.edges
            .iter()
            .zip(qs)
            .map(|(e, q)| {
                let q = if config.q_norm {
                    (q - min) / (max - min).max(0.05)
                } else {
                    q
                };
                e.logit + (config.c_visit + max_n as f32) * config.c_scale * q
            })
            .collect()
    }

    fn select(&self, mode: Mode, config: Config) -> usize {
        if mode == Mode::Bifv {
            return self.bifv(None);
        }
        let n: u32 = self.edges.iter().map(|e| e.visits).sum();
        let scores: Vec<_> = if mode == Mode::Gumbel {
            softmax(&self.improved_logits(config))
                .into_iter()
                .zip(&self.edges)
                .map(|(p, e)| p - e.visits as f32 / (1 + n) as f32)
                .collect()
        } else {
            let q = |e: &Edge| {
                if e.visits > 0 {
                    e.sum / e.visits as f32
                } else {
                    self.value
                }
            };
            let (min, spread) = if config.q_norm {
                let min = self.edges.iter().map(q).fold(f32::INFINITY, f32::min);
                let max = self.edges.iter().map(q).fold(f32::NEG_INFINITY, f32::max);
                (min, (max - min).max(0.05))
            } else {
                (0.0, 1.0)
            };
            self.edges
                .iter()
                .map(|e| {
                    // Default c_scale=.5 and q_norm=none preserve legacy PUCT.
                    let value = (q(e) - min) / spread * (2.0 * config.c_scale);
                    value + 1.5 * e.prior * ((1 + n) as f32).sqrt() / (1 + e.visits) as f32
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
    config: Config,
}

impl Halving {
    fn new(node: &Node, budget: u32, rng: &mut Rng, config: Config) -> Self {
        let noise: Vec<_> = node
            .edges
            .iter()
            .map(|_| {
                let u = ((rng.next_u64() >> 12) as f64 + 0.5) / (1u64 << 52) as f64;
                config.gumbel_scale * (-(-u.ln()).ln()) as f32
            })
            .collect();
        let mut candidates: Vec<_> = (0..noise.len()).collect();
        candidates.sort_by(|&a, &b| {
            (node.edges[b].logit + noise[b]).total_cmp(&(node.edges[a].logit + noise[a]))
        });
        candidates.truncate(config.max_considered.min(budget as usize));
        let mut result = Self {
            noise,
            candidates,
            queue: Vec::new(),
            cursor: 0,
            config,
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
        let logits = node.improved_logits(self.config);
        self.candidates
            .sort_by(|&a, &b| (logits[b] + self.noise[b]).total_cmp(&(logits[a] + self.noise[a])));
        self.candidates.truncate(self.candidates.len().div_ceil(2));
    }

    fn winner(&self, node: &Node) -> usize {
        let logits = node.improved_logits(self.config);
        let max_visits = self
            .candidates
            .iter()
            .map(|&i| node.edges[i].visits)
            .max()
            .unwrap();
        *self
            .candidates
            .iter()
            .filter(|&&i| node.edges[i].visits == max_visits)
            .max_by(|&&a, &&b| (logits[a] + self.noise[a]).total_cmp(&(logits[b] + self.noise[b])))
            .unwrap()
    }
}

pub struct Search {
    root: ActorObservation,
    // encode() uses ownership bits, independent of purchase order.
    ids: HashMap<[u8; crate::game::OBS_SIZE], u32>,
    nodes: Vec<Node>,
    hits: u64,
    lookups: u64,
    candidate_cap: usize,
    rng: Rng,
    world_seed: Option<u64>,
    mode: Mode,
    config: Config,
    budget: u32,
    completed: u32,
    halving: Option<Halving>,
    pending: Option<ActorObservation>,
    path: Path,
}

impl Search {
    pub fn new(root: ActorObservation, budget: u32, mode: Mode, seed: u64, config: Config) -> Self {
        assert!(budget > 0 && !root.legal_actions().is_empty());
        Self {
            root,
            ids: HashMap::new(),
            nodes: Vec::new(),
            hits: 0,
            lookups: 0,
            candidate_cap: ACTION_COUNT,
            rng: Rng(seed),
            world_seed: None,
            mode,
            config,
            budget,
            completed: 0,
            halving: None,
            pending: None,
            path: Vec::new(),
        }
    }

    pub fn with_candidate_cap(mut self, cap: usize) -> Self {
        assert!(cap > 0);
        self.candidate_cap = cap;
        self.config.max_considered = cap;
        self
    }

    /// Non-root hits and probes; exclude forced root reuse.
    pub fn dag_stats(&self) -> (u64, u64) {
        (self.hits, self.lookups)
    }

    fn lookup(&mut self, key: &[u8; crate::game::OBS_SIZE]) -> Option<u32> {
        self.lookups += 1;
        let id = *self.ids.get(key)?;
        self.hits += 1;
        Some(id)
    }

    pub fn with_crn(mut self, enabled: bool) -> Self {
        if enabled {
            // Domain-separated from Gumbel and environment streams.
            self.world_seed = Some(Rng(self.rng.0 ^ 0xd1b54a32d192ed03).next_u64());
        }
        self
    }

    fn paired_seed(base: u64, visit: u32) -> u64 {
        Rng(base.wrapping_add(u64::from(visit).wrapping_mul(0x9e3779b97f4a7c15))).next_u64()
    }

    pub fn done(&self) -> bool {
        self.completed == self.budget
    }

    /// One outstanding leaf per search. Terminal simulations are backed up locally.
    pub fn request(&mut self) -> Option<ActorObservation> {
        self.request_until(None)
    }

    pub(crate) fn request_until(&mut self, deadline: Option<Instant>) -> Option<ActorObservation> {
        assert!(self.pending.is_none());
        if deadline.is_some_and(|d| Instant::now() >= d) {
            return None;
        }
        if self.nodes.is_empty() {
            self.pending = Some(self.root.clone());
            return self.pending.clone();
        }
        while !self.done() {
            if deadline.is_some_and(|d| Instant::now() >= d) {
                return None;
            }
            // Select the root action before drawing chance. Each edge's j-th
            // visit sees the same j-th independent world, regardless of queue order.
            let root_node = &self.nodes[0];
            let root_index = if self.mode == Mode::Gumbel {
                self.halving
                    .as_mut()
                    .unwrap()
                    .next(root_node, self.budget - self.completed)
            } else if self.mode == Mode::Bifv {
                root_node.bifv(Some(self.completed as f32 / self.budget as f32))
            } else {
                root_node.select(self.mode, self.config)
            };
            let mut world = if let Some(base) = self.world_seed {
                let mut rng = Rng(Self::paired_seed(base, root_node.edges[root_index].visits));
                WorldState::determinize(&self.root, &mut rng)
            } else {
                WorldState::determinize(&self.root, &mut self.rng)
            };
            loop {
                if let Some(outcome) = world.outcome() {
                    let values =
                        std::array::from_fn(|i| outcome.get(i).copied().unwrap_or(0.0) as f32);
                    self.backup(values);
                    break;
                }
                if deadline.is_some_and(|d| Instant::now() >= d) {
                    self.path.clear();
                    return None;
                }
                if self.path.is_empty() {
                    world.apply_legal(self.nodes[0].edges[root_index].action);
                    self.path.push((0, root_index as u8, self.root.actor as u8));
                    continue;
                }
                let o = world.observation();
                let Some(id) = self.lookup(&o.encode()) else {
                    self.pending = Some(o);
                    return self.pending.clone();
                };
                let node = &self.nodes[id as usize];
                let i = node.select(self.mode, self.config);
                world.apply_legal(node.edges[i].action);
                self.path.push((id, i as u8, o.actor as u8));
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
        let mut node = Node::new(&o, logits, relative[0]);
        if self.nodes.is_empty() && self.mode == Mode::Bifv && node.edges.len() > self.candidate_cap
        {
            node.edges.sort_by(|a, b| b.logit.total_cmp(&a.logit));
            node.edges.truncate(self.candidate_cap);
            let mass: f32 = node.edges.iter().map(|e| e.prior).sum();
            for edge in &mut node.edges {
                edge.prior /= mass;
            }
        }
        if self.nodes.is_empty() && self.mode == Mode::Gumbel {
            self.halving = Some(Halving::new(&node, self.budget, &mut self.rng, self.config));
        }
        self.ids.insert(o.encode(), self.nodes.len() as u32);
        self.nodes.push(node);
        if !self.path.is_empty() {
            self.backup(absolute);
        }
    }

    fn backup(&mut self, absolute: Values) {
        for (id, i, seat) in self.path.drain(..) {
            let edge = &mut self.nodes[id as usize].edges[i as usize];
            edge.visits += 1;
            edge.sum += absolute[seat as usize];
        }
        self.completed += 1;
    }

    pub(crate) fn remaining(&self) -> u32 {
        self.budget - self.completed
    }

    pub(crate) fn root_stats(&self) -> Option<Vec<(u8, u32, f32, f32)>> {
        self.nodes.first().map(|node| {
            node.edges
                .iter()
                .map(|e| (e.action, e.visits, e.sum, e.prior))
                .collect()
        })
    }

    /// Entropy and KL(target || root network prior), before replay quantization.
    pub fn policy_metrics(&self) -> (f32, f32) {
        let (_, target) = self.result();
        self.policy_metrics_for(&target)
    }

    pub(crate) fn policy_metrics_for(&self, target: &Policy) -> (f32, f32) {
        let node = &self.nodes[0];
        let max = node
            .edges
            .iter()
            .map(|e| e.logit)
            .fold(f32::NEG_INFINITY, f32::max);
        let log_z = node
            .edges
            .iter()
            .map(|e| (e.logit - max).exp())
            .sum::<f32>()
            .ln();
        let mut entropy = 0.0;
        let mut kl = 0.0;
        for e in &node.edges {
            let p = target[e.action as usize];
            if p > 0.0 {
                entropy -= p * p.ln();
                kl += p * (p.ln() - (e.logit - max - log_z));
            }
        }
        (entropy, kl.max(0.0))
    }

    pub fn result(&self) -> (u8, Policy) {
        assert!(self.done());
        let node = &self.nodes[0];
        let chosen = if self.mode == Mode::Gumbel {
            self.halving.as_ref().unwrap().winner(node)
        } else if self.mode == Mode::Bifv {
            (0..node.edges.len())
                .max_by(|&a, &b| {
                    node.edges[a]
                        .final_score()
                        .total_cmp(&node.edges[b].final_score())
                })
                .unwrap()
        } else {
            (0..node.edges.len())
                .max_by_key(|&i| node.edges[i].visits)
                .unwrap()
        };
        let probs = if self.mode == Mode::Gumbel {
            softmax(&node.improved_logits(self.config))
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

type Path = Vec<(u32, u8, u8)>; // node, edge, absolute seat

/// Exact-order Gumbel prefetch. Distinct root edges in one halving wave
/// may run together only if their non-root node dependencies are disjoint.
/// On collision, rewind the unscheduled simulation and flush the batch.
/// The ordinary Search and training pool retain their original path.
pub(crate) struct WaveSearch {
    pub(crate) inner: Search,
    pending: Vec<(ActorObservation, Path)>,
    width: usize,
}

impl WaveSearch {
    pub(crate) fn new(inner: Search, width: usize) -> Self {
        assert!(inner.mode == Mode::Gumbel && width > 0);
        Self {
            inner,
            pending: Vec::new(),
            width,
        }
    }

    pub(crate) fn pending_len(&self) -> usize {
        self.pending.len()
    }

    pub(crate) fn request(&mut self, deadline: Option<Instant>) -> Vec<ActorObservation> {
        assert!(self.pending.is_empty());
        let s = &mut self.inner;
        if deadline.is_some_and(|d| Instant::now() >= d) || s.done() {
            return Vec::new();
        }
        if s.nodes.is_empty() {
            self.pending.push((s.root.clone(), Vec::new()));
            return vec![s.root.clone()];
        }
        let mut occupied = std::collections::HashSet::<u32>::new();
        let mut leaves = std::collections::HashSet::new();
        while self.pending.len() < self.width
            && s.completed + (self.pending.len() as u32) < s.budget
        {
            if deadline.is_some_and(|d| Instant::now() >= d) {
                break;
            }
            let h = s.halving.as_mut().unwrap();
            // Never cross a wave boundary with outstanding backups.
            if !self.pending.is_empty()
                && (h.cursor == h.queue.len() || h.cursor.is_multiple_of(h.candidates.len()))
            {
                break;
            }
            let cursor = h.cursor;
            let rng = s.rng.0;
            let node = &s.nodes[0];
            let root_index = h.next(node, s.budget - s.completed);
            let mut world = if let Some(base) = s.world_seed {
                let mut chance = Rng(Search::paired_seed(base, node.edges[root_index].visits));
                WorldState::determinize(&s.root, &mut chance)
            } else {
                WorldState::determinize(&s.root, &mut s.rng)
            };
            let mut path = Vec::new();
            let mut collision = false;
            loop {
                if let Some(outcome) = world.outcome() {
                    let absolute =
                        std::array::from_fn(|i| outcome.get(i).copied().unwrap_or(0.0) as f32);
                    s.path = path;
                    s.backup(absolute);
                    break;
                }
                if path.is_empty() {
                    world.apply_legal(s.nodes[0].edges[root_index].action);
                    path.push((0, root_index as u8, s.root.actor as u8));
                    continue;
                }
                let o = world.observation();
                let key = o.encode();
                let Some(id) = s.lookup(&key) else {
                    if !leaves.insert(key) {
                        collision = true;
                        break;
                    }
                    occupied.extend(path.iter().skip(1).map(|&(id, _, _)| id));
                    self.pending.push((o, path));
                    break;
                };
                if occupied.contains(&id) {
                    collision = true;
                    break;
                }
                let node = &s.nodes[id as usize];
                let i = node.select(s.mode, s.config);
                world.apply_legal(node.edges[i].action);
                path.push((id, i as u8, o.actor as u8));
            }
            if collision {
                // No reduction can have occurred with pending leaves. Restore
                // exactly the queue cursor and non-CRN random stream.
                s.halving.as_mut().unwrap().cursor = cursor;
                s.rng.0 = rng;
                break;
            }
        }
        self.pending.iter().map(|(o, _)| o.clone()).collect()
    }

    pub(crate) fn accept(&mut self, responses: Vec<(Policy, Values)>) {
        assert_eq!(responses.len(), self.pending.len());
        for ((o, path), (p, v)) in self.pending.drain(..).zip(responses) {
            self.inner.pending = Some(o);
            self.inner.path = path;
            self.inner.accept(&p, v);
        }
    }

    pub(crate) fn partial_choice(&self, locked_only: bool) -> Option<(u8, u64)> {
        let s = &self.inner;
        let node = s.nodes.first()?;
        if locked_only && !s.done() {
            return None;
        }
        // Gumbel winner among surviving candidates, not aggregate PUCT visits.
        let chosen = s.halving.as_ref()?.winner(node);
        Some((node.edges[chosen].action, u64::from(s.completed)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_key_and_reuse() {
        let mut o = WorldState::new(2, 7).observation();
        o.players[0].bought = vec![2, 3];
        let key: [u8; 494] = o.encode();
        o.players[0].bought.reverse();
        assert_eq!(key, o.encode());
        let mut search = Search::new(o, 1, Mode::Bifv, 3, Config::default());
        search.request().unwrap();
        search.accept(&[0.; ACTION_COUNT], [0.5; 4]);
        assert_eq!(search.lookup(&key), Some(0));
        assert_eq!(search.dag_stats(), (1, 1));
    }

    #[test]
    fn bifv_formula_and_choice() {
        let c = (1.25 + 0.25 * 2f32.ln()) * (1. + 0.05 * 20f32.ln()) * 1.25;
        for (progress, factor) in [
            (None, 1.),
            (Some(0.), 1.2),
            (Some(0.5), 1.1),
            (Some(1.), 1.),
        ] {
            assert!((bifv_c(19652., 20, progress) - c * factor).abs() < 1e-6);
        }
        assert!((bifv_fpu(0.5, 0.75, 0.) - 0.475).abs() < 1e-6);
        assert!((bifv_fpu(0.5, 0.75, 100.) - 0.425).abs() < 1e-6);
        let o = WorldState::new(2, 7).observation();
        let mut s = Search::new(o, 2, Mode::Bifv, 1, Config::default()).with_candidate_cap(2);
        assert!(s.request_until(Some(Instant::now())).is_none());
        s.request().unwrap();
        s.accept(&[0.; ACTION_COUNT], [0.5; 4]);
        assert_eq!(s.nodes[0].edges.len(), 2);
        s.completed = 2;
        for e in &mut s.nodes[0].edges {
            e.visits = 1;
        }
        s.nodes[0].edges[0].sum = 0.8;
        s.nodes[0].edges[1].sum = 0.2;
        assert_eq!(s.result().0, s.nodes[0].edges[0].action);
        assert!((s.nodes[0].edges[0].final_score() - 1.08).abs() < 1e-6);
    }

    #[test]
    fn bifv_full_coverage() {
        let o = WorldState::new(2, 7).observation();
        let count = o.legal_actions().len();
        assert!(count > 16);
        let mut s = Search::new(o, 512, Mode::Bifv, 1, Config::default());
        while s.request().is_some() {
            s.accept(&[0.; ACTION_COUNT], [0.5, 0.5, 0., 0.]);
        }
        assert_eq!(s.nodes[0].edges.len(), count);
        assert!(s.nodes[0].edges.iter().all(|e| e.visits > 0));
        let (hits, probes) = s.dag_stats();
        assert!(hits > 0 && hits < probes);
    }

    #[test]
    fn budgets_and_targets() {
        for mode in [Mode::Gumbel, Mode::Puct, Mode::Bifv] {
            for budget in [1, 3, 16, 33, 128] {
                let o = WorldState::new(2, 12).observation();
                let mut search = Search::new(o.clone(), budget, mode, 44, Config::default());
                while let Some(leaf) = search.request() {
                    assert!(!leaf.legal_actions().is_empty());
                    search.accept(&[0.0; ACTION_COUNT], [0.5, 0.5, 0.0, 0.0]);
                }
                let (a, p) = search.result();
                assert!(o.legal_actions().contains(&a));
                assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-5);
                assert_eq!(
                    search.nodes[0].edges.iter().map(|e| e.visits).sum::<u32>(),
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
        let mut s = Search::new(o.clone(), 1, Mode::Gumbel, 3, Config::default());
        s.request().unwrap();
        s.accept(&[0.0; ACTION_COUNT], [0.2, 0.3, 0.5, 0.0]);
        let leaf = s.request().unwrap();
        let relative = [0.1, 0.2, 0.7, 0.0];
        let expected = relative[(o.actor + 3 - leaf.actor) % 3];
        s.accept(&[0.0; ACTION_COUNT], relative);
        let node = &s.nodes[0];
        assert!((node.edges.iter().map(|e| e.sum).sum::<f32>() - expected).abs() < 1e-6);
        let logits = node.improved_logits(Config::default());
        assert!(logits.iter().all(|x| x.is_finite()));
    }

    #[test]
    fn halving_partial_stage_cannot_pick_less_visited() {
        let o = WorldState::new(2, 12).observation();
        let config = Config {
            gumbel_scale: 0.0,
            ..Config::default()
        };
        let mut node = Node::new(&o, &[0.0; ACTION_COUNT], 0.5);
        let mut h = Halving::new(&node, 17, &mut Rng(1), config);
        for done in 0..17 {
            let i = h.next(&node, 17 - done);
            node.edges[i].visits += 1;
            node.edges[i].sum += 0.5;
        }
        let max = h
            .candidates
            .iter()
            .map(|&i| node.edges[i].visits)
            .max()
            .unwrap();
        // Make a less-visited survivor look better by Q, after the partial round.
        let i = *h
            .candidates
            .iter()
            .find(|&&i| node.edges[i].visits < max)
            .unwrap();
        node.edges[i].sum = node.edges[i].visits as f32;
        assert_eq!(node.edges[h.winner(&node)].visits, max);
    }

    #[test]
    fn equal_q_and_single_action() {
        let o = WorldState::new(2, 12).observation();
        let config = Config {
            q_norm: true,
            gumbel_scale: 0.0,
            ..Config::default()
        };
        let mut node = Node::new(&o, &[0.0; ACTION_COUNT], 0.5);
        assert!(node.improved_logits(config).iter().all(|&x| x == 0.0));
        node.edges.truncate(1);
        let mut h = Halving::new(&node, 3, &mut Rng(1), config);
        for remaining in (1..=3).rev() {
            assert_eq!(h.next(&node, remaining), 0);
            node.edges[0].visits += 1;
            node.edges[0].sum += 0.5;
        }
        assert_eq!(h.winner(&node), 0);
    }
}

#[cfg(test)]
mod crn_tests {
    use super::*;

    #[test]
    fn paired_seed_is_indexed_by_edge_visit_not_simulation() {
        let base = 42;
        let mut visits = [0; 3];
        let mut sequence = [Vec::new(), Vec::new(), Vec::new()];
        for a in [0, 1, 2, 1, 0, 0, 2, 1, 2] {
            sequence[a].push(Search::paired_seed(base, visits[a]));
            visits[a] += 1;
        }
        assert_eq!(sequence[0], sequence[1]);
        assert_eq!(sequence[1], sequence[2]);
        assert_ne!(sequence[0][0], sequence[0][1]);
        assert_ne!(sequence[0][0], Search::paired_seed(43, 0));
    }

    #[test]
    fn same_observation_ignores_actual_hidden_world() {
        let mut world = WorldState::new(2, 7);
        world.apply_legal(27);
        let obs = world.observation();
        let a = WorldState::determinize(&obs, &mut Rng(8));
        let b = WorldState::determinize(&obs, &mut Rng(9));
        assert_ne!(a, b);
        assert_eq!(a.observation(), b.observation());
        for mode in [Mode::Gumbel, Mode::Puct, Mode::Bifv] {
            let mut a =
                Search::new(a.observation(), 17, mode, 42, Config::default()).with_crn(true);
            let mut b =
                Search::new(b.observation(), 17, mode, 42, Config::default()).with_crn(true);
            loop {
                let leaf = a.request();
                assert_eq!(leaf, b.request());
                if leaf.is_none() {
                    break;
                }
                let logits = std::array::from_fn(|i| -(i as f32) / 100.0);
                a.accept(&logits, [0.5, 0.5, 0.0, 0.0]);
                b.accept(&logits, [0.5, 0.5, 0.0, 0.0]);
            }
            assert_eq!(a.result(), b.result());
            assert_eq!(a.root_stats().unwrap().iter().map(|e| e.1).sum::<u32>(), 17);
        }
    }

    #[test]
    fn first_visits_to_distinct_reserves_share_refill() {
        let o = WorldState::new(2, 7).observation();
        let cfg = Config {
            max_considered: 2,
            gumbel_scale: 0.0,
            ..Config::default()
        };
        let mut search = Search::new(o.clone(), 2, Mode::Gumbel, 42, cfg).with_crn(true);
        assert_eq!(search.request(), Some(o.clone()));
        let mut logits = [-100.0; ACTION_COUNT];
        logits[15] = 100.0;
        logits[16] = 99.0;
        search.accept(&logits, [0.5, 0.5, 0.0, 0.0]);
        let a = search.request().unwrap();
        search.accept(&logits, [0.5, 0.5, 0.0, 0.0]);
        let b = search.request().unwrap();
        assert_ne!(a.board[0], o.board[0]);
        assert_ne!(b.board[1], o.board[1]);
        assert_eq!(a.board[0], b.board[1]);
        search.accept(&logits, [0.5, 0.5, 0.0, 0.0]);
        assert!(search.done());
    }
}

#[cfg(test)]
mod wave_tests {
    use super::*;

    fn evaluation(o: &ActorObservation) -> (Policy, Values) {
        let row = o.encode();
        let h = row
            .iter()
            .fold(17u32, |h, &v| h.wrapping_mul(31).wrapping_add(u32::from(v)));
        let p = std::array::from_fn(|i| ((h.wrapping_add(i as u32 * 19) % 97) as f32) / 32.0);
        let v = (h % 89) as f32 / 100.0;
        (p, [v, 1.0 - v, 0.0, 0.0])
    }

    #[test]
    fn wave_matches_serial_exactly_and_batches() {
        let mut world = WorldState::new(2, 7);
        world.apply_legal(27);
        let obs = world.observation();
        let a = WorldState::determinize(&obs, &mut Rng(8));
        let b = WorldState::determinize(&obs, &mut Rng(9));
        assert_ne!(a, b);
        assert_eq!(a.observation(), b.observation());
        let mut batched = false;
        for crn in [false, true] {
            for budget in [1, 3, 17, 128] {
                for width in [1, 3, 16] {
                    let config = Config::default();
                    let mut serial = Search::new(a.observation(), budget, Mode::Gumbel, 44, config)
                        .with_crn(crn);
                    let mut wave = WaveSearch::new(
                        Search::new(b.observation(), budget, Mode::Gumbel, 44, config)
                            .with_crn(crn),
                        width,
                    );
                    while let Some(o) = serial.request() {
                        let (p, v) = evaluation(&o);
                        serial.accept(&p, v);
                    }
                    loop {
                        let leaves = wave.request(None);
                        if leaves.is_empty() {
                            break;
                        }
                        batched |= leaves.len() > 1;
                        wave.accept(leaves.iter().map(evaluation).collect());
                    }
                    assert_eq!(wave.inner.root_stats(), serial.root_stats());
                    assert_eq!(wave.inner.result(), serial.result());
                    assert_eq!(wave.inner.completed, budget);
                    assert!(obs.legal_actions().contains(&wave.inner.result().0));
                }
            }
        }
        assert!(batched);
    }
}

#[cfg(test)]
#[test]
#[ignore = "local CPU profile"]
fn dag_profile() {
    for budget in [128, 512, 1024] {
        let start = Instant::now();
        let mut hits = 0u64;
        let mut queries = 0u64;
        for seed in 0..128 {
            let mut search = Search::new(
                WorldState::new(2, seed).observation(),
                budget,
                Mode::Puct,
                seed,
                Config::default(),
            );
            while search.request().is_some() {
                search.accept(&[0.; ACTION_COUNT], [0.5, 0.5, 0., 0.]);
            }
            std::hint::black_box(search.result());
            let (h, q) = search.dag_stats();
            hits += h;
            queries += q;
        }
        println!("{budget} {:?} {hits}/{queries}", start.elapsed());
    }
}
