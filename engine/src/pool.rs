//! Bounded continuous self-play. A slot owns its world, tree and RNG.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;

use crate::actions::ACTION_COUNT;
use crate::game::{ActorObservation, WorldState, OBS_SIZE};
use crate::mcts::{Config, Mode, Policy, Search, Values};
use crate::rng::Rng;

// Float32 policy on the wire, converted to the existing float16 replay ABI in Python.
const ROW_SIZE: usize = OBS_SIZE + ACTION_COUNT + ACTION_COUNT * 4 + 16 + 8 + 1;
type Requests = (Vec<usize>, Py<PyBytes>, Py<PyBytes>);
type CompletedRow = (usize, u32, usize, usize, f64, f64, Option<Py<PyBytes>>);

#[derive(Clone, Copy)]
struct Settings {
    players: usize,
    fast: u32,
    full: u32,
    full_prob: f64,
    limit: u32,
    mode: Mode,
    config: Config,
    fast_m: usize,
    full_m: usize,
    crn: bool,
    ownership: bool,
    dense: bool,
    endgame_cert: bool,
}

const Q_SLOTS: usize = 16;

// Sparse supervision from actual visited root edges only.
struct Dense {
    cert: bool,
    kl: f32,
    actions: [u8; Q_SLOTS],
    visits: [u32; Q_SLOTS],
    values: [f32; Q_SLOTS],
}

impl Dense {
    fn new(cert: bool, kl: f32, search: Option<&Search>) -> Self {
        let mut result = Self {
            cert,
            kl,
            actions: [255; Q_SLOTS],
            visits: [0; Q_SLOTS],
            values: [0.0; Q_SLOTS],
        };
        if let Some(search) = search {
            let mut stats = search.root_stats().unwrap();
            stats.retain(|&(_, n, _, _)| n > 0);
            stats.sort_by_key(|&(a, n, _, _)| (std::cmp::Reverse(n), a));
            for (i, (a, n, sum, _)) in stats.into_iter().take(Q_SLOTS).enumerate() {
                result.actions[i] = a;
                result.visits[i] = n;
                result.values[i] = sum / n as f32;
            }
        }
        result
    }

    fn write(&self, action: u8, bytes: &mut Vec<u8>) {
        bytes.push(action);
        bytes.push(u8::from(self.cert));
        bytes.extend(self.kl.to_le_bytes());
        bytes.extend(self.actions);
        for n in self.visits {
            bytes.extend(n.to_le_bytes());
        }
        for q in self.values {
            bytes.extend(q.to_le_bytes());
        }
    }
}

struct Move {
    obs: [u8; OBS_SIZE],
    mask: [u8; ACTION_COUNT],
    policy: Option<Box<Policy>>,
    action: u8,
    dense: Option<Box<Dense>>,
}

struct Game {
    id: usize,
    world: WorldState,
    rng: Rng,
    root: ActorObservation,
    search: Search,
    full: bool,
    trajectory: Vec<Move>,
    full_samples: usize,
    entropy: f64,
    kl: f64,
    cert: Option<u8>,
    simulations: u64,
}

#[derive(Debug, PartialEq)]
struct Completed {
    id: usize,
    turns: u32,
    decisions: usize,
    full_samples: usize,
    entropy: f64,
    kl: f64,
    records: Option<Vec<u8>>,
    simulations: u64,
}

enum Progress {
    Leaf(ActorObservation),
    Finished(Completed),
}

impl Game {
    fn make_search(root: &ActorObservation, rng: &mut Rng, cfg: Settings) -> (Search, bool) {
        let full = (rng.next_u64() >> 11) as f64 / 9007199254740992.0 < cfg.full_prob;
        let mut config = cfg.config;
        config.max_considered = if full { cfg.full_m } else { cfg.fast_m };
        let budget = if full { cfg.full } else { cfg.fast };
        (
            Search::new(root.clone(), budget, cfg.mode, rng.next_u64(), config).with_crn(cfg.crn),
            full,
        )
    }

    fn new(id: usize, seed: u64, cfg: Settings) -> Self {
        let mut rng = Rng(seed);
        let world = WorldState::new(cfg.players, rng.next_u64());
        let root = world.observation();
        let (search, full) = Self::make_search(&root, &mut rng, cfg);
        let cert = cfg
            .endgame_cert
            .then(|| crate::endgame::proven_win(&root))
            .flatten();
        Self {
            id,
            world,
            rng,
            root,
            search,
            full,
            trajectory: Vec::new(),
            full_samples: 0,
            entropy: 0.0,
            kl: 0.0,
            cert,
            simulations: 0,
        }
    }

    fn finish(&mut self, cfg: Settings, outcome: Option<Vec<f64>>) -> Completed {
        let turns = self.world.turns();
        let decisions = self.trajectory.len();
        let records = outcome.map(|outcome| {
            let scores = self.world.scores();
            let ownership = cfg.ownership.then(|| {
                crate::ownership::labels(self.trajectory.iter().map(|step| (step.obs, step.action)))
            });
            let mut bytes = Vec::with_capacity(
                decisions
                    * (ROW_SIZE
                        + if cfg.ownership {
                            crate::ownership::LABELS
                        } else {
                            0
                        }
                        + if cfg.dense { 150 } else { 0 }),
            );
            for (index, step) in self.trajectory.drain(..).enumerate() {
                let actor = step.obs[1] as usize;
                let before = u32::from_le_bytes(step.obs[4..8].try_into().unwrap());
                let other = scores
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| *i != actor)
                    .map(|(_, &s)| s)
                    .max()
                    .unwrap();
                bytes.extend(step.obs);
                bytes.extend(step.mask);
                let full = step.policy.is_some();
                let policy = step.policy.as_deref().unwrap_or(&[0.0; ACTION_COUNT]);
                for &x in policy {
                    bytes.extend(x.to_le_bytes());
                }
                for i in 0..4 {
                    let v = if i < cfg.players {
                        outcome[(actor + i) % cfg.players] as f32
                    } else {
                        0.0
                    };
                    bytes.extend(v.to_le_bytes());
                }
                bytes.extend(((turns - before) as f32).to_le_bytes());
                bytes.extend((scores[actor] as f32 - other as f32).to_le_bytes());
                bytes.push(u8::from(full));
                if let Some(labels) = &ownership {
                    bytes.extend(labels[index]);
                }
                if let Some(dense) = step.dense {
                    dense.write(step.action, &mut bytes);
                }
            }
            bytes
        });
        Completed {
            id: self.id,
            turns,
            decisions,
            full_samples: if records.is_some() {
                self.full_samples
            } else {
                0
            },
            entropy: if records.is_some() { self.entropy } else { 0.0 },
            kl: if records.is_some() { self.kl } else { 0.0 },
            records,
            simulations: self.simulations,
        }
    }

    fn advance(&mut self, cfg: Settings) -> Progress {
        loop {
            let (action, policy, dense) = if let Some(action) = self.cert {
                let mut target = [0.0; ACTION_COUNT];
                target[action as usize] = 1.0;
                (
                    action,
                    Some(Box::new(target)),
                    Some(Box::new(Dense::new(true, 0.0, None))),
                )
            } else {
                if let Some(leaf) = self.search.request() {
                    return Progress::Leaf(leaf);
                }
                let (action, target) = self.search.result();
                self.simulations += u64::from(if self.full { cfg.full } else { cfg.fast });
                let mut kl = 0.0;
                let policy = if self.full {
                    let (entropy, divergence) = self.search.policy_metrics_for(&target);
                    kl = divergence;
                    self.entropy += f64::from(entropy);
                    self.kl += f64::from(kl);
                    self.full_samples += 1;
                    Some(Box::new(target))
                } else {
                    None
                };
                let dense = cfg
                    .dense
                    .then(|| Box::new(Dense::new(false, kl, self.full.then_some(&self.search))));
                (action, policy, dense)
            };
            self.trajectory.push(Move {
                obs: self.root.encode(),
                mask: self.root.mask(),
                policy,
                action,
                dense,
            });
            self.world.apply_legal(action);
            let outcome = self.world.outcome();
            if outcome.is_some() || self.world.turns() >= cfg.limit {
                return Progress::Finished(self.finish(cfg, outcome));
            }
            self.root = self.world.observation();
            (self.search, self.full) = Self::make_search(&self.root, &mut self.rng, cfg);
            self.cert = cfg
                .endgame_cert
                .then(|| crate::endgame::proven_win(&self.root))
                .flatten();
        }
    }
}

#[pyclass]
pub struct SelfPlayPool {
    cfg: Settings,
    seeds: Vec<u64>,
    next: usize,
    slots: Vec<Option<Game>>,
    pending: Vec<usize>,
    completed: Vec<Completed>,
    simulations: u64,
}

impl SelfPlayPool {
    fn build(cfg: Settings, seeds: Vec<u64>, slots: usize) -> Self {
        let next = slots.min(seeds.len());
        let slots = (0..next)
            .map(|id| Some(Game::new(id, seeds[id], cfg)))
            .collect();
        Self {
            cfg,
            seeds,
            next,
            slots,
            pending: Vec::new(),
            completed: Vec::new(),
            simulations: 0,
        }
    }

    fn collect(&mut self) -> Vec<(usize, ActorObservation)> {
        let cfg = self.cfg;
        let progress: Vec<_> = self
            .slots
            .par_iter_mut()
            .enumerate()
            .filter_map(|(i, slot)| slot.as_mut().map(|g| (i, g.advance(cfg))))
            .collect();
        let mut leaves = Vec::with_capacity(progress.len());
        // Indexed collection and serial refill in slot order make assignment deterministic.
        for (i, result) in progress {
            match result {
                Progress::Leaf(leaf) => leaves.push((i, leaf)),
                Progress::Finished(game) => {
                    self.simulations += game.simulations;
                    self.completed.push(game);
                    self.slots[i] = if self.next < self.seeds.len() {
                        let id = self.next;
                        self.next += 1;
                        let mut new = Game::new(id, self.seeds[id], cfg);
                        let Progress::Leaf(leaf) = new.advance(cfg) else {
                            unreachable!()
                        };
                        leaves.push((i, leaf));
                        Some(new)
                    } else {
                        None
                    };
                }
            }
        }
        self.pending = leaves.iter().map(|(i, _)| *i).collect();
        leaves
    }

    fn submit(&mut self, responses: Vec<(Policy, Values)>) {
        let mut responses = self.pending.drain(..).zip(responses).peekable();
        let aligned: Vec<_> = (0..self.slots.len())
            .map(|i| {
                if responses.peek().is_some_and(|(j, _)| *j == i) {
                    Some(responses.next().unwrap().1)
                } else {
                    None
                }
            })
            .collect();
        self.slots
            .par_iter_mut()
            .zip(aligned)
            .for_each(|(slot, response)| {
                if let Some((policy, value)) = response {
                    slot.as_mut().unwrap().search.accept(&policy, value);
                }
            });
    }
}

#[pymethods]
impl SelfPlayPool {
    #[new]
    #[allow(clippy::too_many_arguments)] // Preserve the Python constructor's existing arguments.
    #[pyo3(signature = (players, seeds, slots, budgets, limit, mode, options, crn=false, ownership=false, dense=false, endgame_cert=false))]
    fn new(
        players: usize,
        seeds: Vec<u64>,
        slots: usize,
        budgets: (u32, u32, f64),
        limit: u32,
        mode: &str,
        options: (f32, f32, String, usize, usize, f32),
        crn: bool,
        ownership: bool,
        dense: bool,
        endgame_cert: bool,
    ) -> PyResult<Self> {
        let (fast, full, full_prob) = budgets;
        let (c_visit, c_scale, q_norm, fast_m, full_m, gumbel_scale) = options;
        let mode = match mode {
            "gumbel" => Mode::Gumbel,
            "puct" => Mode::Puct,
            _ => return Err(PyValueError::new_err("unknown search mode")),
        };
        if !(2..=4).contains(&players)
            || seeds.is_empty()
            || slots == 0
            || fast == 0
            || full == 0
            || limit == 0
            || !(0.0..=1.0).contains(&full_prob)
            || (dense && !ownership)
            || (endgame_cert && !dense)
            || fast_m == 0
            || full_m == 0
            || !matches!(q_norm.as_str(), "none" | "minmax")
            || ![c_visit, c_scale, gumbel_scale]
                .iter()
                .all(|x| x.is_finite() && *x >= 0.0)
        {
            return Err(PyValueError::new_err("invalid pool configuration"));
        }
        let cfg = Settings {
            players,
            fast,
            full,
            full_prob,
            limit,
            mode,
            fast_m,
            full_m,
            crn,
            ownership,
            dense,
            endgame_cert,
            config: Config {
                c_visit,
                c_scale,
                q_norm: q_norm == "minmax",
                max_considered: full_m,
                gumbel_scale,
            },
        };
        Ok(Self::build(cfg, seeds, slots))
    }

    fn request(&mut self, py: Python<'_>) -> PyResult<Requests> {
        if !self.pending.is_empty() {
            return Err(PyValueError::new_err(
                "submit outstanding leaf evaluations first",
            ));
        }
        let leaves = py.allow_threads(|| self.collect());
        let mut rows = Vec::with_capacity(leaves.len() * OBS_SIZE);
        let mut masks = Vec::with_capacity(leaves.len() * ACTION_COUNT);
        for (_, o) in leaves {
            rows.extend(o.encode());
            masks.extend(o.mask());
        }
        Ok((
            self.pending.clone(),
            PyBytes::new(py, &rows).unbind(),
            PyBytes::new(py, &masks).unbind(),
        ))
    }

    fn accept(&mut self, py: Python<'_>, logits: &[u8], values: &[u8]) -> PyResult<()> {
        let responses = crate::batch_search::decode_responses(self.pending.len(), logits, values)?;
        py.allow_threads(|| self.submit(responses));
        Ok(())
    }

    fn simulations(&self) -> u64 {
        self.simulations
    }

    fn drain(&mut self, py: Python<'_>) -> Vec<CompletedRow> {
        self.completed
            .drain(..)
            .map(|g| {
                (
                    g.id,
                    g.turns,
                    g.decisions,
                    g.full_samples,
                    g.entropy,
                    g.kl,
                    g.records.map(|bytes| PyBytes::new(py, &bytes).unbind()),
                )
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(slots: usize, limit: u32) -> Vec<Completed> {
        let cfg = Settings {
            players: 2,
            fast: 2,
            full: 4,
            full_prob: 0.25,
            limit,
            mode: Mode::Gumbel,
            config: Config::default(),
            fast_m: 2,
            full_m: 4,
            crn: true,
            ownership: true,
            dense: false,
            endgame_cert: false,
        };
        let mut pool = SelfPlayPool::build(cfg, vec![42, 43, 44, 45, 46], slots);
        let mut finished = Vec::new();
        loop {
            let leaves = pool.collect();
            finished.append(&mut pool.completed);
            if leaves.is_empty() {
                break;
            }
            let responses = leaves
                .iter()
                .map(|_| {
                    (
                        std::array::from_fn(|i| -(i as f32) / 100.0),
                        [0.5, 0.5, 0.0, 0.0],
                    )
                })
                .collect();
            pool.submit(responses);
        }
        finished.sort_by_key(|g| g.id);
        assert_eq!(finished.len(), 5);
        for game in &finished {
            if let Some(rows) = &game.records {
                assert_eq!(
                    rows.len(),
                    (ROW_SIZE + crate::ownership::LABELS) * game.decisions
                );
            }
        }
        finished
    }

    #[test]
    fn slot_count_does_not_change_games() {
        let finished = run(1, 200);
        assert!(finished.iter().any(|g| g.records.is_some()));
        assert_eq!(finished, run(3, 200));
        let truncated = run(1, 1);
        assert!(truncated.iter().all(|g| g.records.is_none()));
        assert_eq!(truncated, run(3, 1));
    }
}
