pub mod actions;
pub mod arena;
pub mod batch_search;
pub mod bots;
pub mod catalog;
pub mod deployment;
pub mod endgame;
pub mod game;
pub mod mcts;
pub mod ownership;
pub mod pool;
pub mod rng;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::actions::ACTION_COUNT;
use crate::game::{WorldState, OBS_SIZE};

type CardRow = (u8, u8, u8, [u8; 5]);
type NobleRow = (u8, [u8; 5]);
type MatchRow = (Option<Vec<f64>>, Vec<u8>, u32, [f64; 2]);

#[pyfunction]
fn gem_action_counts() -> Vec<[u8; 6]> {
    (30..60)
        .map(actions::gems_taken)
        .chain(actions::DISCARDS)
        .collect()
}

#[pyfunction]
fn ownership_labels(py: Python<'_>, rows: &[u8], actions: &[u8]) -> PyResult<Py<PyBytes>> {
    if rows.len() != actions.len() * OBS_SIZE {
        return Err(PyValueError::new_err("wrong ownership trajectory length"));
    }
    // Called with native observations and actions from completed games.
    let labels = ownership::labels(
        rows.as_chunks::<OBS_SIZE>()
            .0
            .iter()
            .zip(actions)
            .map(|(&r, &a)| (r, a)),
    );
    Ok(PyBytes::new(py, labels.as_flattened()).unbind())
}

#[pyfunction]
fn cards() -> Vec<CardRow> {
    catalog::CARDS
        .iter()
        .map(|c| (c.tier, c.bonus, c.points, c.cost))
        .collect()
}

#[pyfunction]
fn nobles() -> Vec<NobleRow> {
    catalog::NOBLES
        .iter()
        .map(|n| (n.points, n.requirements))
        .collect()
}

#[pyclass]
struct GameBatch {
    worlds: Vec<WorldState>,
}

#[pymethods]
impl GameBatch {
    #[new]
    fn new(players: usize, seeds: Vec<u64>) -> PyResult<Self> {
        if !(2..=4).contains(&players) {
            return Err(PyValueError::new_err("players must be 2, 3 or 4"));
        }
        Ok(Self {
            worlds: seeds
                .into_iter()
                .map(|s| WorldState::new(players, s))
                .collect(),
        })
    }

    fn observations(&self, py: Python<'_>) -> (Py<PyBytes>, Py<PyBytes>) {
        let (rows, masks) = py.allow_threads(|| {
            let mut rows = Vec::with_capacity(self.worlds.len() * OBS_SIZE);
            let mut masks = Vec::with_capacity(self.worlds.len() * ACTION_COUNT);
            for w in &self.worlds {
                let o = w.observation();
                rows.extend(o.encode());
                masks.extend(o.mask());
            }
            (rows, masks)
        });
        (
            PyBytes::new(py, &rows).unbind(),
            PyBytes::new(py, &masks).unbind(),
        )
    }

    /// One action per game. 255 is the inactive sentinel for terminal games.
    fn step(&mut self, py: Python<'_>, actions: Vec<u8>) -> PyResult<()> {
        if actions.len() != self.worlds.len() {
            return Err(PyValueError::new_err("one action per game required"));
        }
        let ok = py.allow_threads(|| {
            for (w, &a) in self.worlds.iter().zip(&actions) {
                if if w.done() {
                    a != 255
                } else {
                    !w.observation().legal_actions().contains(&a)
                } {
                    return false;
                }
            }
            for (w, a) in self.worlds.iter_mut().zip(actions) {
                if !w.done() {
                    w.apply_legal(a);
                }
            }
            true
        });
        if ok {
            Ok(())
        } else {
            Err(PyValueError::new_err("illegal batch action"))
        }
    }

    #[pyo3(signature = (indices, budgets, seeds, mode, options=None, crn=false))]
    fn search(
        &self,
        indices: Vec<usize>,
        budgets: Vec<u32>,
        seeds: Vec<u64>,
        mode: &str,
        options: Option<batch_search::SearchOptions>,
        crn: bool,
    ) -> PyResult<batch_search::SearchBatch> {
        let roots = indices
            .into_iter()
            .map(|i| {
                self.worlds
                    .get(i)
                    .map(WorldState::observation)
                    .ok_or_else(|| PyValueError::new_err("game index out of range"))
            })
            .collect::<PyResult<Vec<_>>>()?;
        batch_search::SearchBatch::new(roots, budgets, seeds, mode, options, crn)
    }

    fn baseline(&self, py: Python<'_>, index: usize, seed: u64, sims: u32) -> PyResult<u8> {
        let world = self
            .worlds
            .get(index)
            .filter(|w| !w.done())
            .ok_or_else(|| PyValueError::new_err("inactive game"))?;
        Ok(py.allow_threads(|| {
            let o = world.observation();
            let mut rng = rng::Rng(seed);
            if sims == 0 {
                bots::l1(&o, &mut rng)
            } else {
                bots::l2(&o, sims, &mut rng)
            }
        }))
    }

    fn scores(&self) -> Vec<Vec<u8>> {
        self.worlds.iter().map(WorldState::scores).collect()
    }

    fn outcomes(&self) -> Vec<Option<Vec<f64>>> {
        self.worlds.iter().map(WorldState::outcome).collect()
    }
}

#[pyfunction]
#[pyo3(signature = (row, budgets, seeds, crn=false, options=None, mode="puct"))]
fn observation_search(
    row: &[u8],
    budgets: Vec<u32>,
    seeds: Vec<u64>,
    crn: bool,
    options: Option<batch_search::SearchOptions>,
    mode: &str,
) -> PyResult<batch_search::SearchBatch> {
    let obs = deployment::decode(row).map_err(PyValueError::new_err)?;
    let roots = vec![obs; seeds.len()];
    batch_search::SearchBatch::new(roots, budgets, seeds, mode, options, crn)
}

#[pyfunction]
#[pyo3(signature = (row, budget, seed, crn=false, options=None, wave_batch_size=16))]
fn observation_wave_search(
    row: &[u8],
    budget: u32,
    seed: u64,
    crn: bool,
    options: Option<batch_search::SearchOptions>,
    wave_batch_size: usize,
) -> PyResult<batch_search::WaveBatch> {
    let obs = deployment::decode(row).map_err(PyValueError::new_err)?;
    batch_search::WaveBatch::new(obs, budget, seed, crn, options, wave_batch_size)
}

#[pyfunction]
fn observation_endgame(row: &[u8]) -> PyResult<Option<u8>> {
    let obs = deployment::decode(row).map_err(PyValueError::new_err)?;
    Ok(endgame::proven_win(&obs))
}

#[pyfunction]
fn observation_mask(row: &[u8]) -> PyResult<Vec<u8>> {
    Ok(deployment::decode(row)
        .map_err(PyValueError::new_err)?
        .mask()
        .to_vec())
}

#[pyfunction]
fn observation_baseline(row: &[u8], seed: u64) -> PyResult<u8> {
    let obs = deployment::decode(row).map_err(PyValueError::new_err)?;
    Ok(bots::l1(&obs, &mut rng::Rng(seed)))
}

#[pyfunction]
fn play_match(
    py: Python<'_>,
    seed: u64,
    agent_seeds: [u64; 2],
    search: [bool; 2],
    sims: u32,
    limit: u32,
) -> MatchRow {
    let result = py.allow_threads(|| arena::play(seed, agent_seeds, search, sims, limit));
    (result.outcome, result.scores, result.turns, result.seconds)
}

#[pyfunction]
fn solo_turns(py: Python<'_>, seed: u64, limit: u32) -> Option<u32> {
    py.allow_threads(|| arena::solo(seed, limit))
}

#[pymodule]
fn _engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(cards, m)?)?;
    m.add_function(wrap_pyfunction!(gem_action_counts, m)?)?;
    m.add_function(wrap_pyfunction!(ownership_labels, m)?)?;
    m.add_function(wrap_pyfunction!(nobles, m)?)?;
    m.add_function(wrap_pyfunction!(play_match, m)?)?;
    m.add_function(wrap_pyfunction!(observation_search, m)?)?;
    m.add_function(wrap_pyfunction!(observation_wave_search, m)?)?;
    m.add_function(wrap_pyfunction!(observation_mask, m)?)?;
    m.add_function(wrap_pyfunction!(observation_endgame, m)?)?;
    m.add_function(wrap_pyfunction!(observation_baseline, m)?)?;
    m.add_function(wrap_pyfunction!(solo_turns, m)?)?;
    m.add_class::<GameBatch>()?;
    m.add_class::<batch_search::SearchBatch>()?;
    m.add_class::<batch_search::WaveBatch>()?;
    m.add_class::<pool::SelfPlayPool>()?;
    m.add("OBS_SIZE", OBS_SIZE)?;
    m.add("ACTION_COUNT", ACTION_COUNT)?;
    Ok(())
}
