pub mod actions;
pub mod arena;
pub mod bots;
pub mod catalog;
pub mod game;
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

    fn outcomes(&self) -> Vec<Option<Vec<f64>>> {
        self.worlds.iter().map(WorldState::outcome).collect()
    }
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
    m.add_function(wrap_pyfunction!(nobles, m)?)?;
    m.add_function(wrap_pyfunction!(play_match, m)?)?;
    m.add_function(wrap_pyfunction!(solo_turns, m)?)?;
    m.add_class::<GameBatch>()?;
    m.add("OBS_SIZE", OBS_SIZE)?;
    m.add("ACTION_COUNT", ACTION_COUNT)?;
    Ok(())
}
