//! Python transport: contiguous leaf requests and one response per pending leaf.
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rayon::prelude::*;
use std::time::{Duration, Instant};

use crate::actions::ACTION_COUNT;
use crate::game::{ActorObservation, OBS_SIZE};
use crate::mcts::{Config, Mode, Policy, Search, Values};

pub type SearchOptions = (f32, f32, String, Vec<usize>, f32);

type Requests = (Vec<usize>, Py<PyBytes>, Py<PyBytes>);

#[pyclass]
pub struct SearchBatch {
    searches: Vec<Search>,
    pending: Vec<usize>,
    mode: Mode,
}

impl SearchBatch {
    pub fn new(
        roots: Vec<ActorObservation>,
        budgets: Vec<u32>,
        seeds: Vec<u64>,
        mode: &str,
        options: Option<SearchOptions>,
        crn: bool,
    ) -> PyResult<Self> {
        let mode = match mode {
            "gumbel" => Mode::Gumbel,
            "puct" => Mode::Puct,
            "bifv" => Mode::Bifv,
            _ => return Err(PyValueError::new_err("unknown search mode")),
        };
        if roots.len() != budgets.len()
            || roots.len() != seeds.len()
            || budgets.contains(&0)
            || roots.iter().any(|o| o.legal_actions().is_empty())
        {
            return Err(PyValueError::new_err("invalid search batch"));
        }
        let (c_visit, c_scale, q_norm, max_considered, gumbel_scale) =
            options.unwrap_or_else(|| {
                (
                    50.0,
                    0.5,
                    "none".to_owned(),
                    budgets
                        .iter()
                        .map(|&b| {
                            if mode == Mode::Bifv {
                                ACTION_COUNT
                            } else if b <= 16 {
                                8
                            } else {
                                16
                            }
                        })
                        .collect(),
                    1.0,
                )
            });
        if ![c_visit, c_scale, gumbel_scale]
            .iter()
            .all(|x| x.is_finite() && *x >= 0.0)
            || !matches!(q_norm.as_str(), "none" | "minmax")
            || max_considered.len() != roots.len()
            || max_considered.contains(&0)
        {
            return Err(PyValueError::new_err("invalid search options"));
        }
        Ok(Self {
            searches: roots
                .into_iter()
                .zip(budgets)
                .zip(seeds)
                .zip(max_considered)
                .map(|(((o, b), s), m)| {
                    let mut search = Search::new(
                        o,
                        b,
                        mode,
                        s,
                        Config {
                            c_visit,
                            c_scale,
                            q_norm: q_norm == "minmax",
                            max_considered: m,
                            gumbel_scale,
                        },
                    )
                    .with_crn(crn);
                    if mode == Mode::Bifv {
                        search = search.with_candidate_cap(m);
                    }
                    search
                })
                .collect(),
            pending: Vec::new(),
            mode,
        })
    }
}

#[pymethods]
impl SearchBatch {
    #[pyo3(signature = (seconds=None))]
    fn request(&mut self, py: Python<'_>, seconds: Option<f64>) -> PyResult<Requests> {
        let deadline = match seconds {
            Some(s) if s.is_finite() && (0.0..=3600.0).contains(&s) => {
                Some(Instant::now() + Duration::from_secs_f64(s))
            }
            Some(_) => return Err(PyValueError::new_err("invalid request deadline")),
            None => None,
        };
        if !self.pending.is_empty() {
            return Err(PyValueError::new_err(
                "submit outstanding leaf evaluations first",
            ));
        }
        let leaves: Vec<_> = py.allow_threads(|| {
            self.searches
                .par_iter_mut()
                .enumerate()
                .filter_map(|(i, search)| {
                    if search.done() {
                        None
                    } else {
                        search.request_until(deadline).map(|o| (i, o))
                    }
                })
                .collect()
        });
        let mut rows = Vec::with_capacity(leaves.len() * OBS_SIZE);
        let mut masks = Vec::with_capacity(leaves.len() * ACTION_COUNT);
        for (i, o) in leaves {
            self.pending.push(i);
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
        let n = self.pending.len();
        let decoded = decode_responses(n, logits, values)?;
        let mut responses = self.pending.drain(..).zip(decoded).peekable();
        let mut aligned = Vec::with_capacity(self.searches.len());
        for i in 0..self.searches.len() {
            if responses.peek().is_some_and(|(j, _)| *j == i) {
                let (_, (p, v)) = responses.next().unwrap();
                aligned.push(Some((p, v)));
            } else {
                aligned.push(None);
            }
        }
        py.allow_threads(|| {
            self.searches
                .par_iter_mut()
                .zip(aligned)
                .for_each(|(s, response)| {
                    if let Some((p, v)) = response {
                        s.accept(&p, v);
                    }
                })
        });
        Ok(())
    }

    /// Aggregate completed root visits across independent PUCT/BIFV trees.
    /// Pending leaves are deliberately excluded; useful even before full budget.
    #[pyo3(signature = (locked_only=false))]
    fn partial_choice(&self, locked_only: bool) -> Option<(u8, u64)> {
        let mut visits = [0u64; ACTION_COUNT];
        let mut sums = [0.0f64; ACTION_COUNT];
        let mut priors = [0.0f64; ACTION_COUNT];
        let mut legal = [false; ACTION_COUNT];
        for tree in &self.searches {
            if let Some(stats) = tree.root_stats() {
                for (a, n, q, p) in stats {
                    let i = a as usize;
                    legal[i] = true;
                    visits[i] += u64::from(n);
                    sums[i] += f64::from(q);
                    priors[i] += f64::from(p);
                }
            }
        }
        let total_visits: u64 = visits.iter().sum();
        if self.mode == Mode::Bifv
            && !locked_only
            && self.searches.len() == 1
            && self.searches[0].done()
        {
            return Some((self.searches[0].result().0, total_visits));
        }
        let best = (0..ACTION_COUNT).filter(|&i| legal[i]).max_by(|&a, &b| {
            if self.mode == Mode::Bifv {
                let score = |i: usize| crate::mcts::bifv_score(visits[i], sums[i]);
                score(a)
                    .total_cmp(&score(b))
                    .then_with(|| priors[a].total_cmp(&priors[b]))
            } else {
                visits[a]
                    .cmp(&visits[b])
                    .then_with(|| sums[a].total_cmp(&sums[b]))
                    .then_with(|| priors[a].total_cmp(&priors[b]))
            }
        })?;
        if locked_only {
            let second = (0..ACTION_COUNT)
                .filter(|&i| legal[i] && i != best)
                .map(|i| visits[i])
                .max()
                .unwrap_or(0);
            let remaining: u64 = self.searches.iter().map(|s| u64::from(s.remaining())).sum();
            if visits[best] <= second + remaining {
                return None;
            }
        }
        Some((best as u8, total_visits))
    }

    fn dag_stats(&self) -> (u64, u64) {
        self.searches
            .iter()
            .fold((0u64, 0u64), |(hits, lookups), s| {
                let (h, l) = s.dag_stats();
                (hits + h, lookups + l)
            })
    }

    fn policy_metrics(&self) -> PyResult<Vec<(f32, f32)>> {
        if self.searches.iter().any(|s| !s.done()) {
            return Err(PyValueError::new_err("search not finished"));
        }
        Ok(self.searches.iter().map(Search::policy_metrics).collect())
    }

    fn results(&self, py: Python<'_>) -> PyResult<(Vec<u8>, Py<PyBytes>)> {
        if self.searches.iter().any(|s| !s.done()) || !self.pending.is_empty() {
            return Err(PyValueError::new_err("search not finished"));
        }
        let mut actions = Vec::with_capacity(self.searches.len());
        let mut policy = Vec::with_capacity(self.searches.len() * ACTION_COUNT * 4);
        for search in &self.searches {
            let (action, p) = search.result();
            actions.push(action);
            for x in p {
                policy.extend(x.to_le_bytes());
            }
        }
        Ok((actions, PyBytes::new(py, &policy).unbind()))
    }
}

pub(crate) fn decode_responses(
    n: usize,
    logits: &[u8],
    values: &[u8],
) -> PyResult<Vec<(Policy, Values)>> {
    if n == 0 || logits.len() != n * ACTION_COUNT * 4 || values.len() != n * 16 {
        return Err(PyValueError::new_err("wrong evaluation buffer size"));
    }
    let read = |b: &[u8]| f32::from_le_bytes(b.try_into().unwrap());
    let policies: Vec<_> = logits
        .as_chunks::<{ ACTION_COUNT * 4 }>()
        .0
        .iter()
        .map(|row| std::array::from_fn(|i| read(&row[i * 4..i * 4 + 4])))
        .collect();
    let outcomes: Vec<_> = values
        .as_chunks::<16>()
        .0
        .iter()
        .map(|row| std::array::from_fn(|i| read(&row[i * 4..i * 4 + 4])))
        .collect();
    if policies
        .iter()
        .any(|p: &[f32; ACTION_COUNT]| p.iter().any(|v| !v.is_finite()))
        || outcomes.iter().any(|v: &[f32; 4]| {
            v.iter().any(|x| !x.is_finite() || !(0.0..=1.0).contains(x))
                || (v.iter().sum::<f32>() - 1.0).abs() > 1e-3
        })
    {
        return Err(PyValueError::new_err("nonfinite policy or invalid outcome"));
    }
    Ok(policies.into_iter().zip(outcomes).collect())
}

#[pyclass]
pub struct WaveBatch {
    search: crate::mcts::WaveSearch,
}

impl WaveBatch {
    pub fn new(
        root: ActorObservation,
        budget: u32,
        seed: u64,
        crn: bool,
        options: Option<SearchOptions>,
        width: usize,
    ) -> PyResult<Self> {
        if width == 0 {
            return Err(PyValueError::new_err("wave batch size must be positive"));
        }
        let mut batch =
            SearchBatch::new(vec![root], vec![budget], vec![seed], "gumbel", options, crn)?;
        Ok(Self {
            search: crate::mcts::WaveSearch::new(batch.searches.pop().unwrap(), width),
        })
    }
}

#[pymethods]
impl WaveBatch {
    #[pyo3(signature = (seconds=None))]
    fn request(&mut self, py: Python<'_>, seconds: Option<f64>) -> PyResult<Requests> {
        let deadline = match seconds {
            Some(s) if s.is_finite() && (0.0..=3600.0).contains(&s) => {
                Some(Instant::now() + Duration::from_secs_f64(s))
            }
            Some(_) => return Err(PyValueError::new_err("invalid request deadline")),
            None => None,
        };
        if self.search.pending_len() != 0 {
            return Err(PyValueError::new_err(
                "submit outstanding leaf evaluations first",
            ));
        }
        let leaves = py.allow_threads(|| self.search.request(deadline));
        let mut rows = Vec::with_capacity(leaves.len() * OBS_SIZE);
        let mut masks = Vec::with_capacity(leaves.len() * ACTION_COUNT);
        for o in &leaves {
            rows.extend(o.encode());
            masks.extend(o.mask());
        }
        Ok((
            (0..leaves.len()).collect(),
            PyBytes::new(py, &rows).unbind(),
            PyBytes::new(py, &masks).unbind(),
        ))
    }

    fn accept(&mut self, py: Python<'_>, logits: &[u8], values: &[u8]) -> PyResult<()> {
        let decoded = decode_responses(self.search.pending_len(), logits, values)?;
        py.allow_threads(|| self.search.accept(decoded));
        Ok(())
    }

    #[pyo3(signature = (locked_only=false))]
    fn partial_choice(&self, locked_only: bool) -> Option<(u8, u64)> {
        self.search.partial_choice(locked_only)
    }

    fn dag_stats(&self) -> (u64, u64) {
        self.search.inner.dag_stats()
    }

    fn results(&self, py: Python<'_>) -> PyResult<(Vec<u8>, Py<PyBytes>)> {
        if !self.search.inner.done() || self.search.pending_len() != 0 {
            return Err(PyValueError::new_err("search not finished"));
        }
        let (action, policy) = self.search.inner.result();
        let bytes: Vec<_> = policy.iter().flat_map(|x| x.to_le_bytes()).collect();
        Ok((vec![action], PyBytes::new(py, &bytes).unbind()))
    }
}
