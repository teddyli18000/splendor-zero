pub mod catalog;

use pyo3::prelude::*;

type CardRow = (u8, u8, u8, [u8; 5]);
type NobleRow = (u8, [u8; 5]);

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

#[pymodule]
fn _engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(cards, m)?)?;
    m.add_function(wrap_pyfunction!(nobles, m)?)?;
    Ok(())
}
