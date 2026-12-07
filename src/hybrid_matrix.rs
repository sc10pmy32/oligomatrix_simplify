use rayon::prelude::*;

use crate::MatrixError;
use crate::folding;
use crate::folding_simple;
use crate::matrix::{EnergyMatrix, validate_axis};
use crate::params::Params;
use crate::workers::Workers;

const MAX_PAIR_LENGTH: usize = 32_700;
pub const DEFAULT_HYBRID_GAP: f32 = 5.0;

/// Calculate a symmetric hybrid matrix using only the CPU folding routines.
pub(crate) fn calculate(
    sequences: &[String],
    gap: f32,
    params: &Params,
    workers: &mut Workers,
    gpu_enabled: bool,
) -> Result<EnergyMatrix, MatrixError> {
    if gpu_enabled {
        return Err(MatrixError::Runtime(
            "Hybrid matrix currently supports the CPU backend only".into(),
        ));
    }
    if !gap.is_finite() || gap < 0.0 {
        return Err(MatrixError::InvalidInput(
            "Hybrid matrix gap must be finite and non-negative",
        ));
    }

    let longest = validate_axis(sequences)?;
    let n = sequences.len();
    let cells = n
        .checked_mul(n)
        .ok_or_else(|| MatrixError::Allocation("Matrix too large".into()))?;
    if cells != 0 && longest.saturating_mul(2) > MAX_PAIR_LENGTH {
        return Err(MatrixError::InvalidInput(
            "Combined fragment length exceeds 32700",
        ));
    }

    let mut values = Vec::new();
    values
        .try_reserve_exact(cells)
        .map_err(|error| MatrixError::Allocation(error.to_string()))?;
    values.resize(cells, 0.0);
    if n == 0 {
        return Ok(EnergyMatrix {
            shape: (0, 0),
            values,
        });
    }

    let monomers: Vec<_> = if let Some(pool) = workers.pool_for(sequences.len())? {
        pool.install(|| {
            sequences
                .par_iter()
                .map(|sequence| folding::monomer(sequence.as_bytes(), params))
                .collect()
        })
    } else {
        sequences
            .iter()
            .map(|sequence| folding::monomer(sequence.as_bytes(), params))
            .collect()
    };
    let exact_pairs: Vec<_> = (0..n.saturating_sub(1)).collect();
    let exact_energies: Vec<f32> = if let Some(pool) = workers.pool_for(exact_pairs.len())? {
        pool.install(|| {
            exact_pairs
                .par_iter()
                .map(|&i| {
                    folding::dimer(
                        sequences[i].as_bytes(),
                        sequences[i + 1].as_bytes(),
                        monomers[i + 1],
                        params,
                    )
                })
                .collect()
        })
    } else {
        exact_pairs
            .iter()
            .map(|&i| {
                folding::dimer(
                    sequences[i].as_bytes(),
                    sequences[i + 1].as_bytes(),
                    monomers[i + 1],
                    params,
                )
            })
            .collect()
    };

    let upper_pairs: Vec<_> = (0..n)
        .flat_map(|i| (i + 1..n).map(move |j| (i, j)))
        .filter(|&(i, j)| j != i + 1)
        .collect();
    let calculate_pair = |&(i, j): &(usize, usize)| {
        let a = sequences[i].as_bytes();
        let b = sequences[j].as_bytes();
        let simple = folding_simple::fold_with_params(a, b, params);
        let energy =
            if needs_mfe_recalculation(simple, exact_energies[i], exact_energies[j - 1], gap) {
                folding::dimer(a, b, monomers[j], params)
            } else {
                simple
            };
        (i, j, energy)
    };
    let calculated: Vec<_> = if let Some(pool) = workers.pool_for(upper_pairs.len())? {
        pool.install(|| upper_pairs.par_iter().map(calculate_pair).collect())
    } else {
        upper_pairs.iter().map(calculate_pair).collect()
    };

    for i in 0..n {
        values[i * n + i] = folding_simple::fold_with_params(
            sequences[i].as_bytes(),
            sequences[i].as_bytes(),
            params,
        );
        if i + 1 < n {
            values[i * n + i + 1] = exact_energies[i];
            values[(i + 1) * n + i] = exact_energies[i];
        }
    }
    for (i, j, energy) in calculated {
        values[i * n + j] = energy;
        values[j * n + i] = energy;
    }

    Ok(EnergyMatrix {
        shape: (n, n),
        values,
    })
}

fn needs_mfe_recalculation(simple: f32, left: f32, right: f32, gap: f32) -> bool {
    let adjusted = simple - gap;
    adjusted >= left || adjusted >= right
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gap_recalculates_when_either_directional_neighbor_check_fails() {
        assert!(!needs_mfe_recalculation(-20.0, -10.0, -8.0, 5.0));
        assert!(needs_mfe_recalculation(-12.0, -18.0, -10.0, 5.0));
        assert!(needs_mfe_recalculation(-12.0, -10.0, -18.0, 5.0));
        assert!(needs_mfe_recalculation(-5.0, -10.0, -8.0, 5.0));
    }
}
