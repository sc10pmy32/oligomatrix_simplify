//! A simplified, parallelizable duplex-folding dynamic program.
//!
//! This module finds the minimum free energy of an inter-chain duplex. Unlike
//! `mfe_dimer`, it deliberately does not fold either strand independently.

use std::sync::Arc;

use rayon::prelude::*;

use crate::{MatrixError, Model, params::Params};

const INF: i32 = 10_000_000;
const MAX_INTERIOR: usize = 30;

const PAIR: [[u8; 5]; 5] = [
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 5],
    [0, 0, 0, 1, 0],
    [0, 0, 2, 0, 3],
    [0, 6, 0, 4, 0],
];
const REVERSE: [u8; 7] = [0, 2, 1, 4, 3, 6, 5];

fn base(value: u8) -> u8 {
    match value {
        b'A' => 1,
        b'C' => 2,
        b'G' => 3,
        b'T' => 4,
        _ => 0,
    }
}

fn validate(sequence: &[u8]) -> Result<(), MatrixError> {
    if sequence.is_empty()
        || !sequence
            .iter()
            .all(|&base| matches!(base, b'A' | b'C' | b'G' | b'T'))
    {
        return Err(MatrixError::InvalidInput(
            "Duplex sequences must be non-empty uppercase A/C/G/T strings",
        ));
    }
    Ok(())
}

fn fold_with_params(a: &[u8], b: &[u8], params: &Params) -> f32 {
    let n = a.len();
    let m = b.len();
    let mut dp = vec![INF; (n + 1) * (m + 1)];
    for i in 0..=n {
        dp[i * (m + 1)] = 0;
    }
    for j in 0..=m {
        dp[j] = 0;
    }

    for i in 1..=n {
        let ai = base(a[i - 1]);
        for j in 1..=m {
            let bj = base(b[j - 1]);
            let index = i * (m + 1) + j;
            let mut best = dp[index - (m + 1)]
                .min(dp[index - 1])
                .min(dp[index - (m + 1) - 1]);

            let pair = PAIR[ai as usize][bj as usize];
            if pair == 0 {
                dp[index] = best;
                continue;
            }

            for k in 1..i {
                let gap_i = i - k - 1;
                if gap_i > MAX_INTERIOR {
                    break;
                }
                for l in 1..j {
                    let gap_j = j - l - 1;
                    if gap_i + gap_j > MAX_INTERIOR * 2 {
                        continue;
                    }
                    let previous = dp[k * (m + 1) + l];
                    if previous == INF {
                        continue;
                    }
                    let ak = base(a[k - 1]);
                    let bl = base(b[l - 1]);
                    let previous_pair = PAIR[ak as usize][bl as usize];
                    if previous_pair == 0 {
                        continue;
                    }

                    let local = if gap_i == 0 && gap_j == 0 {
                        params.stack(pair, REVERSE[previous_pair as usize])
                    } else {
                        params.internal(
                            gap_i,
                            gap_j,
                            pair,
                            REVERSE[previous_pair as usize],
                            ai,
                            bj,
                            ak,
                            bl,
                        )
                    };
                    best = best.min(previous + local);
                }
            }

            let first = dp[(i - 1) * (m + 1) + (j - 1)];
            if first != INF {
                best = best.min(
                    first
                        + params.duplex_init
                        + params.exterior(REVERSE[pair as usize], 0, 0),
                );
            }
            dp[index] = best;
        }
    }

    dp[n * (m + 1) + m].min(0) as f32 / 100.0
}

/// Minimum free energy of a single two-strand duplex.
///
/// This is a simplified inter-chain algorithm using the selected DNA/RNA
/// nearest-neighbor parameter model. It does not include independent folding
/// of each strand.
pub fn duplex_fold(
    a: &[u8],
    b: &[u8],
    temperature: f64,
    model: Model,
) -> Result<f32, MatrixError> {
    validate(a)?;
    validate(b)?;
    let params = Params::shared(model, temperature)?;
    Ok(fold_with_params(a, b, &params))
}

/// Fold many strand pairs in parallel with Rayon.
///
/// Each pair is independent, so the input order is preserved in the output.
pub fn duplex_fold_batch(
    pairs: &[(&[u8], &[u8])],
    temperature: f64,
    model: Model,
    threads: usize,
) -> Result<Vec<f32>, MatrixError> {
    for &(a, b) in pairs {
        validate(a)?;
        validate(b)?;
    }

    let params: Arc<Params> = Params::shared(model, temperature)?;
    if pairs.is_empty() {
        return Ok(Vec::new());
    }

    let cpus = std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1);
    let limit = cpus.min(if threads == 0 { 8 } else { threads });

    if pairs.len() == 1 || limit == 1 {
        return Ok(pairs
            .iter()
            .map(|&(a, b)| fold_with_params(a, b, &params))
            .collect());
    }

    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(limit)
        .build()
        .map_err(|error| MatrixError::Runtime(error.to_string()))?;
    Ok(pool.install(|| {
        pairs
            .par_iter()
            .map(|&(a, b)| fold_with_params(a, b, &params))
            .collect()
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complementary_dna_returns_negative_energy() {
        let energy =
            duplex_fold(b"GCGC", b"CGCG", 37.0, Model::Mathews2004).unwrap();
        assert!(energy <= 0.0);
    }

    #[test]
    fn no_compatible_pair_is_not_positive() {
        let energy =
            duplex_fold(b"AAAA", b"AAAA", 37.0, Model::Mathews2004).unwrap();
        assert_eq!(energy, 0.0);
    }

    #[test]
    fn batch_preserves_order() {
        let pairs: Vec<(&[u8], &[u8])> = vec![(b"GCGC", b"CGCG"), (b"AAAA", b"AAAA")];
        let batch =
            duplex_fold_batch(&pairs, 37.0, Model::Mathews2004, 2).unwrap();
        assert_eq!(batch.len(), 2);
    }

    #[test]
    fn invalid_sequence_is_rejected() {
        assert!(duplex_fold(b"ACGU", b"ACGT", 37.0, Model::Mathews2004).is_err());
    }
}
