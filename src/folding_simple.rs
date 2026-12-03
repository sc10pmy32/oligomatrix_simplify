//! A simplified, parallelizable duplex-folding dynamic program.
//!
//! This module finds the minimum free energy of an inter-chain duplex. Unlike
//! `mfe_dimer`, it deliberately does not fold either strand independently.

use std::sync::Arc;

use rayon::prelude::*;

use crate::{MatrixError, Model, params::Params};

const INF: i32 = 10_000_000;
const MAX_INTERIOR: usize = 15;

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

pub(crate) fn fold_with_params(a: &[u8], b: &[u8], params: &Params) -> f32 {
    fold_with_params_limit(a, b, params, MAX_INTERIOR)
}

fn fold_with_params_limit(a: &[u8], b: &[u8], params: &Params, max_interior: usize) -> f32 {
    let n = a.len();
    let m = b.len();
    let first: Vec<_> = a.iter().map(|&value| base(value)).collect();
    let second: Vec<_> = b.iter().rev().map(|&value| base(value)).collect();
    let mut paired = vec![INF; n * m];
    let valid_pairs: Vec<Vec<(usize, u8)>> = first
        .iter()
        .map(|&first_base| {
            second
                .iter()
                .enumerate()
                .filter_map(|(j, &second_base)| {
                    let pair = PAIR[first_base as usize][second_base as usize];
                    (pair != 0).then_some((j, pair))
                })
                .collect()
        })
        .collect();

    for i in 0..n {
        for &(j, pair) in &valid_pairs[i] {
            let first_flank = if i > 0 { first[i - 1] } else { 0 };
            let second_flank = if j > 0 { second[j - 1] } else { 0 };
            let mut best = params.duplex_init + params.exterior(pair, first_flank, second_flank);
            for gap_i in 0..i.min(max_interior + 1) {
                let k = i - gap_i - 1;
                let max_gap_j = (max_interior - gap_i).min(j.saturating_sub(1));
                let min_l = j.saturating_sub(max_gap_j + 1);
                let previous_pairs = &valid_pairs[k];
                let first_candidate = previous_pairs.partition_point(|&(l, _)| l < min_l);
                let after_last_candidate = previous_pairs.partition_point(|&(l, _)| l < j);
                for &(l, previous_pair) in &previous_pairs[first_candidate..after_last_candidate] {
                    let gap_j = j - l - 1;
                    let previous = paired[k * m + l];
                    let local = params.internal(
                        gap_i,
                        gap_j,
                        previous_pair,
                        REVERSE[pair as usize],
                        first[k + 1],
                        second[l + 1],
                        first[i - 1],
                        second[j - 1],
                    );
                    best = best.min(previous + local);
                }
            }
            paired[i * m + j] = best;
        }
    }

    let mut best = 0;
    for (i, row) in valid_pairs.iter().enumerate() {
        for &(j, pair) in row {
            let second_flank = second.get(j + 1).copied().unwrap_or(0);
            let first_flank = first.get(i + 1).copied().unwrap_or(0);
            let energy = paired[i * m + j]
                + params.exterior(REVERSE[pair as usize], second_flank, first_flank);
            best = best.min(energy);
        }
    }

    best as f32 / 100.0
}

/// Minimum free energy of a single two-strand duplex.
///
/// This is a simplified inter-chain algorithm using the selected DNA/RNA
/// nearest-neighbor parameter model. It does not include independent folding
/// of each strand.
pub fn duplex_fold(a: &[u8], b: &[u8], temperature: f64, model: Model) -> Result<f32, MatrixError> {
    duplex_fold_with_max_interior(a, b, temperature, model, MAX_INTERIOR)
}

pub(crate) fn duplex_fold_with_max_interior(
    a: &[u8],
    b: &[u8],
    temperature: f64,
    model: Model,
    max_interior: usize,
) -> Result<f32, MatrixError> {
    validate(a)?;
    validate(b)?;
    let params = Params::shared(model, temperature)?;
    Ok(fold_with_params_limit(a, b, &params, max_interior))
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

    fn dense_fold_with_params(a: &[u8], b: &[u8], params: &Params) -> f32 {
        let n = a.len();
        let m = b.len();
        let first: Vec<_> = a.iter().map(|&value| base(value)).collect();
        let second: Vec<_> = b.iter().rev().map(|&value| base(value)).collect();
        let mut paired = vec![INF; n * m];

        for i in 0..n {
            for j in 0..m {
                let pair = PAIR[first[i] as usize][second[j] as usize];
                if pair == 0 {
                    continue;
                }

                let first_flank = if i > 0 { first[i - 1] } else { 0 };
                let second_flank = if j > 0 { second[j - 1] } else { 0 };
                let mut best =
                    params.duplex_init + params.exterior(pair, first_flank, second_flank);
                let first_k = i.saturating_sub(MAX_INTERIOR + 1);
                let first_l = j.saturating_sub(MAX_INTERIOR + 1);
                for k in first_k..i {
                    let gap_i = i - k - 1;
                    for l in first_l..j {
                        let gap_j = j - l - 1;
                        if gap_i + gap_j > MAX_INTERIOR {
                            continue;
                        }
                        let previous = paired[k * m + l];
                        if previous == INF {
                            continue;
                        }
                        let previous_pair = PAIR[first[k] as usize][second[l] as usize];
                        let local = params.internal(
                            gap_i,
                            gap_j,
                            previous_pair,
                            REVERSE[pair as usize],
                            first[k + 1],
                            second[l + 1],
                            first[i - 1],
                            second[j - 1],
                        );
                        best = best.min(previous + local);
                    }
                }
                paired[i * m + j] = best;
            }
        }

        let mut best = 0;
        for i in 0..n {
            for j in 0..m {
                let pair = PAIR[first[i] as usize][second[j] as usize];
                if pair == 0 {
                    continue;
                }
                let second_flank = second.get(j + 1).copied().unwrap_or(0);
                let first_flank = first.get(i + 1).copied().unwrap_or(0);
                best = best.min(
                    paired[i * m + j]
                        + params.exterior(REVERSE[pair as usize], second_flank, first_flank),
                );
            }
        }
        best as f32 / 100.0
    }

    #[test]
    fn sparse_pair_iteration_matches_dense_reference() {
        let params = Params::shared(Model::Mathews2004, 37.0).unwrap();
        let bases = [b'A', b'C', b'G', b'T'];
        let mut sequences = Vec::new();
        for length in 1..=3 {
            for code in 0..4usize.pow(length as u32) {
                let sequence = (0..length)
                    .map(|position| bases[(code / 4usize.pow(position as u32)) % 4])
                    .collect::<Vec<_>>();
                sequences.push(sequence);
            }
        }

        for a in &sequences {
            for b in &sequences {
                assert_eq!(
                    fold_with_params(a, b, &params),
                    dense_fold_with_params(a, b, &params),
                    "sequences: {} / {}",
                    String::from_utf8_lossy(a),
                    String::from_utf8_lossy(b)
                );
            }
        }
    }

    #[test]
    fn complementary_dna_returns_negative_energy() {
        let energy = duplex_fold(b"GCGC", b"CGCG", 37.0, Model::Mathews2004).unwrap();
        assert!(energy <= 0.0);
    }

    #[test]
    fn no_compatible_pair_is_not_positive() {
        let energy = duplex_fold(b"AAAA", b"AAAA", 37.0, Model::Mathews2004).unwrap();
        assert_eq!(energy, 0.0);
    }

    #[test]
    fn batch_preserves_order() {
        let pairs: Vec<(&[u8], &[u8])> = vec![(b"GCGC", b"CGCG"), (b"AAAA", b"AAAA")];
        let batch = duplex_fold_batch(&pairs, 37.0, Model::Mathews2004, 2).unwrap();
        assert_eq!(batch.len(), 2);
        assert_eq!(
            batch[0],
            duplex_fold(b"GCGC", b"CGCG", 37.0, Model::Mathews2004).unwrap()
        );
        assert_eq!(batch[1], 0.0);
    }

    #[test]
    fn invalid_sequence_is_rejected() {
        assert!(duplex_fold(b"ACGU", b"ACGT", 37.0, Model::Mathews2004).is_err());
    }
}
