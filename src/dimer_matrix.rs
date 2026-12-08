use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use rayon::prelude::*;

use crate::MatrixError;
use crate::dimer;
use crate::hairpin::{self, HairpinMode, HairpinPrecompute};
use crate::matrix::EnergyMatrix;
use crate::params::{Model, Params};
use crate::workers::Workers;

/// Pairwise DNA duplex energies with reusable hairpin preprocessing.
pub struct DimerMatrixCalculator {
    params: Arc<Params>,
    temperature: f64,
    mode: HairpinMode,
    workers: Workers,
    hairpins: HashMap<String, Arc<HairpinPrecompute>>,
    pairs: HashMap<(String, String), f32>,
}

impl DimerMatrixCalculator {
    /// Create a Mathews 2004 DNA calculator. A thread limit of zero selects up
    /// to eight available logical CPUs.
    pub fn new(
        temperature: f64,
        threads: usize,
        hairpin_mode: HairpinMode,
    ) -> Result<Self, MatrixError> {
        Ok(Self {
            params: Params::shared(Model::Mathews2004, temperature)?,
            temperature,
            mode: hairpin_mode,
            workers: Workers::new(threads),
            hairpins: HashMap::new(),
            pairs: HashMap::new(),
        })
    }

    /// Precompute tail and side-branch hairpin energies for one DNA oligo.
    pub fn precompute_hairpins(&self, sequence: &str) -> Result<HairpinPrecompute, MatrixError> {
        validate_sequence(sequence)?;
        let encoded = encode(sequence.as_bytes());
        Ok(hairpin::precompute(
            &encoded,
            &self.params,
            self.temperature,
            self.mode,
        ))
    }

    /// Compute one duplex energy. Missing hairpin tables are precomputed here.
    pub fn energy(
        &self,
        first: &str,
        second: &str,
        first_hairpins: Option<&HairpinPrecompute>,
        second_hairpins: Option<&HairpinPrecompute>,
    ) -> Result<f32, MatrixError> {
        validate_sequence(first)?;
        validate_sequence(second)?;
        if first_hairpins.is_some_and(|value| {
            !value.matches(&encode(first.as_bytes()), self.temperature, self.mode)
        }) || second_hairpins.is_some_and(|value| {
            !value.matches(&encode(second.as_bytes()), self.temperature, self.mode)
        }) {
            return Err(MatrixError::InvalidInput(
                "Precomputed hairpins must match the sequence, temperature and hairpin mode",
            ));
        }
        let (first, second, first_hairpins, second_hairpins) = if first <= second {
            (first, second, first_hairpins, second_hairpins)
        } else {
            (second, first, second_hairpins, first_hairpins)
        };
        Ok(dimer::energy(
            first.as_bytes(),
            second.as_bytes(),
            &self.params,
            self.temperature,
            self.mode,
            first_hairpins,
            second_hairpins,
        ))
    }

    /// Return a symmetric square matrix, computing each unordered sequence
    /// pair at most once. Repeated input sequences reuse the same cache entry.
    pub fn matrix(&mut self, oligos: &[String]) -> Result<EnergyMatrix, MatrixError> {
        for sequence in oligos {
            validate_sequence(sequence)?;
        }

        let mut ids_by_sequence = HashMap::new();
        let mut unique = Vec::new();
        let mut ids = Vec::with_capacity(oligos.len());
        for sequence in oligos {
            let id = match ids_by_sequence.get(sequence) {
                Some(&id) => id,
                None => {
                    let id = unique.len();
                    unique.push(sequence.clone());
                    ids_by_sequence.insert(sequence.clone(), id);
                    id
                }
            };
            ids.push(id);
        }

        for sequence in &unique {
            if !self.hairpins.contains_key(sequence) {
                let prepared = self.precompute_hairpins(sequence)?;
                self.hairpins.insert(sequence.clone(), Arc::new(prepared));
            }
        }

        let mut jobs = Vec::new();
        let mut queued = HashSet::new();
        for first in 0..unique.len() {
            for second in first..unique.len() {
                let key = canonical_pair(&unique[first], &unique[second]);
                if !self.pairs.contains_key(&key) && queued.insert(key.clone()) {
                    jobs.push(key);
                }
            }
        }

        let params = &self.params;
        let hairpins = &self.hairpins;
        let temperature = self.temperature;
        let mode = self.mode;
        let calculate = |(first, second): &(String, String)| {
            let energy = dimer::energy(
                first.as_bytes(),
                second.as_bytes(),
                params,
                temperature,
                mode,
                Some(&hairpins[first]),
                Some(&hairpins[second]),
            );
            ((first.clone(), second.clone()), energy)
        };
        let results = if let Some(pool) = self.workers.pool_for(jobs.len())? {
            pool.install(|| jobs.par_iter().map(calculate).collect::<Vec<_>>())
        } else {
            jobs.iter().map(calculate).collect::<Vec<_>>()
        };
        self.pairs.extend(results);

        let cells = ids
            .len()
            .checked_mul(ids.len())
            .ok_or_else(|| MatrixError::Allocation("Matrix too large".into()))?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(cells)
            .map_err(|error| MatrixError::Allocation(error.to_string()))?;
        for &first in &ids {
            for &second in &ids {
                let key = canonical_pair(&unique[first], &unique[second]);
                values.push(self.pairs[&key]);
            }
        }
        Ok(EnergyMatrix::from_values((ids.len(), ids.len()), values))
    }
}

fn validate_sequence(sequence: &str) -> Result<(), MatrixError> {
    if sequence.is_empty()
        || !sequence
            .bytes()
            .all(|base| matches!(base, b'A' | b'C' | b'G' | b'T'))
    {
        return Err(MatrixError::InvalidInput(
            "Each oligo must be a non-empty uppercase A/C/G/T sequence",
        ));
    }
    Ok(())
}

fn encode(sequence: &[u8]) -> Vec<u8> {
    sequence
        .iter()
        .map(|base| match base {
            b'A' => 1,
            b'C' => 2,
            b'G' => 3,
            b'T' => 4,
            _ => 0,
        })
        .collect()
}

fn canonical_pair(first: &str, second: &str) -> (String, String) {
    if first <= second {
        (first.to_owned(), second.to_owned())
    } else {
        (second.to_owned(), first.to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matrix_is_symmetric_and_deduplicates_repeated_oligos() {
        let mut calculator = DimerMatrixCalculator::new(37.0, 2, HairpinMode::Fast).unwrap();
        let oligos = ["GGGGGG".into(), "CCCCCC".into(), "GGGGGG".into()];
        let matrix = calculator.matrix(&oligos).unwrap();
        assert_eq!(matrix.shape(), (3, 3));
        assert_eq!(matrix.as_slice()[1], matrix.as_slice()[3]);
        assert_eq!(matrix.as_slice()[0], matrix.as_slice()[6]);
        assert_eq!(calculator.pairs.len(), 3);
    }

    #[test]
    fn prepared_energy_matches_matrix_cell() {
        let mut calculator = DimerMatrixCalculator::new(37.0, 1, HairpinMode::Full).unwrap();
        let first = "GGGGGG";
        let second = "CCCCCC";
        let first_hairpins = calculator.precompute_hairpins(first).unwrap();
        let second_hairpins = calculator.precompute_hairpins(second).unwrap();
        let expected = calculator
            .energy(first, second, Some(&first_hairpins), Some(&second_hairpins))
            .unwrap();
        let matrix = calculator.matrix(&[first.into(), second.into()]).unwrap();
        assert_eq!(matrix.as_slice()[1], expected);
    }

    #[test]
    fn empty_matrix_preserves_square_shape() {
        let mut calculator = DimerMatrixCalculator::new(37.0, 1, HairpinMode::Fast).unwrap();
        let matrix = calculator.matrix(&[]).unwrap();
        assert_eq!(matrix.shape(), (0, 0));
        assert!(matrix.as_slice().is_empty());
    }

    #[test]
    fn energy_rejects_hairpins_from_another_sequence() {
        let calculator = DimerMatrixCalculator::new(37.0, 1, HairpinMode::Fast).unwrap();
        let wrong_hairpins = calculator.precompute_hairpins("AAAAAA").unwrap();
        assert!(matches!(
            calculator.energy("GGGGGG", "CCCCCC", Some(&wrong_hairpins), None),
            Err(MatrixError::InvalidInput(_))
        ));
    }

    #[test]
    fn direct_energy_uses_order_independent_pairing() {
        let calculator = DimerMatrixCalculator::new(37.0, 1, HairpinMode::Fast).unwrap();
        let first = "GGTAGTCAACGT";
        let second = "ACGTTGACTACC";
        assert_eq!(
            calculator.energy(first, second, None, None).unwrap(),
            calculator.energy(second, first, None, None).unwrap()
        );
    }
}
