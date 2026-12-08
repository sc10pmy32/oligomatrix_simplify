use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use rayon::prelude::*;

use crate::MatrixError;
use crate::dimer;
use crate::dimer_fast::{self, PrecomputedOligo};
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
    pairs: HashMap<(Vec<u8>, Vec<u8>), f32>,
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
            pairs: HashMap::new(),
        })
    }

    /// Precompute tail and side-branch hairpin energies for one DNA oligo.
    pub fn precompute_hairpins(&self, sequence: &str) -> Result<HairpinPrecompute, MatrixError> {
        validate_sequence(sequence)?;
        let encoded = dimer_fast::encode(sequence.as_bytes());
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
        let enc_first = dimer_fast::encode(first.as_bytes());
        let enc_second = dimer_fast::encode(second.as_bytes());
        if first_hairpins.is_some_and(|value| {
            !value.matches(&enc_first, self.temperature, self.mode)
        }) || second_hairpins.is_some_and(|value| {
            let mut sec_rev = enc_second.clone();
            sec_rev.reverse();
            !value.matches(&sec_rev, self.temperature, self.mode)
        }) {
            return Err(MatrixError::InvalidInput(
                "Precomputed hairpins must match the sequence, temperature and hairpin mode",
            ));
        }

        let first_pre = dimer_fast::prepare_oligo(first.as_bytes());
        let second_pre = dimer_fast::prepare_oligo(second.as_bytes());

        let owned_first;
        let owned_second;
        let hairpins_a = match first_hairpins {
            Some(value) => value,
            None => {
                owned_first = hairpin::precompute(&first_pre.encoded, &self.params, self.temperature, self.mode);
                &owned_first
            }
        };
        let hairpins_b = match second_hairpins {
            Some(value) => value,
            None => {
                owned_second = hairpin::precompute(&second_pre.rev_encoded, &self.params, self.temperature, self.mode);
                &owned_second
            }
        };

        let (a_pre, b_pre, hp_a, hp_b) = if first.as_bytes() <= second.as_bytes() {
            (&first_pre, &second_pre, hairpins_a, hairpins_b)
        } else {
            (&second_pre, &first_pre, hairpins_b, hairpins_a)
        };

        Ok(dimer_fast::energy_precomputed(
            a_pre,
            b_pre,
            &self.params,
            self.temperature,
            hp_a,
            hp_b,
        ))
    }

    /// Return a symmetric square matrix, computing each unordered sequence
    /// pair at most once. Repeated input sequences reuse the same cache entry.
    pub fn matrix(&mut self, oligos: &[String]) -> Result<EnergyMatrix, MatrixError> {
        for sequence in oligos {
            validate_sequence(sequence)?;
        }

        let mut ids_by_sequence = HashMap::with_capacity(oligos.len());
        let mut unique = Vec::new();
        let mut unique_pre = Vec::new();
        let mut ids = Vec::with_capacity(oligos.len());
        for sequence in oligos {
            let bytes = sequence.as_bytes();
            let id = match ids_by_sequence.get(bytes) {
                Some(&id) => id,
                None => {
                    let id = unique.len();
                    let pre = dimer_fast::prepare_oligo(bytes);
                    unique.push(bytes.to_vec());
                    unique_pre.push(pre);
                    ids_by_sequence.insert(bytes.to_vec(), id);
                    id
                }
            };
            ids.push(id);
        }

        let params = &self.params;
        let temperature = self.temperature;
        let mode = self.mode;

        // Parallel precomputation of hairpins for unique oligos using dimer_fast precomputed representations
        let precompute_fn = |pre: &PrecomputedOligo| {
            hairpin::precompute(&pre.encoded, params, temperature, mode)
        };

        let hairpins: Vec<HairpinPrecompute> =
            if let Some(pool) = self.workers.pool_for(unique_pre.len())? {
                pool.install(|| {
                    unique_pre
                        .par_iter()
                        .map(precompute_fn)
                        .collect()
                })
            } else {
                unique_pre.iter().map(precompute_fn).collect()
            };

        let mut jobs = Vec::new();
        let mut queued = HashSet::new();
        for first in 0..unique.len() {
            for second in first..unique.len() {
                let key = canonical_pair(&unique[first], &unique[second]);
                if !self.pairs.contains_key(&key) && queued.insert(key.clone()) {
                    jobs.push((first, second, key));
                }
            }
        }

        let calculate = |(first_idx, second_idx, key): &(usize, usize, (Vec<u8>, Vec<u8>))| {
            let (a_pre, b_pre, hp_a, hp_b) = if unique[*first_idx] <= unique[*second_idx] {
                (&unique_pre[*first_idx], &unique_pre[*second_idx], &hairpins[*first_idx], &hairpins[*second_idx])
            } else {
                (&unique_pre[*second_idx], &unique_pre[*first_idx], &hairpins[*second_idx], &hairpins[*first_idx])
            };
            let energy = dimer_fast::energy_precomputed(
                a_pre,
                b_pre,
                params,
                temperature,
                hp_a,
                hp_b,
            );
            (key.clone(), energy)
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

fn canonical_pair(first: &[u8], second: &[u8]) -> (Vec<u8>, Vec<u8>) {
    if first <= second {
        (first.to_vec(), second.to_vec())
    } else {
        (second.to_vec(), first.to_vec())
    }
}
