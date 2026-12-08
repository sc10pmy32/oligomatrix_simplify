use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use rayon::prelude::*;

use crate::MatrixError;
use crate::dimer;
use crate::dimer_fast;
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

    let first_pre = dimer_fast::prepare_oligo(first.as_bytes());
    let second_pre = dimer_fast::prepare_oligo(second.as_bytes());

    // Проверяем переданные hairpin строго против прямой последовательности
    if first_hairpins.is_some_and(|v| {
        !v.matches(&first_pre.encoded, self.temperature, self.mode)
    }) || second_hairpins.is_some_and(|v| {
        !v.matches(&second_pre.encoded, self.temperature, self.mode)
    }) {
        return Err(MatrixError::InvalidInput(
            "Precomputed hairpins must match the sequence, temperature and hairpin mode",
        ));
    }

    let owned_first;
    let owned_second;

    let hairpins_a = match first_hairpins {
        Some(v) => v,
        None => {
            owned_first = hairpin::precompute(
                &first_pre.encoded,
                &self.params,
                self.temperature,
                self.mode,
            );
            &owned_first
        }
    };

    let hairpins_b = match second_hairpins {
        Some(v) => v,
        None => {
            // Важно: всегда на прямой последовательности!
            owned_second = hairpin::precompute(
                &second_pre.encoded,
                &self.params,
                self.temperature,
                self.mode,
            );
            &owned_second
        }
    };

    // Канонический порядок (чтобы кэш и результаты были симметричными)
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
    let mut unique: Vec<Vec<u8>> = Vec::new();
    let mut ids = Vec::with_capacity(oligos.len());

    // Убираем дубликаты последовательностей, сохраняя исходный порядок.
    for sequence in oligos {
        let bytes = sequence.as_bytes();
        let id = match ids_by_sequence.get(bytes) {
            Some(&id) => id,
            None => {
                let id = unique.len();
                unique.push(bytes.to_vec());
                ids_by_sequence.insert(bytes.to_vec(), id);
                id
            }
        };
        ids.push(id);
    }

    let params = &self.params;
    let temperature = self.temperature;
    let mode = self.mode;

    // Предвычисляем hairpins один раз для каждой уникальной последовательности.
    let precompute_fn = |bytes: &Vec<u8>| {
        let encoded = dimer_fast::encode(bytes);
        (
            bytes.clone(),
            hairpin::precompute(&encoded, params, temperature, mode),
        )
    };

    let hairpins: HashMap<Vec<u8>, HairpinPrecompute> =
        if let Some(pool) = self.workers.pool_for(unique.len())? {
            pool.install(|| {
                unique
                    .par_iter()
                    .map(precompute_fn)
                    .collect::<HashMap<_, _>>()
            })
        } else {
            unique
                .iter()
                .map(precompute_fn)
                .collect::<HashMap<_, _>>()
        };

    // Формируем только пары, которых ещё нет в кэше.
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

    // Считаем энергии, используя уже готовые HairpinPrecompute.
    let calculate = |(first, second): &(Vec<u8>, Vec<u8>)| {
        let energy = dimer::energy(
            first,
            second,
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

    // Сохраняем рассчитанные энергии в кэше.
    self.pairs.extend(results);

    // Собираем итоговую квадратную матрицу в исходном порядке.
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

    Ok(EnergyMatrix::from_values(
        (ids.len(), ids.len()),
        values,
    ))
}}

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
