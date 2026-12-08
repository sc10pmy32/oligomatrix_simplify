use crate::hairpin::{self, HairpinMode, HairpinPrecompute};
use crate::params::Params;

const INF: i32 = 10_000_000;
const MAX_INTERIOR: usize = 30;
const MAX_SIDE_LINKER: usize = 15;
const PAIR: [[u8; 5]; 5] = [
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 5],
    [0, 0, 0, 1, 0],
    [0, 0, 2, 0, 3],
    [0, 6, 0, 4, 0],
];
const REVERSE: [u8; 7] = [0, 2, 1, 4, 3, 6, 5];

#[inline]
fn dangle5(params: &Params, pair: u8, flank: u8) -> i32 {
    params.exterior(pair, flank, 0) - params.end_penalty(pair)
}

#[inline]
fn junction_penalty(unpaired_first: usize, unpaired_second: usize, junction_scale: f32) -> i32 {
    let raw = (unpaired_first + unpaired_second) as f32 * 1.2;
    (raw * junction_scale) as i32
}

pub(crate) fn encode(sequence: &[u8]) -> Vec<u8> {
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

pub struct PrecomputedOligo {
    pub(crate) encoded: Vec<u8>,
    pub(crate) rev_encoded: Vec<u8>,
    pub(crate) pair_columns_by_row: Vec<Vec<usize>>,
}

pub(crate) fn prepare_oligo(sequence: &[u8]) -> PrecomputedOligo {
    let encoded = encode(sequence);
    let mut rev_encoded = encoded.clone();
    rev_encoded.reverse();
    let pair_columns_by_row: Vec<Vec<usize>> = encoded
        .iter()
        .map(|&first_base| {
            rev_encoded
                .iter()
                .enumerate()
                .filter_map(|(j, &second_base)| {
                    (PAIR[usize::from(first_base)][usize::from(second_base)] != 0).then_some(j)
                })
                .collect()
        })
        .collect();
    PrecomputedOligo {
        encoded,
        rev_encoded,
        pair_columns_by_row,
    }
}

pub(crate) fn energy_precomputed(
    first_pre: &PrecomputedOligo,
    second_pre: &PrecomputedOligo,
    params: &Params,
    temperature: f64,
    hairpins_a: &HairpinPrecompute,
    hairpins_b: &HairpinPrecompute,
) -> f32 {
    let first = &first_pre.encoded;
    let second = &second_pre.rev_encoded;
    let pair_columns_by_row = &first_pre.pair_columns_by_row;

    let n = first.len();
    let m = second.len();
    if n == 0 || m == 0 {
        return f32::INFINITY;
    }

    let mut dp = vec![vec![INF; m]; n];

    let mut strong_a_by_right: Vec<Vec<(usize, i32)>> = vec![Vec::new(); n];
    for &(left, right, hairpin_energy) in hairpins_a.strong() {
        if left > 0 && right < n {
            strong_a_by_right[right].push((left, hairpin_energy));
        }
    }

    let mut strong_b_by_right: Vec<Vec<(usize, i32)>> = vec![Vec::new(); m];
    for &(left, right, hairpin_energy) in hairpins_b.strong_reversed() {
        if left > 0 && right < m {
            strong_b_by_right[right].push((left, hairpin_energy));
        }
    }

    let mut best = INF;
    let junction_scale = ((temperature + 273.15) / 310.15) as f32;

    for i in 0..n {
        for j in 0..m {
            let pair = PAIR[usize::from(first[i])][usize::from(second[j])];
            if pair == 0 {
                continue;
            }
            let terminal = params.end_penalty(pair);
            let left_hp_a = if i == 0 { 0 } else { hairpins_a.best(0, i - 1) };
            let left_hp_b = if j == 0 {
                0
            } else {
                hairpins_b.best_reversed(0, j - 1)
            };
            let mut cell = params.duplex_init + terminal + left_hp_a + left_hp_b;
            if left_hp_a == 0 && i > 0 {
                cell += dangle5(params, pair, first[i - 1]);
            }
            if left_hp_b == 0 && j > 0 {
                cell += dangle5(params, REVERSE[usize::from(pair)], second[j - 1]);
            }

            let first_start = i.saturating_sub(MAX_INTERIOR + 1);
            for previous_i in first_start..i {
                let unpaired_first = i - previous_i - 1;
                let min_previous_j = j.saturating_sub(MAX_INTERIOR - unpaired_first + 1);
                for &previous_j in &pair_columns_by_row[previous_i] {
                    if previous_j >= j {
                        break;
                    }
                    if previous_j < min_previous_j {
                        continue;
                    }
                    let unpaired_second = j - previous_j - 1;
                    if dp[previous_i][previous_j] >= INF {
                        continue;
                    }
                    let previous_pair =
                        PAIR[usize::from(first[previous_i])][usize::from(second[previous_j])];
                    let loop_energy = params.internal(
                        unpaired_first,
                        unpaired_second,
                        previous_pair,
                        REVERSE[usize::from(pair)],
                        first[previous_i + 1],
                        second[previous_j + 1],
                        first[i - 1],
                        second[j - 1],
                    );
                    cell = cell.min(dp[previous_i][previous_j] + loop_energy);
                }
            }

            if i > 0 {
                let right_start = i.saturating_sub(MAX_SIDE_LINKER + 1);
                for right in right_start..i {
                    let unpaired_first = i - right - 1;
                    for &(left, hairpin_energy) in &strong_a_by_right[right] {
                        for previous_j in j.saturating_sub(MAX_SIDE_LINKER + 1)..j {
                            if dp[left - 1][previous_j] >= INF {
                                continue;
                            }
                            let unpaired_second = j - previous_j - 1;
                            cell = cell.min(
                                dp[left - 1][previous_j]
                                    + hairpin_energy
                                    + junction_penalty(
                                        unpaired_first,
                                        unpaired_second,
                                        junction_scale,
                                    ),
                            );
                        }
                    }
                }
            }

            if j > 0 {
                let right_start = j.saturating_sub(MAX_SIDE_LINKER + 1);
                for right in right_start..j {
                    let unpaired_second = j - right - 1;
                    for &(left, hairpin_energy) in &strong_b_by_right[right] {
                        for previous_i in i.saturating_sub(MAX_SIDE_LINKER + 1)..i {
                            if dp[previous_i][left - 1] >= INF {
                                continue;
                            }
                            let unpaired_first = i - previous_i - 1;
                            cell = cell.min(
                                dp[previous_i][left - 1]
                                    + hairpin_energy
                                    + junction_penalty(
                                        unpaired_first,
                                        unpaired_second,
                                        junction_scale,
                                    ),
                            );
                        }
                    }
                }
            }

            dp[i][j] = cell;

            let right_hp_a = if i + 1 == n {
                0
            } else {
                hairpins_a.best(i + 1, n - 1)
            };
            let right_hp_b = if j + 1 == m {
                0
            } else {
                hairpins_b.best_reversed(j + 1, m - 1)
            };
            best = best.min(cell + right_hp_a + right_hp_b);
        }
    }

    let tail_hp_a = hairpins_a.best(0, n - 1);
    let tail_hp_b = hairpins_b.best_reversed(0, m - 1);
    best = best.min(tail_hp_a).min(tail_hp_b);

    (best as f32) / 100.0
}
