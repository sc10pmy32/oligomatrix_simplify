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
fn dangle3(params: &Params, pair: u8, flank: u8) -> i32 {
    params.exterior(pair, 0, flank) - params.end_penalty(pair)
}

#[inline]
fn junction_penalty(unpaired_first: usize, unpaired_second: usize, scale: f64) -> i32 {
    let coaxial = if unpaired_first == 0 && unpaired_second == 0 {
        -100
    } else {
        0
    };
    ((460 + 20 * (unpaired_first + unpaired_second)) as f64 * scale) as i32 + coaxial
}

pub(crate) fn encode(sequence: &[u8]) -> Vec<u8> {
    sequence
        .iter()
        .map(|&base| match base.to_ascii_uppercase() {
            b'A' => 1,
            b'C' => 2,
            b'G' => 3,
            b'T' | b'U' => 4,
            _ => 0,
        })
        .collect()
}

/// Предподсчитанный олигомер (только то, что не зависит от партнёра)
pub struct PrecomputedOligo {
    pub(crate) encoded: Vec<u8>,
    pub(crate) rev_encoded: Vec<u8>,
}

pub(crate) fn prepare_oligo(sequence: &[u8]) -> PrecomputedOligo {
    let encoded = encode(sequence);
    let mut rev_encoded = encoded.clone();
    rev_encoded.reverse();
    PrecomputedOligo {
        encoded,
        rev_encoded,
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
    let second = &second_pre.rev_encoded;          // вторая цепь уже в 3'→5'
    let second_original = &second_pre.encoded;     // нужна для self-complementary

    let n = first.len();
    let m = second.len();
    if n == 0 || m == 0 {
        return f32::INFINITY;
    }

    // pair_columns строится между конкретными двумя последовательностями
    let pair_columns_by_row: Vec<Vec<usize>> = first
        .iter()
        .map(|&first_base| {
            second
                .iter()
                .enumerate()
                .filter_map(|(j, &second_base)| {
                    (PAIR[usize::from(first_base)][usize::from(second_base)] != 0).then_some(j)
                })
                .collect()
        })
        .collect();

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
    let junction_scale = (temperature + 273.15) / 310.15;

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

            // --- внутренние петли ---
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
                    if dp[previous_i][previous_j] >= INF {
                        continue;
                    }

                    let unpaired_second = j - previous_j - 1;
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

            // --- боковые шпильки на первой цепи ---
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
                                    + junction_penalty(unpaired_first, unpaired_second, junction_scale),
                            );
                        }
                    }
                }
            }

            // --- боковые шпильки на второй цепи ---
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
                                    + junction_penalty(unpaired_first, unpaired_second, junction_scale),
                            );
                        }
                    }
                }
            }

            dp[i][j] = cell;

            // --- закрытие дуплекса справа ---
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

            let mut total = cell + terminal + right_hp_a + right_hp_b;

            if right_hp_a == 0 && i + 1 < n {
                total += dangle3(params, pair, first[i + 1]);
            }
            if right_hp_b == 0 && j + 1 < m {
                total += dangle3(params, REVERSE[usize::from(pair)], second[j + 1]);
            }

            best = best.min(total);
        }
    }

    if best >= INF {
        f32::INFINITY
    } else {
        // штраф за самокомплементарность
        if first == second_original {
            best += 40;
        }
        best as f32 / 100.0
    }
}