use crate::hairpin::{self, HairpinMode, HairpinPrecompute};
use crate::params::Params;

const INF: i32 = 10_000_000;
const MAX_INTERIOR: usize = 30;
const MAX_SIDE_LINKER: usize = 6;
const PAIR: [[u8; 5]; 5] = [
    [0, 0, 0, 0, 0],
    [0, 0, 0, 0, 5],
    [0, 0, 0, 1, 0],
    [0, 0, 2, 0, 3],
    [0, 6, 0, 4, 0],
];
const REVERSE: [u8; 7] = [0, 2, 1, 4, 3, 6, 5];

pub(crate) fn energy(
    first: &[u8],
    second_5to3: &[u8],
    params: &Params,
    temperature: f64,
    mode: HairpinMode,
    first_hairpins: Option<&HairpinPrecompute>,
    second_hairpins: Option<&HairpinPrecompute>,
) -> f32 {
    let first = encode(first);
    let second_original = encode(second_5to3);
    let mut second = second_original.clone();
    second.reverse();
    let owned_first;
    let owned_second;
    let hairpins_a = match first_hairpins {
        Some(value) => value,
        None => {
            owned_first = hairpin::precompute(&first, params, temperature, mode);
            &owned_first
        }
    };
    let hairpins_b = match second_hairpins {
        Some(value) => value,
        None => {
            owned_second = hairpin::precompute(&second_original, params, temperature, mode);
            &owned_second
        }
    };
    let n = first.len();
    let m = second.len();
    if n == 0 || m == 0 {
        return f32::INFINITY;
    }

    let mut dp = vec![vec![INF; m]; n];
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

            for &(left, right, hairpin_energy) in hairpins_a.strong() {
                if left == 0 || right >= i {
                    continue;
                }
                let unpaired_first = i - right - 1;
                if unpaired_first > MAX_SIDE_LINKER {
                    continue;
                }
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

            for &(left, right, hairpin_energy) in hairpins_b.strong_reversed() {
                if left == 0 || right >= j {
                    continue;
                }
                let unpaired_second = j - right - 1;
                if unpaired_second > MAX_SIDE_LINKER {
                    continue;
                }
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
        if first == second_original {
            best += 40;
        }
        best as f32 / 100.0
    }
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

fn dangle5(params: &Params, pair: u8, flank: u8) -> i32 {
    params.exterior(pair, flank, 0) - params.end_penalty(pair)
}

fn dangle3(params: &Params, pair: u8, flank: u8) -> i32 {
    params.exterior(pair, 0, flank) - params.end_penalty(pair)
}

fn junction_penalty(unpaired_first: usize, unpaired_second: usize, scale: f64) -> i32 {
    let coaxial = if unpaired_first == 0 && unpaired_second == 0 {
        -100
    } else {
        0
    };
    ((460 + 20 * (unpaired_first + unpaired_second)) as f64 * scale) as i32 + coaxial
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_complementary_pairs_return_infinity() {
        let params = Params::new(37.0, true);
        assert!(
            energy(
                b"AAAAAA",
                b"AAAAAA",
                &params,
                37.0,
                HairpinMode::Fast,
                None,
                None
            )
            .is_infinite()
        );
    }

    #[test]
    fn provided_hairpins_match_automatic_precomputation() {
        let params = Params::new(37.0, true);
        let first = b"GGGGGG";
        let second = b"CCCCCC";
        let first_encoded = encode(first);
        let second_encoded = encode(second);
        let first_hairpins = hairpin::precompute(&first_encoded, &params, 37.0, HairpinMode::Fast);
        let second_hairpins =
            hairpin::precompute(&second_encoded, &params, 37.0, HairpinMode::Fast);
        let automatic = energy(first, second, &params, 37.0, HairpinMode::Fast, None, None);
        let prepared = energy(
            first,
            second,
            &params,
            37.0,
            HairpinMode::Fast,
            Some(&first_hairpins),
            Some(&second_hairpins),
        );
        assert!(automatic.is_finite());
        assert_eq!(automatic, prepared);
    }

    #[test]
    fn short_complementary_duplex_matches_existing_folding() {
        let params = Params::new(37.0, true);
        let first = b"GGGGGG";
        let second = b"CCCCCC";
        let standalone_second = crate::folding::monomer(second, &params);
        let expected = crate::folding::dimer(first, second, standalone_second, &params);
        let actual = energy(first, second, &params, 37.0, HairpinMode::Fast, None, None);
        assert_eq!(actual, expected);
    }

    #[test]
    fn gapped_short_duplex_stays_close_to_existing_folding() {
        let params = Params::new(37.0, true);
        for (first, second) in [
            (b"GGAGGG".as_slice(), b"CCCCCC".as_slice()),
            (b"GGGGGG".as_slice(), b"CCGCCC".as_slice()),
        ] {
            let standalone_second = crate::folding::monomer(second, &params);
            let expected = crate::folding::dimer(first, second, standalone_second, &params);
            let actual = energy(first, second, &params, 37.0, HairpinMode::Fast, None, None);
            assert!(
                (actual - expected).abs() <= 0.5,
                "{first:?}&{second:?}: {actual} vs {expected}"
            );
        }
    }
}
