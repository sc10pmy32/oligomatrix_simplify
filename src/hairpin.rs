use crate::params::Params;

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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HairpinMode {
    Fast,
    Full,
}

#[derive(Clone, Debug)]
pub struct HairpinPrecompute {
    forward: HairpinTable,
    reverse: HairpinTable,
    sequence: Vec<u8>,
    temperature_bits: u64,
    mode: HairpinMode,
}

#[derive(Clone, Debug)]
struct HairpinTable {
    best: Vec<Vec<i32>>,
    strong: Vec<(usize, usize, i32)>,
}

impl HairpinPrecompute {
    pub(crate) fn best(&self, left: usize, right: usize) -> i32 {
        table_best(&self.forward, left, right)
    }

    pub(crate) fn best_reversed(&self, left: usize, right: usize) -> i32 {
        table_best(&self.reverse, left, right)
    }

    pub(crate) fn strong(&self) -> &[(usize, usize, i32)] {
        &self.forward.strong
    }

    pub(crate) fn strong_reversed(&self) -> &[(usize, usize, i32)] {
        &self.reverse.strong
    }

    pub(crate) fn matches(&self, sequence: &[u8], temperature: f64, mode: HairpinMode) -> bool {
        self.sequence == sequence
            && self.temperature_bits == temperature.to_bits()
            && self.mode == mode
    }
}

fn table_best(table: &HairpinTable, left: usize, right: usize) -> i32 {
    if left > right || right >= table.best.len() {
        0
    } else {
        table.best[left][right]
    }
}

pub(crate) fn precompute(
    sequence: &[u8],
    params: &Params,
    temperature: f64,
    mode: HairpinMode,
) -> HairpinPrecompute {
    let mut reversed = sequence.to_vec();
    reversed.reverse();
    HairpinPrecompute {
        forward: precompute_oriented(sequence, params, mode),
        reverse: precompute_oriented(&reversed, params, mode),
        sequence: sequence.to_vec(),
        temperature_bits: temperature.to_bits(),
        mode,
    }
}

fn precompute_oriented(sequence: &[u8], params: &Params, mode: HairpinMode) -> HairpinTable {
    let length = sequence.len();
    let mut closed = vec![vec![INF; length]; length];

    match mode {
        HairpinMode::Fast => fill_fast(sequence, params, &mut closed),
        HairpinMode::Full => fill_full(sequence, params, &mut closed),
    }

    let mut best = vec![vec![0; length]; length];
    let mut strong = Vec::new();
    for span in 5..=length {
        for left in 0..=length - span {
            let right = left + span - 1;
            let mut energy = 0;
            let pair = PAIR[usize::from(sequence[left])][usize::from(sequence[right])];
            if closed[left][right] < INF && pair != 0 {
                let flank5 = if left == 0 { 0 } else { sequence[left - 1] };
                let flank3 = if right + 1 == length {
                    0
                } else {
                    sequence[right + 1]
                };
                let closed_energy = closed[left][right] + params.exterior(pair, flank5, flank3);
                energy = energy.min(closed_energy);
                if closed_energy < -50 {
                    strong.push((left, right, closed_energy));
                }
            }
            energy = energy.min(best[left + 1][right]).min(best[left][right - 1]);
            for split in left + 4..right.saturating_sub(3) {
                energy = energy.min(best[left][split] + best[split + 1][right]);
            }
            best[left][right] = energy;
        }
    }

    HairpinTable { best, strong }
}

fn fill_fast(sequence: &[u8], params: &Params, closed: &mut [Vec<i32>]) {
    let length = sequence.len();
    for span in 5..=length {
        for left in 0..=length - span {
            let right = left + span - 1;
            let pair = PAIR[usize::from(sequence[left])][usize::from(sequence[right])];
            if pair == 0 {
                continue;
            }
            let mut energy = params.hairpin(pair, &sequence[left..=right]);
            let inner_left = left + 1;
            let inner_right = right - 1;
            let inner_pair =
                PAIR[usize::from(sequence[inner_left])][usize::from(sequence[inner_right])];
            if inner_pair != 0 && closed[inner_left][inner_right] < INF {
                energy = energy.min(
                    closed[inner_left][inner_right]
                        + params.internal(
                            0,
                            0,
                            pair,
                            REVERSE[usize::from(inner_pair)],
                            sequence[left + 1],
                            sequence[right - 1],
                            sequence[inner_left - 1],
                            sequence[inner_right + 1],
                        ),
                );
            }
            closed[left][right] = energy;
        }
    }
}

fn fill_full(sequence: &[u8], params: &Params, closed: &mut [Vec<i32>]) {
    let length = sequence.len();
    for span in 5..=length {
        for left in 0..=length - span {
            let right = left + span - 1;
            let pair = PAIR[usize::from(sequence[left])][usize::from(sequence[right])];
            if pair == 0 {
                continue;
            }
            let mut energy = params.hairpin(pair, &sequence[left..=right]);
            let inner_left_min = left + 1;
            let inner_left_max = (right - 4).min(left + MAX_INTERIOR + 1);
            for inner_left in inner_left_min..=inner_left_max {
                let unpaired_left = inner_left - left - 1;
                let inner_right_min = (inner_left + 4).max(right.saturating_sub(MAX_INTERIOR + 1));
                for inner_right in inner_right_min..right {
                    let unpaired_right = right - inner_right - 1;
                    if unpaired_left + unpaired_right == 0
                        || unpaired_left + unpaired_right > MAX_INTERIOR
                        || closed[inner_left][inner_right] >= INF
                    {
                        continue;
                    }
                    let inner_pair =
                        PAIR[usize::from(sequence[inner_left])][usize::from(sequence[inner_right])];
                    if inner_pair == 0 {
                        continue;
                    }
                    let loop_energy = params.internal(
                        unpaired_left,
                        unpaired_right,
                        pair,
                        REVERSE[usize::from(inner_pair)],
                        sequence[left + 1],
                        sequence[right - 1],
                        sequence[inner_left - 1],
                        sequence[inner_right + 1],
                    );
                    energy = energy.min(closed[inner_left][inner_right] + loop_energy);
                }
            }
            closed[left][right] = energy;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unpaired_sequence_has_no_favorable_hairpins() {
        let params = Params::new(37.0, true);
        let sequence = [1; 12];
        for mode in [HairpinMode::Fast, HairpinMode::Full] {
            let result = precompute(&sequence, &params, 37.0, mode);
            assert_eq!(result.best(0, sequence.len() - 1), 0);
            assert!(result.strong().is_empty());
        }
    }

    #[test]
    fn empty_intervals_have_zero_energy() {
        let params = Params::new(37.0, true);
        let result = precompute(b"", &params, 37.0, HairpinMode::Fast);
        assert_eq!(result.best(0, 0), 0);
        assert_eq!(result.best(1, 0), 0);
    }
}
