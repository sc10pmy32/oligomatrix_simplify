use crate::params::Params;

const INF: i32 = 10_000_000;
const MAX_INTERIOR: usize = 30;
//const MAX_SIDE_LINKER: usize = 15;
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

#[derive(Clone , Debug)]
pub struct HairpinPrecompute {
    best: Vec<Vec<i32>>,
    strong: Vec<(usize, usize, i32)>,
    reversed_strong: Vec<(usize, usize, i32)>,
    // Новые поля — уже разложенные по правому концу
    strong_by_right: Vec<Vec<(usize, i32)>>,
    reversed_strong_by_right: Vec<Vec<(usize, i32)>>,
    sequence: Vec<u8>,
    temperature_bits: u64,
    mode: HairpinMode,
}

impl HairpinPrecompute {
    pub(crate) fn best(&self, left: usize, right: usize) -> i32 {
        if left > right || right >= self.best.len() {
            0
        } else {
            self.best[left][right]
        }
    }

    pub(crate) fn best_reversed(&self, left: usize, right: usize) -> i32 {
        let len = self.sequence.len();
        if left > right || right >= len {
            return 0;
        }
        let orig_left = len - 1 - right;
        let orig_right = len - 1 - left;
        self.best[orig_left][orig_right]
    }

    pub(crate) fn strong(&self) -> &[(usize, usize, i32)] {
        &self.strong
    }

    pub(crate) fn strong_reversed(&self) -> &[(usize, usize, i32)] {
        &self.reversed_strong
    }

    pub(crate) fn strong_by_right(&self) -> &[Vec<(usize, i32)>] {
        &self.strong_by_right
    }

    pub(crate) fn reversed_strong_by_right(&self) -> &[Vec<(usize, i32)>] {
        &self.reversed_strong_by_right
    }

    pub(crate) fn matches(&self, sequence: &[u8], temperature: f64, mode: HairpinMode) -> bool {
        self.sequence == sequence
            && self.temperature_bits == temperature.to_bits()
            && self.mode == mode
    }
}

pub(crate) fn precompute(
    sequence: &[u8],
    params: &Params,
    temperature: f64,
    mode: HairpinMode,
) -> HairpinPrecompute {
    let length = sequence.len();
    let mut closed = vec![vec![INF; length]; length];

    match mode {
        HairpinMode::Fast => fill_fast(sequence, params, &mut closed),
        HairpinMode::Full => fill_full(sequence, params, temperature, &mut closed),
    }

    let mut best = vec![vec![0; length]; length];
    let mut strong = Vec::new();
    let mut reversed_strong = Vec::new();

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
                // Более жёсткий порог — меньше кандидатов
                if closed_energy < -150 {
                    strong.push((left, right, closed_energy));
                    reversed_strong.push((length - 1 - right, length - 1 - left, closed_energy));
                }
            }
            energy = energy.min(best[left + 1][right]).min(best[left][right - 1]);
            for split in left + 4..right.saturating_sub(3) {
                energy = energy.min(best[left][split] + best[split + 1][right]);
            }
            best[left][right] = energy;
        }
    }

    // Раскладываем strong по правому концу один раз
    let mut strong_by_right = vec![Vec::new(); length];
    for &(left, right, energy) in &strong {
        if left > 0 && right < length {
            strong_by_right[right].push((left, energy));
        }
    }

    let mut reversed_strong_by_right = vec![Vec::new(); length];
    for &(left, right, energy) in &reversed_strong {
        if left > 0 && right < length {
            reversed_strong_by_right[right].push((left, energy));
        }
    }

    HairpinPrecompute {
        best,
        strong,
        reversed_strong,
        strong_by_right,
        reversed_strong_by_right,
        sequence: sequence.to_vec(),
        temperature_bits: temperature.to_bits(),
        mode,
    }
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

fn fill_full(sequence: &[u8], params: &Params, temperature: f64, closed: &mut [Vec<i32>]) {
    let length = sequence.len();
    let scale = (temperature + 273.15) / 310.15;
    let ml_base = (340.0 * scale) as i32;
    let ml_unpaired = (10.0 * scale) as i32;
    let ml_branch = (40.0 * scale) as i32;

    let mut m1 = vec![vec![INF; length]; length];
    let mut m = vec![vec![INF; length]; length];

    for span in 5..=length {
        for left in 0..=length - span {
            let right = left + span - 1;
            let pair = PAIR[usize::from(sequence[left])][usize::from(sequence[right])];

            if pair != 0 {
                let mut energy = params.hairpin(pair, &sequence[left..=right]);

                let inner_left_min = left + 1;
                let inner_left_max = (right - 4).min(left + MAX_INTERIOR + 1);
                for inner_left in inner_left_min..=inner_left_max {
                    let unpaired_left = inner_left - left - 1;
                    let inner_right_min =
                        (inner_left + 4).max(right.saturating_sub(MAX_INTERIOR + 1));
                    for inner_right in inner_right_min..right {
                        let unpaired_right = right - inner_right - 1;
                        if unpaired_left + unpaired_right > MAX_INTERIOR
                            || closed[inner_left][inner_right] >= INF
                        {
                            continue;
                        }
                        let inner_pair = PAIR[usize::from(sequence[inner_left])]
                            [usize::from(sequence[inner_right])];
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

                if span >= 13 {
                    for split in left + 5..right.saturating_sub(5) {
                        if m1[left + 1][split] < INF && m[split + 1][right - 1] < INF {
                            let ml_energy = ml_base
                                + ml_branch
                                + params.end_penalty(REVERSE[usize::from(pair)])
                                + m1[left + 1][split]
                                + m[split + 1][right - 1];
                            energy = energy.min(ml_energy);
                        }
                    }
                }

                closed[left][right] = energy;
                if energy < INF {
                    m1[left][right] = energy + ml_branch + params.end_penalty(pair);
                }
            }

            if left + 1 <= right {
                if m1[left][right - 1] < INF {
                    m1[left][right] = m1[left][right].min(m1[left][right - 1] + ml_unpaired);
                }
                if m[left + 1][right] < INF {
                    m[left][right] = m[left][right].min(m[left + 1][right] + ml_unpaired);
                }
                if m[left][right - 1] < INF {
                    m[left][right] = m[left][right].min(m[left][right - 1] + ml_unpaired);
                }
            }
            m[left][right] = m[left][right].min(m1[left][right]);
            for split in left + 4..right.saturating_sub(4) {
                if m1[left][split] < INF && m[split + 1][right] < INF {
                    m[left][right] = m[left][right].min(m1[left][split] + m[split + 1][right]);
                }
            }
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
