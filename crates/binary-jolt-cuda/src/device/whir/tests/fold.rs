//! The host model's definitions of level 0's bridge weight and affine passes,
//! from `cuda/whir/open.cu`'s comments rather than its tiling.

use jolt_field::F128;

use super::super::launch::{ArenaLaunch, ScalarPass, AFFINE_PARAMS, PHI_ELEMENTS};
use super::Model;
use crate::device::launch::{blocks_for, THREADS};
use crate::device::whir::layout::AffineTiling;

fn zero() -> F128 {
    F128::from_raw(0)
}

/// `(1 + a)·e + a·o`.
fn pair(even: F128, odd: F128, a: F128) -> F128 {
    even + a * (even + odd)
}

/// A message or weight of `2^log_rows` rows of `lanes` lanes.
struct Rows<'a> {
    values: &'a [F128],
    lanes: usize,
}

impl Rows<'_> {
    fn odd(&self, row: usize, p: usize) -> F128 {
        self.values[row * self.lanes + 2 * p + 1]
    }

    /// `N(o)[r]` of lane pair `p`, before its scale: `o[r − 1] + o[r − 1 + 2^z]`.
    fn gather(&self, row: usize, p: usize) -> F128 {
        let far = row - 1 + (1 << row.trailing_zeros());
        self.odd(row - 1, p) + self.odd(far, p)
    }
}

/// `u_0, u_2, e_0, e_1` of a message and weight with the `κ̄` scales.
fn record(message: &Rows<'_>, weight: &[F128], kappa: &[F128]) -> [F128; 4] {
    let mut sums = [zero(); 4];
    for (at, pair) in message.values.as_chunks::<2>().0.iter().enumerate() {
        let (row, p) = (2 * at / message.lanes, at % (message.lanes / 2));
        let w = [weight[2 * at], weight[2 * at + 1]];
        sums[0] += pair[0] * w[0];
        sums[1] += (pair[0] + pair[1]) * (w[0] + w[1]);
        if row != 0 {
            let n = kappa[row.trailing_zeros() as usize] * message.gather(row, p);
            sums[2] += n * w[0];
            sums[3] += n * w[1];
        }
    }
    sums
}

impl Model {
    fn scalar_partials(&self, at: u64, message: &[F128], weight: &[F128], blocks: u32) {
        let blocks = blocks as usize;
        let mut values = vec![[zero(); 2]; blocks];
        let message = message.as_chunks::<2>().0;
        let weight = weight.as_chunks::<2>().0;
        for (index, (&[a, b], &[c, d])) in message.iter().zip(weight).enumerate() {
            let coefficients = &mut values[index / THREADS as usize % blocks];
            coefficients[0] += a * c;
            coefficients[1] += (a + b) * (c + d);
        }
        self.put(at, values.as_flattened());
    }

    pub(super) fn fold(&self, launch: ArenaLaunch) {
        match launch {
            ArenaLaunch::BridgeTables {
                inputs,
                tables,
                log_rows,
                points,
            } => {
                let stride = log_rows as usize + 3;
                let inputs = self.values(inputs, stride as u64 * u64::from(points));
                let mut values = Vec::new();
                for input in inputs.chunks_exact(stride) {
                    let [alpha, scale, r0, rest @ ..] = input else {
                        unreachable!()
                    };
                    let mut powers = [*scale; 128];
                    for i in 1..128 {
                        powers[i] = powers[i - 1] * *alpha;
                    }
                    for (i, &power) in powers.iter().enumerate() {
                        let rx = (*r0 * F128::from_raw(1 << i)).to_raw();
                        let second = powers
                            .iter()
                            .enumerate()
                            .filter(|(j, _)| rx >> j & 1 != 0)
                            .fold(zero(), |sum, (_, value)| sum + *value);
                        values.extend([power, second]);
                    }
                    let (low, high) = rest.split_at(rest.len() / 2);
                    for part in [low, high] {
                        let mut eq = vec![F128::from_raw(1)];
                        for &r in part {
                            for i in 0..eq.len() {
                                let next = eq[i] * r;
                                eq[i] += next;
                                eq.push(next);
                            }
                        }
                        values.extend(eq);
                    }
                }
                self.put(tables, &values);
            }
            ArenaLaunch::ExpandSamples {
                factors,
                high_tables,
                lower,
                upper,
                samples,
                blocks,
            } => {
                let samples = u64::from(samples);
                assert_eq!(blocks, blocks_for(samples * lower * upper).unwrap());
                let factors = self.values(factors, samples * (lower + upper));
                let (lows, highs) = factors.split_at((samples * lower) as usize);
                let mut tables = Vec::new();
                for (lo, hi) in lows
                    .chunks_exact(lower as usize)
                    .zip(highs.chunks_exact(upper as usize))
                {
                    tables.extend(hi.iter().flat_map(|&h| lo.iter().map(move |&l| l * h)));
                }
                self.put(high_tables, &tables);
            }
            ArenaLaunch::BridgeWeight {
                tables,
                weight,
                pairs,
                low_len,
                two_points,
                sample_low,
                sample_high,
                samples,
                blocks,
            } => {
                assert_eq!(blocks, blocks_for(pairs).unwrap());
                let high_len = pairs / low_len;
                let sampled = u64::from(samples) * (sample_low + sample_high);
                let stride = PHI_ELEMENTS + low_len + high_len;
                let point_count = 1 + u64::from(two_points);
                let all = self.values(tables, point_count * stride + sampled);
                let (points, rest) = all.split_at((point_count * stride) as usize);
                let (sample_lows, sample_highs) =
                    rest.split_at((u64::from(samples) * sample_low) as usize);
                let (low_len, sample_low, sample_high) =
                    (low_len as usize, sample_low as usize, sample_high as usize);
                let mut values = Vec::new();
                for k in 0..pairs as usize {
                    let [mut delta, mut w] = [zero(); 2];
                    for point in points.chunks_exact(stride as usize) {
                        let (phi, eq) = point.split_at(PHI_ELEMENTS as usize);
                        let (low, high) = eq.split_at(low_len);
                        let e = (low[k % low_len] * high[k / low_len]).to_raw();
                        for bit in (0..128).filter(|&bit| e >> bit & 1 == 1) {
                            delta += phi[2 * bit];
                            w += phi[2 * bit + 1];
                        }
                    }
                    let mut weights = [delta + w, w];
                    for (j, value) in weights.iter_mut().enumerate() {
                        let t = 2 * k + j;
                        for s in 0..samples as usize {
                            *value += sample_lows[s * sample_low + t % sample_low]
                                * sample_highs[s * sample_high + t / sample_low];
                        }
                    }
                    values.extend(weights);
                }
                self.put(weight, &values);
            }
            ArenaLaunch::Affine {
                message,
                weight,
                folded,
                record: reduced,
                params,
                lanes,
                held,
                overflow_len,
                log_rows,
                blocks,
                ..
            } => {
                let width = if folded.is_some() && reduced.is_some() {
                    4
                } else {
                    2
                };
                let tiling = AffineTiling::new(lanes, log_rows, width);
                assert_eq!(u64::from(blocks), tiling.blocks());
                let len = lanes << log_rows;
                let scalars = self.values(params, AFFINE_PARAMS + u64::from(log_rows));
                let (a, b) = (scalars[0], scalars[1]);
                assert_eq!(scalars[2], zero(), "the completion counter starts at zero");
                let mut kappa = scalars[2..].to_vec();
                kappa[0] = F128::from_raw(1);
                let source = self.values(message, len);
                let weights = self.values(weight, len);
                let (lanes, held) = (lanes as usize, held as usize);
                let rows = Rows {
                    values: &source,
                    lanes,
                };
                let Some(output) = folded else {
                    self.put(
                        reduced.unwrap().target.address(0),
                        &record(&rows, &weights, &kappa),
                    );
                    return;
                };
                let half = lanes / 2;
                assert!((held + 1) * half <= overflow_len as usize);
                let mut next_message = Vec::with_capacity(len as usize / 2);
                let mut next_weight = Vec::with_capacity(len as usize / 2);
                for at in 0..len as usize / 2 {
                    let (row, p) = (at / half, at % half);
                    let mut value = pair(source[2 * at], source[2 * at + 1], a);
                    if row != 0 {
                        let scale = b * kappa[row.trailing_zeros() as usize];
                        value += scale * rows.gather(row, p);
                    }
                    next_message.push(value);
                    next_weight.push(pair(weights[2 * at], weights[2 * at + 1], a));
                }
                let overflow = self.values(output.overflow, (held * lanes) as u64);
                let held_rows = Rows {
                    values: &overflow,
                    lanes,
                };
                let mut next_overflow = Vec::new();
                for s in 0..=held {
                    for u in 0..half {
                        let base = if s < held {
                            pair(
                                overflow[s * lanes + 2 * u],
                                overflow[s * lanes + 2 * u + 1],
                                a,
                            )
                        } else {
                            zero()
                        };
                        let (z, n) = if s == 0 {
                            (log_rows as usize, rows.odd((1 << log_rows) - 1, u))
                        } else {
                            let z = s.trailing_zeros() as usize;
                            let partner = s - 1 + (1 << z);
                            let n = if partner < held {
                                held_rows.gather(s, u)
                            } else {
                                held_rows.odd(s - 1, u)
                            };
                            (z, n)
                        };
                        next_overflow.push(base + b * kappa[z] * n);
                    }
                }
                self.put(output.message, &next_message);
                self.put(output.weight, &next_weight);
                self.put(output.folded_overflow, &next_overflow);
                if let Some(reduced) = reduced {
                    let rows = Rows {
                        values: &next_message,
                        lanes: half,
                    };
                    self.put(
                        reduced.target.address(0),
                        &record(&rows, &next_weight, &kappa),
                    );
                }
            }
            ArenaLaunch::Scalar {
                message,
                weight,
                pass,
                len,
                blocks,
                ..
            } => {
                let message = self.values(message, len);
                let weight = self.values(weight, len);
                match pass {
                    ScalarPass::Coefficients { partials } => {
                        assert_eq!(blocks, blocks_for(len / 2).unwrap());
                        self.scalar_partials(partials, &message, &weight, blocks);
                    }
                    ScalarPass::Fold {
                        output,
                        challenge,
                        partials,
                    } => {
                        let work = if partials.is_some() { len / 4 } else { len / 2 };
                        assert_eq!(blocks, blocks_for(work).unwrap());
                        let a = self.values(challenge, 1)[0];
                        let bind = |values: &[F128]| -> Vec<_> {
                            values
                                .as_chunks::<2>()
                                .0
                                .iter()
                                .map(|&[v0, v1]| pair(v0, v1, a))
                                .collect()
                        };
                        let message = bind(&message);
                        let weight = bind(&weight);
                        self.put(output.0, &message);
                        self.put(output.1, &weight);
                        if let Some(partials) = partials {
                            self.scalar_partials(partials, &message, &weight, blocks);
                        }
                    }
                }
            }
            ArenaLaunch::ScalarReduce {
                partials,
                record,
                blocks,
            } => {
                let partials = self.values(partials, 2 * u64::from(blocks));
                let mut coefficients = [zero(); 2];
                for &[constant, quadratic] in partials.as_chunks::<2>().0 {
                    coefficients[0] += constant;
                    coefficients[1] += quadratic;
                }
                self.put(record, &coefficients);
            }
            _ => unreachable!("not a fold launch"),
        }
    }
}
