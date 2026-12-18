//! Factored virtual port weights for late port projections and CPU parity.
//! Keeps each `OmegaTensor` contracted at `r_bit` with split equality halves
//! on its record point instead of materializing full `ports × lanes × 2^m` host banks.

use binary_jolt_verifier::bitz::bridge::claims::SourceId;
use binary_jolt_verifier::bitz::bridge::ports::{PortLaneWeight, PortView, PortWeights};
use binary_jolt_verifier::bitz::bridge::weights::OmegaTensor;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::points::equality_table;
use jolt_field::{One, Zero, F128};
use jolt_verifier::VerifierError;

use crate::error::BinaryJoltProverError;

fn weight_error(reason: impl Into<String>) -> BinaryJoltProverError {
    BinaryJoltVerifierError::Verifier(VerifierError::StageClaimSumcheckFailed {
        stage: "reduce.ports".to_owned(),
        reason: reason.into(),
    })
    .into()
}

/// One `OmegaTensor` contracted at `r_bit`, with its remaining record coordinates
/// split into two square-root equality tables.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FactoredTensor {
    pub start: usize,
    pub local_log: usize,
    pub low_log: usize,
    pub lo_bits: usize,
    pub high_point: Vec<F128>,
    pub folded: Vec<F128>,
    pub eq_lo: Vec<F128>,
    pub eq_hi: Vec<F128>,
}

impl FactoredTensor {
    /// Contracts `tensor` at `r_bit` and scales its low table by `scale`.
    pub fn from_tensor(
        tensor: &OmegaTensor,
        r_bit: &[F128],
        scale: F128,
        log_records: usize,
    ) -> Result<Self, BinaryJoltProverError> {
        if !tensor.fits(log_records) {
            return Err(weight_error("factored weight window exceeds record cube"));
        }
        let mut folded = tensor
            .fold_bits(r_bit)
            .map_err(BinaryJoltVerifierError::from)?;
        for entry in &mut folded {
            *entry *= scale;
        }
        let point = tensor.point();
        let lo_bits = point.len() / 2;
        let (lo, hi) = point.split_at(lo_bits);
        let eq_lo = equality_table(lo).map_err(|e| weight_error(e.to_string()))?;
        let eq_hi = equality_table(hi).map_err(|e| weight_error(e.to_string()))?;
        Ok(Self {
            start: tensor.start(),
            local_log: tensor.local_log(),
            low_log: tensor.low_log(),
            lo_bits,
            high_point: point.to_vec(),
            folded,
            eq_lo,
            eq_hi,
        })
    }

    /// Evaluates this factored tensor at Boolean record index `record`.
    #[inline]
    pub fn at_record(&self, record: usize) -> F128 {
        if (record >> self.local_log) != (self.start >> self.local_log) {
            return F128::zero();
        }
        let local = record - self.start;
        let low = local & ((1usize << self.low_log) - 1);
        let high = local >> self.low_log;
        let lo_mask = (1usize << self.lo_bits) - 1;
        let weight = self.folded.get(low).copied().unwrap_or_default();
        let lo = self.eq_lo.get(high & lo_mask).copied().unwrap_or_default();
        let hi = self
            .eq_hi
            .get(high >> self.lo_bits)
            .copied()
            .unwrap_or_default();
        weight * lo * hi
    }
}

/// Factored record tensors attached to one `(source, port, lane)` slot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FactoredLaneWeight {
    pub source: SourceId,
    pub port: usize,
    pub lane: usize,
    pub tensors: Vec<FactoredTensor>,
}

impl FactoredLaneWeight {
    #[inline]
    pub fn at_record(&self, record: usize) -> F128 {
        self.tensors
            .iter()
            .fold(F128::zero(), |acc, tensor| acc + tensor.at_record(record))
    }
}

/// Factored virtual port weights for one occupied provider family.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FactoredPortWeights {
    ports: usize,
    log_lanes: usize,
    log_records: usize,
    /// Indexed by `port * (1 << log_lanes) + lane`.
    slots: Vec<Vec<FactoredLaneWeight>>,
}

impl FactoredPortWeights {
    /// Builds factored weights directly from the verifier's [`PortWeights`].
    pub fn from_port_weights(weights: &PortWeights<'_>) -> Result<Self, BinaryJoltProverError> {
        let (ports, log_lanes, log_records) = weights.geometry();
        Self::from_lanes(ports, log_lanes, log_records, weights.r_bit, &weights.lanes)
    }

    /// Builds factored weights from explicit lane terms and `r_bit`.
    pub fn from_lanes(
        ports: usize,
        log_lanes: usize,
        log_records: usize,
        r_bit: &[F128],
        lanes_in: &[PortLaneWeight<'_>],
    ) -> Result<Self, BinaryJoltProverError> {
        let lanes = u32::try_from(log_lanes)
            .ok()
            .and_then(|bits| 1usize.checked_shl(bits))
            .ok_or_else(|| weight_error("factored port lane geometry overflow"))?;
        let slot_count = ports
            .checked_mul(lanes)
            .ok_or_else(|| weight_error("factored port slot count overflow"))?;
        let mut slots = vec![Vec::new(); slot_count];
        for term in lanes_in {
            if term.port >= ports || term.lane >= lanes {
                return Err(weight_error("factored port lane out of bounds"));
            }
            let tensors = term
                .omega
                .table_tensors()
                .iter()
                .map(|tensor| {
                    FactoredTensor::from_tensor(tensor, r_bit, term.coefficient, log_records)
                })
                .collect::<Result<Vec<_>, _>>()?;
            if let Some(bucket) = slots.get_mut(term.port * lanes + term.lane) {
                bucket.push(FactoredLaneWeight {
                    source: term.source,
                    port: term.port,
                    lane: term.lane,
                    tensors,
                });
            }
        }
        Ok(Self {
            ports,
            log_lanes,
            log_records,
            slots,
        })
    }

    pub fn geometry(&self) -> (usize, usize, usize) {
        (self.ports, self.log_lanes, self.log_records)
    }

    pub fn lane_weights(&self) -> impl Iterator<Item = &FactoredLaneWeight> {
        self.slots.iter().flatten()
    }

    /// Evaluates `ω_{P,port}` for `view` at flattened row `ℓ + 2^{log_lanes} g`.
    #[inline]
    pub fn evaluate_row(&self, port: usize, view: PortView, row: usize) -> F128 {
        if port >= self.ports {
            return F128::zero();
        }
        let lanes = 1usize << self.log_lanes;
        let lane = row & (lanes - 1);
        let record = row >> self.log_lanes;
        if record >> self.log_records != 0 {
            return F128::zero();
        }
        let Some(bucket) = self.slots.get(port * lanes + lane) else {
            return F128::zero();
        };
        bucket
            .iter()
            .filter(|entry| view.includes(entry.source))
            .fold(F128::zero(), |acc, entry| acc + entry.at_record(record))
    }

    /// Evaluates `ω_{P,port}` for `view` at a field point `(lane_point, record_point)`.
    pub fn evaluate_point(
        &self,
        port: usize,
        view: PortView,
        lane_point: &[F128],
        record_point: &[F128],
    ) -> Result<F128, BinaryJoltProverError> {
        if port >= self.ports
            || lane_point.len() != self.log_lanes
            || record_point.len() != self.log_records
        {
            return Err(weight_error("factored weight point geometry mismatch"));
        }
        let lanes = 1usize << self.log_lanes;
        let lane_eq = equality_table(lane_point).map_err(|e| weight_error(e.to_string()))?;
        let mut total = F128::zero();
        for (lane, &lane_w) in lane_eq.iter().enumerate() {
            let Some(bucket) = self.slots.get(port * lanes + lane) else {
                continue;
            };
            let mut lane_sum = F128::zero();
            for entry in bucket.iter().filter(|e| view.includes(e.source)) {
                for tensor in &entry.tensors {
                    let (low, rest) = record_point.split_at(tensor.low_log);
                    let (high, outside) = rest.split_at(tensor.local_log - tensor.low_log);
                    let low_eq = equality_table(low).map_err(|e| weight_error(e.to_string()))?;
                    let low_val = low_eq
                        .iter()
                        .zip(&tensor.folded)
                        .fold(F128::zero(), |s, (&w, &v)| s + w * v);
                    let (h_lo, h_hi) = high.split_at(tensor.lo_bits);
                    let eq_h_lo = equality_table(h_lo).map_err(|e| weight_error(e.to_string()))?;
                    let eq_h_hi = equality_table(h_hi).map_err(|e| weight_error(e.to_string()))?;
                    let high_lo = eq_h_lo
                        .iter()
                        .zip(&tensor.eq_lo)
                        .fold(F128::zero(), |s, (&a, &b)| s + a * b);
                    let high_hi = eq_h_hi
                        .iter()
                        .zip(&tensor.eq_hi)
                        .fold(F128::zero(), |s, (&a, &b)| s + a * b);
                    let block = tensor.start >> tensor.local_log;
                    let outside_w =
                        outside
                            .iter()
                            .enumerate()
                            .fold(F128::one(), |prod, (bit, &r)| {
                                prod * if (block >> bit) & 1 != 0 {
                                    r
                                } else {
                                    F128::one() + r
                                }
                            });
                    lane_sum += low_val * high_lo * high_hi * outside_w;
                }
            }
            total += lane_w * lane_sum;
        }
        Ok(total)
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test fixtures panic on invalid setup")]
mod tests {
    use super::*;
    use binary_jolt_verifier::bitz::bridge::weights::{Omega, TableBits};
    use binary_jolt_verifier::points::eq_index;

    fn seq(mut s: u128, n: usize) -> Vec<F128> {
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                F128::from_raw(s)
            })
            .collect()
    }

    // keep: (c) factored port weights match verifier Omega::evaluate on Boolean rows and field points across In/Out views
    #[test]
    fn factored_port_weights_match_verifier_omega() {
        let r_bit = seq(0x1111_2222_3333_4444, 6);
        let t_word =
            OmegaTensor::new(4, seq(0xbbbb, 1), TableBits::Word, seq(0xaaaa, 128)).unwrap();
        let t_scalar = OmegaTensor::scalar_window(0, seq(0xcccc, 3)).unwrap();
        let omega_in = Omega::tensors(vec![t_word]).unwrap();
        let omega_out = Omega::tensors(vec![t_scalar]).unwrap();
        let lanes = [
            PortLaneWeight {
                source: SourceId::RamPre,
                port: 0,
                lane: 1,
                coefficient: F128::from_raw(0x12345),
                omega: &omega_in,
            },
            PortLaneWeight {
                source: SourceId::RamPost,
                port: 0,
                lane: 1,
                coefficient: F128::from_raw(0x6789a),
                omega: &omega_out,
            },
            PortLaneWeight {
                source: SourceId::RamPost,
                port: 1,
                lane: 3,
                coefficient: F128::from_raw(0xbcdef),
                omega: &omega_out,
            },
        ];
        let factored = FactoredPortWeights::from_lanes(2, 2, 3, &r_bit, &lanes).unwrap();
        let lane_pt = seq(0xdead_beef, 2);
        let rec_pt = seq(0xcafe_babe, 3);
        let full_pt: Vec<_> = lane_pt.iter().chain(&rec_pt).copied().collect();
        let full_eq = equality_table(&full_pt).unwrap();

        for port in 0..2 {
            for view in [PortView::In, PortView::Out] {
                let mut sum_from_rows = F128::zero();
                for (row, &w_eq) in full_eq.iter().enumerate() {
                    sum_from_rows += w_eq * factored.evaluate_row(port, view, row);
                }
                let direct_pt = factored
                    .evaluate_point(port, view, &lane_pt, &rec_pt)
                    .unwrap();
                let oracle = lanes
                    .iter()
                    .filter(|l| l.port == port && view.includes(l.source))
                    .fold(F128::zero(), |acc, l| {
                        acc + l.coefficient
                            * eq_index(&lane_pt, l.lane).unwrap()
                            * l.omega.evaluate(&rec_pt, &r_bit).unwrap()
                    });
                assert_eq!(sum_from_rows, oracle);
                assert_eq!(direct_pt, oracle);
            }
        }
    }
}
