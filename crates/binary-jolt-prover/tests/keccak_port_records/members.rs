//! The port members over a family's records, with every draw from one
//! seed, and their claimed sums from RAM semantics.

use binary_jolt_isa::{PortCall, PortCycle};
use binary_jolt_verifier::points::{eq_index, lift};
use binary_jolt_verifier::stages::link::pointer::MirrorCoefficients;
use binary_jolt_verifier::stages::link::record::RecordRelation;
use binary_jolt_verifier::stages::memory::read::ports::RamPortFields;
use binary_jolt_verifier::stages::reduce::ports::{PortFamily, PortMember, PortPoints, PortReads};
use jolt_field::{Zero, F128};

/// Every draw the members read.
pub struct Draws {
    pub points: PortPoints,
    tau: Vec<F128>,
    eta: Vec<F128>,
    mu: Option<F128>,
    mu_prime: F128,
    virtual_fold: F128,
    pub mirror: Vec<Vec<MirrorCoefficients>>,
    pushed: Vec<Vec<F128>>,
}

impl Draws {
    pub fn new(family: &PortFamily, mut state: u128) -> Self {
        let mut random = std::iter::from_fn(move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            Some(F128::from_raw(state))
        });
        let mut take = |n| random.by_ref().take(n).collect::<Vec<_>>();
        let ports = family.lowering.ports();
        let width = family.lane_bits() + family.records;
        let points = PortPoints {
            straddle: None,
            a_ram: take(family.ram.log_K_ram()),
            r_bit: take(6),
            r_4: take(family.cycle.bits()),
            r_5: take(family.cycle.bits()),
            r_3: None,
        };
        let mirror = (family.bases.iter())
            .map(|base| {
                MirrorCoefficients::split(base, &take(MirrorCoefficients::draws(base))).unwrap()
            })
            .collect();
        let [mu, mu_prime, virtual_fold] = take(3).try_into().unwrap();
        Self {
            points,
            tau: take(family.records),
            eta: take(ports),
            mu: family.lowering.writes().then_some(mu),
            mu_prime,
            virtual_fold,
            mirror,
            pushed: (0..ports).map(|_| take(width)).collect(),
        }
    }

    pub fn pushed(&self, port: usize, row: usize) -> F128 {
        eq_index(&self.pushed[port], row).unwrap()
    }

    /// Every applicable member, in `PortFamily::members` order.
    pub fn members(&self, family: &PortFamily) -> Vec<PortMember> {
        let lane = vec![F128::zero(); family.lane_bits()];
        let reads = PortReads::compile(family, &self.points, &lane, Some(&self.mirror)).unwrap();
        let fields = RamPortFields {
            virtual_readers: 1,
            read_writers: usize::from(self.mu.is_some()),
            value_writers: usize::from(family.lowering.writes()),
        };
        (family.members().into_iter())
            .map(|relation| {
                if relation == RecordRelation::PortAccess {
                    family.access(&reads, self.virtual_fold)
                } else if relation == RecordRelation::PortWrite {
                    let residual = family.lowering.increment_residual();
                    family.write(&reads, fields, self.mu, residual.then_some(self.mu_prime))
                } else if relation == RecordRelation::PortBounds {
                    family.bounds(&reads, &self.tau, &self.eta)
                } else {
                    family.one_hot(&reads, &self.tau)
                }
            })
            .collect::<Result<_, _>>()
            .unwrap()
    }

    /// Sums each traced call's contribution using its flavour, write deltas,
    /// addresses relative to `lowest` and cycle. Padding selects no flavour.
    pub fn target(
        &self,
        relation: RecordRelation,
        family: &PortFamily,
        calls: &[PortCycle],
        lowest: u64,
    ) -> F128 {
        let points = &self.points;
        let at = |point: &[F128], index| eq_index(point, index).unwrap();
        let mut sum = F128::zero();
        for (call, facts) in calls.iter().enumerate() {
            let PortCall::Keccak(traced) = facts.call else {
                panic!("call {call} is not a Keccak call");
            };
            for (flavour, port, lowering) in family.lowering.active() {
                if family.lowering.flavours()[flavour].call != PortCall::Keccak(traced) {
                    continue;
                }
                let words = &facts.ports[port];
                let base = ((words.first_address - lowest) / 8) as usize;
                for lane in 0..lowering.words {
                    let row = lane + (call << family.lane_bits());
                    let ram = at(&points.a_ram, base + lane);
                    let delta = words.xor_deltas.as_ref().map_or(0, |deltas| deltas[lane]);
                    sum += match relation {
                        RecordRelation::PortAccess => {
                            let weight = self.virtual_fold * self.pushed(port, row);
                            weight * ram * at(&points.r_4, facts.cycle)
                        }
                        RecordRelation::PortWrite if lowering.increment.is_some() => {
                            let cycles = at(&points.r_5, facts.cycle)
                                + self
                                    .mu
                                    .map_or(F128::zero(), |mu| mu * at(&points.r_4, facts.cycle));
                            let residual = if lowering.output.is_some() {
                                self.mu_prime * self.pushed(port, row)
                            } else {
                                F128::zero()
                            };
                            lift(delta, &points.r_bit).unwrap() * (ram * cycles + residual)
                        }
                        _ => F128::zero(),
                    };
                }
            }
        }
        sum
    }
}
