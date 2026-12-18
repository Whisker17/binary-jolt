use super::*;
use crate::prover::backend::HostedDeviceSpec;
use crate::stages::hosted::{prove_standalone, HostedOutcome};
use binary_jolt_arith::Layout;
use binary_jolt_isa::{BigintFlavour, KeccakCall, PortCall};
use binary_jolt_verifier::points::{eq, eq_index, lift};
use binary_jolt_verifier::stages::hosted::{verify_standalone, HostSchedule, HostedMember};
use binary_jolt_verifier::stages::link::record::RecordRelation;
use binary_jolt_verifier::stages::memory::read::ports::RamPortFields;
use binary_jolt_verifier::stages::reduce::ports::{
    FamilyLowering, Functional, PointerSegment, PointerSegments, PortCheck, PortReads,
    PortSegments, PushedWeight, Selector, TileTable, WordSegment,
};
use binary_jolt_verifier::transcript::recorded_fixture;
use jolt_field::One;
use jolt_verifier::VerifierError;

mod honest;
mod resident;
mod soundness;
mod symbolic;

fn random_fields(mut state: u128) -> impl Iterator<Item = F128> {
    std::iter::from_fn(move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        Some(F128::from_raw(state))
    })
}

/// The RAM word at `address` before any call.
fn before(address: usize) -> u64 {
    (address as u64 ^ 0x9e37_79b9).wrapping_mul(0x2545_f491_4f6c_dd1d)
}

fn output(call: usize, lane: usize) -> u64 {
    ((call * 64 + lane) as u64 ^ 0x51ed).wrapping_mul(0xd6e8_feb8_6659_fd93)
}

fn segments(
    family_words: &[WordSource],
    cycle: &PointerLayout,
    bases: &[PointerLayout],
) -> PortSegments {
    let block = |segment, layout: &PointerLayout| PointerSegments {
        chunks: layout
            .chunks()
            .iter()
            .map(|chunk| chunk.columns.clone())
            .collect(),
        blocks: vec![PointerSegment {
            segment,
            columns: 0..layout.aux_columns(),
        }],
    };
    let words = family_words.len();
    PortSegments {
        words: family_words
            .iter()
            .enumerate()
            .map(|(segment, &source)| {
                (
                    source,
                    WordSegment {
                        segment,
                        first_lane: 0,
                        lane_bits: 5,
                    },
                )
            })
            .collect(),
        flags: Some(words),
        cycle: block(words + 1, cycle),
        bases: bases
            .iter()
            .enumerate()
            .map(|(port, base)| block(words + 2 + port, base))
            .collect(),
    }
}

/// The RAM word a record's write leaves at `address` for lane `lane`.
type After = fn(usize, usize, usize) -> u64;

/// The sponge flavours, one record each, over a 256-word RAM.
fn keccak() -> (PortFamily, Vec<PortRecord>, After) {
    keccak_over(PointerLayout::affine(8, 2).unwrap())
}

fn keccak_over(base: PointerLayout) -> (PortFamily, Vec<PortRecord>, After) {
    let calls = [KeccakCall::KeccakF, KeccakCall::KeccakFXor].map(PortCall::Keccak);
    let lowering = FamilyLowering::new(&calls).unwrap();
    let cycle = PointerLayout::new(6).unwrap();
    let bases = vec![base.clone(), base];
    let segments = segments(&[WordSource::Increment(0)], &cycle, &bases);
    let ram = Layout::new(1, bases[0].bits(), 0x7fff_8000).unwrap();
    let family =
        PortFamily::new(lowering, 3, Selector::Flags, cycle, bases, ram, segments).unwrap();
    let mut records: Vec<_> = [[17, 0], [60, 100]]
        .into_iter()
        .enumerate()
        .map(|(flavour, bases)| {
            let delta = (0..25).map(|lane| before(bases[0] + lane) ^ output(flavour, lane));
            PortRecord {
                flavour: Some(flavour),
                cycle: 3 + 5 * flavour,
                bases: bases.to_vec(),
                words: vec![(WordSource::Increment(0), delta.collect())],
            }
        })
        .collect();
    records.resize(8, dead(2));
    (family, records, |call, lane, _| output(call, lane))
}

fn dead(ports: usize) -> PortRecord {
    PortRecord {
        flavour: None,
        cycle: 0,
        bases: vec![0; ports],
        words: Vec::new(),
    }
}

/// The reference `MULMOD` class: three live records of four.
fn mulmod() -> (PortFamily, Vec<PortRecord>, After) {
    let call = PortCall::Bigint(BigintFlavour::from_slot(0, false).unwrap());
    let lowering = FamilyLowering::new(&[call]).unwrap();
    let base = PointerLayout::affine(20, 5).unwrap();
    let cycle = PointerLayout::new(6).unwrap();
    let mut segments = segments(
        &[WordSource::Increment(2)],
        &cycle,
        &[base.clone(), base.clone(), base.clone()],
    );
    segments.flags = None;
    let ram = Layout::new(1, 20, 0x7fff_8000).unwrap();
    let family = PortFamily::new(
        lowering,
        2,
        Selector::Tiles(TileTable::one_class(0, 3, 2).unwrap()),
        cycle,
        vec![base; 3],
        ram,
        segments,
    )
    .unwrap();
    let mut records: Vec<_> = [
        [5, 900, 0xfffff - 3],
        [0x7_0000, 0x7_0004, 0x8_0000],
        [14, 12, 0x7_00fe],
    ]
    .into_iter()
    .enumerate()
    .map(|(call, bases)| PortRecord {
        flavour: Some(0),
        cycle: 7 + 9 * call,
        bases: bases.to_vec(),
        words: vec![(
            WordSource::Increment(2),
            (0..4).map(|lane| output(call, lane)).collect(),
        )],
    })
    .collect();
    records.push(dead(3));
    (family, records, |call, lane, address| {
        before(address) ^ output(call, lane)
    })
}

/// Every draw the members read, from one seed.
struct Draws {
    points: PortPoints,
    tau: Vec<F128>,
    eta: Vec<F128>,
    /// `μ`, drawn for a protected writer.
    mu: Option<F128>,
    mu_prime: F128,
    virtual_fold: F128,
    mirror: Vec<Vec<MirrorCoefficients>>,
    pushed: Vec<Vec<F128>>,
}

impl Draws {
    fn new(family: &PortFamily, seed: u128) -> Self {
        let mut random = random_fields(seed);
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
        let mirror = family
            .bases
            .iter()
            .map(|base| {
                MirrorCoefficients::split(base, &take(MirrorCoefficients::draws(base))).unwrap()
            })
            .collect();
        let [mu, mu_prime, virtual_fold] = take(3).try_into().unwrap();
        let mu = family.lowering.writes().then_some(mu);
        Self {
            points,
            tau: take(family.records),
            eta: take(ports),
            mu,
            mu_prime,
            virtual_fold,
            mirror,
            pushed: (0..ports).map(|_| take(width)).collect(),
        }
    }

    fn pushed(&self, port: usize, row: usize) -> F128 {
        eq_index(&self.pushed[port], row).unwrap()
    }

    fn witness<'a>(
        &'a self,
        family: &'a PortFamily,
        records: &'a [PortRecord],
        pushed: &'a (dyn Fn(usize, PortView, usize) -> F128 + Sync),
    ) -> PortWitness<'a> {
        PortWitness {
            family,
            points: &self.points,
            records,
            mirror: Some(&self.mirror),
            pushed,
        }
    }

    fn reads(&self, family: &PortFamily) -> PortReads {
        let lane = vec![F128::zero(); family.lane_bits()];
        PortReads::compile(family, &self.points, &lane, Some(&self.mirror)).unwrap()
    }

    fn fields(&self, family: &PortFamily) -> RamPortFields {
        RamPortFields {
            virtual_readers: 1,
            read_writers: usize::from(self.mu.is_some()),
            value_writers: usize::from(family.lowering.writes()),
        }
    }

    /// Every applicable member, in `PortFamily::members` order.
    fn members(&self, family: &PortFamily) -> Vec<PortMember> {
        let reads = self.reads(family);
        family
            .members()
            .into_iter()
            .map(|relation| {
                if relation == RecordRelation::PortAccess {
                    family.access(&reads, self.virtual_fold)
                } else if relation == RecordRelation::PortWrite {
                    let residual = family.lowering.increment_residual();
                    family.write(
                        &reads,
                        self.fields(family),
                        self.mu,
                        residual.then_some(self.mu_prime),
                    )
                } else if relation == RecordRelation::PortBounds {
                    family.bounds(&reads, &self.tau, &self.eta)
                } else {
                    family.one_hot(&reads, &self.tau)
                }
            })
            .collect::<Result<_, _>>()
            .unwrap()
    }
}

/// Proves `members` with `provers` and verifies them against `targets`, the
/// verifier's independently derived input claims.
fn prove_and_verify(
    draws: &Draws,
    members: &[PortMember],
    provers: Vec<PortProver>,
    targets: &[F128],
) -> (Vec<HostedOutcome>, Result<(), VerifierError>) {
    assert!(provers.iter().all(|prover| match prover.device_spec() {
        Some(HostedDeviceSpec::Port(spec)) => {
            spec.kernel
                .inspect_device(|kernel| !kernel.terms.is_empty())
                .unwrap()
        }
        _ => false,
    }));
    let weight = |port: usize, _: PortView, point: &[F128]| {
        eq(&draws.pushed[port], point).map_err(PortError::from)
    };
    let inputs = members.iter().zip(targets).map(|(m, &t)| (m, t, weight));
    standalone(b"rf-ports", provers, inputs.collect())
}

fn standalone<'a, W: PushedWeight + 'a>(
    seed: &[u8],
    provers: Vec<PortProver>,
    inputs: Vec<(&'a PortMember, F128, W)>,
) -> (Vec<HostedOutcome>, Result<(), VerifierError>) {
    let degrees: Vec<_> = inputs.iter().map(|(m, _, _)| m.check().degrees()).collect();
    let widths: Vec<_> = degrees.iter().map(Vec::as_slice).collect();
    let schedule = HostSchedule::standalone(&widths).unwrap().into_schedule();
    let provers = provers
        .into_iter()
        .map(|p| Box::new(p) as Box<dyn HostedProver>)
        .collect();
    let mut prover = recorded_fixture(seed);
    let (proof, outcomes) = prove_standalone(provers, schedule.clone(), &mut prover).unwrap();
    assert_eq!(inputs.len(), outcomes.len());
    let checks: Vec<_> = inputs
        .into_iter()
        .zip(&outcomes)
        .map(|((m, target, pushed), end)| {
            PortCheck::new(m, target, &end.output_claims, Box::new(pushed)).unwrap()
        })
        .collect();
    let hosted: Vec<_> = checks.iter().map(|c| c as &dyn HostedMember).collect();
    let mut verifier = recorded_fixture(seed);
    let verdict = verify_standalone(
        "reduce.ports",
        &hosted,
        &schedule,
        &proof.proof,
        &mut verifier,
    );
    let verdict = verdict.map(|verified| {
        assert_eq!(verified.len(), outcomes.len());
        for (checked, end) in verified.iter().zip(&outcomes) {
            assert_eq!(checked.point, end.point);
            assert_eq!(checked.coefficient, end.coefficient);
            assert_eq!(checked.scale, end.scale);
        }
    });
    drop(checks);
    (outcomes, verdict)
}
