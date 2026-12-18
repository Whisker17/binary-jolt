//! The port-era Keccak early link and shard proof on the traced guest's
//! records: the prover's `link_provers`, `finish_link` and `prove_link_shards`
//! against the verifier's `prepare_link`, `finish_link` and shard check, with
//! the router's inputs `W_f`, `count_P` and `z_{link,P}` from the records. A
//! batch of their own hosts the five early members, which production runs in
//! a memory batch; `link/chain.rs` covers those hosts.

#[path = "link/batch.rs"]
mod batch;
#[path = "link/chain.rs"]
mod chain;

use crate::trace::{self, Traced};
use binary_jolt_arith::family::segments::Site;
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_isa::PortCall;
use binary_jolt_prover::prover::backend::PortPartition;
use binary_jolt_prover::stages::hosted::prove_standalone;
use binary_jolt_prover::stages::link::keccak::port_link::{
    address_share, finish_link, link_provers, prove_link_shards,
};
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::{
    PhaseNonces, PhaseTable, PlannedPhase, VectorProver, VectorVerifier,
};
use binary_jolt_verifier::points::eq_index;
use binary_jolt_verifier::stages::hosted::{verify_standalone, HostSchedule, HostedMember};
use binary_jolt_verifier::stages::link::keccak::Proof;
use binary_jolt_verifier::stages::link::keccak::Routing;
use binary_jolt_verifier::stages::link::keccak_port::link::{
    late_link, EarlyLink, KeccakPortRecordProof, LinkGeometry, STAGE,
};
use binary_jolt_verifier::stages::link::keccak_port::{KeccakPortRecord, KeccakPortShape};
use binary_jolt_verifier::stages::reduce::ports::{FamilyLowering, PortFamily};
use binary_jolt_verifier::stages::router::cycles::ports::FlagLinkDraw;
use binary_jolt_verifier::transcript::{recorded_fixture, RecordedTranscript};
use jolt_field::{Zero, F128};
use jolt_sumcheck::CompressedSumcheckProof;

pub fn random_fields(mut state: u128) -> impl Iterator<Item = F128> {
    std::iter::from_fn(move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        Some(F128::from_raw(state))
    })
}

pub fn transcript() -> RecordedTranscript {
    recorded_fixture(b"rf-keccak-port-link")
}

/// The traced guest's records under the port-era shape, their committed
/// sheet, and the router's draws the early link reads.
pub struct Early {
    pub traced: Traced,
    pub shape: KeccakPortShape,
    pub family: PortFamily,
    pub geometry: LinkGeometry,
    pub records: Vec<KeccakPortRecord>,
    pub flag: FlagLinkDraw,
    pub r_bit: Vec<F128>,
    pub r_3: Vec<F128>,
}

/// The early record proof and the rounds of the members' own batch.
pub struct Standalone {
    nonces: PhaseNonces,
    pub proof: KeccakPortRecordProof,
    pub rounds: CompressedSumcheckProof<F128>,
}

/// The router's early inputs for a record set and the address share.
pub struct Inputs {
    pub weights: Vec<F128>,
    pub count: F128,
    pub z_link: F128,
    pub address: F128,
}

impl Early {
    pub fn new() -> Self {
        Self::for_partition(KeccakPartition::Sponge)
    }

    fn for_partition(partition: KeccakPartition) -> Self {
        let mut traced = trace::trace();
        traced.calls.retain(|facts| {
            matches!(facts.call, PortCall::Keccak(call) if KeccakPartition::of(call) == partition)
        });
        let shape =
            KeccakPortShape::new(partition, traced.calls.len(), traced.log_T, &traced.layout)
                .unwrap()
                .unwrap();
        let lowering = FamilyLowering::new(&partition.flavours().map(PortCall::Keccak)).unwrap();
        let family = shape.port_family(lowering, traced.layout.clone()).unwrap();
        let placement = (Site::new(&traced.layout, traced.log_T).unwrap())
            .place(&shape.exponents())
            .unwrap();
        let geometry = (shape.port_geometry(family, placement.rects()))
            .and_then(|geometry| shape.link_geometry(&geometry))
            .unwrap();
        Self::with_geometry(traced, shape, geometry)
    }

    fn with_geometry(traced: Traced, shape: KeccakPortShape, geometry: LinkGeometry) -> Self {
        let family = geometry.port().family.clone();
        let records = shape.records(&traced.calls, &family.ram).unwrap();
        let mut random = random_fields(0x243f_6a88_85a3_08d3);
        let flag = FlagLinkDraw {
            ports: random.by_ref().take(family.lowering.ports()).collect(),
            keep: random.next().unwrap(),
            lane: random.next().unwrap(),
            code: random.next().unwrap(),
            r_link: random.by_ref().take(shape.record_bits()).collect(),
        };
        let r_bit = random.by_ref().take(6).collect();
        let r_3 = random.by_ref().take(shape.cycle_layout().bits()).collect();
        Self {
            traced,
            shape,
            family,
            geometry,
            records,
            flag,
            r_bit,
            r_3,
        }
    }

    /// `W_f = Σ_g eq(r_call, g) Fl_f(g) eq(r_3, cycle_g)`, `count_P = Σ_g
    /// Σ_f Fl_f(g) eq(r_3, cycle_g)`, and `z_{link,P}`, whose lane part
    /// `α_lane Σ_g eq(r_call, g) Σ_f Fl_f(g)` the early table proves once the
    /// address share is added back, from integer records.
    pub fn inputs(&self, records: &[KeccakPortRecord]) -> Inputs {
        let r_call = &self.flag.r_link;
        let mut weights = vec![F128::zero(); 2];
        let (mut count, mut lanes) = (F128::zero(), F128::zero());
        for (g, record) in records.iter().enumerate() {
            let call = eq_index(r_call, g).unwrap();
            let cycle = eq_index(&self.r_3, record.cycle).unwrap();
            for (f, _) in record.flags.iter().enumerate().filter(|(_, &set)| set) {
                weights[f] += call * cycle;
                count += cycle;
                lanes += call;
            }
        }
        let address = address_share(
            &self.family,
            records,
            &late_link(&self.family, &self.flag).unwrap(),
            &self.r_bit,
        )
        .unwrap();
        Inputs {
            weights,
            count,
            z_link: self.flag.lane * lanes + address,
            address,
        }
    }

    pub fn link<'a>(&'a self, inputs: &'a Inputs) -> EarlyLink<'a> {
        EarlyLink {
            draw: &self.flag,
            z_link: inputs.z_link,
            weights: &inputs.weights,
            count: inputs.count,
            r_bit: &self.r_bit,
            r_3: &self.r_3,
        }
    }

    fn native_plan(&self) -> Vec<PlannedPhase> {
        PhaseTable::for_phases(Routing::native_phases(self.shape.native_batch().unwrap()))
            .unwrap()
            .planned_phases()
    }

    fn record_plan(&self) -> Vec<PlannedPhase> {
        PhaseTable::for_phases([self.shape.record_phase()])
            .unwrap()
            .planned_phases()
    }

    fn standalone_plan(&self) -> Vec<PlannedPhase> {
        let mut plan = self.native_plan();
        plan.extend(self.record_plan());
        plan
    }

    /// The early record proof, its record point and the shard proof of `records`.
    pub fn prove(&self, records: &[KeccakPortRecord]) -> (Standalone, Vec<F128>, Proof) {
        let mut vectors = VectorProver::for_statement(self.standalone_plan());
        let (mut proof, point, native) = self.prove_on(records, &mut transcript(), &mut vectors);
        proof.nonces = vectors.finish().unwrap();
        (proof, point, native)
    }

    /// [`Self::prove`] on the caller's transcript.
    pub fn prove_on(
        &self,
        records: &[KeccakPortRecord],
        transcript: &mut RecordedTranscript,
        vectors: &mut VectorProver,
    ) -> (Standalone, Vec<F128>, Proof) {
        let (shards, _) = prove_link_shards(
            &[PortPartition {
                shape: &self.shape,
                geometry: &self.geometry,
                records,
            }],
            &self.traced.events,
            (transcript, vectors),
        )
        .unwrap();
        let inputs = self.inputs(records);
        let link = self.link(&inputs);
        let (draw, provers) = link_provers(
            &self.shape,
            records,
            &link,
            inputs.address,
            (transcript, vectors),
        )
        .unwrap();
        let degrees: Vec<&[usize]> = provers.iter().map(|prover| prover.degrees()).collect();
        let schedule = HostSchedule::standalone(&degrees).unwrap();
        let schedule = schedule.into_schedule();
        let (recorded, outcomes) = prove_standalone(provers, schedule, transcript).unwrap();
        let (outputs, _) =
            finish_link(&self.shape, &self.geometry, link.r_3, &draw, &outcomes).unwrap();
        let proof = Standalone {
            nonces: PhaseNonces::default(),
            proof: KeccakPortRecordProof {
                address: inputs.address,
                outputs,
            },
            rounds: recorded.proof,
        };
        (proof, outcomes.last().unwrap().point.clone(), shards)
    }

    /// The verifier's early link and shard check of `proof` and `shards`.
    pub fn verify(
        &self,
        link: &EarlyLink<'_>,
        proof: &Standalone,
        shards: &Proof,
    ) -> Result<(), BinaryJoltVerifierError> {
        let mut vectors = VectorVerifier::planned(proof.nonces.clone(), self.standalone_plan());
        self.verify_on(link, proof, shards, &mut transcript(), &mut vectors)
    }

    /// [`Self::verify`] on the caller's transcript.
    pub fn verify_on(
        &self,
        link: &EarlyLink<'_>,
        proof: &Standalone,
        shards: &Proof,
        transcript: &mut RecordedTranscript,
        vectors: &mut VectorVerifier,
    ) -> Result<(), BinaryJoltVerifierError> {
        let mut native = self
            .shape
            .native_routing(&self.geometry, (transcript, vectors))?
            .verify(shards, (transcript, vectors))?;
        let (draw, checks) = self
            .shape
            .prepare_link(link, &proof.proof, transcript, vectors)?;
        let members: Vec<&dyn HostedMember> = (checks.iter())
            .map(|check| check as &dyn HostedMember)
            .collect();
        let degrees: Vec<&[usize]> = members.iter().map(|member| member.degrees()).collect();
        let schedule = HostSchedule::standalone(&degrees)?.into_schedule();
        let endpoints = verify_standalone(STAGE, &members, &schedule, &proof.rounds, transcript)?;
        let claims = self.shape.finish_link(
            &self.geometry,
            link.r_3,
            &draw,
            &endpoints,
            &proof.proof.outputs,
        )?;
        native.prepend_record_claims(claims);
        Ok(())
    }

    /// Verifies `records`' proof, which must pass for the traced records,
    /// after `perturb` edits it.
    pub fn verify_perturbed(
        &self,
        records: &[KeccakPortRecord],
        perturb: impl FnOnce(&mut KeccakPortRecordProof, &mut Inputs),
    ) -> Result<(), BinaryJoltVerifierError> {
        let (mut proof, _, shards) = self.prove(records);
        let mut inputs = self.inputs(records);
        if records == self.records {
            self.verify(&self.link(&inputs), &proof, &shards).unwrap();
        }
        perturb(&mut proof.proof, &mut inputs);
        self.verify(&self.link(&inputs), &proof, &shards)
    }
}

/// Asserts that `result` is a sumcheck rejection in batch `stage`.
pub fn assert_rejected(result: Result<(), BinaryJoltVerifierError>, stage: &str) {
    let Err(error) = result else {
        panic!("batch {stage} accepted the perturbed proof");
    };
    let error = error.to_string();
    let prefix =
        format!("sumcheck verification failed: stage {stage} sumcheck verification failed: ");
    assert!(error.starts_with(&prefix), "{error}");
}

// keep: (a) all four traced calls prove and verify with their partition flags
#[test]
fn keccak_port_link_proves_all_four_guest_words() {
    for partition in KeccakPartition::ALL {
        let early = Early::for_partition(partition);
        let (proof, point, shards) = early.prove(&early.records);
        for (flavour, &flag) in proof.proof.outputs.iter().take(2).enumerate() {
            assert_eq!(flag, eq_index(&point, flavour).unwrap());
        }
        let inputs = early.inputs(&early.records);
        early.verify(&early.link(&inputs), &proof, &shards).unwrap();
    }
}

// keep: (e) short-hash input flags bind the SHA3 and Keccak initialization constants
#[test]
fn keccak_port_link_keeps_distinct_hash_initializations() {
    let early = Early::for_partition(KeccakPartition::Short);
    let (proof, _, mut native) = early.prove(&early.records);
    let inputs = early.inputs(&early.records);
    let link = early.link(&inputs);
    early.verify(&link, &proof, &native).unwrap();
    native.split.input_short_flags.as_mut().unwrap().swap(0, 1);
    assert_rejected(
        early.verify(&link, &proof, &native),
        "reduce.families:KeccakPortRecord",
    );
}

// keep: (e) moving δ between z_addr and z_link keeps the table's input but changes the bound transcript
#[test]
fn address_share_binds_before_host_mixing() {
    let early = Early::new();
    let delta = F128::from_raw(0x5eed);
    let moved = early.verify_perturbed(&early.records, |proof, inputs| {
        proof.address += delta;
        inputs.z_link += delta;
    });
    assert_rejected(moved, "reduce.families:KeccakPortRecord");
}

// keep: (e) GroupFlags binds both partition flag outputs
#[test]
fn a_perturbed_flag_rejects() {
    let early = Early::new();
    for index in 0..2 {
        let perturbed = early.verify_perturbed(&early.records, |proof, _| {
            proof.outputs[index] += F128::from_raw(1);
        });
        assert_rejected(perturbed, STAGE);
    }
}

// keep: (e) the cycle-pointer members bind the direct and mirror outputs
#[test]
fn a_perturbed_cycle_digit_rejects() {
    let early = Early::new();
    for index in 2..early.shape.link_outputs().len() {
        let perturbed = early.verify_perturbed(&early.records, |proof, _| {
            proof.outputs[index] += F128::from_raw(1);
        });
        assert_rejected(perturbed, STAGE);
    }
}

// keep: (e) the S12 split must agree with the native layer boundary
#[test]
fn a_perturbed_checkpoint_rejects() {
    let early = Early::new();
    let (proof, _, mut native) = early.prove(&early.records);
    let inputs = early.inputs(&early.records);
    let link = early.link(&inputs);
    early.verify(&link, &proof, &native).unwrap();
    native.split.middle.checkpoints[0] += F128::from_raw(1);
    assert_rejected(
        early.verify(&link, &proof, &native),
        "reduce.families:Keccak",
    );
}

// keep: (e) the address share and the early tables reject a record past the cube and a base past the word
#[cfg(target_pointer_width = "64")]
#[test]
fn keccak_port_link_rejects_records_past_the_cube_and_bases_past_the_word() {
    let early = Early::new();
    let share = |records: &[KeccakPortRecord]| {
        let share = address_share(
            &early.family,
            records,
            &late_link(&early.family, &early.flag).unwrap(),
            &early.r_bit,
        );
        share.map(|_| ()).map_err(|error| error.to_string())
    };
    let mut records = early.records.clone();
    assert_eq!(share(&records), Ok(()));
    records.push(early.shape.dead().clone());
    let error = share(&records).unwrap_err();
    assert!(
        error.ends_with("more records than the record cube"),
        "{error}"
    );
    let inputs = early.inputs(&early.records);
    let proved = link_provers(
        &early.shape,
        &records,
        &early.link(&inputs),
        inputs.address,
        (
            &mut transcript(),
            &mut VectorProver::for_statement(early.record_plan()),
        ),
    );
    let error = proved.err().unwrap().to_string();
    assert!(
        error.ends_with("more records than the record cube"),
        "{error}"
    );
    let mut records = early.records.clone();
    // The largest base whose byte address fits, and the next one.
    let lowest = early.family.ram.lowest_address();
    let last = ((u64::MAX - lowest) / 8) as usize;
    records[0].bases[0] = last;
    assert_eq!(share(&records), Ok(()));
    records[0].bases[0] = last + 1;
    let error = share(&records).unwrap_err();
    assert!(error.ends_with("a byte address past the word"), "{error}");
}

// keep: (c) one joint GKR opens only allocated flag and checkpoint cells, even across the native floor
#[test]
fn native_keccak_capacities_bind_allocated_cells() {
    check_native_capacities(|partitions, traced, vectors| {
        prove_link_shards(partitions, &traced.events, (&mut transcript(), vectors))
            .unwrap()
            .0
    });
}

// keep: (c) a dense witness checks both live corners even when they share a single GKR block
#[test]
fn dense_keccak_capacities_bind_allocated_cells() {
    check_native_capacities(dense_proof);
}

fn check_native_capacities(
    prove: impl Fn(&[PortPartition<'_>], &Traced, &mut VectorProver) -> Proof,
) {
    use binary_jolt_arith::keccak::KeccakNative;
    use binary_jolt_verifier::stages::reduce::cycles::family::FamilyClaims;
    use std::num::NonZeroU32;

    let traced = trace::trace();
    let layout = &traced.layout;
    let log_t = 10;
    let site = Site::new(layout, log_t).unwrap();
    for sizes in [
        [1, 0],
        [0, 1],
        [1, 1],
        [18, 18],
        [13, 28],
        [256, 256],
        [256, 257],
        [511, 1],
    ] {
        let capacities = sizes.map(NonZeroU32::new);
        let batch = KeccakNative::new(capacities).unwrap();
        let mut exponents = Vec::new();
        let mut shapes = Vec::new();
        for (partition, size) in KeccakPartition::ALL.into_iter().zip(capacities) {
            if let Some(size) = size {
                let shape = KeccakPortShape::with_capacity(partition, size, log_t, layout).unwrap();
                let start = exponents.len();
                exponents.extend(shape.exponents());
                shapes.push((shape, start..exponents.len()));
            }
        }
        let placement = site.place(&exponents).unwrap();
        let mut tables = Vec::new();
        let mut bits = Vec::new();
        for (shape, range) in shapes {
            let partition = shape.partition();
            let calls: Vec<_> = traced.calls.iter()
                .filter(|facts| matches!(facts.call, PortCall::Keccak(call) if KeccakPartition::of(call) == partition))
                .take(shape.capacity() as usize)
                .cloned()
                .collect();
            let records = shape.records(&calls, layout).unwrap();
            bits.extend(crate::writer::write(&shape, &records));
            let lowering =
                FamilyLowering::new(&partition.flavours().map(PortCall::Keccak)).unwrap();
            let family = shape.port_family(lowering, layout.clone()).unwrap();
            let geometry = shape
                .port_geometry(family, &placement.rects()[range])
                .unwrap();
            let link = shape.link_geometry(&geometry).unwrap();
            tables.push((shape, link, records));
        }
        let partitions: Vec<_> = tables
            .iter()
            .map(|(shape, geometry, records)| PortPartition {
                shape,
                geometry,
                records,
            })
            .collect();
        let plan = PhaseTable::for_phases(Routing::native_phases(batch))
            .unwrap()
            .planned_phases();
        let mut prover = VectorProver::for_statement(plan.clone());
        let proof = prove(&partitions, &traced, &mut prover);
        let mut verifier = VectorVerifier::planned(prover.finish().unwrap(), plan);
        let mut replay = transcript();
        let geometries = partitions
            .iter()
            .map(|p| p.geometry.routing(p.shape).unwrap());
        let routing = Routing::joint(geometries, (&mut replay, &mut verifier)).unwrap();
        assert_eq!(routing.native_shape().n_log(), usize::from(batch.n()));
        let routed = routing
            .verify(&proof, (&mut replay, &mut verifier))
            .unwrap();
        verifier.finish().unwrap();
        let mut family = FamilyClaims::default();
        family.extend_keccak(routed).unwrap();
        let claims = family.ordered();
        assert_eq!(
            claims.len(),
            4 * partitions.len() + 2 * usize::from(sizes[0] != 0)
        );
        for claim in claims {
            claim.check(placement.log_rows()).unwrap();
            let mut value = F128::zero();
            for read in claim.reads {
                let index = placement
                    .rects()
                    .iter()
                    .position(|r| *r == read.rect)
                    .unwrap();
                for (offset, &set) in bits[index].iter().enumerate() {
                    if set {
                        value += read.weight_at(offset as u64);
                    }
                }
            }
            assert_eq!(value, claim.value, "capacities {sizes:?}");
        }
    }
}

fn dense_proof(
    partitions: &[PortPartition<'_>],
    traced: &Traced,
    vectors: &mut VectorProver,
) -> Proof {
    use binary_jolt_arith::records::KeccakRecord;
    use binary_jolt_keccak::{prove, OutputClaim, PermutationStatement, Witness};
    use binary_jolt_verifier::points::{equality_table, WordLift};
    use binary_jolt_verifier::stages::link::keccak::{BoundaryTargets, SplitTargets};

    let mut prover = transcript();
    let tables = partitions
        .iter()
        .map(|p| p.geometry.routing(p.shape).unwrap());
    let mut routing = Routing::joint(tables, (&mut prover, vectors)).unwrap();
    let shape = routing.native_shape();
    let low = routing.instance().len();
    let mut inputs = vec![[0; 25]; shape.n()];
    let flags = |p: &PortPartition<'_>, point: &[F128]| {
        let weights = equality_table(&point[..p.shape.record_bits()]).unwrap();
        [0, 1].map(|i| {
            p.records
                .iter()
                .zip(&weights)
                .filter_map(|(record, &w)| record.flags[i].then_some(w))
                .sum()
        })
    };
    let mut output_flags = Vec::new();
    let mut output_lanes = Vec::new();
    for (p, chunk) in partitions.iter().zip(inputs.chunks_exact_mut(1 << low)) {
        for (dest, record) in chunk.iter_mut().zip(p.records) {
            if record.flags != [false; 2] {
                let facts = traced
                    .calls
                    .iter()
                    .find(|c| c.cycle == record.cycle)
                    .unwrap();
                let PortCall::Keccak(call) = facts.call else {
                    panic!("expected Keccak")
                };
                dest.copy_from_slice(&KeccakRecord::input_from_ports(call, &facts.ports)[..25]);
            }
        }
        output_flags.push(flags(p, routing.instance()));
        let weights = equality_table(routing.instance()).unwrap();
        let mut lanes = [F128::zero(); 25];
        for (rank, weight) in weights.into_iter().enumerate() {
            let record = p.records.get(rank).unwrap_or_else(|| p.shape.dead());
            for (lane, value) in lanes.iter_mut().zip(KeccakRecord::complete(record.s12)) {
                *lane += weight * F128::from_raw(u128::from(value));
            }
        }
        output_lanes.push(lanes);
    }
    let _ = routing
        .native_statement(&output_lanes, &output_flags, (&mut prover, vectors))
        .unwrap();
    let expected = OutputClaim::of_inputs(shape, &inputs, routing.instance().to_vec()).unwrap();
    let statement = PermutationStatement::new(shape, expected).unwrap();
    let witness = Witness::generate(shape, &inputs).unwrap();
    let (reduction, claims) = prove(&mut prover, &statement, &witness).unwrap();
    let boundary = |point: &[F128]| {
        let (instance, tail) = point.split_at(shape.n_log());
        let lanes = equality_table(&tail[..5]).unwrap();
        let lift = WordLift::new(&tail[6..]).unwrap();
        let evaluate = |words: &[u64]| -> F128 {
            lanes
                .iter()
                .zip(words)
                .map(|(&w, &x)| w * lift.evaluate(x))
                .sum()
        };
        let input = equality_table(instance)
            .unwrap()
            .iter()
            .zip(&inputs)
            .map(|(&w, words)| w * evaluate(words))
            .sum();
        let checkpoints = partitions
            .iter()
            .map(|p| {
                equality_table(&instance[..p.shape.record_bits()])
                    .unwrap()
                    .iter()
                    .enumerate()
                    .map(|(i, &w)| {
                        w * evaluate(&p.records.get(i).unwrap_or_else(|| p.shape.dead()).s12)
                    })
                    .sum()
            })
            .collect();
        BoundaryTargets { input, checkpoints }
    };
    let split = SplitTargets {
        middle: boundary(&claims.middle.unwrap().point),
        inputs: boundary(&claims.inputs.point),
        input_short_flags: partitions
            .iter()
            .find(|p| p.shape.partition() == KeccakPartition::Short)
            .map(|p| flags(p, &claims.inputs.point)),
    };
    Proof {
        output_lanes,
        output_flags,
        reduction,
        split,
    }
}
