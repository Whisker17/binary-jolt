//! Batches `memory.read`, `memory.image` for a committed program and
//! `memory.value` on one replay of the key's initial RAM, in which each honest
//! straddle or MULMOD record supplies RAM port events at its cycle. The
//! router's native read claims are the replay's words at one random cell.

use super::harness::Key;
use super::scenario::Origin;
use crate::records::Bound;
use binary_jolt_arith::{CycleFacts, LOG_SHEET_COLUMNS, SHEET_COLUMNS};
use binary_jolt_kernels::column_pass::column_pass;
use binary_jolt_kernels::memory::ports::{RamPortAccess, RamPortId, RamPortWord};
use binary_jolt_kernels::memory::RamPortEvents;
use binary_jolt_prover::backend::BinaryJoltBackend;
use binary_jolt_prover::bitz::bridge::{memory_words, port_prefix_exit_fields, PortedProvider};
use binary_jolt_prover::commitment::transparent::{TransparentBits, TransparentStaticOpening};
use binary_jolt_prover::plane::{BinaryJoltPlane, BinaryJoltWitness, CycleWords, WitnessTraceRef};
use binary_jolt_prover::stages::link::ports::PortRecord;
use binary_jolt_prover::stages::memory::{
    image as memory_image, read as memory_read, value as memory_value,
};
use binary_jolt_verifier::bitz::bridge::claims::SourceId;
use binary_jolt_verifier::bitz::bridge::ports::{OffsetGather, PortProvider};
use binary_jolt_verifier::bitz::bridge::weights::{Omega, OmegaTensor, WORD_BITS};
use binary_jolt_verifier::commitment::{Face, FaceClaim, StaticOpening};
use binary_jolt_verifier::grinding::{
    PhaseNonces, PhaseSite, PhaseTable, PlannedPhase, VectorProver, VectorVerifier,
};
use binary_jolt_verifier::points::lift;
use binary_jolt_verifier::program::ProgramShape;
use binary_jolt_verifier::proof::{
    BatchProof, ImageBatchProof, ReadCheckingValues, ValEvaluationValues,
};
use binary_jolt_verifier::stages::memory::image::verify::{
    self as image_verify, Output as ImageOutput,
};
use binary_jolt_verifier::stages::memory::read::ports::{RamMemoryRead, RamPortFamily};
use binary_jolt_verifier::stages::memory::read::verify::{
    self as read_verify, Output as ReadOutput,
};
use binary_jolt_verifier::stages::memory::value::verify::{
    self as value_verify, Output as ValueOutput, SnapshotEvaluations,
};
use binary_jolt_verifier::stages::reduce::ports::{OldWord, PortGeometry, PortPoints, WordSource};
use binary_jolt_verifier::stages::router::cycles::{
    verify::Output as RouterCyclesBatchOutput, RouterCyclesBatchOutputClaims,
    RouterCyclesBatchOutputPoints, RouterCyclesBatchSumchecks,
};
use binary_jolt_verifier::stages::router::slots::{
    verify::Output as RouterSlotsBatchOutput, RouterShortOutputClaims, RouterSlotsBatchOutputClaims,
};
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::sumcheck::RoundEvidence;
use binary_jolt_verifier::transcript::{recorded_fixture, RecordedTranscript};
use jolt_field::{One, Zero, F128};
use jolt_kernels::KernelContext;
use jolt_poly::{eq_index, PointRef};
use jolt_protocol_traits::claims::OutputClaims;
use jolt_verifier::stages::relations::ConcreteSumcheck;
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::collections::HashMap;

fn transcript() -> RecordedTranscript {
    recorded_fixture(b"rf-zicclsm-ram")
}

/// The RAM batches' proofs and the router outputs they consume.
pub struct Ram {
    slots: RouterSlotsBatchOutput,
    cycles: RouterCyclesBatchOutput,
    nonces: PhaseNonces,
    read: BatchProof<ReadCheckingValues>,
    image: Option<ImageBatchProof>,
    value: BatchProof<ValEvaluationValues>,
    /// The prover's outputs.
    pub outputs: Outputs,
}

/// The outputs of batches `memory.read` and `memory.value`.
pub struct Outputs {
    read: ReadOutput,
    value: ValueOutput,
    mulmod_delta: Option<(usize, F128)>,
}

pub struct Scalar<'a> {
    pub id: usize,
    pub records: &'a [PortRecord],
    pub origins: &'a [Origin],
    pub pushed: &'a [F128],
}

impl Scalar<'_> {
    fn prefix(&self, memory: &mut RamMemoryRead<F128>, r_bit: &[F128]) {
        let words: HashMap<_, _> = self
            .origins
            .iter()
            .map(|origin| (origin.cycle, origin.old))
            .collect();
        for (record, row) in self.records.iter().enumerate() {
            let old = words.get(&row.cycle).copied().unwrap_or_default();
            for (lane, word) in old.into_iter().enumerate() {
                let weight = eq_index(
                    &PointRef::low_to_high(self.pushed),
                    (2 * record + lane) as u128,
                );
                memory.target += weight * lift(word, r_bit).unwrap();
                memory.words.push(((self.id, record, 0, lane), weight));
            }
        }
    }
}

pub struct Mulmod<'a> {
    pub geometry: &'a PortGeometry,
    pub records: &'a [PortRecord],
    pub pushed: &'a [Vec<F128>],
}

impl Mulmod<'_> {
    fn append_events(&self, events: &mut Vec<(usize, RamPortWord)>) {
        let family = self.geometry.id;
        for (record, row) in self.records.iter().enumerate() {
            for (_, port, plane) in self.geometry.family.lowering.active() {
                let increments = row.words.iter().find_map(|(source, words)| {
                    (*source == WordSource::Increment(port)).then_some(words)
                });
                for lane in 0..plane.words {
                    let access = match increments {
                        Some(words) => RamPortAccess::Write {
                            old: None,
                            delta: words[lane],
                        },
                        None => RamPortAccess::Read { old: None },
                    };
                    let id = RamPortId {
                        family,
                        record,
                        port,
                        lane,
                    };
                    let address = row.bases[port] + lane;
                    events.push((
                        row.cycle,
                        RamPortWord {
                            id,
                            address,
                            access,
                        },
                    ));
                }
            }
        }
    }

    fn prefix(
        &self,
        r_bit: &[F128; WORD_BITS],
        events: &RamPortEvents,
        cycles: usize,
    ) -> (RamMemoryRead<F128>, (usize, F128)) {
        let family = &self.geometry.family;
        let ordinal = self.geometry.id % 256;
        let mut gathers = [SourceId::RamPre, SourceId::RamPost].map(OffsetGather::new);
        let mut words = 0;
        for (_, port, plane) in family.lowering.active() {
            let post = match plane.old_word().unwrap() {
                OldWord::RouteInput => 0,
                OldWord::RouteOutput => 1,
            };
            words = plane.words;
            let (lanes, records) = self.pushed[port].split_at(family.lane_bits());
            for lane in 0..words {
                let window = OmegaTensor::word_window(0, records.to_vec(), r_bit).unwrap();
                let coefficient = eq_index(&PointRef::low_to_high(lanes), lane as u128);
                let omega = Omega::tensors(vec![window]).unwrap();
                gathers[post]
                    .add_port_weight(
                        PortProvider::Bigint(ordinal),
                        port * words + lane,
                        coefficient,
                        &omega,
                    )
                    .unwrap();
            }
        }
        let class = PortedProvider {
            provider: PortProvider::Bigint(ordinal),
            words,
            log_records: family.records,
            live: self.records.len(),
        };
        let classes = [(
            class,
            self.records.iter().map(|record| record.cycle).collect(),
        )];
        let weighted = || gathers.iter().map(|gather| (F128::one(), gather));
        let fields = port_prefix_exit_fields(weighted(), &classes, events, cycles, r_bit).unwrap();
        let words = memory_words(weighted(), &[class], r_bit).unwrap();
        (
            RamMemoryRead {
                fold: F128::zero(),
                target: fields[0],
                words,
            },
            (self.geometry.id, fields[1]),
        )
    }
}

fn read_sites(checked: &CheckedInputs<'_, TransparentBits>) -> Vec<PlannedPhase> {
    PhaseTable::for_checked(checked)
        .unwrap()
        .planned_phases()
        .into_iter()
        .filter(|phase| {
            matches!(
                phase.site(),
                PhaseSite::Output | PhaseSite::RegisterRead | PhaseSite::RamProtect
            )
        })
        .collect()
}

impl Ram {
    /// Proves the RAM batches of `checked` on `key`'s initial RAM with the
    /// honest records as port events.
    pub fn prove(
        key: &Key,
        checked: &CheckedInputs<'_, TransparentBits>,
        straddle: &[Scalar<'_>],
        mulmod: Option<Mulmod<'_>>,
    ) -> Result<Self, String> {
        let (witness, events) = replay(key, checked, straddle, mulmod.as_ref())?;
        let WitnessTraceRef::Narrow(trace) = witness.trace() else {
            return Err("the replay's digits exceed 64 bits".to_owned());
        };
        let (mut slots, cycles) = upstream(checked, &witness, 0x5eed);
        let mulmod_delta = mulmod.map(|mulmod| {
            let r_bit = slots.x[..WORD_BITS].try_into().unwrap();
            let (memory, delta) = mulmod.prefix(r_bit, &events, witness.cycle_count());
            slots.memory = Some(memory);
            delta
        });
        for scalar in straddle {
            scalar.prefix(
                slots.memory.get_or_insert_with(RamMemoryRead::default),
                &slots.x[..WORD_BITS],
            );
        }
        if slots.memory.is_none()
            && checked
                .port_plan()
                .families()
                .iter()
                .any(RamPortFamily::reads_virtually)
        {
            // The Keccak fixtures supply synthetic record-side claims. There are no
            // corresponding word weights in this native RAM replay.
            slots.memory = Some(RamMemoryRead::default());
        }
        let preprocessing = key.preprocessing();
        let routes = (preprocessing
            .verifier()
            .route_tensors(witness.layout(), checked.families().has_straddle_load()))
        .map_err(|e| e.to_string())?;
        let state =
            (preprocessing.statics().proof_state(trace, &routes)).map_err(|e| format!("{e:?}"))?;
        let backend = BinaryJoltBackend::optimized();
        let mut kernels = KernelContext::<_, _, BinaryJoltPlane, _>::with_plane(
            &backend,
            Box::new(trace.plane_view()),
            state,
        );
        let mut transcript = transcript();
        let mut vectors = VectorProver::for_statement(read_sites(checked));
        let read = memory_read::prove_with_ports(
            checked,
            &mut kernels,
            &mut transcript,
            &mut vectors,
            &slots,
            slots.memory.clone(),
            &cycles,
        )
        .map_err(|e| format!("memory.read: {e}"))?;
        let image = matches!(checked.program_shape(), ProgramShape::Committed(_))
            .then(|| {
                memory_image::prove(checked, &mut kernels, &mut transcript, &slots, &read.output)
            })
            .transpose()
            .map_err(|e| format!("memory.image: {e}"))?;
        let (value, value_output) = memory_value::prove_with_snapshots(
            checked,
            &mut kernels,
            &mut transcript,
            &slots,
            &read.output,
            image.as_ref().map(|(_, output)| output),
            &SnapshotEvaluations::default(),
        )
        .map_err(|e| format!("memory.value: {e}"))?;
        if let Some(memory) = &mut slots.memory {
            memory.words.clear();
        }
        Ok(Self {
            slots,
            cycles,
            nonces: vectors.finish().map_err(|e| e.to_string())?,
            read: read.proof,
            image: image.map(|(proof, _)| proof),
            value,
            outputs: Outputs {
                read: read.output,
                value: value_output,
                mulmod_delta,
            },
        })
    }

    pub fn tamper_memory_target(&mut self) {
        self.slots.memory.as_mut().unwrap().target += F128::one();
    }

    /// Verifies the RAM batches and returns their outputs.
    pub fn verify(&self, checked: &CheckedInputs<'_, TransparentBits>) -> Result<Outputs, String> {
        let mut transcript = transcript();
        let mut vectors = VectorVerifier::planned(self.nonces.clone(), read_sites(checked));
        let read = read_verify::verify(
            checked,
            &self.read,
            &mut transcript,
            &mut vectors,
            &self.slots,
            &self.cycles,
        )
        .map_err(|e| format!("memory.read: {e:?}"))?;
        let image = (self.image.as_ref())
            .map(|proof| image_verify::verify(checked, proof, &mut transcript, &self.slots, &read))
            .transpose()
            .map_err(|e| format!("memory.image: {e:?}"))?;
        if let Some(image) = &image {
            check_image_face(checked, image)?;
        }
        let value = value_verify::verify_with_advice(
            checked,
            &self.value.values,
            RoundEvidence::Owned(&self.value.rounds),
            &mut transcript,
            &self.slots,
            &read,
            image.as_ref(),
            &SnapshotEvaluations::default(),
            Default::default(),
            |_, _| None,
        )
        .map_err(|e| format!("memory.value: {e:?}"))?;
        Ok(Outputs {
            read,
            value,
            mulmod_delta: self.outputs.mulmod_delta,
        })
    }

    /// `r_bit`, the low six coordinates of the router's short point.
    pub fn r_bit(&self) -> &[F128] {
        &self.slots.x[..6]
    }
}

impl Outputs {
    pub fn memory_fold(&self) -> Option<F128> {
        self.read.ports.memory.as_ref().map(|memory| memory.fold)
    }

    /// The RAM batch points of `reduce.ports` at `r_bit`.
    pub fn points(&self, r_bit: &[F128]) -> PortPoints {
        PortPoints {
            a_ram: self.read.a_ram().unwrap().to_vec(),
            r_bit: r_bit.to_vec(),
            r_4: self.read.r_4().unwrap().to_vec(),
            r_5: self.value.r_5().to_vec(),
            r_3: None,
            straddle: None,
        }
    }

    /// Family `id`'s values from the RAM batches, as `verify_reduce_ports`
    /// reads them: its `RA_P` share at `r_4`, and for a writer
    /// its `WA_P` shares at `r_5` and, under protection, at `r_4`.
    pub fn bound(&self, checked: &CheckedInputs<'_, TransparentBits>, id: usize) -> Bound {
        let plan = checked.port_plan();
        let accessor = plan.accessors().position(|family| family.id == id);
        let writer = plan.writers().position(|family| family.id == id);
        let read = &self.read.claims.ram_read_checking;
        let written = &self.value.claims.ram_val_evaluation.port_wa;
        Bound {
            access: (accessor.and_then(|i| read.port_ra.get(i)).copied()).unwrap_or_default(),
            written: writer.and_then(|i| written.get(i)).copied(),
            protected: writer.and_then(|i| read.port_wa.get(i)).copied(),
            residual: self
                .mulmod_delta
                .and_then(|(family, delta)| (family == id).then_some(delta)),
        }
    }
}

/// Checks the image face claim against the key's static rows, through the
/// transparent scheme's static opening, as the production verifier does in
/// its committed opening. The opening also needs a bytecode face: this one is
/// the rows' own columns at the origin.
fn check_image_face(
    checked: &CheckedInputs<'_, TransparentBits>,
    image: &ImageOutput,
) -> Result<(), String> {
    let key = (checked.preprocessing().key()).ok_or("a committed program has a key")?;
    let geometry = key.metadata().geometry;
    let row_point = vec![F128::zero(); geometry.log_K_bytecode()];
    let column_point = [F128::zero(); LOG_SHEET_COLUMNS];
    let origin = FaceClaim {
        row_point: &row_point,
        column_point: &column_point,
        columns: &[F128::zero(); SHEET_COLUMNS],
    };
    let point = geometry
        .embed(Face::Bytecode, &origin)
        .map_err(|e| e.to_string())?;
    let columns = column_pass(&key.static_key().0, &point[1..]).map_err(|e| format!("{e:?}"))?;
    let opening = StaticOpening {
        geometry,
        bytecode: FaceClaim {
            columns: &columns,
            ..origin
        },
        image: Some(image.face_claim()),
    };
    TransparentBits::verify_static_opening(
        &(),
        key.static_state(),
        &opening,
        &TransparentStaticOpening,
        &mut transcript(),
    )
    .map_err(|e| format!("memory.image face: {e:?}"))
}

/// `key`'s initial RAM replayed over stalls with the records' words as port
/// events. A word past RAM has no event.
fn replay(
    key: &Key,
    checked: &CheckedInputs<'_, TransparentBits>,
    straddle: &[Scalar<'_>],
    mulmod: Option<&Mulmod<'_>>,
) -> Result<(BinaryJoltWitness, RamPortEvents), String> {
    let layout = checked.layout().clone();
    let (cycles, words) = (1 << checked.log_T(), 1 << checked.log_K_ram());
    let mut events = Vec::new();
    for scalar in straddle {
        let family = scalar.id;
        for (record, port) in scalar.records.iter().enumerate() {
            let delta = port.words.first();
            for lane in (0..2).filter(|lane| port.bases[0] + lane < words) {
                let access = match delta {
                    Some((_, delta)) => RamPortAccess::Write {
                        old: None,
                        delta: delta[lane],
                    },
                    None => RamPortAccess::Read { old: None },
                };
                let id = RamPortId {
                    family,
                    record,
                    port: 0,
                    lane,
                };
                let address = port.bases[0] + lane;
                events.push((
                    port.cycle,
                    RamPortWord {
                        id,
                        address,
                        access,
                    },
                ));
            }
        }
    }
    let initial_ram = key.initial_ram();
    if let Some(mulmod) = mulmod {
        mulmod.append_events(&mut events);
    }
    events.sort_by_key(|&(cycle, _)| cycle);
    {
        let mut ram =
            BinaryJoltWitness::initial_state(&layout, &initial_ram).map_err(|e| e.to_string())?;
        for cycle in events.chunk_by_mut(|a, b| a.0 == b.0) {
            for (_, word) in cycle.iter_mut() {
                let old = Some(ram[word.address]);
                word.access = match word.access.delta() {
                    Some(delta) => RamPortAccess::Write { old, delta },
                    None => RamPortAccess::Read { old },
                };
            }
            for (_, word) in cycle {
                if let Some(delta) = word.access.delta() {
                    ram[word.address] ^= delta;
                }
            }
        }
    }
    let events = RamPortEvents::new(cycles, words, events).map_err(|e| e.to_string())?;
    let code = key.preprocessing().shared_bytecode();
    let stall = CycleFacts::stall(code.bytecode(), key.final_pc()).ok_or("no halting row")?;
    let witness = BinaryJoltWitness::replay_ram_ports(
        layout,
        code.clone(),
        &vec![stall; cycles],
        initial_ram,
        events.clone(),
    )
    .map_err(|e| format!("replay: {e}"))?;
    Ok((witness, events))
}

/// Router outputs whose read claims are `witness`'s words at one random cell.
fn upstream(
    checked: &CheckedInputs<'_, TransparentBits>,
    witness: &BinaryJoltWitness,
    seed: u64,
) -> (RouterSlotsBatchOutput, RouterCyclesBatchOutput) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut random = |n| {
        (0..n)
            .map(|_| F128::from_raw(rng.gen()))
            .collect::<Vec<_>>()
    };
    let layout = checked.layout();
    let batch =
        RouterCyclesBatchSumchecks::new(layout, random(checked.log_T()), random(17)).unwrap();
    let r_3 = random(checked.log_T());
    let points = RouterCyclesBatchOutputPoints {
        variant: (batch.variant)
            .derive_opening_points(&r_3, &batch.variant.input_points().unwrap())
            .unwrap(),
        shift: (batch.shift)
            .derive_opening_points(&r_3, &batch.shift.input_points().unwrap())
            .unwrap(),
        memory: (batch.memory)
            .derive_opening_points(&r_3, &batch.memory.input_points().unwrap())
            .unwrap(),
        compare: (batch.compare)
            .derive_opening_points(&r_3, &batch.compare.input_points().unwrap())
            .unwrap(),
        branch: (batch.branch)
            .derive_opening_points(&r_3, &batch.branch.input_points().unwrap())
            .unwrap(),
    };
    let (bit, cycle) = points.memory.ram_read_value.split_at(6);
    let at = |value: fn(&CycleWords) -> u64| -> F128 {
        (0..witness.cycle_count())
            .map(|j| {
                let words = witness.cycle_words(j).unwrap();
                eq_index(&PointRef::low_to_high(cycle), j as u128)
                    * lift(value(&words), bit).unwrap()
            })
            .sum()
    };
    let zero = |_: &_| Some(F128::zero());
    let mut claims = RouterCyclesBatchOutputClaims {
        variant: OutputClaims::from_opening_values(zero).unwrap(),
        shift: OutputClaims::from_opening_values(zero).unwrap(),
        memory: OutputClaims::from_opening_values(zero).unwrap(),
        compare: OutputClaims::from_opening_values(zero).unwrap(),
        branch: OutputClaims::from_opening_values(zero).unwrap(),
    };
    claims.variant.rs1_value = at(|w| w.rs1_value);
    claims.variant.rs2_value = at(|w| w.rs2_value);
    claims.variant.rd_pre_value = at(|w| w.rd_pre_value);
    claims.memory.ram_read_value = at(|w| w.ram_read_value);
    let mut x = bit.to_vec();
    x.extend(random(11));
    let slots = RouterSlotsBatchOutput {
        x,
        claims: RouterSlotsBatchOutputClaims {
            router_short: RouterShortOutputClaims {
                variant: F128::zero(),
                shift: F128::zero(),
                memory: F128::zero(),
                compare: F128::zero(),
                branch: F128::zero(),
            },
        },
        memory: None,
    };
    let cycles = RouterCyclesBatchOutput {
        claims,
        points,
        straddle: None,
        ports: Default::default(),
        reflected: None,
        port_inc_link: None,
    };
    (slots, cycles)
}
