//! A shared `reduce.ports` fixture with RAM outputs for straddle and MULMOD
//! families, fixed link targets from the honest straddle origins, and synthetic
//! earlier claims for Keccak. The record openings share one Bits commitment.

use super::ram::{Mulmod, Ram, Scalar};
use super::scenario::Scenario;
use crate::columns::{self, close_claims, Rejection};
use crate::fixture::{guest_words, prepare_elf_padded_with_scheme, Prepared};
use crate::key::{calls, family as advice_family, port_code, segment_widths, KECCAK, MULMOD};
use crate::records::{self, After, Bound, Earlier};
use binary_jolt_arith::family::segments::Placement;
use binary_jolt_arith::straddle::Family;
use binary_jolt_arith::{BitsRow, Configuration, Layout};
use binary_jolt_prover::commitment::transparent::TransparentBits;
use binary_jolt_prover::prover::ProverPreprocessing;
use binary_jolt_prover::stages::link::ports::{prove_reduce_ports, PortFamilyWitness, PortRecord};
use binary_jolt_prover::stages::reduce::cycles::family::evaluate;
use binary_jolt_verifier::admission::Admission;
use binary_jolt_verifier::bitz::bridge::ports::PortView;
use binary_jolt_verifier::bitz::bridge::straddle::delta_claim;
use binary_jolt_verifier::grinding::{PhaseNonces, PhaseSite, VectorProver, VectorVerifier};
use binary_jolt_verifier::points::{eq, eq_index, lift, WordLift};
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::proof::StandalonePortProof;
use binary_jolt_verifier::stages::link::pointer::PointerLayout;
use binary_jolt_verifier::stages::memory::read::ports::RamPortFields;
use binary_jolt_verifier::stages::reduce::cycles::family::TensorClaim;
use binary_jolt_verifier::stages::reduce::ports::{
    draw_parameters, kind_projection, straddle_family, verify_linked_batch, FamilyBound,
    FamilyInput, PortClaims, PortGeometry, PortPoints, PushedWeight, StraddleBound,
};
use binary_jolt_verifier::stages::router::cycles::straddle::StraddleDraws;
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::transcript::{recorded_fixture, RecordedTranscript};
use jolt_field::{Zero, F128};
use jolt_transcript::FieldTranscript;
use jolt_transcript::ScriptedTranscript;
use std::collections::HashMap;
use std::sync::Arc;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

/// An advice family beside the straddle families, over `2^2` records.
#[derive(Clone, Copy, Debug)]
pub enum Advice {
    Keccak,
    Mulmod { live: usize },
}

fn transcript() -> ScriptedTranscript<RecordedTranscript, F128> {
    ScriptedTranscript::new(recorded_fixture(b"rf-zicclsm"))
}

/// The binary-multiply guest, its trace padded with stalls to `2^4` cycles
/// over a RAM of 32 words.
pub struct Key {
    prepared: Prepared,
}

pub fn key(mode: ProgramMode) -> Key {
    key_of(mode, &guest_words(Configuration::RV64I))
}

/// The key of a guest whose text is `words`, under the same padding.
pub fn key_of(mode: ProgramMode, words: &[u32]) -> Key {
    let configuration = Configuration::RV64I;
    let elf = build_elf64(words, &[], StrtabOrder::GnuLd);
    let admission = Admission::fixture::<TransparentBits>(configuration, mode);
    let prepared = prepare_elf_padded_with_scheme::<TransparentBits>(
        &elf,
        configuration,
        mode,
        &[],
        (),
        Some(4),
        &admission,
    );
    Key { prepared }
}

impl Key {
    pub fn checked(&self) -> CheckedInputs<'_, TransparentBits> {
        let Prepared {
            preprocessing,
            statement,
            witness,
        } = &self.prepared;
        let log_K_ram = witness.layout().log_K_ram() as u8;
        CheckedInputs::of_header(
            preprocessing,
            statement,
            witness.trace_exponent().unwrap(),
            log_K_ram,
            &[],
            witness.final_pc(),
        )
        .unwrap()
    }

    pub fn preprocessing(&self) -> &ProverPreprocessing<TransparentBits> {
        &self.prepared.preprocessing
    }

    pub fn initial_ram(&self) -> Vec<(u64, u64)> {
        self.prepared.preprocessing.initial_ram(&self.checked())
    }

    pub fn final_pc(&self) -> u64 {
        self.prepared.witness.final_pc()
    }
}

#[derive(Clone, Copy, Debug)]
enum Occupant {
    Advice(After),
    Mulmod,
    Straddle(Family),
}

/// One occupied family in key order.
pub struct Case {
    occupant: Occupant,
    pub records: Vec<PortRecord>,
    pub earlier: Earlier,
    pub bound: Bound,
    straddle: Option<StraddleBound>,
}

pub struct Fixture<'k> {
    key: &'k Key,
    pub checked: CheckedInputs<'k, TransparentBits>,
    placement: Placement,
    pub log_T: usize,
    pub ram: Ram,
    delta: Option<TensorClaim>,
    /// The prover's RAM batch points.
    pub points: PortPoints,
    pub cases: Vec<Case>,
    pub protected: bool,
}

/// A prover's messages, the records it committed and, per family, the
/// earlier batches' claims it made about them.
pub struct Proven {
    ports: Option<StandalonePortProof>,
    nonces: PhaseNonces,
    /// The prover's tensor claims, Keccak, Xbigint then straddle families.
    columns: Vec<TensorClaim>,
    pub(super) records: Vec<Vec<PortRecord>>,
}

impl Case {
    fn pushed(&self) -> Box<dyn PushedWeight> {
        let points = self.earlier.pushed.clone();
        Box::new(move |port: usize, _: PortView, x: &[F128]| {
            eq(&points[port], x).map_err(Into::into)
        })
    }

    fn family_bound<'a>(&'a self, bound: &Bound, pushed: &'a dyn PushedWeight) -> FamilyBound<'a> {
        FamilyBound {
            link: self.straddle,
            access: Some(bound.access),
            written: bound.written,
            protected: bound.protected,
            residual: bound.residual,
            virtual_view: Some(self.earlier.view(pushed)),
        }
    }
}

impl<'k> Fixture<'k> {
    /// `key`'s statement with `advice` and the scenario's straddle families
    /// occupied, or the RAM batches' rejection of the scenario's execution.
    pub fn new(
        key: &'k Key,
        advice: &[Advice],
        scenario: &Scenario,
        protected: bool,
    ) -> Result<Self, String> {
        let checked = key.checked();
        let exponents = (checked.log_T(), checked.log_K_ram());
        let (log_T, log_K_ram) = exponents;
        let mut families = Vec::new();
        let mut occupants = Vec::new();

        let words: Vec<_> = (advice.iter())
            .flat_map(|advice| match advice {
                Advice::Keccak => KECCAK[..2].to_vec(),
                Advice::Mulmod { .. } => vec![MULMOD],
            })
            .collect();
        let mut checked = checked;
        if !words.is_empty() {
            let groups = calls(&words);
            let plan: Vec<_> = groups.iter().map(|(id, _)| (*id, 3)).collect();
            checked = checked.with_port_plan(&port_code(&words), &plan).unwrap();
            for (advice, (id, calls)) in advice.iter().zip(groups) {
                let (live, occupant, records) = match *advice {
                    Advice::Keccak => {
                        let (records, after) = records::keccak();
                        (0, Occupant::Advice(after), records)
                    }
                    Advice::Mulmod { live } => {
                        let (mut records, _) = records::mulmod(live);
                        for (record, cycle) in records.iter_mut().zip([10, 11, 15]) {
                            record.cycle = cycle;
                            record.bases[2] = 28;
                        }
                        (live, Occupant::Mulmod, records)
                    }
                };
                families.push((id, advice_family(&calls, 2, live, exponents)));
                occupants.push((occupant, records));
            }
        }

        let occupied: Vec<_> = (Family::ALL
            .into_iter()
            .zip(&scenario.records)
            .zip(scenario.bits))
        .filter_map(|((family, records), bits)| {
            records.as_ref().map(|records| (family, bits, records))
        })
        .collect();
        let plan: Vec<_> = occupied
            .iter()
            .map(|&(family, bits, _)| (family, bits))
            .collect();
        checked = checked.with_straddle_plan(&plan).unwrap();
        let affine = |bits: usize| PointerLayout::affine(bits, bits.div_ceil(4)).unwrap();
        let ram_layout = Layout::new(1, log_K_ram, 0x7fff_8000).unwrap();
        let mut bits = [None, None];
        for &(family, records, _) in &occupied {
            let (tiles, list) = scenario.placed(family);
            let geometry = straddle_family(
                family,
                records,
                affine(log_T),
                affine(log_K_ram),
                &ram_layout,
                tiles,
            )
            .unwrap();
            bits[Family::ALL
                .iter()
                .position(|&other| other == family)
                .unwrap()] = Some(records);
            families.push((256 * usize::from(family.kind()), geometry));
            occupants.push((Occupant::Straddle(family), list));
        }
        let widths: Vec<Vec<u32>> = (families.iter())
            .map(|(_, family)| {
                (segment_widths(family).into_iter())
                    .map(|w| w + family.records as u32)
                    .collect()
            })
            .collect();
        let layout = key.prepared.witness.layout();
        let placement = Placement::new(layout, log_T, &widths.concat()).unwrap();
        let mut rects = placement.rects().iter().copied();
        let geometries = (families.into_iter().zip(&widths))
            .map(|((id, family), widths)| PortGeometry {
                id,
                rects: rects.by_ref().take(widths.len()).collect(),
                family,
            })
            .collect();
        let checked = checked.with_port_families(geometries, protected).unwrap();
        let geometries = checked.port_families().families();
        let earlier: Vec<_> = geometries
            .iter()
            .enumerate()
            .map(|(index, geometry)| {
                let seed = 0x6a09_e667 + index as u128;
                Earlier::new(&geometry.family, records::points(exponents, seed), seed)
            })
            .collect();
        let mulmod = geometries.iter().zip(&occupants).zip(&earlier).find_map(
            |((geometry, (occupant, records)), earlier)| {
                matches!(occupant, Occupant::Mulmod).then_some(Mulmod {
                    geometry,
                    records,
                    pushed: &earlier.pushed,
                })
            },
        );
        let straddle: Vec<_> = geometries
            .iter()
            .zip(&occupants)
            .zip(&earlier)
            .filter_map(|((geometry, (occupant, records)), earlier)| {
                let Occupant::Straddle(kind) = occupant else {
                    return None;
                };
                Some(Scalar {
                    id: geometry.id,
                    records,
                    origins: &scenario.origins[*kind as usize],
                    pushed: &earlier.pushed[0],
                })
            })
            .collect();
        let ram = Ram::prove(key, &checked, &straddle, mulmod)?;
        let ranks: HashMap<_, _> = straddle
            .iter()
            .flat_map(|scalar| {
                scalar
                    .records
                    .iter()
                    .enumerate()
                    .map(move |(g, row)| ((scalar.id, row.cycle), g))
            })
            .collect();
        let rank =
            |family: Family, cycle: usize| ranks.get(&(family.ram_port_id(), cycle)).copied();
        let mut points = ram.outputs.points(ram.r_bit());
        let mut transcript = transcript();
        let delta = geometries
            .iter()
            .find(|geometry| geometry.id == Family::StraddleStore.ram_port_id())
            .map(|geometry| {
                let u = transcript
                    .challenge_vector(geometry.family.records)
                    .unwrap();
                let theta = transcript.challenge_vector(7).unwrap();
                let (bit, lane) = theta.split_at(6);
                let mut value = F128::zero();
                for (slot, origin) in scenario.origins[1].iter().enumerate() {
                    let g = rank(Family::StraddleStore, origin.cycle).unwrap_or(slot);
                    for (l, word) in origin.expected_delta().into_iter().enumerate() {
                        value += eq_index(&u, g).unwrap()
                            * eq_index(lane, l).unwrap()
                            * lift(word, bit).unwrap();
                    }
                }
                delta_claim(geometry, &u, &theta, value).unwrap()
            });
        let draws = StraddleDraws::draw(bits, &mut transcript).unwrap();
        let r_3 = transcript.challenge_vector(log_T).unwrap();
        let lift = WordLift::new(&points.r_bit).unwrap();
        let anchors = std::array::from_fn::<_, 2, _>(|index| {
            let link = draws.links[index].as_ref()?;
            let [kind, address] = link.alpha;
            let mut bound = StraddleBound {
                weights: F128::zero(),
                count: F128::zero(),
                link: F128::zero(),
            };
            for (slot, origin) in scenario.origins[index].iter().enumerate() {
                let g = rank(Family::ALL[index], origin.cycle).unwrap_or(slot);
                let weight = eq_index(&link.u, g).unwrap();
                bound.count += eq_index(&r_3, origin.cycle).unwrap();
                bound.weights += weight * eq_index(&r_3, origin.cycle).unwrap();
                bound.link += weight
                    * (kind * kind_projection(origin.kind)
                        + address * lift.evaluate(origin.address));
            }
            Some(bound)
        });
        points.straddle = Some(draws.points(r_3));
        let cases = geometries
            .iter()
            .zip(occupants)
            .zip(earlier)
            .map(|((geometry, (occupant, records)), mut earlier)| {
                let (id, family) = (geometry.id, &geometry.family);
                earlier.points = points.clone();
                let bound = match occupant {
                    Occupant::Advice(after) => earlier.bind(family, &records, after, protected),
                    Occupant::Mulmod | Occupant::Straddle(_) => {
                        earlier.virtual_fold = ram.outputs.memory_fold().unwrap();
                        ram.outputs.bound(&checked, id)
                    }
                };
                let straddle = match occupant {
                    Occupant::Straddle(family) => Family::ALL
                        .iter()
                        .position(|&other| other == family)
                        .and_then(|index| anchors[index]),
                    _ => None,
                };
                Case {
                    occupant,
                    records,
                    earlier,
                    bound,
                    straddle,
                }
            })
            .collect();
        Ok(Self {
            key,
            checked,
            placement,
            log_T,
            ram,
            delta,
            points,
            cases,
            protected,
        })
    }

    /// The honest records of each family in key order.
    pub fn records(&self) -> Vec<Vec<PortRecord>> {
        self.cases.iter().map(|case| case.records.clone()).collect()
    }

    fn fields(&self) -> RamPortFields {
        self.checked.port_plan().fields(self.protected)
    }

    /// The honest prover on `records`, committed in place of the execution's,
    /// claiming the earlier batches' values those records give. It fails when
    /// a `reduce.ports` relation is false: its kernel checks each round sum
    /// against the target `member_targets` sets, the target the verifier
    /// checks, and has no unchecked mode to emit a false message.
    pub fn prove(&self, records: Vec<Vec<PortRecord>>) -> Result<Proven, String> {
        let mut transcript = transcript();
        let tables: Vec<_> = self
            .cases
            .iter()
            .map(|case| case.earlier.pushed_tables())
            .collect();
        let pushed: Vec<_> = (tables.iter())
            .map(|tables| move |port: usize, _: PortView, row: usize| tables[port][row])
            .collect();
        let weights: Vec<_> = self.cases.iter().map(Case::pushed).collect();
        let ports = self.checked.port_families();
        let witnesses: Vec<_> = (self.cases.iter().zip(&records).zip(&pushed).zip(&weights))
            .map(|(((case, records), pushed), weights)| PortFamilyWitness {
                records: Arc::from(records.clone()),
                bound: case.family_bound(&case.bound, weights.as_ref()),
                pushed,
            })
            .collect();
        let sites = self
            .checked
            .phase_plan()
            .unwrap()
            .into_iter()
            .filter(|phase| phase.site() == PhaseSite::Ports);
        let mut vectors = VectorProver::for_statement(sites.into_iter().collect());
        let ports = prove_reduce_ports(
            ports,
            &witnesses,
            &self.points,
            self.fields(),
            &mut transcript,
            &mut vectors,
        )
        .map_err(|e| format!("reduce.ports relation: {e}"))?;
        let (ports, mut columns) = ports.map_or((None, Vec::new()), |(proof, claims)| {
            (
                Some(proof),
                [claims.keccak, claims.bigint, claims.straddle].concat(),
            )
        });
        columns.extend(self.delta.clone());
        Ok(Proven {
            ports,
            nonces: vectors.finish().map_err(|e| e.to_string())?,
            columns,
            records,
        })
    }

    pub fn verify(&self, proven: &Proven) -> Result<(), String> {
        self.verify_with(proven, |_, _| {})
    }

    /// Verifies the RAM batches, then the rest with each family's bound
    /// values changed by `tamper`.
    pub fn verify_with(
        &self,
        proven: &Proven,
        tamper: impl Fn(usize, &mut Bound),
    ) -> Result<(), String> {
        let outputs = self.ram.verify(&self.checked)?;
        let mut transcript = transcript();
        let mut points = outputs.points(self.ram.r_bit());
        points.straddle.clone_from(&self.points.straddle);
        let ports = self.checked.port_families();
        let Some(proof) = &proven.ports else {
            return if ports.is_empty() {
                Ok(())
            } else {
                Err("no port batch".to_owned())
            };
        };
        let mut vectors = VectorVerifier::planned(
            proven.nonces.clone(),
            self.checked
                .phase_plan()
                .map_err(|e| e.to_string())?
                .into_iter()
                .filter(|phase| phase.site() == PhaseSite::Ports)
                .collect(),
        );
        let families = ports.families().iter().map(|geometry| &geometry.family);
        let parameters = draw_parameters(families, self.fields(), &mut transcript, &mut vectors)
            .map_err(|e| e.to_string())?;
        let changed: Vec<_> = (self.cases.iter().zip(ports.families()).enumerate())
            .map(|(index, (case, geometry))| {
                let mut bound = match case.occupant {
                    Occupant::Mulmod | Occupant::Straddle(_) => {
                        outputs.bound(&self.checked, geometry.id)
                    }
                    Occupant::Advice(_) => case.bound,
                };
                tamper(index, &mut bound);
                bound
            })
            .collect();
        let pushed: Vec<_> = self.cases.iter().map(Case::pushed).collect();
        let inputs: Vec<_> = (self
            .cases
            .iter()
            .zip(&parameters)
            .zip(&changed)
            .zip(&pushed))
        .map(|(((case, draws), bound), pushed)| {
            let mut bound = case.family_bound(bound, pushed.as_ref());
            if let (Occupant::Mulmod | Occupant::Straddle(_), Some(view)) =
                (case.occupant, &mut bound.virtual_view)
            {
                view.fold = outputs.memory_fold().unwrap();
            }
            FamilyInput { draws, bound }
        })
        .collect();
        let endpoints = verify_linked_batch(
            ports,
            &inputs,
            &vec![None; inputs.len()],
            &points,
            self.fields(),
            proof,
            &mut transcript,
        )
        .map_err(|e| format!("reduce.ports: {e}"))?;
        let verified =
            PortClaims::new(ports.families(), endpoints).map_err(|e| format!("{e:?}"))?;
        let mut verified = [verified.keccak, verified.bigint, verified.straddle].concat();
        verified.extend(self.delta.clone());
        let rows = self.committed(&proven.records);
        let layout = self.key.prepared.witness.layout();
        let log_committed = self.placement.log_committed_sheets();
        // The `reduce.cycles` prover checks each round sum, so it can close
        // only the values the committed rows give; a port claim off those
        // rows then fails the verifier's member.
        let closed: Vec<_> = (proven.columns.iter())
            .map(|claim| TensorClaim {
                value: evaluate(claim, &rows),
                ..claim.clone()
            })
            .collect();
        close_claims(
            (self.log_T, log_committed, layout),
            (&closed, &rows),
            &verified,
            rows.clone(),
        )
        .map(|_| ())
        .map_err(|rejection| match rejection {
            Rejection::Cycles(e) => format!("reduce.cycles on the port claims: {e:?}"),
            Rejection::Opening(e) => format!("the Bits opening: {e:?}"),
        })
    }

    /// The trace's Bits rows with each family's `records` at its placement.
    fn committed(&self, records: &[Vec<PortRecord>]) -> Vec<BitsRow> {
        let mut rows = self.key.prepared.witness.bits().to_vec();
        rows.resize(
            (self.placement.committed_sheets() as usize) << self.log_T,
            [0; 4],
        );
        for (geometry, records) in self.checked.port_families().families().iter().zip(records) {
            let family = &geometry.family;
            let empty = PortRecord {
                flavour: None,
                cycle: 0,
                bases: vec![0; family.bases.len()],
                words: Vec::new(),
            };
            for g in 0..1 << family.records {
                let record = records.get(g).unwrap_or(&empty);
                let segments = geometry.rects.iter().zip(segment_widths(family));
                for (segment, (&rect, width)) in segments.enumerate() {
                    for index in
                        (0..1usize << width).filter(|&i| columns::cell(family, record, segment, i))
                    {
                        let (column, row) = rect.cell((index | g << width) as u64);
                        rows[row as usize][column / 64] |= 1 << (column % 64);
                    }
                }
            }
        }
        rows
    }
}
