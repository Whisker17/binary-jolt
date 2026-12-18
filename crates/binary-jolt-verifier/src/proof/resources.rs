//! Front-end resource bounds derived from the proof wire grammar.

use super::ports::has_staged_ports;
use super::*;
use crate::admission::bounds::MAX_FRONTEND_MEMBERS;
use crate::admission::descriptor::envelope::REGISTERED_PREFIX_BYTES;
use crate::admission::{descriptor::RegistrationDescriptor, wire_bound::BackendWireBound};
#[cfg(all(test, feature = "test-utils"))]
use crate::bitz::bigint::BigintHeader;
use crate::bitz::bridge::gf::{SOURCES, ZBC_SOURCES};
use crate::bitz::plan::Levels;
use crate::bitz::prepared::{IntegerPreparation, PreparedInteger};
use crate::bitz::proof::{IntegerContext, IntegerProof};
use crate::format::RecordBlock;

use std::borrow::Cow;

/// Maximum bytes for the padded header and all interleaved payloads.
pub(super) fn native_wire_bound(
    header_bytes: u64,
    frontend: &FrontendWireBound,
    keccak: Option<&KeccakWire>,
    backend: &BackendWireBound,
    payload: u64,
) -> Result<u64, ProofDecodeError> {
    let shard_bytes = if let Some(wire) = keccak {
        let (fields, nonces) = wire.native_resources()?;
        u64::try_from(fields)
            .ok()
            .and_then(|count| count.checked_mul(16))
            .and_then(|bytes| bytes.checked_add(nonces))
            .ok_or(ProofDecodeError::Length)?
    } else {
        0
    };
    header_bytes
        .checked_add(frontend.bytes)
        .and_then(|value| value.checked_add(shard_bytes))
        .and_then(|value| value.checked_add(backend.framed_commitment_bytes))
        .and_then(|value| value.checked_add(backend.framed_opening_bytes))
        .and_then(|value| value.checked_add(payload))
        .ok_or(ProofDecodeError::Length)
}

impl KeccakWire {
    pub(super) fn native_resources(&self) -> Result<(usize, u64), ProofDecodeError> {
        use crate::admission::wire_bound::FrontEndNonceInventory;

        let mut elements = self
            .native_elements()
            .checked_add(self.prefix_elements())
            .ok_or(ProofDecodeError::Length)?;
        let shared = if let Some(ticks) = &self.ticks {
            elements = elements
                .checked_add(ticks.value_count())
                .ok_or(ProofDecodeError::Length)?;
            ticks.nonce_count()?
        } else {
            0
        };
        let nonce_bytes = FrontEndNonceInventory::native_bytes(self.nonce_bits.len(), shared)
            .map_err(|_| ProofDecodeError::Length)?;
        Ok((elements, nonce_bytes))
    }
}

/// Checks the admitted header with its selected hosting and returns the wire member count.
pub fn check_frontend<S: BitsCommitmentScheme>(
    checked: &CheckedInputs<'_, S>,
    hosting: &Hosting,
) -> Result<usize, BinaryJoltVerifierError> {
    staged_frontend(
        checked.program_shape(),
        checked.families(),
        checked.role(),
        hosting,
        PortWire::of_checked(checked),
    )
    .map(|(bound, _)| bound.members)
}

/// Checks a selected cut before replay, including its planned arithmetic and ports.
pub fn check_staged_frontend(
    shape: ProgramShape,
    families: &FamilyDescriptor,
    role: Role,
) -> Result<(), BinaryJoltVerifierError> {
    let prepared = PreparedInteger::for_record_census(families)?;
    let levels = families
        .record_arithmetic(prepared.as_ref())
        .map(|shape| &shape.plan().schedule.levels);
    let hosting = Hosting::before_ports(families, prepared.as_ref().map(PreparedInteger::hosting))?;
    staged_frontend_before_statement(shape, families, role, hosting, levels).map(drop)
}

/// Bounds the registered M proof for this row and role before the witness exists.
pub fn staged_integer_wire_bound<S: BitsCommitmentScheme>(
    row: &RegistrationDescriptor,
    shape: ProgramShape,
    families: &FamilyDescriptor,
    role: Role,
    parameter_set: u8,
) -> Result<u64, BinaryJoltVerifierError> {
    let configuration = families.layout().configuration();
    if !configuration.m() || configuration.xbigint() {
        return Err(ProofDecodeError::ProofShape.into());
    }
    let statics = shape.static_geometry();
    let prepared = PreparedInteger::prepare(families, IntegerPreparation::Plan)?;
    let levels = prepared.plan().map(|plan| &plan.schedule.levels);
    let (frontend, keccak) = staged_frontend_before_statement(
        shape,
        families,
        role,
        Cow::Borrowed(prepared.hosting()),
        levels,
    )?;
    let geometry = BitsGeometry {
        log_rows: families.placement().log_rows(),
    };
    let backend = S::trace_backend_bound(geometry, statics, configuration, parameter_set)?
        .ok_or(ProofDecodeError::Scheme)?;
    let context = IntegerContext::staged(families, &prepared, shape, role);
    let payload = IntegerProof::wire_bound(&context)?;
    if families.integer_placement().is_none() || row.fields().configuration != configuration {
        return Err(ProofDecodeError::ProofShape.into());
    }
    let record_bytes = RecordBlock::All.encoded_len(families.records()?.as_ref());
    let header_bytes = REGISTERED_PREFIX_BYTES
        .checked_add(2 + record_bytes + size_of::<u64>())
        .and_then(|bytes| bytes.checked_next_multiple_of(8))
        .ok_or(ProofDecodeError::Length)?;
    let header_bytes = u64::try_from(header_bytes).map_err(|_| ProofDecodeError::Length)?;
    Ok(native_wire_bound(
        header_bytes,
        &frontend,
        keccak.as_ref(),
        &backend,
        payload,
    )?)
}

fn staged_frontend_before_statement(
    shape: ProgramShape,
    families: &FamilyDescriptor,
    role: Role,
    hosting: Cow<'_, Hosting>,
    levels: Option<&Levels>,
) -> Result<(FrontendWireBound, Option<KeccakWire>), BinaryJoltVerifierError> {
    if !has_staged_ports(families) {
        return staged_frontend(shape, families, role, &hosting, PortWire::default());
    }
    let (plan, links, ports) = families.staged_ports()?;
    let schedule = ports.schedule();
    let hosting = hosting.into_owned().with_port_schedule(schedule);
    staged_frontend(
        shape,
        families,
        role,
        &hosting,
        PortWire::of_plan(&plan, &links, &ports).with_levels(levels),
    )
}

/// The frontend bound of a `role` proof over `families` and its Keccak
/// wire, after the Keccak native resources are checked against the
/// frontend caps.
pub(super) fn staged_frontend(
    shape: ProgramShape,
    families: &FamilyDescriptor,
    role: Role,
    hosting: &Hosting,
    ports: PortWire<'_>,
) -> Result<(FrontendWireBound, Option<KeccakWire>), BinaryJoltVerifierError> {
    let layout = families.layout();
    let log_T = families.log_T();
    let links = LinkPresence::of_families(families);
    let schedule = geometry_for_role(log_T, layout, shape.log_image_words(), role, links.gf)?;
    let plan = PhaseTable::from_statement_schedule(
        log_T,
        layout,
        shape.log_image_words().is_some(),
        role,
        hosting,
        &schedule,
    )?;
    let binary = BinaryWire::of_descriptor(families)?;
    let keccak = KeccakWire::with_levels(families, ports.levels)?;
    let plan = plan.with_shared_ticks(KeccakWire::has_shared_ticks(keccak.as_ref()));
    let frontend = frontend_wire_bound(
        &schedule,
        shape,
        layout,
        role,
        families,
        hosting,
        binary.as_ref(),
        keccak.as_ref(),
        &plan,
        ports,
    )?;
    if let Some(keccak) = &keccak {
        let (elements, nonces) = keccak.native_resources()?;
        let total = frontend
            .elements
            .checked_add(elements)
            .ok_or(ProofDecodeError::Length)?;
        let _element_bytes =
            FrontendWireBound::element_bytes(total).map_err(ProofDecodeError::from)?;
        let _frontend = frontend
            .with_native_nonce_bytes(nonces)
            .map_err(ProofDecodeError::from)?;
    }
    Ok((frontend, keccak))
}

#[expect(
    clippy::too_many_arguments,
    reason = "the frontend inventory covers all selected stages and their schedules"
)]
pub(super) fn frontend_wire_bound(
    schedule: &Schedule,
    shape: ProgramShape,
    layout: &Layout,
    role: Role,
    families: &FamilyDescriptor,
    hosting: &Hosting,
    binary_wire: Option<&BinaryWire>,
    keccak_wire: Option<&KeccakWire>,
    plan: &PhaseTable,
    ports: PortWire<'_>,
) -> Result<FrontendWireBound, ProofDecodeError> {
    let links = LinkPresence::of_families(families);
    let committed = matches!(shape, ProgramShape::Committed(_));
    let image_values = 1 + StaticColumns::ELEMENTS;
    let value_widths = [
        LaneValues::ELEMENTS + 4 * hosting.binary_records.len(),
        RouterFoldValues::ELEMENTS,
        RouterCycleValues::elements(layout.configuration(), links)
            .checked_add(ports.links.wire_elements(links)?)
            .ok_or(ProofDecodeError::Length)?,
        ReadCheckingValues::ELEMENTS - usize::from(role.has_output())
            + usize::from(links.gf) * 4
            + ports.ram.read(),
    ]
    .into_iter()
    .chain(schedule.memory_image.as_ref().map(|_| image_values))
    .chain([
        ValEvaluationValues::ELEMENTS + usize::from(links.gf) * 2 + ports.ram.value(),
        BytecodeAddressValues::elements(committed),
        layout.columns(),
    ]);
    // Binary products and straddles share the native prefix exit with M, Xbigint and Keccak.
    // Only a RAM gather needs the memory exit. Each straddle family also sends
    // its value terms and one pushed trace weight.
    let [load, store] = links.straddle;
    let scalar = load || store;
    let native = (links.binary || scalar)
        && !links.mul
        && !families.has_bigint_records()
        && !links.has_flags();
    let memory = scalar && !links.has_ports() && !links.has_flags();
    let fields =
        4 * usize::from(load) + 5 * usize::from(store) + usize::from(native) + usize::from(memory);
    let mut elements = ports
        .elements()?
        .checked_add(fields)
        .ok_or(ProofDecodeError::Length)?;
    let mut members = 0usize;
    let mut member_round_slots = 0usize;
    for ((batch, native), values) in schedule.hosts().zip(value_widths) {
        members = members
            .checked_add(native.members.len())
            .ok_or(ProofDecodeError::Length)?;
        if native.max_num_vars > 64 {
            return Err(ProofDecodeError::Dimensions);
        }
        member_round_slots = member_round_slots
            .checked_add(
                native
                    .max_num_vars
                    .checked_mul(native.members.len())
                    .ok_or(ProofDecodeError::Length)?,
            )
            .ok_or(ProofDecodeError::Length)?;
        for degrees in hosting.members(batch) {
            members = members.checked_add(1).ok_or(ProofDecodeError::Length)?;
            if degrees.len() > 64 {
                return Err(ProofDecodeError::Dimensions);
            }
            member_round_slots = member_round_slots
                .checked_add(degrees.len())
                .ok_or(ProofDecodeError::Length)?;
        }
        if members > MAX_FRONTEND_MEMBERS {
            return Err(ProofDecodeError::Dimensions);
        }
        let rounds = hosting
            .widths(batch, native)?
            .iter()
            .try_fold(0usize, |sum, &width| {
                sum.checked_add(width).ok_or(ProofDecodeError::Length)
            })?;
        elements = elements
            .checked_add(rounds)
            .and_then(|sum| sum.checked_add(values))
            .ok_or(ProofDecodeError::Length)?;
    }
    if let Some(wire) = binary_wire {
        // Each table opens the source weights, Inc and coverage. Only Xgf128
        // sends the three reflected reads.
        let gathers = wire.shapes.iter().map(|shape| {
            2 + if shape.is_gf() {
                SOURCES.len() + 3
            } else {
                ZBC_SOURCES.len()
            }
        });
        elements = elements
            .checked_add(wire.elements())
            .and_then(|n| n.checked_add(gathers.sum()))
            .ok_or(ProofDecodeError::Length)?;
    }
    if let Some(wire) = keccak_wire {
        elements = elements
            .checked_add(wire.record_elements())
            .ok_or(ProofDecodeError::Length)?;
    }
    elements = elements
        .checked_add(column_elements(hosting))
        .ok_or(ProofDecodeError::Length)?;
    elements = elements
        .checked_add(256 * (usize::from(role.has_input()) + usize::from(role.has_output())))
        .ok_or(ProofDecodeError::Length)?;
    Ok(FrontendWireBound::new(
        elements,
        members,
        member_round_slots + LOG_SHEET_COLUMNS + 32,
        plan,
    )?)
}

#[cfg(all(test, feature = "test-utils"))]
#[expect(
    clippy::unwrap_used,
    reason = "tests use registered geometry without witness allocation"
)]
mod tests {
    use super::*;
    use crate::commitment::BitsWire;
    use crate::{key::FamilyEntry, whir::params::TraceOpening};
    use jolt_field::Zero;

    use crate::admission::bounds::{ResourceError, MAX_FRONTEND_NONCE_BYTES};
    use crate::admission::descriptor::DomainError;
    use crate::whir::field::OpeningElement;
    use crate::whir::params::{ParameterSet, TraceContext};
    use crate::whir::wire::WhirCommitment;
    use crate::whir::WhirBits;
    use binary_jolt_arith::Addon;

    // keep: (e) the aggregate frontend cap includes all native Keccak events
    #[test]
    fn staged_frontend_rejects_aggregate_keccak_nonce_bytes() {
        let configuration = Configuration::RV64I.with(Addon::Xkeccak);
        let layout = Layout::new_with_configuration(19, 26, 0, configuration).unwrap();
        let families =
            FamilyDescriptor::new(&layout, 25, &FamilyEntry::of(configuration), &[0, 22]).unwrap();
        let hosting = Hosting::of_descriptor(&families).unwrap();
        let (frontend, keccak) = staged_frontend_before_statement(
            ProgramShape::Public { log_K_bytecode: 19 },
            &families,
            Role::Single,
            Cow::Owned(hosting),
            None,
        )
        .unwrap();
        let (elements, native_nonces) = keccak.unwrap().native_resources().unwrap();
        assert_eq!(elements, 1_056 + 24 * 21);
        assert!(native_nonces > 0);
        let frontend = frontend.with_native_nonce_bytes(native_nonces).unwrap();
        assert!(frontend.nonce_bytes > 4_096);
        let remaining = MAX_FRONTEND_NONCE_BYTES - frontend.nonce_bytes;
        assert!(frontend.with_native_nonce_bytes(remaining).is_ok());
        assert_eq!(
            frontend.with_native_nonce_bytes(remaining + 1),
            Err(ResourceError::Cap("frontend nonces"))
        );
    }

    // keep: (c) all physical phases and the maximum shared schedule fit the same admission cap.
    #[test]
    fn maximum_frontend_nonce_inventory() {
        // Each binary gather requires a nonce even for a singleton before both straddles.
        for (gf, cl) in [(1, 1), (1, 2), (2, 1), (2, 2), (1, 3), (3, 3)] {
            check_nonce_inventory(gf, cl);
        }
    }

    fn check_nonce_inventory(gf: u8, cl: u8) {
        use crate::admission::descriptor::{exponent_mask, rows};
        use crate::admission::wire_bound::FrontEndNonceInventory;
        use crate::admission::{Admission, DescriptorPolicy};
        use crate::bitz::plan::{BitzVersion, BIGINT_CLASSES};
        use crate::key::{ProgramKey, ProgramMetadata, StaticProfile};
        use crate::preprocessing::VerifierPreprocessing;
        use crate::whir::params::Schedule as WhirSchedule;
        use binary_jolt_arith::integer::MOpcode;
        use common::constants::RAM_START_ADDRESS;

        let config = Configuration::ALL_ON.with(Addon::Xbigint);
        let mut fields = rows::fixture(config, 2).unwrap().fields().clone();
        fields.sizes.trace_bits |= 1 << 31;
        fields.sizes.ram_bits |= 1 << 32;
        fields.sizes.committed_row_bits |= 1 << 32;
        fields.sizes.image_bits |= 1 << 26;
        for domain in &mut fields.record_domains {
            domain.present_log_rows = exponent_mask(0, 28);
            domain.key_log_rows_max = 28;
            domain.max_real_records = 1 << 28;
        }
        let row = RegistrationDescriptor::new(fields).unwrap();
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        let geometry = StaticGeometry::configured(config, 1, 26).unwrap();
        let metadata = ProgramMetadata {
            profile: StaticProfile::new(config),
            pc_base: RAM_START_ADDRESS,
            entry_pc: RAM_START_ADDRESS,
            geometry,
            extent: 1,
            lowest_address: RAM_START_ADDRESS - (1 << 20),
            image_start: 1 << 17,
            families: FamilyEntry::of(config),
            pad_index: None,
        };
        let key = ProgramKey::<WhirBits>::new_descriptor(
            &(),
            row.digest(),
            [0; 32],
            metadata,
            WhirCommitment {
                parameters: ParameterSet::UNPREFIXED,
                root: [0; 32],
                samples: vec![
                    F128::zero();
                    WhirSchedule::static_table(geometry)
                        .unwrap()
                        .commit_samples()
                ],
            },
            &admission,
        )
        .unwrap();
        let prep = VerifierPreprocessing::committed(key, (), &admission);
        let layout = Layout::new_with_configuration(1, 32, 0, config).unwrap();
        let mut counts = BigintHeader {
            counts: [0; BIGINT_CLASSES],
            integer_counts: MOpcode::ALL.map(|op| if op == MOpcode::DIVW { 1 << 27 } else { 0 }),
        };
        *counts.counts.first_mut().unwrap() = 4;
        let families = FamilyDescriptor::new(
            &layout,
            31,
            &FamilyEntry::of(config),
            &[gf, 29, 10, 0, cl, 0, 1, 1],
        )
        .unwrap()
        .with_bigint_counts(&prep, &counts, Some(Role::Single))
        .unwrap();
        let shape = ProgramShape::Committed(geometry);
        let prepared = PreparedInteger::for_record_census(&families)
            .unwrap()
            .unwrap();
        let chosen = &prepared.plan().unwrap().schedule.levels;
        // The wire inventory covers every supported P5 frontier chain at this
        // logical size, even if the planner prefers a cheaper chain for this row.
        let longest = Levels::checked(
            35,
            &[11, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9],
            &BitzVersion::XBIGINT,
        )
        .unwrap();
        assert_eq!(chosen.first().unwrap().n(), longest.first().unwrap().n());
        let mut peak = 0;
        for levels in [chosen, &longest] {
            for role in [Role::Single, Role::First, Role::Middle, Role::Last] {
                let (front, keccak) = staged_frontend_before_statement(
                    shape,
                    &families,
                    role,
                    Cow::Borrowed(prepared.hosting()),
                    Some(levels),
                )
                .unwrap();
                let (_, native) = keccak.unwrap().native_resources().unwrap();
                if role == Role::Single {
                    assert_eq!(
                        front.nonce_bytes,
                        (FrontEndNonceInventory::PEAK_PLAN_SITES * 8) as u64
                    );
                }
                peak = peak.max(front.with_native_nonce_bytes(native).unwrap().nonce_bytes);
            }
        }
        assert_eq!(peak, MAX_FRONTEND_NONCE_BYTES);
    }

    // keep: (e) rejects unregistered commitment parameters before the body
    #[test]
    fn integer_commitment_parameter_guard_rejects_before_body_decoding() {
        let geometry = BitsGeometry { log_rows: 25 };
        let parameters = ParameterSet::new(2).unwrap();
        // A committed-mode commitment carries the commit samples of its level 0.
        let configuration = Configuration::RV64I.with(Addon::M).with(Addon::Xkeccak);
        let statics = StaticGeometry::configured(configuration, 19, 2).unwrap();
        let opening = TraceOpening::new(Some(statics));
        let schedule = TraceContext::for_opening(geometry, parameters, opening)
            .unwrap()
            .into_schedule();
        let commitment = WhirCommitment {
            parameters,
            root: [0; 32],
            samples: vec![OpeningElement::zero(); schedule.commit_samples()],
        };
        let mut commitment_bytes = Vec::new();
        commitment.write(&mut commitment_bytes);
        assert_eq!(
            WhirCommitment::first_pass(&commitment_bytes, geometry, opening)
                .unwrap()
                .id(),
            2
        );
        let error =
            WhirCommitment::check_admitted_parameter_set(&commitment_bytes, geometry, opening, 1)
                .unwrap_err();
        assert_eq!(
            error,
            ProofDecodeError::Descriptor(DomainError::Context("parameter set"))
        );
    }
}
