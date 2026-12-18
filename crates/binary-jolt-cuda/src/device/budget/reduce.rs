use binary_jolt_arith::keccak::{KeccakNative, KeccakPartition};
use binary_jolt_arith::straddle::Family as StraddleFamily;
use binary_jolt_arith::{Layout, MemoryFamily};
use binary_jolt_keccak::{Claims as KeccakClaims, Opening as KeccakOpening};
use binary_jolt_prover::stages::hosted::device::HostedDeviceSpec;
use binary_jolt_prover::stages::hosted::HostedProver;
use binary_jolt_prover::stages::reduce::cycles::family::FamilyProver;
use binary_jolt_verifier::admission::descriptor::Certificate;
use binary_jolt_verifier::bitz::bigint::reads::advice_claims as bigint_advice_claims;
use binary_jolt_verifier::bitz::bridge::bigint_record::BigintRecordReduction;
use binary_jolt_verifier::bitz::bridge::certificate::PointerCertificate;
use binary_jolt_verifier::bitz::bridge::straddle::delta_claim;
use binary_jolt_verifier::bitz::bridge::weights::Omega;
use binary_jolt_verifier::bitz::front::advice_claims as front_advice_claims;
use binary_jolt_verifier::bitz::prepared::PreparedInteger;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::{PhaseTable, VectorProver};
use binary_jolt_verifier::stages::hosted::HostedEndpoint;
use binary_jolt_verifier::stages::link::binary::gf::{packed_claim, RecordReduction};
use binary_jolt_verifier::stages::link::binary::shapes as binary_shapes;
use binary_jolt_verifier::stages::link::keccak::{BoundaryTargets, Routing, SplitTargets};
use binary_jolt_verifier::stages::link::keccak_port::link::{
    KeccakPortLinkDraw, LinkOutput, LINK_MEMBER_COUNT,
};
use binary_jolt_verifier::stages::link::pointer::{MirrorCoefficients, PointerLayout};
use binary_jolt_verifier::stages::reduce::cycles::family::{FamilyClaims, FamilyMember};
use binary_jolt_verifier::stages::reduce::ports::{
    PortClaims, PortEndpoint, PortGeometry, PortPoints, PortReads, StraddlePoints,
};
use binary_jolt_verifier::stages::router::cycles::straddle::LinkDraws;
use binary_jolt_verifier::statement::FamilyDescriptor;
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
use jolt_field::{One, Zero, F128};

use super::{Refusal, Rv64iPlanError, Shape, REDUCE_CYCLES};
use crate::backend::ReduceLayouts;
use crate::continuation_plan::bridge::arithmetic_endpoints_with;
use crate::device::schedule::reduce_family::{FamilyCapacity, FamilyProgram};
use crate::device::schedule::ScheduleError;

/// Distinct non-Boolean labels for independent record coordinates. Arithmetic
/// on labels need not preserve distinctness or nonzero support.
struct PointCursor(u128);

impl PointCursor {
    fn new(start: u128) -> Self {
        Self(start.max(2))
    }

    fn next(&mut self) -> F128 {
        let value = self.0;
        self.0 += 1;
        F128::from_raw(value)
    }

    fn point(&mut self, len: usize) -> Vec<F128> {
        (0..len).map(|_| self.next()).collect()
    }
}

fn nonzero_mirror(layout: &PointerLayout, cursor: &mut PointCursor) -> Vec<MirrorCoefficients> {
    layout
        .chunks()
        .iter()
        .map(|chunk| MirrorCoefficients {
            mirror: layout.needs_mirror(chunk).then(|| cursor.next()),
            padding: cursor.next(),
        })
        .collect()
}

fn extend_binary(
    claims: &mut FamilyClaims,
    families: &FamilyDescriptor,
    points: (&[F128], &[F128], &[F128]),
    cursor: &mut PointCursor,
    mut endpoint: impl FnMut(&mut PointCursor, usize) -> Vec<F128>,
) -> Result<(), Rv64iPlanError> {
    if families.binary().is_empty() {
        return Ok(());
    }
    let records = families.records().map_err(BinaryJoltVerifierError::from)?;
    let mut binary = Vec::new();
    for (shape, entry) in binary_shapes(families)
        .map_err(BinaryJoltVerifierError::from)?
        .into_iter()
        .zip(families.binary())
    {
        let rounds = shape.rounds();
        let mirror = cursor.point(MirrorCoefficients::draws(shape.pointer()));
        let reduction = RecordReduction::new(
            shape,
            entry.rects.clone(),
            0,
            points,
            (Omega::default(), cursor.next(), cursor.next()),
            F128::zero(),
            cursor.point(rounds),
            &mirror,
        )
        .map_err(BinaryJoltVerifierError::from)?;
        let values = vec![F128::zero(); reduction.read_count()];
        binary.extend(
            reduction
                .claims(&endpoint(cursor, rounds), &values)
                .map_err(BinaryJoltVerifierError::from)?,
        );
        // The packed word opens at the outer product point, independently of Bytecode.
        binary.push(
            packed_claim(
                reduction.shape(),
                &entry.rects,
                &endpoint(cursor, rounds),
                F128::zero(),
                &records,
            )
            .map_err(BinaryJoltVerifierError::from)?,
        );
    }
    claims.extend_binary(families, binary)?;
    Ok(())
}

/// Lowers the descriptor's symbolic `FamilyProgram` through the verifier claim
/// builders (`PointerCertificate`, `front::advice_claims`, `bigint::reads::advice_claims`,
/// `binary::shapes`, `KeccakPortShape::finish_link`, `keccak::Routing::finish`,
/// `PortClaims::new`, and `FamilyClaims::ordered`) and the same `FamilyProver` +
/// `FamilyProgram::from_recipes` pipeline that runs at proof time.
pub(crate) fn placed_reduce_program(
    families: &FamilyDescriptor,
) -> Result<FamilyProgram, Rv64iPlanError> {
    let log_t = families.log_T();
    let layout = families.layout();
    let mut cursor = PointCursor::new(2);
    let mut transcript = BinaryJoltTranscript::new_with_seed(&[0; 32].into(), &0_u64, [0; 32]);

    let integer_prepared =
        PreparedInteger::for_record_census(families).map_err(|_| Rv64iPlanError::Geometry)?;
    let arithmetic = families.record_arithmetic(integer_prepared.as_ref());
    let arithmetic_shape = arithmetic.or_else(|| {
        integer_prepared
            .as_ref()
            .and_then(PreparedInteger::arithmetic)
    });
    let normalized = arithmetic_shape
        .map(|shape| {
            arithmetic_endpoints_with(shape, &mut transcript, |len| cursor.point(len))
                .map(|(leaves, _)| leaves)
                .map_err(|error| Rv64iPlanError::Bridge(error.to_string()))
        })
        .transpose()?;

    let r_bit = cursor.point(6);
    let r_3 = cursor.point(log_t);
    let r_4 = cursor.point(log_t);
    let r_5 = cursor.point(log_t);
    let a_ram = cursor.point(layout.log_K_ram());
    let (_, port_links, ports) = families.staged_ports()?;

    let mut claims = FamilyClaims::default();

    if let Some(placement) = families
        .integer_placement()
        .filter(|p| p.pointer().is_some() && p.log_records().is_some())
    {
        let log_records = placement.log_records().ok_or(Rv64iPlanError::Geometry)? as usize;
        let draws = PointerCertificate::planned_read_count(placement)
            .checked_sub(1)
            .ok_or(Rv64iPlanError::Geometry)?;
        let cert = PointerCertificate::new(
            placement,
            &r_3,
            cursor.point(log_records),
            &cursor.point(draws),
        )
        .map_err(BinaryJoltVerifierError::from)?;
        let integer_claims = cert
            .claims(
                &cursor.point(log_records),
                &vec![F128::zero(); cert.read_count()],
            )
            .map_err(BinaryJoltVerifierError::from)?;
        claims.extend_integer(placement, integer_claims)?;
        if let Some(normalized) = normalized.as_ref() {
            let advice = front_advice_claims(placement, normalized)
                .map_err(|error| Rv64iPlanError::Bridge(error.to_string()))?;
            claims.extend_integer_advice(advice)?;
        }
    }

    extend_binary(
        &mut claims,
        families,
        (&r_bit, &r_3, &r_5),
        &mut cursor,
        PointCursor::point,
    )?;

    let keccak_claims = if !families.keccak_ports().is_empty() {
        let keccak_port_geoms: Vec<&PortGeometry> = ports
            .families()
            .iter()
            .filter(|g| g.kind() == Ok(MemoryFamily::Keccak))
            .collect();
        if keccak_port_geoms.len() != families.keccak_ports().len() {
            return Err(Rv64iPlanError::Geometry);
        }
        let mut early_claims = Vec::new();
        let mut tables = Vec::with_capacity(families.keccak_ports().len());
        let mut logs = [None; 2];
        // The cycle point only sets weights. Consecutive labels can cancel
        // an affine digit against digit zero and hide an entire block.
        let cycle = vec![F128::from_raw(2); log_t];
        for (table, port_geom) in families.keccak_ports().iter().zip(&keccak_port_geoms) {
            let shape = &table.shape;
            let link_geom = shape
                .link_geometry(port_geom)
                .map_err(|_| Rv64iPlanError::Geometry)?;
            let draw = KeccakPortLinkDraw {
                rho: [cursor.next(), cursor.next()],
                prefix: cursor.next(),
                certificate: nonzero_mirror(shape.cycle_layout(), &mut cursor),
            };
            let g_star = cursor.point(shape.record_bits());
            let endpoints = vec![
                HostedEndpoint {
                    point: g_star,
                    coefficient: F128::one(),
                    scale: F128::one(),
                    residual: None,
                };
                LINK_MEMBER_COUNT
            ];
            let segments = shape.cycle_segments();
            let reads = shape
                .link_reads(&draw, &cycle)
                .map_err(BinaryJoltVerifierError::from)?;
            let mut outputs = Vec::with_capacity(reads.len());
            for (output, aux) in shape.link_outputs().into_iter().zip(reads) {
                let columns = match output {
                    LinkOutput::Flag(_) => {
                        outputs.push(F128::zero());
                        continue;
                    }
                    LinkOutput::Cycle(i) | LinkOutput::Mirror(i) => segments.chunks.get(i),
                    LinkOutput::Padding(i) => segments.blocks.get(i).map(|block| &block.columns),
                }
                .ok_or(Rv64iPlanError::Geometry)?;
                let read = aux.ok_or(Rv64iPlanError::Geometry)?;
                for column in columns.clone() {
                    let weight = segments
                        .layout_column(shape.cycle_layout(), column)
                        .and_then(|index| read.weights().get(index));
                    if weight.is_none_or(Zero::is_zero) {
                        return Err(Rv64iPlanError::Geometry);
                    }
                }
                outputs.push(read.constant());
            }
            early_claims.extend(
                shape
                    .finish_link(&link_geom, &cycle, &draw, &endpoints, &outputs)
                    .map_err(BinaryJoltVerifierError::from)?,
            );
            tables.push(
                link_geom
                    .routing(shape)
                    .map_err(BinaryJoltVerifierError::from)?,
            );
            let slot = logs
                .get_mut(shape.partition().index())
                .ok_or(Rv64iPlanError::Geometry)?;
            *slot = Some(u8::try_from(shape.record_bits()).map_err(|_| Rv64iPlanError::Geometry)?);
        }
        let native = KeccakNative::from_local_logs(logs).ok_or(Rv64iPlanError::Geometry)?;
        let phases = PhaseTable::for_phases(Routing::native_phases(native))
            .map_err(|_| Rv64iPlanError::Geometry)?;
        let mut vectors = VectorProver::for_statement(phases.planned_phases());
        let mut routing = Routing::joint(tables, (&mut transcript, &mut vectors))?;
        let count = families.keccak_ports().len();
        let outputs = vec![[F128::zero(); 25]; count];
        let flags = vec![[F128::zero(); 2]; count];
        let _ = routing.native_statement(&outputs, &flags, (&mut transcript, &mut vectors))?;
        let whole = routing.native_shape().n_log();
        let boundary = |cursor: &mut PointCursor| {
            let mut point = Vec::with_capacity(whole + 12);
            point.extend(cursor.point(whole));
            point.extend(cursor.point(5));
            // Selector 0 satisfies the boundary split check for zero targets
            // regardless of dead-state checkpoint padding.
            point.push(F128::zero());
            point.extend(cursor.point(6));
            KeccakOpening {
                point,
                value: F128::zero(),
            }
        };
        let mut output_point = Vec::with_capacity(whole + 11);
        output_point.extend(cursor.point(whole));
        output_point.extend(cursor.point(5));
        output_point.extend(cursor.point(6));
        let native_claims = KeccakClaims {
            middle: Some(boundary(&mut cursor)),
            inputs: boundary(&mut cursor),
            output: KeccakOpening {
                point: output_point,
                value: F128::zero(),
            },
        };
        let has_short = families
            .keccak_ports()
            .iter()
            .any(|table| table.shape.partition() == KeccakPartition::Short);
        let split = SplitTargets {
            middle: BoundaryTargets {
                input: F128::zero(),
                checkpoints: vec![F128::zero(); count],
            },
            inputs: BoundaryTargets {
                input: F128::zero(),
                checkpoints: vec![F128::zero(); count],
            },
            input_short_flags: has_short.then_some([F128::zero(); 2]),
        };
        let mut routed =
            routing.finish(&native_claims, &outputs, &flags, &split, &mut transcript)?;
        routed.prepend_record_claims(early_claims);
        Some(routed)
    } else {
        None
    };

    let bigint_claims = if families.has_bigint_records() {
        let placement = families
            .bigint_placement()
            .ok_or(Rv64iPlanError::Geometry)?;
        let mut reads =
            if let (Some(arithmetic), Some(normalized)) = (arithmetic, normalized.as_ref()) {
                bigint_advice_claims(arithmetic.layout(), normalized, placement)
                    .map_err(|error| Rv64iPlanError::Bridge(error.to_string()))?
            } else {
                Vec::new()
            };
        for class in placement.classes() {
            let placed = class.pointer().ok_or(Rv64iPlanError::Geometry)?;
            let rects = placed
                .record_rects()
                .ok_or(Rv64iPlanError::Geometry)?
                .clone();
            let log_records = BigintRecordReduction::planned_degrees(class)
                .map_err(BinaryJoltVerifierError::from)?
                .len();
            let live = u32::try_from(class.live()).map_err(|_| Refusal::Overflow)?;
            let draws = MirrorCoefficients::affine_draws(placed.pointer().widths());
            let cert = PointerCertificate::bigint(
                placed.pointer(),
                rects,
                live,
                &r_3,
                cursor.point(log_records),
                &cursor.point(draws),
            )
            .map_err(BinaryJoltVerifierError::from)?;
            let values = vec![F128::zero(); BigintRecordReduction::planned_claim_count(class)];
            reads.extend(
                cert.bigint_claims(&cursor.point(log_records), &values)
                    .map_err(BinaryJoltVerifierError::from)?,
            );
        }
        Some(reads)
    } else {
        None
    };

    let (keccak_claims, bigint_claims) = if !ports.is_empty() {
        let straddle = families
            .straddle_records()
            .iter()
            .any(Option::is_some)
            .then(|| {
                let links = std::array::from_fn(|index| {
                    families.straddle_records()[index].map(|log_records| LinkDraws {
                        alpha: [cursor.next(), cursor.next()],
                        u: cursor.point(log_records),
                    })
                });
                StraddlePoints {
                    r_3: r_3.clone(),
                    links,
                    trace: [None, None],
                }
            });
        let points = PortPoints {
            a_ram,
            r_bit,
            r_4,
            r_5,
            r_3: (!port_links.classes.is_empty()).then_some(r_3),
            straddle,
        };
        let mut endpoints = Vec::with_capacity(ports.families().len());
        let mut delta = Vec::new();
        for geometry in ports.families() {
            let family = &geometry.family;
            let mut mirror: Vec<Vec<MirrorCoefficients>> = family
                .bases
                .iter()
                .map(|base| nonzero_mirror(base, &mut cursor))
                .collect();
            if let Some(kind) = family.lowering.straddle_family() {
                mirror.push(nonzero_mirror(&family.cycle, &mut cursor));
                if kind == StraddleFamily::StraddleStore {
                    let width = Certificate::straddle_value_width(kind, 0);
                    delta.push(delta_claim(
                        geometry,
                        &cursor.point(family.records),
                        &cursor.point(width),
                        F128::zero(),
                    )?);
                }
            }
            let lane = cursor.point(family.lane_bits());
            let reads = PortReads::compile(family, &points, &lane, Some(&mirror))
                .map_err(|_| Rv64iPlanError::Geometry)?;
            let fields = family
                .endpoint_from_reads(&reads)
                .map_err(|_| Rv64iPlanError::Geometry)?;
            endpoints.push(PortEndpoint {
                values: vec![F128::zero(); fields.len()],
                fields,
                record: cursor.point(family.records),
            });
        }
        let mut port_claims =
            PortClaims::new(ports.families(), endpoints).map_err(BinaryJoltVerifierError::from)?;
        claims.extend_straddles(port_claims.take_straddles(delta));
        port_claims
            .join(keccak_claims, bigint_claims)
            .map_err(BinaryJoltVerifierError::from)?
    } else {
        (keccak_claims, bigint_claims)
    };
    if let Some(extra) = keccak_claims {
        claims.extend_keccak(extra)?;
    }
    if let Some(reads) = bigint_claims {
        claims.extend_bigint(reads)?;
    }

    let all_claims = claims.ordered();
    if all_claims.is_empty() {
        return Err(Rv64iPlanError::Geometry);
    }
    let member = FamilyMember::draw(
        all_claims,
        log_t,
        families.placement().log_committed_sheets(),
        layout.log_sheets(),
        &mut transcript,
    )?;
    let m_only = families.has_integer_records()
        && families.first_present().is_none()
        && !families.has_bigint_records();
    FamilyProgram::from_resident(&member, m_only)
}

impl FamilyProgram {
    pub fn from_resident(member: &FamilyMember, m_only: bool) -> Result<Self, Rv64iPlanError> {
        let prover = FamilyProver::new_resident(member, m_only)
            .map_err(|error| Rv64iPlanError::Bridge(error.to_string()))?;
        let Some(HostedDeviceSpec::FamilyReduction(spec)) = prover.device_spec() else {
            return Err(Rv64iPlanError::Geometry);
        };
        let (drawn, recipes) = spec.recipes().ok_or(Rv64iPlanError::Geometry)?;
        Self::from_recipes(drawn, recipes).map_err(|_| Rv64iPlanError::Geometry)
    }
}

/// Derives `reduce.cycles` family capacity from the cut's descriptor alone.
pub(super) fn placed_reduce_capacity(
    families: &FamilyDescriptor,
    integer: Option<FamilyCapacity>,
) -> Result<FamilyCapacity, Rv64iPlanError> {
    let program = placed_reduce_program(families)?;
    let mut cap = FamilyCapacity::for_program(&program);
    if let Some(m) = integer {
        cap.job_fields = cap.job_fields.max(m.job_fields);
        cap.const_fields = cap.const_fields.max(m.const_fields);
        cap.work_fields = cap.work_fields.max(m.work_fields);
    }
    Ok(cap)
}

impl Shape {
    /// Plans the shared cycle reduction for this trace layout and an optional
    /// hosted family tail. The host keeps any batch whose shape or members
    /// exceed the declaration.
    pub fn reduce_cycles(
        &mut self,
        layout: &Layout,
        family: Option<FamilyCapacity>,
    ) -> Result<(), ScheduleError> {
        if self.reduce.cycles.is_some() {
            return Err(ScheduleError::Declared("reduce.cycles"));
        }
        let declaration = self.declaring(|shape| {
            ReduceLayouts::declare_cycles(shape, layout, family, REDUCE_CYCLES)
        })?;
        self.reduce.cycles = Some(declaration);
        Ok(())
    }

    pub(crate) fn reduce_layouts(&self) -> &ReduceLayouts {
        &self.reduce
    }
}

#[cfg(test)]
mod tests {
    #![expect(clippy::unwrap_used, reason = "fixture failures fail the test")]

    use super::*;
    use crate::device::schedule::reduce_family::FamilyDeclaration;
    use binary_jolt_arith::integer::MOpcode;
    use binary_jolt_arith::{Addon, Configuration, FamilyKind};
    use binary_jolt_verifier::admission::{descriptor::rows, Admission, DescriptorPolicy};
    use binary_jolt_verifier::bitz::bigint::BigintHeader;
    use binary_jolt_verifier::continuation::Role;
    use binary_jolt_verifier::key::{FamilyEntry, ProgramKey};
    use binary_jolt_verifier::preprocessing::VerifierPreprocessing;
    use binary_jolt_verifier::stages::reduce::cycles::family::Window;
    use binary_jolt_verifier::whir::WhirBits;
    use binary_jolt_verifier::HashSuite;

    // keep: (b) placed_reduce_capacity derives mixed-cut FamilyCapacity across Keccak, binary, straddle, M, and Xbigint families from the descriptor alone.
    #[test]
    fn placed_reduce_capacity_covers_mixed_and_real_block_cuts() {
        // Mixed Keccak + binary + straddle cut at log_T = 12.
        let mixed_cfg = Configuration::RV64I
            .with(Addon::Xkeccak)
            .with(Addon::Zbc)
            .with(Addon::Xgf128)
            .with(Addon::Zicclsm);
        let mixed_layout = Layout::new_with_configuration(8, 12, 0, mixed_cfg).unwrap();
        let mixed_entries = FamilyEntry::of(mixed_cfg);
        let mixed_exponents: Vec<u8> = FamilyEntry::exponent_slots(&mixed_entries)
            .map(|(entry, _)| 4_u8.max(entry.n_min() + 1))
            .collect();
        let mixed =
            FamilyDescriptor::new(&mixed_layout, 12, &mixed_entries, &mixed_exponents).unwrap();
        let mixed_cap = placed_reduce_capacity(&mixed, None).unwrap();
        let mut shape = Shape::new(12, mixed.placement().committed_sheets() as u32, Vec::new());
        let _decl = FamilyDeclaration::new(&mut shape, mixed_cap, 0..=0).unwrap();
        assert!(mixed_cap.work_fields > 0 && mixed_cap.job_fields > 0);

        // Real Ethereum block cut (10 Xbigint classes + M + Keccak Sponge + Straddles at T26).
        let config = Configuration::ALL_ON.with(Addon::Xbigint);
        let row = rows::scoped_eth_block_for(config, HashSuite::Sha3_256).unwrap();
        let admission = Admission::admit(DescriptorPolicy::release(), &row.encode()).unwrap();
        let bytes = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../binary-jolt-verifier/src/statement/bigint/shapes/block-key.bin"
        ));
        let key =
            ProgramKey::<WhirBits>::from_bytes_descriptor(&(), row.digest(), bytes, &admission)
                .unwrap();
        let preprocessing = VerifierPreprocessing::committed(key, (), &admission);
        let meta = preprocessing.program().metadata();
        let layout = Layout::new_with_configuration(
            meta.geometry.log_K_bytecode(),
            25,
            meta.lowest_address,
            meta.profile.configuration(),
        )
        .unwrap();
        let cut_exponents: Vec<u8> = FamilyEntry::exponent_slots(&meta.families)
            .map(|(entry, slot)| match FamilyKind::from_code(entry.kind) {
                Some(FamilyKind::StraddleLoad) => 16,
                Some(FamilyKind::StraddleStore) => 17,
                Some(FamilyKind::Keccak) if slot == 1 => 15,
                _ => 0,
            })
            .collect();
        let cut = FamilyDescriptor::new(&layout, 26, &meta.families, &cut_exponents)
            .unwrap()
            .with_bigint_counts(
                &preprocessing,
                &BigintHeader {
                    counts: [68_026, 28, 224, 28, 4260, 2, 2, 1, 124_177, 11],
                    integer_counts: [220_450, 0, 0, 122_523, 0, 9648, 0, 3, 0, 0, 0, 0, 0],
                },
                Some(Role::Middle),
            )
            .unwrap();
        let derived = placed_reduce_capacity(&cut, None).unwrap();
        let mut cut_shape = Shape::new(26, cut.placement().committed_sheets() as u32, Vec::new());
        let _cut_decl = FamilyDeclaration::new(&mut cut_shape, derived, 0..=0).unwrap();
        assert!(derived.work_fields > 0 && derived.job_fields > 0 && derived.const_fields > 0);
    }

    // keep: (b) Boolean record points and empty advice must fit the mixed M declaration.
    #[test]
    fn mixed_m_zero_record_point_fits_declared_capacity() {
        check_mixed_draw(false);
        check_mixed_draw(true);
    }

    fn check_mixed_draw(empty_advice: bool) {
        let config = Configuration::RV64I.with(Addon::M).with(Addon::Zbc);
        assert_eq!(config.mask(), 5);
        let (bytecode, ram) = if empty_advice { (18, 19) } else { (8, 12) };
        let layout = Layout::new_with_configuration(bytecode, ram, 0, config).unwrap();
        let entries = FamilyEntry::of(config);
        let exponents: Vec<u8> = FamilyEntry::exponent_slots(&entries)
            .map(|(entry, _)| match FamilyKind::from_code(entry.kind) {
                Some(FamilyKind::CarrylessMultiply) => 8,
                _ => 0,
            })
            .collect();
        let counts = MOpcode::ALL.map(|op| match op {
            MOpcode::MUL if empty_advice => 2,
            MOpcode::DIVU if empty_advice => 1,
            MOpcode::MUL => 1024,
            _ => 0,
        });
        let families = FamilyDescriptor::new(&layout, 16, &entries, &exponents)
            .unwrap()
            .with_integer_counts(&counts)
            .unwrap();
        let declared = placed_reduce_capacity(&families, None).unwrap();
        let sheets = families.placement().committed_sheets() as u32;
        let mut shape = Shape::new(16, sheets, Vec::new());
        let decl = FamilyDeclaration::new(&mut shape, declared, 0..=0).unwrap();
        let row_fields = (1_usize << (16 + families.placement().log_committed_sheets())) * 2;

        let prepared = PreparedInteger::for_record_census(&families).unwrap();
        let prepared = prepared.unwrap();
        let arithmetic = prepared.arithmetic().unwrap();
        let levels = arithmetic.plan().schedule.levels.as_slice();
        let row_log = levels[0].rows().trailing_zeros() as usize;
        let low_log = row_log.saturating_sub(8).min(10);
        let bit_cols = 8_usize.saturating_sub(row_log);
        let rec_end = bit_cols + 10 - low_log;
        let placement = families.integer_placement().unwrap();
        let log_records = placement.log_records().unwrap() as usize;
        let cert_draws = PointerCertificate::planned_read_count(placement) - 1;

        for all_dynamic_zero in [false, true] {
            let mut cursor = PointCursor::new(100);
            let mut transcript =
                BinaryJoltTranscript::new_with_seed(&[7; 32].into(), &1_u64, [0; 32]);
            let mut opening_drawn = false;
            let opening = |len| {
                let mut point = cursor.point(len);
                if !opening_drawn {
                    opening_drawn = true;
                    if empty_advice {
                        assert!(row_log <= 8);
                        point[8 - row_log] = F128::one();
                    } else {
                        point[bit_cols..rec_end].fill(F128::zero());
                    }
                }
                point
            };
            let (normalized, _) =
                arithmetic_endpoints_with(arithmetic, &mut transcript, opening).unwrap();
            let advice = front_advice_claims(placement, &normalized).unwrap();
            if !empty_advice {
                assert!(advice.iter().flat_map(|c| &c.reads).any(|read| {
                    let point = match read.windows.last() {
                        Some(Window::Eq(p)) => p.as_slice(),
                        Some(Window::SharedEq(p)) => p.as_slice(),
                        _ => return false,
                    };
                    point.len() >= 6 && point.iter().all(Zero::is_zero)
                }));
            }
            let mut claims = FamilyClaims::default();
            let r_bit = cursor.point(6);
            let r_3 = cursor.point(16);
            let r_5 = cursor.point(16);
            let cert_point = if all_dynamic_zero {
                vec![F128::zero(); log_records]
            } else {
                cursor.point(log_records)
            };
            let cert = PointerCertificate::new(
                placement,
                &r_3,
                cursor.point(log_records),
                &cursor.point(cert_draws),
            )
            .unwrap();
            let integer_claims = cert
                .claims(&cert_point, &vec![F128::zero(); cert.read_count()])
                .unwrap();
            claims.extend_integer(placement, integer_claims).unwrap();
            claims.extend_integer_advice(advice).unwrap();

            extend_binary(
                &mut claims,
                &families,
                (&r_bit, &r_3, &r_5),
                &mut cursor,
                |cursor, rounds| {
                    if all_dynamic_zero {
                        vec![F128::zero(); rounds]
                    } else {
                        cursor.point(rounds)
                    }
                },
            )
            .unwrap();

            let member = FamilyMember::draw(
                claims.ordered(),
                16,
                families.placement().log_committed_sheets(),
                families.layout().log_sheets(),
                &mut transcript,
            )
            .unwrap();
            let prover = FamilyProver::new_resident(&member, false).unwrap();
            let HostedDeviceSpec::FamilyReduction(spec) = prover.device_spec().unwrap() else {
                unreachable!("expected family reduction device spec");
            };
            let (drawn, recipes) = spec.recipes().unwrap();
            if empty_advice {
                assert_eq!(drawn.claims(), member.claims());
                assert_eq!(drawn.gammas(), member.gammas());
                let placeholder = drawn.claims().iter().position(|claim| {
                    let [read] = claim.reads.as_slice() else {
                        return false;
                    };
                    matches!(
                        read.windows.as_slice(),
                        [Window::Table(t), Window::Vertex(_)] if t.as_slice() == [F128::zero()]
                    )
                });
                let id = placeholder.unwrap();
                assert!(recipes.iter().all(|bank| !bank.reads.contains(&(id, 0))));
            }
            let real = FamilyProgram::from_recipes(drawn, recipes).unwrap();
            let real_cap = FamilyCapacity::for_program(&real);
            assert!(decl.admits(&real, row_fields));
            assert!(decl.program(drawn, recipes, row_fields).is_some());
            assert!(real_cap.job_fields <= declared.job_fields);
            assert!(real_cap.const_fields <= declared.const_fields);
            assert!(real_cap.work_fields <= declared.work_fields);
            assert!(real.dense_fields() <= declared.const_fields);
            assert!(real.consts().len() <= declared.const_fields + declared.job_fields);
        }
    }
}
