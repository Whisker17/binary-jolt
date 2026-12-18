use std::collections::HashSet;
use std::error::Error;

use binary_jolt_arith::family::capacity::tile_charge;
use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_arith::straddle::Family as StraddleFamily;
use binary_jolt_arith::FamilyKind;
use binary_jolt_verifier::bitz::{
    bigint::BigintPlacement,
    bridge::{
        bigint::{registration_phase, RegisteredBigint},
        certificate::PointerCertificate,
        claims::{SourceGather, SourceId},
        coverage::{membership_phase, RegisteredCoverage},
        gf::sources,
        ports::{register_port_gathers, OffsetGather, PortGatherEndpoint},
        reads::ReadPlan,
        weights::{Omega, TableBits, WORD_BITS},
    },
    exponent::batch::Batch,
    front::advice_claims,
    generator::RowBases,
    leaves::{self, NormalizedLeaves},
    prepared::{ArithmeticShape, PreparedInteger},
    sparse::{EndpointValues, MemberKind, SparsePrologue},
};
use binary_jolt_verifier::continuation::Role;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::{PhaseTable, RoundBatch, VectorProver};
use binary_jolt_verifier::hosting::Hosting;
use binary_jolt_verifier::program::ProgramShape;
use binary_jolt_verifier::proof;
use binary_jolt_verifier::stages::hosted::gf;
use binary_jolt_verifier::stages::link::keccak::ram::RamGatherPoint;
use binary_jolt_verifier::stages::reduce::cycles::family::FamilyMember;
use binary_jolt_verifier::statement::FamilyDescriptor;
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
use jolt_field::{One, Zero, F128};

use crate::device::schedule::{
    ram::ports::Prefix,
    reduce_family::{FamilyCapacity, FamilyProgram},
    router_cycles::{bridge::BridgeProjectionCapacity, HostedCyclesCapacity},
};

/// Schedule-derived hosted member counts per native sumcheck host batch.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct HostedMembers {
    pub(crate) outer: usize,
    pub(crate) cycles: usize,
    pub(crate) bytecode: usize,
    pub(crate) reduction: usize,
}

impl HostedMembers {
    pub(crate) fn from_hosting(hosting: &Hosting) -> Self {
        Self {
            outer: hosting.members(RoundBatch::Outer).count(),
            cycles: hosting.members(RoundBatch::Cycles).count(),
            bytecode: hosting.members(RoundBatch::Bytecode).count(),
            reduction: hosting.members(RoundBatch::Reduction).count(),
        }
    }

    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "consumed by C3 bridge tests and I4 strict admission"
        )
    )]
    pub(crate) fn total(self) -> usize {
        self.outer + self.cycles + self.bytecode + self.reduction
    }
}

/// The admission-time capacity of the integer bridge across M, X, mixed, and empty cuts.
#[derive(Clone, Debug, Default)]
pub(crate) struct IntegerBridgeCapacity {
    pub(crate) prefix_members: usize,
    pub(crate) prefix_pairs: usize,
    pub(crate) projection: Option<BridgeProjectionCapacity>,
    pub(crate) ram_weight_fields: usize,
    pub(crate) hosted_cycles: Vec<HostedCyclesCapacity>,
    pub(crate) reduce_family: Option<FamilyCapacity>,
    pub(crate) hosted: HostedMembers,
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "consumed by C3 bridge tests and I4 strict admission"
        )
    )]
    pub(crate) has_m_arithmetic: bool,
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "consumed by C3 bridge tests and I4 strict admission"
        )
    )]
    pub(crate) has_x_arithmetic: bool,
}

impl IntegerBridgeCapacity {
    pub(crate) fn new(
        placement: &RecordPlacement,
        integer: &PreparedInteger,
    ) -> Result<Self, Box<dyn Error>> {
        Self::plan(
            Some((placement, integer)),
            None,
            HostedMembers::from_hosting(integer.hosting()),
        )
    }

    pub(crate) fn for_families(families: &FamilyDescriptor) -> Result<Self, Box<dyn Error>> {
        let mut capacity = Self::for_arithmetic(families)?;
        if !families.binary().is_empty() {
            capacity.add_products(families)?;
        }
        if !families.keccak_ports().is_empty() {
            capacity.add_hash_prefix(families)?;
        }
        if families.straddle_records().iter().any(Option::is_some) {
            capacity.add_straddles(families)?;
        }
        Ok(capacity)
    }

    pub(crate) fn for_arithmetic(families: &FamilyDescriptor) -> Result<Self, Box<dyn Error>> {
        let integer = PreparedInteger::for_record_census(families)?;
        let hosting = Hosting::for_staged_descriptor(families)?;
        let bigint = if families.has_bigint_records() {
            Some(
                families
                    .bigint_placement()
                    .zip(families.record_arithmetic(integer.as_ref()))
                    .ok_or("bigint placement requires admitted arithmetic")?,
            )
        } else {
            None
        };
        Self::plan(
            families.integer_placement().zip(integer.as_ref()),
            bigint,
            HostedMembers::from_hosting(&hosting),
        )
    }

    /// Validates the staged frontend decoder resource ceiling
    /// directly through the verifier owner.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "consumed by C3 bridge tests and I4 strict admission"
        )
    )]
    pub(crate) fn check_staged_frontend(
        shape: ProgramShape,
        families: &FamilyDescriptor,
        role: Role,
    ) -> Result<(), BinaryJoltVerifierError> {
        proof::check_staged_frontend(shape, families, role)
    }

    fn plan(
        native: Option<(&RecordPlacement, &PreparedInteger)>,
        bigint: Option<(&BigintPlacement, &ArithmeticShape)>,
        hosted: HostedMembers,
    ) -> Result<Self, Box<dyn Error>> {
        let native = native
            .and_then(|(placement, integer)| Some((placement, integer, placement.log_records()?)));
        let mut capacity = Self {
            hosted,
            has_m_arithmetic: native.is_some(),
            has_x_arithmetic: bigint.is_some(),
            ..Self::default()
        };
        let mut transcript = BinaryJoltTranscript::new_with_seed(&[0; 32].into(), &0_u64, [0; 32]);
        let (normalized, _) = match (bigint, native) {
            (Some((_, arithmetic)), _) => arithmetic_endpoints(arithmetic, &mut transcript)?,
            (None, Some((_, integer, _))) => bridge_endpoints(integer, &mut transcript)?,
            (None, None) => return Ok(capacity),
        };
        if let Some((placement, _)) = bigint {
            let phases = PhaseTable::for_phases([registration_phase(placement)])?;
            let mut vectors = VectorProver::for_statement(phases.planned_phases());
            let registered = RegisteredBigint::register(
                placement,
                &normalized.bigint_native,
                (&mut transcript, &mut vectors),
            )?;
            capacity.add_offsets(registered.gathers());
        }
        let Some((placement, integer, log_records)) = native else {
            if !normalized.native.is_empty() {
                return Err("X-only arithmetic must not emit native M endpoints".into());
            }
            return Ok(capacity);
        };
        let phases = PhaseTable::for_phases(membership_phase(placement))?;
        let mut membership = VectorProver::for_statement(phases.planned_phases());
        let bridge = RegisteredCoverage::register(
            placement,
            &normalized.native,
            (&mut transcript, &mut membership),
        )?;
        let gathers = bridge.gathers();
        let columns = gathers.len();
        if columns + 1 != integer.record_draws() {
            return Err("planned native sources disagree with the M bridge".into());
        }
        capacity.prefix_members += columns;
        capacity.prefix_pairs += gathers
            .iter()
            .map(|gather| projected_pairs(&gather.omega))
            .sum::<usize>();
        let live = placement.live() as usize;
        let cycles = 1_usize << placement.log_t();
        capacity.projection = Some(BridgeProjectionCapacity::for_gathers(gathers, live)?);
        let sparse_image_fields = gathers
            .iter()
            .map(|gather| support_rows(gather, live))
            // Cycle weights and the pushed reads each store a field and a
            // packed cycle index per supported record. Indices can share space,
            // and large sparse weight columns add a bucket index table.
            .map(|rows| {
                2 * packed_weights(rows) + HostedCyclesCapacity::bucket_fields(cycles, rows)
            })
            .sum::<usize>();
        let reads = integer.read_plan().len();
        let wire_fields = columns + reads;
        // All the source and read projections in the M bridge refer to
        // resident trace or bytecode columns (NativeColumns).
        let input_fields = 3
            + 8 * 256
            + sparse_image_fields
            + live.div_ceil(4)
            + 2 * columns
            + reads
            + wire_fields
            + 1;
        capacity.hosted_cycles.push(HostedCyclesCapacity {
            columns,
            input_fields,
            wire_fields,
            resident_wire_fields: 0,
        });
        capacity.reduce_family = Some(reduce_capacity(
            placement,
            log_records as usize,
            &normalized,
            &mut transcript,
        )?);
        Ok(capacity)
    }

    fn add_offsets(&mut self, gathers: &[OffsetGather]) {
        self.prefix_members += gathers.len();
        for gather in gathers {
            self.prefix_pairs += gather
                .weights
                .iter()
                .map(|weight| pairs(&weight.omega))
                .sum::<usize>();
            // RamPost reads the old word and its increment at each written lane.
            let views = 1 + usize::from(gather.source == SourceId::RamPost);
            for (_, _, omega) in gather.port_weights() {
                self.prefix_pairs += views * pairs(omega);
                self.ram_weight_fields += Prefix::weight_fields(omega);
            }
        }
    }

    fn add_hash_prefix(&mut self, families: &FamilyDescriptor) -> Result<(), Box<dyn Error>> {
        let mut endpoints = Vec::new();
        for table in families.keccak_ports() {
            let shape = &table.shape;
            let record = sample_point(2, shape.record_bits());
            let lane = sample_point(128, 5);
            let flags = [F128::zero(); 2];
            // The middle and input openings each read the partition, then one output writes it.
            for seed in [256, 384] {
                let bits = [F128::from_raw(seed); WORD_BITS];
                let point = RamGatherPoint::new(shape.partition(), &record, &lane, &bits)?;
                let mut pre = PortGatherEndpoint {
                    source: SourceId::RamPre,
                    value: F128::zero(),
                    weights: Vec::new(),
                };
                point.add_input(&mut pre, F128::one(), F128::one(), flags)?;
                endpoints.push(pre);
            }
            let bits = [F128::zero(); WORD_BITS];
            let output = RamGatherPoint::new(shape.partition(), &record, &lane, &bits)?;
            endpoints.push(output.output(F128::one(), flags, &[F128::zero(); 25])?);
        }
        let mut transcript = BinaryJoltTranscript::new_with_seed(&[0; 32].into(), &0_u64, [0; 32]);
        self.add_offsets(&register_port_gathers(&endpoints, &mut transcript)?);
        Ok(())
    }

    fn add_products(&mut self, families: &FamilyDescriptor) -> Result<(), Box<dyn Error>> {
        let entries = families.records()?;
        let cycles = 1_usize
            .checked_shl(u32::try_from(families.log_T())?)
            .ok_or("binary cycle domain overflow")?;
        for (family, _) in gf::rounds(&entries) {
            let catalogue = sources(family);
            let columns = catalogue.len();
            let reads = ReadPlan::new(catalogue.iter().copied(), families.layout())?.len();
            let high = catalogue
                .iter()
                .filter(|source| source.reflected([(); 3]).is_some())
                .count();
            let rows = usize::try_from(entries.family_capacity(family))?.min(cycles);
            let buckets = HostedCyclesCapacity::bucket_fields(cycles, rows);
            let wire = columns + reads + high;

            // All word windows of a source share the packing row. Advice
            // contributes a scalar pair for each dyadic window of the live prefix.
            self.prefix_members += columns;
            self.prefix_pairs += columns - 1 + tile_charge(u32::try_from(rows)?) as usize;
            let fields = columns * (2 * packed_weights(rows) + buckets + 2)
                + high * (rows + buckets)
                + rows.div_ceil(4)
                + wire
                + columns
                + 1;
            self.extend_gather(columns, fields, wire);
        }
        Ok(())
    }

    /// Adds the straddle trace and RAM prefix gathers and scalar cycle-join
    /// budget, bounding every valid live rebind of `families`' capacities.
    pub(crate) fn add_straddles(
        &mut self,
        families: &FamilyDescriptor,
    ) -> Result<(), Box<dyn Error>> {
        let entries = families.records()?;
        let cycles = 1_usize
            .checked_shl(u32::try_from(families.log_T())?)
            .ok_or("straddle cycle domain overflow")?;
        let m_capacity: usize = match families.integer_placement() {
            Some(placement) => {
                let total: u64 = placement.capacities().iter().copied().sum();
                usize::try_from(total)?.min(cycles)
            }
            None => 0,
        };
        let mut occupied = 0_usize;
        let mut added_fields = 0_usize;
        for (family, exp) in StraddleFamily::ALL
            .into_iter()
            .zip(families.straddle_records())
        {
            if exp.is_none() {
                continue;
            }
            let kind = match family {
                StraddleFamily::StraddleLoad => FamilyKind::StraddleLoad,
                StraddleFamily::StraddleStore => FamilyKind::StraddleStore,
            };
            let max_tiles: usize = entries
                .iter()
                .filter(|entry| entry.ty().family() == kind)
                .map(|entry| tile_charge(entry.capacity()) as usize)
                .sum();
            let capacity = usize::try_from(entries.family_capacity(kind))?.min(cycles);
            // Each occupied straddle family emits one trace gather (1 pair/tile)
            // and one RAM gather (2 pairs/tile, c_mem share).
            self.prefix_members += 2;
            self.prefix_pairs += 3 * max_tiles;
            occupied += 1;
            added_fields += 2 * packed_weights(capacity)
                + HostedCyclesCapacity::bucket_fields(
                    cycles,
                    m_capacity.saturating_add(capacity).min(cycles),
                )
                + 3;
        }
        if occupied == 0 {
            return Ok(());
        }
        self.extend_gather(occupied, added_fields, occupied);
        Ok(())
    }

    fn extend_gather(&mut self, columns: usize, fields: usize, wire: usize) {
        self.projection = None;
        if let Some(existing) = self.hosted_cycles.first_mut() {
            existing.columns += columns;
            existing.input_fields += fields;
            existing.wire_fields += wire;
        } else {
            self.hosted_cycles.push(HostedCyclesCapacity {
                columns,
                input_fields: 3 + 8 * 256 + fields,
                wire_fields: wire,
                resident_wire_fields: 0,
            });
        }
    }
}

// The M projection emits a shared word row once per gather. Resident X consumes every row.
fn projected_pairs(omega: &Omega) -> usize {
    let mut rows = HashSet::new();
    let mut scalars = 0;
    for tensor in omega.table_tensors() {
        match tensor.bits() {
            TableBits::Word => rows.extend(tensor.bit_tables().map(<[F128]>::as_ptr)),
            TableBits::Scalar => scalars += 1,
        }
    }
    rows.len() + scalars
}

fn pairs(omega: &Omega) -> usize {
    omega
        .table_tensors()
        .iter()
        .map(|tensor| match tensor.bits() {
            TableBits::Word => tensor.low_records(),
            TableBits::Scalar => 1,
        })
        .sum()
}

fn packed_weights(rows: usize) -> usize {
    rows + rows.div_ceil(4)
}

fn support_rows(gather: &SourceGather, live: usize) -> usize {
    let mut ranges: Vec<_> = gather
        .omega
        .table_tensors()
        .iter()
        .map(|tensor| {
            let start = tensor.start().min(live);
            let end = (tensor.start() + (1 << tensor.local_log())).min(live);
            (start, end)
        })
        .collect();
    ranges.sort_unstable();
    let mut end = 0;
    ranges
        .into_iter()
        .map(|(start, next)| {
            let added = next.saturating_sub(start.max(end));
            end = end.max(next);
            added
        })
        .sum()
}

// Reuse the endpoint compilers with non-Boolean points. Distinct coordinate
// ranges keep independently drawn advice and pointer points from merging.
pub(crate) fn bridge_endpoints(
    integer: &PreparedInteger,
    transcript: &mut BinaryJoltTranscript,
) -> Result<(NormalizedLeaves, SparsePrologue), Box<dyn Error>> {
    arithmetic_endpoints(
        integer
            .arithmetic()
            .ok_or("M bridge has no admitted arithmetic")?,
        transcript,
    )
}

pub(crate) fn arithmetic_endpoints(
    arithmetic: &ArithmeticShape,
    transcript: &mut BinaryJoltTranscript,
) -> Result<(NormalizedLeaves, SparsePrologue), Box<dyn Error>> {
    let mut next = 2_u128;
    arithmetic_endpoints_with(arithmetic, transcript, |width| {
        let start = next;
        next += width as u128;
        sample_point(start, width)
    })
}

/// Compiles normalized arithmetic leaves using `next_point` for both proof-time
/// point vectors: the single BitZ exponent GKR opening (only level 0 reads the
/// original table) and the single `spartan.outer` batch whose hosted sparse
/// members take tail slices of one outer challenge vector.
pub(crate) fn arithmetic_endpoints_with(
    arithmetic: &ArithmeticShape,
    transcript: &mut BinaryJoltTranscript,
    mut next_point: impl FnMut(usize) -> Vec<F128>,
) -> Result<(NormalizedLeaves, SparsePrologue), Box<dyn Error>> {
    let layout = arithmetic.layout();
    let levels = &arithmetic.plan().schedule.levels;
    let batch = Batch::new(levels);
    let rows: Vec<_> = levels
        .as_slice()
        .iter()
        .map(|level| RowBases {
            bases: vec![F128::zero(); level.rows()],
            parities: vec![false; level.rows()],
        })
        .collect();
    let point = next_point(batch.column_log() + batch.row_log() + batch.slot_log());
    let claims = batch.bit_claims(&point, &vec![F128::one(); batch.forest_count()], &[], &rows)?;
    let compiled = leaves::combine(layout, levels, &claims, transcript)?;
    let mut splits = Vec::new();
    for claim in compiled.claims() {
        let count = claim.split_count();
        if count != 0 {
            splits.push(claim.value() + claim.constant());
            splits.resize(splits.len() + count - 1, F128::zero());
        }
    }
    let (leaves, decoder) = compiled.bind(&splits, transcript)?.split_decoder();
    let prologue = SparsePrologue::draw(layout, &arithmetic.sparse, decoder.iter(), transcript)?;
    let endpoints: Vec<_> = prologue
        .members()
        .iter()
        .map(|member| match member.kind() {
            MemberKind::Comparison(relation) => {
                let mut values = [F128::zero(); 8];
                values[6] = F128::one();
                EndpointValues::comparison(values, relation.comparison.target)
            }
            MemberKind::Decoder(_) => EndpointValues::Decoder([F128::zero(); 3]),
        })
        .collect();
    let rounds = prologue
        .members()
        .iter()
        .map(|member| member.degrees().len())
        .max()
        .unwrap_or(0);
    let point = next_point(rounds);
    let points = prologue
        .members()
        .iter()
        .map(|member| &point[rounds - member.degrees().len()..]);
    Ok((
        leaves.normalize_endpoints(prologue.register(points, &endpoints)?)?,
        prologue,
    ))
}

fn sample_point(start: u128, width: usize) -> Vec<F128> {
    (0..width)
        .map(|index| F128::from_raw(start + index as u128))
        .collect()
}

fn reduce_capacity(
    placement: &RecordPlacement,
    log_records: usize,
    normalized: &NormalizedLeaves,
    transcript: &mut BinaryJoltTranscript,
) -> Result<FamilyCapacity, Box<dyn Error>> {
    let log_t = placement.log_t() as usize;
    let draws = PointerCertificate::planned_read_count(placement)
        .checked_sub(1)
        .ok_or("missing M bridge pointer")?;
    let certificate = PointerCertificate::new(
        placement,
        &sample_point(256, log_t),
        sample_point(384, log_records),
        &vec![F128::one(); draws],
    )?;
    // Keep the pointer endpoint disjoint from both arithmetic point vectors.
    let mut claims = certificate.claims(
        &sample_point(1 << 127, log_records),
        &vec![F128::zero(); certificate.read_count()],
    )?;
    claims.extend(advice_claims(placement, normalized)?);
    let geometry = placement.geometry();
    let family = FamilyMember::draw(
        claims,
        log_t,
        geometry.log_committed_sheets(),
        geometry.log_committed_sheets(),
        transcript,
    )?;
    let program = FamilyProgram::from_resident(&family, true)?;
    Ok(FamilyCapacity::for_program(&program))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::schedule::reduce_family::BankInput;
    use binary_jolt_arith::family::segments::Rect;
    use binary_jolt_prover::stages::reduce::cycles::family::with_advised_m_device_bank_geometry;
    use binary_jolt_verifier::preprocessing::VerifierPreprocessing;
    use binary_jolt_verifier::stages::reduce::cycles::family::{TensorClaim, TensorRead, Window};
    use binary_jolt_verifier::whir::WhirBits;

    // keep: (b) Boolean advice challenges and zero coefficients leave the planned bank unchanged.
    #[test]
    fn advised_m_bank_capacity_keeps_dynamic_rows() -> Result<(), Box<dyn Error>> {
        let capacity = |point, coefficient| -> Result<FamilyCapacity, Box<dyn Error>> {
            let mut transcript =
                BinaryJoltTranscript::new_with_seed(&[0; 32].into(), &0_u64, [0; 32]);
            let rect = Rect {
                column: 0,
                row: 0,
                log_columns: 6,
                log_rows: 4,
            };
            let claims = vec![TensorClaim {
                value: F128::zero(),
                reads: vec![TensorRead {
                    rect,
                    windows: vec![
                        Window::Table(vec![coefficient; 64]),
                        Window::Eq(point),
                        Window::Eq(vec![F128::one(); 2]),
                    ],
                    omitted: Vec::new(),
                }],
            }];
            let member = FamilyMember::draw(claims, 3, 1, 1, &mut transcript)?;
            let program = with_advised_m_device_bank_geometry(&member, |banks| {
                assert_eq!(banks.len(), 1);
                assert_eq!(
                    (
                        banks[0].rect.row,
                        banks[0].rect.log_rows,
                        banks[0].slot_bits
                    ),
                    (12, 2, 0)
                );
                FamilyProgram::from_banks(3, banks.into_iter().map(BankInput::from))
            })??;
            Ok(FamilyCapacity::for_program(&program))
        };
        assert_eq!(
            capacity(sample_point(2, 2), F128::one())?,
            capacity(vec![F128::zero(), F128::one()], F128::zero())?,
        );
        Ok(())
    }

    fn release_block_preprocessing() -> Result<VerifierPreprocessing<WhirBits>, Box<dyn Error>> {
        use binary_jolt_arith::{Addon, Configuration};
        use binary_jolt_verifier::{
            admission::{descriptor::rows, Admission, DescriptorPolicy},
            key::ProgramKey,
            HashSuite,
        };
        let config = Configuration::ALL_ON.with(Addon::Xbigint);
        let row = rows::scoped_eth_block_for(config, HashSuite::Sha3_256)?;
        let admission = Admission::admit(DescriptorPolicy::release(), &row.encode())?;
        let bytes = include_bytes!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../binary-jolt-verifier/src/statement/bigint/shapes/block-key.bin"
        ));
        let key =
            ProgramKey::<WhirBits>::from_bytes_descriptor(&(), row.digest(), bytes, &admission)?;
        Ok(VerifierPreprocessing::committed(key, (), &admission))
    }

    // keep: (b) only the M projection coalesces repeated references to a shared word row.
    #[test]
    fn projected_and_resident_pair_counts() -> Result<(), Box<dyn Error>> {
        let word = TableBits::Word;
        let omega =
            Omega::table_window(0, &[F128::one(); 2], word, vec![F128::one(); word.width()])?;
        assert_eq!(projected_pairs(&omega), 1);
        assert_eq!(pairs(&omega), 2);
        Ok(())
    }

    // keep: (c) mixed bridge derives M-only, X-only, mixed M+X, and empty capacities from admitted schedules
    #[test]
    fn bridge_derives_m_x_mixed_and_empty_capacities() -> Result<(), Box<dyn Error>> {
        use binary_jolt_arith::Layout;
        use binary_jolt_verifier::{bitz::bigint::BigintHeader, key::FamilyEntry};

        let preprocessing = release_block_preprocessing()?;
        let meta = preprocessing.program().metadata();
        let layout = Layout::new_with_configuration(
            meta.geometry.log_K_bytecode(),
            25,
            meta.lowest_address,
            meta.profile.configuration(),
        )?;
        let zeros = vec![0; FamilyEntry::exponent_slots(&meta.families).count()];
        let base = |exponents: &[u8]| FamilyDescriptor::new(&layout, 26, &meta.families, exponents);
        let empty = base(&zeros)?.with_bigint_counts(
            &preprocessing,
            &BigintHeader {
                counts: [0; 10],
                integer_counts: [0; 13],
            },
            Some(Role::Middle),
        )?;
        let cap_empty = IntegerBridgeCapacity::for_families(&empty)?;
        assert!(!cap_empty.has_m_arithmetic && !cap_empty.has_x_arithmetic);
        assert_eq!(cap_empty.prefix_members, 0);
        assert!(cap_empty.reduce_family.is_none());

        let m_only = base(&zeros)?.with_bigint_counts(
            &preprocessing,
            &BigintHeader {
                counts: [0; 10],
                integer_counts: [1000, 0, 0, 500, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            },
            Some(Role::Middle),
        )?;
        let cap_m = IntegerBridgeCapacity::for_families(&m_only)?;
        assert!(cap_m.has_m_arithmetic && !cap_m.has_x_arithmetic);
        assert!(cap_m.prefix_members > 0 && cap_m.reduce_family.is_some());
        assert_eq!(cap_m.ram_weight_fields, 0);

        let x_only = base(&zeros)?.with_bigint_counts(
            &preprocessing,
            &BigintHeader {
                counts: [64, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                integer_counts: [0; 13],
            },
            Some(Role::Middle),
        )?;
        let cap_x = IntegerBridgeCapacity::for_families(&x_only)?;
        assert!(!cap_x.has_m_arithmetic && cap_x.has_x_arithmetic);
        assert_eq!(cap_x.prefix_members, 4);
        assert!(cap_x.prefix_pairs > 0);
        assert!(cap_x.ram_weight_fields > 0);
        assert!(cap_x.reduce_family.is_none());
        assert!(cap_x.hosted.total() > 0);

        let mixed = base(&zeros)?.with_bigint_counts(
            &preprocessing,
            &BigintHeader {
                counts: [64, 2, 0, 0, 0, 0, 0, 0, 0, 0],
                integer_counts: [1000, 0, 0, 500, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            },
            Some(Role::Middle),
        )?;
        let cap_mx = IntegerBridgeCapacity::for_families(&mixed)?;
        assert!(cap_mx.has_m_arithmetic && cap_mx.has_x_arithmetic);
        assert_eq!(
            cap_mx.prefix_members,
            cap_m.prefix_members + cap_x.prefix_members
        );
        assert!(cap_mx.reduce_family.is_some());
        assert!(cap_mx.hosted.bytecode > cap_m.hosted.bytecode);
        Ok(())
    }

    // keep: (e) decoder cap admits the 26472628/5 cut and full occupancy, then rejects overflow.
    #[test]
    fn decoder_member_cap_accepts_122_member_cut_and_rejects_over_limit(
    ) -> Result<(), Box<dyn Error>> {
        use binary_jolt_arith::{FamilyKind, Layout, TraceExponent};
        use binary_jolt_verifier::{
            admission::bounds::MAX_FRONTEND_MEMBERS,
            bitz::bigint::BigintHeader,
            error::ProofDecodeError,
            key::FamilyEntry,
            statement::{CheckedInputs, Statement},
        };
        use common::jolt_device::{JoltDevice, MemoryConfig, MemoryLayout};

        let preprocessing = release_block_preprocessing()?;
        let meta = preprocessing.program().metadata();
        let shape = ProgramShape::Committed(meta.geometry);
        let layout = Layout::new_with_configuration(
            meta.geometry.log_K_bytecode(),
            25,
            meta.lowest_address,
            meta.profile.configuration(),
        )?;
        // 26472628/5 has ten X classes, M, one Keccak partition and both straddles.
        let cut_exponents: Vec<u8> = FamilyEntry::exponent_slots(&meta.families)
            .map(|(entry, slot)| match FamilyKind::from_code(entry.kind) {
                Some(FamilyKind::StraddleLoad) => 16,
                Some(FamilyKind::StraddleStore) => 17,
                Some(FamilyKind::Keccak) if slot == 1 => 15,
                _ => 0,
            })
            .collect();
        let cut_26472628_5 = FamilyDescriptor::new(&layout, 26, &meta.families, &cut_exponents)?
            .with_bigint_counts(
                &preprocessing,
                &BigintHeader {
                    counts: [68_026, 28, 224, 28, 4260, 2, 2, 1, 124_177, 11],
                    integer_counts: [220_450, 0, 0, 122_523, 0, 9648, 0, 3, 0, 0, 0, 0, 0],
                },
                Some(Role::Middle),
            )?;
        let cap_122 = IntegerBridgeCapacity::for_families(&cut_26472628_5)?;
        assert_eq!(MAX_FRONTEND_MEMBERS, 144);
        assert_eq!(cap_122.hosted.bytecode, 96);
        assert!(cap_122.hosted.total() <= 122);
        IntegerBridgeCapacity::check_staged_frontend(shape, &cut_26472628_5, Role::Middle)?;

        // Synthetic all-positive 10-class + full family occupancy exercises staged frontend
        // validation against the verifier's MAX_FRONTEND_MEMBERS ceiling.
        let full_exponents: Vec<u8> = FamilyEntry::exponent_slots(&meta.families)
            .map(|(entry, slot)| match FamilyKind::from_code(entry.kind) {
                Some(FamilyKind::StraddleLoad) => 16,
                Some(FamilyKind::StraddleStore) => 17,
                Some(FamilyKind::Keccak) if slot == 1 => 15,
                Some(FamilyKind::Keccak) => 10,
                Some(FamilyKind::GfMultiply | FamilyKind::CarrylessMultiply) => entry.n_min() + 2,
                _ => 0,
            })
            .collect();
        let ten_class = FamilyDescriptor::new(&layout, 26, &meta.families, &full_exponents)?
            .with_bigint_counts(
                &preprocessing,
                &BigintHeader {
                    counts: [68_026, 28, 224, 28, 4260, 2, 2, 1, 124_177, 11],
                    integer_counts: [220_450, 1, 1, 122_523, 1, 9648, 1, 3, 1, 1, 1, 1, 1],
                },
                Some(Role::Middle),
            )?;
        let cap_ten = IntegerBridgeCapacity::for_families(&ten_class)?;
        assert!(cap_ten.hosted.bytecode > cap_122.hosted.bytecode);
        assert!(cap_ten.hosted.total() <= MAX_FRONTEND_MEMBERS);
        IntegerBridgeCapacity::check_staged_frontend(shape, &ten_class, Role::Middle)?;

        // Exceeding MAX_FRONTEND_MEMBERS must fail wire resource admission with ProofDecodeError::Dimensions.
        let memory = MemoryConfig {
            max_input_size: 0,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 32 << 20,
            max_output_size: 80,
            stack_size: 32 << 20,
            heap_size: 1536 << 20,
            program_size: Some(8_u64 << meta.geometry.log_image_words()),
        };
        let mut device = JoltDevice::new(&memory);
        device.memory_layout = MemoryLayout::try_new(&memory)?;
        let statement = Statement {
            continuation: None,
            device,
        };
        let checked = CheckedInputs::of_statement(
            &preprocessing,
            &statement,
            TraceExponent::literal::<26>(),
            25,
            meta.entry_pc,
        )?;
        let over_cap = Hosting::from_integer_schedule(
            &[(RoundBatch::Bytecode, &[2][..]); MAX_FRONTEND_MEMBERS],
            &[],
        );
        let rejected = proof::check_frontend(&checked, &over_cap);
        assert!(matches!(
            rejected,
            Err(BinaryJoltVerifierError::ProofDecode(
                ProofDecodeError::Dimensions
            ))
        ));
        Ok(())
    }

    // keep: (c) straddle prefix sizing bounds every live rebind and includes T26 bucket fields.
    #[test]
    fn straddle_bridge_bounds_rebinds_and_t26_buckets() -> Result<(), Box<dyn Error>> {
        use binary_jolt_arith::family::capacity::{RecordEntries, RecordEntry, RecordType};
        use binary_jolt_arith::{Addon, Configuration, Layout};
        use binary_jolt_verifier::key::FamilyEntry;

        let config = Configuration::RV64I.with(Addon::Zicclsm);
        let layout = Layout::new_with_configuration(4, 10, 0, config)?;
        let entries = FamilyEntry::of(config);
        // Exponent 4 -> capacity 8 -> tile_charge(8) = 3 (achieved at live = 7, > 1 at live = 8).
        let exponents = FamilyEntry::exponent_slots(&entries)
            .map(|(entry, _)| match FamilyKind::from_code(entry.kind) {
                Some(FamilyKind::StraddleLoad | FamilyKind::StraddleStore) => 4,
                _ => 0,
            })
            .collect::<Vec<_>>();
        let families = FamilyDescriptor::new(&layout, 10, &entries, &exponents)?;
        let cap = IntegerBridgeCapacity::for_families(&families)?;
        assert_eq!(cap.prefix_members, 4);
        assert_eq!(cap.prefix_pairs, 3 * (tile_charge(8) as usize * 2));
        assert!(cap.projection.is_none());
        assert_eq!(cap.hosted_cycles.len(), 1);
        assert_eq!(cap.hosted_cycles[0].columns, 2);
        assert_eq!(cap.hosted_cycles[0].wire_fields, 2);

        // Zero-live rebind keeps 2 members per occupied family; worst-case rebind fits within pairs.
        let records = RecordEntries::new([
            RecordEntry::new(RecordType::StraddleLoad(0), 8, Some(7))?,
            RecordEntry::new(RecordType::StraddleStore(0), 8, Some(0))?,
        ])?;
        let live_tiles = records.class_tiles(FamilyKind::StraddleLoad)?.tiles().len()
            + records
                .class_tiles(FamilyKind::StraddleStore)?
                .tiles()
                .len();
        assert_eq!(live_tiles, 3);
        assert!(3 * live_tiles <= cap.prefix_pairs);

        // T26 straddles above the 2^20 bucket threshold include bucket_fields in input_fields.
        let t26_layout = Layout::new_with_configuration(16, 25, 0, config)?;
        let t26_exponents = FamilyEntry::exponent_slots(&entries)
            .map(|(entry, _)| match FamilyKind::from_code(entry.kind) {
                Some(FamilyKind::StraddleLoad | FamilyKind::StraddleStore) => 22,
                _ => 0,
            })
            .collect::<Vec<_>>();
        let t26_families = FamilyDescriptor::new(&t26_layout, 26, &entries, &t26_exponents)?;
        let t26_cap = IntegerBridgeCapacity::for_families(&t26_families)?;
        let per_family_cap = 1_usize << 21;
        let expected_buckets = HostedCyclesCapacity::bucket_fields(1 << 26, per_family_cap);
        assert_eq!(expected_buckets, 65_537);
        assert_eq!(
            t26_cap.hosted_cycles[0].input_fields,
            3 + 8 * 256 + 2 * (2 * packed_weights(per_family_cap) + expected_buckets + 3)
        );
        Ok(())
    }
}
