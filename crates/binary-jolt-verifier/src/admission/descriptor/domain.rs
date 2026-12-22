use super::versions::{
    check_m_capacity, xbigint_single_class_cap, IntegerRecordBudget, MAX_M_RECORDS,
};
use super::{
    contains, DomainError, RecordDomain, RecordKey, RegistrationDescriptor, GF128_SLOT,
    INTEGER_SLOT, KECCAK_SLOT, ZBC_SLOT, ZICCLSM_SLOT,
};
use crate::admission::bounds::CompilationBound;
use crate::admission::Dimensions;
use crate::commitment::BitsCommitmentScheme;
use crate::continuation::{Continuation, Role};
use crate::key::ProgramMetadata;
use crate::program::ProgramMode;
use crate::statement::FamilyDescriptor;
use crate::{bitz::piop::RecordCounts, statement::LOG_T_MAX};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PresentRecords {
    pub log_rows: u8,
    pub real_records: u64,
}

/// One declaration per descriptor record domain, in the descriptor's canonical order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Declaration {
    pub key: RecordKey,
    pub key_log_rows_max: u8,
    pub present: Option<PresentRecords>,
    /// The sponge slot of the Keccak domain.
    pub sponge: Option<PresentRecords>,
}

impl Declaration {
    pub(super) fn slots(&self) -> impl Iterator<Item = PresentRecords> {
        self.present.into_iter().chain(self.sponge)
    }
}

/// Necessary per-chunk scalar capacity bounds from [`RegistrationDescriptor::record_limits`]
/// before joint checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecordLimits {
    /// Necessary scalar bound on each record domain, in descriptor order.
    pub domains: Vec<(RecordKey, u64)>,
    /// Necessary scalar bound on the total of the M classes' capacities.
    pub m_records: u64,
}

impl RecordLimits {
    /// Expands the registered Keccak domain into its two independent cutter tallies.
    pub fn partitioned_domains(&self) -> impl Iterator<Item = (RecordKey, u64)> + '_ {
        self.domains
            .iter()
            .flat_map(|&(key, limit)| key.partitions().map(move |partition| (partition, limit)))
    }
}

const LIVE_CYCLES: &str = "live cycles";

pub(super) fn capacity_name(key: RecordKey) -> &'static str {
    match key.component_slot {
        INTEGER_SLOT if key.is_bigint() => "bigint records",
        INTEGER_SLOT => "M records",
        KECCAK_SLOT => "Keccak records",
        GF128_SLOT => "GF128 records",
        ZBC_SLOT => "Zbc records",
        ZICCLSM_SLOT => "straddle records",
        _ => "records",
    }
}

/// Trusted statement context checked before any per-proof geometry is derived.
pub struct DomainContext<'a> {
    pub dimensions: Dimensions,
    pub mode: ProgramMode,
    pub role: Role,
    pub parameter_set: u16,
    pub metadata: &'a ProgramMetadata,
}

impl RegistrationDescriptor {
    /// Checks static context before static-key parsing or per-proof geometry.
    pub fn validate_metadata<S: BitsCommitmentScheme>(
        &self,
        metadata: &ProgramMetadata,
        mode: ProgramMode,
    ) -> Result<(), DomainError> {
        if S::BACKEND_ID != Some(self.fields.commitment_backend) {
            return Err(DomainError::Context("commitment backend"));
        }
        self.validate_metadata_restrictions(metadata, mode)
    }

    pub(crate) fn validate_metadata_restrictions(
        &self,
        metadata: &ProgramMetadata,
        mode: ProgramMode,
    ) -> Result<(), DomainError> {
        let fields = &self.fields;
        if !super::supported_set(fields) {
            return Err(DomainError::Context("parameter set"));
        }
        if metadata.profile.configuration() != fields.configuration {
            return Err(DomainError::Context("configuration"));
        }
        let mode = match mode {
            ProgramMode::Public => 1,
            ProgramMode::Committed => 2,
        };
        if fields.program_modes & mode == 0 {
            return Err(DomainError::Context("program mode"));
        }
        if metadata.pad_index.is_some() && !self.permits_chunk_roles() {
            return Err(DomainError::Context("continuation scope"));
        }
        for (name, mask, bits) in [
            (
                "bytecode",
                fields.sizes.bytecode_bits,
                metadata.geometry.log_K_bytecode(),
            ),
            (
                "image",
                fields.sizes.image_bits,
                metadata.geometry.log_image_words(),
            ),
            (
                "static rows",
                fields.sizes.static_row_bits,
                metadata.geometry.log_rows(),
            ),
        ] {
            if !contains(mask, bits) {
                return Err(DomainError::Dimension(name));
            }
        }
        Ok(())
    }

    pub(crate) fn validate_dimensions(&self, dimensions: Dimensions) -> Result<(), DomainError> {
        Self::check_trace_exponent(dimensions.trace_bits)?;
        for (name, mask, bits) in [
            (
                "trace",
                self.fields.sizes.trace_bits,
                usize::from(dimensions.trace_bits),
            ),
            (
                "RAM",
                self.fields.sizes.ram_bits,
                usize::from(dimensions.ram_bits),
            ),
            (
                "bytecode",
                self.fields.sizes.bytecode_bits,
                usize::from(dimensions.bytecode_bits),
            ),
        ] {
            if !contains(mask, bits) {
                return Err(DomainError::Dimension(name));
            }
        }
        Ok(())
    }

    pub(super) fn check_trace_exponent(log_T: u8) -> Result<(), DomainError> {
        if log_T > LOG_T_MAX {
            return Err(DomainError::TraceExponentTooLarge { log_T });
        }
        Ok(())
    }

    pub fn validate_context<S: BitsCommitmentScheme>(
        &self,
        context: &DomainContext<'_>,
    ) -> Result<(), DomainError> {
        Self::check_trace_exponent(context.dimensions.trace_bits)?;
        self.validate_metadata::<S>(context.metadata, context.mode)?;
        let fields = &self.fields;
        if context.parameter_set != fields.parameter_set {
            return Err(DomainError::Context("parameter set"));
        }
        if context.role != Role::Single {
            if !self.permits_chunk_roles() {
                return Err(DomainError::Context("continuation scope"));
            }
            Continuation::check_admission(
                fields.configuration,
                context.metadata.pad_index.is_some(),
                context.dimensions.trace_bits,
                context.dimensions.ram_bits,
            )
            .map_err(|_| DomainError::Context("continuation scope"))?;
        }
        let metadata = context.metadata;
        let dimensions = context.dimensions;
        self.validate_dimensions(dimensions)?;
        if metadata.geometry.log_K_bytecode() != usize::from(dimensions.bytecode_bits)
            || metadata.geometry.log_image_words() > usize::from(dimensions.ram_bits)
            || metadata.extent > 1_u64 << dimensions.bytecode_bits
        {
            return Err(DomainError::Context("program metadata"));
        }
        Ok(())
    }

    pub(crate) fn validate_declarations(
        &self,
        declarations: &[Declaration],
        dimensions: Dimensions,
    ) -> Result<[Option<u8>; 2], DomainError> {
        self.validate_declaration_subset(declarations, dimensions, |_| true)
    }

    pub(crate) fn validate_native_declarations(
        &self,
        declarations: &[Declaration],
        dimensions: Dimensions,
    ) -> Result<(), DomainError> {
        self.validate_declaration_subset(declarations, dimensions, |key| {
            key.component_slot != INTEGER_SLOT
        })
        .map(|_| ())
    }

    pub(super) fn validate_declaration_subset(
        &self,
        declarations: &[Declaration],
        dimensions: Dimensions,
        includes: impl Fn(RecordKey) -> bool,
    ) -> Result<[Option<u8>; 2], DomainError> {
        Self::check_trace_exponent(dimensions.trace_bits)?;
        let fields = &self.fields;
        if declarations.len() != fields.record_domains.len() {
            return Err(DomainError::Declarations);
        }
        let mut integer_budget = IntegerRecordBudget::default();
        let mut complete_integer = true;
        let mut keccak_rows = [None; 2];
        for (declaration, domain) in declarations.iter().zip(&fields.record_domains) {
            if declaration.key != domain.key
                || declaration.key_log_rows_max > domain.key_log_rows_max
            {
                return Err(DomainError::Declarations);
            }
            if !includes(domain.key) {
                if domain.key.component_slot == INTEGER_SLOT {
                    complete_integer = false;
                }
                continue;
            }
            let keccak = domain.key.component_slot == KECCAK_SLOT;
            if (!keccak && declaration.sponge.is_some())
                || (!domain.allow_absent
                    && (declaration.present.is_none() || (keccak && declaration.sponge.is_none())))
            {
                return Err(DomainError::Declarations);
            }
            for records in declaration.slots() {
                Self::check_present(
                    domain,
                    declaration.key_log_rows_max,
                    records,
                    dimensions.trace_bits,
                )?;
            }
            if let Some(records) = declaration.present {
                if let Some(ty) = domain.key.record_type() {
                    integer_budget.add_record(ty, records.real_records)?;
                }
            }
            if keccak {
                keccak_rows = [declaration.present, declaration.sponge]
                    .map(|slot| slot.map(|records| records.log_rows));
            }
        }
        if complete_integer {
            integer_budget.check_complete(fields.configuration)?;
        } else {
            integer_budget.check_m_projection()?;
        }
        Ok(keccak_rows)
    }

    /// Checks one present declaration.
    /// `Declarations` marks a malformed or non-canonical declaration, which no honest prover
    /// emits; `Resource` marks a canonical declaration beyond this registration's capacity.
    pub(super) fn check_present(
        domain: &RecordDomain,
        key_log_rows_max: u8,
        records: PresentRecords,
        trace_bits: u8,
    ) -> Result<(), DomainError> {
        let padded = 1_u64
            .checked_shl(u32::from(records.log_rows))
            .ok_or(DomainError::Declarations)?;
        if records.real_records == 0 || records.real_records > padded {
            return Err(DomainError::Declarations);
        }
        let capacity = DomainError::Resource(capacity_name(domain.key));
        if !contains(domain.present_log_rows, usize::from(records.log_rows)) {
            let top = u64::BITS - 1 - domain.present_log_rows.leading_zeros();
            return Err(if u32::from(records.log_rows) > top {
                capacity
            } else {
                DomainError::Declarations
            });
        }
        if records.log_rows > key_log_rows_max || records.real_records > domain.max_real_records {
            return Err(capacity);
        }
        if records.log_rows > trace_bits {
            return Err(DomainError::Resource(LIVE_CYCLES));
        }
        Ok(())
    }

    /// Reachable heights. A partial top table needs only its first reachable capacity.
    #[cfg(feature = "test-utils")]
    pub fn record_exponent_mask(&self, domain: &RecordDomain, trace: u8) -> u64 {
        let Some(top) = domain.max_real_records.checked_next_power_of_two() else {
            return 0;
        };
        domain.present_log_rows & super::exponent_mask(0, trace.min(top.ilog2() as u8))
    }

    /// Necessary per-type scalar bounds before joint checks.
    pub fn record_limits(&self, trace_bits: u8) -> Result<RecordLimits, DomainError> {
        Self::check_trace_exponent(trace_bits)?;
        let cycles = 1_u64 << trace_bits;
        let xbigint = self.fields.configuration.xbigint();
        let domains = self
            .fields
            .record_domains
            .iter()
            .map(|domain| {
                let cap = domain.max_real_records.min(cycles);
                let cap = if xbigint {
                    xbigint_single_class_cap(domain.key, cap)?
                } else {
                    cap
                };
                Ok((domain.key, cap))
            })
            .collect::<Result<Vec<_>, DomainError>>()?;
        Ok(RecordLimits {
            domains,
            m_records: cycles.min(MAX_M_RECORDS),
        })
    }

    /// A non-canonical copy of this row with its tile cap lowered to `limit` and its digest
    /// unchanged, for tests that exercise a compilation refusal. Admission never yields it:
    /// `Admission::admit` recomputes the digest from canonical bytes.
    #[cfg(any(test, feature = "test-utils"))]
    pub fn with_test_tile_cap(&self, limit: u128) -> Self {
        let mut fields = (*self.fields).clone();
        fields.caps.tiles = fields.caps.tiles.min(limit);
        Self::with_route(fields, self.route, self.digest)
    }

    pub(crate) fn validate_resources(
        &self,
        resources: CompilationBound,
    ) -> Result<(), DomainError> {
        for (name, actual, maximum) in [
            ("tiles", resources.tiles, self.fields.caps.tiles),
            (
                "expanded coefficients",
                resources.coefficient_entries,
                self.fields.caps.expanded_coefficients,
            ),
            (
                "pointer reads",
                resources.pointer_read_entries,
                self.fields.caps.pointer_read_entries,
            ),
        ] {
            if actual > maximum {
                return Err(DomainError::Resource(name));
            }
        }
        Ok(())
    }

    /// Checks compiled family geometry against this row's native policy, committed-row
    /// mask and compiler caps. Every input derives from the proof header, so the verifier
    /// classifies a refusal as an invalid header and the continuation prover runs the same
    /// check before it builds a chunk's witness.
    pub fn check_compiled_geometry(&self, families: &FamilyDescriptor) -> Result<(), DomainError> {
        let layout = families.layout();
        let sheets = 1_u64
            .checked_shl(u32::try_from(layout.log_sheets()).map_err(|_| DomainError::Geometry)?)
            .ok_or(DomainError::Geometry)?;
        let native = &self.fields.native_policy;
        if sheets > native.native_sheets_max {
            return Err(DomainError::NativeGeometry);
        }
        for widths in [layout.bytecode_ra(), layout.ram_ra()] {
            if widths.len() > usize::from(native.digit_count_max)
                || widths
                    .iter()
                    .any(|chunk| chunk.bits() > native.digit_width_max)
            {
                return Err(DomainError::NativeGeometry);
            }
        }
        if !contains(
            self.fields.sizes.committed_row_bits,
            families.placement().log_rows(),
        ) {
            return Err(DomainError::Dimension("committed rows"));
        }
        self.validate_resources(
            CompilationBound::staged(families).map_err(|_| DomainError::Geometry)?,
        )
    }
}

#[cfg(test)]
#[path = "limits_tests.rs"]
mod limits_tests;

impl RegistrationDescriptor {
    /// Checks the public opcode populations before P7 or any proof-owned allocation.
    pub(crate) fn validate_integer_counts(
        &self,
        counts: &RecordCounts,
        trace_bits: u8,
    ) -> Result<(), DomainError> {
        use crate::bitz::piop::catalog_counts;
        Self::check_trace_exponent(trace_bits)?;
        if trace_bits == 0 {
            return Err(DomainError::Declarations);
        }
        let trace_rows = 1_u64 << trace_bits;
        let total = counts
            .iter()
            .try_fold(0_u64, |sum, &count| sum.checked_add(count))
            .ok_or(DomainError::Declarations)?;
        if total > trace_rows {
            return Err(DomainError::Resource(LIVE_CYCLES));
        }
        check_m_capacity(total)?;
        let counts = catalog_counts(counts);
        for domain in self
            .fields()
            .record_domains
            .iter()
            .filter(|domain| domain.key.component_slot == INTEGER_SLOT)
        {
            let count = *counts
                .get(usize::from(domain.key.class_id))
                .ok_or(DomainError::Declarations)?;
            if count == 0 {
                if !domain.allow_absent {
                    return Err(DomainError::Declarations);
                }
            } else {
                let log_rows = count
                    .checked_next_power_of_two()
                    .and_then(|padded| u8::try_from(padded.ilog2()).ok())
                    .ok_or(DomainError::Declarations)?;
                let records = PresentRecords {
                    log_rows,
                    real_records: count,
                };
                Self::check_present(domain, domain.key_log_rows_max, records, trace_bits)?;
            }
        }
        Ok(())
    }
}

#[cfg(all(test, feature = "test-utils"))]
mod hosting_tests {
    #![expect(clippy::unwrap_used, reason = "admitted catalogue fixtures")]

    use super::super::rows;
    use super::{Continuation, FamilyDescriptor, RegistrationDescriptor, Role};
    use crate::grinding::PhaseTable;
    use crate::hash_suite::HashSuite;
    use crate::hosting::Hosting;
    use crate::key::FamilyEntry;
    use crate::proof::{geometry_for_role, Schedule};
    use binary_jolt_arith::Layout;
    use std::fmt::Write;

    impl PhaseTable {
        pub(crate) fn hosting_golden_text(&self, hosting: &Hosting, schedule: &Schedule) -> String {
            let widths: Vec<_> = schedule
                .hosts()
                .map(|(host, native)| (host, hosting.widths(host, native).unwrap()))
                .collect();
            // Feat has no pair reads, so an unpaired descriptor keeps feat's text.
            let hosting = format!("{hosting:?}").replace(", pair: false", "");
            format!("{hosting}\n{self:?}\n{widths:?}")
        }
    }

    fn reference_size(mask: u64, exponent: u32) -> usize {
        let lower = mask & (u64::MAX >> (63 - exponent));
        if lower == 0 {
            mask.trailing_zeros() as usize
        } else {
            lower.ilog2() as usize
        }
    }

    fn catalogue_cases(row: &RegistrationDescriptor) -> String {
        let fields = row.fields();
        let sizes = fields.sizes;
        let configuration = fields.configuration;
        let b = reference_size(sizes.bytecode_bits, 20);
        let a = reference_size(sizes.ram_bits, 20);
        let image = (fields.program_modes == 2).then(|| reference_size(sizes.image_bits, 2));
        let layout = Layout::new_with_configuration(b, a, 0, configuration).unwrap();
        let entries = FamilyEntry::of(configuration);
        let mut cases = String::new();
        for t in (1..64).filter(|&t| sizes.trace_bits & (1 << t) != 0) {
            let mut roles = vec![Role::Single];
            if row.permits_chunk_roles()
                && t >= usize::from(Continuation::min_log_trace(configuration))
            {
                roles.extend([Role::First, Role::Middle, Role::Last]);
            }
            for occupied in [false, true] {
                let exponents: Vec<_> = FamilyEntry::exponent_slots(&entries)
                    .map(|(entry, slot)| {
                        let n = entry.n_min();
                        (n + 2)
                            * u8::from(
                                occupied
                                    && slot == 0
                                    && !entry.spec().unwrap().records.is_class_counted()
                                    && t >= usize::from(n) + 6,
                            )
                    })
                    .collect();
                let mut families = FamilyDescriptor::new(&layout, t, &entries, &exponents).unwrap();
                if configuration.m() && !configuration.xbigint() {
                    let counts = std::array::from_fn(|i| u64::from(i == 0 && occupied) * 2);
                    families = families.with_integer_counts(&counts).unwrap();
                }
                let hosting = Hosting::for_staged_descriptor(&families).unwrap();
                for &role in &roles {
                    let table =
                        PhaseTable::hosted_role(t, families.layout(), image, role, &hosting)
                            .unwrap();
                    let schedule = geometry_for_role(
                        t,
                        families.layout(),
                        image,
                        role,
                        hosting.has_pair_reads(),
                    )
                    .unwrap();
                    let digest = HashSuite::Sha3_256
                        .digest(table.hosting_golden_text(&hosting, &schedule).as_bytes());
                    writeln!(cases, "{t}/{b}/{a} {occupied} {role:?} {digest:02x?}").unwrap();
                }
            }
        }
        cases
    }

    // keep: (d) every catalogue row pins hosted members, exact widths and protected phases
    #[test]
    #[expect(
        clippy::print_stdout,
        reason = "opt-in capture of hosted catalogue rows"
    )]
    fn catalogue_hosting_matches_feat() {
        let mut actual = String::new();
        for suite in HashSuite::ALL {
            for (name, row) in rows::catalogue_for_suite(suite.id()).unwrap() {
                let cases = catalogue_cases(&row);
                let fields = row.fields();
                let digest = suite.digest(cases.as_bytes());
                let digest = format!("{digest:02x?}").replace(['[', ']', ',', ' '], "");
                writeln!(
                    actual,
                    "{suite:?} {name} {} {} {} \"{digest}\"",
                    fields.configuration,
                    fields.program_modes,
                    cases.lines().count()
                )
                .unwrap();
            }
        }
        // W2 re-pinned these after moving records and ports into memory
        // hosts. Capture the quoted row lines from this command:
        // PRINT_HOSTING_GOLDEN=1 cargo nextest run --no-capture -p binary-jolt-verifier
        //     --features test-utils --lib -E 'test(=admission::descriptor::domain::hosting_tests::catalogue_hosting_matches_feat)'
        if std::env::var_os("PRINT_HOSTING_GOLDEN").is_some() {
            print!("{actual}");
        }
        let expected = include_str!("../../../tests/fixtures/hosting-feat.golden");
        assert_eq!(actual.lines().count(), expected.lines().count());
        for (actual, expected) in actual.lines().zip(expected.lines()) {
            assert_eq!(actual, expected);
        }
    }
}
