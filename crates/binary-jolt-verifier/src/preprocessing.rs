//! The verifier's program view and scheme setup. A public program retains its
//! encoded bytecode rows and image; a committed key retains no program rows.

use crate::hash_suite::{HashSuite, SuiteHasher};
use crate::statement::{BigintNativePlacement, ShapePlans};
use binary_jolt_arith::Layout;
use std::sync::Arc;

use crate::{
    admission::descriptor::{
        admission::Admission, contains, ContinuationPolicy, DescriptorDigest, DomainError,
        RegistrationDescriptor,
    },
    bitz::{
        bigint::BigintHeader,
        piop::{BigintCounts, RecordCounts},
    },
    commitment::BitsCommitmentScheme,
    continuation::Continuation,
    error::BinaryJoltVerifierError,
    key::ProgramKey,
    points::PointsError,
    program::{Isa, MachineConfig, Program, PublicProgram},
    public::routes::RouteTensors,
    statement::{GeneratedIntegerEntry, Statement, TraceExponent},
};

enum IntegerSchedules {
    Optional(&'static [GeneratedIntegerEntry]),
    RequiredCounts {
        counts: RecordCounts,
        exponents: u64,
    },
}

/// The largest trace exponent of an uncertified experimental continuation profile.
#[cfg(any(test, feature = "test-utils"))]
const EXPERIMENTAL_TRACE_MAX: u8 = 26;

#[cfg(any(test, feature = "test-utils"))]
use crate::continuation::CHUNK_LOG_RAM_MAX;

/// A trusted program view and scheme setup.
pub struct VerifierPreprocessing<S: BitsCommitmentScheme> {
    program: Program<S>,
    scheme: S::VerifierSetup,
    integer_schedules: IntegerSchedules,
    pub(crate) bigint_native_placement: BigintNativePlacement,
    pub(crate) shape_plans: ShapePlans,
    descriptor: Option<DescriptorDigest>,
    admission: Admission,
    registration: Result<(), DomainError>,
}

impl<S: BitsCommitmentScheme> VerifierPreprocessing<S> {
    /// Retains a program the verifier decoded itself. A public program has
    /// no descriptor until `with_descriptor` selects one.
    pub fn public(
        program: impl Into<Arc<PublicProgram>>,
        scheme: S::VerifierSetup,
        admission: &Admission,
    ) -> Self {
        Self::with_program(Program::Public(program.into()), scheme, admission)
    }

    /// Retains a key derived locally or obtained from the trusted preprocessing pipeline.
    pub fn committed(
        key: impl Into<Arc<ProgramKey<S>>>,
        scheme: S::VerifierSetup,
        admission: &Admission,
    ) -> Self {
        Self::with_program(Program::Committed(key.into()), scheme, admission)
    }

    fn with_program(program: Program<S>, scheme: S::VerifierSetup, admission: &Admission) -> Self {
        let descriptor = program.key().map(|key| key.descriptor_digest());
        let mut preprocessing = Self {
            program,
            scheme,
            integer_schedules: IntegerSchedules::Optional(&[]),
            bigint_native_placement: BigintNativePlacement::default(),
            shape_plans: ShapePlans::default(),
            descriptor,
            admission: admission.clone(),
            registration: Ok(()),
        };
        if let Some(digest) = descriptor {
            preprocessing.registration = preprocessing.admit(digest);
        }
        preprocessing
    }

    fn admit(&self, digest: DescriptorDigest) -> Result<(), DomainError> {
        let row = self.admission.resolve_row(&digest)?;
        row.validate_metadata::<S>(self.program.metadata(), self.program.mode())?;
        if self
            .key()
            .is_some_and(|key| key.hash_suite() != row.hash_suite())
        {
            return Err(DomainError::Context("hash suite"));
        }
        Ok(())
    }

    /// The digest hash of every digest this view's proofs bind: the admitted row's
    /// suite, else the key's, else SHA3-256 for a pending public program.
    pub fn hash_suite(&self) -> HashSuite {
        match (self.registration(), self.key()) {
            (Ok(Some(row)), _) => row.hash_suite(),
            (_, Some(key)) => key.hash_suite(),
            (_, None) => HashSuite::Sha3_256,
        }
    }

    /// The admission this view was built under.
    pub fn admission(&self) -> &Admission {
        &self.admission
    }

    /// Reuses canonical Single schedules embedded by the trusted image build.
    /// Headers without an exact match use canonical admission.
    pub fn with_generated_integer_table(
        mut self,
        entries: &'static [GeneratedIntegerEntry],
    ) -> Self {
        self.integer_schedules = IntegerSchedules::Optional(entries);
        self
    }

    pub(crate) fn generated_integer_table(&self) -> &'static [GeneratedIntegerEntry] {
        match self.integer_schedules {
            IntegerSchedules::Optional(entries) => entries,
            IntegerSchedules::RequiredCounts { .. } => &[],
        }
    }

    /// Bind the counts and trace size independently observed by host replay.
    pub fn with_required_scoped_node_counts(
        mut self,
        counts: RecordCounts,
        exponents: u64,
    ) -> Self {
        self.integer_schedules = IntegerSchedules::RequiredCounts { counts, exponents };
        self
    }

    pub(crate) fn check_bigint_single(
        &self,
        row: &RegistrationDescriptor,
        statement: &Statement,
        log_T: TraceExponent,
        header: &BigintHeader,
        advised: bool,
    ) -> Result<(), BinaryJoltVerifierError> {
        if !row.is_advised_single() {
            return Ok(());
        }
        if !advised || statement.continuation.is_some() || header.counts != BigintCounts::default()
        {
            return Err(BinaryJoltVerifierError::InvalidHeader(
                DomainError::Context("canonical node shape"),
            ));
        }
        let counts = &header.integer_counts;
        if let IntegerSchedules::RequiredCounts {
            counts: expected,
            exponents: allowed,
        } = &self.integer_schedules
        {
            if counts != expected || !contains(*allowed, usize::from(log_T.get())) {
                return Err(BinaryJoltVerifierError::InvalidHeader(
                    DomainError::Context("canonical node shape"),
                ));
            }
        }
        Ok(())
    }

    /// Selects the expected descriptor explicitly for either public or committed mode.
    /// A committed key must carry this same identity; no geometry selects a row.
    pub fn with_descriptor(mut self, digest: DescriptorDigest) -> Result<Self, DomainError> {
        self.admit(digest)?;
        if self
            .key()
            .is_some_and(|key| key.descriptor_digest() != digest)
        {
            return Err(DomainError::Context("key registration"));
        }
        self.descriptor = Some(digest);
        self.registration = Ok(());
        Ok(self)
    }

    /// Public preprocessing must select a descriptor before checking a proof.
    pub fn integer_registration(&self) -> Result<Option<&RegistrationDescriptor>, DomainError> {
        if self.descriptor.is_none() {
            return Err(DomainError::NotAdmitted);
        }
        self.registration()
    }

    /// The row admitted for the key's descriptor at construction, if any.
    pub fn registration(&self) -> Result<Option<&RegistrationDescriptor>, DomainError> {
        self.registration.clone()?;
        Ok(self.descriptor.map(|_| self.admission.selected_row()))
    }

    /// Whether the admitted row requires the advised envelope.
    pub(crate) fn requires_advice_envelope(&self) -> bool {
        self.registration()
            .is_ok_and(|row| row.is_some_and(RegistrationDescriptor::requires_advice_envelope))
    }

    /// Checks the integer row and, for a chunk, its profile before reading the proof body.
    pub fn admit_default_integer_route(
        &self,
        statement: &Statement,
        log_T: TraceExponent,
    ) -> Result<(), BinaryJoltVerifierError> {
        let row = self.integer_registration()?;
        crate::proof::check_trace_exponent(log_T, row)?;
        statement.check_cycles(log_T)?;
        self.check_default_integer_continuation_with_registration(statement, log_T, row)
    }

    pub(crate) fn check_default_integer_continuation_with_registration(
        &self,
        statement: &Statement,
        log_T: TraceExponent,
        row: Option<&RegistrationDescriptor>,
    ) -> Result<(), BinaryJoltVerifierError> {
        let configuration = self.program.metadata().profile.configuration();
        if (configuration.m() || configuration.xbigint())
            && statement.continuation.is_some()
            && !self.has_continuation_profile(
                (log_T.get(), None),
                Self::snapshot_bits(statement.continuation.as_ref()),
                None,
                1,
                row,
            )
        {
            return Err(BinaryJoltVerifierError::ContinuationUncertified);
        }
        Ok(())
    }

    pub fn descriptor_digest(&self) -> Option<DescriptorDigest> {
        self.descriptor
    }

    /// Program and registration binding for adjacent chunk certificates.
    pub fn snapshot_key_digest(&self) -> [u8; 32] {
        let program = *self.program().binding_digest();
        let Some(descriptor) = self.descriptor else {
            return program;
        };
        let mut hash = SuiteHasher::new(self.hash_suite());
        hash.update(b"binary-jolt/snapshot-registration/v1\0");
        hash.update(descriptor.0);
        hash.update(program);
        hash.finalize()
    }

    #[cfg(test)]
    pub(crate) fn admit_continuation(
        &self,
        log_T: u8,
        log_K_ram: u8,
        n_max: u32,
    ) -> Result<(), BinaryJoltVerifierError> {
        self.admit_continuation_with_registration(log_T, log_K_ram, n_max, self.registration()?)
    }

    pub(crate) fn admit_continuation_with_registration(
        &self,
        log_T: u8,
        log_K_ram: u8,
        n_max: u32,
        row: Option<&RegistrationDescriptor>,
    ) -> Result<(), BinaryJoltVerifierError> {
        self.check_continuation_profile((log_T, Some(log_K_ram)), None, None, n_max, row)
    }

    pub(crate) fn check_continuation_profile(
        &self,
        dimensions: (u8, Option<u8>),
        chunk: Option<&Continuation>,
        family_exponents: Option<&[u8]>,
        n_max: u32,
        row: Option<&RegistrationDescriptor>,
    ) -> Result<(), BinaryJoltVerifierError> {
        self.check_continuation_edge(
            dimensions,
            Self::snapshot_bits(chunk),
            family_exponents,
            n_max,
            row,
        )
    }

    fn snapshot_bits(chunk: Option<&Continuation>) -> [Option<u8>; 2] {
        [
            chunk.and_then(Continuation::snapshot_in),
            chunk.and_then(Continuation::snapshot_out),
        ]
        .map(|snapshot| snapshot.map(|s| s.n()))
    }

    /// Preflight a cut before the prover has committed the outgoing snapshot.
    pub fn check_continuation_edge(
        &self,
        dimensions: (u8, Option<u8>),
        snapshots: [Option<u8>; 2],
        family_exponents: Option<&[u8]>,
        n_max: u32,
        row: Option<&RegistrationDescriptor>,
    ) -> Result<(), BinaryJoltVerifierError> {
        if self.has_continuation_profile(dimensions, snapshots, family_exponents, n_max, row) {
            Ok(())
        } else {
            Err(BinaryJoltVerifierError::ContinuationUncertified)
        }
    }

    fn has_continuation_profile(
        &self,
        (log_T, log_K_ram): (u8, Option<u8>),
        snapshots: [Option<u8>; 2],
        family_exponents: Option<&[u8]>,
        n_max: u32,
        row: Option<&RegistrationDescriptor>,
    ) -> bool {
        let policy = self.admission.policy().continuation;
        if !policy.allows_horizon(n_max) {
            return false;
        }
        if let Some(row) = row.filter(|row| row.uses_joint_continuation_budget()) {
            let fields = row.fields();
            if !matches!(self.registration(), Ok(Some(admitted)) if admitted.digest() == row.digest())
                || !contains(fields.sizes.trace_bits, usize::from(log_T))
                || log_K_ram.is_some_and(|ram| !contains(fields.sizes.ram_bits, usize::from(ram)))
                || row.validate_horizon(n_max).is_err()
            {
                return false;
            }
            return match policy {
                ContinuationPolicy::RequireCertified => row
                    .profile_for(&self.admission, self.program.mode(), log_T)
                    .is_some_and(|profile| {
                        profile.admits(log_K_ram, snapshots, family_exponents, n_max)
                    }),
                ContinuationPolicy::Experimental { .. } => true,
            };
        }
        #[cfg(any(test, feature = "test-utils"))]
        if let ContinuationPolicy::Experimental { chunk_cap } = policy {
            return row.is_none_or(RegistrationDescriptor::permits_chunk_roles)
                && (1..=EXPERIMENTAL_TRACE_MAX).contains(&log_T)
                && log_K_ram.is_none_or(|ram| (5..=CHUNK_LOG_RAM_MAX).contains(&ram))
                && (1..=chunk_cap).contains(&n_max);
        }
        false
    }

    /// The lane route tensors of `layout`, substituted into the configuration's template.
    pub fn route_tensors(
        &self,
        layout: &Layout,
        straddle_load: bool,
    ) -> Result<Arc<RouteTensors>, PointsError> {
        RouteTensors::lane(layout, straddle_load).map(Arc::new)
    }

    /// The program whose digest the proof preamble binds.
    pub fn program(&self) -> &Program<S> {
        &self.program
    }

    /// The program mode of the held view, on the only supported ISA.
    pub fn config(&self) -> MachineConfig {
        MachineConfig {
            program: self.program.mode(),
            isa: Isa::Rv64i,
        }
    }

    /// The committed key, absent for a public program.
    pub fn key(&self) -> Option<&Arc<ProgramKey<S>>> {
        self.program.key()
    }

    /// The setup borrowed by both commitment openings.
    pub fn scheme(&self) -> &S::VerifierSetup {
        &self.scheme
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "fixture construction must succeed")]
mod tests {
    use super::VerifierPreprocessing;
    use crate::admission::{ContinuationPolicy, DescriptorPolicy};
    use crate::{
        admission::descriptor::admission::Admission,
        program::{ProgramMode, PublicProgram},
        whir::WhirBits,
    };
    use binary_jolt_arith::{Bytecode, Configuration, Layout};
    use common::constants::RAM_START_ADDRESS;
    use jolt_program::image::decode::decode_instruction;
    use jolt_riscv::RV64IMAC_JOLT;

    fn jump_program(configuration: Configuration) -> PublicProgram {
        let layout =
            Layout::new_with_configuration(1, 5, RAM_START_ADDRESS - 16, configuration).unwrap();
        let jump = decode_instruction(0x6f, RAM_START_ADDRESS, false, RV64IMAC_JOLT).unwrap();
        let bytecode = Bytecode::preprocess(&[jump], &layout).unwrap();
        PublicProgram::new(&bytecode, vec![(2, 0x6f)], bytecode.pc_base()).unwrap()
    }

    // keep: (e) the release policy refuses uncertified continuations, and an experimental policy bounds them
    #[test]
    fn experimental_profile_is_explicit_and_bounded_at_benchmark_sizes() {
        let view = |continuation| {
            let policy = DescriptorPolicy {
                continuation,
                ..DescriptorPolicy::experimental()
            };
            let program = jump_program(Configuration::RV64I);
            let fixture =
                Admission::chunk_fixture::<WhirBits>(Configuration::RV64I, ProgramMode::Public);
            let row = fixture.selected_row();
            let admission = Admission::admit(policy, &row.encode()).unwrap();
            VerifierPreprocessing::<WhirBits>::public(program, (), &admission)
                .with_descriptor(row.digest())
                .unwrap()
        };
        let release = view(ContinuationPolicy::RequireCertified);
        let experimental = view(ContinuationPolicy::Experimental { chunk_cap: 256 });
        for log_T in [1, 24, 25, 26] {
            for log_K_ram in [5, 31] {
                for n_max in [1, 256] {
                    assert!(release.admit_continuation(log_T, log_K_ram, n_max).is_err());
                    experimental
                        .admit_continuation(log_T, log_K_ram, n_max)
                        .unwrap();
                }
            }
        }
        for (log_T, log_K_ram, n_max) in [
            (0, 5, 1),
            (27, 5, 1),
            (26, 4, 1),
            (26, 32, 1),
            (26, 31, 0),
            (26, 31, 257),
        ] {
            assert!(experimental
                .admit_continuation(log_T, log_K_ram, n_max)
                .is_err());
        }
    }

    // keep: (e) a descriptor rebinds the snapshot digest and keeps the policy's chunk cap
    #[cfg(feature = "test-utils")]
    #[test]
    fn descriptor_chunk_profile_is_explicit_and_bound_to_its_row() {
        use crate::admission::descriptor::rows;
        use crate::error::BinaryJoltVerifierError;
        use binary_jolt_arith::Addon;

        let configuration = Configuration::RV64I.with(Addon::M);
        let row = rows::fixture(configuration, 1).unwrap();
        let policy = DescriptorPolicy {
            continuation: ContinuationPolicy::Experimental { chunk_cap: 8 },
            ..DescriptorPolicy::experimental()
        };
        let admission = Admission::admit(policy, &row.encode()).unwrap();
        let program = jump_program(configuration);
        let preprocessing = VerifierPreprocessing::<WhirBits>::public(program, (), &admission);
        let native_digest = preprocessing.snapshot_key_digest();
        let preprocessing = preprocessing.with_descriptor(row.digest()).unwrap();
        assert_ne!(preprocessing.snapshot_key_digest(), native_digest);
        preprocessing.admit_continuation(10, 5, 2).unwrap();
        assert!(matches!(
            preprocessing.admit_continuation(10, 5, 9),
            Err(BinaryJoltVerifierError::ContinuationUncertified)
        ));
    }

    // keep: (e) a caller's experimental chunk cap refuses a longer horizon on every profile
    #[cfg(feature = "test-utils")]
    #[test]
    fn experimental_chunk_cap_bounds_every_continuation_profile() {
        use crate::admission::descriptor::rows;
        use crate::key::ProgramKey;
        use binary_jolt_arith::Addon;

        let configuration = Configuration::RV64I.with(Addon::M);
        let fixture = rows::fixture(configuration, 1).unwrap();
        let capped = |bytes: &[u8], chunk_cap| {
            let mut policy = DescriptorPolicy::release();
            policy.continuation = ContinuationPolicy::Experimental { chunk_cap };
            let admission = Admission::admit(policy, bytes).unwrap();
            VerifierPreprocessing::<WhirBits>::public(jump_program(configuration), (), &admission)
        };
        for (chunk_cap, admitted) in [(1, false), (2, true)] {
            let preprocessing = capped(&fixture.encode(), chunk_cap);
            let preprocessing = preprocessing.with_descriptor(fixture.digest()).unwrap();
            assert_eq!(preprocessing.admit_continuation(10, 5, 2).is_ok(), admitted);

            let block = rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint)).unwrap();
            let sizes = block.fields().sizes;
            let [trace, ram] = [sizes.trace_bits, sizes.ram_bits]
                .map(|mask| u8::try_from(mask.trailing_zeros()).unwrap());
            let policy = DescriptorPolicy {
                continuation: ContinuationPolicy::Experimental { chunk_cap },
                ..DescriptorPolicy::release()
            };
            let admission = Admission::admit(policy, &block.encode()).unwrap();
            let bytes = include_bytes!("statement/bigint/shapes/block-key.bin");
            let key = ProgramKey::<WhirBits>::from_bytes_descriptor(
                &(),
                block.digest(),
                bytes,
                &admission,
            )
            .unwrap();
            let view = VerifierPreprocessing::committed(key, (), &admission);
            assert_eq!(
                view.admit_continuation_with_registration(trace, ram, 2, Some(&block))
                    .is_ok(),
                admitted
            );
            assert!(preprocessing
                .admit_continuation_with_registration(trace, ram, 1, Some(&block))
                .is_err());
        }
    }

    // keep: (e) both continuation policies enforce the block profile limits
    #[test]
    fn block_profile_limits_apply_under_both_policies() {
        use super::BinaryJoltVerifierError;
        use crate::admission::descriptor::{rows, TEST_CONTINUATIONS};
        use crate::key::ProgramKey;
        use binary_jolt_arith::Addon;
        let configuration = Configuration::ALL_ON.with(Addon::Xbigint);
        let block = rows::scoped_eth_block(configuration).unwrap();
        let release = DescriptorPolicy::release();
        for policy in [release, TEST_CONTINUATIONS] {
            let admission = Admission::admit(policy, &block.encode()).unwrap();
            let key = ProgramKey::<WhirBits>::from_bytes_descriptor(
                &(),
                block.digest(),
                include_bytes!("statement/bigint/shapes/block-key.bin"),
                &admission,
            )
            .unwrap();
            let view = VerifierPreprocessing::committed(key, (), &admission);
            let cap = block.fields().statement_caps.chunk_count_max;
            for (trace, ram, n_max) in [
                (0, 5, 2),
                (27, 5, 2),
                (26, 4, 2),
                (26, 29, 2),
                (26, 28, cap + 1),
            ] {
                assert!(matches!(
                    view.admit_continuation(trace, ram, n_max),
                    Err(BinaryJoltVerifierError::ContinuationUncertified)
                ));
            }
            view.admit_continuation(26, 28, 2).unwrap();
        }
    }
}
