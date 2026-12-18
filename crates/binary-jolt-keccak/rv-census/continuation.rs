//! The pinned guest verifies one advised chunk and the seam to its predecessor.

use crate::envelope;
#[cfg(all(feature = "host", feature = "host-test-utils"))]
pub mod export;
#[cfg(any(not(target_os = "zkvm"), feature = "node"))]
pub mod group;
pub mod request;

#[cfg(any(test, feature = "host-test-utils"))]
use binary_jolt_verifier::admission::descriptor::rows;
use binary_jolt_verifier::{
    admission::{
        descriptor::{DescriptorDigest, RegistrationDescriptor},
        Admission, DescriptorPolicy,
    },
    advice::{AdvicePolicy, CheckedAdvisedExecution},
    continuation::Role,
    key::{registered_key_prefix, ProgramKey},
    preprocessing::VerifierPreprocessing,
    proof::{check_registered_execution_prefix_for, check_trace_exponent},
    snapshot::{verify_certificate, SnapshotCertificate, SnapshotContext},
    statement::{CheckedInputs, PinnedIntegerRecipe, Statement},
    transcript::Identity,
    verifier::{verify, VerifiedChunk, VerifyRequest},
    whir::WhirBits,
};
use core::convert::Infallible;
use request::PortRef;

pub use request::Request;
#[cfg(target_os = "zkvm")]
pub use request::CONTEXT_MISMATCH;
pub const PORT_DIGEST_WORD: usize = 8;

#[cfg(feature = "host")]
pub fn chunk_directory(index: usize) -> String {
    format!("chunk-{index}")
}

pub(crate) const ADMISSION_FAILED: u64 = 74;
const DECODE_FAILED: u64 = 75;
const VERIFY_FAILED: u64 = 76;
const CERTIFICATE_DECODE_FAILED: u64 = 77;
const SEAM_FAILED: u64 = 78;
const EXPORT_FAILED: u64 = 79;
const PORT_LABEL: &[u8] = b"binary-jolt/pinned-continuation-port/v1";

#[derive(Clone, Copy)]
pub enum Phase {
    Decode = 1,
    Verify = 2,
    SeamDecode = 3,
    SeamVerify = 4,
    Export = 5,
}

/// A request's matched pinned shape. Matching runs before key replay; the recipe
/// and its arithmetic are built only when the proof body is decoded.
pub trait PinnedSelection {
    fn recipe(self) -> Result<PinnedIntegerRecipe, u64>;
}

impl PinnedSelection for PinnedIntegerRecipe {
    fn recipe(self) -> Result<Self, u64> {
        Ok(self)
    }
}

impl PinnedSelection for Infallible {
    fn recipe(self) -> Result<PinnedIntegerRecipe, u64> {
        match self {}
    }
}

pub struct Receipt {
    pub port_digest: Option<[u8; 32]>,
}

impl Receipt {
    pub fn encoded_port_digest(&self) -> [u8; 32] {
        self.port_digest.unwrap_or_default()
    }
}

/// The registration a request's key is admitted under and the policy that admits it.
/// The caller picks both, and a refusal under that policy is final.
#[derive(Clone, Copy)]
pub enum KeyRoute<'a> {
    /// The advised benchmark row of the request's configuration under the policy.
    Benchmark(DescriptorPolicy),
    /// The admitted descriptor shared by all base children in a Node frame.
    Framed(&'a Admission),
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum KeySource {
    Benchmark,
    Frame,
}

impl KeyRoute<'_> {
    fn id(self) -> (KeySource, DescriptorPolicy) {
        match self {
            Self::Benchmark(policy) => (KeySource::Benchmark, policy),
            Self::Framed(admission) => (KeySource::Frame, *admission.policy()),
        }
    }
}

pub struct RequestKey<'a> {
    wire: &'a [u8],
    route: (KeySource, DescriptorPolicy),
    row: RegistrationDescriptor,
    preprocessing: VerifierPreprocessing<WhirBits>,
    parameter_set: u8,
}

impl<'a> Request<'a> {
    #[cfg(not(target_os = "zkvm"))]
    pub fn with_admission<T>(
        &self,
        route: KeyRoute<'_>,
        run: impl FnOnce(VerifierPreprocessing<WhirBits>, &CheckedAdvisedExecution) -> T,
    ) -> Result<T, u64> {
        self.with_parameters(
            route,
            |_| Ok(()),
            |(), preprocessing, common, _| run(preprocessing, common),
        )
    }

    /// Runs `select` under the request's admission on `route` before the key is
    /// replayed, then hands its selection to `run` with the checked execution.
    pub fn with_parameters<S, T>(
        &self,
        route: KeyRoute<'_>,
        select: impl FnOnce(&Admission) -> Result<S, u64>,
        run: impl FnOnce(S, VerifierPreprocessing<WhirBits>, &CheckedAdvisedExecution, u8) -> T,
    ) -> Result<T, u64> {
        let descriptor = self.check_proof_prefix()?;
        let (selection, key) = self.load_key(descriptor, route, select)?;
        let common = self.checked_execution(&key)?;
        Ok(run(
            selection,
            key.preprocessing,
            &common,
            key.parameter_set,
        ))
    }

    pub fn with_cached_parameters<T>(
        &self,
        cache: &mut Option<RequestKey<'a>>,
        route: KeyRoute<'_>,
        run: impl FnOnce(&VerifierPreprocessing<WhirBits>, &CheckedAdvisedExecution) -> T,
    ) -> Result<T, u64> {
        let descriptor = self.check_proof_prefix()?;
        let key = match cache {
            Some(key) if key.wire == self.key && route.id() == key.route => {
                if let KeyRoute::Framed(admission) = route {
                    let _ = admission
                        .resolve_row(&descriptor)
                        .map_err(|_| ADMISSION_FAILED)?;
                }
                self.check_row(&key.row, descriptor)?;
                key
            }
            slot => slot.insert(self.load_key(descriptor, route, |_| Ok(()))?.1),
        };
        let common = self.checked_execution(key)?;
        Ok(run(&key.preprocessing, &common))
    }

    fn load_key<S>(
        &self,
        descriptor: DescriptorDigest,
        route: KeyRoute<'_>,
        select: impl FnOnce(&Admission) -> Result<S, u64>,
    ) -> Result<(S, RequestKey<'a>), u64> {
        #[cfg(any(test, feature = "host-test-utils"))]
        let owned;
        let admission = match route {
            #[cfg(any(test, feature = "host-test-utils"))]
            KeyRoute::Benchmark(policy) => {
                let row = rows::continuation_advice_benchmark(self.configuration)
                    .map_err(|_| ADMISSION_FAILED)?;
                owned = Admission::admit(policy, &row.encode()).map_err(|_| ADMISSION_FAILED)?;
                &owned
            }
            #[cfg(not(any(test, feature = "host-test-utils")))]
            KeyRoute::Benchmark(_) => return Err(ADMISSION_FAILED),
            KeyRoute::Framed(admission) => admission,
        };
        let row = admission
            .resolve_row(&descriptor)
            .map_err(|_| ADMISSION_FAILED)?;
        self.check_row(row, descriptor)?;
        let selection = select(admission)?;
        Ok((
            selection,
            self.load_admitted_key(row.clone(), admission, route.id())?,
        ))
    }

    fn load_admitted_key(
        &self,
        row: RegistrationDescriptor,
        admission: &Admission,
        route: (KeySource, DescriptorPolicy),
    ) -> Result<RequestKey<'a>, u64> {
        let parameter_set =
            u8::try_from(row.fields().parameter_set).map_err(|_| ADMISSION_FAILED)?;
        let key = ProgramKey::from_bytes_descriptor(&(), row.digest(), self.key, admission)
            .map_err(|_| ADMISSION_FAILED)?;
        let preprocessing = VerifierPreprocessing::<WhirBits>::committed(key, (), admission);
        Ok(RequestKey {
            wire: self.key,
            route,
            row,
            preprocessing,
            parameter_set,
        })
    }

    fn check_row(
        &self,
        row: &RegistrationDescriptor,
        descriptor: DescriptorDigest,
    ) -> Result<(), u64> {
        check_trace_exponent(self.log_T, Some(row)).map_err(|_| ADMISSION_FAILED)?;
        let fields = row.fields();
        if descriptor != row.digest()
            || self.configuration != fields.configuration
            || self.incoming.as_ref().is_some_and(|port| {
                let allowed = 1_u64.checked_shl(u32::from(port.log_ram));
                allowed.is_none_or(|mask| fields.sizes.ram_bits & mask == 0)
            })
        {
            return Err(ADMISSION_FAILED);
        }
        Ok(())
    }

    fn checked_execution(&self, key: &RequestKey<'_>) -> Result<CheckedAdvisedExecution, u64> {
        self.statement
            .continuation
            .as_ref()
            .ok_or(ADMISSION_FAILED)?
            .check_entry(key.preprocessing.program().metadata().entry_pc)
            .map_err(|_| ADMISSION_FAILED)?;
        let genesis = Statement {
            device: self.statement.device.clone(),
            continuation: None,
        };
        let checked = CheckedInputs::of_advised_genesis(
            &key.preprocessing,
            &genesis,
            self.log_T,
            self.genesis_log_ram,
        )
        .map_err(|_| ADMISSION_FAILED)?;
        CheckedAdvisedExecution::continuation(
            &checked,
            &key.row,
            self.chunk_cap,
            key.parameter_set,
            self.identity.clone(),
        )
        .map_err(|_| ADMISSION_FAILED)
    }

    pub fn check_proof_prefix(&self) -> Result<DescriptorDigest, u64> {
        let (descriptor, _) = registered_key_prefix(self.key).map_err(|_| ADMISSION_FAILED)?;
        let position = self
            .statement
            .continuation
            .as_ref()
            .map_or((Role::Single, 0), |block| (block.role(), block.index()));
        let trace = check_registered_execution_prefix_for(
            self.proof,
            position,
            &self.statement.device.memory_layout,
            self.configuration,
            descriptor,
            AdvicePolicy::Require,
        )
        .map_err(|_| DECODE_FAILED)?;
        if trace != self.log_T {
            return Err(DECODE_FAILED);
        }
        Ok(descriptor)
    }

    pub fn verify_pinned<S: PinnedSelection>(
        &self,
        route: KeyRoute<'_>,
        select: impl FnOnce(&Self, &Admission) -> Result<S, u64>,
        mut phase: impl FnMut(Phase),
    ) -> Result<Receipt, u64> {
        self.with_parameters(
            route,
            |admission| select(self, admission),
            |selection, preprocessing, common, parameter_set| {
                let recipe = selection.recipe()?;
                let log_ram = recipe.shape().log_K_ram;
                let mut decoded = false;
                phase(Phase::Decode);
                let result = verify(
                    VerifyRequest::pinned_chunk(
                        &preprocessing,
                        &self.statement,
                        self.proof,
                        recipe,
                        common,
                    )
                    .on_decoded(|| {
                        decoded = true;
                        phase(Phase::Verify);
                    }),
                );
                let receipt = result.map_err(|_| {
                    if decoded {
                        VERIFY_FAILED
                    } else {
                        DECODE_FAILED
                    }
                })?;
                self.finish(
                    &preprocessing,
                    common,
                    parameter_set,
                    log_ram,
                    &receipt,
                    phase,
                )
            },
        )?
    }

    #[cfg(not(target_os = "zkvm"))]
    pub fn verify_native(&self, route: KeyRoute<'_>) -> Result<Receipt, u64> {
        use binary_jolt_verifier::{proof::inspect, verifier::Chunk};

        self.with_parameters(
            route,
            |_| Ok(()),
            |(), preprocessing, common, parameter_set| {
                let header = inspect(self.proof, &preprocessing, &self.statement)
                    .map_err(|_| DECODE_FAILED)?;
                let receipt = verify(VerifyRequest::chunk_bytes(
                    &preprocessing,
                    &self.statement,
                    self.proof,
                    Chunk(Some(common)),
                ))
                .map_err(|_| VERIFY_FAILED)?;
                self.finish(
                    &preprocessing,
                    common,
                    parameter_set,
                    header.log_K_ram(),
                    &receipt,
                    |_| {},
                )
            },
        )?
    }

    fn finish(
        &self,
        preprocessing: &VerifierPreprocessing<WhirBits>,
        common: &CheckedAdvisedExecution,
        parameter_set: u8,
        log_ram: u8,
        receipt: &VerifiedChunk,
        mut phase: impl FnMut(Phase),
    ) -> Result<Receipt, u64> {
        let block = self.statement.continuation.as_ref().ok_or(EXPORT_FAILED)?;
        let index = block.index();
        let seal = receipt.seal().ok_or(EXPORT_FAILED)?;
        if let Some(predecessor) = self.incoming.as_ref() {
            let input = receipt.request_in().ok_or(SEAM_FAILED)?;
            phase(Phase::SeamDecode);
            let certificate =
                SnapshotCertificate::from_bytes(input.snapshot.n(), predecessor.certificate)
                    .map_err(|_| CERTIFICATE_DECODE_FAILED)?;
            phase(Phase::SeamVerify);
            let context = SnapshotContext {
                identity: Identity::from_preprocessing(preprocessing, parameter_set),
                key_digest: preprocessing.snapshot_key_digest(),
                cut: index,
            };
            verify_certificate(
                &context,
                &predecessor.request,
                input,
                &[predecessor.seal, seal],
                &certificate,
            )
            .map_err(|_| SEAM_FAILED)?;
        }
        phase(Phase::Export);
        let port_digest = if block.has_output() {
            let port = PortRef {
                log_ram,
                exit_pc: block.pc_out().ok_or(EXPORT_FAILED)?,
                registers: block.r_out().ok_or(EXPORT_FAILED)?,
                request: receipt.request_out().ok_or(EXPORT_FAILED)?,
                seal,
            };
            Some(self.port_digest(common, index, &port))
        } else {
            None
        };
        Ok(Receipt { port_digest })
    }

    fn port_digest(
        &self,
        common: &CheckedAdvisedExecution,
        index: u32,
        port: &PortRef,
    ) -> [u8; 32] {
        let mut bytes = PORT_LABEL.to_vec();
        bytes.extend(common.digest());
        bytes.extend(self.chunk_count.to_le_bytes());
        bytes.extend(index.to_le_bytes());
        port.write(&mut bytes);
        common.hash_suite().digest(&bytes)
    }
}
