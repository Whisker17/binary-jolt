//! Inputs shared by the CPU and device proving backends.

use super::*;

/// Opaque, non-cloneable handle to device-resident prepared rows and views
/// passed across the prover/device boundary without host `BitsRow` storage.
pub struct ResidentRowHandle {
    payload: Box<dyn Any + Send + Sync>,
}

impl Debug for ResidentRowHandle {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("ResidentRowHandle").finish_non_exhaustive()
    }
}

impl ResidentRowHandle {
    pub fn new<T: Any + Send + Sync + 'static>(payload: T) -> Self {
        Self {
            payload: Box::new(payload),
        }
    }

    pub fn downcast<T: Any + Send + Sync + 'static>(self) -> Result<Box<T>, Self> {
        self.payload
            .downcast::<T>()
            .map_err(|payload| Self { payload })
    }

    pub fn downcast_ref<T: Any + Send + Sync + 'static>(&self) -> Option<&T> {
        self.payload.downcast_ref::<T>()
    }
}

/// The CPU kernel registry that a proof over digit word `D` hands each
/// [`ProvingBackend`] method.
pub type CpuKernels<'a, D> =
    KernelContext<'a, F128, BinaryJoltBackend<F128, D>, BinaryJoltPlane, BinaryProofState<D>>;

/// Admitted cut identity bound to a [`SourceTicket`] and verified by
/// `prepare_resident_cut` before forwarding to any device [`ProvingBackend`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SourceTicketBinding {
    pub suite: HashSuite,
    pub program_digest: [u8; 32],
    pub key_digest: [u8; 32],
    pub descriptor_digest: [u8; 32],
    pub statement_digest: [u8; 32],
    pub role: Role,
    pub log_t: u32,
    pub address_bits: u32,
    pub lowest_address: u64,
    pub committed_sheets: u32,
    pub final_pc: u64,
    pub continuation_t_c: Option<u64>,
    pub snapshot_in_log_words: Option<u8>,
    pub snapshot_out_log_words: Option<u8>,
    pub m_counts: [u64; MOpcode::ALL.len()],
    pub x_counts: BigintCounts,
}

impl SourceTicketBinding {
    /// Derives the canonical ticket binding from verified [`CheckedInputs`].
    pub fn from_checked<S: BitsCommitmentScheme>(
        checked: &CheckedInputs<'_, S>,
    ) -> Result<Self, BinaryJoltProverError> {
        let pp = checked.preprocessing();
        let (program_digest, key_digest) = match pp.program() {
            Program::Public(program) => (*program.digest(), *program.digest()),
            Program::Committed(key) => (*key.program_digest(), *key.digest()),
        };
        let descriptor_digest = pp.descriptor_digest().map_or([0; 32], |d| d.0);
        let statement_digest = statement_digest(checked)
            .map_err(|err| BinaryJoltProverError::Device(Box::new(IoError::other(err))))?;
        let log_t = u32::try_from(checked.log_T()).map_err(|_| {
            BinaryJoltProverError::Device(Box::new(IoError::new(
                ErrorKind::InvalidInput,
                "checked log_T overflows u32",
            )))
        })?;
        let address_bits = u32::try_from(checked.log_K_ram()).map_err(|_| {
            BinaryJoltProverError::Device(Box::new(IoError::new(
                ErrorKind::InvalidInput,
                "checked log_K_ram overflows u32",
            )))
        })?;
        let committed_sheets = u32::try_from(checked.families().placement().committed_sheets())
            .map_err(|_| {
                BinaryJoltProverError::Device(Box::new(IoError::new(
                    ErrorKind::InvalidInput,
                    "checked committed_sheets overflows u32",
                )))
            })?;
        let continuation = checked.statement().continuation.as_ref();
        let continuation_t_c = continuation.and_then(Continuation::t_c);
        let snapshot_in_log_words = continuation
            .and_then(Continuation::snapshot_in)
            .map(SnapshotIdentity::n);
        let snapshot_out_log_words = continuation
            .and_then(Continuation::snapshot_out)
            .map(SnapshotIdentity::n);
        let m_counts = checked
            .families()
            .integer_placement()
            .map_or([0; MOpcode::ALL.len()], |p| *p.counts());
        let x_counts = checked
            .families()
            .bigint_placement()
            .map_or([0; BIGINT_CLASSES], |p| *p.counts());
        Ok(Self {
            suite: pp.hash_suite(),
            program_digest,
            key_digest,
            descriptor_digest,
            statement_digest,
            role: checked.role(),
            log_t,
            address_bits,
            lowest_address: pp.program().metadata().lowest_address,
            committed_sheets,
            final_pc: checked.final_pc(),
            continuation_t_c,
            snapshot_in_log_words,
            snapshot_out_log_words,
            m_counts,
            x_counts,
        })
    }
}

/// Resident source payload that derives its own [`SourceTicketBinding`] so a
/// caller cannot wrap an unrelated resident payload in a forged binding.
pub trait BoundSourcePayload: Any + Send + Sync + 'static {
    fn ticket_binding(&self) -> SourceTicketBinding;
}

/// Opaque, non-cloneable source preparation ticket handed to a device
/// [`ProvingBackend`] without constructing host witness rows.
pub struct SourceTicket {
    binding: SourceTicketBinding,
    payload: Box<dyn Any + Send + Sync>,
}

impl SourceTicket {
    pub fn new<T: BoundSourcePayload>(payload: T) -> Self {
        let binding = payload.ticket_binding();
        Self {
            binding,
            payload: Box::new(payload),
        }
    }

    pub const fn binding(&self) -> SourceTicketBinding {
        self.binding
    }

    /// Downcasts the payload while verifying it still matches the ticket's
    /// bound identity and returning that binding to the backend.
    pub fn downcast_bound<T: BoundSourcePayload>(
        self,
    ) -> Result<(SourceTicketBinding, Box<T>), Self> {
        let binding = self.binding;
        match self.payload.downcast::<T>() {
            Ok(payload) if payload.ticket_binding() == binding => Ok((binding, payload)),
            Ok(payload) => Err(Self { binding, payload }),
            Err(payload) => Err(Self { binding, payload }),
        }
    }
}

impl Debug for SourceTicket {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        f.debug_struct("SourceTicket").finish_non_exhaustive()
    }
}

/// The committed trace rows after ingress, typed by where they reside.
pub enum TraceRows<'a, R = ()> {
    /// Exactly the `2^log_rows` packed rows the commit reads, in host memory.
    Host(&'a Arc<[BitsRow]>),
    /// The same rows after a device backend's ingress copied them into its
    /// device memory, carrying the backend's residency token alongside the
    /// host rows kept for CPU stages.
    Resident {
        host: &'a Arc<[BitsRow]>,
        resident: R,
    },
}

impl<'a, R> TraceRows<'a, R> {
    /// The host rows, which every variant keeps.
    pub fn host(&self) -> &'a Arc<[BitsRow]> {
        match self {
            Self::Host(rows) | Self::Resident { host: rows, .. } => rows,
        }
    }
}

/// The checked geometry of one trace commit, shared by every backend.
pub struct TraceCommit<'a, S: BitsCommitmentProver> {
    pub setup: &'a S::ProverSetup,
    pub suite: HashSuite,
    pub parameters: &'a S::TraceParameters,
    pub geometry: BitsGeometry,
    pub trace_opening: TraceOpening,
}

/// The two openings the trace oracle answers: the trace alone for a public
/// program, or the trace with the program's static faces when it is committed.
pub enum TraceOpeningRequest<'a, 'q, S: BitsCommitmentProver> {
    Public(&'a BitsOpening<'q>),
    Committed {
        trace: &'a BitsOpening<'q>,
        static_state: &'a S::StaticProverState,
        statics: &'a StaticOpening<'q>,
    },
}

/// Trace and upstream claims for the memory read checks.
pub struct MemoryReadInputs<'a> {
    #[cfg(not(target_os = "zkvm"))]
    pub port_prefix: Option<&'a OwnedPortPrefix>,
    pub witness: BinaryWitnessView<'a>,
    pub router_slots: &'a RouterSlotsBatchOutput,
    pub router_cycles: &'a RouterCyclesBatchOutput,
    pub memory: Option<RamMemoryRead<F128>>,
}

/// Trace, upstream claims, and continuation inputs for the memory value checks.
pub struct MemoryValueInputs<'a> {
    pub witness: BinaryWitnessView<'a>,
    pub router_slots: &'a RouterSlotsBatchOutput,
    pub memory_read: &'a MemoryReadBatchOutput,
    pub memory_image: Option<&'a MemoryImageBatchOutput>,
    pub snapshots: &'a SnapshotEvaluations,
    pub advice: AdvisedRam,
}

/// Trace and upstream claims for bytecode address reduction.
pub struct MemoryBytecodeInputs<'a> {
    pub witness: BinaryWitnessView<'a>,
    pub router_slots: &'a RouterSlotsBatchOutput,
    pub router_cycles: &'a RouterCyclesBatchOutput,
    pub memory_read: &'a MemoryReadBatchOutput,
    pub memory_value: &'a MemoryValueBatchOutput,
    pub bigint_lanes: Option<BigintLaneClaims>,
}

/// Trace and upstream claims for the terminal cycle reduction.
pub struct ReduceCyclesInputs<'a> {
    pub witness: BinaryWitnessView<'a>,
    pub router_slots: &'a RouterSlotsBatchOutput,
    pub router_cycles: &'a RouterCyclesBatchOutput,
    pub memory_read: &'a MemoryReadBatchOutput,
    pub memory_value: &'a MemoryValueBatchOutput,
    pub memory_bytecode: &'a MemoryBytecodeBatchOutput,
    pub bridge: Option<BitsColumnClaim<F128>>,
}

/// Scoped chain and vector cursor access for shared BitZ/Keccak ticks.
#[cfg(not(target_os = "zkvm"))]
pub(crate) trait SharedChainAccess {
    fn has_shared_ticks(&self) -> bool;

    fn with_chain(
        &mut self,
        run: &mut dyn FnMut(
            &mut KeccakChain<'_>,
            &mut VectorProver,
        ) -> Result<IntegerRun, BinaryJoltProverError>,
    ) -> Result<IntegerRun, BinaryJoltProverError>;
}

#[cfg(not(target_os = "zkvm"))]
impl SharedChainAccess for (&mut KeccakChain<'_>, &mut VectorProver) {
    fn has_shared_ticks(&self) -> bool {
        self.0.has_shared_ticks()
    }

    fn with_chain(
        &mut self,
        run: &mut dyn FnMut(
            &mut KeccakChain<'_>,
            &mut VectorProver,
        ) -> Result<IntegerRun, BinaryJoltProverError>,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        run(self.0, self.1)
    }
}

/// Witness source carried by [`SharedBitzAdapter`].
#[cfg(not(target_os = "zkvm"))]
#[non_exhaustive]
pub enum SharedBitzSource<'a> {
    Prepared(&'a IntegerSlot),
    Bigint {
        rows: &'a [BigintRows],
        witness: &'a BinaryJoltWitness,
    },
    /// Device-resident prepared source without host witness tables.
    Resident(&'a ResidentRowHandle),
}

/// Scoped adapter pairing an arithmetic source with an optional shared-tick
/// Keccak chain and protected vector cursor.
#[cfg(not(target_os = "zkvm"))]
pub struct SharedBitzAdapter<'a> {
    source: SharedBitzSource<'a>,
    chain: Option<&'a mut dyn SharedChainAccess>,
}

#[cfg(not(target_os = "zkvm"))]
impl<'a> SharedBitzAdapter<'a> {
    pub(crate) fn new(
        source: SharedBitzSource<'a>,
        chain: Option<&'a mut dyn SharedChainAccess>,
    ) -> Self {
        Self { source, chain }
    }

    /// Constructs a resident-source adapter with no host witness tables.
    pub fn resident(handle: &'a ResidentRowHandle) -> Self {
        Self {
            source: SharedBitzSource::Resident(handle),
            chain: None,
        }
    }

    pub fn source(&self) -> &SharedBitzSource<'a> {
        &self.source
    }

    pub fn resident_handle(&self) -> Option<&'a ResidentRowHandle> {
        match self.source {
            SharedBitzSource::Resident(handle) => Some(handle),
            SharedBitzSource::Prepared(_) | SharedBitzSource::Bigint { .. } => None,
        }
    }

    pub fn has_shared_ticks(&self) -> bool {
        self.chain
            .as_ref()
            .is_some_and(|chain| chain.has_shared_ticks())
    }

    /// Runs a device-resident BitZ closure inside this adapter's shared-Keccak
    /// ticked envelope (`prove_ticked_resident`), exposing the live
    /// [`SharedKeccakDriver`] in verifier tick order.
    pub fn with_shared_keccak<T: PreparedTranscript>(
        self,
        transcript: &mut T,
        prove: impl FnOnce(
            &mut T,
            &mut VectorProver,
            Option<&mut dyn SharedKeccakDriver>,
        ) -> Result<IntegerRun, BinaryJoltProverError>,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        let Some(chain) = self.chain else {
            return Err(BinaryJoltProverError::Device(Box::new(IoError::new(
                ErrorKind::InvalidInput,
                "shared Keccak adapter carries no chain",
            ))));
        };
        let mut prove = Some(prove);
        chain.with_chain(&mut |keccak, vectors| {
            let prove = prove.take().ok_or_else(shape)?;
            keccak.prove_ticked_resident_deferred(
                (transcript, vectors),
                |transcript, vectors, driver| prove(transcript, vectors, Some(driver)),
            )
        })
    }

    /// Unwraps the host source and optional chain cursor for the CPU oracle.
    /// Refuses resident handles with a typed error rather than synthesizing host state.
    pub(crate) fn prove_cpu<S: BitsCommitmentScheme, T: PreparedTranscript>(
        self,
        checked: &CheckedInputs<'_, S>,
        proving: &(impl ProvingBackend + ?Sized),
        transcript: &mut T,
        mut wire: Option<&mut Output>,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        match (self.source, self.chain) {
            (SharedBitzSource::Resident(_), _) => {
                Err(BinaryJoltProverError::Device(Box::new(IoError::new(
                    ErrorKind::Unsupported,
                    "CPU backend cannot prove a resident BitZ handle",
                ))))
            }
            (SharedBitzSource::Prepared(slot), Some(chain)) => {
                let prepared = checked.prepared_integer()?;
                chain.with_chain(&mut |keccak, vectors| {
                    IntegerRun::prove_with_backend_stream(
                        slot,
                        prepared,
                        proving,
                        transcript,
                        wire.as_deref_mut(),
                        Some((keccak, vectors)),
                    )
                })
            }
            (SharedBitzSource::Prepared(slot), None) => IntegerRun::prove_with_backend_stream(
                slot,
                checked.prepared_integer()?,
                proving,
                transcript,
                wire,
                None,
            ),
            (SharedBitzSource::Bigint { rows, witness }, Some(chain)) => {
                let rows: &[BigintRows; BIGINT_CLASSES] = rows.try_into().map_err(|_| shape())?;
                chain.with_chain(&mut |keccak, vectors| {
                    IntegerRun::prove_bigint_with_backend_stream(
                        checked,
                        rows,
                        witness,
                        proving,
                        transcript,
                        wire.as_deref_mut(),
                        Some((keccak, vectors)),
                    )
                })
            }
            (SharedBitzSource::Bigint { rows, witness }, None) => {
                let rows = rows.try_into().map_err(|_| shape())?;
                IntegerRun::prove_bigint_with_backend_stream(
                    checked, rows, witness, proving, transcript, wire, None,
                )
            }
        }
    }
}

/// Witness inputs for the arithmetic front. The checked descriptor supplies
/// the schedule and table geometry for the selected input.
#[non_exhaustive]
pub enum BitzInput<'a> {
    /// Prepared native integer records, possibly empty.
    /// Read the plan and layout from [`CheckedInputs::prepared_integer`].
    Prepared(&'a IntegerSlot),
    /// Packed bigint rows by descriptor class, with the native records from the same trace.
    /// Read the plan and layout from [`CheckedInputs::bigint_plan`] and
    /// [`CheckedInputs::bigint_layout`].
    Bigint {
        rows: &'a [BigintRows],
        witness: &'a BinaryJoltWitness,
    },
    /// Scoped front input carrying either a host source with an optional shared
    /// Keccak chain cursor or a device-resident [`ResidentRowHandle`].
    #[cfg(not(target_os = "zkvm"))]
    Shared(SharedBitzAdapter<'a>),
}
