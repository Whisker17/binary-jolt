//! Resident Xbigint prefix, cycle, coverage, class-link, and RAM evaluation over Z2 views.
//! Calls verifier-owned and prover-owned formulas and dispatches numerical reductions to
//! `cuda/device/bigint/`.

use std::fmt::{Debug, Formatter, Result as FmtResult};
use std::sync::{Arc, Mutex, PoisonError, Weak};

use binary_jolt_isa::PortCall;
use binary_jolt_prover::bitz::bridge::{memory_words, PortedProvider};
use binary_jolt_prover::bitz::front::IntegerRun;
use binary_jolt_prover::error::BinaryJoltProverError;
use binary_jolt_prover::family::ResidentBigintSource;
use binary_jolt_prover::prover::bigint::{
    BigintRegistrationProvenance, ResidentBigintBridge, ResidentBigintFinished, ResidentBigintRun,
};
use binary_jolt_prover::stages::hosted::device::{
    BridgeGatherSpec, HostedDeviceSpec, ResidentBigintCycleSpec, ResidentBigintPrefixSpec,
    ResidentBigintRecordSpec,
};
use binary_jolt_prover::stages::hosted::HostedProver;
use binary_jolt_prover::stages::router::cycles::PreparedRouterCycles;
use binary_jolt_prover::state::ProofScope;
use binary_jolt_transcript::schedule::EndState;
use binary_jolt_verifier::bitz::bigint::BigintPlacement;
use binary_jolt_verifier::bitz::bridge::bigint::{
    increment_claim, BigintBridgeProof, BigintCycleValues, RegisteredBigint,
};
use binary_jolt_verifier::bitz::bridge::bigint_record::BigintRecordReduction;
use binary_jolt_verifier::bitz::bridge::claims::{PendingCycleClaim, SourceId};
use binary_jolt_verifier::bitz::bridge::gather::CYCLE_DEGREE;
use binary_jolt_verifier::bitz::bridge::ports::{
    prefix::PortExit, OffsetGather, PortPrefix, PortProvider,
};
use binary_jolt_verifier::bitz::bridge::slots::GATHER_DEGREES;
use binary_jolt_verifier::bitz::bridge::weights::active::port_lane;
use binary_jolt_verifier::bitz::bridge::weights::prefix_mass;
use binary_jolt_verifier::bitz::front::verify_bigint_arithmetic;
use binary_jolt_verifier::bitz::leaves::NormalizedLeaves;
use binary_jolt_verifier::bitz::piop::BigintCounts;
use binary_jolt_verifier::claims::router_cycle::ports::{ClassLinkClaims, PortCells, PortRegister};
use binary_jolt_verifier::commitment::BitsCommitmentScheme;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::grinding::VectorProver;
use binary_jolt_verifier::points::{eq_index, equality_table};
use binary_jolt_verifier::proof::RouterCycleValues;
use binary_jolt_verifier::stages::link::record::RecordRelation;
use binary_jolt_verifier::stages::memory::read::ports::RamMemoryRead;
use binary_jolt_verifier::stages::memory::read::RamPortPlan;
use binary_jolt_verifier::stages::reduce::ports::{
    member_targets, FamilyBound, FamilyDraws, PortFamily,
};
use binary_jolt_verifier::stages::router::cycles::ports::{
    check_port_advice_coverage, ClassLink, ClassLinkDraw,
};
use binary_jolt_verifier::statement::{CheckedInputs, FamilyDescriptor};
use binary_jolt_verifier::transcript::BinaryJoltTranscript;
use jolt_field::{One, Zero, F128};
use jolt_poly::UnivariatePoly;
use jolt_sumcheck::{ProveRounds, SumcheckError};

use super::bytecode::BigintBytecodePlans;
use super::cycles::{
    eval_class_link_target, split_eq_fields, BigintCyclesGroup, BigintCyclesLayout,
    StagedClassLinkSpec, StagedClassSpec, MAX_ROUND_BLOCKS,
};
use super::registration::{BigintRegistrationReceipt, CursorToken, RegistrationGate};
use super::view::ResidentBigintPortView;
use super::{
    dispatch_kernel, launch_prefix_bit_sums, launch_prefix_sums, launch_ram_claims,
    BigintPrefixArgs, BigintPrefixBitSumsArgs, BigintPrefixBitSumsJob, BigintRamClaimsArgs,
    BigintScheduleError, PREFIX_BIT_SUMS_DELTA_FLAG, PREFIX_BIT_SUMS_LEN,
    PREFIX_BIT_SUMS_MAX_BATCH,
};
use crate::backend::{ResidentCycleAttachment, ResidentCycleKind};
use crate::device::schedule::ram::ports::history::HistoryIdentity;
use crate::device::schedule::ram::ports::Prefix;
use crate::device::schedule::router_slots::{validate_gather, ResidentPrefixTables};
use crate::device::schedule::ScheduleError;
use crate::device::{DeviceTable, ProofContext, Shape, TableId};
use crate::CudaSession;

/// Device output of evaluating one Xbigint class's prefix sums at `r_bit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BigintPrefixOutputs {
    pub ordinal: usize,
    pub c_mem: F128,
    pub c_delta: F128,
}

/// Device output of evaluating one Xbigint class's RAM port claims.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BigintRamClaimOutputs {
    pub ordinal: usize,
    pub ra_unfolded: F128,
    pub ra: F128,
    pub wa_r5: F128,
    pub wa_r4: F128,
    pub c_delta: F128,
    pub write_target: F128,
}

/// Evaluates one class's `(c_mem_c, c_{Δ,c})` on device directly from Z2's `headers`,
/// pre-call `old` words (preserving old writer words even on reader/writer alias),
/// writer `deltas`, and Z2's compact `Prefix` packet.
#[expect(
    clippy::too_many_arguments,
    reason = "device context, active identity/invocation binding, Z2 view, prefix packet, and output"
)]
pub fn eval_class_prefix(
    ctx: &ProofContext,
    expected_identity: HistoryIdentity,
    expected_invocation: u64,
    view: &ResidentBigintPortView,
    prefix_table: &DeviceTable<F128>,
    slot: usize,
    r_bit: &DeviceTable<F128>,
    out_id: TableId<F128>,
) -> Result<BigintPrefixOutputs, BigintScheduleError> {
    view.verify_binding(expected_identity, expected_invocation)?;
    let old = view.old().ok_or(BigintScheduleError::Shape(
        "prefix evaluation requires pre-call old words from Z2",
    ))?;
    if r_bit.len() != 6
        || !ctx.same_context(&view.headers().ctx)
        || !ctx.same_context(&prefix_table.ctx)
        || !ctx.same_context(&r_bit.ctx)
    {
        return Err(BigintScheduleError::Shape(
            "prefix inputs have mismatched context or r_bit length",
        ));
    }
    let out = ctx.reserve(out_id, 2)?;
    let identity = view.identity();
    let args = BigintPrefixArgs {
        headers: view.headers().device().cast(),
        old_words: old.device().cast(),
        deltas: view.deltas().device().cast(),
        prefix: prefix_table.device().cast(),
        r_bit: r_bit.device().cast(),
        fault: view.fault().device().cast_mut().cast(),
        out: out.device_mut().cast(),
        prefix_fields: prefix_table.len() as u64,
        live: view.live() as u32,
        slot: slot as u32,
        ports: view.port_count() as u32,
        words: view.words() as u32,
        writer: view.writer() as u32,
        record_bits: view.record_log() as u32,
        log_t: identity.log_t,
        address_bits: identity.address_bits,
        expected_flavour: u32::from(view.flavour().index()),
        reserved: 0,
    };
    let tables = [
        view.headers().ordered_fields(),
        old.ordered_fields(),
        view.deltas().ordered_fields(),
        prefix_table.clone(),
        r_bit.clone(),
        out.clone(),
        view.fault().ordered_fields(),
    ];
    dispatch_kernel(ctx, "bjg_bigint_prefix_sums", tables.iter(), |stream| {
        // SAFETY: all tables belong to `ctx`, match validated lengths, and are ordered on `stream`.
        unsafe { launch_prefix_sums(&args, stream) }
    })?;
    view.verify_binding(expected_identity, expected_invocation)?;
    let values = out.to_host()?;
    Ok(BigintPrefixOutputs {
        ordinal: view.ordinal(),
        c_mem: values[0],
        c_delta: values[1],
    })
}

/// Evaluates one class's RAM port claims (`RA(a_ram, r4)`, `WA(a_ram, b, r5)`,
/// `WA(a_ram, b, r4)`, `c_{Δ,c}`) on device directly from Z2's retained `headers` + `deltas`
/// + `Prefix`, and folds the `PortWrite` target through the verifier's `member_targets`.
#[expect(
    clippy::too_many_arguments,
    reason = "device context, binding, Z2 view, RAM challenge tables, family draws, and output"
)]
pub fn eval_class_ram_claims(
    ctx: &ProofContext,
    expected_identity: HistoryIdentity,
    expected_invocation: u64,
    view: &ResidentBigintPortView,
    family: &PortFamily,
    draws: &FamilyDraws,
    prefix_table: &DeviceTable<F128>,
    slot: usize,
    r_bit: &DeviceTable<F128>,
    a_ram: &DeviceTable<F128>,
    r_4: &DeviceTable<F128>,
    r_5: &DeviceTable<F128>,
    virtual_fold: F128,
    out_id: TableId<F128>,
) -> Result<BigintRamClaimOutputs, BigintScheduleError> {
    view.verify_binding(expected_identity, expected_invocation)?;
    let identity = view.identity();
    let log_t = identity.log_t as usize;
    let addr_bits = identity.address_bits as usize;
    if r_bit.len() != 6
        || a_ram.len() != addr_bits
        || r_4.len() != log_t
        || r_5.len() != log_t
        || !ctx.same_context(&view.headers().ctx)
        || !ctx.same_context(&prefix_table.ctx)
        || !ctx.same_context(&r_bit.ctx)
        || !ctx.same_context(&a_ram.ctx)
        || !ctx.same_context(&r_4.ctx)
        || !ctx.same_context(&r_5.ctx)
    {
        return Err(BigintScheduleError::Shape(
            "RAM claim inputs have mismatched lengths or context",
        ));
    }
    let out = ctx.reserve(out_id, 4)?;
    let args = BigintRamClaimsArgs {
        headers: view.headers().device().cast(),
        deltas: view.deltas().device().cast(),
        prefix: prefix_table.device().cast(),
        r_bit: r_bit.device().cast(),
        a_ram: a_ram.device().cast(),
        r_4: r_4.device().cast(),
        r_5: r_5.device().cast(),
        fault: view.fault().device().cast_mut().cast(),
        out: out.device_mut().cast(),
        prefix_fields: prefix_table.len() as u64,
        live: view.live() as u32,
        slot: slot as u32,
        ports: view.port_count() as u32,
        words: view.words() as u32,
        writer: view.writer() as u32,
        record_bits: view.record_log() as u32,
        log_t: identity.log_t,
        address_bits: identity.address_bits,
        expected_flavour: u32::from(view.flavour().index()),
        reserved: 0,
    };
    let tables = [
        view.headers().ordered_fields(),
        view.deltas().ordered_fields(),
        prefix_table.clone(),
        r_bit.clone(),
        a_ram.clone(),
        r_4.clone(),
        r_5.clone(),
        out.clone(),
        view.fault().ordered_fields(),
    ];
    dispatch_kernel(ctx, "bjg_bigint_ram_claims", tables.iter(), |stream| {
        // SAFETY: all tables belong to `ctx`, match validated lengths, and are ordered on `stream`.
        unsafe { launch_ram_claims(&args, stream) }
    })?;
    view.verify_binding(expected_identity, expected_invocation)?;
    let values = out.to_host()?;
    let ra_unfolded = values[0];
    let wa_r5 = values[1];
    let wa_r4 = values[2];
    let c_delta = values[3];
    let ra = virtual_fold * ra_unfolded;
    let bound = FamilyBound {
        access: Some(ra),
        written: Some(wa_r5),
        protected: draws.mu.map(|_| wa_r4),
        residual: draws.mu_prime.map(|_| c_delta),
        ..FamilyBound::default()
    };
    let targets = member_targets(family, draws, &bound).map_err(BinaryJoltVerifierError::from)?;
    let write_target = family
        .members()
        .into_iter()
        .zip(targets)
        .find_map(|(rel, target)| (rel == RecordRelation::PortWrite).then_some(target))
        .unwrap_or_else(F128::zero);
    Ok(BigintRamClaimOutputs {
        ordinal: view.ordinal(),
        ra_unfolded,
        ra,
        wa_r5,
        wa_r4,
        c_delta,
        write_target,
    })
}

/// Builds Z2's compact `Prefix` packet from a registered Xbigint bridge and any Keccak
/// `PortPrefix`, joining them through the verifier's `PortPrefix::join`.
pub fn build_prefix_packet(
    plan: &RamPortPlan,
    placement: &BigintPlacement,
    registered: &RegisteredBigint,
    pending: &PendingCycleClaim,
    port_exit: &PortExit,
    keccak_prefix: Option<PortPrefix<'_>>,
    keccak_ported: usize,
) -> Result<Option<Prefix>, BigintScheduleError> {
    if (keccak_ported > 0) != keccak_prefix.is_some() {
        return Err(BigintScheduleError::Shape(
            "keccak prefix presence disagrees with keccak ported count",
        ));
    }
    let expected_ported = placement.ported().count() + keccak_ported;
    let raw_fields: Vec<F128> = port_exit
        .memory
        .into_iter()
        .chain(port_exit.deltas.iter().copied())
        .collect();
    let checked = PortExit::from_fields(expected_ported, raw_fields)
        .map_err(BinaryJoltVerifierError::from)?;
    let Some(deltas) = checked.deltas.get(..placement.ported().count()) else {
        return Err(BigintScheduleError::Shape("missing bigint port deltas"));
    };
    let bigint_prefix = registered
        .port_prefix(placement, pending, deltas)
        .map_err(BinaryJoltVerifierError::from)?;
    let Some(joined) = PortPrefix::join(bigint_prefix, keccak_prefix) else {
        return Ok(None);
    };
    let packet = Prefix::new(plan, &joined)?;
    Ok(Some(packet))
}

/// Validates and assembles the verifier's `PortExit` fields (`c_mem`, X deltas in ordinal order,
/// followed by any Keccak partition deltas).
pub fn assemble_port_exit(
    placement: &BigintPlacement,
    c_mem: F128,
    bigint_deltas: &[F128],
    keccak_deltas: &[F128],
) -> Result<PortExit, BigintScheduleError> {
    if bigint_deltas.len() != placement.ported().count() {
        return Err(BigintScheduleError::Shape(
            "bigint delta count disagrees with ported class count",
        ));
    }
    let total = bigint_deltas.len() + keccak_deltas.len();
    let mut fields = Vec::with_capacity(1 + total);
    fields.push(c_mem);
    fields.extend_from_slice(bigint_deltas);
    fields.extend_from_slice(keccak_deltas);
    let exit = PortExit::from_fields(total, fields).map_err(BinaryJoltVerifierError::from)?;
    Ok(exit)
}

/// Validates class-link wire outputs and the verifier's early product equation through
/// the verifier's `ClassLinkClaims::outputs` and `ClassLinkClaims::final_claim`.
pub fn verify_class_link_outputs(
    link: &ClassLink,
    draw: &ClassLinkDraw,
    w_c: F128,
    cells: PortCells,
) -> Result<(Vec<F128>, F128), BigintScheduleError> {
    let claims = ClassLinkClaims { weight: w_c, cells };
    let outputs = claims
        .outputs(link)
        .map_err(BinaryJoltVerifierError::from)?;
    let final_claim = claims
        .final_claim(link, draw)
        .map_err(BinaryJoltVerifierError::from)?;
    Ok((outputs, final_claim))
}

/// Checks the verifier's port advice coverage equation with resident Xbigint counts.
pub fn verify_advice_coverage(
    router_values: &RouterCycleValues,
    count_m: F128,
    placement: &BigintPlacement,
    cycle: &BigintCycleValues,
) -> Result<(), BigintScheduleError> {
    check_port_advice_coverage(router_values, count_m, Some((placement, cycle)))
        .map_err(BinaryJoltVerifierError::from)?;
    Ok(())
}

fn ported_providers(
    placement: &BigintPlacement,
) -> Result<Vec<PortedProvider>, BigintScheduleError> {
    placement
        .ported()
        .map(|class| {
            let tiles = class
                .ports()
                .ok_or(BigintScheduleError::Shape("missing port tiles"))?;
            let live = usize::try_from(class.live())
                .map_err(|_| BigintScheduleError::Shape("live count overflows host usize"))?;
            Ok(PortedProvider {
                provider: PortProvider::Bigint(class.ordinal()),
                words: tiles.words(),
                log_records: tiles.capacity_log() as usize,
                live,
            })
        })
        .collect()
}

#[derive(Clone, Copy)]
enum ResidentMemberSpec {
    Prefix(ResidentBigintPrefixSpec),
    Cycle(ResidentBigintCycleSpec),
    Record(ResidentBigintRecordSpec),
}

/// Resident `HostedProver` carrier for device-executed prefix, cycle, and record rounds.
/// Exposes typed `HostedDeviceSpec` descriptors with exact verifier-planned degrees and
/// input claims, and refuses CPU fallback (zero host witness).
struct ResidentHostedMember {
    spec: ResidentMemberSpec,
    degrees: Vec<usize>,
    input: F128,
    exits: bool,
    role: &'static str,
}

impl ProveRounds<F128> for ResidentHostedMember {
    fn num_rounds(&self) -> usize {
        self.degrees.len()
    }

    fn prove_round(
        &mut self,
        _bind: Option<F128>,
        _round: usize,
        _previous_claim: F128,
    ) -> Result<UnivariatePoly<F128>, SumcheckError<F128>> {
        Err(SumcheckError::backend(BigintScheduleError::Shape(
            self.role,
        )))
    }

    fn finish_rounds(&mut self, _bind: F128) -> Result<(), SumcheckError<F128>> {
        Err(SumcheckError::backend(BigintScheduleError::Shape(
            self.role,
        )))
    }
}

impl HostedProver for ResidentHostedMember {
    fn absorbs_input(&self) -> bool {
        false
    }

    fn device_spec(&self) -> Option<HostedDeviceSpec<'_>> {
        Some(match self.spec {
            ResidentMemberSpec::Prefix(spec) => HostedDeviceSpec::ResidentBigintPrefix(spec),
            ResidentMemberSpec::Cycle(spec) => HostedDeviceSpec::ResidentBigintCycle(spec),
            ResidentMemberSpec::Record(spec) => HostedDeviceSpec::ResidentBigintRecord(spec),
        })
    }

    fn degrees(&self) -> &[usize] {
        &self.degrees
    }

    fn input_claim(&self) -> F128 {
        self.input
    }

    fn output_claims(&self) -> Result<Vec<F128>, SumcheckError<F128>> {
        Err(SumcheckError::backend(BigintScheduleError::Shape(
            self.role,
        )))
    }

    fn exits(&self) -> bool {
        self.exits
    }
}

/// Live prover closure driving resident arithmetic on the proof transcript.
pub type LiveArithmeticProver = Box<
    dyn FnOnce(
            &FamilyDescriptor,
            &mut BinaryJoltTranscript,
            &mut VectorProver,
        ) -> Result<IntegerRun, BinaryJoltProverError>
        + Send,
>;

/// Live or pre-proved arithmetic source for [`ResidentBridge`].
/// Both paths advance the live proof transcript before Xbigint registration.
pub enum ResidentArithmetic {
    Live(LiveArithmeticProver),
    Cached(Box<IntegerRun>),
}

/// Declared scratch table IDs for evaluating parallel resident `z_link` targets on device.
#[derive(Clone, Copy, Debug)]
pub struct ClassLinkScratchLayout {
    pub r_bit_id: TableId<F128>,
    pub r_link_id: TableId<F128>,
    pub reg_alphas_id: TableId<F128>,
    pub split_eq_id: TableId<F128>,
    pub partials_id: TableId<F128>,
    pub out_id: TableId<F128>,
    pub split_eq_fields: usize,
    pub max_record_bits: usize,
    pub max_ports: usize,
}

impl ClassLinkScratchLayout {
    pub fn declare(
        shape: &mut Shape,
        max_record_bits: usize,
        max_ports: usize,
        stage: u32,
    ) -> Result<Self, BigintScheduleError> {
        let range = stage..=stage;
        let eq_fields = split_eq_fields(max_record_bits);
        Ok(Self {
            r_bit_id: shape
                .table::<F128>(6, range.clone())
                .map_err(ScheduleError::from)?,
            r_link_id: shape
                .table::<F128>(max_record_bits.max(1), range.clone())
                .map_err(ScheduleError::from)?,
            reg_alphas_id: shape
                .table::<F128>(max_ports.max(1), range.clone())
                .map_err(ScheduleError::from)?,
            split_eq_id: shape
                .table::<F128>(eq_fields, range.clone())
                .map_err(ScheduleError::from)?,
            partials_id: shape
                .table::<F128>(MAX_ROUND_BLOCKS, range.clone())
                .map_err(ScheduleError::from)?,
            out_id: shape.table::<F128>(1, range).map_err(ScheduleError::from)?,
            split_eq_fields: eq_fields,
            max_record_bits: max_record_bits.max(1),
            max_ports: max_ports.max(1),
        })
    }

    pub fn total_bytes(&self) -> usize {
        (6 + self.max_record_bits + self.max_ports + self.split_eq_fields + MAX_ROUND_BLOCKS + 1)
            * std::mem::size_of::<F128>()
    }
}

/// Declared device arena slots for staging one ported Xbigint class's
/// `FamilyHistory::Bigint` (`headers`, `old`, `deltas`, `fault`) into a
/// [`ResidentBigintPortView`] when promoting a host witness onto a strict session.
#[derive(Clone, Copy, Debug)]
pub struct StagedBigintViewSlots {
    pub ordinal: usize,
    pub headers: TableId<u32>,
    pub old: TableId<u64>,
    pub deltas: TableId<u64>,
    pub fault: TableId<u32>,
}

/// Complete declared device layout for resident Xbigint ports, prefix staging,
/// sparse-to-compact `router.cycles`, and `memory.bytecode` projections on a [`Shape`].
#[derive(Debug)]
pub struct BigintPortLayout {
    pub bytecode_plans: BigintBytecodePlans,
    pub link_scratch: ClassLinkScratchLayout,
    pub prefix_fields: TableId<F128>,
    pub prefix_record_weights: TableId<F128>,
    pub prefix_bit_sums: TableId<F128>,
    pub prefix_fields_cap: usize,
    pub prefix_max_live: usize,
    pub cycles: Option<BigintCyclesLayout>,
    pub staged_views: Vec<StagedBigintViewSlots>,
}

impl BigintPortLayout {
    pub const fn prefix_record_weights_len(max_live: usize) -> usize {
        if max_live == 0 {
            1
        } else {
            max_live
        }
    }
}

/// One member in a mixed `router.slots` prefix batch combining resident Xbigint
/// prefix gathers with host-provided `BridgeGatherSpec` (Keccak / integer M) gathers.
pub enum MixedSlotMember<'a> {
    ResidentBigint { gather_index: usize },
    HostGather(BridgeGatherSpec<'a>),
}

impl MixedSlotMember<'_> {
    pub(crate) fn validate_batch(members: &[Self]) -> Result<usize, BigintScheduleError> {
        let mut resident_count = 0;
        for member in members {
            match member {
                Self::ResidentBigint { gather_index } => {
                    if *gather_index != resident_count {
                        return Err(BigintScheduleError::Shape(
                            "resident prefix gathers out of registration order",
                        ));
                    }
                    resident_count += 1;
                }
                Self::HostGather(gather) => {
                    validate_gather(gather, GATHER_DEGREES.len())?;
                    if !gather.outputs.is_empty() {
                        return Err(BigintScheduleError::Shape(
                            "mixed prefix gather cannot publish host outputs",
                        ));
                    }
                }
            }
        }
        Ok(resident_count)
    }
}

/// Active proof-scoped resident Xbigint session shared between [`CudaSession`],
/// [`ResidentBridge`], and [`ResidentBridgeRun`] so prefix/cycle staging and
/// proof-time record/port projection bindings happen automatically on the live path.
pub struct ResidentBigintSession {
    proof: ProofScope,
    views: Mutex<Vec<ResidentBigintPortView>>,
    expected_identity: HistoryIdentity,
    expected_invocation: u64,
    bytecode_plans: BigintBytecodePlans,
    gathers: Mutex<Option<Vec<OffsetGather>>>,
    pending: Mutex<Option<(Vec<F128>, Vec<F128>)>>,
    pending_registration: Mutex<Option<(RegistrationGate, CursorToken)>>,
    source: Mutex<Option<(BigintCounts, Arc<ResidentBridge>)>>,
}

impl Drop for ResidentBigintSession {
    fn drop(&mut self) {
        self.clear_bindings();
    }
}

impl Debug for ResidentBigintSession {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        let views = self
            .views
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .len();
        f.debug_struct("ResidentBigintSession")
            .field("proof", &self.proof)
            .field("views", &views)
            .field("invocation", &self.expected_invocation)
            .finish_non_exhaustive()
    }
}

impl ResidentBigintSession {
    pub fn new(
        proof: ProofScope,
        views: Vec<ResidentBigintPortView>,
        expected_identity: HistoryIdentity,
        expected_invocation: u64,
        bytecode_plans: BigintBytecodePlans,
    ) -> Self {
        Self {
            proof,
            views: Mutex::new(views),
            expected_identity,
            expected_invocation,
            bytecode_plans,
            gathers: Mutex::new(None),
            pending: Mutex::new(None),
            pending_registration: Mutex::new(None),
            source: Mutex::new(None),
        }
    }

    pub(crate) fn bind_source(&self, counts: BigintCounts, bridge: Arc<ResidentBridge>) {
        *self.source.lock().unwrap_or_else(PoisonError::into_inner) = Some((counts, bridge));
    }

    pub(crate) fn source(&self) -> Option<ResidentBigintSource> {
        let guard = self.source.lock().unwrap_or_else(PoisonError::into_inner);
        guard.as_ref().map(|(counts, bridge)| {
            ResidentBigintSource::new(*counts, Arc::clone(bridge) as Arc<dyn ResidentBigintBridge>)
        })
    }

    pub(crate) fn arm_registration(
        &self,
        gate: RegistrationGate,
        token: CursorToken,
    ) -> Result<(), BigintScheduleError> {
        let mut slot = self
            .pending_registration
            .lock()
            .map_err(|_| BigintScheduleError::DeviceFault)?;
        *slot = Some((gate, token));
        Ok(())
    }

    fn take_registration(
        &self,
    ) -> Result<Option<(RegistrationGate, CursorToken)>, BigintScheduleError> {
        let mut slot = self
            .pending_registration
            .lock()
            .map_err(|_| BigintScheduleError::DeviceFault)?;
        Ok(slot.take())
    }

    pub fn proof(&self) -> ProofScope {
        self.proof
    }

    pub(crate) fn views(&self) -> Vec<ResidentBigintPortView> {
        self.views
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub(crate) fn verify_views(&self) -> Result<(), BigintScheduleError> {
        for view in self.views() {
            view.verify_binding(self.expected_identity, self.expected_invocation)?;
        }
        Ok(())
    }

    fn record_gathers(&self, gathers: &[OffsetGather]) -> Result<(), BigintScheduleError> {
        let mut slot = self
            .gathers
            .lock()
            .map_err(|_| BigintScheduleError::DeviceFault)?;
        *slot = Some(gathers.to_vec());
        Ok(())
    }

    fn record_pending(&self, r_bit: &[F128], alphas: &[F128]) -> Result<(), BigintScheduleError> {
        let mut slot = self
            .pending
            .lock()
            .map_err(|_| BigintScheduleError::DeviceFault)?;
        *slot = Some((r_bit.to_vec(), alphas.to_vec()));
        Ok(())
    }

    pub(crate) fn clear_bindings(&self) {
        self.views
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
        for plan in self.bytecode_plans.ports() {
            plan.clear_bigint_source(self.expected_identity, self.expected_invocation);
        }
        if let Some((_, bridge)) = self
            .source
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
        {
            bridge.clear_views();
            for plan in self.bytecode_plans.records() {
                plan.clear_reduction(self.proof);
            }
        }
    }

    fn bind_record_reductions(
        &self,
        reductions: &[Arc<BigintRecordReduction>],
    ) -> Result<(), BigintScheduleError> {
        self.bytecode_plans
            .bind_record_reductions(self.proof, reductions.iter().cloned())
    }

    /// Builds device-resident `router.slots` prefix gather tables directly from Z2
    /// views (`old`/`deltas`) via `bjg_bigint_prefix_bit_sums` and stages them on `session`.
    pub fn stage_slots(
        &self,
        session: &CudaSession<'_>,
        layout: &BigintPortLayout,
        expected_members: usize,
        expected_shares: usize,
    ) -> Result<(), BigintScheduleError> {
        let members: Vec<MixedSlotMember<'_>> = (0..expected_members)
            .map(|gather_index| MixedSlotMember::ResidentBigint { gather_index })
            .collect();
        self.stage_slots_mixed(session, layout, &members, expected_shares)
    }

    /// Stages a mixed `router.slots` prefix batch containing both resident Xbigint
    /// gathers (evaluated via `eval_prefix_bit_sums_batch` on Z2 `old`/`deltas`) and
    /// host-supplied `BridgeGatherSpec` members (such as Keccak or integer M).
    pub fn stage_slots_mixed(
        &self,
        session: &CudaSession<'_>,
        layout: &BigintPortLayout,
        members: &[MixedSlotMember<'_>],
        expected_shares: usize,
    ) -> Result<(), BigintScheduleError> {
        let gathers = self
            .gathers
            .lock()
            .map_err(|_| BigintScheduleError::DeviceFault)?
            .clone()
            .ok_or(BigintScheduleError::Shape(
                "resident bigint gathers not registered before router.slots",
            ))?;
        let resident_count = MixedSlotMember::validate_batch(members)?;
        if gathers.len() != resident_count {
            return Err(BigintScheduleError::Shape(
                "registered gather count disagrees with router.slots admission",
            ));
        }
        let views = self.views();
        let expected_members = members.len();
        if expected_members == 0 {
            return Err(BigintScheduleError::Shape(
                "resident prefix gather requires at least one member",
            ));
        }
        let ctx = session.context();
        let expected_identity = self.expected_identity;
        let expected_invocation = self.expected_invocation;
        type PrefixPair = (
            F128,
            [F128; PREFIX_BIT_SUMS_LEN],
            [F128; PREFIX_BIT_SUMS_LEN],
        );
        #[derive(PartialEq, Eq)]
        struct WeightKey<'a> {
            view_idx: usize,
            start: usize,
            low_log: usize,
            point: &'a [F128],
            low_row: usize,
        }
        struct PortBitSumJob {
            port: usize,
            lane: usize,
            old_slot: usize,
            delta_slot: Option<usize>,
        }
        struct WeightGroup<'a> {
            key: WeightKey<'a>,
            eq_idx: usize,
            jobs: Vec<PortBitSumJob>,
        }
        struct PendingDelta {
            group_idx: usize,
            job_idx: usize,
            coeff: F128,
            bit_row: [F128; PREFIX_BIT_SUMS_LEN],
        }
        let mut all_pairs: Vec<(usize, PrefixPair)> = Vec::new();
        let mut member_ranges: Vec<(usize, usize)> = Vec::with_capacity(expected_members);
        let mut member_shares: Vec<Vec<(usize, usize)>> = Vec::with_capacity(expected_members);
        let mut weight_groups: Vec<WeightGroup<'_>> = Vec::new();
        let mut prefixes: Vec<(&[F128], usize)> = Vec::new();
        let mut bound_views = vec![false; views.len()];
        let mut port_views = vec![false; views.len()];
        let check_view_ctx = |view: &ResidentBigintPortView| {
            if !ctx.same_context(&view.headers().ctx)
                || !ctx.same_context(&view.deltas().ctx)
                || !ctx.same_context(&view.fault().ctx)
                || view.old().is_some_and(|old| !ctx.same_context(&old.ctx))
            {
                return Err(BigintScheduleError::Shape(
                    "resident port view context disagrees with router.slots",
                ));
            }
            Ok(())
        };
        for (member_idx, member) in members.iter().enumerate() {
            let start = all_pairs.len();
            match member {
                MixedSlotMember::ResidentBigint { gather_index } => {
                    let gather = gathers
                        .get(*gather_index)
                        .ok_or(BigintScheduleError::Shape(
                            "resident gather index out of bounds",
                        ))?;
                    let post = gather.source == SourceId::RamPost;
                    for weight in &gather.weights {
                        if weight.offset != 0
                            || !matches!(gather.source, SourceId::Advice | SourceId::Imm)
                        {
                            return Err(BigintScheduleError::Shape(
                                "unsupported resident bigint weight source in router.slots",
                            ));
                        }
                        let Some(ordinal) = weight.provider.bigint_ordinal() else {
                            return Err(BigintScheduleError::Shape(
                                "non-bigint provider in resident bigint membership gather",
                            ));
                        };
                        let (view_idx, view) = views
                            .iter()
                            .enumerate()
                            .find(|(_, v)| v.ordinal() == ordinal)
                            .ok_or(BigintScheduleError::Shape(
                                "missing resident port view for membership gather",
                            ))?;
                        if !bound_views[view_idx] {
                            view.verify_metadata(expected_identity, expected_invocation)?;
                            check_view_ctx(view)?;
                            bound_views[view_idx] = true;
                        }
                        let live = view.live();
                        for tensor in weight.omega.table_tensors() {
                            if gather.source == SourceId::Advice {
                                let mut scalar_sum = F128::zero();
                                for (low_row, bit_row) in tensor.word_rows().enumerate() {
                                    let mass = strided_prefix_mass(
                                        tensor.point(),
                                        live,
                                        tensor.start(),
                                        tensor.low_log(),
                                        low_row,
                                    )?;
                                    scalar_sum += mass * bit_row[0];
                                }
                                let mut bit_zero = [F128::zero(); PREFIX_BIT_SUMS_LEN];
                                bit_zero[0] = F128::one();
                                all_pairs.push((
                                    member_idx,
                                    (
                                        tensor.coefficient,
                                        bit_zero,
                                        [scalar_sum; PREFIX_BIT_SUMS_LEN],
                                    ),
                                ));
                            } else {
                                let code =
                                    u64::from(PortCall::Bigint(view.flavour()).advice_code());
                                for (low_row, bit_row) in tensor.word_rows().enumerate() {
                                    let mass = strided_prefix_mass(
                                        tensor.point(),
                                        live,
                                        tensor.start(),
                                        tensor.low_log(),
                                        low_row,
                                    )?;
                                    let mut word_sums = [F128::zero(); PREFIX_BIT_SUMS_LEN];
                                    for (bit, slot) in word_sums.iter_mut().enumerate() {
                                        if (code >> bit) & 1 != 0 {
                                            *slot = mass;
                                        }
                                    }
                                    all_pairs.push((
                                        member_idx,
                                        (tensor.coefficient, word_sums, bit_row),
                                    ));
                                }
                            }
                        }
                    }
                    let port_start = all_pairs.len();
                    let mut delta_pending: Vec<Vec<PendingDelta>> =
                        (0..views.len()).map(|_| Vec::new()).collect();
                    for (provider, offset, omega) in gather.port_weights() {
                        let Some(ordinal) = provider.bigint_ordinal() else {
                            return Err(BigintScheduleError::Shape(
                                "non-bigint provider in resident bigint prefix gather",
                            ));
                        };
                        let (view_idx, view) = views
                            .iter()
                            .enumerate()
                            .find(|(_, v)| v.ordinal() == ordinal)
                            .ok_or(BigintScheduleError::Shape(
                                "missing resident port view for prefix gather",
                            ))?;
                        let (port, lane) = port_lane(offset, view.words())
                            .filter(|&(p, _)| p < view.port_count())
                            .ok_or(BigintScheduleError::Shape("invalid port lane offset"))?;
                        if !bound_views[view_idx] {
                            view.verify_metadata(expected_identity, expected_invocation)?;
                            check_view_ctx(view)?;
                            bound_views[view_idx] = true;
                        }
                        if !port_views[view_idx] {
                            let weights_len =
                                BigintPortLayout::prefix_record_weights_len(view.live());
                            if weights_len > layout.prefix_max_live {
                                return Err(BigintScheduleError::Shape(
                                    "resident prefix live count exceeds declared scratch",
                                ));
                            }
                            if view.old().is_none() {
                                return Err(BigintScheduleError::Shape(
                                    "prefix gather requires Z2 old words",
                                ));
                            }
                            let old_stride = view.port_count().checked_mul(view.words()).ok_or(
                                BigintScheduleError::Shape("prefix bit sums stride overflow"),
                            )?;
                            let _ = u32::try_from(view.live()).map_err(|_| {
                                BigintScheduleError::Shape("prefix bit sums live overflow")
                            })?;
                            let _ = u32::try_from(old_stride).map_err(|_| {
                                BigintScheduleError::Shape("prefix bit sums stride overflow")
                            })?;
                            port_views[view_idx] = true;
                        }
                        let live = view.live();
                        for tensor in omega.table_tensors() {
                            for (low_row, bit_row) in tensor.word_rows().enumerate() {
                                let old_slot = all_pairs.len();
                                all_pairs.push((
                                    member_idx,
                                    (
                                        tensor.coefficient,
                                        [F128::zero(); PREFIX_BIT_SUMS_LEN],
                                        bit_row,
                                    ),
                                ));
                                let key = WeightKey {
                                    view_idx,
                                    start: tensor.start(),
                                    low_log: tensor.low_log(),
                                    point: tensor.point(),
                                    low_row,
                                };
                                let group_idx = if let Some(idx) =
                                    weight_groups.iter().position(|g| g.key == key)
                                {
                                    idx
                                } else {
                                    let count = strided_high_count(
                                        live,
                                        key.start,
                                        key.low_log,
                                        key.low_row,
                                    );
                                    let eq_idx = if let Some(idx) =
                                        prefixes.iter().position(|(p, _)| *p == key.point)
                                    {
                                        prefixes[idx].1 = prefixes[idx].1.max(count);
                                        idx
                                    } else {
                                        prefixes.push((key.point, count));
                                        prefixes.len() - 1
                                    };
                                    weight_groups.push(WeightGroup {
                                        key,
                                        eq_idx,
                                        jobs: Vec::new(),
                                    });
                                    weight_groups.len() - 1
                                };
                                let job_idx = weight_groups[group_idx].jobs.len();
                                weight_groups[group_idx].jobs.push(PortBitSumJob {
                                    port,
                                    lane,
                                    old_slot,
                                    delta_slot: None,
                                });
                                if post && port == view.writer() {
                                    delta_pending[view_idx].push(PendingDelta {
                                        group_idx,
                                        job_idx,
                                        coeff: tensor.coefficient,
                                        bit_row,
                                    });
                                }
                            }
                        }
                    }
                    let c_mem_end = all_pairs.len();
                    let mut shares = Vec::new();
                    if !views.is_empty() {
                        shares.push((port_start, c_mem_end));
                    }
                    if post {
                        for pending in delta_pending {
                            let s = all_pairs.len();
                            for item in pending {
                                let delta_slot = all_pairs.len();
                                all_pairs.push((
                                    member_idx,
                                    (
                                        item.coeff,
                                        [F128::zero(); PREFIX_BIT_SUMS_LEN],
                                        item.bit_row,
                                    ),
                                ));
                                weight_groups[item.group_idx].jobs[item.job_idx].delta_slot =
                                    Some(delta_slot);
                            }
                            shares.push((s, all_pairs.len()));
                        }
                    }
                    member_ranges.push((start, all_pairs.len()));
                    member_shares.push(shares);
                }
                MixedSlotMember::HostGather(gather) => {
                    for (pair, &coeff) in gather.pairs.iter().zip(gather.coefficients) {
                        let left: [F128; PREFIX_BIT_SUMS_LEN] = pair[0]
                            .as_slice()
                            .try_into()
                            .map_err(|_| BigintScheduleError::Shape("gather left width != 64"))?;
                        let right: [F128; PREFIX_BIT_SUMS_LEN] = pair[1]
                            .as_slice()
                            .try_into()
                            .map_err(|_| BigintScheduleError::Shape("gather right width != 64"))?;
                        all_pairs.push((member_idx, (coeff, left, right)));
                    }
                    let end = all_pairs.len();
                    let shares = gather
                        .exit_shares
                        .iter()
                        .map(|range| (start + range.start, start + range.end))
                        .collect();
                    member_ranges.push((start, end));
                    member_shares.push(shares);
                }
            }
        }
        if member_shares
            .iter()
            .any(|ranges| ranges.len() > expected_shares)
        {
            return Err(BigintScheduleError::Shape(
                "prefix exit ranges exceed the supplied share count",
            ));
        }
        let total_fields = ResidentPrefixTables::gather_fields(
            expected_members,
            expected_shares,
            all_pairs.len(),
        )?;
        if total_fields > layout.prefix_fields_cap {
            return Err(BigintScheduleError::Shape(
                "resident prefix gather fields exceed declared layout capacity",
            ));
        }
        let pairs_u32 = u32::try_from(all_pairs.len())
            .map_err(|_| BigintScheduleError::Shape("prefix pair count overflow"))?;
        let header_fields = expected_members * (1 + expected_shares);
        let pair_stride = 2 + 2 * PREFIX_BIT_SUMS_LEN;
        let pair_left_offset = |slot: usize| -> Result<u32, BigintScheduleError> {
            let offset = header_fields
                .checked_add(
                    slot.checked_mul(pair_stride)
                        .ok_or(BigintScheduleError::Shape("prefix pair offset overflow"))?,
                )
                .and_then(|base| base.checked_add(2))
                .ok_or(BigintScheduleError::Shape("prefix pair offset overflow"))?;
            let end = offset
                .checked_add(PREFIX_BIT_SUMS_LEN)
                .ok_or(BigintScheduleError::Shape("prefix pair offset overflow"))?;
            if end > total_fields {
                return Err(BigintScheduleError::Shape(
                    "prefix bit sums output slice out of bounds",
                ));
            }
            u32::try_from(offset).map_err(|_| BigintScheduleError::Shape("prefix offset overflow"))
        };
        for group in &weight_groups {
            let view = &views[group.key.view_idx];
            let live = view.live();
            let old = view.old().ok_or(BigintScheduleError::Shape(
                "prefix gather requires Z2 old words",
            ))?;
            let buf_len = BigintPortLayout::prefix_record_weights_len(live);
            let delta_stride = view.words();
            let old_stride = view.port_count() * delta_stride;
            for job in &group.jobs {
                validate_prefix_bit_sums_dims(
                    old.len(),
                    buf_len,
                    live,
                    old_stride,
                    job.port * delta_stride + job.lane,
                )?;
                let _ = pair_left_offset(job.old_slot)?;
                if let Some(delta_slot) = job.delta_slot {
                    validate_prefix_bit_sums_dims(
                        view.deltas().len(),
                        buf_len,
                        live,
                        delta_stride,
                        job.lane,
                    )?;
                    let _ = pair_left_offset(delta_slot)?;
                }
            }
        }
        let fields_dev = ctx.reserve(layout.prefix_fields, total_fields)?;
        let w_dev = ctx.reserve(layout.prefix_record_weights, layout.prefix_max_live)?;
        let _bit_sums = ctx.reserve(layout.prefix_bit_sums, PREFIX_BIT_SUMS_LEN)?;
        let eq_cache = prefixes
            .into_iter()
            .map(|(point, count)| equality_prefix(point, count))
            .collect::<Result<Vec<_>, _>>()?;
        for (view_idx, bound) in bound_views.into_iter().enumerate() {
            if bound {
                views[view_idx].check_fault()?;
            }
        }
        let encoded_range = |s: usize, e: usize| F128::from_raw((s as u128) | ((e as u128) << 64));
        let mut fields = Vec::with_capacity(total_fields);
        for (m, &(start, end)) in member_ranges.iter().enumerate() {
            fields.push(encoded_range(start, end));
            for share in 0..expected_shares {
                let (s, e) = member_shares[m]
                    .get(share)
                    .copied()
                    .unwrap_or((start, start));
                fields.push(encoded_range(s, e));
            }
        }
        for (member_idx, (coeff, left, right)) in &all_pairs {
            fields.push(*coeff);
            fields.push(F128::from_raw(*member_idx as u128));
            fields.extend_from_slice(left);
            fields.extend_from_slice(right);
        }
        if fields.len() != fields_dev.len() {
            return Err(BigintScheduleError::Shape("prefix field count mismatch"));
        }
        ctx.write_host(&fields_dev, &fields)?;
        let mut weights: Vec<F128> = Vec::new();
        let mut batch_jobs: Vec<BigintPrefixBitSumsJob> = Vec::new();
        for group in weight_groups {
            let view = &views[group.key.view_idx];
            let live = view.live();
            let old = view.old().ok_or(BigintScheduleError::Shape(
                "prefix gather requires Z2 old words",
            ))?;
            let buf_len = BigintPortLayout::prefix_record_weights_len(live);
            weights.resize(buf_len, F128::zero());
            fill_strided_weights(
                &mut weights,
                live,
                group.key.start,
                group.key.low_log,
                group.key.low_row,
                &eq_cache[group.eq_idx],
            );
            ctx.write_host(&w_dev, &weights)?;
            let delta_stride = view.words();
            let old_stride = view.port_count() * delta_stride;
            batch_jobs.clear();
            for job in group.jobs {
                let old_word_offset = u32::try_from(job.port * delta_stride + job.lane)
                    .map_err(|_| BigintScheduleError::Shape("prefix bit sums offset overflow"))?;
                batch_jobs.push(BigintPrefixBitSumsJob {
                    word_offset: old_word_offset,
                    out_offset: pair_left_offset(job.old_slot)?,
                });
                if let Some(delta_slot) = job.delta_slot {
                    let delta_word_offset = u32::try_from(job.lane)
                        .map_err(|_| BigintScheduleError::Shape("prefix offset overflow"))?;
                    batch_jobs.push(BigintPrefixBitSumsJob {
                        word_offset: delta_word_offset | PREFIX_BIT_SUMS_DELTA_FLAG,
                        out_offset: pair_left_offset(delta_slot)?,
                    });
                }
            }
            for chunk in batch_jobs.chunks(PREFIX_BIT_SUMS_MAX_BATCH) {
                eval_prefix_bit_sums_batch(
                    ctx,
                    old,
                    view.deltas(),
                    &w_dev,
                    view.fault(),
                    &fields_dev,
                    live,
                    old_stride,
                    delta_stride,
                    chunk,
                )?;
            }
        }
        drop(eq_cache);
        for (view_idx, touched) in port_views.into_iter().enumerate() {
            if touched {
                views[view_idx].check_fault()?;
            }
        }
        stage_resident_bigint_slots(
            session,
            self.proof,
            fields_dev,
            pairs_u32,
            expected_members,
            expected_shares,
        )
    }

    /// Stages one shared sparse-to-compact [`BigintCyclesGroup`] for all admitted
    /// resident Xbigint cycle-join and class-link members onto `session`.
    #[expect(
        clippy::too_many_arguments,
        reason = "session, layout, checked inputs, queued members, draws, r_bit, and admitted kinds"
    )]
    pub fn stage_cycles<S: BitsCommitmentScheme>(
        &self,
        session: &CudaSession<'_>,
        layout: &BigintPortLayout,
        checked: &CheckedInputs<'_, S>,
        members: &[Box<dyn HostedProver>],
        prepared: &PreparedRouterCycles,
        r_bit: &[F128],
        admitted: &[(ResidentCycleKind, usize)],
    ) -> Result<(), BigintScheduleError> {
        let views = self.views();
        let _span = tracing::info_span!(
            "cuda.bigint_cycles.stage",
            classes = views.len(),
            admitted = admitted.len()
        )
        .entered();
        let cycles_layout = layout.cycles.as_ref().ok_or(BigintScheduleError::Shape(
            "resident cycle attachments missing declared BigintCyclesLayout",
        ))?;
        if admitted.is_empty() || r_bit.len() != 6 {
            return Err(BigintScheduleError::Shape(
                "invalid resident cycle staging inputs",
            ));
        }
        let ctx = session.context();
        let weights: [F128; 64] = equality_table(r_bit)
            .map_err(|_| BigintScheduleError::Shape("r_bit equality_table"))?
            .try_into()
            .map_err(|_| BigintScheduleError::Shape("r_bit length"))?;
        let ported = views.len();
        if ported == 0 || ported != cycles_layout.num_classes {
            return Err(BigintScheduleError::Shape(
                "resident bigint views disagree with declared cycle layout",
            ));
        }
        let has_cycle_join = admitted
            .iter()
            .any(|(kind, _)| matches!(kind, ResidentCycleKind::BigintCycle { .. }));

        let mut alpha_adv = F128::zero();
        let mut alpha_imm = F128::zero();
        let mut taus: Vec<Option<Vec<F128>>> = vec![None; ported];
        let mut s_advs = vec![F128::zero(); ported];
        let mut s_imms = vec![F128::zero(); ported];

        if has_cycle_join {
            let spec = members
                .iter()
                .find_map(|m| match m.device_spec() {
                    Some(
                        HostedDeviceSpec::ResidentBigintCycle(s)
                        | HostedDeviceSpec::JoinedResidentBigintCycle(_, s, _),
                    ) => Some(s),
                    _ => None,
                })
                .ok_or(BigintScheduleError::Shape(
                    "missing ResidentBigintCycle member spec",
                ))?;
            if spec.sends_scalar_cells || spec.ported_classes != ported {
                return Err(BigintScheduleError::Shape(
                    "resident cycle producer requires pure port-mode Xbigint classes",
                ));
            }
            let gathers = self
                .gathers
                .lock()
                .map_err(|_| BigintScheduleError::DeviceFault)?
                .clone()
                .ok_or(BigintScheduleError::Shape(
                    "resident bigint gathers missing before router.cycles",
                ))?;
            let (pending_r_bit, alphas) = self
                .pending
                .lock()
                .map_err(|_| BigintScheduleError::DeviceFault)?
                .clone()
                .ok_or(BigintScheduleError::Shape(
                    "resident bigint prefix finish missing before router.cycles",
                ))?;
            if pending_r_bit.as_slice() != r_bit || alphas.len() != gathers.len() {
                return Err(BigintScheduleError::Shape(
                    "resident bigint prefix state disagrees with router.cycles",
                ));
            }
            let mut saw_adv = false;
            let mut saw_imm = false;
            let mut pushed_cursor = 0usize;
            for (gather, &alpha) in gathers.iter().zip(&alphas) {
                if gather.weights.is_empty() {
                    continue;
                }
                let is_adv = match gather.source {
                    SourceId::Advice => {
                        if saw_adv || saw_imm {
                            return Err(BigintScheduleError::Shape(
                                "unexpected Advice gather order or duplicate",
                            ));
                        }
                        saw_adv = true;
                        alpha_adv = alpha;
                        true
                    }
                    SourceId::Imm => {
                        if saw_imm {
                            return Err(BigintScheduleError::Shape("duplicate Imm gather"));
                        }
                        saw_imm = true;
                        alpha_imm = alpha;
                        false
                    }
                    _ => {
                        return Err(BigintScheduleError::Shape(
                            "unexpected resident bigint pushed cycle source",
                        ));
                    }
                };
                if gather.weights.len() != ported {
                    return Err(BigintScheduleError::Shape(
                        "resident bigint gather weight count disagrees with ported classes",
                    ));
                }
                for (c_idx, weight) in gather.weights.iter().enumerate() {
                    let Some(ordinal) = weight.provider.bigint_ordinal() else {
                        return Err(BigintScheduleError::Shape(
                            "non-bigint provider in resident cycle pushed weight",
                        ));
                    };
                    let view = &views[c_idx];
                    if view.ordinal() != ordinal {
                        return Err(BigintScheduleError::Shape(
                            "resident bigint gather weight order disagrees with views",
                        ));
                    }
                    let [tensor] = weight.omega.table_tensors() else {
                        return Err(BigintScheduleError::Shape(
                            "resident membership weight expects one tensor",
                        ));
                    };
                    if tensor.start() != 0
                        || tensor.low_log() != 0
                        || tensor.point().len() != view.record_log()
                    {
                        return Err(BigintScheduleError::Shape(
                            "resident membership tensor shape mismatch",
                        ));
                    }
                    if let Some(existing) = &taus[c_idx] {
                        if existing.as_slice() != tensor.point() {
                            return Err(BigintScheduleError::Shape(
                                "Advice and Imm membership tensors disagree on tau_c",
                            ));
                        }
                    } else {
                        taus[c_idx] = Some(tensor.point().to_vec());
                    }
                    let bit_row = tensor
                        .word_rows()
                        .next()
                        .ok_or(BigintScheduleError::Shape("missing membership bit row"))?;
                    let bit_eval = weights
                        .iter()
                        .zip(&bit_row)
                        .fold(F128::zero(), |acc, (&e, &b)| acc + e * b);
                    let scale = tensor.coefficient * bit_eval;
                    if is_adv {
                        s_advs[c_idx] = scale;
                    } else {
                        s_imms[c_idx] = scale;
                    }
                    pushed_cursor += 1;
                }
            }
            if pushed_cursor != 2 * ported {
                return Err(BigintScheduleError::Shape(
                    "resident bigint pushed weight count disagrees with 2C",
                ));
            }
        }

        let port_links = checked.port_links();
        let port_draws = prepared.port_draws();
        let mut class_specs = Vec::with_capacity(ported);
        for (c_idx, view) in views.iter().enumerate() {
            view.verify_binding(self.expected_identity, self.expected_invocation)?;
            let family_id = view.family_id();
            let link_spec = if let Some((link_idx, link)) = port_links
                .classes
                .iter()
                .enumerate()
                .find(|(_, l)| l.family == family_id)
            {
                let draw = port_draws
                    .classes
                    .get(link_idx)
                    .ok_or(BigintScheduleError::Shape("missing port link draw"))?;
                if draw.r_link.len() != view.record_log()
                    || draw.registers.len() != link.registers.len()
                {
                    return Err(BigintScheduleError::Shape(
                        "port link draw length disagrees with class layout",
                    ));
                }
                let mut reg_mask = 0u8;
                let mut reg_alphas = Vec::with_capacity(link.registers.len());
                // Canonical order in `cycles.cuh`: bit 0 = Rs1, bit 1 = Rs2, bit 2 = RdPre.
                for (r_idx, &reg) in link.registers.iter().enumerate() {
                    let bit = match reg {
                        PortRegister::Rs1 => 1u8,
                        PortRegister::Rs2 => 2u8,
                        PortRegister::RdPre => 4u8,
                    };
                    if reg_mask & bit != 0 {
                        return Err(BigintScheduleError::Shape("duplicate port link register"));
                    }
                    reg_mask |= bit;
                    reg_alphas.push(draw.registers[r_idx]);
                }
                // Verify registers appear in canonical ascending order (Rs1, Rs2, RdPre) so
                // `cycles.cuh` terminal_copy order matches `link.registers`.
                let mut expected_order = Vec::with_capacity(link.registers.len());
                if reg_mask & 1 != 0 {
                    expected_order.push(PortRegister::Rs1);
                }
                if reg_mask & 2 != 0 {
                    expected_order.push(PortRegister::Rs2);
                }
                if reg_mask & 4 != 0 {
                    expected_order.push(PortRegister::RdPre);
                }
                if link.registers != expected_order {
                    return Err(BigintScheduleError::Shape(
                        "port link registers are not in canonical (Rs1, Rs2, RdPre) order",
                    ));
                }
                Some(StagedClassLinkSpec {
                    r_link: draw.r_link.clone(),
                    alpha_inc: draw.inc,
                    reg_alphas,
                    reg_mask,
                    wire_fields: 2 + link.registers.len(),
                })
            } else {
                None
            };
            let tau = taus[c_idx]
                .take()
                .unwrap_or_else(|| vec![F128::zero(); view.record_log()]);
            class_specs.push(StagedClassSpec {
                view: view.clone(),
                family_id,
                tau,
                s_adv: s_advs[c_idx],
                s_imm: s_imms[c_idx],
                link: link_spec,
            });
        }

        let attachments = BigintCyclesGroup::stage(
            ctx,
            cycles_layout,
            &class_specs,
            alpha_adv,
            alpha_imm,
            has_cycle_join,
            admitted,
        )?;
        stage_resident_bigint_cycles(session, self.proof, attachments)
    }
}

fn strided_high_count(live: usize, start: usize, low_log: usize, low_row: usize) -> usize {
    if low_log >= usize::BITS as usize || low_row >= (1usize << low_log) {
        return 0;
    }
    let span = live.saturating_sub(start);
    if span <= low_row {
        0
    } else {
        ((span - 1 - low_row) >> low_log) + 1
    }
}

fn point_domain(point: &[F128]) -> Result<usize, BigintScheduleError> {
    u32::try_from(point.len())
        .ok()
        .and_then(|bits| 1usize.checked_shl(bits))
        .ok_or(BigintScheduleError::Shape("eq_index"))
}

fn equality_prefix(point: &[F128], count: usize) -> Result<Vec<F128>, BigintScheduleError> {
    if count == 0 {
        return Ok(Vec::new());
    }
    if count >= point_domain(point)? {
        return equality_table(point).map_err(|_| BigintScheduleError::Shape("eq_index"));
    }
    // All indices in the prefix have zeroes above the varying low bits.
    let bits = (count - 1).bit_width() as usize;
    let (low, high) = point.split_at(bits);
    let scale = eq_index(high, 0).map_err(|_| BigintScheduleError::Shape("eq_index"))?;
    let mut weights = Vec::new();
    weights
        .try_reserve_exact(count)
        .map_err(|_| BigintScheduleError::Shape("prefix equality allocation"))?;
    weights.push(scale);
    for &coordinate in low {
        let width = weights.len();
        for i in 0..width {
            let upper = weights[i] * coordinate;
            weights[i] -= upper;
            if weights.len() < count {
                weights.push(upper);
            }
        }
    }
    Ok(weights)
}

fn strided_prefix_mass(
    point: &[F128],
    live: usize,
    start: usize,
    low_log: usize,
    low_row: usize,
) -> Result<F128, BigintScheduleError> {
    let count = strided_high_count(live, start, low_log, low_row);
    if count == 0 {
        return Ok(F128::zero());
    }
    let domain = point_domain(point)?;
    prefix_mass(point, count.min(domain)).map_err(|_| BigintScheduleError::Shape("eq_index"))
}

fn fill_strided_weights(
    weights: &mut [F128],
    live: usize,
    start: usize,
    low_log: usize,
    low_row: usize,
    eq_tbl: &[F128],
) {
    weights.fill(F128::zero());
    let count = strided_high_count(live, start, low_log, low_row).min(eq_tbl.len());
    for (high, &w) in eq_tbl.iter().enumerate().take(count) {
        if let Some(slot) = weights.get_mut(start + (high << low_log) + low_row) {
            *slot = w;
        }
    }
}

fn validate_prefix_bit_sums_dims(
    words_len: usize,
    weights_len: usize,
    live: usize,
    stride: usize,
    offset: usize,
) -> Result<(), BigintScheduleError> {
    let _ = u32::try_from(live)
        .map_err(|_| BigintScheduleError::Shape("prefix bit sums live overflow"))?;
    let _ = u32::try_from(stride)
        .map_err(|_| BigintScheduleError::Shape("prefix bit sums stride overflow"))?;
    let _ = u32::try_from(offset)
        .ok()
        .filter(|&v| v < PREFIX_BIT_SUMS_DELTA_FLAG)
        .ok_or(BigintScheduleError::Shape(
            "prefix bit sums offset overflow",
        ))?;
    if live > 0 {
        let required_words = live.checked_mul(stride).ok_or(BigintScheduleError::Shape(
            "prefix bit sums word span overflow",
        ))?;
        if offset >= stride || words_len < required_words || weights_len < live {
            return Err(BigintScheduleError::Shape(
                "prefix bit sums input slice out of bounds",
            ));
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "device context, old/delta words, weights, fault latch, output table, dims, and batch"
)]
fn eval_prefix_bit_sums_batch(
    ctx: &ProofContext,
    old_words: &DeviceTable<u64>,
    delta_words: &DeviceTable<u64>,
    record_weights: &DeviceTable<F128>,
    fault: &DeviceTable<u32>,
    out: &DeviceTable<F128>,
    live: usize,
    old_stride: usize,
    delta_stride: usize,
    jobs: &[BigintPrefixBitSumsJob],
) -> Result<(), BigintScheduleError> {
    if jobs.is_empty() {
        return Ok(());
    }
    if jobs.len() > PREFIX_BIT_SUMS_MAX_BATCH {
        return Err(BigintScheduleError::Shape(
            "prefix bit sums batch exceeds limit",
        ));
    }
    let live_u32 = u32::try_from(live)
        .map_err(|_| BigintScheduleError::Shape("prefix bit sums live overflow"))?;
    let old_stride_u32 = u32::try_from(old_stride)
        .map_err(|_| BigintScheduleError::Shape("prefix bit sums stride overflow"))?;
    let delta_stride_u32 = u32::try_from(delta_stride)
        .map_err(|_| BigintScheduleError::Shape("prefix bit sums stride overflow"))?;
    let job_count = u32::try_from(jobs.len())
        .map_err(|_| BigintScheduleError::Shape("prefix bit sums batch exceeds limit"))?;
    let mut job_array = [BigintPrefixBitSumsJob::default(); PREFIX_BIT_SUMS_MAX_BATCH];
    for (dst, &job) in job_array.iter_mut().zip(jobs) {
        let is_delta = (job.word_offset & PREFIX_BIT_SUMS_DELTA_FLAG) != 0;
        let offset = (job.word_offset & !PREFIX_BIT_SUMS_DELTA_FLAG) as usize;
        let (words_len, stride) = if is_delta {
            (delta_words.len(), delta_stride)
        } else {
            (old_words.len(), old_stride)
        };
        validate_prefix_bit_sums_dims(words_len, record_weights.len(), live, stride, offset)?;
        let out_end = (job.out_offset as usize)
            .checked_add(PREFIX_BIT_SUMS_LEN)
            .ok_or(BigintScheduleError::Shape("prefix offset overflow"))?;
        if out_end > out.len() {
            return Err(BigintScheduleError::Shape(
                "prefix bit sums output slice out of bounds",
            ));
        }
        *dst = job;
    }
    let args = BigintPrefixBitSumsArgs {
        old_words: old_words.device().cast(),
        delta_words: delta_words.device().cast(),
        record_weights: record_weights.device().cast(),
        fault: fault.device().cast_mut().cast(),
        out: out.device_mut().cast(),
        live: live_u32,
        old_stride: old_stride_u32,
        delta_stride: delta_stride_u32,
        job_count,
        jobs: job_array,
    };
    let tables = [
        old_words.ordered_fields(),
        delta_words.ordered_fields(),
        record_weights.clone(),
        out.clone(),
        fault.ordered_fields(),
    ];
    dispatch_kernel(ctx, "bjg_bigint_prefix_bit_sums", tables.iter(), |stream| {
        // SAFETY: all tables belong to `ctx`, match validated lengths, and are ordered on `stream`.
        unsafe { launch_prefix_bit_sums(&args, stream) }
    })?;
    Ok(())
}

struct BoundLinkScratch {
    ctx: ProofContext,
    expected_identity: HistoryIdentity,
    expected_invocation: u64,
    layout: ClassLinkScratchLayout,
}

/// Resident implementation of `ResidentBigintBridge` backed solely by device views and
/// live or verifier-replayed resident arithmetic (zero host witness, zero legacy context).
pub struct ResidentBridge {
    counts: BigintCounts,
    views: Mutex<Vec<ResidentBigintPortView>>,
    providers: Vec<PortedProvider>,
    arithmetic: Mutex<Option<ResidentArithmetic>>,
    registration: Mutex<Option<(RegistrationGate, CursorToken)>>,
    link_scratch: Mutex<Option<BoundLinkScratch>>,
    session: Mutex<Option<Weak<ResidentBigintSession>>>,
}

impl Debug for ResidentBridge {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        let views = self.views.lock().unwrap_or_else(PoisonError::into_inner);
        f.debug_struct("ResidentBridge")
            .field("counts", &self.counts)
            .field("views", &*views)
            .field("providers", &self.providers.len())
            .finish_non_exhaustive()
    }
}

impl ResidentBridge {
    pub fn new(
        placement: &BigintPlacement,
        views: Vec<ResidentBigintPortView>,
        arithmetic: Option<IntegerRun>,
    ) -> Result<Self, BigintScheduleError> {
        Self::with_arithmetic(
            placement,
            views,
            arithmetic.map(|run| ResidentArithmetic::Cached(Box::new(run))),
        )
    }

    pub fn with_arithmetic(
        placement: &BigintPlacement,
        views: Vec<ResidentBigintPortView>,
        arithmetic: Option<ResidentArithmetic>,
    ) -> Result<Self, BigintScheduleError> {
        if views.len() != placement.ported().count() {
            return Err(BigintScheduleError::Shape(
                "resident bridge view count disagrees with placement",
            ));
        }
        for (class, view) in placement.ported().zip(&views) {
            if class.ordinal() != view.ordinal() || class.live() as usize != view.live() {
                return Err(BigintScheduleError::Shape(
                    "resident bridge view order disagrees with placement",
                ));
            }
            view.check_fault()?;
        }
        let providers = ported_providers(placement)?;
        Ok(Self {
            counts: *placement.counts(),
            views: Mutex::new(views),
            providers,
            arithmetic: Mutex::new(arithmetic),
            registration: Mutex::new(None),
            link_scratch: Mutex::new(None),
            session: Mutex::new(None),
        })
    }

    pub fn with_registration(
        self,
        gate: RegistrationGate,
        token: CursorToken,
    ) -> Result<Self, BigintScheduleError> {
        let mut slot = self
            .registration
            .lock()
            .map_err(|_| BigintScheduleError::DeviceFault)?;
        *slot = Some((gate, token));
        drop(slot);
        Ok(self)
    }

    /// Constructs a resident bridge bound directly to a move-only
    /// `RegistrationGate` + `CursorToken` so `register` emits independent
    /// receipt provenance verified by strict session checks.
    pub fn with_bound_registration(
        placement: &BigintPlacement,
        views: Vec<ResidentBigintPortView>,
        arithmetic: Option<IntegerRun>,
        gate: RegistrationGate,
        token: CursorToken,
    ) -> Result<Self, BigintScheduleError> {
        Self::new(placement, views, arithmetic)?.with_registration(gate, token)
    }

    pub fn bind_session(
        &self,
        session: Weak<ResidentBigintSession>,
    ) -> Result<(), BigintScheduleError> {
        let mut slot = self
            .session
            .lock()
            .map_err(|_| BigintScheduleError::DeviceFault)?;
        *slot = Some(session);
        Ok(())
    }

    pub fn bind_link_scratch(
        &self,
        ctx: ProofContext,
        expected_identity: HistoryIdentity,
        expected_invocation: u64,
        layout: ClassLinkScratchLayout,
    ) -> Result<(), BigintScheduleError> {
        {
            let views = self
                .views
                .lock()
                .map_err(|_| BigintScheduleError::DeviceFault)?;
            for view in views.iter() {
                view.verify_binding(expected_identity, expected_invocation)?;
                if !ctx.same_context(&view.headers().ctx) {
                    return Err(BigintScheduleError::Shape(
                        "link scratch context disagrees with resident port view",
                    ));
                }
            }
        }
        let mut slot = self
            .link_scratch
            .lock()
            .map_err(|_| BigintScheduleError::DeviceFault)?;
        *slot = Some(BoundLinkScratch {
            ctx,
            expected_identity,
            expected_invocation,
            layout,
        });
        Ok(())
    }

    pub fn views(&self) -> Vec<ResidentBigintPortView> {
        self.views
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }

    pub(crate) fn clear_views(&self) {
        self.views
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
    }
}

pub struct ResidentBridgeRun {
    registered: RegisteredBigint,
    providers: Vec<PortedProvider>,
    pending: Option<(PendingCycleClaim, F128, Vec<F128>)>,
    provenance: Option<BigintRegistrationProvenance>,
    session: Option<Weak<ResidentBigintSession>>,
}

impl ResidentBridgeRun {
    pub fn new(registered: RegisteredBigint, providers: Vec<PortedProvider>) -> Self {
        Self {
            registered,
            providers,
            pending: None,
            provenance: None,
            session: None,
        }
    }

    pub fn from_receipt(
        receipt: BigintRegistrationReceipt,
        providers: Vec<PortedProvider>,
    ) -> Self {
        Self::from_receipt_with_session(receipt, providers, None)
    }

    fn from_receipt_with_session(
        receipt: BigintRegistrationReceipt,
        providers: Vec<PortedProvider>,
        session: Option<Weak<ResidentBigintSession>>,
    ) -> Self {
        let provenance = BigintRegistrationProvenance {
            proof: receipt.proof,
            generation: receipt.generation,
            vector_start: receipt.vector_start,
            proof_start: receipt.proof_range.start,
            proof_end: receipt.proof_range.end,
        };
        Self {
            registered: receipt.registered,
            providers,
            pending: None,
            provenance: Some(provenance),
            session,
        }
    }

    fn with_session(
        registered: RegisteredBigint,
        providers: Vec<PortedProvider>,
        session: Option<Weak<ResidentBigintSession>>,
    ) -> Self {
        Self {
            registered,
            providers,
            pending: None,
            provenance: None,
            session,
        }
    }

    pub fn prepare_finish(
        self,
        families: &FamilyDescriptor,
        cycle: BigintCycleValues,
        r_3: &[F128],
        record_members: Option<Vec<Box<dyn HostedProver>>>,
        transcript: &mut BinaryJoltTranscript,
        vectors: &mut VectorProver,
    ) -> Result<ResidentBigintFinished, BigintScheduleError> {
        let (pending, exit, exit_fields) = self.pending.ok_or(BigintScheduleError::Shape(
            "missing finished prefix state before preparing records",
        ))?;
        let placement = families
            .bigint_placement()
            .ok_or(BigintScheduleError::Shape("missing bigint placement"))?;
        let reductions: Vec<Arc<_>> = self
            .registered
            .prepare(
                placement,
                &cycle,
                &pending.r_bit,
                r_3,
                (transcript, vectors),
            )?
            .into_iter()
            .map(Arc::new)
            .collect();
        if let Some(session) = self.session.as_ref().and_then(Weak::upgrade) {
            session.bind_record_reductions(&reductions)?;
        }
        let record_members = if let Some(members) = record_members {
            if members.len() != reductions.len() {
                return Err(BigintScheduleError::Shape(
                    "record member count disagrees with prepared reductions",
                ));
            }
            members
        } else {
            if placement.classes().len() != reductions.len() {
                return Err(BigintScheduleError::Shape(
                    "bigint placement class count disagrees with prepared reductions",
                ));
            }
            placement
                .classes()
                .iter()
                .zip(&reductions)
                .map(|(class, reduction)| {
                    Box::new(ResidentHostedMember {
                        spec: ResidentMemberSpec::Record(ResidentBigintRecordSpec {
                            ordinal: class.ordinal(),
                            indicator_count: reduction.read_count(),
                            log_records: reduction.shape().log_records(),
                            live: reduction.shape().live(),
                        }),
                        degrees: reduction.degrees().to_vec(),
                        input: reduction.input_claim(),
                        exits: false,
                        role: "resident bigint record member",
                    }) as Box<dyn HostedProver>
                })
                .collect()
        };
        let columns = increment_claim(cycle.inc, families, &pending.r_bit, transcript)
            .map_err(BinaryJoltVerifierError::from)?;
        let port_exit = PortExit::from_fields(
            placement.ported().count() + families.keccak_ports().len(),
            exit_fields,
        )
        .map_err(BinaryJoltVerifierError::from)?;
        let indicators = vec![Vec::new(); reductions.len()];
        let proof = BigintBridgeProof {
            exit,
            port_exit,
            cycle,
            indicators,
        };
        let port_prefix =
            (!proof.port_exit.deltas.is_empty()).then_some((self.registered, pending));
        Ok(ResidentBigintFinished {
            proof,
            claims: Vec::new(),
            columns,
            reductions,
            record_members,
            port_prefix,
        })
    }
}

impl ResidentBigintBridge for ResidentBridge {
    fn counts(&self) -> BigintCounts {
        self.counts
    }

    fn prove_arithmetic(
        &self,
        families: &FamilyDescriptor,
        transcript: &mut BinaryJoltTranscript,
        vectors: &mut VectorProver,
    ) -> Result<IntegerRun, BinaryJoltProverError> {
        if families.bigint_placement().is_none() {
            return Err(BinaryJoltProverError::Device(Box::new(
                BigintScheduleError::Shape("missing bigint placement for resident arithmetic"),
            )));
        }
        let source = {
            let mut slot = self.arithmetic.lock().map_err(|_| {
                BinaryJoltProverError::Device(Box::new(BigintScheduleError::DeviceFault))
            })?;
            slot.take().ok_or_else(|| {
                BinaryJoltProverError::Device(Box::new(BigintScheduleError::Shape(
                    "resident arithmetic run missing or already consumed",
                )))
            })?
        };
        let before = EndState::capture(transcript).map_err(|_| {
            BinaryJoltProverError::Device(Box::new(BigintScheduleError::StaleCursor {
                site: "ResidentBridge::prove_arithmetic(before)",
            }))
        })?;
        let run = match source {
            ResidentArithmetic::Live(prove) => prove(families, transcript, vectors)?,
            ResidentArithmetic::Cached(run) => {
                let proof = run.arithmetic_proof().ok_or_else(|| {
                    BinaryJoltProverError::Device(Box::new(BigintScheduleError::Shape(
                        "cached resident arithmetic run is missing its ArithmeticProof",
                    )))
                })?;
                let front = verify_bigint_arithmetic(families, proof, transcript)
                    .map_err(BinaryJoltVerifierError::from)?;
                if run.normalized() != Some(&front.normalized) {
                    return Err(BinaryJoltProverError::Device(Box::new(
                        BigintScheduleError::PoisonedEndpoint {
                            reason:
                                "cached resident arithmetic leaves disagree with replayed proof",
                        },
                    )));
                }
                *run
            }
        };
        let after = EndState::capture(transcript).map_err(|_| {
            BinaryJoltProverError::Device(Box::new(BigintScheduleError::StaleCursor {
                site: "ResidentBridge::prove_arithmetic(after)",
            }))
        })?;
        if after == before {
            return Err(BinaryJoltProverError::Device(Box::new(
                BigintScheduleError::StaleCursor {
                    site: "ResidentBridge::prove_arithmetic did not advance transcript",
                },
            )));
        }
        Ok(run)
    }

    fn register(
        &self,
        families: &FamilyDescriptor,
        leaves: &NormalizedLeaves,
        transcript: &mut BinaryJoltTranscript,
        vectors: &mut VectorProver,
    ) -> Result<Box<dyn ResidentBigintRun>, BinaryJoltProverError> {
        let placement = families.bigint_placement().ok_or_else(|| {
            BinaryJoltProverError::Device(Box::new(BigintScheduleError::Shape(
                "missing bigint placement",
            )))
        })?;
        let registration = self
            .registration
            .lock()
            .map_err(|_| BinaryJoltProverError::Device(Box::new(BigintScheduleError::DeviceFault)))?
            .take();
        let session_weak = self
            .session
            .lock()
            .map_err(|_| BinaryJoltProverError::Device(Box::new(BigintScheduleError::DeviceFault)))?
            .clone();
        let session = session_weak.as_ref().and_then(Weak::upgrade);
        let registration = match registration {
            Some(pair) => Some(pair),
            None => session
                .as_ref()
                .map(|s| s.take_registration())
                .transpose()
                .map_err(|e| BinaryJoltProverError::Device(Box::new(e)))?
                .flatten(),
        };
        if let Some((mut gate, token)) = registration {
            let (_next, receipt) = gate
                .register_bigint(token, placement, &leaves.bigint_native, transcript, vectors)
                .map_err(|err| BinaryJoltProverError::Device(Box::new(err)))?;
            if let Some(session) = &session {
                session
                    .record_gathers(receipt.registered.gathers())
                    .map_err(|e| BinaryJoltProverError::Device(Box::new(e)))?;
            }
            return Ok(Box::new(ResidentBridgeRun::from_receipt_with_session(
                receipt,
                self.providers.clone(),
                session_weak,
            )));
        }
        let registered =
            RegisteredBigint::register(placement, &leaves.bigint_native, (transcript, vectors))?;
        if let Some(session) = &session {
            session
                .record_gathers(registered.gathers())
                .map_err(|e| BinaryJoltProverError::Device(Box::new(e)))?;
        }
        Ok(Box::new(ResidentBridgeRun::with_session(
            registered,
            self.providers.clone(),
            session_weak,
        )))
    }

    fn class_link_target(
        &self,
        link: &ClassLink,
        draw: &ClassLinkDraw,
        r_bit: &[F128],
    ) -> Result<F128, BinaryJoltProverError> {
        let dev_err = |e: BigintScheduleError| BinaryJoltProverError::Device(Box::new(e));
        let view = self
            .views
            .lock()
            .map_err(|_| dev_err(BigintScheduleError::DeviceFault))?
            .iter()
            .find(|view| view.family_id() == link.family)
            .cloned()
            .ok_or_else(|| {
                dev_err(BigintScheduleError::Shape(
                    "missing resident port view for class link family",
                ))
            })?;
        if draw.r_link.len() != link.record_bits
            || draw.registers.len() != link.registers.len()
            || r_bit.len() != 6
        {
            return Err(dev_err(BigintScheduleError::Shape(
                "class link draw or r_bit disagrees with link shape",
            )));
        }
        let slot = self
            .link_scratch
            .lock()
            .map_err(|_| dev_err(BigintScheduleError::DeviceFault))?;
        let scratch = slot.as_ref().ok_or_else(|| {
            dev_err(BigintScheduleError::Shape(
                "resident bridge missing device scratch binding for class link target",
            ))
        })?;
        if view.live() == 0 {
            view.verify_binding(scratch.expected_identity, scratch.expected_invocation)
                .map_err(dev_err)?;
            return Ok(F128::zero());
        }
        let r_bit_dev = DeviceTable::from_host(&scratch.ctx, scratch.layout.r_bit_id, r_bit)
            .map_err(|e| dev_err(BigintScheduleError::Gpu(e)))?;
        let r_link_dev = if draw.r_link.is_empty() {
            None
        } else {
            Some(
                DeviceTable::from_host(&scratch.ctx, scratch.layout.r_link_id, &draw.r_link)
                    .map_err(|e| dev_err(BigintScheduleError::Gpu(e)))?,
            )
        };
        let reg_alphas_dev =
            DeviceTable::from_host(&scratch.ctx, scratch.layout.reg_alphas_id, &draw.registers)
                .map_err(|e| dev_err(BigintScheduleError::Gpu(e)))?;
        eval_class_link_target(
            &scratch.ctx,
            scratch.expected_identity,
            scratch.expected_invocation,
            &view,
            &r_bit_dev,
            r_link_dev.as_ref(),
            &reg_alphas_dev,
            scratch.layout.split_eq_id,
            scratch.layout.partials_id,
            scratch.layout.out_id,
        )
        .map_err(dev_err)
    }
}

impl ResidentBigintRun for ResidentBridgeRun {
    fn registered(&self) -> &RegisteredBigint {
        &self.registered
    }

    fn registration_provenance(&self) -> Option<BigintRegistrationProvenance> {
        self.provenance
    }

    fn prefix_members(&mut self) -> Result<Vec<Box<dyn HostedProver>>, BinaryJoltProverError> {
        let ported_classes = self.providers.len();
        let members = self
            .registered
            .gathers()
            .iter()
            .enumerate()
            .map(|(gather_index, gather)| {
                let exit_fields = if ported_classes == 0 {
                    0
                } else if gather.source == SourceId::RamPost {
                    1 + ported_classes
                } else {
                    1
                };
                Box::new(ResidentHostedMember {
                    spec: ResidentMemberSpec::Prefix(ResidentBigintPrefixSpec {
                        gather_index,
                        exit_fields,
                    }),
                    degrees: GATHER_DEGREES.to_vec(),
                    input: gather.value,
                    exits: true,
                    role: "resident bigint prefix gather",
                }) as Box<dyn HostedProver>
            })
            .collect();
        Ok(members)
    }

    fn finish_prefix(
        &mut self,
        r_bit: &[F128],
        alphas: &[F128],
        exit: F128,
        exit_fields: Vec<F128>,
        residual: F128,
    ) -> Result<(), BinaryJoltProverError> {
        if r_bit.len() != 6 || alphas.len() != self.registered.gathers().len() {
            return Err(BinaryJoltProverError::Device(Box::new(
                BigintScheduleError::Shape("invalid resident prefix finish inputs"),
            )));
        }
        if let Some(session) = self.session.as_ref().and_then(Weak::upgrade) {
            session
                .record_pending(r_bit, alphas)
                .map_err(|e| BinaryJoltProverError::Device(Box::new(e)))?;
        }
        self.pending = Some((
            PendingCycleClaim {
                r_bit: r_bit.to_vec(),
                alphas: alphas.to_vec(),
                residual,
            },
            exit,
            exit_fields,
        ));
        Ok(())
    }

    fn cycle_member(
        &mut self,
        families: &FamilyDescriptor,
    ) -> Result<Box<dyn HostedProver>, BinaryJoltProverError> {
        let (pending, _, _) = self.pending.as_ref().ok_or_else(|| {
            BinaryJoltProverError::Device(Box::new(BigintScheduleError::Shape(
                "prefix must finish before building resident cycle member",
            )))
        })?;
        Ok(Box::new(ResidentHostedMember {
            spec: ResidentMemberSpec::Cycle(ResidentBigintCycleSpec {
                log_t: families.log_T(),
                ported_classes: self.providers.len(),
                sends_scalar_cells: BigintCycleValues::sends_scalar_cells(families),
            }),
            degrees: vec![CYCLE_DEGREE; families.log_T()],
            input: pending.residual,
            exits: false,
            role: "resident bigint cycle join",
        }))
    }

    fn memory(&self) -> Result<Option<RamMemoryRead<F128>>, BinaryJoltProverError> {
        let (Some((pending, _, _)), Some(mut memory)) = (&self.pending, self.memory_target()?)
        else {
            return Ok(None);
        };
        let gathers = pending
            .alphas
            .iter()
            .copied()
            .zip(self.registered.gathers());
        memory.words = memory_words(gathers, &self.providers, &pending.r_bit)?;
        Ok(Some(memory))
    }

    fn memory_target(&self) -> Result<Option<RamMemoryRead<F128>>, BinaryJoltProverError> {
        let Some((_, _, exit_fields)) = &self.pending else {
            return Ok(None);
        };
        let Some(&target) = exit_fields.first() else {
            return Ok(None);
        };
        Ok(Some(RamMemoryRead {
            fold: F128::zero(),
            target,
            words: Vec::new(),
        }))
    }

    fn prepare_records(
        self: Box<Self>,
        families: &FamilyDescriptor,
        cycle: BigintCycleValues,
        r_3: &[F128],
        transcript: &mut BinaryJoltTranscript,
        vectors: &mut VectorProver,
    ) -> Result<ResidentBigintFinished, BinaryJoltProverError> {
        (*self)
            .prepare_finish(families, cycle, r_3, None, transcript, vectors)
            .map_err(|e| BinaryJoltProverError::Device(Box::new(e)))
    }
}

/// Validates and stages device-resident Xbigint prefix gather tables onto `session` for `router.slots`.
pub fn stage_resident_bigint_slots(
    session: &CudaSession<'_>,
    proof: ProofScope,
    fields: DeviceTable<F128>,
    pairs: u32,
    members: usize,
    shares: usize,
) -> Result<(), BigintScheduleError> {
    let tables = ResidentPrefixTables::new(fields, pairs, members, shares, GATHER_DEGREES.len())?;
    session.stage_resident_slots_prefix(proof, tables);
    Ok(())
}

/// Validates and stages concrete resident Xbigint cycle-join / port-link producers onto `session`
/// for `router.cycles`.
pub fn stage_resident_bigint_cycles(
    session: &CudaSession<'_>,
    proof: ProofScope,
    attachments: Vec<ResidentCycleAttachment>,
) -> Result<(), BigintScheduleError> {
    if attachments.is_empty() {
        return Err(BigintScheduleError::Shape(
            "cannot stage empty resident router.cycles attachment list",
        ));
    }
    session.stage_resident_cycles(proof, attachments);
    Ok(())
}
