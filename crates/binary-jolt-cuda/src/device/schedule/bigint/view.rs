//! Resident Xbigint port view over Z2's family-ranked RAM history and schedule handles.
//! All validated fields are private and bound to an active `HistoryIdentity`, `invocation`,
//! and mandatory Z2 fault latch, with zero legacy context or host-witness dependency.

use binary_jolt_arith::family::segments::Rect;
use binary_jolt_isa::{BigintFlavour, PortCall};
use binary_jolt_prover::prover::bigint::ports::class_flavour;
use binary_jolt_verifier::bitz::bigint::pointer::BigintPointer;
use binary_jolt_verifier::bitz::bigint::BigintClassPlacement;
use binary_jolt_verifier::format::FORMAT_EPOCH;
use binary_jolt_verifier::stages::memory::read::RamPortPlan;
use jolt_field::F128;

use super::BigintScheduleError;
use crate::device::schedule::ram::ports::history::HistoryIdentity;
use crate::device::schedule::ram::ports::indexed::{
    FamilyHistory, RetainedFamily, RetainedHeaders,
};
use crate::device::DeviceTable;

/// Unchecked schedule-site handles passed into [`ResidentBigintPortView::with_handles`].
#[derive(Clone, Debug, Default)]
pub struct PortScheduleHandlesInput {
    pub class_tau: Option<DeviceTable<F128>>,
    pub pushed_weights: Option<DeviceTable<F128>>,
    pub memory_fold: Option<DeviceTable<F128>>,
    pub target: Option<DeviceTable<F128>>,
    pub r_bit: Option<DeviceTable<F128>>,
    pub r_3: Option<DeviceTable<F128>>,
    pub r_4: Option<DeviceTable<F128>>,
    pub r_5: Option<DeviceTable<F128>>,
    pub a_ram: Option<DeviceTable<F128>>,
    pub r_link: Option<DeviceTable<F128>>,
    pub protected_mu: Option<DeviceTable<F128>>,
    pub residual_mu_prime: Option<DeviceTable<F128>>,
}

/// Validated, immutable device handles bound at their schedule sites for one Xbigint class.
#[derive(Clone, Debug, Default)]
pub struct PortScheduleHandles {
    class_tau: Option<DeviceTable<F128>>,
    pushed_weights: Option<DeviceTable<F128>>,
    memory_fold: Option<DeviceTable<F128>>,
    target: Option<DeviceTable<F128>>,
    r_bit: Option<DeviceTable<F128>>,
    r_3: Option<DeviceTable<F128>>,
    r_4: Option<DeviceTable<F128>>,
    r_5: Option<DeviceTable<F128>>,
    a_ram: Option<DeviceTable<F128>>,
    r_link: Option<DeviceTable<F128>>,
    protected_mu: Option<DeviceTable<F128>>,
    residual_mu_prime: Option<DeviceTable<F128>>,
}

impl PortScheduleHandles {
    pub fn validate(
        input: PortScheduleHandlesInput,
        anchor: &DeviceTable<u32>,
        record_bits: usize,
        log_t: usize,
        address_bits: usize,
    ) -> Result<Self, BigintScheduleError> {
        let check = |table: &Option<DeviceTable<F128>>, expected: Option<usize>, name| {
            let Some(table) = table else {
                return Ok(());
            };
            if !anchor.ctx.same_context(&table.ctx) {
                return Err(BigintScheduleError::Shape(name));
            }
            if let Some(len) = expected {
                if table.len() != len {
                    return Err(BigintScheduleError::Shape(name));
                }
            }
            Ok(())
        };
        check(&input.class_tau, Some(record_bits), "class_tau handle")?;
        check(&input.pushed_weights, None, "pushed_weights handle")?;
        check(&input.memory_fold, Some(1), "memory_fold handle")?;
        check(&input.target, Some(1), "target handle")?;
        check(&input.r_bit, Some(6), "r_bit handle")?;
        check(&input.r_3, Some(log_t), "r_3 handle")?;
        check(&input.r_4, Some(log_t), "r_4 handle")?;
        check(&input.r_5, Some(log_t), "r_5 handle")?;
        check(&input.a_ram, Some(address_bits), "a_ram handle")?;
        check(&input.r_link, Some(record_bits), "r_link handle")?;
        check(&input.protected_mu, Some(1), "protected_mu handle")?;
        check(
            &input.residual_mu_prime,
            Some(1),
            "residual_mu_prime handle",
        )?;
        Ok(Self {
            class_tau: input.class_tau,
            pushed_weights: input.pushed_weights,
            memory_fold: input.memory_fold,
            target: input.target,
            r_bit: input.r_bit,
            r_3: input.r_3,
            r_4: input.r_4,
            r_5: input.r_5,
            a_ram: input.a_ram,
            r_link: input.r_link,
            protected_mu: input.protected_mu,
            residual_mu_prime: input.residual_mu_prime,
        })
    }

    pub fn class_tau(&self) -> Option<&DeviceTable<F128>> {
        self.class_tau.as_ref()
    }
    pub fn pushed_weights(&self) -> Option<&DeviceTable<F128>> {
        self.pushed_weights.as_ref()
    }
    pub fn memory_fold(&self) -> Option<&DeviceTable<F128>> {
        self.memory_fold.as_ref()
    }
    pub fn target(&self) -> Option<&DeviceTable<F128>> {
        self.target.as_ref()
    }
    pub fn r_bit(&self) -> Option<&DeviceTable<F128>> {
        self.r_bit.as_ref()
    }
    pub fn r_3(&self) -> Option<&DeviceTable<F128>> {
        self.r_3.as_ref()
    }
    pub fn r_4(&self) -> Option<&DeviceTable<F128>> {
        self.r_4.as_ref()
    }
    pub fn r_5(&self) -> Option<&DeviceTable<F128>> {
        self.r_5.as_ref()
    }
    pub fn a_ram(&self) -> Option<&DeviceTable<F128>> {
        self.a_ram.as_ref()
    }
    pub fn r_link(&self) -> Option<&DeviceTable<F128>> {
        self.r_link.as_ref()
    }
    pub fn protected_mu(&self) -> Option<&DeviceTable<F128>> {
        self.protected_mu.as_ref()
    }
    pub fn residual_mu_prime(&self) -> Option<&DeviceTable<F128>> {
        self.residual_mu_prime.as_ref()
    }
}

/// Checked, immutable resident Xbigint class projection over Z2's family-ranked RAM history.
#[derive(Clone, Debug)]
pub struct ResidentBigintPortView {
    epoch: u32,
    identity: HistoryIdentity,
    invocation: u64,
    family_id: usize,
    ordinal: usize,
    flavour: BigintFlavour,
    readers: Vec<usize>,
    accessors: Vec<usize>,
    writer: usize,
    words: usize,
    record_log: usize,
    port_exponent: u8,
    live: usize,
    cycle_pointer: BigintPointer,
    base_pointers: Vec<BigintPointer>,
    delta_rect: Rect,
    advice_rects: Vec<(u32, Rect)>,
    headers: DeviceTable<u32>,
    old: Option<DeviceTable<u64>>,
    deltas: DeviceTable<u64>,
    fault: DeviceTable<u32>,
    handles: PortScheduleHandles,
}

impl ResidentBigintPortView {
    /// Constructs a resident view from Z2's full `FamilyHistory::Bigint` (available
    /// through `MEMORY_VALUE - 1`, carrying pre-call `old` words, `deltas`, and mandatory fault latch).
    pub fn from_history(
        identity: HistoryIdentity,
        invocation: u64,
        class: &BigintClassPlacement,
        history: FamilyHistory,
        fault: DeviceTable<u32>,
    ) -> Result<Self, BigintScheduleError> {
        let FamilyHistory::Bigint {
            headers,
            old,
            deltas,
        } = history
        else {
            return Err(BigintScheduleError::Shape(
                "expected FamilyHistory::Bigint for Xbigint port view",
            ));
        };
        Self::build(
            identity,
            invocation,
            class,
            headers,
            Some(old),
            deltas,
            fault,
        )
    }

    /// Constructs a late resident view from Z2's `IndexedProjection::family(slot)`
    /// (retained through `MEMORY_BYTECODE` after `old` words retire at Read, with mandatory fault latch).
    pub fn from_retained(
        identity: HistoryIdentity,
        invocation: u64,
        class: &BigintClassPlacement,
        retained: RetainedFamily<'_>,
        fault: DeviceTable<u32>,
    ) -> Result<Self, BigintScheduleError> {
        let Some(RetainedHeaders::Call(headers)) = retained.headers() else {
            return Err(BigintScheduleError::Shape(
                "expected RetainedHeaders::Call for Xbigint port view",
            ));
        };
        let Some(deltas) = retained.data() else {
            return Err(BigintScheduleError::Shape(
                "missing retained deltas for Xbigint port view",
            ));
        };
        if retained.live() != class.live() as usize {
            return Err(BigintScheduleError::Shape(
                "retained live count disagrees with class placement",
            ));
        }
        Self::build(
            identity,
            invocation,
            class,
            headers.clone(),
            None,
            deltas.clone(),
            fault,
        )
    }

    fn build(
        identity: HistoryIdentity,
        invocation: u64,
        class: &BigintClassPlacement,
        headers: DeviceTable<u32>,
        old: Option<DeviceTable<u64>>,
        deltas: DeviceTable<u64>,
        fault: DeviceTable<u32>,
    ) -> Result<Self, BigintScheduleError> {
        identity.check()?;
        if invocation == 0 {
            return Err(BigintScheduleError::Shape(
                "bigint port view requires a nonzero replay invocation",
            ));
        }
        let flavour = class_flavour(class)
            .map_err(|_| BigintScheduleError::Shape("invalid bigint class ordinal"))?;
        let call = PortCall::Bigint(flavour);
        let family_id = RamPortPlan::family(call);
        let tiles = class.ports().ok_or(BigintScheduleError::Shape(
            "bigint class placement lacks port tiles",
        ))?;
        let cycle_pointer = class
            .pointer()
            .ok_or(BigintScheduleError::Shape(
                "bigint class placement lacks cycle pointer",
            ))?
            .clone();
        let live = usize::try_from(class.live())
            .map_err(|_| BigintScheduleError::Shape("live count overflow"))?;
        let record_log = tiles.capacity_log() as usize;
        let port_exponent = u8::try_from(record_log + 1)
            .map_err(|_| BigintScheduleError::Shape("port exponent overflow"))?;
        if live > (1usize << record_log) {
            return Err(BigintScheduleError::Shape("live count outside record cube"));
        }

        let mut readers = Vec::new();
        let mut accessors = Vec::new();
        let mut writer = None;
        for (port_idx, spec) in call.ports().enumerate() {
            if spec.words != tiles.words() {
                return Err(BigintScheduleError::Shape(
                    "port word width disagrees with ISA spec",
                ));
            }
            accessors.push(port_idx);
            if spec.access.writes() {
                if writer.replace(port_idx).is_some() {
                    return Err(BigintScheduleError::Shape("multiple writer ports"));
                }
            } else {
                readers.push(port_idx);
            }
        }
        let writer = writer.ok_or(BigintScheduleError::Shape("missing writer port"))?;
        if writer != tiles.writer() || tiles.bases().len() != accessors.len() {
            return Err(BigintScheduleError::Shape(
                "writer or base count disagrees with placement",
            ));
        }

        if headers.len() != live * 4 {
            return Err(BigintScheduleError::Shape("headers length mismatch"));
        }
        if deltas.len() != live * tiles.words() || !headers.ctx.same_context(&deltas.ctx) {
            return Err(BigintScheduleError::Shape(
                "deltas length or context mismatch",
            ));
        }
        if let Some(old) = &old {
            if old.len() != live * accessors.len() * tiles.words()
                || !headers.ctx.same_context(&old.ctx)
            {
                return Err(BigintScheduleError::Shape(
                    "old words length or context mismatch",
                ));
            }
        }
        if fault.is_empty() || !headers.ctx.same_context(&fault.ctx) {
            return Err(BigintScheduleError::Shape(
                "fault latch empty or foreign context",
            ));
        }

        let view = Self {
            epoch: FORMAT_EPOCH,
            identity,
            invocation,
            family_id,
            ordinal: class.ordinal(),
            flavour,
            readers,
            accessors,
            writer,
            words: tiles.words(),
            record_log,
            port_exponent,
            live,
            cycle_pointer,
            base_pointers: tiles.bases().to_vec(),
            delta_rect: tiles.delta(),
            advice_rects: class.rects().to_vec(),
            headers,
            old,
            deltas,
            fault,
            handles: PortScheduleHandles::default(),
        };
        view.check_fault()?;
        Ok(view)
    }

    pub fn with_handles(
        mut self,
        handles: PortScheduleHandlesInput,
    ) -> Result<Self, BigintScheduleError> {
        self.check_fault()?;
        self.handles = PortScheduleHandles::validate(
            handles,
            &self.headers,
            self.record_log,
            self.identity.log_t as usize,
            self.identity.address_bits as usize,
        )?;
        Ok(self)
    }

    /// Verifies that this view is bound to the exact active `(identity, invocation)`
    /// without reading the device fault latch.
    pub fn verify_metadata(
        &self,
        expected: HistoryIdentity,
        invocation: u64,
    ) -> Result<(), BigintScheduleError> {
        if self.epoch != FORMAT_EPOCH || self.identity != expected || self.invocation != invocation
        {
            return Err(BigintScheduleError::GenerationMismatch);
        }
        Ok(())
    }

    /// Verifies that this view is bound to the exact active `(identity, invocation)` and
    /// that Z2's fault latch is clear.
    pub fn verify_binding(
        &self,
        expected: HistoryIdentity,
        invocation: u64,
    ) -> Result<(), BigintScheduleError> {
        self.verify_metadata(expected, invocation)?;
        self.check_fault()
    }

    pub fn check_fault(&self) -> Result<(), BigintScheduleError> {
        let words = self.fault.to_host()?;
        if words.first().copied().unwrap_or(0) != 0 {
            return Err(BigintScheduleError::DeviceFault);
        }
        Ok(())
    }

    pub fn epoch(&self) -> u32 {
        self.epoch
    }
    pub fn identity(&self) -> HistoryIdentity {
        self.identity
    }
    pub fn invocation(&self) -> u64 {
        self.invocation
    }
    pub fn family_id(&self) -> usize {
        self.family_id
    }
    pub fn ordinal(&self) -> usize {
        self.ordinal
    }
    pub fn flavour(&self) -> BigintFlavour {
        self.flavour
    }
    pub fn readers(&self) -> &[usize] {
        &self.readers
    }
    pub fn accessors(&self) -> &[usize] {
        &self.accessors
    }
    pub fn writer(&self) -> usize {
        self.writer
    }
    pub fn words(&self) -> usize {
        self.words
    }
    pub fn record_log(&self) -> usize {
        self.record_log
    }
    pub fn port_exponent(&self) -> u8 {
        self.port_exponent
    }
    pub fn live(&self) -> usize {
        self.live
    }
    pub fn port_count(&self) -> usize {
        self.accessors.len()
    }
    pub fn cycle_pointer(&self) -> &BigintPointer {
        &self.cycle_pointer
    }
    pub fn base_pointers(&self) -> &[BigintPointer] {
        &self.base_pointers
    }
    pub fn delta_rect(&self) -> Rect {
        self.delta_rect
    }
    pub fn advice_rects(&self) -> &[(u32, Rect)] {
        &self.advice_rects
    }
    pub fn handles(&self) -> &PortScheduleHandles {
        &self.handles
    }

    pub(crate) fn headers(&self) -> &DeviceTable<u32> {
        &self.headers
    }
    pub(crate) fn old(&self) -> Option<&DeviceTable<u64>> {
        self.old.as_ref()
    }
    pub(crate) fn deltas(&self) -> &DeviceTable<u64> {
        &self.deltas
    }
    pub(crate) fn fault(&self) -> &DeviceTable<u32> {
        &self.fault
    }
}
