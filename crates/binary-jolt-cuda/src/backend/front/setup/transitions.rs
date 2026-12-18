use std::collections::BTreeSet;

use binary_jolt_arith::LOG_SHEET_COLUMNS;
use binary_jolt_prover::prover::{FrontTicket, FrontTicketKey};
use binary_jolt_prover::stages::hosted::HostedOutcome;
use binary_jolt_verifier::bitz::auxiliary::AuxSource;
use binary_jolt_verifier::bitz::plan::BitzPlan;
use binary_jolt_verifier::bitz::sparse::EndpointValues;
use binary_jolt_verifier::stages::reduce::cycles::columns::ColumnsClaim;
use binary_jolt_verifier::whir::wire::WhirCommitment;
use jolt_field::F128;

use super::{
    ArithmeticRanges, ArithmeticRoute, ArithmeticSlots, AuxState, BoundPieceSlot, BridgeExit,
    ByteRange, ComposeHandoff, DuplexSlot, EndpointSlot, Front, FrontError, FrontParts,
    FrontReceipt, Lease, MainOpenReceipt, NativeAndTicks, OutcomeViews, ProofArena, RawAuxSpec,
    ReadyForOuter, ReceiptId, RecordViewSlot, Reduced, RegisteredRam, RegisteredX, ResidentFront,
    ResidentFrontAdapter, ResidentSetup, ResidentWriter, SparseOutcomeView, Stage, TensorSlot,
    TicketRegistry, Validated, WhirAuxSlot,
};
use crate::backend::front::coverage::validate_providers_against_history;
use crate::backend::outer::ResidentOuterAdapter;

fn check_no_overlap(bounds: &[(u64, u64)]) -> Stage<()> {
    for (i, &(a_off, a_len)) in bounds.iter().enumerate() {
        let a_end = a_off.checked_add(a_len).ok_or(FrontError::LeaseBounds)?;
        for &(b_off, b_len) in &bounds[i + 1..] {
            let b_end = b_off.checked_add(b_len).ok_or(FrontError::LeaseBounds)?;
            if a_off < b_end && b_off < a_end {
                return Err(FrontError::LeaseOverlap);
            }
        }
    }
    Ok(())
}

fn check_lease_binding<T>(
    lease: &Lease<'_, T>,
    key: FrontTicketKey,
    arena: &ProofArena,
) -> Stage<()> {
    if !lease.belongs_to_arena(arena) {
        return Err(FrontError::ForeignArena);
    }
    if lease.key != key {
        return Err(FrontError::StaleGeneration);
    }
    Ok(())
}

fn valid_sparse_endpoint_values(values: &[F128]) -> bool {
    values.try_into().map(EndpointValues::Decoder).is_ok()
        || values.try_into().map(EndpointValues::Comparison).is_ok()
        || values
            .try_into()
            .map(EndpointValues::SignedComparison)
            .is_ok()
}

impl<'p> ResidentSetup<'p, ReadyForOuter> {
    /// Consumes ordered hosted outer outcomes through [`ResidentOuterAdapter`]
    /// and advances into `Reduced`, poisoning the generation before releasing
    /// the exclusive writer if the hosted outcomes are malformed.
    pub(crate) fn finish_outer_hosted(
        mut self,
        adapter: ResidentOuterAdapter,
        outcomes: &[HostedOutcome],
        outer_receipt: ReceiptId,
    ) -> Stage<ResidentSetup<'p, Reduced>> {
        let views = match adapter.into_outcomes(outcomes, outer_receipt) {
            Ok(views) => views,
            Err(err) => {
                self.writer.poison(0x4933_000f);
                return Err(err);
            }
        };
        ResidentFrontAdapter::finish_outer(self, views)
    }
}

impl ResidentSetup<'_, Reduced> {
    /// Records an intervening batch receipt (e.g., `router.slots`, `router.cycles`,
    /// `memory.read`, `memory.value`, `memory.bytecode`, `reduce.cycles`) before `open`.
    pub(crate) fn record_batch_receipt(&mut self, batch: &'static str) -> Stage<()> {
        self.writer.record_once(batch, 1)
    }

    /// Returns the retained outer sparse endpoint claims normalized during `finish_outer`.
    pub(crate) fn sparse_outcomes(&self) -> &[SparseOutcomeView] {
        self.front
            .arithmetic
            .as_ref()
            .map_or(&[], |slots| slots.sparse_outcomes.as_slice())
    }

    /// Returns the retained auxiliary source, committed root bytes, and reduced
    /// [`ColumnsClaim`] waiting to be cryptographically verified at `open`.
    pub(crate) fn auxiliary_claim(&self) -> Option<(&AuxSource, &[u8], &ColumnsClaim)> {
        match &self.front.aux {
            AuxState::Reduced {
                source,
                root_bytes,
                claim,
                ..
            } => Some((source, root_bytes.as_slice(), claim.as_ref())),
            AuxState::Absent | AuxState::Committed { .. } => None,
        }
    }
}

impl<'p> ResidentFront<'p> for ResidentFrontAdapter {
    fn resolve(
        registry: &TicketRegistry,
        ticket: FrontTicket,
        arena: &'p ProofArena,
    ) -> Stage<ResidentSetup<'p, Front>> {
        let spec = registry.take(ticket)?;
        let key = spec.key;
        if !key.is_valid() || key.arena != arena.id() {
            return Err(FrontError::ForeignArena);
        }
        if arena.is_poisoned(key.generation) {
            return Err(FrontError::WriterPoisoned);
        }
        let duplex = spec.duplex.bind::<DuplexSlot>(key, arena)?;
        let mut all_bounds = vec![duplex.bounds()];

        let arithmetic = match spec.arithmetic {
            Some(arith) => {
                if arith.wire.arithmetic.len == 0 {
                    return Err(FrontError::FrontMismatch);
                }
                if let Some(ticks) = arith.wire.ticks {
                    if ticks.len == 0 || arith.wire.arithmetic.overlaps(ticks) {
                        return Err(FrontError::LeaseOverlap);
                    }
                }
                let records = arith.records.bind::<RecordViewSlot>(key, arena)?;
                let decoder = arith.decoder.bind::<BoundPieceSlot>(key, arena)?;
                let native = arith.native.bind::<EndpointSlot>(key, arena)?;
                let bigint_native = arith
                    .bigint_native
                    .map(|raw| raw.bind::<EndpointSlot>(key, arena))
                    .transpose()?;
                let auxiliary = arith
                    .auxiliary
                    .map(|raw| raw.bind::<TensorSlot>(key, arena))
                    .transpose()?;
                let sparse = arith.sparse.bind::<EndpointSlot>(key, arena)?;
                let advice = arith.advice.bind::<TensorSlot>(key, arena)?;
                for b in [
                    records.bounds(),
                    decoder.bounds(),
                    native.bounds(),
                    sparse.bounds(),
                    advice.bounds(),
                ] {
                    all_bounds.push(b);
                }
                if let Some(ref b) = bigint_native {
                    all_bounds.push(b.bounds());
                }
                if let Some(ref a) = auxiliary {
                    all_bounds.push(a.bounds());
                }
                Some(ArithmeticSlots {
                    plan_id: arith.plan_id,
                    route: arith.route,
                    wire: arith.wire,
                    records,
                    decoder,
                    native,
                    bigint_native,
                    auxiliary,
                    sparse,
                    advice,
                    normalized_identities: arith.normalized_identities,
                    decoder_separated: arith.decoder_separated,
                    sparse_outcomes: Vec::new(),
                })
            }
            None => None,
        };

        let aux = match spec.aux {
            RawAuxSpec::Absent => AuxState::Absent,
            RawAuxSpec::Committed {
                source,
                root_bytes,
                state,
            } => {
                let bound = state.bind::<WhirAuxSlot>(key, arena)?;
                all_bounds.push(bound.bounds());
                AuxState::Committed {
                    source,
                    root_bytes,
                    state: bound,
                }
            }
        };

        check_no_overlap(&all_bounds)?;
        let arena_ranges: Vec<ByteRange> = all_bounds
            .iter()
            .map(|&(offset, len)| ByteRange { offset, len })
            .collect();
        let mut extra_proof_ranges = Vec::new();
        if let Some(ref slots) = arithmetic {
            extra_proof_ranges.push(slots.wire.arithmetic);
            if let Some(ticks) = slots.wire.ticks {
                extra_proof_ranges.push(ticks);
            }
        }
        let mut writer = ResidentWriter::new(
            key,
            arena,
            duplex,
            spec.writer_ranges,
            arena_ranges,
            extra_proof_ranges,
        )?;
        arena.enqueue_ready(spec.ready);
        writer.record_once("front.resolved", 1)?;

        Ok(ResidentSetup {
            writer,
            front: FrontParts {
                arithmetic,
                aux,
                ready: FrontReceipt {
                    key,
                    ready: spec.ready,
                },
            },
            bridge: None,
            keccak: None,
            ram: None,
            phase: Front,
        })
    }

    fn validate_front(
        mut run: ResidentSetup<'p, Front>,
        plan: Option<&BitzPlan>,
        source: Option<&AuxSource>,
    ) -> Stage<ResidentSetup<'p, Validated>> {
        let result = validate_front_predicates(&run.front, plan, source);
        if let Err(err) = result {
            run.writer.poison(0x4933_0002);
            return Err(err);
        }
        run.writer.record_once("front.validated", 1)?;
        Ok(ResidentSetup {
            writer: run.writer,
            front: run.front,
            bridge: run.bridge,
            keccak: run.keccak,
            ram: run.ram,
            phase: Validated,
        })
    }

    fn compose(
        mut run: ResidentSetup<'p, Validated>,
        handoff: ComposeHandoff<'p>,
    ) -> Stage<ResidentSetup<'p, ReadyForOuter>> {
        let key = run.writer.key;
        let arena = run.writer.arena;
        let check = (|| -> Stage<(
            Option<RegisteredX<'p>>,
            Option<NativeAndTicks<'p>>,
            Option<RegisteredRam<'p>>,
        )> {
            let (bridge, bridge_receipt) = match handoff.bridge {
                Some((bridge, receipt)) => {
                    if bridge.key != key
                        || bridge.completion.id == 0
                        || bridge.completion.generation != key.generation
                        || receipt.generation() != key.generation
                    {
                        return Err(FrontError::StaleGeneration);
                    }
                    if bridge.placement == [0; 32] || bridge.placement != key.placement {
                        return Err(FrontError::FrontMismatch);
                    }
                    check_lease_binding(&bridge.gathers, key, arena)?;
                    check_lease_binding(&bridge.coefficients, key, arena)?;
                    check_lease_binding(&bridge.tensors, key, arena)?;
                    check_no_overlap(&[
                        bridge.gathers.bounds(),
                        bridge.coefficients.bounds(),
                        bridge.tensors.bounds(),
                    ])?;
                    (Some(bridge), Some(receipt))
                }
                None => (None, None),
            };
            if handoff.registration_scheduled != bridge.is_some() {
                return Err(FrontError::RegistrationOrder);
            }
            let (keccak, z_history) = if let Some(keccak) = handoff.keccak {
                if keccak.key != key
                    || keccak.completion.id == 0
                    || keccak.completion.generation != key.generation
                {
                    return Err(FrontError::StaleGeneration);
                }
                if !keccak.pending_split_consumed {
                    return Err(FrontError::SplitNotConsumed);
                }
                let Some(ref history) = handoff.z_history else {
                    return Err(FrontError::ProviderMismatch);
                };
                validate_providers_against_history(&keccak.providers, history)?;
                (Some(keccak), Some(history))
            } else {
                if handoff.z_history.is_some() {
                    return Err(FrontError::ProviderMismatch);
                }
                (None, None)
            };
            let ram = if let Some((ram, exit)) = handoff.ram {
                let Some(ref k) = keccak else {
                    return Err(FrontError::RegistrationOrder);
                };
                if ram.key != key
                    || ram.receipt.id == 0
                    || ram.receipt.generation != key.generation
                    || exit.generation() != key.generation
                {
                    return Err(FrontError::StaleGeneration);
                }
                if let Some(history) = z_history {
                    if ram.trace != history.trace_len {
                        return Err(FrontError::ProviderMismatch);
                    }
                }
                check_lease_binding(&ram.gathers[0], key, arena)?;
                check_lease_binding(&ram.gathers[1], key, arena)?;
                check_lease_binding(&ram.geometry, key, arena)?;
                check_lease_binding(&ram.providers, key, arena)?;
                check_lease_binding(&ram.claims, key, arena)?;
                if k.completion.id >= ram.receipt.id {
                    return Err(FrontError::RegistrationOrder);
                }
                match (handoff.registration_scheduled, exit, bridge_receipt) {
                    (true, BridgeExit::Registered(reg), Some(expected)) if reg == expected => {
                        let Some(ref b) = bridge else {
                            return Err(FrontError::RegistrationOrder);
                        };
                        let ordered = if handoff.shared_ticks {
                            // Shared ticks: Keccak native -> Xbigint -> Keccak RAM.
                            k.completion.id < b.completion.id && b.completion.id < ram.receipt.id
                        } else {
                            // Unshared cursor: Xbigint -> Keccak native -> Keccak RAM.
                            b.completion.id < k.completion.id && k.completion.id < ram.receipt.id
                        };
                        if !ordered {
                            return Err(FrontError::RegistrationOrder);
                        }
                    }
                    (false, BridgeExit::Absent(_), None) => {}
                    _ => return Err(FrontError::RegistrationOrder),
                }
                check_no_overlap(&[
                    ram.gathers[0].bounds(),
                    ram.gathers[1].bounds(),
                    ram.geometry.bounds(),
                    ram.providers.bounds(),
                    ram.claims.bounds(),
                ])?;
                Some(ram)
            } else {
                if keccak.is_some() {
                    return Err(FrontError::RegistrationOrder);
                }
                if handoff.shared_ticks && bridge.is_some() {
                    return Err(FrontError::RegistrationOrder);
                }
                None
            };
            let mut extra_bounds = Vec::new();
            if let Some(ref b) = bridge {
                extra_bounds.extend([
                    b.gathers.bounds(),
                    b.coefficients.bounds(),
                    b.tensors.bounds(),
                ]);
            }
            if let Some(ref r) = ram {
                extra_bounds.extend([
                    r.gathers[0].bounds(),
                    r.gathers[1].bounds(),
                    r.geometry.bounds(),
                    r.providers.bounds(),
                    r.claims.bounds(),
                ]);
            }
            check_no_overlap(&extra_bounds)?;
            let extra_ranges: Vec<ByteRange> = extra_bounds
                .into_iter()
                .map(|(offset, len)| ByteRange { offset, len })
                .collect();
            let extra_proof = keccak
                .as_ref()
                .map_or_else(Vec::new, |k| vec![k.native_range, k.ticks_range]);
            run.writer
                .extend_reservations(&extra_ranges, &extra_proof)?;
            Ok((bridge, keccak, ram))
        })();

        let (bridge, keccak, ram) = match check {
            Ok(parts) => parts,
            Err(err) => {
                run.writer.poison(0x4933_0003);
                return Err(err);
            }
        };
        run.writer.vector_cursor = run
            .writer
            .vector_cursor
            .checked_add(handoff.vector_delta)
            .ok_or_else(|| {
                run.writer.poison(0x4933_0004);
                FrontError::LeaseBounds
            })?;
        if bridge.is_some() {
            run.writer.record_once("x.registered", 1)?;
        }
        if ram.is_some() {
            run.writer.record_once("k.ram_registered", 1)?;
        }
        run.writer.record_once("setup.composed", 1)?;

        Ok(ResidentSetup {
            writer: run.writer,
            front: run.front,
            bridge,
            keccak,
            ram,
            phase: ReadyForOuter,
        })
    }

    fn finish_outer(
        mut run: ResidentSetup<'p, ReadyForOuter>,
        outcomes: OutcomeViews,
    ) -> Stage<ResidentSetup<'p, Reduced>> {
        let key = run.writer.key;
        if outcomes.outer_receipt.id == 0 || outcomes.outer_receipt.generation != key.generation {
            run.writer.poison(0x4933_0005);
            return Err(FrontError::StaleGeneration);
        }
        if let Some(slots) = run.front.arithmetic.as_mut() {
            if !outcomes.decoder_consumed || !outcomes.records_consumed {
                run.writer.poison(0x4933_0006);
                return Err(FrontError::RegistrationOrder);
            }
            if outcomes.sparse.len() != outcomes.prologue_members
                || outcomes.sparse.iter().any(|view| {
                    view.point.is_empty() || !valid_sparse_endpoint_values(&view.output_claims)
                })
            {
                run.writer.poison(0x4933_0007);
                return Err(FrontError::OuterOutcomeCount);
            }
            if let Err(err) = slots
                .decoder
                .consume()
                .and_then(|()| slots.records.consume())
            {
                run.writer.poison(0x4933_0008);
                return Err(err);
            }
            slots.sparse_outcomes = outcomes.sparse;
        } else if outcomes.prologue_members != 0
            || !outcomes.sparse.is_empty()
            || !outcomes.auxiliary.is_empty()
        {
            run.writer.poison(0x4933_0009);
            return Err(FrontError::OuterOutcomeCount);
        }

        let next_aux = match (
            std::mem::replace(&mut run.front.aux, AuxState::Absent),
            outcomes.auxiliary.as_slice(),
        ) {
            (AuxState::Absent, []) => AuxState::Absent,
            (
                AuxState::Committed {
                    source,
                    root_bytes,
                    state,
                },
                [aux_out],
            ) => {
                let valid_root =
                    WhirCommitment::read_for(&root_bytes, source.geometry(), AuxSource::OPENING)
                        .is_some_and(|root| root.parameters == source.parameters());
                if !valid_root {
                    run.writer.poison(0x4933_000a);
                    return Err(FrontError::AuxRootInvalid);
                }
                let Ok(partials) = aux_out.output_claims.as_slice().try_into() else {
                    run.writer.poison(0x4933_000b);
                    return Err(FrontError::OuterPointShape);
                };
                let Some((column, row)) = aux_out.point.split_at_checked(LOG_SHEET_COLUMNS) else {
                    run.writer.poison(0x4933_000c);
                    return Err(FrontError::OuterPointShape);
                };
                if row.len() != source.geometry().log_rows {
                    run.writer.poison(0x4933_000d);
                    return Err(FrontError::OuterPointShape);
                }
                let claim = Box::new(ColumnsClaim::new(column.to_vec(), row.to_vec(), partials));
                if let Err(err) = run.writer.extend_proof_ranges(&[
                    aux_out.proof_ranges.commitment,
                    aux_out.proof_ranges.partials,
                    aux_out.proof_ranges.opening,
                ]) {
                    run.writer.poison(0x4933_000e);
                    return Err(err);
                }
                AuxState::Reduced {
                    source,
                    root_bytes,
                    state,
                    claim,
                    proof: aux_out.proof_ranges,
                }
            }
            _ => {
                run.writer.poison(0x4933_000e);
                return Err(FrontError::AuxStateMismatch);
            }
        };
        run.front.aux = next_aux;
        run.writer.record_once("outer.finished", 1)?;

        Ok(ResidentSetup {
            writer: run.writer,
            front: run.front,
            bridge: run.bridge,
            keccak: run.keccak,
            ram: run.ram,
            phase: Reduced,
        })
    }

    fn open(
        mut run: ResidentSetup<'p, Reduced>,
        main: MainOpenReceipt,
    ) -> Stage<(ResidentWriter<'p>, Option<ArithmeticRanges>)> {
        if main.key != run.writer.key
            || main.receipt.id == 0
            || main.receipt.generation != run.writer.key.generation
        {
            run.writer.poison(0x4933_0010);
            return Err(FrontError::StaleGeneration);
        }
        if run.writer.is_poisoned() {
            return Err(FrontError::WriterPoisoned);
        }
        for batch in &main.required_batches {
            if !run.writer.has_receipt(batch) {
                run.writer.poison(0x4933_0011);
                return Err(FrontError::MissingBatchReceipt(batch));
            }
        }
        let (aux_ranges, aux_claim) = match std::mem::replace(&mut run.front.aux, AuxState::Absent)
        {
            AuxState::Absent => {
                if main.auxiliary_opening.is_some() || main.auxiliary_proof_ranges.is_some() {
                    run.writer.poison(0x4933_0012);
                    return Err(FrontError::AuxStateMismatch);
                }
                (None, None)
            }
            AuxState::Committed { .. } => {
                run.writer.poison(0x4933_0013);
                return Err(FrontError::UnconsumedPendingClaim);
            }
            AuxState::Reduced {
                source: _,
                root_bytes,
                mut state,
                claim,
                proof,
            } => {
                let Some(verified) = main.auxiliary_opening else {
                    run.writer.poison(0x4933_0014);
                    return Err(FrontError::UnconsumedPendingClaim);
                };
                if main.auxiliary_proof_ranges != Some(proof) {
                    run.writer.poison(0x4933_0015);
                    return Err(FrontError::OpeningInvalid);
                }
                if verified.root_bytes != root_bytes
                    || verified.claim != claim
                    || verified.opening_bytes.is_empty()
                {
                    run.writer.poison(0x4933_0016);
                    return Err(FrontError::OpeningInvalid);
                }
                state.consume()?;
                (Some(proof), Some(claim))
            }
        };
        let ranges = if let Some(slots) = run.front.arithmetic.as_ref() {
            let mut required = vec![slots.wire.arithmetic];
            if let Some(ticks) = slots.wire.ticks {
                required.push(ticks);
            }
            if let Some(aux) = aux_ranges {
                required.extend([aux.commitment, aux.partials, aux.opening]);
            }
            if !run.writer.owns_proof_ranges(&required) {
                run.writer.poison(0x4933_0017);
                return Err(FrontError::LeaseOverlap);
            }
            Some(ArithmeticRanges {
                route: slots.route,
                wire: slots.wire,
                auxiliary: aux_ranges,
                auxiliary_claim: aux_claim,
                sparse_outcomes: slots.sparse_outcomes.clone(),
            })
        } else {
            None
        };
        run.writer.record_once("open.sealed", 1)?;
        Ok((run.writer, ranges))
    }
}

fn validate_front_predicates(
    front: &FrontParts<'_>,
    plan: Option<&BitzPlan>,
    source: Option<&AuxSource>,
) -> Stage<()> {
    if front.arithmetic.is_some() != plan.is_some() {
        return Err(FrontError::FrontMismatch);
    }
    if let Some(slots) = &front.arithmetic {
        if !slots.decoder_separated {
            return Err(FrontError::DecoderNotSeparated);
        }
        let mut seen = BTreeSet::new();
        for &id in &slots.normalized_identities {
            if !seen.insert(id) {
                return Err(FrontError::InvalidNormalizedIdentity);
            }
        }
        if slots.route == ArithmeticRoute::Integer && slots.bigint_native.is_some() {
            return Err(FrontError::FrontMismatch);
        }
    }
    match (source, &front.aux) {
        (None, AuxState::Absent) => {
            if front
                .arithmetic
                .as_ref()
                .is_some_and(|slots| slots.auxiliary.is_some())
            {
                return Err(FrontError::AuxStateMismatch);
            }
            Ok(())
        }
        (
            Some(expected),
            AuxState::Committed {
                source: actual,
                root_bytes,
                state,
            },
        ) => {
            let Some(slots) = &front.arithmetic else {
                return Err(FrontError::AuxStateMismatch);
            };
            if actual != expected || state.key != front.ready.key || slots.auxiliary.is_none() {
                return Err(FrontError::AuxStateMismatch);
            }
            let valid =
                WhirCommitment::read_for(root_bytes, expected.geometry(), AuxSource::OPENING)
                    .is_some_and(|root| root.parameters == expected.parameters());
            if !valid {
                return Err(FrontError::AuxRootInvalid);
            }
            Ok(())
        }
        _ => Err(FrontError::AuxStateMismatch),
    }
}
