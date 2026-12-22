use super::{
    node_input, over_budget, AdviceChild, ChunkRequest, Error, Instant, NodeInput, NodeProof,
    NodeProver, NodeRowsError, NodeScopes, Nodes, Output, PackError, PipelineResult, PlanError,
    ProofEvent, Range, RegistrationDescriptor, Retry,
};
use crate::aggregator::{encode_checked, NodeRoute, MAX_GROUP_SIZE};
use crate::node::{LeafPreparation, NodeResult};
use binary_jolt_arith::family::capacity::RecordEntries;
use binary_jolt_verifier::join::union::{ChildKind, NodeChildren};
use sha2::{Digest, Sha256};
use std::thread::{self, Builder as ThreadBuilder, ScopedJoinHandle};
use tracing::Span;

pub(super) fn native_key(
    row: &RegistrationDescriptor,
    log_T: u8,
    log_ram: u8,
    records: &RecordEntries,
) -> [u8; 32] {
    let caps = row.fields().caps;
    let mut hash = Sha256::new();
    hash.update(row.digest().0);
    for cap in [
        caps.tiles,
        caps.expanded_coefficients,
        caps.pointer_read_entries,
    ] {
        hash.update(cap.to_le_bytes());
    }
    hash.update([log_T, log_ram]);
    for entry in records.iter().filter(|entry| !entry.ty().is_integer()) {
        hash.update([entry.ty().id()]);
        hash.update(entry.capacity().to_le_bytes());
    }
    hash.finalize().into()
}

// Live counts affect the rebind only and are absent from both cache keys.
fn plan_key(native: [u8; 32], records: &RecordEntries) -> [u8; 32] {
    let mut hash = Sha256::new();
    hash.update(native);
    for entry in records.iter().rev().filter(|entry| entry.ty().is_integer()) {
        hash.update([entry.ty().id()]);
        hash.update(entry.capacity().to_le_bytes());
    }
    hash.finalize().into()
}

/// Measurements for one attempt, including framing and any failed phase.
#[derive(Default)]
pub struct NodeAttempt {
    pub route: Option<&'static str>,
    pub interval: Range<usize>,
    pub group: Option<NodeChildren>,
    pub retry: bool,
    pub child_intervals: [[usize; 2]; MAX_GROUP_SIZE],
    pub child_keys: [Option<[u8; 32]>; MAX_GROUP_SIZE],
    pub plan_keys: [Option<[u8; 32]>; MAX_GROUP_SIZE],
    pub advice_bytes: Option<usize>,
    pub expanded_rows: Option<usize>,
    pub rows_lower_bound: bool,
    pub proof_bytes: Option<usize>,
    pub frame_bytes: Option<usize>,
    pub prove_seconds: Option<f64>,
    pub verify_seconds: Option<f64>,
    pub elapsed_seconds: f64,
    pub failed_phase: Option<&'static str>,
    pub error: Option<String>,
    pub overflow: bool,
}

impl NodeAttempt {
    pub fn record_failure(&mut self, phase: &'static str, error: &(dyn Error + 'static)) {
        self.failed_phase = Some(phase);
        self.error = Some(error.to_string());
        self.overflow = over_budget(error);
        if let Some(PackError::AboveCap { bytes }) = error.downcast_ref() {
            self.advice_bytes = Some(*bytes);
        }
        if let Some(NodeRowsError::AboveCap { rows, cap }) = error.downcast_ref() {
            if rows.checked_sub(1) == Some(*cap) {
                self.expanded_rows = Some(*rows);
                self.rows_lower_bound = true;
            }
        }
    }
}

pub(super) struct PrefetchedLeaf<R> {
    attempt: NodeAttempt,
    state: LeafState<R>,
}

enum LeafState<R> {
    Packed(NodeInput),
    Prepared(R),
}

fn join_prefetch<R>(
    handle: ScopedJoinHandle<'_, Option<PrefetchedLeaf<R>>>,
) -> Option<PrefetchedLeaf<R>> {
    match handle.join() {
        Ok(leaf) => leaf,
        Err(payload) => std::panic::resume_unwind(payload),
    }
}

impl<P: NodeProver, F: FnMut(ProofEvent<'_>) -> PipelineResult<()>> Nodes<'_, '_, P, F> {
    fn pack_input(
        chunks: &[ChunkRequest],
        scopes: &NodeScopes<'_>,
        context: &[u8],
        attempt: &mut NodeAttempt,
        nodes: &[Output],
    ) -> PipelineResult<NodeInput> {
        let interval = attempt.interval.clone();
        let (kind, len) = if nodes.is_empty() {
            (ChildKind::Base, interval.len())
        } else {
            (ChildKind::Recursive, nodes.len())
        };
        attempt.group = Some(NodeChildren::new(kind, len)?);
        let mut children = [const { AdviceChild::Base(&[] as &[u8]) }; MAX_GROUP_SIZE];
        if nodes.is_empty() {
            let requests = chunks.get(interval.clone()).ok_or(PlanError::Order)?;
            for (i, chunk) in requests.iter().enumerate() {
                children[i] = AdviceChild::Base(chunk.request.as_slice());
                let start = interval.start + i;
                attempt.child_intervals[i] = [start, start + 1];
            }
        } else {
            for (i, child) in nodes.iter().enumerate() {
                let child = &child.proof;
                children[i] = AdviceChild::Recursive(child.frame.as_slice());
                attempt.child_intervals[i] = [child.interval.start, child.interval.end];
            }
        }
        let mut slots = attempt.child_keys.iter_mut().zip(&mut attempt.plan_keys);
        let advice = encode_checked(
            &children[..len],
            nodes.is_empty(),
            NodeRoute::Admitted(scopes),
            |header, row| {
                if let Some((native, plan)) = slots.next() {
                    let key = native_key(
                        row,
                        header.log_T().get(),
                        header.log_K_ram(),
                        header.records(),
                    );
                    *native = Some(key);
                    *plan = Some(plan_key(key, header.records()));
                }
            },
        )?;
        attempt.advice_bytes = Some(advice.len());
        node_input(context, interval, advice)
    }

    fn prepare(
        image: &P::Image,
        input: NodeInput,
        parent: &Span,
        prepare: LeafPreparation<P::Image, P::Request>,
    ) -> NodeResult<P::Request> {
        tracing::info_span!(
            parent: parent,
            "recursion.node.prepare",
            start = input.interval.start,
            end = input.interval.end,
        )
        .in_scope(|| prepare(image, &input.public, &input.advice))
    }
}

impl<P: NodeProver, F: FnMut(ProofEvent<'_>) -> PipelineResult<()>> Retry for Nodes<'_, '_, P, F> {
    fn attempt(
        &mut self,
        interval: Range<usize>,
        nodes: &[Output],
        retry: bool,
    ) -> PipelineResult<NodeProof> {
        let tree = Span::current();
        let node = tracing::info_span!(
            "recursion.node",
            start = interval.start,
            end = interval.end,
            retry
        );
        let _entered = node.enter();
        let started = Instant::now();
        let mut attempt = NodeAttempt {
            interval: interval.clone(),
            retry,
            ..NodeAttempt::default()
        };
        let mut phase = "pack";
        let result: PipelineResult<NodeProof> = (|| {
            let cached = self
                .prefetched
                .take()
                .filter(|leaf| !retry && nodes.is_empty() && leaf.attempt.interval == interval);
            let chunks = &self.driver.chunks;
            let scopes = &self.driver.scopes;
            let context = self.context;
            let state = if let Some(leaf) = cached {
                attempt = leaf.attempt;
                leaf.state
            } else {
                LeafState::Packed(Self::pack_input(
                    chunks,
                    scopes,
                    context,
                    &mut attempt,
                    nodes,
                )?)
            };
            let request = match state {
                LeafState::Prepared(request) => request,
                LeafState::Packed(input) => {
                    phase = "prepare";
                    Self::prepare(self.image, input, &node, P::prepare)
                        .map_err(|error| -> Box<dyn Error> { error })?
                }
            };
            attempt.expanded_rows = P::expanded_rows(&request);
            let image = self.image;
            phase = "prove";
            let proof = thread::scope(|scope| {
                // Pack the trailing singleton while proving its sibling. Only two
                // singleton witnesses may overlap, subject to the backend's row limit.
                let worker = self.next_leaf.take().and_then(|next| {
                    if retry
                        || !nodes.is_empty()
                        || next.len() != 1
                        || rayon::current_thread_index().is_some()
                    {
                        return None;
                    }
                    let prepare = if interval.len() == 1 {
                        Some(P::prepare_ahead(&request)?)
                    } else {
                        None
                    };
                    ThreadBuilder::new()
                        .spawn_scoped(scope, move || {
                            let mut attempt = NodeAttempt {
                                interval: next,
                                ..NodeAttempt::default()
                            };
                            let input = tracing::info_span!(
                                parent: &tree,
                                "recursion.node.pack",
                                start = attempt.interval.start,
                                end = attempt.interval.end,
                            )
                            .in_scope(|| {
                                Self::pack_input(chunks, scopes, context, &mut attempt, &[])
                            })
                            .ok()?;
                            let state = match prepare {
                                Some(prepare) => LeafState::Prepared(
                                    Self::prepare(image, input, &tree, prepare).ok()?,
                                ),
                                None => LeafState::Packed(input),
                            };
                            Some(PrefetchedLeaf { attempt, state })
                        })
                        .ok()
                });
                attempt.route = Some(self.driver.prover.route());
                let start = Instant::now();
                let proof = self.driver.prover.dispatch(image, request);
                attempt.prove_seconds = Some(start.elapsed().as_secs_f64());
                self.prefetched = worker.and_then(join_prefetch);
                proof
            })
            .map_err(|error| -> Box<dyn Error> { error })?;
            attempt.proof_bytes = P::proof_bytes(&proof);
            phase = "verify";
            let start = Instant::now();
            let verified = tracing::info_span!("recursion.node.verify")
                .in_scope(|| P::verify(self.image, proof));
            attempt.verify_seconds = Some(start.elapsed().as_secs_f64());
            let node = verified.map_err(|error| -> Box<dyn Error> { error })?;
            attempt.frame_bytes = Some(node.frame.len());
            attempt.expanded_rows = Some(node.expanded_rows);
            node.check_interval(&interval)?;
            Ok(node)
        })();
        attempt.elapsed_seconds = started.elapsed().as_secs_f64();
        if let Err(error) = &result {
            self.prefetched = None;
            attempt.record_failure(phase, error.as_ref());
        }
        // Errors from an observer are never a reason to regroup the tree.
        let observer_error = |error: Box<dyn Error>| format!("node observer: {error}");
        (self.driver.observe)(ProofEvent::NodeAttempt(&attempt)).map_err(observer_error)?;
        let node = result?;
        (self.driver.observe)(ProofEvent::Node {
            interval: (node.interval.start, node.interval.end),
            frame: &node.frame,
            expanded_rows: node.expanded_rows,
        })
        .map_err(observer_error)?;
        Ok(node)
    }
}

// keep: (b) a worker panic must reach the caller with its original payload.
#[test]
#[should_panic(expected = "speculative packing failed")]
#[expect(clippy::panic, reason = "simulate a panic in the packing worker")]
fn prefetch_propagates_worker_panic() {
    thread::scope(|scope| {
        let worker = scope.spawn(|| panic!("speculative packing failed"));
        let _ = join_prefetch::<()>(worker);
    });
}
