use std::{env, error::Error, fs, ops::Range, path::Path, time::Instant};

use serde_json::Value;

use binary_jolt_verifier::join::{group::ContextKeys, group::NodeKind, union::NodePublicInput};
use binary_jolt_verifier::{
    admission::{
        descriptor::{RegistrationDescriptor, MAX_DESCRIPTOR_BYTES},
        Admission,
    },
    key::ProgramKey,
    whir::WhirBits,
};

#[cfg(feature = "cuda-plan")]
use crate::block_stream::cuda;
use crate::{
    aggregator::PackError,
    aggregator::{AdviceChild, NodeScopes},
    block_stream::{ChunkPublication, StreamEvent, StreamPurpose},
    continuation::KeyRoute,
    guest::ChunkRequest,
    memory::NODE_ADVICE_BYTES,
    node::{NodeImage, NodeProof, NodeProver},
    node_rows::{host_row_cap, NodeRowsError},
    recursion_root::{self, RootError},
    verify_root, ChunkBackend, ChunkSource, NodeGuest, PipelineResult, ProgramProof,
    ProgramRequest, ProofEvent, RecursionPolicy, RootPin, RootVerification,
};

pub use plan::Tree;
pub(crate) use plan::{check_chunks, PlanError};
use plan::{ChunkBudget, GroupBudget, NodeDispatch, Plan, Schedule, WidePlan};

mod attempt;
mod plan;
mod retry;
pub use attempt::NodeAttempt;
use attempt::PrefetchedLeaf;
use retry::{Output, Retry};

#[cfg(feature = "scoped-eth")]
pub(crate) use geometry::{base_shapes, fixture_advice, measured_node, node_case};

#[cfg(feature = "scoped-eth")]
mod geometry {
    use super::{node_input, AdviceChild, Error, PipelineResult, RegistrationDescriptor, Value};
    use crate::{
        aggregator::{encode, NodeRoute, NodeScopes},
        continuation::{KeyRoute, Request},
        guest::fixture::BundleFiles,
        node::{HostNode, ScopedNodeGeometry},
        recursion_union::Child,
        scoped_eth::{expect_interval, node_path, sha256, wire_error, PinError, Role},
    };
    use binary_jolt_arith::FamilyKind;
    use binary_jolt_verifier::proof::inspect;
    use serde_json::json;
    use std::time::Instant;

    pub(crate) struct MeasuredNode {
        pub(crate) frame: Vec<u8>,
        pub(crate) geometry: ScopedNodeGeometry,
        pub(crate) summary: Value,
    }

    pub(crate) fn fixture_advice(
        children: &[AdviceChild<&[u8]>],
        scopes: &NodeScopes<'_>,
    ) -> PipelineResult<Vec<u8>> {
        Ok(encode(children, true, NodeRoute::Admitted(scopes)).map_err(wire_error)?)
    }

    #[expect(
        clippy::print_stderr,
        reason = "fixture timings go to the producer log"
    )]
    pub(crate) fn measured_node(
        files: &mut BundleFiles,
        (index, interval): (usize, [u32; 2]),
        image: &HostNode,
        context: &[u8],
        advice: Vec<u8>,
        census: Option<&mut Value>,
    ) -> PipelineResult<MeasuredNode> {
        let [start, end] = interval;
        let input = node_input(
            context,
            usize::try_from(start)?..usize::try_from(end)?,
            advice,
        )?;
        let start_time = Instant::now();
        let (proof, geometry) = image
            .prove_scoped(&input.public, &input.advice, census, |phase, seconds| {
                eprintln!("{phase} {seconds:.6}");
            })
            .map_err(|error| -> Box<dyn Error> { error })?;
        let receipt = Child::public_receipt(&proof.frame).map_err(wire_error)?;
        expect_interval(&receipt, interval)?;
        files.put(&node_path(index, "frame.bin"), &proof.frame)?;
        files.put(&node_path(index, "receipt.bin"), &receipt.to_bytes()?)?;
        files.put(&node_path(index, "public.bin"), &input.public)?;
        files.put(&node_path(index, "advice.bin"), &input.advice)?;
        files.put_json(&node_path(index, "geometry.json"), &geometry)?;
        eprintln!(
            "node {index} proved and verified in {:.3}s",
            start_time.elapsed().as_secs_f64()
        );
        let summary = node_case(interval, &proof.frame, input.advice.len(), &geometry);
        Ok(MeasuredNode {
            frame: proof.frame,
            geometry,
            summary,
        })
    }

    pub(crate) fn node_case(
        interval: [u32; 2],
        frame: &[u8],
        advice_bytes: usize,
        geometry: &ScopedNodeGeometry,
    ) -> Value {
        json!({
            "interval": interval,
            "frame_sha256": sha256(frame),
            "advice_bytes": advice_bytes,
            "geometry": geometry,
            "bigint_counts": geometry.bigint,
        })
    }

    pub(crate) fn base_shapes(
        requests: &[Request<'_>],
        row: &RegistrationDescriptor,
    ) -> PipelineResult<Vec<Value>> {
        let admission = Role::Base.experimental_admission(row)?;
        let mut shapes = Vec::with_capacity(requests.len());
        for request in requests {
            let proof = request
                .with_admission(KeyRoute::Framed(&admission), |preprocessing, common| {
                    let header = inspect(request.proof, &preprocessing, &request.statement)?;
                    common.check_binding(header.advice().ok_or(PinError::Results)?)?;
                    Ok::<_, Box<dyn Error>>(header)
                })
                .map_err(wire_error)??;
            let straddles = [FamilyKind::StraddleLoad, FamilyKind::StraddleStore]
                .map(|family| proof.records().family_capacity(family));
            shapes.push(json!({
                "bigint_counts": proof.counts().ok_or(PinError::Results)?.counts,
                "straddle_padded_counts": straddles,
            }));
        }
        Ok(shapes)
    }
}

pub(crate) fn prove<P: NodeProver>(
    chunks: ChunkSource<'_>,
    chunk_backend: ChunkBackend,
    admission: &Admission,
    node_row: &RegistrationDescriptor,
    guest: NodeGuest<'_>,
    prover: P,
    observe: impl FnMut(ProofEvent<'_>) -> PipelineResult<()>,
) -> PipelineResult<ProgramProof> {
    let setup = tracing::info_span!("recursion.setup").entered();
    if let ChunkSource::Stream(request) | ChunkSource::Profiled(request, _) = &chunks {
        check_chunks(request.chunk_cap as usize)?;
    }
    #[cfg(feature = "cuda-plan")]
    if matches!(chunk_backend, ChunkBackend::Cuda { .. }) {
        cuda::validate_source(&chunks, admission)?;
    }
    let scopes = NodeScopes::new(admission, node_row).map_err(crate::scoped_eth::wire_error)?;
    let (image, key, count) = match guest {
        NodeGuest::Build(builder) => (builder.build()?, None, None),
        NodeGuest::Prepared { chunk_count, node } => {
            (node.image, Some(node.key), Some(chunk_count))
        }
    };
    let mut driver = Driver {
        prover,
        observe,
        chunks: Vec::new(),
        scopes,
    };
    let image = driver
        .prover
        .load(image, NodeKind::Upper, node_row.clone(), key.as_deref())?;
    if key
        .as_deref()
        .is_some_and(|key| key != image.key.as_slice())
    {
        return Err("node backend returned a different prebuilt key".into());
    }
    let mut run = Run {
        image,
        chunk_count: None,
        context: None,
    };
    if let Some(count) = count {
        run.prepare(count)?;
    }
    drop(setup);
    let mut execute = |stream: ProgramRequest<'_>, purpose: StreamPurpose<'_>| {
        if chunk_backend == ChunkBackend::Cpu && stream.replay_cuts.is_some() {
            return replay_requests(stream, admission, purpose, &mut driver.observe)
                .map(|requests| Some((requests, false)));
        }
        let route = chunk_backend.route();
        let publish = |event: StreamEvent<'_>| match event {
            StreamEvent::Chunk(chunk) => run.publish(&mut driver, chunk, route),
            StreamEvent::Released => (driver.observe)(ProofEvent::BaseStreamReleased),
        };
        match chunk_backend {
            ChunkBackend::Cpu => stream.run_admitted(admission, purpose, publish)?,
            #[cfg(feature = "cuda-plan")]
            ChunkBackend::Cuda {
                ordinal,
                retain_scout,
            } => {
                let backend = cuda::run_strict_release_stream(
                    ordinal,
                    retain_scout,
                    stream,
                    admission,
                    purpose,
                    publish,
                )?;
                driver.prover.reuse_cuda_backend(ordinal, backend);
            }
        }
        Ok(None)
    };
    let base = tracing::info_span!("recursion.base").entered();
    #[cfg(target_os = "macos")]
    let base_log = match &chunks {
        ChunkSource::Stream(stream) | ChunkSource::Profiled(stream, _) => Some(stream.log_T),
        ChunkSource::Export(_) => None,
    };
    let buffered = match chunks {
        ChunkSource::Stream(stream) => execute(stream, StreamPurpose::Recursive)?,
        ChunkSource::Profiled(stream, profile) => {
            execute(stream, StreamPurpose::Profiled(profile))?
        }
        ChunkSource::Export(directory) => Some((read_export(directory)?, true)),
    };
    if let Some((requests, validate)) = buffered {
        run.prepare(u32::try_from(requests.len())?)?;
        for request in requests {
            run.push(&mut driver, request, validate)?;
        }
    }
    // Dispatch after the base stream releases its program, sealer, and chunk buffers.
    #[cfg(target_os = "macos")]
    if let Some(log_rows) = base_log.filter(|_| chunk_backend == ChunkBackend::Cpu) {
        crate::node::release_trace_pages(log_rows);
    }
    drop(base);
    let root = tracing::info_span!("recursion.nodes").in_scope(|| run.dispatch(&mut driver))?;
    let count = run.chunk_count.ok_or("missing recursion schedule")?;
    drop(driver.prover);
    drop(run.image.prepared);
    let first = driver.chunks.first().ok_or("missing first chunk request")?;
    let request = first.parse().map_err(RootError::Request)?;
    let base_row = admission
        .continuation_advice_row(request.configuration)
        .ok_or("missing base descriptor")?;
    let base_key = ProgramKey::<WhirBits>::from_bytes_descriptor(
        &(),
        base_row.digest(),
        request.key,
        admission,
    )?;
    let base_pin = RootPin::for_key(&base_key);
    let started = Instant::now();
    let verified = verify_root(
        &RootVerification {
            chunk_context: first.context(),
            chunk_request: first.request(),
            base_descriptor: &base_row.encode(),
            node_key: &run.image.key,
            pin: &base_pin,
        },
        &root.frame,
        admission.policy().continuation,
        RecursionPolicy::Experimental,
    )?;
    if verified.chunk_count != count {
        return Err("verified root disagrees with the proved continuation".into());
    }
    (driver.observe)(ProofEvent::RootVerified {
        verify_seconds: started.elapsed().as_secs_f64(),
    })?;
    Ok(ProgramProof {
        chunks: driver.chunks,
        root,
        interval: verified.interval,
        node_key: run.image.key,
        base_pin,
    })
}

// The control supplies the final count, so each verified request can be observed
// immediately. Only return requests for Node dispatch after the whole replay agrees.
pub(crate) fn replay_requests(
    stream: ProgramRequest<'_>,
    admission: &Admission,
    purpose: StreamPurpose<'_>,
    mut observe: impl FnMut(ProofEvent<'_>) -> PipelineResult<()>,
) -> PipelineResult<Vec<ChunkRequest>> {
    let (_, cuts) = stream.replay_cuts.ok_or("missing replay cuts")?;
    check_chunks(cuts.len())?;
    let count = u32::try_from(cuts.len())?;
    let mut requests = Vec::with_capacity(cuts.len());
    stream.run_admitted(admission, purpose, |event| match event {
        StreamEvent::Chunk(mut chunk) => {
            let index = requests.len();
            requests.push(observe_request(
                &mut chunk,
                admission,
                index,
                count,
                ChunkBackend::Cpu.route(),
                &mut observe,
            )?);
            Ok(())
        }
        StreamEvent::Released => observe(ProofEvent::BaseStreamReleased),
    })?;
    Ok(requests)
}

fn observe_request(
    chunk: &mut ChunkPublication<'_>,
    admission: &Admission,
    index: usize,
    count: u32,
    route: &'static str,
    observe: &mut impl FnMut(ProofEvent<'_>) -> PipelineResult<()>,
) -> PipelineResult<ChunkRequest> {
    let row = admission
        .continuation_advice_row(chunk.configuration)
        .ok_or("missing base descriptor")?;
    let request = chunk.encode_in_scope(index, count, row)?;
    let proof = chunk.proof(index)?;
    let statement = chunk.statement(index)?;
    let certificate = chunk.certificate(index)?;
    let accepted = chunk.chunks.get(index).ok_or(PlanError::Order)?;
    observe(ProofEvent::Chunk {
        index,
        route,
        proof,
        context: &request.context,
        request: &request.request,
        predecessor_certificate: certificate,
        cut: &accepted.cut,
        records: &accepted.records,
        memory_layout: &statement.device.memory_layout,
        native_key: attempt::native_key(row, accepted.log_T, accepted.log_K_ram, &accepted.records),
        prove_seconds: accepted.prove_seconds,
        verify_seconds: accepted.verify_seconds,
    })?;
    chunk.release_chunk(index);
    Ok(request)
}

/// Reads an indexed export: `index.json` and `chunk-<i>/{context.bin,accepted.bin}` per chunk.
fn read_export(directory: &Path) -> PipelineResult<Vec<ChunkRequest>> {
    let index: Value = serde_json::from_slice(&fs::read(directory.join("index.json"))?)?;
    let count = index["chunks"]
        .as_array()
        .ok_or("export index lists no chunks")?
        .len();
    check_chunks(count)?;
    (0..count)
        .map(|index| ChunkRequest::read_export(directory, index))
        .collect()
}

pub(crate) fn node_context(
    first: &ChunkRequest,
    key: [u8; 32],
    admission: &Admission,
) -> PipelineResult<Vec<u8>> {
    let request = first.parse().map_err(RootError::Request)?;
    Ok(recursion_root::with_group_context_on(
        &request,
        ContextKeys::Node(&key),
        KeyRoute::Framed(admission),
        |group, common, parameters| {
            group
                .canonical_context(parameters, Some(common))
                .map_err(|_| RootError::Context)
        },
    )?)
}

// Four-chunk T26 Ethereum leaves fit at 3,189,300 request bytes and
// overflowed at 3,222,884. With the fixed cost below, 20.9 rows per byte
// separates those cases. The trace cap still governs retries.
const ROWS_PER_TEN_REQUEST_BYTES: usize = 209;
const FIXED_NODE_ROWS: usize = 300_000;
const PER_CHILD_ADVICE_OVERHEAD: usize = 1_056;

fn base_group_budget() -> GroupBudget {
    GroupBudget {
        advice_cap: NODE_ADVICE_BYTES,
        row_cap: host_row_cap(),
        fixed_advice: 16 + MAX_DESCRIPTOR_BYTES.next_multiple_of(8),
        per_child_advice: PER_CHILD_ADVICE_OVERHEAD,
        fixed_rows: FIXED_NODE_ROWS,
    }
}

fn estimate_chunk(request_bytes: usize) -> ChunkBudget {
    ChunkBudget {
        advice_bytes: request_bytes.next_multiple_of(8),
        estimated_rows: request_bytes
            .saturating_mul(ROWS_PER_TEN_REQUEST_BYTES)
            .div_ceil(10),
    }
}

fn plan_leaves(mut chunks: Vec<ChunkBudget>, budget: GroupBudget) -> Result<Plan, PlanError> {
    let plan = Plan::grouped(&chunks, budget)?;
    if plan.leaf_count() != 2 {
        return Ok(plan);
    }

    // Even the longest prefix that fits the row cap can leave a suffix that
    // pads to a full trace. Try reserving half the first trace in that case,
    // but never add a leaf to save padding.
    let half = budget.row_cap / 2;
    let mut prefix = budget.fixed_rows;
    let mut suffix = budget.fixed_rows;
    for chunk in &chunks {
        prefix = prefix.saturating_add(chunk.estimated_rows);
        if prefix > budget.row_cap {
            suffix = suffix.saturating_add(chunk.estimated_rows);
        }
    }
    if suffix <= half || budget.fixed_rows.saturating_add(chunks[0].estimated_rows) > half {
        return Ok(plan);
    }
    chunks[0].estimated_rows += budget.row_cap - half;
    let smaller = Plan::grouped(&chunks, budget)?;
    Ok(if smaller.leaf_count() == 2 {
        smaller
    } else {
        plan
    })
}

struct Run<I> {
    image: NodeImage<I>,
    chunk_count: Option<u32>,
    context: Option<Vec<u8>>,
}

impl<I> Run<I> {
    fn prepare(&mut self, count: u32) -> PipelineResult<()> {
        if let Some(expected) = self.chunk_count {
            if expected != count {
                return Err("chunk count disagrees with the prepared block".into());
            }
        } else {
            check_chunks(count as usize)?;
            self.chunk_count = Some(count);
        }
        Ok(())
    }

    fn publish<P: NodeProver<Image = I>, F: FnMut(ProofEvent<'_>) -> PipelineResult<()>>(
        &mut self,
        driver: &mut Driver<'_, P, F>,
        mut chunk: ChunkPublication<'_>,
        route: &'static str,
    ) -> PipelineResult<()> {
        let count = match self.chunk_count {
            Some(count) => count,
            None if chunk.last => u32::try_from(chunk.chunks.len())?,
            None => return Ok(()),
        };
        self.prepare(count)?;
        let received = u32::try_from(chunk.chunks.len())?;
        if received > count || chunk.last != (received == count) {
            return Err("published chunk count disagrees with the prepared images".into());
        }
        for index in driver.chunks.len()..chunk.chunks.len() {
            let request = observe_request(
                &mut chunk,
                driver.scopes.base,
                index,
                count,
                route,
                &mut driver.observe,
            )?;
            self.push(driver, request, false)?;
        }
        Ok(())
    }

    fn push<P: NodeProver<Image = I>, F: FnMut(ProofEvent<'_>) -> PipelineResult<()>>(
        &mut self,
        driver: &mut Driver<'_, P, F>,
        request: ChunkRequest,
        validate: bool,
    ) -> PipelineResult<()> {
        let count = self.chunk_count.ok_or("missing recursion schedule")?;
        let end = driver.chunks.len().checked_add(1).ok_or(PlanError::Order)?;
        if end > count as usize {
            return Err(PlanError::Order.into());
        }
        if driver.chunks.is_empty() {
            driver.chunks.reserve_exact(count as usize);
            self.context = Some(node_context(
                &request,
                self.image.digest,
                driver.scopes.base,
            )?);
        } else if validate {
            let _ = request.parse().map_err(RootError::Request)?;
        }
        driver.chunks.push(request);
        Ok(())
    }

    fn dispatch<P: NodeProver<Image = I>, F: FnMut(ProofEvent<'_>) -> PipelineResult<()>>(
        &self,
        driver: &mut Driver<'_, P, F>,
    ) -> PipelineResult<NodeProof> {
        let count = self.chunk_count.ok_or("missing recursion schedule")?;
        if driver.chunks.len() != count as usize {
            return Err(PlanError::Order.into());
        }
        let mut nodes = Nodes {
            driver,
            image: &self.image.prepared,
            context: self.context.as_deref().ok_or("missing node context")?,
            next_leaf: None,
            prefetched: None,
        };
        let flag = env::var("BINARY_JOLT_LEAF_ARITY").ok();
        if let Some(plan) = WidePlan::new(count as usize, flag.as_deref()) {
            return Ok(nodes.wide_root(plan)?.proof);
        }
        let estimates: Vec<_> = nodes
            .driver
            .chunks
            .iter()
            .map(|chunk| estimate_chunk(chunk.request.len()))
            .collect();
        let plan = plan_leaves(estimates, base_group_budget())?;
        let leaves = plan.leaf_count();
        let mut schedule = Schedule::new(plan);
        for index in 0..leaves {
            schedule.queue(index, ())?;
        }
        schedule.run(&mut nodes)?;
        Ok(schedule.root()?.proof)
    }
}

pub(crate) fn node_input(
    context: &[u8],
    interval: Range<usize>,
    advice: Vec<u8>,
) -> PipelineResult<NodeInput> {
    let public = NodePublicInput {
        context,
        advice_bytes: u64::try_from(advice.len())?,
    }
    .to_bytes()?;
    Ok(NodeInput {
        public,
        advice,
        interval,
    })
}

struct Nodes<'a, 'scope, P: NodeProver, F> {
    driver: &'a mut Driver<'scope, P, F>,
    image: &'a P::Image,
    context: &'a [u8],
    next_leaf: Option<Range<usize>>,
    prefetched: Option<PrefetchedLeaf<P::Request>>,
}

fn over_budget(error: &(dyn Error + 'static)) -> bool {
    matches!(
        error.downcast_ref::<NodeRowsError>(),
        Some(NodeRowsError::AboveCap { .. } | NodeRowsError::AboveShape { .. })
    ) || matches!(
        error.downcast_ref::<PackError>(),
        Some(PackError::AboveCap { .. })
    )
}

fn budget_midpoint(interval: &Range<usize>, error: &(dyn Error + 'static)) -> Option<usize> {
    if over_budget(error) && interval.len() >= 2 {
        return interval.start.checked_add(interval.len() / 2);
    }
    None
}

impl<P, F> NodeDispatch<(), Output> for Nodes<'_, '_, P, F>
where
    P: NodeProver,
    F: FnMut(ProofEvent<'_>) -> PipelineResult<()>,
{
    fn set_next_leaf(&mut self, interval: Option<Range<usize>>) {
        self.next_leaf = interval;
    }

    fn leaf(&mut self, interval: Range<usize>, (): ()) -> PipelineResult<Output> {
        self.base(interval, false)
    }

    fn merge(&mut self, interval: Range<usize>, children: Vec<Output>) -> PipelineResult<Output> {
        let output = self.join(children, false)?;
        output.proof.check_interval(&interval)?;
        Ok(output)
    }
}

struct Driver<'a, P: NodeProver, F> {
    prover: P,
    observe: F,
    chunks: Vec<ChunkRequest>,
    scopes: NodeScopes<'a>,
}

impl NodeProof {
    fn check_interval(&self, interval: &Range<usize>) -> PipelineResult<()> {
        if &self.interval != interval {
            return Err(format!(
                "node {:?} disagrees with its planned interval {interval:?}",
                self.interval
            )
            .into());
        }
        Ok(())
    }
}

pub(crate) struct NodeInput {
    pub(crate) public: Vec<u8>,
    pub(crate) advice: Vec<u8>,
    interval: Range<usize>,
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "an invalid schedule fails the test")]
mod tests {
    use std::ops::Range;

    use super::{
        base_group_budget, budget_midpoint, check_chunks, ChunkBudget, NodeDispatch, NodeRowsError,
        Plan, PlanError, Schedule,
    };
    use crate::{block_stream::CHUNK_CAP, PipelineResult};
    use binary_jolt_verifier::join::union::{MAX_CHUNK_CHILDREN, MAX_NODE_CHILDREN};

    struct CheckFanIn;

    impl NodeDispatch<Range<usize>, Range<usize>> for CheckFanIn {
        fn leaf(
            &mut self,
            interval: Range<usize>,
            chunks: Range<usize>,
        ) -> PipelineResult<Range<usize>> {
            assert_eq!(interval, chunks);
            assert!((1..=MAX_CHUNK_CHILDREN).contains(&interval.len()));
            Ok(interval)
        }

        fn merge(
            &mut self,
            interval: Range<usize>,
            children: Vec<Range<usize>>,
        ) -> PipelineResult<Range<usize>> {
            assert!((2..=MAX_NODE_CHILDREN).contains(&children.len()));
            assert_eq!(children.first().unwrap().start, interval.start);
            assert_eq!(children.last().unwrap().end, interval.end);
            assert!(children.windows(2).all(|pair| pair[0].end == pair[1].start));
            Ok(interval)
        }
    }

    // keep: (a) the production budget planner applies the admission limits to leaves and merges
    #[test]
    fn grouped_plan_checks_chunk_count_and_node_arity() {
        let budget = base_group_budget();
        for (sizes, ends) in [
            (&[687_881, 865_209, 857_865, 778_345][..], &[4][..]),
            (&[695_505, 860_265, 837_545, 829_569], &[3, 4]),
            (&[688_017, 862_617, 872_329, 873_393, 814_593], &[2, 5]),
            (&[850_000; 5], &[3, 5]),
        ] {
            let chunks = sizes.iter().copied().map(super::estimate_chunk).collect();
            let plan = super::plan_leaves(chunks, budget).unwrap();
            assert_eq!(plan.leaf_count(), ends.len());
            let mut schedule = Schedule::new(plan);
            let mut start = 0;
            for (index, &end) in ends.iter().enumerate() {
                schedule.queue(index, start..end).unwrap();
                start = end;
            }
            schedule.run(&mut CheckFanIn).unwrap();
            assert_eq!(schedule.root().unwrap(), 0..sizes.len());
        }
        let light_chunk = ChunkBudget {
            advice_bytes: 1_024,
            estimated_rows: 100_000,
        };
        for chunks in [0, 1, CHUNK_CAP as usize + 1, usize::MAX] {
            assert_eq!(check_chunks(chunks), Err(PlanError::Chunks(chunks)));
        }
        for chunks in [0, 1, CHUNK_CAP as usize + 1] {
            let inputs = vec![light_chunk; chunks];
            assert_eq!(
                Plan::grouped(&inputs, budget).err(),
                Some(PlanError::Chunks(chunks))
            );
        }
        for chunks in 2..=CHUNK_CAP as usize {
            let inputs = vec![light_chunk; chunks];
            let plan = Plan::grouped(&inputs, budget).unwrap();
            let width = MAX_CHUNK_CHILDREN;
            assert_eq!(plan.leaf_count(), chunks.div_ceil(width));
            let mut schedule = Schedule::new(plan);
            for start in (0..chunks).step_by(width) {
                schedule
                    .queue(start / width, start..chunks.min(start + width))
                    .unwrap();
            }
            schedule.run(&mut CheckFanIn).unwrap();
            assert_eq!(schedule.root().unwrap(), 0..chunks);
        }
    }

    // keep: (b) a budget refusal splits an adjacent range, but a different error is final
    #[test]
    fn leaf_midpoint_requires_a_budget_refusal() {
        let interval = (usize::MAX - 3)..usize::MAX;
        let middle = budget_midpoint(
            &interval,
            &NodeRowsError::AboveShape {
                log_T: 27,
                largest: 26,
            },
        )
        .unwrap();
        let left = interval.start..middle;
        let right = middle..interval.end;
        assert_eq!(
            left.chain(right).collect::<Vec<_>>(),
            interval.collect::<Vec<_>>()
        );
        assert_eq!(budget_midpoint(&(1..4), &PlanError::Order), None);
        assert_eq!(
            budget_midpoint(
                &(1..2),
                &NodeRowsError::AboveShape {
                    log_T: 27,
                    largest: 26
                }
            ),
            None
        );
        assert_eq!(
            budget_midpoint(&(1..4), &NodeRowsError::AboveCap { rows: 4, cap: 3 }),
            Some(2)
        );
    }
}
