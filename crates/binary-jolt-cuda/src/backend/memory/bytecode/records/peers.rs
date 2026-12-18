//! Production K2 (Keccak early link) device declarations and projection
//! builders for `RecordBytecodeLayout::fold`.

#[cfg(any(feature = "cuda", feature = "test-utils"))]
use std::mem::size_of;

#[cfg(any(feature = "cuda", feature = "test-utils"))]
use super::{
    BinaryJoltVerifierError, CheckVisitor, HostedMember, Ordering, ReceiptError,
    ResidentProjection, Sources,
};
#[cfg(any(feature = "cuda", feature = "test-utils"))]
use crate::backend::ResidentReplayKeccak;
#[cfg(any(feature = "cuda", feature = "test-utils"))]
use crate::device::schedule::bytecode::projection::{Family, Group, Step};
#[cfg(any(feature = "cuda", feature = "test-utils"))]
use crate::device::schedule::ram::ports::indexed::source::REPLAY_COMPLETE;
#[cfg(any(feature = "cuda", feature = "test-utils"))]
use crate::device::schedule::ScheduleError;
#[cfg(any(feature = "cuda", feature = "test-utils"))]
use crate::device::telemetry;
#[cfg(any(feature = "cuda", feature = "test-utils"))]
use crate::device::{DeviceTable, Shape, TableId, MEMORY_BYTECODE};
#[cfg(any(feature = "cuda", feature = "test-utils"))]
use crate::keccak_gkr::early::{
    Batch as K2EarlyBatch, Context as K2Context, Endpoint as K2Endpoint, Input as K2Input,
    Plan as K2EarlyPlan, Z2HeaderBatch, Z2HeaderPart, WORKSPACE_BYTES as K2_WORKSPACE_BYTES,
};
#[cfg(any(feature = "cuda", feature = "test-utils"))]
use crate::keccak_gkr::records::{
    Header as K2Header, Invocation as K2Invocation, Progress as K2Progress,
};
#[cfg(any(feature = "cuda", feature = "test-utils"))]
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_prover::error::BinaryJoltProverError;
#[cfg(any(feature = "cuda", feature = "test-utils"))]
use binary_jolt_prover::prover::backend::MemoryBytecodeInputs;
#[cfg(any(feature = "cuda", feature = "test-utils"))]
use binary_jolt_prover::stages::hosted::HostedProver;
#[cfg(any(feature = "cuda", feature = "test-utils"))]
use binary_jolt_prover::state::PortReplayState;
use binary_jolt_prover::state::ProofScope;
#[cfg(any(feature = "cuda", feature = "test-utils"))]
use binary_jolt_transcript::schedule::Failure;
use binary_jolt_verifier::stages::link::keccak_port::link::EarlyLink;
#[cfg(any(feature = "cuda", feature = "test-utils"))]
use binary_jolt_verifier::stages::link::keccak_port::link::{LinkCheck, LinkMember, LinkOutput};
#[cfg(any(feature = "cuda", feature = "test-utils"))]
use binary_jolt_verifier::stages::memory::read::RamPortPlan;
#[cfg(any(feature = "cuda", feature = "test-utils"))]
use binary_jolt_verifier::stages::reduce::ports::PortFamilies;
use binary_jolt_verifier::statement::FamilyDescriptor;
#[cfg(any(feature = "cuda", feature = "test-utils"))]
use jolt_field::Zero;
use jolt_field::F128;

#[cfg(any(feature = "cuda", feature = "test-utils"))]
use super::device;
use super::{malformed, CudaSession};

#[cfg(any(feature = "cuda", feature = "test-utils"))]
#[derive(Debug)]
struct K2PartSlots {
    partition: KeccakPartition,
    plan: K2EarlyPlan,
    input: TableId<F128>,
    result: TableId<F128>,
    banks: [TableId<F128>; 2],
    bank_fields: [usize; 2],
    workspace: TableId<F128>,
}

#[cfg(any(feature = "cuda", feature = "test-utils"))]
#[derive(Debug)]
pub(super) struct K2PeerPlan {
    parts: Vec<K2PartSlots>,
    batch_rounds: usize,
    headers: TableId<F128>,
    total_header_rows: usize,
    status: TableId<F128>,
    driver: TableId<F128>,
    r_bit: TableId<F128>,
    r_3: TableId<F128>,
    receipt: TableId<F128>,
    invocation: TableId<F128>,
}

#[cfg(any(feature = "cuda", feature = "test-utils"))]
impl K2PeerPlan {
    pub(super) fn declare(
        shape: &mut Shape,
        descriptor: &FamilyDescriptor,
        ports: &PortFamilies,
        groups: &[Group],
        batch_rounds: usize,
    ) -> Result<Option<Self>, ScheduleError> {
        let k2_partitions: Vec<_> = groups
            .iter()
            .filter_map(|group| match group.family {
                Family::Keccak(partition) => Some(partition),
                _ => None,
            })
            .collect();
        if k2_partitions.is_empty() {
            return Ok(None);
        }
        let mut parts = Vec::with_capacity(k2_partitions.len());
        let mut total_header_rows = 0usize;
        for partition in k2_partitions {
            let placed = descriptor
                .keccak_ports()
                .iter()
                .find(|p| p.shape.partition() == partition)
                .ok_or_else(super::shape_error)?;
            let id = RamPortPlan::keccak_family(partition);
            let geometry = ports
                .families()
                .iter()
                .find(|g| g.id == id)
                .ok_or_else(super::shape_error)?;
            let link_geo = placed
                .shape
                .link_geometry(geometry)
                .map_err(|_| super::shape_error())?;
            let record_bits = placed.shape.record_bits();
            let capacity =
                usize::try_from(placed.shape.capacity()).map_err(|_| super::shape_error())?;
            let offset = u32::try_from(
                batch_rounds
                    .checked_sub(record_bits)
                    .ok_or_else(super::shape_error)?,
            )
            .map_err(|_| super::shape_error())?;
            let plan = K2EarlyPlan::new(&placed.shape, &link_geo, capacity, offset)
                .map_err(|_| super::shape_error())?;
            let bank_bytes = plan.bank_bytes().map_err(|_| super::shape_error())?;
            let bank_fields = bank_bytes.map(|b| b.div_ceil(size_of::<F128>()).max(1));
            let input_fields = size_of::<K2Input>().div_ceil(size_of::<F128>());
            let result_fields = size_of::<K2Endpoint>().div_ceil(size_of::<F128>());
            let workspace_fields = K2_WORKSPACE_BYTES.div_ceil(size_of::<F128>());
            let live = MEMORY_BYTECODE..=MEMORY_BYTECODE;
            parts.push(K2PartSlots {
                partition,
                plan,
                input: shape.table(input_fields, live.clone())?,
                result: shape.table(result_fields, live.clone())?,
                banks: [
                    shape.table(bank_fields[0], live.clone())?,
                    shape.table(bank_fields[1], live.clone())?,
                ],
                bank_fields,
                workspace: shape.table(workspace_fields, live)?,
            });
            total_header_rows = total_header_rows.saturating_add(capacity);
        }
        let live = MEMORY_BYTECODE..=MEMORY_BYTECODE;
        let cycle_fields = descriptor.log_T().max(1);
        Ok(Some(Self {
            parts,
            batch_rounds,
            headers: shape.table(total_header_rows.max(1), live.clone())?,
            total_header_rows,
            status: shape.table(1, live.clone())?,
            driver: shape.table(3, live.clone())?,
            r_bit: shape.table(6, live.clone())?,
            r_3: shape.table(cycle_fields, live.clone())?,
            receipt: shape.table(
                size_of::<K2Progress>().div_ceil(size_of::<F128>()),
                live.clone(),
            )?,
            invocation: shape.table(size_of::<K2Invocation>().div_ceil(size_of::<F128>()), live)?,
        }))
    }
}

#[cfg(any(feature = "cuda", feature = "test-utils"))]
fn pack_bytes_fields(raw: &[u8]) -> Vec<F128> {
    let mut out = Vec::with_capacity(raw.len().div_ceil(size_of::<F128>()).max(1));
    for chunk in raw.chunks(size_of::<F128>()) {
        let mut buf = [0u8; 16];
        buf[..chunk.len()].copy_from_slice(chunk);
        out.push(F128::from_raw(u128::from_le_bytes(buf)));
    }
    if out.is_empty() {
        out.push(F128::zero());
    }
    out
}

#[cfg(any(feature = "cuda", feature = "test-utils"))]
fn field_limbs(x: F128) -> [u64; 2] {
    let raw = x.to_raw();
    [raw as u64, (raw >> 64) as u64]
}

#[cfg(any(feature = "cuda", feature = "test-utils"))]
#[expect(
    unsafe_code,
    reason = "orders the replay receipt check on the K2 compute stream"
)]
fn check_z2_receipt(
    captured: &ResidentReplayKeccak,
    status: &DeviceTable<F128>,
) -> Result<(), BinaryJoltProverError> {
    // SAFETY: both entry points in early.cuh use the same receipt and stream ABI.
    unsafe extern "C" {
        #[cfg_attr(feature = "cuda", link_name = "bjk_early_check_z2_cuda")]
        #[cfg_attr(not(feature = "cuda"), link_name = "bjk_early_check_z2_host")]
        fn check_z2(
            stream: u64,
            done: *const u64,
            failure: *const u32,
            generation: u64,
            magic: u64,
            invocation: u64,
            status: *mut u32,
        ) -> i32;
    }

    let ResidentReplayKeccak {
        identity,
        receipt,
        parts,
    } = captured;
    let done = receipt.completion();
    let failure = receipt.failure();
    let invocation = receipt.invocation();
    if parts.iter().any(|part| {
        part.identity() != *identity
            || part.invocation() != invocation
            || !part.completion().lease.same_claim(&done.lease)
            || !part.failure().lease.same_claim(&failure.lease)
    }) {
        return Err(malformed());
    }
    status
        .ctx
        .launch_leases(
            "cuda.k2.early.check_z2",
            [&done.lease, &failure.lease, &status.lease].into_iter(),
            |stream| {
                // SAFETY: the scatter reserves four completion words and a failure latch.
                // The same stream orders both reads and the status write before projection.
                unsafe {
                    check_z2(
                        stream.addr() as u64,
                        done.device().cast(),
                        failure.device().cast(),
                        identity.generation,
                        REPLAY_COMPLETE,
                        invocation,
                        status.device_mut().cast(),
                    )
                }
            },
        )
        .map_err(device)
}

#[cfg(any(feature = "cuda", feature = "test-utils"))]
struct OwnedPartBufs {
    input: DeviceTable<F128>,
    result: DeviceTable<F128>,
    banks: [DeviceTable<F128>; 2],
    workspace: DeviceTable<F128>,
}

#[cfg(any(feature = "cuda", feature = "test-utils"))]
pub(super) struct K2Ready {
    batch: K2EarlyBatch,
    parts: Vec<OwnedPartBufs>,
    headers: DeviceTable<F128>,
    live: [u32; 2],
    status: DeviceTable<F128>,
    driver: DeviceTable<F128>,
    r_bit: DeviceTable<F128>,
    r_3: DeviceTable<F128>,
    receipt: DeviceTable<F128>,
    invocation: DeviceTable<F128>,
}

impl CudaSession<'_> {
    pub(in crate::backend) fn k2_addresses(
        &self,
        descriptor: &FamilyDescriptor,
        proof: ProofScope,
        links: &[EarlyLink<'_>],
    ) -> Result<Option<Vec<(F128, usize)>>, BinaryJoltProverError> {
        if !self.has_resident_k2_source(proof) {
            return if self.is_resident_proof() {
                Err(malformed())
            } else {
                Ok(None)
            };
        }
        #[cfg(not(any(feature = "cuda", feature = "test-utils")))]
        {
            let _ = (descriptor, links);
            Err(malformed())
        }
        #[cfg(any(feature = "cuda", feature = "test-utils"))]
        {
            let records = self
                .shape
                .memory_layouts_for(descriptor)
                .record_bytecode
                .as_ref()
                .ok_or_else(malformed)?;
            let k2 = records.k2().ok_or_else(malformed)?;
            let generation = records.k2_generation.fetch_add(1, Ordering::Relaxed);
            let ready = prepare_k2(k2, self, proof, links, None, generation)?;
            let shares = k2
                .parts
                .iter()
                .zip(&ready.parts)
                .map(|(part, buffers)| {
                    let fields = buffers.result.to_host_prefix(1).map_err(device)?;
                    let address = *fields.first().ok_or_else(malformed)?;
                    Ok((address, ready.live[part.partition.index()] as usize))
                })
                .collect::<Result<Vec<_>, BinaryJoltProverError>>()?;
            Ok(Some(shares))
        }
    }
}

#[cfg(any(feature = "cuda", feature = "test-utils"))]
impl K2PeerPlan {
    pub(super) fn prepare_for_fold(
        &self,
        session: &CudaSession<'_>,
        proof: ProofScope,
        upstream: &MemoryBytecodeInputs<'_>,
        port_replay: Option<&PortReplayState>,
        generation: u64,
    ) -> Result<K2Ready, BinaryJoltProverError> {
        let replay = port_replay.ok_or_else(malformed)?;
        if replay.keccak_draws.len() != self.parts.len() {
            return Err(malformed());
        }
        let r_bit = upstream.router_slots.x.get(..6).ok_or_else(malformed)?;
        let links = upstream
            .router_cycles
            .ports
            .flags
            .iter()
            .zip(&replay.values.flags)
            .map(|(draw, values)| EarlyLink {
                draw,
                count: values.count,
                weights: &values.weights,
                z_link: values.z_link,
                r_bit,
                r_3: upstream.router_cycles.r_3(),
            })
            .collect::<Vec<_>>();
        prepare_k2(self, session, proof, &links, Some(replay), generation)
    }
}

#[cfg(any(feature = "cuda", feature = "test-utils"))]
fn prepare_k2(
    k2: &K2PeerPlan,
    session: &CudaSession<'_>,
    proof: ProofScope,
    links: &[EarlyLink<'_>],
    replay: Option<&PortReplayState>,
    generation: u64,
) -> Result<K2Ready, BinaryJoltProverError> {
    let ctx = session.context();
    let first = links.first().ok_or_else(malformed)?;
    let r_bit = first.r_bit;
    let r_3 = first.r_3;
    if links.len() != k2.parts.len()
        || r_bit.len() != 6
        || links.iter().zip(&k2.parts).any(|(link, part)| {
            link.r_bit != r_bit
                || link.r_3 != r_3
                || link.weights.len() != 2
                || link.draw.ports.len() > 3
                || link.draw.r_link.len() != part.plan.record_bits()
                || r_3.len() != part.plan.cycle_bits()
        })
    {
        return Err(malformed());
    }
    let status_dev = ctx.reserve(k2.status, 1).map_err(device)?;
    ctx.zero_table(&status_dev).map_err(device)?;
    let captured = session.resident_replay_keccak(proof);
    if let Some(capture) = &captured {
        check_z2_receipt(capture, &status_dev)?;
    }

    // Prefer already device-resident K2 headers or project directly on device
    // from Stage A Z2 KeccakHistory (zero host witness reconstruction or upload),
    // attaching the projected headers via `attach_resident_k2_headers`.
    // Fail closed on strict resident proofs when neither is present.
    let cached = session.resident_k2_headers(proof);
    let publish_projection = cached.is_none() && captured.is_some();
    let (headers_dev, part_live) = if let Some((resident_headers, resident_live)) = cached {
        if !ctx.same_context(&resident_headers.ctx) || resident_headers.len() < k2.total_header_rows
        {
            return Err(malformed());
        }
        for part in &k2.parts {
            if (resident_live[part.partition.index()] as usize) > part.plan.capacity() {
                return Err(malformed());
            }
        }
        (resident_headers, resident_live)
    } else if let Some(ResidentReplayKeccak {
        identity,
        parts: replay_parts,
        ..
    }) = captured
    {
        let dev = ctx
            .reserve(k2.headers, k2.total_header_rows.max(1))
            .map_err(device)?;
        ctx.zero_table(&dev).map_err(device)?;
        let mut live_counts = [0u32; 2];
        let mut z2_parts = [Z2HeaderPart::default(); 2];
        let mut z2_count = 0u32;
        let mut dst_offset = 0u32;
        let mut ordered_sources = Vec::with_capacity(k2.parts.len());
        for part in &k2.parts {
            if let Some(history) = replay_parts
                .iter()
                .find(|entry| entry.partition() == part.partition)
            {
                let live = history.live();
                if live > part.plan.capacity() {
                    return Err(malformed());
                }
                let live_u32 = u32::try_from(live).map_err(|_| malformed())?;
                live_counts[part.partition.index()] = live_u32;
                if live_u32 > 0 {
                    let (src_headers, _) = history.tables(identity).map_err(device)?;
                    if !ctx.same_context(&src_headers.ctx) {
                        return Err(malformed());
                    }
                    let [call0, call1] = part.partition.flavours();
                    z2_parts[z2_count as usize] = Z2HeaderPart {
                        src: src_headers.device().addr() as u64,
                        live: live_u32,
                        dst_offset,
                        call0: call0 as u32,
                        call1: call1 as u32,
                    };
                    z2_count += 1;
                    dst_offset = dst_offset.checked_add(live_u32).ok_or_else(malformed)?;
                    ordered_sources.push(src_headers.ordered_fields());
                }
            }
        }
        if z2_count > 0 {
            let z2_batch = Z2HeaderBatch {
                parts: z2_parts,
                dst: dev.device_mut().addr() as u64,
                status: status_dev.device_mut().addr() as u64,
                count: z2_count,
                trace_bits: identity.log_t,
            };
            let mut order_refs: Vec<&DeviceTable<F128>> =
                Vec::with_capacity(ordered_sources.len() + 2);
            order_refs.push(&dev);
            order_refs.push(&status_dev);
            order_refs.extend(ordered_sources.iter());
            z2_batch
                .project_on_context(ctx, &order_refs)
                .map_err(device)?;
        }
        (dev, live_counts)
    } else if session.is_resident_proof() {
        telemetry::decline("memory.bytecode.missing_k2_headers", true);
        return Err(device(ReceiptError::State));
    } else {
        let replay = replay.ok_or_else(malformed)?;
        if replay.keccak_headers.len() != k2.parts.len() {
            return Err(malformed());
        }
        let mut all_headers = Vec::with_capacity(k2.total_header_rows);
        let mut live_counts = [0u32; 2];
        for (idx, part) in k2.parts.iter().enumerate() {
            let live_headers = &replay.keccak_headers[idx];
            if live_headers.len() > part.plan.capacity() {
                return Err(malformed());
            }
            for &[cycle_flags, b0, b1, b2] in live_headers {
                all_headers.push(K2Header {
                    cycle_flags,
                    bases: [b0, b1, b2],
                });
            }
            live_counts[part.partition.index()] =
                u32::try_from(live_headers.len()).map_err(|_| malformed())?;
        }
        all_headers.resize(k2.total_header_rows.max(1), K2Header::default());
        let header_fields: Vec<F128> = all_headers
            .iter()
            .map(|h| {
                let lo = u64::from(h.cycle_flags) | (u64::from(h.bases[0]) << 32);
                let hi = u64::from(h.bases[1]) | (u64::from(h.bases[2]) << 32);
                F128::from_raw(u128::from(lo) | (u128::from(hi) << 64))
            })
            .collect();
        let dev = DeviceTable::from_host(ctx, k2.headers, &header_fields).map_err(device)?;
        (dev, live_counts)
    };

    let mut part_inputs = Vec::with_capacity(k2.parts.len());
    let mut part_endpoints = Vec::with_capacity(k2.parts.len());
    for (idx, (part, flag_vals)) in k2.parts.iter().zip(links).enumerate() {
        let live = part_live[part.partition.index()];
        let flag_draw = flag_vals.draw;
        let mut input = K2Input {
            live,
            lane: field_limbs(flag_draw.lane),
            count: field_limbs(flag_vals.count),
            link: field_limbs(flag_vals.z_link),
            ..K2Input::default()
        };
        for (dst, &src) in input.cycle.iter_mut().zip(r_3) {
            *dst = field_limbs(src);
        }
        for (dst, &src) in input.record.iter_mut().zip(&flag_draw.r_link) {
            *dst = field_limbs(src);
        }
        for (dst, &src) in input.bit.iter_mut().zip(r_bit) {
            *dst = field_limbs(src);
        }
        for (dst, &src) in input.ports.iter_mut().zip(&flag_draw.ports) {
            *dst = field_limbs(src);
        }
        for (dst, &src) in input.weights.iter_mut().zip(flag_vals.weights) {
            *dst = field_limbs(src);
        }
        part_inputs.push(input.to_fields());

        if let Some(replay) = replay {
            let k_draw = &replay.keccak_draws[idx];
            let mut draw_vec = vec![k_draw.rho[0], k_draw.rho[1], k_draw.prefix];
            for cert in &k_draw.certificate {
                if let Some(m) = cert.mirror {
                    draw_vec.push(m);
                }
                draw_vec.push(cert.padding);
            }
            part_endpoints.push(K2Endpoint::with_draws_fields(&draw_vec).map_err(device)?);
        }
    }

    let driver_dev = ctx.reserve(k2.driver, 3).map_err(device)?;
    ctx.zero_table(&driver_dev).map_err(device)?;
    let r_bit_dev = DeviceTable::from_host(ctx, k2.r_bit, r_bit).map_err(device)?;
    let r_3_dev = DeviceTable::from_host(ctx, k2.r_3, r_3).map_err(device)?;
    let inv = K2Invocation::for_early(generation.max(1), part_live);
    let inv_fields = pack_bytes_fields(&inv.bytes());
    let inv_dev = DeviceTable::from_host(ctx, k2.invocation, &inv_fields).map_err(device)?;
    let progress_bytes = K2Progress::registered_for_early(inv, inv_dev.device().addr() as u64);
    let receipt_fields = pack_bytes_fields(&progress_bytes);
    let receipt_dev = DeviceTable::from_host(ctx, k2.receipt, &receipt_fields).map_err(device)?;

    let mut owned_parts = Vec::with_capacity(k2.parts.len());
    for (idx, (part, input_f)) in k2.parts.iter().zip(&part_inputs).enumerate() {
        owned_parts.push(OwnedPartBufs {
            input: DeviceTable::from_host(ctx, part.input, input_f).map_err(device)?,
            result: if let Some(fields) = part_endpoints.get(idx) {
                DeviceTable::from_host(ctx, part.result, fields).map_err(device)?
            } else {
                ctx.reserve(
                    part.result,
                    size_of::<K2Endpoint>().div_ceil(size_of::<F128>()),
                )
                .map_err(device)?
            },
            banks: [
                ctx.reserve(part.banks[0], part.bank_fields[0])
                    .map_err(device)?,
                ctx.reserve(part.banks[1], part.bank_fields[1])
                    .map_err(device)?,
            ],
            workspace: ctx
                .reserve(
                    part.workspace,
                    K2_WORKSPACE_BYTES.div_ceil(size_of::<F128>()),
                )
                .map_err(device)?,
        });
    }

    let mut raw_parts = Vec::with_capacity(k2.parts.len());
    let headers_addr = headers_dev.device().addr() as u64;
    for (part, bufs) in k2.parts.iter().zip(&owned_parts) {
        raw_parts.push(part.plan.bind(
            headers_addr,
            bufs.input.device().addr() as u64,
            bufs.result.device_mut().addr() as u64,
            [
                bufs.banks[0].device_mut().addr() as u64,
                bufs.banks[1].device_mut().addr() as u64,
            ],
            bufs.workspace.device_mut().addr() as u64,
        ));
    }

    let k2_ctx = K2Context {
        driver: driver_dev.device().addr() as u64,
        r_bit: r_bit_dev.device().addr() as u64,
        r_3: r_3_dev.device().addr() as u64,
        receipt: receipt_dev.device_mut().addr() as u64,
        invocation: inv_dev.device().addr() as u64,
    };
    let batch = K2EarlyBatch::new(
        &raw_parts,
        u32::try_from(k2.batch_rounds).map_err(|_| malformed())?,
        status_dev.device_mut().addr() as u64,
        k2_ctx,
    )
    .map_err(device)?;
    let ready = K2Ready {
        batch,
        parts: owned_parts,
        headers: headers_dev,
        live: part_live,
        status: status_dev,
        driver: driver_dev,
        r_bit: r_bit_dev,
        r_3: r_3_dev,
        receipt: receipt_dev,
        invocation: inv_dev,
    };
    let tables = ready.tables();
    if replay.is_some() {
        K2EarlyBatch::prepare_on_context(&ready.batch, ctx, &tables).map_err(device)?;
    } else {
        ready
            .batch
            .addresses_on_context(ctx, &tables)
            .map_err(device)?;
    }
    ready.check_status()?;
    if publish_projection {
        session
            .attach_resident_k2_headers(proof, ready.headers.clone(), part_live)
            .map_err(device)?;
    }
    Ok(ready)
}

#[cfg(any(feature = "cuda", feature = "test-utils"))]
impl K2Ready {
    fn tables(&self) -> Vec<&DeviceTable<F128>> {
        let mut tables = vec![
            &self.headers,
            &self.status,
            &self.driver,
            &self.r_bit,
            &self.r_3,
            &self.receipt,
            &self.invocation,
        ];
        for p in &self.parts {
            tables.extend([&p.input, &p.result, &p.banks[0], &p.banks[1], &p.workspace]);
        }
        tables
    }

    pub(super) fn check_status(&self) -> Result<(), BinaryJoltProverError> {
        let status = self.status.to_host().map_err(device)?;
        if status
            .first()
            .is_none_or(|word| (word.to_raw() as u32) != 0)
        {
            return Err(device(ReceiptError::State));
        }
        Ok(())
    }
}

#[cfg(any(feature = "cuda", feature = "test-utils"))]
struct K2Projection<'a> {
    ready: &'a K2Ready,
    index: usize,
    members: Vec<(LinkMember, F128)>,
    wire: Vec<LinkOutput>,
}

#[cfg(any(feature = "cuda", feature = "test-utils"))]
impl K2Ready {
    pub(super) fn projection(
        &self,
        descriptor: &FamilyDescriptor,
        partition: KeccakPartition,
        sources: Sources<'_>,
        queued: &[Box<dyn HostedProver>],
    ) -> Result<Box<dyn ResidentProjection + '_>, BinaryJoltProverError> {
        let (index, placed) = descriptor
            .keccak_ports()
            .iter()
            .enumerate()
            .find(|(_, placed)| placed.shape.partition() == partition)
            .ok_or_else(malformed)?;
        let replay = sources.port_replay.ok_or_else(malformed)?;
        let draw = replay.keccak_draws.get(index).ok_or_else(malformed)?;
        let router = sources.upstream.router_cycles;
        let flags = router.ports.flags.get(index).ok_or_else(malformed)?;
        let checks = placed
            .shape
            .link_members(draw, flags, router.r_3())
            .map_err(BinaryJoltVerifierError::from)?;
        let values = replay.values.flags.get(index).ok_or_else(malformed)?;
        let weights = values
            .weights
            .as_slice()
            .try_into()
            .map_err(|_| malformed())?;
        let address = *replay.keccak_addresses.get(index).ok_or_else(malformed)?;
        let claims = draw
            .input_terms(weights, values.count, values.z_link, address)
            .map(|terms| {
                terms
                    .into_iter()
                    .flatten()
                    .map(|(c, v)| c * v)
                    .sum::<F128>()
            });
        if queued.len() != claims.len()
            || checks.len() != claims.len()
            || queued.iter().zip(claims).any(|(member, input)| {
                member.device_spec().is_some() || member.input_claim() != input
            })
        {
            return Err(malformed());
        }
        let members = checks.into_iter().zip(claims).collect();
        Ok(Box::new(K2Projection {
            ready: self,
            index,
            members,
            wire: placed.shape.link_outputs(),
        }))
    }
}

#[cfg(any(feature = "cuda", feature = "test-utils"))]
impl ResidentProjection for K2Projection<'_> {
    fn inputs(&self) -> Vec<&DeviceTable<F128>> {
        self.ready.tables()
    }

    fn enqueue(&self, member: usize, step: Step<'_>) -> Result<i32, Failure> {
        self.ready.batch.project_member(self.index, member, step)
    }

    fn with_checks(
        &self,
        wires: &[&[F128]],
        visit: &mut CheckVisitor<'_>,
    ) -> Result<(), BinaryJoltProverError> {
        let [wire] = wires else {
            return Err(malformed());
        };
        let checks = self
            .members
            .iter()
            .map(|(member, input)| {
                LinkCheck::new(member.clone(), *input, wire, &self.wire)
                    .map_err(BinaryJoltVerifierError::from)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let refs = checks
            .iter()
            .map(|check| check as &dyn HostedMember)
            .collect::<Vec<_>>();
        visit(&refs)
    }
}
