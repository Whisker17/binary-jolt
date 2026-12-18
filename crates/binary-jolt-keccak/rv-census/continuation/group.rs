//! Verification of consecutive advised continuation proofs.

use crate::continuation::{request::PredecessorPort as WitnessPort, KeyRoute, Request, RequestKey};
#[cfg(not(target_os = "zkvm"))]
use crate::envelope::{Reader, INPUT_LIMIT};
#[cfg(not(target_os = "zkvm"))]
use binary_jolt_verifier::{
    admission::descriptor::admission::CONTINUATION_ADVICE_CHUNK_CAP,
    proof::stream::list::{self, List},
};
use binary_jolt_verifier::{
    advice::AdvicePolicy,
    continuation::Role,
    join::{
        compose,
        group::{
            AdmittedChunk, ContextKeys, GroupContext, GroupPhase, GroupRequest, Incoming,
            InteriorPort, NativeAdmission, PinnedGroup, PinnedSuccessor, PredecessorPort,
            VerifiedInterval,
        },
    },
    snapshot::{SnapshotCertificate, SnapshotCertificateBytes},
    whir::WhirBits,
};

const FRAME: u64 = 80;
const CONTEXT: u64 = 81;
const PROOF: u64 = 82;
const CERTIFICATE: u64 = 83;
const VERIFY: u64 = 84;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Phase {
    Prepare,
    DecodeChunk(u32),
    DecodeCertificate(u32),
    VerifyChunk(u32),
    VerifyCertificate(u32),
    Export,
    Between(u32),
    AdmitChunk(u32),
}

#[cfg(not(target_os = "zkvm"))]
pub fn encode(frames: &[&[u8]]) -> Result<Vec<u8>, u64> {
    if frames.is_empty() {
        return Err(FRAME);
    }
    let list = list::encode(
        frames,
        CONTINUATION_ADVICE_CHUNK_CAP as usize,
        INPUT_LIMIT - 8,
    )
    .map_err(|_| FRAME)?;
    let length = list.len() + 8;
    let mut bytes = Vec::with_capacity(length);
    bytes.extend_from_slice(&(length as u64).to_le_bytes());
    bytes.extend_from_slice(&list);
    Ok(bytes)
}

#[cfg(not(target_os = "zkvm"))]
pub fn verify<'a>(
    bytes: &'a [u8],
    keys: &[[u8; 32]],
    route: KeyRoute<'_>,
    mut authorize: impl FnMut(&'a [u8]) -> Result<Request<'a>, u64>,
    mut observe: impl FnMut(Phase),
) -> Result<VerifiedInterval<NativeAdmission<WhirBits>>, u64> {
    observe(Phase::Prepare);
    let mut frame = Reader::new(bytes);
    if bytes.len() > INPUT_LIMIT || frame.word()? != bytes.len() as u64 {
        return Err(FRAME);
    }
    let mut items = List::read(
        frame.take(frame.remaining())?,
        8,
        CONTINUATION_ADVICE_CHUNK_CAP as usize,
        INPUT_LIMIT,
    )
    .map_err(|_| FRAME)?;
    let count = items.remaining();
    if count == 0 {
        return Err(FRAME);
    }
    let first = authorize(items.item().map_err(|_| FRAME)?.1)?;
    if count > first.chunk_count as usize {
        return Err(FRAME);
    }
    // Zero-length siblings can fit a large directory into a small frame.
    let mut rest = Vec::new();
    for _ in 1..count {
        let request = authorize(items.item().map_err(|_| FRAME)?.1)?;
        rest.try_reserve(1).map_err(|_| FRAME)?;
        rest.push(request);
    }
    items.finish().map_err(|_| FRAME)?;
    verify_requests(&first, &rest, keys, route, observe)
}

enum IncomingCertificate<'a> {
    Owned(SnapshotCertificate),
    Wire(SnapshotCertificateBytes<'a>),
}

/// Verify consecutive requests under the same execution and join their intervals.
#[cfg(not(target_os = "zkvm"))]
pub fn verify_requests<'wire>(
    first: &Request<'wire>,
    rest: &[Request<'wire>],
    keys: &[[u8; 32]],
    route: KeyRoute<'_>,
    observe: impl FnMut(Phase),
) -> Result<VerifiedInterval<NativeAdmission<WhirBits>>, u64> {
    verify_requests_cached(
        first,
        rest,
        ContextKeys::Legacy(keys),
        &mut None,
        route,
        observe,
    )
}

pub fn verify_requests_cached<'wire>(
    first: &Request<'wire>,
    rest: &[Request<'wire>],
    keys: ContextKeys<'_>,
    cache: &mut Option<RequestKey<'wire>>,
    route: KeyRoute<'_>,
    mut observe: impl FnMut(Phase),
) -> Result<VerifiedInterval<NativeAdmission<WhirBits>>, u64> {
    let start = chunk_index(first)?;
    let count = rest.len().checked_add(1).ok_or(FRAME)?;
    let end = start
        .checked_add(u32::try_from(count).map_err(|_| FRAME)?)
        .filter(|&end| end <= first.chunk_count)
        .ok_or(FRAME)?;
    for (index, request) in (start..end).skip(1).zip(rest) {
        if chunk_index(request)? != index || !same_execution(first, request) {
            return Err(CONTEXT);
        }
        request.check_proof_prefix()?;
    }
    let pinned = first.configuration.xbigint() || first.configuration.m();
    let borrow_incoming = count == 1 && pinned;
    first.with_cached_parameters(cache, route, |preprocessing, common| {
        let mut chunks = ChildProofs(Vec::with_capacity(count));
        let mut certificates = Vec::with_capacity(rest.len());
        let mut external = None;
        for (offset, request) in std::iter::once(first).chain(rest).enumerate() {
            let index = chunk_index(request)?;
            observe(Phase::DecodeChunk(index));
            if pinned {
                observe(Phase::AdmitChunk(index));
            }
            let chunk = AdmittedChunk::pinned(
                request.proof,
                preprocessing,
                &request.statement,
                common,
                None,
            )
            .map_err(|_| PROOF)?;
            if pinned {
                observe(Phase::DecodeChunk(index));
            }
            chunks.0.push(chunk);
            observe(Phase::Between(index));
            if let Some(port) = &request.incoming {
                let cut = port.request.chunk.checked_add(1).ok_or(CERTIFICATE)?;
                observe(Phase::DecodeCertificate(cut));
                if borrow_incoming && offset == 0 {
                    let at = request
                        .proof_offset()
                        .checked_add(request.proof.len())
                        .and_then(|end| end.checked_add(8))
                        .ok_or(CERTIFICATE)?;
                    let certificate = SnapshotCertificateBytes::at(port.certificate, at);
                    external = Some((
                        predecessor_port(port),
                        IncomingCertificate::Wire(certificate),
                    ));
                } else {
                    let certificate = SnapshotCertificate::from_bytes(
                        port.request.snapshot.n(),
                        port.certificate,
                    )
                    .map_err(|_| CERTIFICATE)?;
                    if offset == 0 {
                        external = Some((
                            predecessor_port(port),
                            IncomingCertificate::Owned(certificate),
                        ));
                    } else {
                        certificates.push(certificate);
                    }
                }
                observe(Phase::Between(index));
            }
        }
        let context = GroupContext {
            preprocessing,
            execution: common.execution(),
            chunk_count: first.chunk_count,
            genesis_log_T: first.log_T,
            genesis_log_ram: first.genesis_log_ram,
            keys,
            policy: AdvicePolicy::Require,
            expected_halt_pc: None,
        };
        chunks.verify(
            &context,
            start,
            &certificates,
            external.as_ref().map(|(port, cert)| (port, cert)),
            observe,
        )
    })?
}

pub fn same_execution(left: &Request<'_>, right: &Request<'_>) -> bool {
    left.key == right.key
        && left.configuration == right.configuration
        && left.genesis_log_ram == right.genesis_log_ram
        && left.chunk_count == right.chunk_count
        && left.chunk_cap == right.chunk_cap
        && left.identity == right.identity
        && left.log_T == right.log_T
        && left.statement.device == right.statement.device
}

pub fn chunk_index(request: &Request<'_>) -> Result<u32, u64> {
    Ok(request
        .statement
        .continuation
        .as_ref()
        .ok_or(CONTEXT)?
        .index())
}

struct ChildProofs<'a, 'wire>(Vec<AdmittedChunk<'a, 'wire, WhirBits>>);

impl ChildProofs<'_, '_> {
    // Keep verification scratch off the RV64 stack during child admission.
    #[cfg_attr(target_os = "zkvm", inline(never))]
    fn verify(
        &self,
        context: &GroupContext<'_, WhirBits>,
        start: u32,
        certificates: &[SnapshotCertificate],
        incoming: Option<(&InteriorPort, &IncomingCertificate<'_>)>,
        mut observe: impl FnMut(Phase),
    ) -> Result<VerifiedInterval<NativeAdmission<WhirBits>>, u64> {
        let phase = |phase| {
            observe(match phase {
                GroupPhase::Prepare => Phase::Prepare,
                GroupPhase::Chunk { index } => Phase::VerifyChunk(index),
                GroupPhase::Certificate { cut } => Phase::VerifyCertificate(cut),
                GroupPhase::Between { index } => Phase::Between(index),
                GroupPhase::Export => Phase::Export,
            });
        };
        let incoming = match incoming {
            Some((port, IncomingCertificate::Wire(certificate))) => {
                let [chunk] = self.0.as_slice() else {
                    return Err(CONTEXT);
                };
                if !certificates.is_empty() {
                    return Err(CONTEXT);
                }
                return compose(
                    GroupRequest {
                        context,
                        group: PinnedSuccessor {
                            start,
                            chunk,
                            incoming: Incoming {
                                port,
                                certificate: *certificate,
                            },
                        },
                    },
                    phase,
                )
                .map_err(|_| VERIFY);
            }
            Some((port, IncomingCertificate::Owned(certificate))) => {
                Some(Incoming { port, certificate })
            }
            None => None,
        };
        compose(
            GroupRequest {
                context,
                group: PinnedGroup {
                    start,
                    chunks: &self.0,
                    certificates,
                    incoming,
                },
            },
            phase,
        )
        .map_err(|_| VERIFY)
    }
}

pub fn predecessor_port(port: &WitnessPort<'_>) -> InteriorPort {
    let index = port.request.chunk;
    InteriorPort {
        pc: port.exit_pc,
        registers: port.registers.clone(),
        predecessor: PredecessorPort {
            index,
            role: if index == 0 {
                Role::First
            } else {
                Role::Middle
            },
            log_ram: port.log_ram,
            request: port.request.clone(),
            seal: port.seal,
        },
    }
}
