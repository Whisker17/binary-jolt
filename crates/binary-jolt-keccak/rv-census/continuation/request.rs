//! Transport for a pinned continuation statement, native proof and incoming certificate.

use super::envelope::{DeviceRef, FrameError, Reader, INPUT_LIMIT};
use binary_jolt_arith::{Configuration, TraceExponent};
#[cfg(all(not(target_os = "zkvm"), any(test, feature = "host-test-utils")))]
use binary_jolt_verifier::admission::descriptor::rows;
#[cfg(not(target_os = "zkvm"))]
use binary_jolt_verifier::{
    admission::descriptor::RegistrationDescriptor, advice::CheckedAdvisedExecution,
    key::ProgramMetadata, verifier::VerifiedChunk,
};
use binary_jolt_verifier::{
    advice::{AdviceIdentity, AdvicePolicy, AdviceRegion},
    continuation::{Continuation, Role},
    format::ProofKind,
    join::chunk_index_in_horizon,
    key::registered_key_prefix,
    proof::check_registered_execution_prefix_for,
    snapshot::{SnapshotIdentity, SnapshotRequest},
    statement::Statement,
    whir::wire::WhirCommitment,
};
#[cfg(not(target_os = "zkvm"))]
use common::jolt_device::JoltDevice;
use common::jolt_device::{MemoryConfig, MemoryLayout};
use jolt_field::F128;
use jolt_transcript::PROTOCOL_ID;

const MAGIC: &[u8; 8] = b"KRVC0001";
const REQUEST_END: u8 = 1;
pub const CONTEXT_MISMATCH: u64 = 60;
const INVALID_FRAME: u64 = 70;
const INVALID_CONTEXT: u64 = 71;
const INVALID_ROLE: u64 = 72;
const INVALID_PORT: u64 = 73;

#[expect(non_snake_case, reason = "log_T follows the proof header")]
pub struct Request<'a> {
    pub configuration: Configuration,
    pub log_T: TraceExponent,
    pub genesis_log_ram: u8,
    pub key: &'a [u8],
    pub chunk_cap: u32,
    pub chunk_count: u32,
    pub identity: AdviceIdentity,
    pub incoming: Option<PredecessorPort<'a>>,
    pub statement: Statement,
    pub proof: &'a [u8],
    pub context: &'a [u8],
    proof_offset: usize,
}

pub struct PredecessorPort<'a> {
    pub log_ram: u8,
    pub exit_pc: u64,
    pub registers: Vec<u64>,
    pub request: SnapshotRequest,
    pub seal: [u8; 32],
    pub certificate: &'a [u8],
}

pub(super) struct PortRef<'a> {
    pub log_ram: u8,
    pub exit_pc: u64,
    pub registers: &'a [u64],
    pub request: &'a SnapshotRequest,
    pub seal: [u8; 32],
}

impl Request<'_> {
    #[cfg(not(target_os = "zkvm"))]
    pub fn is_context(bytes: &[u8]) -> bool {
        bytes.starts_with(MAGIC)
    }

    #[cfg(not(target_os = "zkvm"))]
    pub fn is_request(bytes: &[u8]) -> bool {
        let mut frame = Reader::new(bytes);
        frame.word().is_ok() && frame.blob().is_ok_and(Self::is_context)
    }
}

impl<'a> Request<'a> {
    pub fn parse(bytes: &'a [u8], context: &[u8]) -> Result<Self, u64> {
        Self::parse_embedded(bytes, |wire_context| {
            if wire_context == context {
                Ok(())
            } else {
                Err(CONTEXT_MISMATCH)
            }
        })
    }

    /// The caller checks the execution context against the authenticated receipt
    /// when it has no pinned chunk context.
    pub fn parse_embedded(
        bytes: &'a [u8],
        authorize: impl FnOnce(&'a [u8]) -> Result<(), u64>,
    ) -> Result<Self, u64> {
        Self::parse_checked(bytes, authorize).map_err(FrameError::status)
    }

    pub fn parse_checked(
        bytes: &'a [u8],
        authorize: impl FnOnce(&'a [u8]) -> Result<(), u64>,
    ) -> Result<Self, FrameError> {
        let mut frame = Reader::new(bytes);
        if bytes.len() > INPUT_LIMIT || frame.word()? != bytes.len() as u64 {
            return Err(INVALID_FRAME.into());
        }
        let wire_context = frame.blob()?;
        authorize(wire_context)?;
        let pad = wire_context.len().wrapping_neg() & 7;
        if frame.take(pad)?.iter().any(|&byte| byte != 0) {
            return Err(INVALID_FRAME.into());
        }
        let proof = frame.blob()?;
        let _ = ProofKind::Advised
            .read(proof)
            .map_err(|error| FrameError::Format {
                status: INVALID_FRAME,
                error,
            })?;
        let proof_offset = bytes.len() - frame.remaining() - proof.len();
        let mut reader = Reader::new(wire_context);
        if reader.take(MAGIC.len())? != MAGIC || reader.take(PROTOCOL_ID.len())? != PROTOCOL_ID {
            return Err(INVALID_CONTEXT.into());
        }
        let configuration =
            Configuration::from_mask(u16::from(read_byte(&mut reader)?)).ok_or(INVALID_CONTEXT)?;
        let registers = configuration.register_count();
        let genesis_log_ram = read_byte(&mut reader)?;
        let chunk_cap = read_u32(&mut reader)?;
        let chunk_count = read_u32(&mut reader)?;
        let index = read_u32(&mut reader)?;
        let role = chunk_role(index, chunk_count, chunk_cap)?;

        let device = read_device(&mut reader)?;
        let region =
            AdviceRegion::new(&device.layout, reader.word()?).map_err(|_| INVALID_CONTEXT)?;
        let root = read_array(&mut reader)?;
        let samples = read_samples(&mut reader)?;
        let key = reader.blob()?;
        let (descriptor, _) = registered_key_prefix(key).map_err(|error| FrameError::Format {
            status: INVALID_CONTEXT,
            error,
        })?;

        let trace_exponent = check_registered_execution_prefix_for(
            proof,
            (role, index),
            &device.layout,
            configuration,
            descriptor,
            AdvicePolicy::Require,
        )
        .map_err(|error| FrameError::proof(INVALID_FRAME, error))?;
        let certificate = role.has_input().then(|| frame.blob()).transpose()?;
        if frame.take(1)? != [REQUEST_END] || !frame.empty() {
            return Err(INVALID_FRAME.into());
        }
        let continuation = read_continuation(&mut reader, role, index, registers)?;
        continuation
            .check_cycles(trace_exponent)
            .map_err(|_| INVALID_CONTEXT)?;
        let incoming = if let Some(certificate) = certificate {
            let predecessor_index = index.checked_sub(1).ok_or(INVALID_ROLE)?;
            let port =
                PredecessorPort::read(&mut reader, predecessor_index, registers, certificate)?;
            if port.exit_pc != continuation.pc_in()
                || Some(port.registers.as_slice()) != continuation.r_in()
                || Some(&port.request.snapshot) != continuation.snapshot_in()
                || port.request.snapshot.n() > port.log_ram
            {
                return Err(INVALID_PORT.into());
            }
            Some(port)
        } else {
            None
        };
        if !reader.empty() {
            return Err(INVALID_FRAME.into());
        }
        let commitment = WhirCommitment {
            parameters: region.parameters().map_err(|_| INVALID_CONTEXT)?,
            root,
            samples: samples.map_or_else(Vec::new, |samples| samples.to_vec()),
        };
        let identity = AdviceIdentity::new(region, commitment).map_err(|_| INVALID_CONTEXT)?;
        Ok(Self {
            configuration,
            log_T: trace_exponent,
            genesis_log_ram,
            key,
            chunk_cap,
            chunk_count,
            identity,
            incoming,
            statement: Statement {
                continuation: Some(continuation),
                device: device.to_device(),
            },
            proof,
            context: wire_context,
            proof_offset,
        })
    }

    pub fn proof_offset(&self) -> usize {
        self.proof_offset
    }

    #[cfg(not(target_os = "zkvm"))]
    pub fn configuration(&self) -> Configuration {
        self.configuration
    }

    #[cfg(not(target_os = "zkvm"))]
    pub fn replace_certificate(&self, certificate: &[u8]) -> Result<Vec<u8>, u64> {
        if self.incoming.is_none() {
            return Err(INVALID_PORT);
        }
        encode_frame(self.context, self.proof, Some(certificate))
    }

    #[cfg(not(target_os = "zkvm"))]
    pub fn replace_proof(&self, proof: &[u8]) -> Result<Vec<u8>, u64> {
        encode_frame(
            self.context,
            proof,
            self.incoming.as_ref().map(|port| port.certificate),
        )
    }

    /// Frames this proof and incoming certificate under another context.
    #[cfg(not(target_os = "zkvm"))]
    pub fn replace_context(&self, context: &[u8]) -> Result<Vec<u8>, u64> {
        encode_frame(
            context,
            self.proof,
            self.incoming.as_ref().map(|port| port.certificate),
        )
    }
}

impl<'a> PredecessorPort<'a> {
    fn read(
        reader: &mut Reader<'_>,
        chunk: u32,
        register_count: usize,
        certificate: &'a [u8],
    ) -> Result<Self, u64> {
        let log_ram = read_byte(reader)?;
        let exit_pc = reader.word()?;
        let registers = read_registers(reader, register_count)?;
        let snapshot = read_snapshot(reader)?;
        let geometry = snapshot.geometry().map_err(|_| INVALID_PORT)?;
        let row_point = (0..geometry.log_rows)
            .map(|_| read_field(reader))
            .collect::<Result<Vec<_>, _>>()?;
        let mut column_point = [F128::from_raw(0); 8];
        let mut columns = Box::new([F128::from_raw(0); 256]);
        for field in column_point.iter_mut().chain(columns.iter_mut()) {
            *field = read_field(reader)?;
        }
        let seal = read_array(reader)?;
        Ok(Self {
            log_ram,
            exit_pc,
            registers,
            request: SnapshotRequest {
                chunk,
                snapshot,
                row_point,
                column_point,
                columns,
            },
            seal,
            certificate,
        })
    }
}

impl PortRef<'_> {
    pub(super) fn write(&self, out: &mut Vec<u8>) {
        out.push(self.log_ram);
        out.extend(self.exit_pc.to_le_bytes());
        write_registers(out, self.registers);
        write_snapshot(out, &self.request.snapshot);
        for field in self
            .request
            .row_point
            .iter()
            .chain(&self.request.column_point)
            .chain(self.request.columns.iter())
        {
            out.extend(field.to_raw().to_le_bytes());
        }
        out.extend(self.seal);
    }
}

fn chunk_role(index: u32, count: u32, cap: u32) -> Result<Role, u64> {
    if !(2..=cap).contains(&count) || index >= count || !chunk_index_in_horizon(index, cap) {
        return Err(INVALID_ROLE);
    }
    Ok(if index == 0 {
        Role::First
    } else if index == count - 1 {
        Role::Last
    } else {
        Role::Middle
    })
}

fn read_continuation(
    reader: &mut Reader<'_>,
    role: Role,
    c: u32,
    registers: usize,
) -> Result<Continuation, u64> {
    let pc_in = reader.word()?;
    let input = |reader: &mut Reader<'_>| -> Result<_, u64> {
        Ok((read_registers(reader, registers)?, read_snapshot(reader)?))
    };
    let output = |reader: &mut Reader<'_>| -> Result<_, u64> {
        Ok((
            reader.word()?,
            reader.word()?,
            read_registers(reader, registers)?,
            read_snapshot(reader)?,
        ))
    };
    Ok(match role {
        Role::First => {
            let (t_c, pc_out, r_out, snapshot_out) = output(reader)?;
            Continuation::First {
                pc_in,
                t_c,
                pc_out,
                r_out,
                snapshot_out,
            }
        }
        Role::Middle => {
            let (r_in, snapshot_in) = input(reader)?;
            let (t_c, pc_out, r_out, snapshot_out) = output(reader)?;
            Continuation::Middle {
                pc_in,
                c,
                t_c,
                pc_out,
                r_in,
                r_out,
                snapshot_in,
                snapshot_out,
            }
        }
        Role::Last => {
            let (r_in, snapshot_in) = input(reader)?;
            Continuation::Last {
                pc_in,
                c,
                r_in,
                snapshot_in,
            }
        }
        Role::Single => return Err(INVALID_ROLE),
    })
}

#[cfg(not(target_os = "zkvm"))]
pub fn encode_statement(statement: &Statement) -> Result<Vec<u8>, u64> {
    let continuation = statement.continuation.as_ref().ok_or(INVALID_ROLE)?;
    let mut bytes = Vec::new();
    write_continuation(&mut bytes, continuation);
    Ok(bytes)
}

#[cfg(not(target_os = "zkvm"))]
pub fn decode_statement(
    bytes: &[u8],
    genesis: &Statement,
    metadata: &ProgramMetadata,
    trace: TraceExponent,
    index: u32,
    count: u32,
    cap: u32,
) -> Result<Statement, u64> {
    let role = chunk_role(index, count, cap)?;
    let mut reader = Reader::new(bytes);
    let configuration = metadata.profile.configuration();
    let continuation = read_continuation(&mut reader, role, index, configuration.register_count())?;
    continuation
        .check_entry(metadata.entry_pc)
        .map_err(|_| INVALID_ROLE)?;
    continuation
        .check_cycles(trace)
        .map_err(|_| INVALID_CONTEXT)?;
    if !reader.empty() {
        return Err(INVALID_CONTEXT);
    }
    Ok(Statement {
        continuation: Some(continuation),
        device: genesis.device.clone(),
    })
}

#[cfg(not(target_os = "zkvm"))]
fn write_continuation(out: &mut Vec<u8>, block: &Continuation) {
    out.extend(block.pc_in().to_le_bytes());
    if let (Some(registers), Some(snapshot)) = (block.r_in(), block.snapshot_in()) {
        write_registers(out, registers);
        write_snapshot(out, snapshot);
    }
    if let (Some(rows), Some(pc), Some(registers), Some(snapshot)) = (
        block.t_c(),
        block.pc_out(),
        block.r_out(),
        block.snapshot_out(),
    ) {
        out.extend(rows.to_le_bytes());
        out.extend(pc.to_le_bytes());
        write_registers(out, registers);
        write_snapshot(out, snapshot);
    }
}

fn read_device<'a>(reader: &mut Reader<'a>) -> Result<DeviceRef<'a>, u64> {
    let memory = MemoryConfig {
        max_input_size: reader.word()?,
        max_output_size: reader.word()?,
        max_trusted_advice_size: reader.word()?,
        max_untrusted_advice_size: reader.word()?,
        stack_size: reader.word()?,
        heap_size: reader.word()?,
        program_size: Some(reader.word()?),
    };
    let layout = MemoryLayout::try_new(&memory).map_err(|_| INVALID_CONTEXT)?;
    let inputs = reader.blob()?;
    let outputs = reader.blob()?;
    let panic = match read_byte(reader)? {
        0 => false,
        1 => true,
        _ => return Err(INVALID_CONTEXT),
    };
    if inputs.len() as u64 > memory.max_input_size || outputs.len() as u64 > memory.max_output_size
    {
        return Err(INVALID_CONTEXT);
    }
    Ok(DeviceRef {
        inputs,
        outputs,
        panic,
        layout,
    })
}

fn read_snapshot(reader: &mut Reader<'_>) -> Result<SnapshotIdentity, u64> {
    let n = read_byte(reader)?;
    let root = read_array(reader)?;
    let samples = read_samples(reader)?;
    SnapshotIdentity::new(n, root, samples).map_err(|_| INVALID_PORT)
}

fn read_registers(reader: &mut Reader<'_>, count: usize) -> Result<Vec<u64>, u64> {
    (0..count).map(|_| reader.word()).collect()
}

fn read_samples(reader: &mut Reader<'_>) -> Result<Option<[F128; 2]>, u64> {
    match read_byte(reader)? {
        0 => Ok(None),
        2 => Ok(Some([read_field(reader)?, read_field(reader)?])),
        _ => Err(INVALID_CONTEXT),
    }
}

fn read_field(reader: &mut Reader<'_>) -> Result<F128, u64> {
    Ok(F128::from_raw(u128::from_le_bytes(read_array(reader)?)))
}

fn read_byte(reader: &mut Reader<'_>) -> Result<u8, u64> {
    let [byte] = read_array(reader)?;
    Ok(byte)
}

fn read_u32(reader: &mut Reader<'_>) -> Result<u32, u64> {
    Ok(u32::from_le_bytes(read_array(reader)?))
}

fn read_array<const N: usize>(reader: &mut Reader<'_>) -> Result<[u8; N], u64> {
    reader.take(N)?.try_into().map_err(|_| INVALID_FRAME)
}

fn write_registers(out: &mut Vec<u8>, registers: &[u64]) {
    for &register in registers {
        out.extend(register.to_le_bytes());
    }
}

fn write_snapshot(out: &mut Vec<u8>, snapshot: &SnapshotIdentity) {
    out.push(snapshot.n());
    out.extend(snapshot.root());
    write_samples(out, snapshot.samples().as_slice().as_flattened());
}

fn write_samples(out: &mut Vec<u8>, samples: &[F128]) {
    out.push(samples.len() as u8);
    for &field in samples {
        out.extend(field.to_raw().to_le_bytes());
    }
}

#[cfg(not(target_os = "zkvm"))]
pub struct EncodeRequest<'a> {
    pub configuration: Configuration,
    pub key: &'a [u8],
    pub genesis: &'a Statement,
    pub genesis_log_ram: u8,
    pub chunk: &'a Statement,
    pub chunk_count: u32,
    pub advice: &'a CheckedAdvisedExecution,
    pub proof: &'a [u8],
    pub incoming: Option<Incoming<'a>>,
}

#[cfg(not(target_os = "zkvm"))]
pub struct Incoming<'a> {
    pub predecessor: Predecessor<'a>,
    pub certificate: &'a [u8],
}

#[cfg(not(target_os = "zkvm"))]
pub struct Predecessor<'a> {
    pub statement: &'a Statement,
    pub log_ram: u8,
    pub receipt: &'a VerifiedChunk,
}

#[cfg(all(not(target_os = "zkvm"), any(test, feature = "host-test-utils")))]
pub struct EncodeProducedRequest<'a> {
    pub configuration: Configuration,
    pub key: &'a [u8],
    pub genesis: &'a Statement,
    pub genesis_log_ram: u8,
    pub chunk: &'a Statement,
    pub chunk_count: u32,
    pub advice: &'a CheckedAdvisedExecution,
    pub proof: &'a [u8],
    pub incoming: Option<ProducedPredecessor<'a>>,
}

/// Prover-produced predecessor data. The guest verifies the certificate.
#[cfg(all(not(target_os = "zkvm"), any(test, feature = "host-test-utils")))]
pub struct ProducedPredecessor<'a> {
    pub statement: &'a Statement,
    pub log_ram: u8,
    pub request: &'a SnapshotRequest,
    pub seal: [u8; 32],
    pub certificate: &'a [u8],
}

#[cfg(not(target_os = "zkvm"))]
struct FrameRequest<'a> {
    configuration: Configuration,
    key: &'a [u8],
    genesis: &'a Statement,
    genesis_log_ram: u8,
    chunk: &'a Statement,
    chunk_count: u32,
    advice: &'a CheckedAdvisedExecution,
    proof: &'a [u8],
    incoming: Option<FramePredecessor<'a>>,
}

#[cfg(not(target_os = "zkvm"))]
enum FramePredecessor<'a> {
    Verified(Incoming<'a>),
    #[cfg(any(test, feature = "host-test-utils"))]
    Produced(ProducedPredecessor<'a>),
}

#[cfg(not(target_os = "zkvm"))]
impl<'a> Predecessor<'a> {
    fn port(&self, index: u32) -> Result<PortRef<'a>, u64> {
        predecessor_port(
            self.statement,
            self.log_ram,
            self.receipt.request_out().ok_or(INVALID_PORT)?,
            self.receipt.seal().ok_or(INVALID_PORT)?,
            index,
        )
    }
}

#[cfg(not(target_os = "zkvm"))]
fn predecessor_port<'a>(
    statement: &'a Statement,
    log_ram: u8,
    request: &'a SnapshotRequest,
    seal: [u8; 32],
    index: u32,
) -> Result<PortRef<'a>, u64> {
    let block = statement.continuation.as_ref().ok_or(INVALID_PORT)?;
    if block.index().checked_add(1) != Some(index)
        || request.chunk != block.index()
        || Some(&request.snapshot) != block.snapshot_out()
    {
        return Err(INVALID_PORT);
    }
    request.validate().map_err(|_| INVALID_PORT)?;
    Ok(PortRef {
        log_ram,
        exit_pc: block.pc_out().ok_or(INVALID_PORT)?,
        registers: block.r_out().ok_or(INVALID_PORT)?,
        request,
        seal,
    })
}

/// Returns the authenticated context followed by the separate guest transport.
#[cfg(all(not(target_os = "zkvm"), any(test, feature = "host-test-utils")))]
pub fn encode(source: EncodeRequest<'_>) -> Result<(Vec<u8>, Vec<u8>), u64> {
    let row =
        rows::continuation_advice_benchmark(source.configuration).map_err(|_| INVALID_CONTEXT)?;
    encode_scoped(source, &row)
}

#[cfg(not(target_os = "zkvm"))]
pub fn encode_scoped(
    source: EncodeRequest<'_>,
    row: &RegistrationDescriptor,
) -> Result<(Vec<u8>, Vec<u8>), u64> {
    encode_scoped_with_limit(source, row, INPUT_LIMIT)
}

#[cfg(not(target_os = "zkvm"))]
pub fn encode_scoped_with_limit(
    source: EncodeRequest<'_>,
    row: &RegistrationDescriptor,
    limit: usize,
) -> Result<(Vec<u8>, Vec<u8>), u64> {
    let (context, request) = encode_wire(
        row,
        FrameRequest {
            configuration: source.configuration,
            key: source.key,
            genesis: source.genesis,
            genesis_log_ram: source.genesis_log_ram,
            chunk: source.chunk,
            chunk_count: source.chunk_count,
            advice: source.advice,
            proof: source.proof,
            incoming: source.incoming.map(FramePredecessor::Verified),
        },
        limit,
    )?;
    let _ = Request::parse(&request, &context)?;
    Ok((context, request))
}

/// Frames checked continuation statements and prover-produced proof inputs for the guest.
#[cfg(all(not(target_os = "zkvm"), any(test, feature = "host-test-utils")))]
pub fn encode_produced(source: EncodeProducedRequest<'_>) -> Result<(Vec<u8>, Vec<u8>), u64> {
    let row =
        rows::continuation_advice_benchmark(source.configuration).map_err(|_| INVALID_CONTEXT)?;
    encode_wire(
        &row,
        FrameRequest {
            configuration: source.configuration,
            key: source.key,
            genesis: source.genesis,
            genesis_log_ram: source.genesis_log_ram,
            chunk: source.chunk,
            chunk_count: source.chunk_count,
            advice: source.advice,
            proof: source.proof,
            incoming: source.incoming.map(FramePredecessor::Produced),
        },
        INPUT_LIMIT,
    )
}

#[cfg(not(target_os = "zkvm"))]
fn encode_wire(
    row: &RegistrationDescriptor,
    source: FrameRequest<'_>,
    limit: usize,
) -> Result<(Vec<u8>, Vec<u8>), u64> {
    let FrameRequest {
        configuration,
        key,
        genesis,
        genesis_log_ram,
        chunk,
        chunk_count,
        advice,
        proof,
        incoming,
    } = source;
    let block = chunk.continuation.as_ref().ok_or(INVALID_ROLE)?;
    let index = block.index();
    let chunk_cap = advice.n_max();
    if chunk_role(index, chunk_count, chunk_cap)? != block.role()
        || block.has_input() != incoming.is_some()
        || genesis.continuation.is_some()
        || genesis.device != chunk.device
        || !genesis.device.trusted_advice.is_empty()
        || !genesis.device.untrusted_advice.is_empty()
    {
        return Err(INVALID_CONTEXT);
    }

    let mut context = MAGIC.to_vec();
    context.extend(PROTOCOL_ID);
    if row.fields().configuration != configuration || advice.descriptor_digest() != row.digest() {
        return Err(INVALID_CONTEXT);
    }
    context.extend([
        u8::try_from(configuration.mask()).map_err(|_| INVALID_CONTEXT)?,
        genesis_log_ram,
    ]);
    context.extend(chunk_cap.to_le_bytes());
    context.extend(chunk_count.to_le_bytes());
    context.extend(index.to_le_bytes());
    write_device(&mut context, &chunk.device);
    let identity = advice.identity();
    context.extend(identity.region().byte_length().to_le_bytes());
    context.extend(identity.commitment().root);
    write_samples(&mut context, &identity.commitment().samples);
    write_blob(&mut context, key);
    write_continuation(&mut context, block);
    let certificate = match incoming {
        Some(FramePredecessor::Verified(incoming)) => {
            incoming.predecessor.port(index)?.write(&mut context);
            Some(incoming.certificate)
        }
        #[cfg(any(test, feature = "host-test-utils"))]
        Some(FramePredecessor::Produced(incoming)) => {
            let port = predecessor_port(
                incoming.statement,
                incoming.log_ram,
                incoming.request,
                incoming.seal,
                index,
            )?;
            if port.exit_pc != block.pc_in()
                || port.registers.len() != configuration.register_count()
                || Some(port.registers) != block.r_in()
                || Some(&port.request.snapshot) != block.snapshot_in()
                || port.request.snapshot.n() > port.log_ram
            {
                return Err(INVALID_PORT);
            }
            port.write(&mut context);
            Some(incoming.certificate)
        }
        None => None,
    };
    let request = encode_frame_with_limit(&context, proof, certificate, limit)?;
    Ok((context, request))
}

#[cfg(not(target_os = "zkvm"))]
fn write_device(out: &mut Vec<u8>, device: &JoltDevice) {
    let layout = &device.memory_layout;
    for value in [
        layout.max_input_size,
        layout.max_output_size,
        layout.max_trusted_advice_size,
        layout.max_untrusted_advice_size,
        layout.stack_size,
        layout.heap_size,
        layout.program_size,
    ] {
        out.extend(value.to_le_bytes());
    }
    write_blob(out, &device.inputs);
    write_blob(out, &device.outputs);
    out.push(u8::from(device.panic));
}

#[cfg(not(target_os = "zkvm"))]
fn encode_frame(context: &[u8], proof: &[u8], certificate: Option<&[u8]>) -> Result<Vec<u8>, u64> {
    encode_frame_with_limit(context, proof, certificate, INPUT_LIMIT)
}

#[cfg(not(target_os = "zkvm"))]
fn encode_frame_with_limit(
    context: &[u8],
    proof: &[u8],
    certificate: Option<&[u8]>,
    limit: usize,
) -> Result<Vec<u8>, u64> {
    let mut bytes = 0_u64.to_le_bytes().to_vec();
    let padded = context
        .len()
        .checked_next_multiple_of(8)
        .ok_or(INVALID_FRAME)?;
    let size = 25usize
        .checked_add(padded)
        .and_then(|n| n.checked_add(proof.len()))
        .and_then(|n| match certificate {
            Some(blob) => n.checked_add(8)?.checked_add(blob.len()),
            None => Some(n),
        })
        .filter(|&n| n <= limit)
        .ok_or(INVALID_FRAME)?;
    bytes
        .try_reserve_exact(size - bytes.len())
        .map_err(|_| INVALID_FRAME)?;
    write_blob(&mut bytes, context);
    bytes.resize(16 + padded, 0);
    write_blob(&mut bytes, proof);
    if let Some(certificate) = certificate {
        write_blob(&mut bytes, certificate);
    }
    bytes.push(REQUEST_END);
    if bytes.len() > limit {
        return Err(INVALID_FRAME);
    }
    let length = bytes.len() as u64;
    *bytes.first_chunk_mut().ok_or(INVALID_FRAME)? = length.to_le_bytes();
    Ok(bytes)
}

#[cfg(not(target_os = "zkvm"))]
fn write_blob(out: &mut Vec<u8>, bytes: &[u8]) {
    out.extend((bytes.len() as u64).to_le_bytes());
    out.extend(bytes);
}
