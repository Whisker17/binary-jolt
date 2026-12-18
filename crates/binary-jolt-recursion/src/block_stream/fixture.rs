use super::ChunkPublication;
#[cfg(feature = "scoped-eth")]
use super::{scoped::admit_genesis, BlockSource, ProgramRequest};
#[cfg(feature = "scoped-eth")]
use crate::guest::fixture::{CutObservation, FixtureExecution};
use crate::{
    continuation::request::{encode_scoped, EncodeRequest, Incoming, Predecessor},
    guest::ChunkRequest,
    PipelineResult,
};
#[cfg(feature = "scoped-eth")]
use binary_jolt_trace::IncrementalMemoryCallAdapter;
use binary_jolt_verifier::admission::descriptor::RegistrationDescriptor;
#[cfg(feature = "scoped-eth")]
use binary_jolt_verifier::{admission::Admission, statement::Statement};
#[cfg(feature = "scoped-eth")]
use std::num::NonZeroUsize;

#[cfg(feature = "scoped-eth")]
pub(crate) struct FixtureReplay {
    pub(crate) genesis: Statement,
    pub(crate) rows: usize,
    pub(crate) cuts: Vec<CutObservation>,
}

#[cfg(feature = "scoped-eth")]
pub(crate) fn replay_scoped_base(
    request: ProgramRequest<'_>,
    admission: &Admission,
    key: &[u8],
    mut execution: FixtureExecution,
    cut_ends: Option<&[usize]>,
) -> PipelineResult<FixtureReplay> {
    let advice = request.advice;
    let (program, genesis) = admit_genesis(request, admission, key)?;
    let source = BlockSource {
        genesis: &genesis,
        source: &program.source,
        preprocessing: &program.preprocessing,
        memory: program.memory,
        protected: &program.protected,
        advice,
    };
    let mut cuts = CutObservation::for_ends(cut_ends)?;
    let image = program.preprocessing.image();
    let bytecode = program.preprocessing.bytecode();
    let sink = IncrementalMemoryCallAdapter::new(
        bytecode,
        &image,
        genesis.device.memory_layout.clone(),
        program
            .preprocessing
            .verifier()
            .program()
            .metadata()
            .entry_pc,
        |batch| {
            execution.observe(
                bytecode,
                cut_ends.map(|ends| (ends, cuts.as_mut_slice())),
                batch,
            )
        },
    )?;
    let mut traced = source
        .tracer()
        .with_streaming_rows(NonZeroUsize::new(1 << 16).ok_or("zero source batch")?)
        .trace_into(&program.source, source.inputs(), sink)?;
    traced.device.untrusted_advice.clear();
    if traced.device != genesis.device || traced.device.panic {
        return Err("trace public I/O or terminal differs from statement".into());
    }
    let (_, stall) = traced.trace;
    execution.check_halt(bytecode, stall.next_pc)?;
    Ok(FixtureReplay {
        genesis,
        rows: execution.rows,
        cuts,
    })
}

impl ChunkPublication<'_> {
    pub(crate) fn encode_in_scope(
        &self,
        index: usize,
        count: u32,
        row: &RegistrationDescriptor,
    ) -> PipelineResult<ChunkRequest> {
        let proof = self.proof(index)?;
        let statement = self.statement(index)?;
        let certificate = self.certificate(index)?;
        let first = self.chunks.first().ok_or("missing first chunk")?;
        let incoming = match index.checked_sub(1).zip(certificate) {
            Some((previous, certificate)) => {
                let prior = self.chunks.get(previous).ok_or("missing prior chunk")?;
                Some(Incoming {
                    predecessor: Predecessor {
                        statement: self.statement(previous)?,
                        log_ram: prior.log_K_ram,
                        receipt: self.receipt(previous)?,
                    },
                    certificate,
                })
            }
            None => None,
        };
        let (context, request) = encode_scoped(
            EncodeRequest {
                configuration: self.configuration,
                key: self.key,
                genesis: self.genesis,
                genesis_log_ram: first.log_K_ram,
                chunk: statement,
                chunk_count: count,
                advice: self.advice,
                proof,
                incoming,
            },
            row,
        )
        .map_err(|code| format!("could not encode chunk {index} ({code})"))?;
        Ok(ChunkRequest { context, request })
    }
}
