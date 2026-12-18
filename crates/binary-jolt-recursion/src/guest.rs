//! Build the recursion node image for a selected arity.

use std::{fs, path::Path};

use binary_jolt_arith::family::capacity::RecordEntries;
use binary_jolt_verifier::verifier::VerifiedChunk;

use crate::{
    continuation::{chunk_directory, Request},
    ChunkCut, PipelineResult,
};

mod builder;
pub use builder::{CensusGuestBuilder, GuestBuilder, PrebuiltGuest};
mod frame;
pub(crate) use frame::ScopedFrameInput;

pub struct GuestImage {
    pub elf: Vec<u8>,
    pub traps: String,
}

/// Per-chunk metadata, verification receipt, and incoming seam certificate.
/// Canonical proof and statement bytes live once in the stream's `ChunkProof` list.
pub(crate) struct AcceptedChunk {
    pub(crate) records: RecordEntries,
    pub(crate) log_T: u8,
    pub(crate) cut: ChunkCut,
    pub(crate) prove_seconds: f64,
    pub(crate) verify_seconds: f64,
    pub log_K_ram: u8,
    pub receipt: Option<Box<VerifiedChunk>>,
    pub certificate: Option<Vec<u8>>,
}

impl AcceptedChunk {
    pub(crate) fn receipt(&self) -> PipelineResult<&VerifiedChunk> {
        self.receipt
            .as_deref()
            .ok_or_else(|| "chunk receipt already released".into())
    }
}

pub struct ChunkRequest {
    pub(crate) context: Vec<u8>,
    pub(crate) request: Vec<u8>,
}

impl ChunkRequest {
    pub fn read_export(directory: &Path, index: usize) -> PipelineResult<Self> {
        let chunk = directory.join(chunk_directory(index));
        Ok(Self {
            context: fs::read(chunk.join("context.bin"))?,
            request: fs::read(chunk.join("accepted.bin"))?,
        })
    }

    pub fn parse(&self) -> Result<Request<'_>, u64> {
        Request::parse(&self.request, &self.context)
    }

    pub fn context(&self) -> &[u8] {
        &self.context
    }
    pub fn request(&self) -> &[u8] {
        &self.request
    }
}

pub(crate) mod fixture {
    use std::{
        collections::BTreeMap,
        error::Error,
        fmt::{Display, Formatter, Result as FmtResult},
        fs,
        path::{Component, Path, PathBuf},
    };

    #[cfg(feature = "scoped-eth")]
    use binary_jolt_arith::{
        bytecode::BytecodeRow,
        family::{capacity::RecordType, pointer::packed::RecordRects, segments::Rect},
        integer::MOpcode,
        keccak::KeccakPartition,
        layout::Chunk,
        straddle::StraddleCycle,
        FamilyKind, Mode,
    };
    use binary_jolt_arith::{Bytecode, Configuration};
    #[cfg(feature = "scoped-eth")]
    use binary_jolt_isa::{BigintFlavour, KeccakCall, PortCall};
    #[cfg(feature = "scoped-eth")]
    use binary_jolt_prover::prover::advice_identity;
    #[cfg(feature = "scoped-eth")]
    use binary_jolt_trace::{FactEmissionError, MemoryCallBatch};
    #[cfg(feature = "scoped-eth")]
    use binary_jolt_verifier::admission::DescriptorPolicy;
    #[cfg(feature = "scoped-eth")]
    use binary_jolt_verifier::advice::AdviceIdentity;
    use binary_jolt_verifier::public::bytecode::HaltSuccessor;
    #[cfg(feature = "scoped-eth")]
    use binary_jolt_verifier::{
        admission::{
            descriptor::{DomainError, RegistrationDescriptor},
            Admission,
        },
        advice::AdvicePolicy,
        bitz::bigint::pointer::BigintPointer,
        error::{BinaryJoltVerifierError, ProofDecodeError},
        join::{compose, ChunkBytes, ExecutionStatement, FlatBytes, JoinError, NoObserver},
        preprocessing::VerifierPreprocessing,
        proof::advised_single_header,
        statement::Statement,
        verifier::{observe_openings, ObservedProof},
        whir::WhirBits,
    };
    #[cfg(feature = "scoped-eth")]
    use common::jolt_device::JoltDevice;
    use common::jolt_device::MemoryConfig;
    #[cfg(feature = "scoped-eth")]
    use jolt_program::execution::TraceError;
    use serde::{de::DeserializeOwned, Deserialize, Serialize};
    #[cfg(feature = "scoped-eth")]
    use serde_json::{json, Value};
    #[cfg(feature = "scoped-eth")]
    use sha2::{Digest, Sha256};
    #[cfg(feature = "scoped-eth")]
    use std::{
        cell::RefCell,
        fs::File,
        io::{Error as IoError, Read},
        ops::Range,
    };

    use crate::{
        block_stream::{advised_block_memory, RamPlan, CHUNK_CAP},
        scoped_eth::{sha256, FixturePartition, PinError},
        PipelineResult, ProgramRequest,
    };

    #[cfg(feature = "scoped-eth")]
    use crate::{
        continuation::Request,
        scoped_eth::{chunk_path, node_path, wire_error, Role, RootPin},
    };
    #[cfg(feature = "scoped-eth")]
    #[derive(Deserialize, Serialize)]
    #[serde(deny_unknown_fields)]
    pub(crate) struct SingleStatement {
        pub(crate) device: JoltDevice,
        pub(crate) n_max: u32,
        pub(crate) halt_pc: u64,
    }

    #[cfg(feature = "scoped-eth")]
    impl SingleStatement {
        fn execution(&self) -> ExecutionStatement {
            ExecutionStatement {
                statement: Statement {
                    device: self.device.clone(),
                    continuation: None,
                },
                n_max: self.n_max,
            }
        }
    }

    #[cfg(feature = "scoped-eth")]
    pub(crate) fn check_identity(
        frame: &AdviceIdentity,
        actual: &AdviceIdentity,
    ) -> PipelineResult<()> {
        if frame != actual {
            return Err(PinError::Advice.into());
        }
        Ok(())
    }

    #[cfg(feature = "scoped-eth")]
    pub(crate) fn single_result(
        base: &VerifierPreprocessing<WhirBits>,
        node_row: &RegistrationDescriptor,
        pin: &RootPin,
        statement: &SingleStatement,
        statement_bytes: &[u8],
        proof: &[u8],
        advice: &[u8],
    ) -> PipelineResult<Value> {
        let execution = statement.execution();
        let chunks = [ChunkBytes {
            statement: &execution.statement,
            proof,
        }];
        compose(
            FlatBytes {
                preprocessing: base,
                execution: &execution,
                chunks: &chunks,
                certificates: &[],
                policy: AdvicePolicy::Require,
                expected_advice: None,
                expected_halt_pc: Some(statement.halt_pc),
            },
            NoObserver,
        )?;
        let proof_digest = sha256(proof);
        let node_scope = Admission::admit(DescriptorPolicy::release(), &node_row.encode())?;
        let base_key = base.key().ok_or(PinError::Key(Role::Base))?.clone();
        let wrong = VerifierPreprocessing::committed(base_key, (), &node_scope);
        let error = compose(
            FlatBytes {
                preprocessing: &wrong,
                execution: &execution,
                chunks: &chunks,
                certificates: &[],
                policy: AdvicePolicy::Require,
                expected_advice: None,
                expected_halt_pc: Some(statement.halt_pc),
            },
            NoObserver,
        );
        if !matches!(
            error,
            Err(JoinError::Chunk { chunk: 0, source })
                if matches!(*source, BinaryJoltVerifierError::ProofDecode(
                    ProofDecodeError::Descriptor(DomainError::NotAdmitted)))
        ) {
            return Err(PinError::Descriptor(Role::Node).into());
        }
        let (identity, _, _, final_pc) = advised_single_header(proof, base, &execution.statement)?;
        check_identity(
            &identity,
            &advice_identity(&statement.device.memory_layout, advice)?,
        )?;
        Ok(json!({
            "case_id": "flat-advised-single", "exit": 0, "proof_sha256": proof_digest,
            "statement_sha256": sha256(statement_bytes), "advice_sha256": sha256(advice),
            "expected_output": statement.device.outputs, "halt_pc": final_pc,
            "advice_commitment": hex::encode(identity.commitment().root),
            "scoped_digest": base.descriptor_digest().map(|digest| hex::encode(digest.0)), "key_digest": pin.base_key_digest,
            "proof_kind": "Advised", "role": "Single", "advice_policy": "Require",
            "interval": [0, 1], "seam_count": 0,
            "wrong_scope": {
                "case_id": "flat-advised-single-wrong-scope", "proof_sha256": proof_digest,
                "attempted_scoped_digest": hex::encode(node_row.digest().0),
                "status": "refused", "typed_error": "ProofDecode::Descriptor(NotAdmitted)"
            }
        }))
    }

    #[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
    #[serde(deny_unknown_fields)]
    pub(crate) struct RunPlan<P = FixturePartition> {
        parent: String,
        candidate: String,
        commit: String,
        tree: String,
        rustc: String,
        features: Vec<String>,
        memory: [u64; 6],
        pub(crate) trace_exponent: u8,
        pub(crate) trace_limit: usize,
        pub(crate) ram_exponent: Option<u8>,
        #[serde(flatten)]
        pub(crate) partition: P,
        pub(crate) expected_output: Vec<u8>,
        pub(crate) halt_pc: u64,
    }

    impl<P> RunPlan<P> {
        pub(crate) fn partitioned_request<'a>(
            &'a self,
            elf: &[u8],
            advice: &'a [u8],
            configuration: Configuration,
        ) -> ProgramRequest<'a> {
            ProgramRequest {
                ram: self
                    .ram_exponent
                    .map_or(RamPlan::Automatic, RamPlan::Pinned),
                ..self.request(elf, advice, self.expected_output.clone(), configuration)
            }
        }

        pub(crate) fn request<'a>(
            &'a self,
            elf: &[u8],
            advice: &'a [u8],
            expected_output: Vec<u8>,
            configuration: Configuration,
        ) -> ProgramRequest<'a> {
            ProgramRequest {
                program: elf.to_vec(),
                public_input: Vec::new(),
                chunk_cap: CHUNK_CAP,
                advice,
                expected_output,
                memory: advised_block_memory(self.memory()),
                configuration,
                log_T: self.trace_exponent,
                ram: RamPlan::Automatic,
                replay_cuts: None,
            }
        }

        pub(crate) fn memory(&self) -> MemoryConfig {
            let [input, output, trusted, advice, stack, heap] = self.memory;
            MemoryConfig {
                max_input_size: input,
                max_output_size: output,
                max_trusted_advice_size: trusted,
                max_untrusted_advice_size: advice,
                stack_size: stack,
                heap_size: heap,
                program_size: None,
            }
        }

        pub(crate) fn check_partition(&self, count: u32) -> Result<(), PinError> {
            if !(2..=CHUNK_CAP).contains(&count) || self.trace_limit == 0 {
                return Err(PinError::Partition);
            }
            Ok(())
        }
    }

    #[derive(Debug)]
    pub(crate) struct FixtureTraceLimit(pub(crate) usize);

    impl Display for FixtureTraceLimit {
        fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
            write!(
                f,
                "scoped base execution exceeds the {}-row fixture limit",
                self.0
            )
        }
    }

    impl Error for FixtureTraceLimit {}

    pub(crate) struct FixtureExecution {
        limit: usize,
        halt_pc: u64,
        pub(crate) rows: usize,
    }

    impl FixtureExecution {
        pub(crate) fn new(limit: usize, halt_pc: u64) -> Self {
            Self {
                limit,
                halt_pc,
                rows: 0,
            }
        }

        pub(crate) fn count_rows(&mut self, rows: usize) -> Result<(), FixtureTraceLimit> {
            self.rows = self
                .rows
                .checked_add(rows)
                .filter(|&rows| rows <= self.limit)
                .ok_or(FixtureTraceLimit(self.limit))?;
            Ok(())
        }

        #[cfg(feature = "scoped-eth")]
        pub(crate) fn observe(
            &mut self,
            bytecode: &Bytecode,
            cuts: Option<(&[usize], &mut [CutObservation])>,
            batch: MemoryCallBatch<'_>,
        ) -> Result<(), FactEmissionError<IoError>> {
            let start = self.rows;
            self.count_rows(batch.facts.len())
                .map_err(IoError::other)
                .and_then(|()| match cuts {
                    Some((ends, cuts)) => observe_fixture_batch(bytecode, cuts, ends, start, batch)
                        .map_err(IoError::other),
                    None => Ok(()),
                })
                .map_err(FactEmissionError::Destination)
        }

        pub(crate) fn check_halt(
            &self,
            bytecode: &Bytecode,
            terminal_pc: u64,
        ) -> Result<(), PinError> {
            if terminal_pc != self.halt_pc || !HaltSuccessor::ends_at(bytecode, terminal_pc, false)
            {
                return Err(PinError::Terminal);
            }
            Ok(())
        }
    }

    #[cfg(feature = "scoped-eth")]
    #[derive(Default)]
    pub(crate) struct CutObservation {
        pub(crate) counts: ObservedCounts,
        pub(crate) straddles: Vec<StraddleCycle>,
    }

    #[cfg(feature = "scoped-eth")]
    impl CutObservation {
        pub(crate) fn for_ends(ends: Option<&[usize]>) -> Result<Vec<Self>, PinError> {
            let mut cuts = Vec::new();
            if let Some(ends) = ends {
                cuts.resize_with(
                    ends.len().checked_add(1).ok_or(PinError::Partition)?,
                    Self::default,
                );
            }
            Ok(cuts)
        }
    }

    #[cfg(feature = "scoped-eth")]
    #[derive(Default, Serialize)]
    pub(crate) struct ObservedCounts {
        pub(crate) gf: u64,
        pub(crate) carryless: u64,
        pub(crate) keccak: u64,
        pub(crate) sha3: u64,
        pub(crate) partitions: [u64; 2],
        pub(crate) m: [u64; MOpcode::ALL.len()],
        pub(crate) bigint: [u64; BigintFlavour::COUNT],
        pub(crate) straddle_load: u64,
        pub(crate) straddle_store: u64,
    }

    #[cfg(feature = "scoped-eth")]
    impl ObservedCounts {
        pub(crate) fn record_instruction(&mut self, row: &BytecodeRow) -> Result<(), PinError> {
            Self::increment(match row.mode {
                Some(Mode::Mul(opcode)) => self.m.get_mut(opcode as usize),
                Some(Mode::Gf(_)) if row.pc.is_multiple_of(4) => Some(&mut self.gf),
                Some(Mode::Cl(_)) => Some(&mut self.carryless),
                _ => return Ok(()),
            })
        }

        pub(crate) fn record_node_row(
            counts: &RefCell<Self>,
            row: &BytecodeRow,
            configuration: Configuration,
            straddles: bool,
        ) -> Result<(), TraceError> {
            let overflow = |_| TraceError::Backend("scoped Node row count overflow");
            if matches!(row.mode, Some(Mode::Gf(_) | Mode::Cl(_))) {
                counts
                    .borrow_mut()
                    .record_instruction(row)
                    .map_err(overflow)?;
            }
            if straddles {
                let kind = row
                    .variant
                    .and_then(|variant| variant.line_for(configuration).access)
                    .and_then(|access| access.kind)
                    .ok_or(TraceError::Backend(
                        "scoped Node straddle lacks an access kind",
                    ))?;
                counts
                    .borrow_mut()
                    .record_straddle(kind.is_store())
                    .map_err(overflow)?;
            }
            Ok(())
        }

        pub(crate) fn record_port(&mut self, call: PortCall) -> Result<(), PinError> {
            if let PortCall::Keccak(keccak) = call {
                Self::increment(self.partitions.get_mut(KeccakPartition::of(keccak).index()))?;
            }
            Self::increment(match call {
                PortCall::Keccak(KeccakCall::Sha3_256_64) => Some(&mut self.sha3),
                PortCall::Keccak(_) => Some(&mut self.keccak),
                PortCall::Bigint(flavour) => self.bigint.get_mut(usize::from(flavour.index())),
            })
        }

        pub(crate) fn record_straddle(&mut self, store: bool) -> Result<(), PinError> {
            Self::increment(Some(if store {
                &mut self.straddle_store
            } else {
                &mut self.straddle_load
            }))
        }

        fn increment(counter: Option<&mut u64>) -> Result<(), PinError> {
            let counter = counter.ok_or(PinError::Results)?;
            *counter = counter.checked_add(1).ok_or(PinError::Results)?;
            Ok(())
        }
    }

    #[cfg(feature = "scoped-eth")]
    fn observe_fixture_batch(
        bytecode: &Bytecode,
        cuts: &mut [CutObservation],
        ends: &[usize],
        start: usize,
        batch: MemoryCallBatch<'_>,
    ) -> Result<(), PinError> {
        let cut_index = |cycle| ends.partition_point(|&end| end <= cycle);
        for (offset, fact) in batch.facts.iter().enumerate() {
            let row = bytecode
                .rows()
                .get(fact.bytecode_index as usize)
                .ok_or(PinError::Results)?;
            if row.mode.is_none() {
                continue;
            }
            let cycle = start.checked_add(offset).ok_or(PinError::Partition)?;
            let counts = &mut cuts
                .get_mut(cut_index(cycle))
                .ok_or(PinError::Partition)?
                .counts;
            counts.record_instruction(row)?;
        }
        for port in batch.ports {
            cuts.get_mut(cut_index(port.cycle))
                .ok_or(PinError::Partition)?
                .counts
                .record_port(port.call)?;
        }
        for straddle in batch.straddles {
            let cut = cuts
                .get_mut(cut_index(straddle.cycle))
                .ok_or(PinError::Partition)?;
            cut.counts.record_straddle(straddle.pair.kind.is_store())?;
            cut.straddles.push(straddle.clone());
        }
        Ok(())
    }

    #[cfg(feature = "scoped-eth")]
    pub(crate) fn inspect_verification<T>(
        inspect: bool,
        verify: impl FnOnce() -> PipelineResult<T>,
    ) -> PipelineResult<(T, Vec<ObservedProof>)> {
        if inspect {
            observe_openings(verify)
        } else {
            Ok((verify()?, Vec::new()))
        }
    }

    #[cfg(feature = "scoped-eth")]
    pub(crate) fn inspect_proof(
        identity: Value,
        executed_rows: usize,
        observed: CutObservation,
        admitted: ObservedProof,
    ) -> PipelineResult<Value> {
        let families = &admitted.families;
        let layout = families.layout();
        let integer = families.integer_placement().ok_or(PinError::Results)?;
        let bigint = families.bigint_placement().ok_or(PinError::Results)?;
        let rect = |rect: &Rect| {
            [
                rect.column as u64,
                rect.row,
                u64::from(rect.log_columns),
                u64::from(rect.log_rows),
            ]
        };
        let counts = observed.counts;
        let keccak = families.keccak_ports();
        let records = families.records()?;
        let capacity = |ty| {
            records
                .get(ty)
                .map_or(0, |entry| u64::from(entry.capacity()))
        };
        let live = |ty| {
            records
                .get(ty)
                .and_then(|entry| entry.count())
                .map_or(0, u64::from)
        };
        let partitions =
            KeccakPartition::ALL.map(|partition| capacity(RecordType::Keccak(partition)));
        let load_capacity = records.family_capacity(FamilyKind::StraddleLoad);
        let store_capacity = records.family_capacity(FamilyKind::StraddleStore);
        let padded_rows = 1_u64
            .checked_shl(u32::try_from(families.log_T())?)
            .ok_or(PinError::Results)?;
        if executed_rows as u64 > padded_rows
            || counts.m != MOpcode::ALL.map(|opcode| live(RecordType::M(opcode)))
            || counts.bigint.iter().enumerate().any(|(index, &count)| {
                BigintFlavour::from_index(index as u8)
                    .is_none_or(|flavour| count != live(RecordType::Bigint(flavour)))
            })
            || counts.gf > records.family_capacity(FamilyKind::GfMultiply)
            || counts.carryless > records.family_capacity(FamilyKind::CarrylessMultiply)
            || counts
                .partitions
                .into_iter()
                .zip(partitions)
                .any(|(count, limit)| count > limit)
            || counts.straddle_load > load_capacity
            || counts.straddle_store > store_capacity
        {
            return Err(PinError::Results.into());
        }
        let spans = |table: RecordRects| {
            table.spans().iter().map(|span| json!({
                "first_rank": span.first, "log_ranks": span.log_records,
                "cell_offset": span.offset, "log_cells": span.log_width, "rectangle": rect(&span.rect),
            })).collect::<Vec<_>>()
        };
        let integer_placement = integer.record_rects().map(|(advice, pointer)| {
            json!({
                "allocated_ranks": integer.advice().map(|layout| layout.ranks()),
                "tiles": integer.tiles().iter().map(|tile| json!({
                    "opcode": format!("{:?}", tile.class_id), "local_start": tile.local_start,
                    "global_start": tile.global_start, "log_size": tile.log_size,
                })).collect::<Vec<_>>(),
                "pointer_widths": integer.pointer().map(|pointer| pointer.widths()),
                "pointer_spans": spans(pointer), "advice_spans": spans(advice),
                "upper_advice_rectangle": integer.upper_rect().as_ref().map(rect),
                "advice_layout": integer.advice().map(|layout| json!({
                    "shared_log_stride": layout.shared_log_stride(), "word_log_stride": layout.word_log_stride(),
                    "upper_cells": layout.upper_cells().map(|cells| format!("{cells:?}")),
                    "upper_log_stride": layout.upper_log_stride(), "upper_log_records": layout.upper_log_records(),
                    "upper_tiles": layout.upper_tiles().iter().map(|tile| (tile.global_start, tile.upper_start, tile.log_size)).collect::<Vec<_>>(),
                })),
            })
        });
        let pointer_blocks = |pointer: &BigintPointer| {
            pointer
                .blocks()
                .iter()
                .map(|block| (block.columns(), rect(&block.rect())))
                .collect::<Vec<_>>()
        };
        let bigint_placement = bigint.classes().iter().map(|class| json!({
            "ordinal": class.ordinal(), "live": class.live(),
            "segments": class.rects().iter().map(|(id, place)| (*id, rect(place))).collect::<Vec<_>>(),
            "pointer_widths": class.pointer().map(|pointer| pointer.pointer().widths()),
            "pointer_blocks": class.pointer().map(pointer_blocks),
            "ports": class.ports().map(|ports| json!({
                "bases": ports.bases().iter().map(|base| json!({
                    "pointer_widths": base.pointer().widths(), "pointer_blocks": pointer_blocks(base),
                })).collect::<Vec<_>>(),
                "delta_rectangle": rect(&ports.delta()), "writer_port": ports.writer(),
                "words": ports.words(), "lane_bits": ports.lane_bits(), "log_capacity": ports.capacity_log(),
            })),
        })).collect::<Vec<_>>();
        let keccak_placement = keccak.iter().map(|family| json!({
            "partition": family.shape.partition().index(),
            "rectangles": family.rects.iter().map(rect).collect::<Vec<_>>(),
            "cycle_widths": family.shape.cycle_pointer().widths(), "base_widths": family.shape.base_widths(),
        })).collect::<Vec<_>>();
        let binary = families
            .binary()
            .iter()
            .map(|family| {
                let entry = records
                    .iter()
                    .find(|entry| entry.ty().family().code() == family.kind)
                    .ok_or(PinError::Results)?;
                Ok(json!({"kind": family.kind, "log_records": family.n,
                    "padded_count": entry.capacity(),
                    "rectangles": family.rects.iter().map(rect).collect::<Vec<_>>(),
                }))
            })
            .collect::<PipelineResult<Vec<_>>>()?;
        let binary_digits = families
            .binary_pointer()
            .map(|pointer| {
                pointer
                    .chunks()
                    .iter()
                    .map(|digit| {
                        (
                            digit.bits.start,
                            digit.bits.end,
                            digit.columns.start,
                            digit.columns.end,
                        )
                    })
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        let straddle_rows = observed.straddles.iter().map(|straddle| json!({
            "row": straddle.cycle, "kind": format!("{:?}", straddle.pair.kind), "offset": straddle.pair.offset,
        })).collect::<Vec<_>>();
        let opening_points = admitted.openings.iter().map(|opening| json!({
            "table": opening.table,
            "row": opening.row.iter().map(|value| format!("{:032x}", value.to_raw())).collect::<Vec<_>>(),
            "column": opening.column.iter().map(|value| format!("{:032x}", value.to_raw())).collect::<Vec<_>>(),
        })).collect::<Vec<_>>();
        let digits = |chunks: &[Chunk]| {
            chunks
                .iter()
                .map(|digit| (digit.start(), digit.bits()))
                .collect::<Vec<_>>()
        };
        let mut report = json!({
            "natural_rows": executed_rows, "executed_rows": executed_rows, "padded_rows": padded_rows,
            "straddle_rows": straddle_rows, "observed_counts": counts, "keccak_padded_count": partitions.iter().sum::<u64>(),
            "straddle_padded_counts": [load_capacity, store_capacity],
            "records": records.iter().map(|entry| json!({
                "id": entry.ty().id(), "capacity": entry.capacity(), "count": entry.count(),
            })).collect::<Vec<_>>(),
            "m_counts": counts.m, "bigint_counts": counts.bigint, "log_ram": layout.log_K_ram(),
            "log_trace": families.log_T(), "final_pc": admitted.final_pc,
            "committed_sheet_exponent": families.placement().log_committed_sheets(),
            "rectangles_column_row_log_columns_log_rows": families.placement().rects().iter().map(rect).collect::<Vec<_>>(),
            "ram_read_digits": digits(layout.ram_ra()), "bytecode_read_digits": digits(layout.bytecode_ra()),
            "binary_families": binary, "binary_pointer_widths": binary_digits,
            "m_placement": integer_placement, "bigint_placement": bigint_placement,
            "keccak_placement": keccak_placement, "opening_points": opening_points,
        });
        let object = report.as_object_mut().ok_or(PinError::Results)?;
        object.extend(identity.as_object().ok_or(PinError::Results)?.clone());
        Ok(report)
    }

    #[cfg(feature = "scoped-eth")]
    pub(crate) struct ChunkFrames {
        frames: Vec<(Vec<u8>, Vec<u8>)>,
    }

    #[cfg(feature = "scoped-eth")]
    impl ChunkFrames {
        pub(crate) fn wires(
            &self,
            range: Range<usize>,
        ) -> Result<impl Iterator<Item = &[u8]>, PinError> {
            let frames = self.frames.get(range).ok_or(PinError::Partition)?;
            Ok(frames.iter().map(|(wire, _)| wire.as_slice()))
        }

        pub(crate) fn release(&mut self, range: Range<usize>) {
            if let Some(frames) = self.frames.get_mut(range) {
                for (wire, context) in frames {
                    *wire = Vec::new();
                    *context = Vec::new();
                }
            }
        }

        pub(crate) fn parse(&self) -> PipelineResult<Vec<Request<'_>>> {
            self.frames
                .iter()
                .map(|(wire, context)| {
                    Request::parse(wire, context).map_err(|code| wire_error(code).into())
                })
                .collect()
        }
    }

    pub(crate) struct BundleFiles {
        pub(crate) root: PathBuf,
        pub(crate) hashes: BTreeMap<String, String>,
    }

    impl BundleFiles {
        #[cfg(feature = "scoped-eth")]
        pub(crate) fn requests(&self, count: u32) -> PipelineResult<ChunkFrames> {
            let frames = (0..count)
                .map(|index| {
                    Ok((
                        self.read(&chunk_path(index, "request.bin"))?,
                        self.read(&chunk_path(index, "context.bin"))?,
                    ))
                })
                .collect::<PipelineResult<_>>()?;
            Ok(ChunkFrames { frames })
        }

        pub(crate) fn put(&mut self, path: &str, bytes: &[u8]) -> PipelineResult<()> {
            let file = self.root.join(path);
            fs::create_dir_all(file.parent().ok_or(PinError::Inventory)?)?;
            fs::write(&file, bytes)?;
            let _ = self.hashes.insert(path.to_owned(), sha256(bytes));
            Ok(())
        }

        pub(crate) fn put_json(
            &mut self,
            path: &str,
            value: &impl Serialize,
        ) -> PipelineResult<()> {
            self.put(path, &serde_json::to_vec_pretty(value)?)
        }

        pub(crate) fn read(&self, path: &str) -> PipelineResult<Vec<u8>> {
            let expected = self.hashes.get(path).ok_or(PinError::Inventory)?;
            let file = checked_path(&self.root, path)?;
            checked_read(&file, expected)
        }

        pub(crate) fn read_json<T: DeserializeOwned>(&self, path: &str) -> PipelineResult<T> {
            Ok(serde_json::from_slice(&self.read(path)?)?)
        }
    }

    pub(crate) fn checked_path(root: &Path, path: &str) -> PipelineResult<PathBuf> {
        let relative = Path::new(path);
        if path.is_empty()
            || !relative
                .components()
                .all(|part| matches!(part, Component::Normal(_)))
        {
            return Err(PinError::Inventory.into());
        }
        let file = root.join(relative).canonicalize()?;
        if !file.starts_with(root) || !file.is_file() {
            return Err(PinError::Inventory.into());
        }
        Ok(file)
    }
    pub(crate) fn checked_read(path: &Path, expected: &str) -> PipelineResult<Vec<u8>> {
        let bytes = fs::read(path)?;
        if sha256(&bytes) != expected {
            return Err(PinError::Inventory.into());
        }
        Ok(bytes)
    }

    impl BundleFiles {
        #[cfg(feature = "scoped-eth")]
        pub(crate) fn check_inventory(
            &self,
            count: u32,
            nodes: usize,
            single: bool,
        ) -> PipelineResult<()> {
            let mut paths: Vec<_> = [
                "index.json",
                "base/image.elf",
                "base/descriptor.bin",
                "base/key.bin",
                "base/advice.bin",
                "node/image.elf",
                "node/descriptor.bin",
                "node/key.bin",
                "node/traps.txt",
                "node/context.bin",
            ]
            .into_iter()
            .filter(|path| nodes != 0 || !path.starts_with("node/"))
            .map(str::to_owned)
            .collect();
            if single {
                paths.extend(
                    ["statement.json", "proof.bin", "advice.bin"]
                        .map(|name| format!("flat-advised-single/{name}")),
                );
            }
            for index in 0..count {
                for name in ["context.bin", "request.bin", "proof.bin"] {
                    paths.push(chunk_path(index, name));
                }
                if index > 0 {
                    paths.push(chunk_path(index, "predecessor.bin"));
                }
            }
            for index in 0..nodes {
                for name in [
                    "frame.bin",
                    "receipt.bin",
                    "public.bin",
                    "advice.bin",
                    "geometry.json",
                ] {
                    paths.push(node_path(index, name));
                }
            }
            if paths.len() != self.hashes.len() {
                return Err(PinError::Inventory.into());
            }
            for path in paths {
                let expected = self.hashes.get(&path).ok_or(PinError::Inventory)?;
                let mut file = File::open(checked_path(&self.root, &path)?)?;
                let mut hasher = Sha256::new();
                let mut buffer = [0_u8; 16 << 10];
                loop {
                    let len = file.read(&mut buffer)?;
                    if len == 0 {
                        break;
                    }
                    hasher.update(buffer.get(..len).ok_or(PinError::Inventory)?);
                }
                if hex::encode(hasher.finalize()) != *expected {
                    return Err(PinError::Inventory.into());
                }
            }
            Ok(())
        }
    }
}
