//! Saved execution facts for replay benchmarks. This is a local fixture
//! encoding, independent of the proof format.

use std::io::{Error as IoError, ErrorKind, Read, Result as IoResult, Write};

use binary_jolt_arith::{records::ExecutionRecords, CycleFacts};
use binary_jolt_kernels::source::{layout::TraceLayout, trace::TraceView};

use super::{
    budget::ChunkCensus, ChunkAssembler, ChunkEnd, ChunkWitness, ChunkingError, CutChunk,
    PlannedChunk, SealSnapshot,
};
use crate::{
    commitment::BitsCommitmentProver,
    family::FamilyCallCounts,
    plane::{BinaryJoltWitness, DigitWord, WitnessTrace},
};

const FACT_WORDS: usize = 11;
const BATCH: usize = 4096;
const MAX_ROWS: usize = 1 << 26;
const FIRST_MAGIC: &[u8; 8] = b"BJCUT26\0";
const FIRST_TERMINAL_MAGIC: &[u8; 8] = b"BJCEND26";

impl<S: BitsCommitmentProver> ChunkAssembler<'_, S> {
    pub fn build_planned(&mut self, plan: PlannedChunk) -> Result<ChunkWitness, ChunkingError> {
        let chunk = self.assemble_planned(plan, || {})?.0;
        let snapshot_out = chunk
            .snapshot_out
            .map(|snapshot| match snapshot {
                SealSnapshot::Host(snapshot) => Ok(*snapshot),
                SealSnapshot::Resident(resident) => {
                    resident.cancel();
                    Err(ChunkingError::UnsupportedExecution)
                }
            })
            .transpose()
            .inspect_err(|_| self.failed = true)?;
        Ok(ChunkWitness {
            statement: chunk.statement,
            witness: chunk.witness,
            snapshot_out,
            admission: chunk.admission,
        })
    }
}

impl BinaryJoltWitness {
    pub fn execution_records_for_test(&self) -> Option<&ExecutionRecords> {
        self.precompile_records.as_deref()
    }

    pub fn assert_matches_serial(&self, serial: &Self) {
        fn same_columns<D: DigitWord>(actual: &TraceView<D>, expected: &TraceView<D>) -> bool {
            actual.digit_buffer() == expected.digit_buffer()
                && (0..TraceLayout::TRACE_WORDS)
                    .all(|word| actual.word_buffer(word) == expected.word_buffer(word))
        }

        let same_columns = match (&self.trace, &serial.trace) {
            (WitnessTrace::Narrow(actual), WitnessTrace::Narrow(expected)) => {
                same_columns(&actual.trace, &expected.trace)
            }
            (WitnessTrace::Wide(actual), WitnessTrace::Wide(expected)) => {
                same_columns(&actual.trace, &expected.trace)
            }
            _ => false,
        };
        assert_eq!(self.layout(), serial.layout());
        assert!(
            same_columns,
            "committed trace word or digit column mismatch"
        );
        assert_eq!(self.bits(), serial.bits());
        assert_eq!(self.variant_cycles(), serial.variant_cycles());
        assert_eq!(self.integer_records(), serial.integer_records());
        assert_eq!(self.precompile_records, serial.precompile_records);
        assert_eq!(self.port_calls, serial.port_calls);
        assert!(self.ram_ports.records().eq(serial.ram_ports.records()));
        assert_eq!(self.initial_registers(), serial.initial_registers());
        assert_eq!(self.final_registers(), serial.final_registers());
        assert_eq!(self.initial_ram(), serial.initial_ram());
        assert_eq!(self.final_ram(), serial.final_ram());
        assert_eq!(self.final_pc(), serial.final_pc());
    }
}

fn invalid() -> IoError {
    IoError::new(ErrorKind::InvalidData, "invalid T26 witness fixture")
}

fn write_words(writer: &mut impl Write, words: &[u64]) -> IoResult<()> {
    for &word in words {
        writer.write_all(&word.to_le_bytes())?;
    }
    Ok(())
}

fn read_words<const N: usize>(reader: &mut impl Read) -> IoResult<[u64; N]> {
    let mut result = [0; N];
    for word in &mut result {
        let mut bytes = [0; 8];
        reader.read_exact(&mut bytes)?;
        *word = u64::from_le_bytes(bytes);
    }
    Ok(result)
}

pub fn write_facts(writer: &mut impl Write, facts: &[CycleFacts]) -> IoResult<()> {
    write_words(writer, &[facts.len() as u64])?;
    let mut bytes = Vec::with_capacity(BATCH * FACT_WORDS * 8);
    for batch in facts.chunks(BATCH) {
        bytes.clear();
        for row in batch {
            for word in [
                u64::from(row.bytecode_index),
                row.rs1_value,
                row.rs2_value,
                row.rd_pre_value,
                row.rd_post_value,
                row.ram_word_index,
                row.ram_pre_value,
                row.ram_post_value,
                row.next_pc,
                row.prev_address,
                row.prev_ft2,
            ] {
                bytes.extend_from_slice(&word.to_le_bytes());
            }
        }
        writer.write_all(&bytes)?;
    }
    Ok(())
}

fn decode_fact(fields: [u64; FACT_WORDS]) -> IoResult<CycleFacts> {
    let [index, rs1, rs2, rd_pre, rd_post, address, ram_pre, ram_post, next_pc, prev_address, prev_ft2] =
        fields;
    Ok(CycleFacts {
        bytecode_index: u32::try_from(index).map_err(IoError::other)?,
        rs1_value: rs1,
        rs2_value: rs2,
        rd_pre_value: rd_pre,
        rd_post_value: rd_post,
        ram_word_index: address,
        ram_pre_value: ram_pre,
        ram_post_value: ram_post,
        next_pc,
        prev_address,
        prev_ft2,
    })
}

fn read_optional_stall(reader: &mut impl Read) -> IoResult<Option<CycleFacts>> {
    match read_words::<1>(reader)? {
        [0] => Ok(None),
        [1] => decode_fact(read_words(reader)?).map(Some),
        _ => Err(invalid()),
    }
}

pub fn read_facts(reader: &mut impl Read) -> IoResult<Vec<CycleFacts>> {
    let count = usize::try_from(read_words::<1>(reader)?[0]).map_err(IoError::other)?;
    if count == 0 || count > MAX_ROWS {
        return Err(invalid());
    }
    let mut facts = Vec::with_capacity(count);
    let mut bytes = vec![0; BATCH * FACT_WORDS * 8];
    for start in (0..count).step_by(BATCH) {
        let batch = &mut bytes[..(count - start).min(BATCH) * FACT_WORDS * 8];
        reader.read_exact(batch)?;
        for row in batch.as_chunks::<{ FACT_WORDS * 8 }>().0 {
            let mut fields = [0; FACT_WORDS];
            for (word, bytes) in fields.iter_mut().zip(row.as_chunks::<8>().0) {
                *word = u64::from_le_bytes(*bytes);
            }
            facts.push(decode_fact(fields)?);
        }
    }
    Ok(facts)
}

impl CutChunk {
    pub fn write_first_fixture(&self, mut writer: impl Write) -> IoResult<()> {
        if self.index != 0 || self.successor.is_err() || !self.port_events.is_empty() {
            return Err(invalid());
        }
        match self.ending {
            ChunkEnd::Cut => writer.write_all(FIRST_MAGIC)?,
            ChunkEnd::Terminal(stall) => {
                writer.write_all(FIRST_TERMINAL_MAGIC)?;
                write_facts(&mut writer, stall.as_slice())?;
            }
        }
        self.write_fixture_body(writer)
    }

    fn write_fixture_body(&self, mut writer: impl Write) -> IoResult<()> {
        write_facts(&mut writer, &self.rows)?;
        write_words(
            &mut writer,
            &[0, self.held as u64, u64::from(self.census.is_some())],
        )?;
        if let Some(census) = &self.census {
            write_words(&mut writer, &census.m)?;
            write_words(&mut writer, &census.bigint)?;
            let calls = census.calls;
            write_words(&mut writer, &calls.keccak.map(|n| n as u64))?;
            write_words(&mut writer, &calls.gf.map(|n| n as u64))?;
            write_words(&mut writer, &calls.carryless.map(|n| n as u64))?;
            write_words(&mut writer, &[calls.bigint as u64])?;
            write_words(&mut writer, &census.straddles)?;
        }
        writer.flush()
    }

    pub fn read_first_fixture(mut reader: impl Read) -> IoResult<Self> {
        let mut header = [0; 8];
        reader.read_exact(&mut header)?;
        Self::read_first_body(reader, &header)
    }

    fn read_first_body(mut reader: impl Read, header: &[u8; 8]) -> IoResult<Self> {
        let ending = match header {
            FIRST_MAGIC => ChunkEnd::Cut,
            FIRST_TERMINAL_MAGIC => ChunkEnd::Terminal(read_optional_stall(&mut reader)?),
            _ => return Err(invalid()),
        };
        Self::read_fixture_body(reader, 0, ending)
    }

    fn read_fixture_body(mut reader: impl Read, index: usize, ending: ChunkEnd) -> IoResult<Self> {
        let rows = read_facts(&mut reader)?;
        // T26 fixtures include a record count, always zero for admitted executions.
        let [keccak_count, held, has_census] = read_words(&mut reader)?;
        if keccak_count != 0 {
            return Err(invalid());
        }
        let census = match has_census {
            0 => None,
            1 => {
                let m = read_words(&mut reader)?;
                let bigint = read_words(&mut reader)?;
                let calls = FamilyCallCounts {
                    m: 0,
                    keccak: read_words(&mut reader)?.map(|n| n as usize),
                    gf: read_words(&mut reader)?.map(|n| n as usize),
                    carryless: read_words(&mut reader)?.map(|n| n as usize),
                    bigint: read_words::<1>(&mut reader)?[0] as usize,
                };
                Some(ChunkCensus {
                    m,
                    bigint,
                    calls,
                    straddles: read_words(&mut reader)?,
                })
            }
            _ => return Err(invalid()),
        };
        if reader.read(&mut [0])? != 0 {
            return Err(invalid());
        }
        Ok(Self {
            index,
            rows,
            ending,
            port_events: Vec::new(),
            census,
            held: usize::try_from(held).map_err(IoError::other)?,
            successor: Ok(()),
            sizing: None,
            prefix_rows: 0,
            access_words: None,
            record_counts: Vec::new(),
        })
    }

    pub fn fixture_index(&self) -> usize {
        self.index
    }

    pub fn live_rows(&self) -> usize {
        self.rows.len()
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "the test constructs an in-memory fixture"
)]
mod tests {
    use super::*;

    #[test]
    fn saved_first_cut_preserves_execution_facts() {
        let fact = CycleFacts {
            bytecode_index: 1,
            rs1_value: 2,
            rs2_value: 3,
            rd_pre_value: 4,
            rd_post_value: 5,
            ram_word_index: 6,
            ram_pre_value: 7,
            ram_post_value: 8,
            next_pc: 9,
            prev_address: 10,
            prev_ft2: 11,
        };
        let cut = CutChunk {
            index: 0,
            rows: vec![fact; BATCH + 1],
            ending: ChunkEnd::Cut,
            port_events: Vec::new(),
            census: None,
            held: 23,
            successor: Ok(()),
            sizing: None,
            prefix_rows: 0,
            access_words: None,
            record_counts: Vec::new(),
        };
        let mut bytes = Vec::new();
        cut.write_first_fixture(&mut bytes).unwrap();
        assert_eq!(&bytes[..8], b"BJCUT26\0");
        let restored = CutChunk::read_first_fixture(bytes.as_slice()).unwrap();
        assert_eq!(restored.rows, cut.rows);
        assert_eq!(restored.held, 23);
        assert!(CutChunk::read_first_fixture(&bytes[..bytes.len() - 1]).is_err());
        let count = bytes.len() - size_of::<[u64; 3]>();
        bytes[count] = 1;
        assert!(matches!(
            CutChunk::read_first_fixture(bytes.as_slice()),
            Err(error) if error.kind() == ErrorKind::InvalidData
        ));
    }

    #[test]
    fn saved_terminal_first_cut_preserves_the_stall() {
        let stall = CycleFacts {
            bytecode_index: 5,
            next_pc: 4,
            ..CycleFacts::default()
        };
        let cut = CutChunk {
            index: 0,
            rows: vec![stall],
            ending: ChunkEnd::Terminal(Some(stall)),
            port_events: Vec::new(),
            census: None,
            held: 0,
            successor: Ok(()),
            sizing: None,
            prefix_rows: 0,
            access_words: None,
            record_counts: Vec::new(),
        };
        let mut bytes = Vec::new();
        cut.write_first_fixture(&mut bytes).unwrap();
        let restored = CutChunk::read_first_fixture(bytes.as_slice()).unwrap();
        assert!(matches!(restored.ending, ChunkEnd::Terminal(Some(row)) if row == stall));
        assert_eq!(restored.rows, cut.rows);
    }

    #[test]
    fn saved_terminal_first_cut_without_a_stall() {
        let cut = CutChunk {
            index: 0,
            rows: vec![CycleFacts::default()],
            ending: ChunkEnd::Terminal(None),
            port_events: Vec::new(),
            census: None,
            held: 0,
            successor: Ok(()),
            sizing: None,
            prefix_rows: 0,
            access_words: None,
            record_counts: Vec::new(),
        };
        let mut bytes = Vec::new();
        cut.write_first_fixture(&mut bytes).unwrap();
        let restored = CutChunk::read_first_fixture(bytes.as_slice()).unwrap();
        assert!(matches!(restored.ending, ChunkEnd::Terminal(None)));
        assert_eq!(restored.rows, cut.rows);
    }
}
