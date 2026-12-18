use binary_jolt_arith::integer::{MOpcode, Record};
use binary_jolt_verifier::bitz::piop::RecordCounts;

use super::WitnessError;
use crate::bitz::piop::Witness;
use crate::integer::IntegerRecords;
use crate::plane::{BinaryJoltWitness, CycleReader, DigitWord, WitnessTrace};
use std::sync::Arc;

pub(crate) const RECORD_TILE: usize = 256;

/// A borrowed record owner. Supplied records are read verbatim, including malformed arithmetic.
pub(crate) trait RecordSource: Sync {
    fn counts(&self) -> RecordCounts;
    fn fill_records(
        &self,
        opcode: MOpcode,
        start: usize,
        out: &mut [Record],
    ) -> Result<(), WitnessError>;

    fn decoder_tile(
        &self,
        opcode: MOpcode,
        start: usize,
        out: &mut [DecoderRecord],
    ) -> Result<(), WitnessError> {
        let mut records = [opcode.dummy(); RECORD_TILE];
        let records = records.get_mut(..out.len()).ok_or(WitnessError::Shape)?;
        self.fill_records(opcode, start, records)?;
        for (out, record) in out.iter_mut().zip(records) {
            *out = DecoderRecord {
                advice: record.advice,
                position: record.position,
            };
        }
        Ok(())
    }

    fn positions(&self, opcode: MOpcode, start: usize, out: &mut [u8]) -> Result<(), WitnessError> {
        let mut records = [DecoderRecord::default(); RECORD_TILE];
        let records = records.get_mut(..out.len()).ok_or(WitnessError::Shape)?;
        self.decoder_tile(opcode, start, records)?;
        for (out, record) in out.iter_mut().zip(records) {
            *out = record.position;
        }
        Ok(())
    }

    fn advice(&self, opcode: MOpcode, start: usize, out: &mut [u64]) -> Result<(), WitnessError> {
        let mut records = [DecoderRecord::default(); RECORD_TILE];
        let records = records.get_mut(..out.len()).ok_or(WitnessError::Shape)?;
        self.decoder_tile(opcode, start, records)?;
        for (out, record) in out.iter_mut().zip(records) {
            *out = record.advice;
        }
        Ok(())
    }
}

pub(crate) struct NativeRecords<'a, 'r, D: DigitWord> {
    pub records: &'a IntegerRecords,
    pub reader: &'a CycleReader<'r, D>,
}

impl<D: DigitWord> RecordSource for NativeRecords<'_, '_, D> {
    fn counts(&self) -> RecordCounts {
        self.records.counts().map(|count| count as u64)
    }

    fn fill_records(
        &self,
        opcode: MOpcode,
        start: usize,
        out: &mut [Record],
    ) -> Result<(), WitnessError> {
        self.records
            .gather_records(opcode, start, self.reader, out)?;
        Ok(())
    }

    fn decoder_tile(
        &self,
        opcode: MOpcode,
        start: usize,
        out: &mut [DecoderRecord],
    ) -> Result<(), WitnessError> {
        let advice = self.records.advice(opcode);
        for (slot, out) in (start..).zip(out) {
            *out = DecoderRecord {
                advice: advice.get(slot).copied().unwrap_or(0),
                position: self.position(opcode, slot)?,
            };
        }
        Ok(())
    }

    fn positions(&self, opcode: MOpcode, start: usize, out: &mut [u8]) -> Result<(), WitnessError> {
        for (slot, out) in (start..).zip(out) {
            *out = self.position(opcode, slot)?;
        }
        Ok(())
    }

    fn advice(&self, opcode: MOpcode, start: usize, out: &mut [u64]) -> Result<(), WitnessError> {
        let advice = self.records.advice(opcode);
        for (slot, out) in (start..).zip(out) {
            *out = advice.get(slot).copied().unwrap_or(0);
        }
        Ok(())
    }
}

impl<D: DigitWord> NativeRecords<'_, '_, D> {
    fn position(&self, opcode: MOpcode, slot: usize) -> Result<u8, WitnessError> {
        self.records
            .cycles(opcode)
            .get(slot)
            .map_or(Ok(0), |&cycle| {
                self.reader
                    .position(cycle as usize)
                    .ok_or(WitnessError::Shape)
            })
    }
}

impl BinaryJoltWitness {
    fn read_integer_records<R>(
        &self,
        read: impl FnOnce(&dyn RecordSource) -> Result<R, WitnessError>,
    ) -> Result<R, WitnessError> {
        let records = self.integer_records().ok_or(WitnessError::Shape)?;
        let view = self.view();
        match &self.trace {
            WitnessTrace::Narrow(witness) => read(&NativeRecords {
                records,
                reader: &CycleReader::new(view, &witness.trace),
            }),
            WitnessTrace::Wide(witness) => read(&NativeRecords {
                records,
                reader: &CycleReader::new(view, &witness.trace),
            }),
        }
    }
}

impl RecordSource for BinaryJoltWitness {
    fn counts(&self) -> RecordCounts {
        self.integer_records()
            .map_or_else(RecordCounts::default, |records| {
                records.counts().map(|count| count as u64)
            })
    }

    fn fill_records(
        &self,
        opcode: MOpcode,
        start: usize,
        out: &mut [Record],
    ) -> Result<(), WitnessError> {
        self.read_integer_records(|records| records.fill_records(opcode, start, out))
    }

    fn decoder_tile(
        &self,
        opcode: MOpcode,
        start: usize,
        out: &mut [DecoderRecord],
    ) -> Result<(), WitnessError> {
        self.read_integer_records(|records| records.decoder_tile(opcode, start, out))
    }

    fn positions(&self, opcode: MOpcode, start: usize, out: &mut [u8]) -> Result<(), WitnessError> {
        self.read_integer_records(|records| records.positions(opcode, start, out))
    }

    fn advice(&self, opcode: MOpcode, start: usize, out: &mut [u64]) -> Result<(), WitnessError> {
        self.read_integer_records(|records| records.advice(opcode, start, out))
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct DecoderRecord {
    pub advice: u64,
    pub position: u8,
}

impl RecordSource for Witness {
    fn counts(&self) -> RecordCounts {
        self.counts()
    }

    fn fill_records(
        &self,
        opcode: MOpcode,
        start: usize,
        out: &mut [Record],
    ) -> Result<(), WitnessError> {
        for (slot, record) in (start..).zip(out) {
            *record = self.records[opcode as usize]
                .get(slot)
                .copied()
                .unwrap_or_else(|| opcode.dummy());
        }
        Ok(())
    }
}

enum BlockInput<'a> {
    Source(&'a dyn RecordSource),
    Owned(Arc<dyn RecordSource + Send>),
    #[cfg(test)]
    Supplied(&'a [Record]),
}

pub(crate) struct RecordReader<'a> {
    opcode: MOpcode,
    live: usize,
    input: BlockInput<'a>,
}

impl<'a> RecordReader<'a> {
    pub fn source(opcode: MOpcode, source: &'a dyn RecordSource) -> Self {
        Self {
            opcode,
            live: source.counts()[opcode as usize] as usize,
            input: BlockInput::Source(source),
        }
    }
    pub fn owned(opcode: MOpcode, source: Arc<dyn RecordSource + Send>) -> Self {
        let live = source.counts()[opcode as usize] as usize;
        Self {
            opcode,
            live,
            input: BlockInput::Owned(source),
        }
    }

    #[cfg(test)]
    pub fn supplied(opcode: MOpcode, records: &'a [Record]) -> Self {
        Self {
            opcode,
            live: records.len(),
            input: BlockInput::Supplied(records),
        }
    }
    pub fn live(&self) -> usize {
        self.live
    }
    pub fn fill(&self, start: usize, out: &mut [Record]) -> Result<(), WitnessError> {
        match &self.input {
            BlockInput::Source(source) => source.fill_records(self.opcode, start, out),
            BlockInput::Owned(source) => source.fill_records(self.opcode, start, out),
            #[cfg(test)]
            BlockInput::Supplied(records) => {
                for (slot, record) in (start..).zip(out) {
                    *record = records
                        .get(slot)
                        .copied()
                        .unwrap_or_else(|| self.opcode.dummy());
                }
                Ok(())
            }
        }
    }
    pub fn decoder_tile(
        &self,
        start: usize,
        out: &mut [DecoderRecord],
    ) -> Result<(), WitnessError> {
        match &self.input {
            BlockInput::Source(source) => source.decoder_tile(self.opcode, start, out),
            BlockInput::Owned(source) => source.decoder_tile(self.opcode, start, out),
            #[cfg(test)]
            BlockInput::Supplied(records) => {
                for (slot, out) in (start..).zip(out) {
                    *out = records
                        .get(slot)
                        .map_or_else(DecoderRecord::default, |record| DecoderRecord {
                            advice: record.advice,
                            position: record.position,
                        });
                }
                Ok(())
            }
        }
    }
    pub fn positions(&self, start: usize, out: &mut [u8]) -> Result<(), WitnessError> {
        match &self.input {
            BlockInput::Source(source) => source.positions(self.opcode, start, out),
            BlockInput::Owned(source) => source.positions(self.opcode, start, out),
            #[cfg(test)]
            BlockInput::Supplied(records) => {
                for (slot, out) in (start..).zip(out) {
                    *out = records.get(slot).map_or(0, |record| record.position);
                }
                Ok(())
            }
        }
    }
    pub fn valid_positions(&self) -> Result<bool, WitnessError> {
        let mut positions = [0; RECORD_TILE];
        for start in (0..self.live).step_by(RECORD_TILE) {
            let count = RECORD_TILE.min(self.live - start);
            self.positions(start, &mut positions[..count])?;
            if positions[..count].iter().any(|&position| position >= 64) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub fn advice(&self, start: usize, out: &mut [u64]) -> Result<(), WitnessError> {
        match &self.input {
            BlockInput::Source(source) => source.advice(self.opcode, start, out),
            BlockInput::Owned(source) => source.advice(self.opcode, start, out),
            #[cfg(test)]
            BlockInput::Supplied(records) => {
                for (slot, out) in (start..).zip(out) {
                    *out = records.get(slot).map_or(0, |record| record.advice);
                }
                Ok(())
            }
        }
    }
}

pub(crate) struct RecordTile {
    start: usize,
    len: usize,
    records: [Record; RECORD_TILE],
}

impl RecordTile {
    pub fn iter(&self) -> impl Iterator<Item = (usize, Record)> + '_ {
        (self.start..).zip(self.records[..self.len].iter().copied())
    }
}

impl RecordReader<'_> {
    pub fn tile(&self, start: usize, len: usize) -> Result<RecordTile, WitnessError> {
        let mut tile = RecordTile {
            start,
            len,
            records: [Record::default(); RECORD_TILE],
        };
        self.fill(
            start,
            tile.records.get_mut(..len).ok_or(WitnessError::Shape)?,
        )?;
        Ok(tile)
    }
}
