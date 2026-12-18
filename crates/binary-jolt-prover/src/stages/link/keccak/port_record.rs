//! Keccak’s committed increment and pointer columns for the port members.

use crate::bitz::front::shape;
use crate::error::BinaryJoltProverError;
use crate::stages::link::ports::{Lanes, PortRecord};
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_verifier::stages::link::keccak_port::KeccakPortRecord;
use binary_jolt_verifier::stages::reduce::ports::WordSource;
use rayon::prelude::*;

pub fn port_records(
    partition: KeccakPartition,
    records: &[KeccakPortRecord],
) -> Result<Vec<PortRecord>, BinaryJoltProverError> {
    let (writer, abi) = partition.writer().ok_or_else(shape)?;
    let source = WordSource::Increment(writer);
    let convert = |record: &KeccakPortRecord| PortRecord {
        flavour: record.flags.iter().position(|&flag| flag),
        cycle: record.cycle,
        bases: record.bases.to_vec(),
        words: vec![(source, Lanes::from(&record.increment[..abi.words]))],
    };
    if records.len() < 1024 {
        Ok(records.iter().map(convert).collect())
    } else {
        Ok(records.par_iter().map(convert).collect())
    }
}
