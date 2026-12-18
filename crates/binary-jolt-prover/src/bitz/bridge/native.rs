//! Trace-backed source columns and committed reads.

use super::sources::{
    ColumnValues, Fetched, NativeKind, NativeRead, ReadColumn, ReadColumns, SourceColumn,
};
use crate::error::BinaryJoltProverError;
use crate::plane::{BinaryJoltWitness, PrecompileCycles, WitnessTrace};
use crate::public_tables::fetched_branch;
use binary_jolt_isa::GfPairWords;
use binary_jolt_verifier::bitz::bridge::claims::SourceId;
use binary_jolt_verifier::bitz::bridge::gather::SourceIndex;
use binary_jolt_verifier::bitz::bridge::reads::Read;
use binary_jolt_verifier::error::{BinaryJoltVerifierError, ProofDecodeError};
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::Arc;

/// All high words share the replay stream. Each occupied 64-cycle block
/// stores the first pair's rank and a bit for each following lookup.
#[derive(Debug)]
pub(crate) struct ReflectedPairs {
    replay: Arc<PrecompileCycles>,
    blocks: HashMap<usize, (usize, u64)>,
    pub(crate) cycles: usize,
}

impl ReflectedPairs {
    fn new(witness: &BinaryJoltWitness, cycles: usize) -> Result<Self, BinaryJoltProverError> {
        let replay = match &witness.trace {
            WitnessTrace::Narrow(w) => &w.precompile_cycles,
            WitnessTrace::Wide(w) => &w.precompile_cycles,
        }
        .as_ref()
        .ok_or_else(shape)?;
        let mut blocks = HashMap::new();
        let mut previous = None;
        for (rank, pair) in replay.gf_pairs().iter().enumerate() {
            let cycle = usize::try_from(pair.cycle).map_err(|_| shape())?;
            if cycle >= cycles || previous.is_some_and(|last| last >= cycle) {
                return Err(shape());
            }
            previous = Some(cycle);
            let (_, mask) = blocks.entry(cycle / 64).or_insert((rank, 0_u64));
            *mask |= 1 << (cycle % 64);
        }
        Ok(Self {
            replay: Arc::clone(replay),
            blocks,
            cycles,
        })
    }

    fn words(pair: &GfPairWords) -> [u64; 3] {
        [pair.rs1_hi, pair.rs2_hi, pair.rd_hi_pre]
    }

    pub(crate) fn device_entries(&self, field: usize) -> Vec<(usize, u64)> {
        self.replay
            .gf_pairs()
            .iter()
            .filter_map(|pair| {
                let word = Self::words(pair)[field];
                (word != 0).then_some((pair.cycle as usize, word))
            })
            .collect()
    }

    pub(crate) fn row(&self, cycle: usize) -> [u64; 3] {
        let Some(&(base, mask)) = self.blocks.get(&(cycle / 64)) else {
            return [0; 3];
        };
        let bit = 1_u64 << (cycle % 64);
        if mask & bit == 0 {
            return [0; 3];
        }
        let rank = base + (mask & (bit - 1)).count_ones() as usize;
        Self::words(&self.replay.gf_pairs()[rank])
    }

    pub(crate) fn tile(&self, start: usize, rows: &mut [[u64; 3]]) {
        let end = start + rows.len();
        rows.fill([0; 3]);
        for block in start / 64..end.div_ceil(64) {
            let Some(&(base, mask)) = self.blocks.get(&block) else {
                continue;
            };
            let before = start.saturating_sub(block * 64);
            let after = (block * 64 + 64).saturating_sub(end);
            let first = base + (mask & ((1_u64 << before) - 1)).count_ones() as usize;
            let last = base + (mask & (u64::MAX >> after)).count_ones() as usize;
            for pair in &self.replay.gf_pairs()[first..last] {
                rows[pair.cycle as usize - start] = Self::words(pair);
            }
        }
    }
}

pub(crate) struct NativeColumns {
    pub sources: Vec<SourceColumn>,
    pub reads: ReadColumns,
    /// Record order from the binary product pass.
    pub record_cycles: Vec<usize>,
}

impl NativeColumns {
    /// Shares replayed words and committed rows; record gathers decode only their requested cycles.
    #[tracing::instrument(skip_all, name = "bitz.native_columns")]
    pub fn new(
        witness: &BinaryJoltWitness,
        log_T: usize,
        sources: &[SourceId],
        reads: &[Read],
    ) -> Result<Self, BinaryJoltProverError> {
        if sources.is_empty() && reads.is_empty() {
            return Ok(Self {
                sources: Vec::new(),
                reads: ReadColumns::default(),
                record_cycles: Vec::new(),
            });
        }
        let cycles = 1_usize << log_T;
        if cycles > witness.cycle_count() {
            return Err(BinaryJoltProverError::CycleIndex {
                cycle: witness.cycle_count(),
                rows: witness.cycle_count(),
            });
        }
        let witness = Arc::new(witness.clone());
        let layout = witness.layout();
        let mut slots = SourceIndex::default();
        let mut read_sources = HashMap::new();
        let mut out = Self {
            sources: Vec::with_capacity(sources.len()),
            reads: ReadColumns::default(),
            record_cycles: Vec::new(),
        };
        // Replay validates canonical rows. Mutable access demotes them to supplied rows.
        let mut fetches_validated = witness.bits.has_replayed_words();
        let mut fetched = |field| {
            if !fetches_validated {
                if let Some(error) = (0..witness.cycle_count())
                    .into_par_iter()
                    .find_map_first(|cycle| fetched_branch(witness.view(), cycle).err())
                {
                    return Err(error);
                }
                fetches_validated = true;
            }
            Ok::<_, BinaryJoltProverError>(NativeKind::Fetched(field))
        };
        let mut reflected = None;
        for &source in sources {
            let first = slots
                .intern(source, out.sources.len())
                .map_err(BinaryJoltVerifierError::from)?;
            if let Some(column) = out.sources.get(first) {
                out.sources.push(column.clone());
                continue;
            }
            let kind = match source {
                SourceId::Rs1Value | SourceId::Rs2Value | SourceId::RdPreValue => {
                    NativeKind::Word(NativeKind::source_word(source).ok_or_else(shape)?)
                }
                SourceId::Rs1Hi | SourceId::Rs2Hi | SourceId::RdPreHi => {
                    let pairs = match &reflected {
                        Some(pairs) => pairs,
                        None => reflected.insert(Arc::new(ReflectedPairs::new(&witness, cycles)?)),
                    };
                    let field = source.reflected([0, 1, 2]).ok_or_else(shape)?;
                    out.sources.push(SourceColumn {
                        source,
                        values: ColumnValues::from_pairs(pairs, field),
                    });
                    continue;
                }
                SourceId::RdOut => NativeKind::affine(source).ok_or_else(shape)?,
                SourceId::ShouldBranch => NativeKind::read(Read::Column(layout.should_branch())),
                SourceId::JalrLowBit => NativeKind::read(Read::Column(layout.jalr_low_bit())),
                SourceId::KeysDiffer => NativeKind::read(Read::Column(layout.keys_differ())),
                SourceId::Position(u) | SourceId::PositionOneHot(u) => {
                    let chunk = layout.pos_ra().get(u.get()).copied().ok_or_else(shape)?;
                    NativeKind::Position {
                        chunk,
                        one_hot: matches!(source, SourceId::PositionOneHot(_)),
                    }
                }
                SourceId::Branch => fetched(Fetched::Branch)?,
                SourceId::Advice => fetched(Fetched::Advice)?,
                SourceId::Imm => fetched(Fetched::Imm)?,
                SourceId::RamPre
                | SourceId::RamPost
                | SourceId::GlobalTag
                | SourceId::BigintLane => return Err(shape()),
            };
            if let NativeKind::Read(read) = kind {
                let _ = read_sources.insert(read, first);
            }
            out.sources.push(SourceColumn {
                source,
                values: ColumnValues::native(&witness, cycles, kind),
            });
        }
        let mut read_slots = HashMap::new();
        for &read in reads {
            let key = NativeRead::new(read);
            let index = *read_slots.entry(key).or_insert_with(|| {
                let values = match read_sources.get(&key) {
                    Some(&slot) => out.sources[slot].values.clone(),
                    None => ColumnValues::native(&witness, cycles, NativeKind::Read(key)),
                };
                out.reads.columns.push(ReadColumn { read, values });
                out.reads.columns.len() - 1
            });
            out.reads.order.push(index);
        }
        Ok(out)
    }
}

fn shape() -> BinaryJoltProverError {
    BinaryJoltVerifierError::ProofShape(ProofDecodeError::ProofShape).into()
}
