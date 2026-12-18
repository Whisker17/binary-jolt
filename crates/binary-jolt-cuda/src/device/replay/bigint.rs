use super::ReplayError;
use binary_jolt_arith::Configuration;
use binary_jolt_verifier::bitz::piop::{BigintCounts, BIGINT_CLASSES};
use binary_jolt_verifier::bitz::plan::IntegerClass;

/// Live bigint records in canonical class order, paired with the event witness.
pub struct PackedBigintRecords {
    configuration: Configuration,
    trace_rows: usize,
    classes: [Option<PackedBigintClass>; BIGINT_CLASSES],
}

impl PackedBigintRecords {
    pub(super) fn empty(configuration: Configuration, trace_rows: usize) -> Self {
        Self {
            configuration,
            trace_rows,
            classes: Default::default(),
        }
    }

    /// Packs records a host trace replay collected: per class ordinal, the
    /// records' logical words back to back in call order, each record padded
    /// to whole words, and each record's first RAM lane in the adapted trace.
    /// A row must clear the bits above its class width.
    pub fn from_rows<'a>(
        configuration: Configuration,
        trace_rows: usize,
        classes: impl IntoIterator<Item = (usize, &'a [u64], &'a [usize])>,
    ) -> Result<Self, ReplayError> {
        let mut records = Self::empty(configuration, trace_rows);
        for (ordinal, rows, pointers) in classes {
            if rows.is_empty() && pointers.is_empty() {
                continue;
            }
            let bits = IntegerClass::bigint_arithmetic(ordinal)
                .ok_or(ReplayError::LaunchGeometry)?
                .logical_bits();
            let width = bits.div_ceil(u64::BITS) as usize;
            if Some(rows.len()) != pointers.len().checked_mul(width) {
                return Err(ReplayError::LaunchGeometry);
            }
            let slot = records
                .classes
                .get_mut(ordinal)
                .filter(|slot| slot.is_none())
                .ok_or(ReplayError::LaunchGeometry)?;
            let mut words = vec![Vec::with_capacity(pointers.len()); width];
            for row in rows.chunks_exact(width) {
                let excess = bits % u64::BITS;
                if excess != 0 && row.last().is_some_and(|&last| last >> excess != 0) {
                    return Err(ReplayError::LaunchGeometry);
                }
                for (column, &word) in words.iter_mut().zip(row) {
                    column.push(word);
                }
            }
            let pointers = pointers
                .iter()
                .map(|&pointer| u32::try_from(pointer).map_err(|_| ReplayError::LaunchGeometry))
                .collect::<Result<_, _>>()?;
            *slot = Some(PackedBigintClass { words, pointers });
        }
        Ok(records)
    }

    pub fn configuration(&self) -> Configuration {
        self.configuration
    }

    pub fn trace_rows(&self) -> usize {
        self.trace_rows
    }

    pub fn extend_trace_rows(&mut self, trace_rows: usize) {
        self.trace_rows = trace_rows;
    }

    pub fn counts(&self) -> BigintCounts {
        self.classes.each_ref().map(|class| {
            class
                .as_ref()
                .map_or(0, |class| class.pointers.len() as u64)
        })
    }

    pub fn class(&self, ordinal: usize) -> Option<&PackedBigintClass> {
        self.classes.get(ordinal)?.as_ref()
    }
}

/// Logical words in word-major order. Each column uses the same call order.
pub struct PackedBigintClass {
    words: Vec<Vec<u64>>,
    pointers: Vec<u32>,
}

impl PackedBigintClass {
    pub fn word_columns(&self) -> &[Vec<u64>] {
        &self.words
    }

    /// First RAM lane of each record, local to the adapted trace.
    pub fn pointers(&self) -> &[u32] {
        &self.pointers
    }
}
