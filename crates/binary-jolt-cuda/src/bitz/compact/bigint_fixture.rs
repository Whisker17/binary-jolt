use super::{BigintPayloadLayout, CompactError};
use binary_jolt_verifier::bitz::piop::BIGINT_CLASSES;
use binary_jolt_verifier::bitz::plan::IntegerClass;

/// Canonical logical words in record order, paired with first-lane pointers.
pub struct PackedBigintClassInput<'a> {
    pub ordinal: usize,
    pub rows: &'a [&'a [u64]],
    pub cycles: &'a [u32],
}

impl BigintPayloadLayout {
    pub(in crate::bitz::compact::records) fn pack(
        &self,
        trace_rows: u64,
        inputs: &[PackedBigintClassInput<'_>],
    ) -> Result<Vec<u8>, CompactError> {
        let mut classes = [None; BIGINT_CLASSES];
        for input in inputs {
            let slot = classes.get_mut(input.ordinal).ok_or(CompactError::Shape)?;
            if slot.replace(input).is_some() {
                return Err(CompactError::Shape);
            }
        }
        let mut payload = Vec::new();
        payload
            .try_reserve_exact(self.bytes)
            .map_err(|_| CompactError::HostAllocation)?;
        let mut packed = 0;
        for (ordinal, input) in classes.into_iter().enumerate() {
            let Some(span) = self.span(ordinal) else {
                if input.is_some() {
                    return Err(CompactError::Shape);
                }
                continue;
            };
            assert_eq!(span.start, packed);
            let input = input.ok_or(CompactError::Shape)?;
            let class = IntegerClass::bigint_arithmetic(ordinal).ok_or(CompactError::Shape)?;
            if input.rows.len() != span.live {
                return Err(CompactError::Shape);
            }
            let tail = class.logical_bits() % u64::BITS;
            let mut columns = vec![Vec::with_capacity(span.live); span.words];
            for row in input.rows {
                if row.len() != span.words
                    || (tail != 0 && row.last().is_some_and(|word| word >> tail != 0))
                {
                    return Err(CompactError::Shape);
                }
                for (column, &word) in columns.iter_mut().zip(*row) {
                    column.push(word);
                }
            }
            for &pointer in input.cycles {
                if u64::from(pointer) >= trace_rows {
                    return Err(CompactError::Pointer {
                        pointer,
                        trace_rows,
                    });
                }
            }
            packed += input.rows.len();
            let _ = self.append_class(ordinal, &columns, input.cycles, &mut payload)?;
        }
        assert_eq!(packed, self.live);
        Ok(payload)
    }
}
