use rayon::prelude::*;
use std::sync::Arc;

use super::{Occupied, RamPortError, RamPortEvents, RamPortWord};

impl RamPortEvents {
    /// Adopts packed groups from the executable fragment writers. The writers
    /// assign the record IDs and encode each port's lanes and access.
    #[doc(hidden)]
    pub fn from_expansion(
        cycles: usize,
        ram_words: usize,
        starts: Vec<(usize, usize)>,
        words: Vec<RamPortWord>,
    ) -> Result<Self, RamPortError> {
        if starts.is_empty() && words.is_empty() {
            return Ok(Self::EMPTY);
        }
        let &(last_cycle, last_start) = starts.last().ok_or(RamPortError::Shape)?;
        if starts.first().is_none_or(|&(_, start)| start != 0)
            || last_cycle >= cycles
            || last_start >= words.len()
            || starts
                .par_windows(2)
                .any(|pair| pair[0].0 >= pair[1].0 || pair[0].1 >= pair[1].1)
        {
            return Err(RamPortError::Shape);
        }
        if words.len() > u32::MAX as usize || last_cycle > u32::MAX as usize {
            return Err(RamPortError::Capacity);
        }
        words.par_iter().try_for_each(|word| {
            if word.address >= ram_words {
                return Err(RamPortError::Address {
                    address: word.address,
                    words: ram_words,
                });
            }
            let _ = u32::try_from(word.address).map_err(|_| RamPortError::Capacity)?;
            Ok(())
        })?;
        let mut data = Occupied::new(cycles, ram_words);
        data.words = words;
        data.starts = starts;
        Ok(Self(Some(Arc::new(data))))
    }
}
