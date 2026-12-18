//! Bounded initialization entropy shared by the profiling guest's two OS APIs.

pub struct Entropy {
    bytes: Box<[u8]>,
    consumed: usize,
}

impl Entropy {
    pub fn new(bytes: Vec<u8>, limit: usize) -> Result<Self, u64> {
        if bytes.is_empty() || bytes.len() > limit {
            return Err(54);
        }
        Ok(Self {
            bytes: bytes.into_boxed_slice(),
            consumed: 0,
        })
    }

    pub fn consumed(&self) -> usize {
        self.consumed
    }

    pub fn take(&mut self, count: usize) -> Result<&[u8], u64> {
        let end = self
            .consumed
            .checked_add(count)
            .filter(|&end| end <= self.bytes.len())
            .ok_or(111u64)?;
        let bytes = &self.bytes[self.consumed..end];
        self.consumed = end;
        Ok(bytes)
    }
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test-only assertions")]
mod tests {
    use super::Entropy;

    #[test]
    fn frozen_entropy_is_byte_granular_and_exhaustion_is_atomic() {
        assert!(matches!(Entropy::new(Vec::new(), 40), Err(54)));
        assert!(matches!(Entropy::new(vec![0; 41], 40), Err(54)));
        let mut tape = Entropy::new((0..40).collect(), 40).unwrap();
        assert_eq!(tape.take(3).unwrap(), &[0, 1, 2]);
        assert_eq!(tape.take(32).unwrap(), &(3..35).collect::<Vec<_>>());
        assert_eq!(tape.take(6), Err(111));
        assert_eq!(tape.take(usize::MAX), Err(111));
        assert_eq!(tape.consumed(), 35);
        assert_eq!(tape.take(5).unwrap(), &[35, 36, 37, 38, 39]);
        assert_eq!(tape.take(0).unwrap(), [0u8; 0]);
        assert_eq!(tape.consumed(), 40);
    }
}
