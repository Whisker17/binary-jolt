use super::*;
use crate::bitz::piop::BigintCounts;

impl FamilyDescriptor {
    /// The canonical word-aligned encoding: the family list with capacities,
    /// `log T`, `log P_C`, the rectangles and the family-specific data.
    pub fn words(&self) -> Vec<u64> {
        self.words_with_prefix(&[])
    }

    fn words_with_prefix(&self, prefix: &[u64]) -> Vec<u64> {
        let rects = self.placement.rects();
        let families = self.families.chunk_by(|(a, _), (b, _)| a.kind == b.kind);
        let family_count = families.clone().count();
        let mut len = prefix.len() + 4 + 2 * family_count + self.families.len() + 4 * rects.len();
        len += self
            .integer
            .as_ref()
            .map_or(0, |integer| 2 + integer.counts().len());
        len += self
            .bigint
            .as_ref()
            .map_or(0, |bigint| 2 + bigint.counts().len());
        if !self.binary.is_empty() {
            len += 3
                + 3 * self.binary.len()
                + self.layout.bytecode_ra().len()
                + self.layout.ram_ra().len();
            len += self
                .binary_pointer
                .as_ref()
                .map_or(0, |pointer| 1 + pointer.chunks().len());
        }
        let mut out = Vec::with_capacity(len);
        out.extend_from_slice(prefix);
        out.push(family_count as u64);
        let flags = self.partial_flags.as_ref();
        for group in families {
            if let Some(((entry, _), _)) = group.split_first() {
                out.extend([u64::from(entry.kind), u64::from(entry.n_max)]);
                out.extend(group.iter().enumerate().map(|(slot, &(_, exponent))| {
                    flags.map_or_else(
                        || exponent.checked_sub(1).map_or(0, |n| 1u64 << n),
                        |flags| flags.capacity(entry.kind, slot),
                    )
                }));
            }
        }
        out.extend([
            self.log_T() as u64,
            self.placement.log_committed_sheets() as u64,
            rects.len() as u64,
        ]);
        for rect in rects {
            out.extend([
                rect.column as u64,
                rect.row,
                u64::from(rect.log_columns),
                u64::from(rect.log_rows),
            ]);
        }
        if let Some(integer) = &self.integer {
            out.extend([0x5037, integer.counts().len() as u64]);
            out.extend(integer.capacities());
        }
        if let Some(bigint) = &self.bigint {
            out.extend([
                u64::from(FamilyKind::Bigint.code()),
                bigint.counts().len() as u64,
            ]);
            let mut capacities = BigintCounts::default();
            for class in bigint.classes() {
                if let Some(slot) = capacities.get_mut(class.ordinal()) {
                    *slot = class.capacity();
                }
            }
            out.extend(capacities);
        }
        self.append_binary_words(&mut out, flags);
        out
    }

    /// A `Digest256` of [`Self::words`] under `suite`. Legacy derives this descriptor
    /// from absorbed values; the staged P7 preamble binds its digest explicitly.
    pub fn digest(&self, suite: HashSuite) -> [u8; 32] {
        if let Some(digest) = self
            .registration
            .and_then(|registration| registration.placement_digest)
        {
            return digest;
        }
        let (prefix, remainder) = DESCRIPTOR_DOMAIN.as_chunks::<8>();
        debug_assert_eq!(remainder, [0u8; 0]);
        let mut prefix_words = [0; DESCRIPTOR_DOMAIN.len() / 8];
        for (word, bytes) in prefix_words.iter_mut().zip(prefix) {
            *word = u64::from_le_bytes(*bytes);
        }
        let mut words = self.words_with_prefix(&prefix_words);
        for word in &mut words {
            *word = word.to_le();
        }
        suite.digest(bytemuck::cast_slice(&words))
    }
}

impl FamilyDescriptor {
    fn append_binary_words(&self, out: &mut Vec<u64>, flags: Option<&Flags>) {
        if self.binary.is_empty() {
            return;
        }
        out.push(self.binary.len() as u64);
        for family in &self.binary {
            out.extend([
                u64::from(family.kind),
                flags.map_or_else(|| 1u64 << family.n, |flags| flags.capacity(family.kind, 0)),
                family.rects.len() as u64,
            ]);
        }
        if let Some(pointer) = &self.binary_pointer {
            out.push(pointer.chunks().len() as u64);
            out.extend(pointer.chunks().iter().map(|chunk| chunk.bits.len() as u64));
        }
        out.push(self.layout.bytecode_ra().len() as u64);
        out.extend(
            self.layout
                .bytecode_ra()
                .iter()
                .map(|chunk| u64::from(chunk.bits())),
        );
        out.push(self.layout.ram_ra().len() as u64);
        out.extend(
            self.layout
                .ram_ra()
                .iter()
                .map(|chunk| u64::from(chunk.bits())),
        );
    }
}
