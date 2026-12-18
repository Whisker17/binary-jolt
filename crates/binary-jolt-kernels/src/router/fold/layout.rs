use super::*;

impl FoldLayout {
    /// Performance defaults to eight selector values, saving bucket XORs with limited extra scratch.
    pub const DEFAULT_BYTE_BUCKET_LIMIT: usize = 8;

    /// Choose up to `limit` selector values from `selector_counts`, ordered by
    /// descending count. Ties put the lower value first, making the layout a
    /// deterministic function of the trace. A larger limit selects every observed value.
    pub fn byte_bucket_values(counts: &[usize], limit: usize) -> Vec<usize> {
        let mut values: Vec<_> = (0..counts.len())
            .filter(|&value| counts[value] != 0)
            .collect();
        values.sort_unstable_by_key(|&value| (Reverse(counts[value]), value));
        values.truncate(limit);
        values
    }

    /// Construct ranges for validated shapes and chosen byte-bucket selector
    /// values. Checks source indices and selector-set lengths and membership.
    pub fn new<S: CycleSource>(
        source: &ValidatedTrace<S>,
        shapes: &[RouterShape],
        byte_values: &[Vec<usize>],
    ) -> Result<Self, RouterError> {
        Self::with_support(source, shapes, byte_values, None)
    }

    fn with_support<S: CycleSource>(
        source: &ValidatedTrace<S>,
        shapes: &[RouterShape],
        byte_values: &[Vec<usize>],
        support: Option<&[Vec<bool>]>,
    ) -> Result<Self, RouterError> {
        if byte_values.len() != shapes.len() {
            return Err(RouterError::TableLength {
                table: "layout shapes",
                expected: shapes.len(),
                actual: byte_values.len(),
            });
        }
        let source = source.source();
        let mut entries = 0;
        let mut row_entries = 0;
        let mut layouts = Vec::with_capacity(shapes.len());
        for (index, (shape, values)) in shapes.iter().zip(byte_values).enumerate() {
            shape.check_source(source.as_ref())?;
            let mut sorted = values.clone();
            sorted.sort_unstable();
            for (i, &selector) in sorted.iter().enumerate() {
                if selector >= shape.selectors() || (i > 0 && selector == sorted[i - 1]) {
                    return Err(RouterError::Layout {
                        shape: index,
                        selector,
                        bound: shape.selectors(),
                    });
                }
            }
            let selector_slots = support.map(|support| {
                let mut next = 0;
                support[index]
                    .iter()
                    .map(|&observed| {
                        observed.then(|| {
                            let slot = next;
                            next += 1;
                            slot
                        })
                    })
                    .collect::<Vec<_>>()
            });
            if let Some(slots) = &selector_slots {
                sorted.retain(|&selector| slots[selector].is_some());
            }
            let by_row = shape.factors().iter().all(|f| source.by_row(f.column));
            let mut words = Vec::new();
            let mut row_words = Vec::new();
            let mut digits = Vec::new();
            let mut flags = Vec::new();
            for (slot, word) in shape.sources().iter().enumerate() {
                match word {
                    WordSource::Trace(_) => words.push((slot, word.clone())),
                    WordSource::Bytecode(word) if by_row => row_words.push((
                        slot,
                        RowWord {
                            column: *word,
                            basis: source.bytecode_word(*word, 0) & !u64::from(u16::MAX),
                        },
                    )),
                    WordSource::Bytecode(_) => words.push((slot, word.clone())),
                    WordSource::Bits(bits) => {
                        for bit in bits {
                            let column = match *bit {
                                BitEntry::Indicator { column, .. }
                                | BitEntry::DigitBit { column, .. } => column,
                                BitEntry::One | BitEntry::Zero => continue,
                            };
                            if source.bits(column) == 0 {
                                if !flags.contains(&column) {
                                    flags.push(column);
                                }
                            } else if !digits.iter().any(|&(c, _)| c == column) {
                                let _ = table_len(source.bits(column))?;
                                digits.push((
                                    column,
                                    (1 << source.bits(column))
                                        .max(NibbleBuckets::ENTRIES_PER_POSITION),
                                ));
                            }
                        }
                    }
                    WordSource::Zero => {}
                }
            }
            let selectors = shape.selectors();
            let retained_selectors = selector_slots.as_ref().map_or(selectors, |slots| {
                slots.iter().filter(|slot| slot.is_some()).count()
            });
            let mut byte_flags = vec![false; retained_selectors];
            for &h in &sorted {
                if let Some(slot) = selector_slots.as_ref().map_or(Some(h), |slots| slots[h]) {
                    byte_flags[slot] = true;
                }
            }
            let mut meta_len = flags.len().div_ceil(NibbleBuckets::BITS_PER_POSITION)
                * NibbleBuckets::ENTRIES_PER_POSITION;
            for &(_, bound) in &digits {
                storage_add(&mut meta_len, bound)?;
            }
            let metadata_entries =
                retained_selectors
                    .checked_mul(meta_len)
                    .ok_or(RouterError::Dimension {
                        variables: usize::BITS as usize,
                    })?;
            let start = entries;
            let row_start = row_entries;
            let mut bases = Vec::with_capacity(retained_selectors);
            let mut row_bases = Vec::with_capacity(retained_selectors);
            for h in 0..selectors {
                if selector_slots
                    .as_ref()
                    .is_some_and(|slots| slots[h].is_none())
                {
                    continue;
                }
                let bytes = sorted.binary_search(&h).is_ok();
                bases.push(entries);
                row_bases.push(row_entries);
                storage_add(
                    &mut entries,
                    words
                        .len()
                        .checked_mul(BucketPlacement::from_bytes(bytes).word_entries())
                        .ok_or(RouterError::Dimension {
                            variables: usize::BITS as usize,
                        })?,
                )?;
                storage_add(
                    &mut row_entries,
                    row_words
                        .len()
                        .checked_mul(BucketPlacement::from_bytes(bytes).word_entries())
                        .ok_or(RouterError::Dimension {
                            variables: usize::BITS as usize,
                        })?,
                )?;
            }
            debug_assert_eq!(
                entries - start,
                word_sets(retained_selectors, words.len(), sorted.len())
            );
            debug_assert_eq!(
                row_entries - row_start,
                word_sets(retained_selectors, row_words.len(), sorted.len())
            );
            storage_add(&mut entries, metadata_entries)?;
            let totals = if words.is_empty() && row_words.is_empty() {
                let start = entries;
                storage_add(&mut entries, retained_selectors)?;
                Some(start)
            } else {
                None
            };
            layouts.push(ShapeLayout {
                words,
                row_words,
                digits,
                flags,
                selectors,
                selector_slots,
                byte_values: sorted,
                byte_flags,
                bases,
                row_bases,
                totals,
                meta_len,
            });
        }
        if entries
            .checked_add(row_entries)
            .is_none_or(|n| n > isize::MAX as usize / 16)
        {
            return Err(RouterError::Dimension {
                variables: usize::BITS as usize,
            });
        }
        let readout_shapes = shapes
            .iter()
            .zip(&layouts)
            .map(|(shape, layout)| ReadoutShape::new(shape, layout, source.as_ref()))
            .collect();
        Ok(Self {
            readout_shapes,
            shapes: layouts,
            entries: entries.max(row_entries),
            row_entries,
        })
    }

    pub(super) fn compact<S: CycleSource>(
        &self,
        trace: &ValidatedTrace<S>,
        shapes: &[RouterShape],
        digits: &[u16],
    ) -> Result<Self, RouterError> {
        let columns = trace.source().digit_columns();
        let mut support: Vec<_> = shapes
            .iter()
            .map(|shape| vec![false; shape.selectors()])
            .collect();
        for row in digits.chunks_exact(columns) {
            for (shape, observed) in shapes.iter().zip(&mut support) {
                if let Some(selector) =
                    shape.selector_with(|column| row.get(column)?.checked_sub(1).map(usize::from))
                {
                    if let Some(entry) = observed.get_mut(selector) {
                        *entry = true;
                    }
                }
            }
        }
        let values: Vec<_> = self
            .shapes
            .iter()
            .map(|shape| shape.byte_values.clone())
            .collect();
        Self::with_support(trace, shapes, &values, Some(&support))
    }

    pub(super) fn validate<S: CycleSource>(
        &self,
        trace: &ValidatedTrace<S>,
        shapes: &[RouterShape],
        r_cycle: &[F128],
        plan: &ScatterPlan<S>,
    ) -> Result<usize, RouterError> {
        let source = trace.source().as_ref();
        let log_t = source.cycles().ilog2() as usize;
        if r_cycle.len() != log_t {
            return Err(RouterError::PointLength {
                expected: log_t,
                actual: r_cycle.len(),
            });
        }
        for (table, expected, actual) in [
            ("layout shapes", shapes.len(), self.shapes.len()),
            ("scatter cycles", source.cycles(), plan.cycles()),
            ("scatter rows", source.bytecode_rows(), plan.bytecode_rows()),
        ] {
            if expected != actual {
                return Err(RouterError::TableLength {
                    table,
                    expected,
                    actual,
                });
            }
        }
        self.check_identity(trace, shapes)?;
        Ok(log_t)
    }

    fn check_identity<S: CycleSource>(
        &self,
        trace: &ValidatedTrace<S>,
        shapes: &[RouterShape],
    ) -> Result<(), RouterError> {
        let source = trace.source();
        for shape in shapes {
            shape.check_source(source.as_ref())?;
        }
        if self
            .readout_shapes
            .iter()
            .zip(shapes)
            .all(|(geometry, shape)| geometry.matches(shape, source.as_ref()))
        {
            return Ok(());
        }
        let values: Vec<_> = self
            .shapes
            .iter()
            .map(|shape| shape.byte_values.clone())
            .collect();
        let checked = Self::new(trace, shapes, &values)?;
        Err(RouterError::TableLength {
            table: "layout geometry",
            expected: checked.entries,
            actual: self.entries,
        })
    }

    /// Cycle bucket elements per worker; includes metadata and any constant totals.
    pub const fn entries(&self) -> usize {
        self.entries
    }
    /// Row bucket elements per worker, used after the cycle scratch is merged.
    pub const fn row_entries(&self) -> usize {
        self.row_entries
    }
}

impl ShapeLayout {
    pub(super) fn slot<const COMPACT: bool>(&self, selector: usize) -> Option<usize> {
        if COMPACT {
            self.selector_slots
                .as_ref()?
                .get(selector)
                .copied()
                .flatten()
        } else {
            Some(selector)
        }
    }
    pub(super) fn selector_indices(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        (0..self.selectors).filter_map(|selector| {
            self.selector_slots
                .as_ref()
                .map_or(Some(selector), |slots| slots[selector])
                .map(|slot| (selector, slot))
        })
    }
    pub(super) fn bytes(&self, slot: usize) -> bool {
        self.byte_flags[slot]
    }
    pub(super) fn meta_len(&self) -> usize {
        self.meta_len
    }
    pub(super) fn digit_offset(&self, column: usize) -> Option<(usize, usize)> {
        let mut offset = 0;
        for &(c, bound) in &self.digits {
            if c == column {
                return Some((offset, bound));
            }
            offset += bound;
        }
        None
    }
    pub(super) fn flag_offset(&self, column: usize) -> Option<(usize, usize)> {
        let index = self.flags.iter().position(|&c| c == column)?;
        Some((
            self.digits.iter().map(|&(_, n)| n).sum::<usize>()
                + index / NibbleBuckets::BITS_PER_POSITION * NibbleBuckets::ENTRIES_PER_POSITION,
            index % NibbleBuckets::BITS_PER_POSITION,
        ))
    }
}
