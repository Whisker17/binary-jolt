//! Shared native word folds and endpoint claims for Link and router members.

use crate::plane::DigitWord;
use crate::stages::hosted::device::{PortLinkColumn, PortLinkNativePart, PortLinkWord};
use crate::stages::hosted::SharedFold;
use crate::stages::router::cycles::straddle::StraddleCodes;
use binary_jolt_arith::{BitLinearMap, BitsRow};
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_kernels::source::trace::TraceView;
use jolt_field::{Accumulator, F128Accumulator, One, Zero, F128};
use rayon::prelude::*;
use std::sync::{Arc, OnceLock};

/// Native words use the same bit point and cycle challenges in every link member.
/// Keep a shared successor only for that challenge; independently driven kernels
/// with another challenge get their own table instead of reusing the cached fold.
#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) struct LinkDense {
    table: LinkTable,
    next: OnceLock<(F128, Arc<LinkDense>)>,
}

pub(crate) trait LinkNativeTrace: Send + Sync {
    fn column(&self, column: usize) -> &[u64];
    /// The packed variant selector of the row that `cycle` fetched.
    fn selector(&self, cycle: usize) -> u64;
    /// Bytecode word `column` of the row that `cycle` fetched.
    fn fetched(&self, column: usize, cycle: usize) -> u64;
    /// The RAM address `(ram_index << 3) ^ (pos & 7)` of `cycle`.
    fn ram_address(&self, cycle: usize) -> u64;
}

impl<D: DigitWord> LinkNativeTrace for TraceView<D> {
    fn column(&self, column: usize) -> &[u64] {
        self.as_slice().word_column(column)
    }

    fn selector(&self, cycle: usize) -> u64 {
        let trace = self.as_slice();
        let fields = trace.fields();
        fields.read(fields.fields().variant(), trace.digits()[cycle])
    }

    fn fetched(&self, column: usize, cycle: usize) -> u64 {
        let trace = self.as_slice();
        let fields = trace.fields();
        let index = fields.read(fields.fields().bytecode_index(), trace.digits()[cycle]);
        self.bytecode()
            .word_buffer(column)
            .map_or(0, |words| words[index as usize])
    }

    fn ram_address(&self, cycle: usize) -> u64 {
        let trace = self.as_slice();
        trace.fields().ram_address(trace.digits()[cycle])
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
pub(crate) enum LinkNativeSource {
    Trace {
        // This Arc aliases the proof state's external replay owner.
        #[cfg_attr(feature = "allocative", allocative(skip))]
        trace: Arc<dyn LinkNativeTrace>,
        column: usize,
    },
    Increment {
        bits: Arc<[BitsRow]>,
        // The replay owner retains this same immutable layout.
        #[cfg_attr(feature = "allocative", allocative(skip))]
        layout: Arc<TraceLayout>,
    },
    /// A bytecode word of each cycle's fetched row.
    Bytecode {
        // This Arc aliases the proof state's external replay owner.
        #[cfg_attr(feature = "allocative", allocative(skip))]
        trace: Arc<dyn LinkNativeTrace>,
        column: usize,
    },
    /// Each cycle's RAM address.
    Address {
        // This Arc aliases the proof state's external replay owner.
        #[cfg_attr(feature = "allocative", allocative(skip))]
        trace: Arc<dyn LinkNativeTrace>,
    },
    /// The straddle code of each cycle's fetched variant.
    Code {
        // This Arc aliases the proof state's external replay owner.
        #[cfg_attr(feature = "allocative", allocative(skip))]
        trace: Arc<dyn LinkNativeTrace>,
        // One inline entry per variant selector, holding no heap.
        #[cfg_attr(feature = "allocative", allocative(skip))]
        codes: StraddleCodes,
    },
}

impl LinkNativeSource {
    fn device_word(&self) -> PortLinkWord {
        match self {
            Self::Trace { column, .. } => PortLinkWord::Trace(*column),
            Self::Increment { .. } => PortLinkWord::Increment,
            Self::Bytecode { column, .. } => PortLinkWord::Bytecode(*column),
            Self::Address { .. } => PortLinkWord::Address,
            Self::Code { .. } => PortLinkWord::Code,
        }
    }

    pub(crate) fn at(&self, row: usize) -> u64 {
        match self {
            Self::Trace { trace, column } => trace.column(*column)[row],
            Self::Increment { bits, layout } => layout.layout().inc(&bits[row]),
            Self::Bytecode { trace, column } => trace.fetched(*column, row),
            Self::Address { trace } => trace.ram_address(row),
            Self::Code { trace, codes } => codes.code(trace.selector(row)),
        }
    }

    fn materialize(&self, maps: &[LinkLinearMap], cycles: usize) -> Vec<F128> {
        match self {
            Self::Trace { trace, column } => trace
                .column(*column)
                .par_chunks_exact(maps.len())
                .map(|words| {
                    words
                        .iter()
                        .zip(maps)
                        .map(|(&word, map)| map.evaluate(word))
                        .sum()
                })
                .collect(),
            Self::Increment { bits, layout } => bits[..cycles]
                .par_chunks_exact(maps.len())
                .map(|rows| {
                    rows.iter()
                        .zip(maps)
                        .map(|(row, map)| map.evaluate(layout.layout().inc(row)))
                        .sum()
                })
                .collect(),
            Self::Bytecode { .. } | Self::Address { .. } | Self::Code { .. } => (0..cycles
                / maps.len())
                .into_par_iter()
                .map(|row| {
                    maps.iter()
                        .enumerate()
                        .map(|(offset, map)| map.evaluate(self.at(row * maps.len() + offset)))
                        .sum()
                })
                .collect(),
        }
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct LinkLinearMap {
    coefficient: F128,
    // The byte tables are inline and own no heap.
    #[cfg_attr(feature = "allocative", allocative(skip))]
    map: BitLinearMap<F128>,
}

impl LinkLinearMap {
    #[inline]
    fn evaluate(&self, word: u64) -> F128 {
        if word == 0 {
            F128::zero()
        } else {
            self.map.evaluate(word)
        }
    }

    fn new(weights: &[F128; 64], coefficient: F128) -> Self {
        Self {
            coefficient,
            map: BitLinearMap::new(&if coefficient == F128::zero() {
                [F128::zero(); 64]
            } else if coefficient == F128::one() {
                *weights
            } else {
                weights.map(|weight| weight * coefficient)
            }),
        }
    }
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
struct NativePart {
    table: Arc<LinkDense>,
    coefficient: F128,
    source: Arc<LinkNativeSource>,
    weights: Arc<[F128; 64]>,
    maps: Vec<LinkLinearMap>,
}

#[cfg_attr(feature = "allocative", derive(allocative::Allocative))]
enum LinkTable {
    // Each map absorbs one prefix equality weight into its bit weights. The
    // second bind materializes T/4 rows, avoiding full-T field lifts and folds.
    #[cfg_attr(
        not(test),
        expect(
            dead_code,
            reason = "only the standalone port fold oracle builds a native input"
        )
    )]
    Native {
        source: Arc<LinkNativeSource>,
        weights: Arc<[F128; 64]>,
        maps: Vec<LinkLinearMap>,
        cycles: usize,
    },
    Dense(Vec<F128>),
    NativeSum {
        parts: Vec<NativePart>,
        cycles: usize,
    },
}

/// A fused column as a linear combination of shared native word lifts.
pub struct PortLinkNativeSum<'a>(&'a [NativePart]);

impl PortLinkNativeSum<'_> {
    pub fn parts(&self) -> impl ExactSizeIterator<Item = (usize, PortLinkNativePart<'_>)> {
        self.0.iter().map(|part| {
            (
                Arc::as_ptr(&part.table).addr(),
                PortLinkNativePart {
                    word: part.source.device_word(),
                    bit_weights: &part.weights,
                    coefficient: part.coefficient,
                },
            )
        })
    }
}

impl LinkDense {
    pub(crate) fn device_view(&self) -> PortLinkColumn<'_> {
        let key = std::ptr::from_ref(self).addr();
        match &self.table {
            LinkTable::Dense(values) => PortLinkColumn::Dense { key, values },
            LinkTable::Native {
                source,
                weights,
                cycles,
                ..
            } => PortLinkColumn::Native {
                key,
                part: PortLinkNativePart {
                    word: source.device_word(),
                    bit_weights: weights,
                    coefficient: F128::one(),
                },
                cycles: *cycles,
            },
            LinkTable::NativeSum { parts, cycles } => PortLinkColumn::NativeSum {
                key,
                parts: PortLinkNativeSum(parts),
                cycles: *cycles,
            },
        }
    }

    #[cfg(any(test, feature = "test-utils"))]
    pub(crate) fn new(values: Vec<F128>) -> Self {
        Self {
            table: LinkTable::Dense(values),
            next: OnceLock::new(),
        }
    }

    #[cfg(test)]
    pub(crate) fn native(
        source: LinkNativeSource,
        weights: Arc<[F128; 64]>,
        cycles: usize,
    ) -> Self {
        let map = LinkLinearMap::new(&weights, F128::one());
        if cycles < 4 {
            return Self::new(
                (0..cycles)
                    .map(|row| map.evaluate(source.at(row)))
                    .collect(),
            );
        }
        Self {
            table: LinkTable::Native {
                source: Arc::new(source),
                weights,
                maps: vec![map],
                cycles,
            },
            next: OnceLock::new(),
        }
    }

    pub(crate) fn combine(terms: &[(F128, Arc<Self>)]) -> Option<Self> {
        let mut parts = Vec::new();
        let mut length = None;
        for (coefficient, table) in terms {
            let LinkTable::Native {
                source,
                weights,
                maps,
                cycles,
            } = &table.table
            else {
                return None;
            };
            if maps.len() != 1 || length.is_some_and(|old| old != *cycles) {
                return None;
            }
            length = Some(*cycles);
            parts.push(NativePart {
                table: Arc::clone(table),
                coefficient: *coefficient,
                source: Arc::clone(source),
                weights: Arc::clone(weights),
                maps: vec![LinkLinearMap::new(weights, *coefficient)],
            });
        }
        Some(Self {
            table: LinkTable::NativeSum {
                parts,
                cycles: length?,
            },
            next: OnceLock::new(),
        })
    }

    pub(crate) fn at(&self, row: usize) -> F128 {
        match &self.table {
            LinkTable::NativeSum { parts, .. } => parts
                .iter()
                .map(|part| {
                    part.maps
                        .iter()
                        .enumerate()
                        .map(|(offset, map)| {
                            map.evaluate(part.source.at(row * part.maps.len() + offset))
                        })
                        .sum::<F128>()
                })
                .sum(),
            LinkTable::Dense(values) => values[row],
            LinkTable::Native { source, maps, .. } => maps
                .iter()
                .enumerate()
                .map(|(offset, map)| map.evaluate(source.at(row * maps.len() + offset)))
                .sum(),
        }
    }

    fn fold(&self, challenge: F128) -> Arc<Self> {
        let table = match &self.table {
            LinkTable::NativeSum { parts, cycles } => {
                let width = 2 * parts.first().map_or(1, |part| part.maps.len());
                if width == 4 {
                    let folded: Vec<_> = parts
                        .iter()
                        .map(|part| (part.coefficient, part.table.bind(challenge)))
                        .collect();
                    let dense: Option<Vec<_>> = folded
                        .iter()
                        .map(|(coefficient, table)| {
                            if let LinkTable::Dense(values) = &table.table {
                                Some((*coefficient, values.as_slice()))
                            } else {
                                None
                            }
                        })
                        .collect();
                    LinkTable::Dense(
                        (0..cycles / width)
                            .into_par_iter()
                            .map(|row| {
                                let mut sum = F128Accumulator::default();
                                if let Some(dense) = &dense {
                                    for &(coefficient, values) in dense {
                                        let value = values[row];
                                        if value != F128::zero() {
                                            sum.fmadd(coefficient, value);
                                        }
                                    }
                                } else {
                                    for (coefficient, table) in &folded {
                                        let value = table.at(row);
                                        if value != F128::zero() {
                                            sum.fmadd(*coefficient, value);
                                        }
                                    }
                                }
                                sum.reduce()
                            })
                            .collect(),
                    )
                } else {
                    let parts: Vec<_> = parts
                        .iter()
                        .map(|part| NativePart {
                            table: part.table.bind(challenge),
                            coefficient: part.coefficient,
                            source: Arc::clone(&part.source),
                            weights: Arc::clone(&part.weights),
                            maps: [F128::one() + challenge, challenge]
                                .into_iter()
                                .flat_map(|factor| {
                                    part.maps.iter().map(move |map| {
                                        LinkLinearMap::new(&part.weights, factor * map.coefficient)
                                    })
                                })
                                .collect(),
                        })
                        .collect();
                    LinkTable::NativeSum {
                        parts,
                        cycles: *cycles,
                    }
                }
            }
            LinkTable::Dense(values) => LinkTable::Dense(
                values
                    .par_chunks_exact(2)
                    .map(|pair| {
                        let slope = pair[0] + pair[1];
                        if slope == F128::zero() {
                            pair[0]
                        } else {
                            pair[0] + challenge * slope
                        }
                    })
                    .collect(),
            ),
            LinkTable::Native {
                source,
                weights,
                maps,
                cycles,
            } => {
                let maps: Vec<_> = [F128::one() + challenge, challenge]
                    .into_iter()
                    .flat_map(|factor| {
                        maps.iter()
                            .map(move |map| LinkLinearMap::new(weights, factor * map.coefficient))
                    })
                    .collect();
                if maps.len() == 4 {
                    LinkTable::Dense(source.materialize(&maps, *cycles))
                } else {
                    LinkTable::Native {
                        source: Arc::clone(source),
                        weights: Arc::clone(weights),
                        maps,
                        cycles: *cycles,
                    }
                }
            }
        };
        Arc::new(Self {
            table,
            next: OnceLock::new(),
        })
    }

    pub(crate) fn needs_source_folds(&self) -> bool {
        matches!(self.table, LinkTable::NativeSum { .. })
    }

    pub(crate) fn bind(&self, challenge: F128) -> Arc<Self> {
        if let Some((cached, next)) = self.next.get() {
            if *cached == challenge {
                Arc::clone(next)
            } else {
                self.fold(challenge)
            }
        } else {
            // A parallel scheduler must not block Rayon workers on an initializer
            // that itself needs the pool. Concurrent misses may compute twice.
            let next = self.fold(challenge);
            let _ = self.next.set((challenge, Arc::clone(&next)));
            next
        }
    }
}

impl SharedFold for LinkDense {
    fn fold(&self, challenge: F128) {
        let _ = self.bind(challenge);
    }
}
