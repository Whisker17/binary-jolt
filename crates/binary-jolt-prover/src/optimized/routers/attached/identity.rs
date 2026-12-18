//! Exact CPU source and ordered-read identities shared by router backends.

use super::*;
use crate::bitz::bridge::sources::NativeRead;
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SourceIdentity {
    NativeWord(usize),
    NativeAffine(NativeAffine),
    Independent { slot: usize, shape: SourceShape },
}

#[derive(Clone)]
pub(crate) struct CycleIdentityPlan {
    pub(super) sources: Vec<SourceIdentity>,
    pub(super) reads: ReadExtraction,
}

impl CycleIdentityPlan {
    pub(crate) fn new<D: DigitWord>(
        reads: ReadColumns,
        sources: &[SourceColumn],
        trace: &TraceView<D>,
    ) -> Result<Self, KernelError<F128>> {
        let identities: Vec<_> = sources
            .iter()
            .enumerate()
            .map(|(slot, source)| {
                if source.values.len() != trace.cycles() {
                    return Err(KernelError::InvariantViolation {
                        reason: "attached source domain mismatch",
                    });
                }
                let native = NativeKind::source_word(source.source)
                    .filter(|&word| source.values.native_for(NativeKind::Word(word), trace));
                Ok(if let Some(word) = native {
                    SourceIdentity::NativeWord(word)
                } else if let Some(relation) = source.values.native_affine(source.source, trace) {
                    SourceIdentity::NativeAffine(relation)
                } else {
                    SourceIdentity::Independent {
                        slot,
                        shape: source.source.shape(),
                    }
                })
            })
            .collect::<Result<_, _>>()?;
        let reads = ReadExtraction::with_sources(reads, sources, &identities, trace)?;
        Ok(Self {
            sources: identities,
            reads,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ReadEndpoint {
    Folded(usize),
    Functional(usize),
    Affine {
        source: usize,
        relation: NativeAffine,
    },
}

#[derive(Clone)]
pub(super) struct ReadExtraction {
    pub(super) columns: Vec<ReadColumn>,
    pub(super) endpoints: Vec<ReadEndpoint>,
}

impl ReadExtraction {
    #[cfg(all(test, feature = "test-utils"))]
    pub(super) fn new<D: DigitWord>(
        reads: ReadColumns,
        sources: &[SourceColumn],
        trace: &TraceView<D>,
    ) -> Result<Self, KernelError<F128>> {
        Ok(CycleIdentityPlan::new(reads, sources, trace)?.reads)
    }

    fn with_sources<D: DigitWord>(
        reads: ReadColumns,
        sources: &[SourceColumn],
        identities: &[SourceIdentity],
        trace: &TraceView<D>,
    ) -> Result<Self, KernelError<F128>> {
        let mut affine = HashMap::new();
        let mut bits = HashMap::new();
        for (slot, (source, identity)) in sources.iter().zip(identities).enumerate() {
            if let SourceIdentity::NativeAffine(relation) = *identity {
                let _ = affine
                    .entry(NativeRead::new(relation.read()))
                    .or_insert((slot, relation));
            } else if source.source.shape() == SourceShape::Scalar {
                if let Some(bit) = source.values.native_bit() {
                    let _ = bits.entry(bit).or_insert(slot);
                }
            }
        }
        let mut columns = Vec::new();
        let unique: Vec<_> = reads
            .columns
            .into_iter()
            .map(|column| {
                if column.values.len() != trace.cycles() {
                    return Err(KernelError::InvariantViolation {
                        reason: "attached read domain mismatch",
                    });
                }
                if matches!(column.read, Read::Column(index) if index >= trace.layout().layout().witness_columns()) {
                    return Err(KernelError::InvariantViolation {
                        reason: "attached read column leaves the witness layout",
                    });
                }
                let endpoint = affine.get(&NativeRead::new(column.read))
                    .filter(|(_, relation)| column.values.native_for(relation.read_kind(), trace))
                    .map(|&(source, relation)| ReadEndpoint::Affine { source, relation })
                    .or_else(|| {
                        let bit = column.values.native_bit()?;
                        if column.read != Read::Column(bit.column) { return None; }
                        bits.get(&bit).copied().map(ReadEndpoint::Folded)
                    });
                Ok(endpoint.unwrap_or_else(|| {
                    let index = columns.len();
                    columns.push(column);
                    ReadEndpoint::Functional(index)
                }))
            })
            .collect::<Result<_, KernelError<F128>>>()?;
        let endpoints = reads
            .order
            .into_iter()
            .map(|index| {
                unique
                    .get(index)
                    .copied()
                    .ok_or(KernelError::InvariantViolation {
                        reason: "attached read output index leaves the registered columns",
                    })
            })
            .collect::<Result<_, _>>()?;
        Ok(Self { columns, endpoints })
    }

    pub(super) fn output(
        &self,
        folded: &[F128],
        functional: &[F128],
        native: &[(usize, F128)],
    ) -> Result<Vec<F128>, SumcheckError<F128>> {
        let mut words = [None; TraceLayout::TRACE_WORDS + TraceLayout::DELAYED_WORDS];
        for &(word, value) in native {
            if let Some(slot) = words.get_mut(word) {
                let _ = slot.get_or_insert(value);
            }
        }
        self.endpoints
            .iter()
            .map(|endpoint| {
                let value = match *endpoint {
                    ReadEndpoint::Folded(slot) => folded.get(slot).copied(),
                    ReadEndpoint::Functional(index) => functional.get(index).copied(),
                    ReadEndpoint::Affine { source, relation } => folded
                        .get(source)
                        .copied()
                        .zip(words.get(relation.native_word()).copied().flatten())
                        .map(|(source, native)| relation.solve_read(source, native)),
                };
                value.ok_or(SumcheckError::MissingEvaluationSource {
                    kind: "attached read endpoint",
                })
            })
            .collect()
    }
}
