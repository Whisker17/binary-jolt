use crate::device::telemetry::{self, DeviceTelemetry, Producer, Stage};
use crate::device::ExpandedTrace;
use binary_jolt_arith::integer::placement::RecordPlacement;
use binary_jolt_prover::bitz::witness::WitnessError;
use binary_jolt_prover::plane::BinaryJoltWitness;
use binary_jolt_verifier::bitz::bridge::weights::Omega;
use binary_jolt_verifier::bitz::leaves::PieceClass;
use jolt_field::F128;
use thiserror::Error;

mod witness;
use self::witness::NativeLayout;
use super::binding::PlacedLayout;
#[cfg(all(test, feature = "test-utils", not(feature = "cuda")))]
use super::{binding::Descriptors, CompactSource};
use crate::bitz::aux_reduce::records_projection::RecordProjectionError;
use crate::device::{DeviceTable, GpuError, PlanError, ProofContext, Shape, TableId, BITZ_FRONT};

use super::{
    check_trace_domain, Coefficients, CompactError, CompactLayout, IntegerLayout, PayloadLayout,
    Prepared, ProofPrime, Recipes, RecordMetadata,
};

#[derive(Debug, Error)]
pub(crate) enum RecordError {
    #[error(transparent)]
    Compact(#[from] CompactError),
    #[error(transparent)]
    Gpu(#[from] GpuError),
    #[error(transparent)]
    Plan(#[from] PlanError),
    #[error(transparent)]
    Witness(#[from] WitnessError),
    #[error(transparent)]
    Projection(#[from] RecordProjectionError),
}

#[derive(Debug)]
pub(crate) struct FoldedRecordLayout {
    layout: IntegerLayout,
    rows: PayloadLayout,
    native: NativeLayout,
    pub(crate) compact: CompactLayout,
    staging: Option<Staging>,
    pub(super) placed: Option<Box<PlacedLayout>>,
    pub(crate) equation_count: usize,
    pub(crate) bank_words: [usize; 2],
}

#[derive(Debug)]
struct Staging {
    tables: [TableId<F128>; 5],
    metadata_fields: [usize; 4],
}

pub(crate) struct FoldedRecords {
    pub(crate) raw: DeviceTable<F128>,
    pub(crate) payload: DeviceTable<F128>,
    pub(crate) classes: DeviceTable<F128>,
    pub(crate) equations: DeviceTable<F128>,
    pub(crate) terms: DeviceTable<F128>,
    pub(crate) rectangles: DeviceTable<F128>,
}

impl FoldedRecordLayout {
    pub(crate) fn declare(shape: &mut Shape, layout: &IntegerLayout) -> Result<Self, RecordError> {
        let rows = PayloadLayout::new(layout)?;
        let sizing = Prepared::prepare(
            Coefficients::Device(&mut Recipes::default()),
            layout,
            &rows,
            (),
            None,
        )?;
        let mut table = |words: usize| shape.table(words.max(1), BITZ_FRONT..=BITZ_FRONT);
        let metadata_fields = [
            &sizing.classes,
            &sizing.equations,
            &sizing.terms,
            &sizing.rectangles,
        ]
        .map(|words| words.len().div_ceil(2));
        let [classes, equations, terms, rectangles] = metadata_fields;
        Ok(Self {
            layout: layout.clone(),
            placed: None,
            staging: Some(Staging {
                metadata_fields,
                tables: [
                    table(rows.bytes.div_ceil(16))?,
                    table(classes)?,
                    table(equations)?,
                    table(terms)?,
                    table(rectangles)?,
                ],
            }),
            native: NativeLayout::declare(shape, layout, &rows, None)?,
            rows,
            compact: sizing.layout,
            equation_count: sizing.equation_count,
            bank_words: sizing.bank_words,
        })
    }

    pub(crate) fn declare_placed(
        shape: &mut Shape,
        metadata: &RecordMetadata,
        split_pieces: usize,
    ) -> Result<Self, RecordError> {
        let layout = metadata.layout();
        let rows =
            PayloadLayout::from_counts(layout.m_blocks().map(|(op, block)| (op, block.records)))?;
        let mut result = Self {
            layout: layout.clone(),
            staging: None,
            placed: None,
            native: NativeLayout::declare(shape, layout, &rows, Some(split_pieces))?,
            rows,
            compact: CompactLayout::new(layout)?,
            equation_count: metadata.equation_count(),
            bank_words: metadata.bank_words(),
        };
        let trace_rows = 1u64
            .checked_shl(shape.log_t())
            .ok_or(CompactError::Overflow)?;
        result.placed = Some(Box::new(PlacedLayout::new(
            shape,
            metadata,
            result.placed_slab_fields(trace_rows)?,
            trace_rows,
        )?));
        Ok(result)
    }

    pub(crate) fn bind_split(
        &self,
        ctx: &ProofContext,
    ) -> Result<[DeviceTable<F128>; 4], RecordError> {
        if self.placed.is_none() {
            return Err(CompactError::Binding.into());
        }
        self.native.bind_split(ctx)
    }

    pub(crate) fn stage(
        &self,
        ctx: &ProofContext,
        fq: &ProofPrime<'_>,
        placement: &RecordPlacement,
        witness: &BinaryJoltWitness,
        expanded: Option<&ExpandedTrace>,
    ) -> Result<FoldedRecords, RecordError> {
        check_trace_domain(1_u64 << placement.log_t())?;
        let staging = self.staging.as_ref().ok_or(CompactError::Binding)?;
        let prepared = Prepared::with_payload(fq, &self.layout, &self.rows, ())?;
        let [payload, classes, equations, terms, rectangles] = staging.tables;
        let upload = |id, data: &[u64]| DeviceTable::from_host(ctx, id, &pack_words(data));
        let payload = ctx.reserve(payload, self.rows.bytes / size_of::<F128>())?;
        let raw = telemetry::child(Stage::Bitz, Producer::WitnessPayload, || {
            let before = DeviceTelemetry::local();
            let raw = tracing::info_span!("bitz.witness.payload").in_scope(|| {
                self.native
                    .pack(ctx, &self.rows, witness, expanded, placement, &payload)
            })?;
            let work = DeviceTelemetry::local().since(before);
            if expanded.is_some()
                && (work.launches == 0 || work.h2d_bytes != 0 || work.d2h_bytes != 0)
            {
                return Err(RecordError::Compact(CompactError::Shape));
            }
            Ok(raw)
        })?;
        telemetry::child(Stage::Bitz, Producer::WitnessMetadata, || {
            let _span = tracing::info_span!("bitz.witness.metadata").entered();
            let before = DeviceTelemetry::local();
            let records = FoldedRecords {
                raw,
                payload,
                classes: upload(classes, &prepared.classes)?,
                equations: upload(equations, &prepared.equations)?,
                terms: upload(terms, &prepared.terms)?,
                rectangles: upload(rectangles, &prepared.rectangles)?,
            };
            let work = DeviceTelemetry::local().since(before);
            let planned = staging.metadata_fields.iter().sum::<usize>() * size_of::<F128>();
            if expanded.is_some() && (work.h2d_bytes != planned as u64 || work.d2h_bytes != 0) {
                return Err(CompactError::Shape.into());
            }
            Ok(records)
        })
    }

    pub(crate) fn splits(
        &self,
        records: &FoldedRecords,
        jobs: &[(PieceClass, &Omega)],
    ) -> Result<Vec<F128>, RecordError> {
        self.native.splits(&self.rows, records, jobs)
    }
}

pub(super) fn pack_words(words: &[u64]) -> Vec<F128> {
    words
        .chunks(2)
        .map(|pair| {
            let (lo, rest) = pair.split_first().unwrap_or((&0, &[]));
            F128::from_raw(u128::from(*lo) | u128::from(rest.first().copied().unwrap_or(0)) << 64)
        })
        .collect()
}

#[cfg(all(test, feature = "test-utils", not(feature = "cuda")))]
impl FoldedRecordLayout {
    pub(crate) fn fixture_payloads(
        &self,
        ctx: &ProofContext,
        source: CompactSource,
    ) -> Result<Descriptors<'static>, RecordError> {
        use crate::bitz::compact::folded::tests::SOURCE;
        self.prepare_placed(ctx, source, 1, |primary, secondary, _, _| {
            for writer in [Some(primary), secondary].into_iter().flatten() {
                let fields = vec![F128::default(); writer.capacity()];
                writer.write_payload(ctx, SOURCE, &fields)?;
            }
            Ok(())
        })
        .map(|(tables, _, _, _)| tables)
    }
}

#[cfg(all(test, feature = "test-utils", not(feature = "cuda")))]
mod tests {
    use super::*;
    use crate::bitz::aux_reduce::records_projection::{folded_view, split_catalogue};
    use crate::bitz::compact::folded::tests::{layout_for, B, SOURCE};
    use binary_jolt_arith::integer::MOpcode;
    use binary_jolt_integer::Modulus;
    use binary_jolt_verifier::bitz::bridge::weights::MAX_TERMS;
    use binary_jolt_verifier::bitz::piop::RecordCounts;
    use binary_jolt_verifier::bitz::plan::plan_bigint_records;
    use binary_jolt_verifier::bitz::prepared::PinnedArithmetic;
    use std::error::Error;

    // keep: (b) the placed writer retains all replies across packet boundaries.
    #[test]
    fn placed_split_capacity_covers_all_classes() -> Result<(), Box<dyn Error>> {
        let wide = [1; 10];
        let mut m = RecordCounts::default();
        m[MOpcode::MUL as usize] = 3;
        let plan = plan_bigint_records(&m, &wide, 16)?.ok_or(CompactError::Shape)?;
        let integer = IntegerLayout::from_bigint_plan(&m, &wide, &plan.layout)?;
        let pinned = PinnedArithmetic::from_layout(integer, plan)?;
        let (_, pieces) = split_catalogue(&pinned.layout, &pinned.plan)?;
        assert_eq!(pieces, pinned.leaves.combined_classes.len());
        assert!(pieces > MAX_TERMS);
        let metadata = Modulus::new((1 << 118) - 5)?
            .with_proof_prime(|fq| RecordMetadata::new(&fq, &pinned.layout))?;
        let mut shape = Shape::new(16, 1, Vec::new());
        assert!(FoldedRecordLayout::declare_placed(&mut shape, &metadata, 0).is_err());
        let layout = FoldedRecordLayout::declare_placed(&mut shape, &metadata, pieces)?;
        let ctx = ProofContext::unsubmitted(&shape)?;
        let [_, _, _, replies] = layout.bind_split(&ctx)?;
        assert_eq!(replies.len(), pieces);
        Ok(())
    }

    // keep: (e) X-only uses the primary lease and mixed layouts require a matching M placement.
    #[test]
    fn placed_records_check_generation_and_route() -> Result<(), Box<dyn Error>> {
        Modulus::new((1 << 118) - 5)?.with_proof_prime(|fq| {
            for m in [0, 3] {
                let metadata = RecordMetadata::new(&fq, &layout_for(&B, m))?;
                let mut shape = Shape::new(16, 1, Vec::new());
                let arena = metadata.declare_binding(&mut shape, 0)?;
                let mut counts = RecordCounts::default();
                counts[MOpcode::MUL as usize] = m;
                let plan = plan_bigint_records(&counts, &B, 16)?.ok_or(CompactError::Shape)?;
                let (_, pieces) = split_catalogue(metadata.layout(), &plan)?;
                let layout = FoldedRecordLayout::declare_placed(&mut shape, &metadata, pieces)?;
                let ctx = ProofContext::backed(&shape)?;
                let wrong =
                    layout.prepare_placed::<RecordError>(&ctx, SOURCE, 1, |primary, _, _, _| {
                        if m != 0 {
                            let fields = vec![F128::default(); primary.capacity()];
                            primary.write_payload(&ctx, SOURCE, &fields)?;
                        }
                        Ok(())
                    });
                assert!(matches!(
                    wrong,
                    Err(RecordError::Compact(CompactError::Identity))
                ));
                let slabs = arena.initialize(&ctx, SOURCE, &metadata, |_, _| Ok(()))?;
                let bound = arena.unsubmitted(&metadata, &ctx, &fq, SOURCE, slabs)?;
                let tables = bound.tables(SOURCE)?;
                let bind = |source, placed: Option<&DeviceTable<F128>>| {
                    let input = bound.tables(source)?;
                    input.validate(&metadata, &fq, &ctx)?;
                    folded_view(
                        input,
                        placed,
                        metadata.layout().has_m_blocks(),
                        layout.compact.rectangles.len(),
                    )
                };
                assert!(bind(CompactSource { epoch: 2, ..SOURCE }, None).is_err());
                if m != 0 {
                    assert!(matches!(bind(SOURCE, None), Err(CompactError::Binding)));
                    assert!(bind(SOURCE, Some(tables.primary()[1])).is_err());
                }
                assert!(layout.staging.is_none());
                let (view, leases) = bind(SOURCE, (m != 0).then_some(tables.primary()[0]))?;
                assert_eq!(view.p[0], tables.primary()[0].device().addr() as u64);
                assert_eq!(
                    view.p[3],
                    tables.secondary().map_or(0, |t| t.device().addr() as u64)
                );
                assert_eq!(leases.len(), 3 + usize::from(m != 0));
            }
            Ok(())
        })
    }
}
