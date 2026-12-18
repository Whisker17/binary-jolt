use super::super::{CompactClassInput, PackedBigintClassInput};
use super::{CompactError, RecordMetadata};

impl RecordMetadata {
    pub(crate) fn pack_fixture(
        &self,
        m: &[CompactClassInput<'_>],
        x: &[PackedBigintClassInput<'_>],
    ) -> Result<(Vec<u8>, Option<Vec<u8>>), CompactError> {
        let primary = self.rows.pack(1 << 16, m)?;
        match &self.wide {
            Some(wide) if primary.is_empty() => Ok((wide.pack(1 << 16, x)?, None)),
            Some(wide) => Ok((primary, Some(wide.pack(1 << 16, x)?))),
            None if x.is_empty() => Ok((primary, None)),
            None => Err(CompactError::Shape),
        }
    }
}

#[cfg(not(feature = "cuda"))]
mod leases {
    use super::super::super::{binding::PayloadWriter, CompactSource, RecordError};
    use super::super::{IntegerLayout, ProofContext};
    use super::{CompactError, PackedBigintClassInput, RecordMetadata};
    use crate::bitz::compact::folded::tests::{layout_for, A, B, SOURCE};
    use crate::device::{GpuError, OpError, Shape, BITZ_FRONT};
    use binary_jolt_integer::Modulus;
    use jolt_field::F128;
    use std::error::Error;
    use RecordError::Compact;

    const CURRENT: CompactSource = CompactSource { epoch: 2, ..SOURCE };

    // keep: (b) a new stride needs repacking and matching leases even with spare capacity.
    #[test]
    fn binding_requires_the_populated_layout_before_reusing_capacity() -> Result<(), Box<dyn Error>>
    {
        Modulus::new((1 << 118) - 5)?.with_proof_prime(|fq| {
            let seven = RecordMetadata::new(&fq, &IntegerLayout::new_bigint(7)?)?;
            let five = RecordMetadata::new(&fq, &IntegerLayout::new_bigint(5)?)?;
            let mut shape = Shape::new(16, 1, Vec::new());
            // P1 splits five ranks into more rectangles than seven. Reserve the
            // five-rank descriptors and enough payload for either stride.
            assert!(five.rectangles.len() > seven.rectangles.len());
            let spare =
                seven.payload_lengths().0.div_ceil(16) - five.payload_lengths().0.div_ceil(16);
            let arena = five.declare_binding(&mut shape, spare)?;
            let other = five.declare_binding(&mut shape, spare)?;
            let small = shape.table(1, BITZ_FRONT..=BITZ_FRONT)?;
            let ctx = ProofContext::unsubmitted(&shape)?;
            for (declaration, owner) in [(&other, CURRENT), (&arena, SOURCE)] {
                let payload = declaration.initialize(&ctx, owner, &five, |_, _| Ok(()))?;
                let bound = arena.unsubmitted(&five, &ctx, &fq, CURRENT, payload);
                assert!(matches!(bound, Err(Compact(CompactError::Identity))));
            }
            let layout = seven.layout();
            let (class, _) = layout.bigint_blocks().next().ok_or("missing class")?;
            let records = (1..=7)
                .map(|i| class.encode_mulmod_words(&[i, 0, 0, 0], &[2, 0, 0, 0]))
                .collect::<Result<Vec<_>, _>>()?;
            let rows: Vec<_> = records.iter().map(|r| r.logical_words()).collect();
            let cycles = [0, 1, 2, 3, 4, 5, 6];
            // The unsubmitted arena has addresses only. Model the slab on the host.
            let mut slab = vec![0xa5; seven.payload_lengths().0.next_multiple_of(16)];
            let mut populate = |live: &RecordMetadata, n: usize| {
                let input = PackedBigintClassInput {
                    ordinal: class.ordinal(),
                    rows: &rows[..n],
                    cycles: &cycles[..n],
                };
                arena.initialize(&ctx, SOURCE, live, |writer, secondary| {
                    assert!(secondary.is_none());
                    assert_eq!(writer.capacity() * 16, slab.len());
                    let (packed, _) = live.pack_fixture(&[], &[input])?;
                    slab[..packed.len()].copy_from_slice(&packed);
                    assert_eq!(slab[8 * n..8 * n + 8], rows[0][1].to_le_bytes());
                    Ok(())
                })
            };
            let wrong = arena.unsubmitted(&five, &ctx, &fq, SOURCE, populate(&seven, 7)?);
            assert!(matches!(wrong, Err(Compact(CompactError::Binding))));
            let bound = arena.unsubmitted(&five, &ctx, &fq, SOURCE, populate(&five, 5)?)?;
            let tables = bound.tables(SOURCE)?;
            tables.validate(&five, &fq, &ctx)?;
            assert!(tables.primary()[0].len() * 16 > five.payload_lengths().0);

            // Foreign, undersized and wrongly routed leases must fail before launch.
            let foreign = ProofContext::unsubmitted(&shape)?;
            let layout = tables.validate(&seven, &fq, &ctx);
            assert!(matches!(layout, Err(CompactError::Binding)));
            let context = tables.validate(&five, &fq, &foreign);
            assert!(matches!(context, Err(CompactError::Identity)));
            let prime = Modulus::new((1 << 117) - 1)?;
            let field = prime.with_proof_prime(|q| tables.validate(&five, &q, &ctx));
            assert!(matches!(field, Err(CompactError::Binding)));
            // Aliasing and insufficient capacity both return Shape. Keep the alias large enough.
            assert!(tables.terms.len() >= tables.classes.len());
            let mut alias = tables;
            alias.classes = tables.terms;
            let aliased = alias.validate(&five, &fq, &ctx);
            assert!(matches!(aliased, Err(CompactError::Shape)));

            let small = ctx.reserve(small, 1)?;
            let [mut short, mut extra] = [tables; 2];
            short.payload = &small;
            extra.wide_payload = Some(&small);
            for invalid in [short, extra] {
                let check = invalid.validate(&five, &fq, &ctx);
                assert!(matches!(check, Err(CompactError::Shape)));
            }
            Ok(())
        })
    }

    // keep: (b) The folded query and zerocheck reuse one arena across both span layouts.
    #[test]
    fn mixed_replay_fits_both_descriptor_sets() -> Result<(), Box<dyn Error>> {
        Modulus::new((1 << 118) - 5)?.with_proof_prime(|fq| {
            let a = RecordMetadata::new(&fq, &layout_for(&A, 3))?;
            let b = RecordMetadata::new(&fq, &layout_for(&B, 3))?;
            let mut shape = Shape::new(0, 1, Vec::new());
            let arena = a.declare_replay_binding(&mut shape, &b)?;
            let ctx = ProofContext::unsubmitted(&shape)?;
            for (source, meta) in [(SOURCE, &a), (CURRENT, &b)] {
                let payload = arena.initialize(&ctx, source, meta, |_, _| Ok(()))?;
                let bound = arena.unsubmitted(meta, &ctx, &fq, source, payload)?;
                bound.tables(source)?.validate(meta, &fq, &ctx)?;
            }
            Ok(())
        })
    }

    // keep: (b) 24 MUL and five MULMOD rows fit equal slabs. Reject swapped, unrelated or stale leases.
    #[test]
    fn rejects_equal_sized_payload_swap() -> Result<(), Box<dyn Error>> {
        Modulus::new((1 << 118) - 5)?.with_proof_prime(|fq| {
            let meta = RecordMetadata::new(&fq, &layout_for(&B, 24))?;
            let mut shape = Shape::new(16, 1, Vec::new());
            let arena = meta.declare_binding(&mut shape, 0)?;
            let other = shape.table(54, BITZ_FRONT..=BITZ_FRONT)?;
            let ctx = ProofContext::unsubmitted(&shape)?;
            let payload = arena.initialize(&ctx, CURRENT, &meta, |_, _| Ok(()))?;
            let bound = arena.unsubmitted(&meta, &ctx, &fq, CURRENT, payload)?;
            let other = ctx.reserve(other, 54)?.into_read_only();
            let tables = bound.tables(CURRENT)?;
            tables.validate(&meta, &fq, &ctx)?;
            let m = tables.primary()[0];
            let x = tables.secondary().ok_or("missing X payload")?;
            for (first, second) in [(x, m), (&other, x), (m, &other)] {
                let borrow = bound.borrow(CURRENT, first, Some(second));
                assert!(matches!(borrow, Err(CompactError::Identity)));
            }
            let mut unrelated = CURRENT;
            unrelated.source_id += 1;
            for stale in [SOURCE, unrelated] {
                assert!(matches!(bound.tables(stale), Err(CompactError::Identity)));
            }
            for slab in [m, x] {
                assert_eq!(slab.len() * 16, 864);
                let copy = slab.clone();
                assert!(copy.is_read_only());
                let write = copy.ctx.write_host(&copy, &[F128::default()]);
                assert!(matches!(write, Err(GpuError::Op(OpError::Taken { .. }))));
            }
            Ok(())
        })
    }

    // keep: (e) a loader cannot retain a writable alias after sealing.
    #[test]
    fn payload_writer_cannot_be_cloned() {
        trait Unique<Marker> {
            const UNIQUE: () = ();
        }
        impl<T> Unique<()> for T {}
        impl<T: Clone> Unique<u8> for T {}
        let () = <PayloadWriter<'_> as Unique<_>>::UNIQUE;
    }
}
