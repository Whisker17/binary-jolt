use super::folded::{pack_words, FoldedRecordLayout};
use super::{
    check_trace_domain, CompactError, CompactSource, RecordError, RecordMetadata, RecordTables,
};
#[cfg(all(test, feature = "cuda", feature = "test-utils"))]
use crate::bitz::compact::folded::lower;
use crate::device::schedule::bigint::{launch_payload_copy, BigintPayloadCopyArgs};
use crate::device::telemetry::{self, DeviceTelemetry, Producer, Stage};
use crate::device::{
    DeviceTable, Handle, ProofContext, RegionLease, Shape, Status, TableId, BITZ_FRONT,
    MEMORY_BYTECODE,
};
#[cfg(all(test, feature = "test-utils"))]
use binary_jolt_integer::ProofPrime;
#[cfg(all(test, feature = "test-utils"))]
use binary_jolt_verifier::bitz::piop::IntegerLayout;
use jolt_field::F128;
use std::ffi::c_void;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Family {
    M,
    X,
}

#[derive(Clone, Copy, Debug)]
struct PayloadSlot {
    #[cfg(all(test, feature = "test-utils"))]
    family: Family,
    id: TableId<F128>,
    words: usize,
}

// Only the allocator can issue a payload. Its read-only handle pins the
// allocation, so another generation cannot reuse its address while borrowed.
struct Payload {
    #[cfg(all(test, feature = "test-utils"))]
    slot: PayloadSlot,
    source: CompactSource,
    table: DeviceTable<F128>,
}

impl PayloadSlot {
    fn seal(self, source: CompactSource, table: DeviceTable<F128>) -> Payload {
        debug_assert_eq!(self.words, table.len());
        Payload {
            #[cfg(all(test, feature = "test-utils"))]
            slot: self,
            source,
            table: table.into_read_only(),
        }
    }

    #[cfg(all(test, feature = "test-utils"))]
    fn check(
        self,
        payload: &Payload,
        source: CompactSource,
        ctx: &ProofContext,
    ) -> Result<(), CompactError> {
        if payload.slot.id != self.id
            || payload.slot.family != self.family
            || payload.source != source
            || !ctx.same_context(&payload.table.ctx)
            || !payload.table.is_read_only()
        {
            return Err(CompactError::Identity);
        }
        Ok(())
    }
}

#[derive(Debug)]
pub(crate) struct BindingLayout {
    primary: PayloadSlot,
    secondary: Option<PayloadSlot>,
    tables: [TableId<F128>; 4],
    recipes: TableId<F128>,
}

#[derive(Debug)]
pub(super) struct PlacedLayout {
    binding: BindingLayout,
    templates: [Vec<F128>; 5],
    jobs: usize,
    trace_rows: u64,
}

impl PlacedLayout {
    pub(super) fn new(
        shape: &mut Shape,
        metadata: &RecordMetadata,
        minimum: usize,
        trace_rows: u64,
    ) -> Result<Self, RecordError> {
        let [classes, equations, terms, rectangles] = metadata.descriptors();
        let (recipe, jobs) = metadata.recipe();
        let templates = [classes, equations, terms, rectangles, recipe].map(pack_words);
        Ok(Self {
            binding: metadata.declare_slots(shape, 0, Some(minimum), metadata)?,
            templates,
            jobs,
            trace_rows,
        })
    }
}

impl FoldedRecordLayout {
    pub(crate) fn placed_capacities(&self) -> Result<(usize, Option<usize>), RecordError> {
        let layout = self
            .placed
            .as_ref()
            .ok_or(RecordError::Compact(CompactError::Binding))?;
        Ok((
            layout.binding.primary.words,
            layout.binding.secondary.map(|slot| slot.words),
        ))
    }

    // Only shape-sized templates cross the host boundary. The replay writer
    // scatters both payloads, including the cycle references and placed advice.
    pub(crate) fn prepare_placed<E: From<RecordError>>(
        &self,
        ctx: &ProofContext,
        source: CompactSource,
        ticket: u64,
        scatter: impl FnOnce(
            PayloadWriter<'_>,
            Option<PayloadWriter<'_>>,
            &[Vec<F128>; 5],
            usize,
        ) -> Result<(), E>,
    ) -> Result<
        (
            Descriptors<'static>,
            DeviceTable<F128>,
            usize,
            ScatterReceipt,
        ),
        E,
    > {
        let layout = self
            .placed
            .as_ref()
            .ok_or(RecordError::Compact(CompactError::Binding))?;
        if ticket == 0 || source.epoch == 0 || layout.trace_rows != source.trace_rows {
            return Err(RecordError::Compact(CompactError::Identity).into());
        }
        let reserve = |id, i: usize| {
            ctx.reserve(id, layout.templates[i].len())
                .map_err(RecordError::from)
        };
        let [c, e, t, r] = layout.binding.tables;
        let mut tables = [
            reserve(c, 0)?,
            reserve(e, 1)?,
            reserve(t, 2)?,
            reserve(r, 3)?,
            reserve(layout.binding.recipes, 4)?,
        ];
        telemetry::child(Stage::Bitz, Producer::WitnessMetadata, || {
            for (table, template) in tables.iter_mut().zip(&layout.templates) {
                PayloadWriter::new(table, source).write_payload(ctx, source, template)?;
            }
            Ok::<_, RecordError>(())
        })?;
        let mut receipt = ScatterReceipt {
            ticket,
            primary: 0,
            secondary: 0,
        };
        let (primary, secondary) = layout.binding.fill(ctx, source, |primary, secondary| {
            let mixed = secondary.is_some();
            scatter(
                primary.track(&mut receipt.primary),
                secondary.map(|w| w.track(&mut receipt.secondary)),
                &layout.templates,
                layout.jobs,
            )?;
            if receipt.primary == 0 || (mixed && receipt.secondary == 0) {
                return Err(E::from(RecordError::Compact(CompactError::Identity)));
            }
            Ok(())
        })?;
        let [c, e, t, r, recipe] = tables.map(DeviceTable::into_read_only);
        let descriptors = Descriptors {
            metadata: None,
            primary,
            secondary,
            tables: [c, e, t, r],
        };
        Ok((descriptors, recipe, layout.jobs, receipt))
    }
}

/// A loader can fill its slab once. Lending the table itself would let the
/// loader clone a writable handle before the allocator seals the original.
pub(crate) struct PayloadWriter<'a> {
    table: &'a mut DeviceTable<F128>,
    source: CompactSource,
    completion: Option<&'a mut u64>,
}

impl<'a> PayloadWriter<'a> {
    pub(crate) fn new(table: &'a mut DeviceTable<F128>, source: CompactSource) -> Self {
        Self {
            table,
            source,
            completion: None,
        }
    }

    fn track<'b>(self, destination: &'b mut u64) -> PayloadWriter<'b>
    where
        'a: 'b,
    {
        PayloadWriter {
            table: self.table,
            source: self.source,
            completion: Some(destination),
        }
    }

    pub(crate) fn address(&self) -> u64 {
        self.table.device_mut().addr() as u64
    }

    pub(crate) fn capacity(&self) -> usize {
        self.table.len()
    }

    // Only a completed write can publish this particular ticket's destination.
    pub(crate) fn write_payload(
        self,
        ctx: &ProofContext,
        source: CompactSource,
        fields: &[F128],
    ) -> Result<(), RecordError> {
        if source != self.source || !ctx.same_context(&self.table.ctx) {
            return Err(CompactError::Identity.into());
        }
        if fields.len() != self.capacity() {
            return Err(CompactError::Shape.into());
        }
        self.table.ctx.write_host(self.table, fields)?;
        let address = self.address();
        if let Some(destination) = self.completion {
            *destination = address;
        }
        Ok(())
    }

    /// Launches a device-resident kernel that fills this payload slab with zero
    /// host/device transfers, and publishes this ticket's completion destination
    /// only after the launch succeeds with at least one launch and zero transfers.
    pub(crate) fn write_resident<'b>(
        self,
        ctx: &ProofContext,
        source: CompactSource,
        call: &'static str,
        reads: impl Iterator<Item = &'b RegionLease> + Clone,
        kernel: impl FnOnce(Handle, u64, usize) -> Status,
    ) -> Result<(), RecordError>
    where
        'a: 'b,
    {
        if source != self.source || !ctx.same_context(&self.table.ctx) {
            return Err(CompactError::Identity.into());
        }
        let address = self.address();
        let capacity = self.capacity();
        let before = DeviceTelemetry::local();
        ctx.launch_leases(
            call,
            std::iter::once(&self.table.lease).chain(reads),
            |stream| kernel(stream, address, capacity),
        )?;
        let work = DeviceTelemetry::local().since(before);
        if work.launches == 0 || work.h2d_bytes != 0 || work.d2h_bytes != 0 {
            return Err(CompactError::Shape.into());
        }
        if let Some(destination) = self.completion {
            *destination = address;
        }
        Ok(())
    }

    /// Scatters a device-resident payload table directly into this slab via the
    /// grid-stride resident copy kernel (`bjg_bigint_scatter_payload`) with zero
    /// host/device transfers.
    pub(crate) fn write_from_device(
        self,
        ctx: &ProofContext,
        source: CompactSource,
        resident: &DeviceTable<F128>,
    ) -> Result<(), RecordError> {
        if !ctx.same_context(&resident.ctx) || resident.len() != self.capacity() {
            return Err(CompactError::Shape.into());
        }
        self.write_resident(
            ctx,
            source,
            "bjg_bigint_scatter_payload",
            std::iter::once(&resident.lease),
            |stream, dst, len| {
                let args = BigintPayloadCopyArgs {
                    src: resident.device(),
                    dst: dst as *mut c_void,
                    len: len as u64,
                };
                #[expect(
                    unsafe_code,
                    reason = "both pointers are leased device tables validated on `stream`"
                )]
                // SAFETY: `resident` and `self.table` are live leased tables of length `len` on `ctx`.
                unsafe {
                    launch_payload_copy(&args, stream)
                }
            },
        )
    }
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(crate) struct ScatterReceipt {
    ticket: u64,
    primary: u64,
    secondary: u64,
}

impl ScatterReceipt {
    pub(crate) fn matches(&self, ticket: u64, [primary, _, _, secondary]: [u64; 4]) -> bool {
        self.ticket == ticket && self.primary == primary && self.secondary == secondary
    }
}

#[cfg(all(test, feature = "test-utils"))]
pub(crate) struct Payloads {
    live: IntegerLayout,
    primary: Payload,
    secondary: Option<Payload>,
}

pub(crate) struct Descriptors<'a> {
    metadata: Option<&'a RecordMetadata>,
    primary: Payload,
    secondary: Option<Payload>,
    tables: [DeviceTable<F128>; 4],
}

impl Descriptors<'_> {
    pub(crate) fn borrow<'a>(
        &'a self,
        source: CompactSource,
        primary: &'a DeviceTable<F128>,
        secondary: Option<&'a DeviceTable<F128>>,
    ) -> Result<RecordTables<'a>, CompactError> {
        let check = |expected: &Payload, actual: &DeviceTable<F128>| {
            if expected.source != source
                || !expected.table.ctx.same_context(&actual.ctx)
                || !expected.table.lease.same_claim(&actual.lease)
                || expected.table.len() != actual.len()
                || !actual.is_read_only()
            {
                return Err(CompactError::Identity);
            }
            Ok(())
        };
        check(&self.primary, primary)?;
        match (&self.secondary, secondary) {
            (Some(expected), Some(actual)) => check(expected, actual)?,
            (None, None) => {}
            _ => return Err(CompactError::Shape),
        }
        Ok(RecordTables::borrow(
            self.metadata,
            primary,
            secondary,
            self.tables.each_ref(),
        ))
    }

    pub(crate) fn tables(&self, source: CompactSource) -> Result<RecordTables<'_>, CompactError> {
        self.borrow(
            source,
            &self.primary.table,
            self.secondary.as_ref().map(|p| &p.table),
        )
    }
}

impl BindingLayout {
    fn fill<E: From<RecordError>>(
        &self,
        ctx: &ProofContext,
        source: CompactSource,
        write: impl FnOnce(PayloadWriter<'_>, Option<PayloadWriter<'_>>) -> Result<(), E>,
    ) -> Result<(Payload, Option<Payload>), E> {
        check_trace_domain(source.trace_rows).map_err(RecordError::from)?;
        let reserve =
            |slot: PayloadSlot| ctx.reserve(slot.id, slot.words).map_err(RecordError::from);
        let mut primary = reserve(self.primary)?;
        let mut secondary = self.secondary.map(reserve).transpose()?;
        write(
            PayloadWriter::new(&mut primary, source),
            secondary
                .as_mut()
                .map(|table| PayloadWriter::new(table, source)),
        )?;
        Ok((
            self.primary.seal(source, primary),
            self.secondary
                .zip(secondary)
                .map(|(slot, table)| slot.seal(source, table)),
        ))
    }
}

#[cfg(all(test, feature = "test-utils"))]
impl BindingLayout {
    /// The allocation may be larger than the live columns. Their stride is
    /// determined by the layout used to populate this generation.
    pub(crate) fn initialize(
        &self,
        ctx: &ProofContext,
        source: CompactSource,
        metadata: &RecordMetadata,
        write: impl FnOnce(PayloadWriter<'_>, Option<PayloadWriter<'_>>) -> Result<(), RecordError>,
    ) -> Result<Payloads, RecordError> {
        self.check_capacity(metadata)?;
        let (primary, secondary) = self.fill(ctx, source, write)?;
        Ok(Payloads {
            live: metadata.layout().clone(),
            primary,
            secondary,
        })
    }

    fn check_capacity(&self, metadata: &RecordMetadata) -> Result<(), CompactError> {
        let (first, second) = metadata.payload_lengths();
        let family = if metadata.layout().has_m_blocks() {
            Family::M
        } else {
            Family::X
        };
        if self.primary.family != family || first.div_ceil(16) > self.primary.words {
            return Err(CompactError::Binding);
        }
        match (self.secondary, second) {
            (Some(slot), Some(bytes))
                if slot.family == Family::X && bytes.div_ceil(16) <= slot.words =>
            {
                Ok(())
            }
            (None, None) => Ok(()),
            _ => Err(CompactError::Shape),
        }
    }

    fn check(
        &self,
        metadata: &RecordMetadata,
        ctx: &ProofContext,
        source: CompactSource,
        payloads: &Payloads,
    ) -> Result<(), CompactError> {
        self.primary.check(&payloads.primary, source, ctx)?;
        if &payloads.live != metadata.layout() {
            return Err(CompactError::Binding);
        }
        match (self.secondary, payloads.secondary.as_ref()) {
            (Some(slot), Some(payload)) => slot.check(payload, source, ctx),
            (None, None) => Ok(()),
            _ => Err(CompactError::Shape),
        }
    }
}

impl RecordMetadata {
    #[cfg(all(test, feature = "test-utils"))]
    pub(crate) fn declare_binding(
        &self,
        shape: &mut Shape,
        guard_words: usize,
    ) -> Result<BindingLayout, RecordError> {
        self.declare_slots(shape, guard_words, None, self)
    }

    #[cfg(all(test, feature = "test-utils"))]
    pub(crate) fn declare_replay_binding(
        &self,
        shape: &mut Shape,
        replay: &Self,
    ) -> Result<BindingLayout, RecordError> {
        // Seven ranks bound the payload, but five split into more P1 rectangles.
        let binding = self.declare_slots(shape, 2, None, replay)?;
        binding.check_capacity(replay)?;
        Ok(binding)
    }

    fn declare_slots(
        &self,
        shape: &mut Shape,
        guard_words: usize,
        placed: Option<usize>,
        replay: &Self,
    ) -> Result<BindingLayout, RecordError> {
        let (first, second) = self.payload_lengths();
        let mut slot = |family, bytes: usize, minimum: usize| -> Result<PayloadSlot, RecordError> {
            let words = bytes
                .div_ceil(16)
                .checked_add(guard_words)
                .ok_or(CompactError::Overflow)?
                .max(minimum);
            let stages = match (placed, family) {
                (None, _) => BITZ_FRONT..=BITZ_FRONT,
                (Some(_), Family::X) => 0..=BITZ_FRONT,
                (Some(_), Family::M) => 0..=MEMORY_BYTECODE + 1,
            };
            Ok(PayloadSlot {
                #[cfg(all(test, feature = "test-utils"))]
                family,
                words,
                id: shape.table(words, stages)?,
            })
        };
        let primary = slot(
            if self.layout().has_m_blocks() {
                Family::M
            } else {
                Family::X
            },
            first,
            placed.unwrap_or(0),
        )?;
        let secondary = second.map(|bytes| slot(Family::X, bytes, 0)).transpose()?;
        let mut declare = |a: &[u64], b: &[u64]| {
            shape.table(
                a.len().max(b.len()).div_ceil(2).max(1),
                BITZ_FRONT..=BITZ_FRONT,
            )
        };
        let [classes, equations, terms, rectangles] = self.descriptors();
        let [c, e, t, r] = replay.descriptors();
        Ok(BindingLayout {
            primary,
            secondary,
            tables: [
                declare(classes, c)?,
                declare(equations, e)?,
                declare(terms, t)?,
                declare(rectangles, r)?,
            ],
            recipes: declare(self.recipe().0, replay.recipe().0)?,
        })
    }

    #[cfg(all(test, feature = "test-utils"))]
    fn bind_with<'a>(
        &'a self,
        layout: &BindingLayout,
        ctx: &ProofContext,
        fq: &ProofPrime<'_>,
        source: CompactSource,
        payloads: Payloads,
        upload: impl FnOnce() -> Result<[DeviceTable<F128>; 4], RecordError>,
    ) -> Result<Descriptors<'a>, RecordError> {
        if self.modulus() != fq.modulus().value() || self.recipe().1 == 0 {
            return Err(CompactError::Binding.into());
        }
        layout.check(self, ctx, source, &payloads)?;
        Ok(Descriptors {
            metadata: Some(self),
            primary: payloads.primary,
            secondary: payloads.secondary,
            tables: upload()?.map(DeviceTable::into_read_only),
        })
    }

    #[cfg(all(test, feature = "cuda", feature = "test-utils"))]
    #[expect(
        unsafe_code,
        reason = "the uploader validates coefficient job bounds before dispatch"
    )]
    pub(crate) fn bind<'a>(
        &'a self,
        layout: &BindingLayout,
        ctx: &ProofContext,
        fq: &ProofPrime<'_>,
        source: CompactSource,
        payloads: Payloads,
    ) -> Result<Descriptors<'a>, RecordError> {
        self.bind_with(layout, ctx, fq, source, payloads, || {
            let upload = |id, words: &[u64]| DeviceTable::from_host(ctx, id, &pack_words(words));
            let [classes, equations, terms, rectangles] = layout.tables;
            let [c, e, t, r] = self.descriptors();
            let tables = [
                upload(classes, c)?,
                upload(equations, e)?,
                upload(terms, t)?,
                upload(rectangles, r)?,
            ];
            let (recipe, jobs) = self.recipe();
            let recipes = upload(layout.recipes, recipe)?.into_read_only();
            // SAFETY: check_targets bounded every job and the three descriptor
            // tables are distinct, freshly allocated leases in this context.
            unsafe {
                lower(
                    ctx,
                    fq,
                    jobs,
                    [&tables[0], &tables[1], &tables[2], &recipes],
                )?;
            }
            Ok(tables)
        })
    }
}

#[cfg(all(test, feature = "test-utils", not(feature = "cuda")))]
impl BindingLayout {
    pub(super) fn unsubmitted<'a>(
        &self,
        metadata: &'a RecordMetadata,
        ctx: &ProofContext,
        fq: &ProofPrime<'_>,
        source: CompactSource,
        payloads: Payloads,
    ) -> Result<Descriptors<'a>, RecordError> {
        metadata.bind_with(self, ctx, fq, source, payloads, || {
            let words = metadata.descriptors();
            let table = |i: usize| ctx.reserve(self.tables[i], words[i].len().div_ceil(2));
            Ok([table(0)?, table(1)?, table(2)?, table(3)?])
        })
    }
}

#[cfg(all(test, feature = "cuda", feature = "test-utils"))]
pub(crate) use BindingLayout as FixtureLayout;

#[cfg(all(test, feature = "cuda", feature = "test-utils"))]
mod fixture {
    #![expect(clippy::unwrap_used, reason = "a fixture failure must fail the test")]

    use super::{
        BindingLayout, CompactSource, Descriptors, Family, PayloadWriter, ProofContext, F128,
    };
    use crate::bitz::compact::{folded::tests::Case, CLASS_WORDS};
    use crate::device::Device;
    use binary_jolt_verifier::bitz::piop::{BigintCounts, RecordCounts};
    use binary_jolt_verifier::bitz::plan::plan_bigint_records;

    impl BindingLayout {
        pub(crate) fn with_fixture<T>(
            &self,
            device: &Device,
            case: Case<'_, '_>,
            source: CompactSource,
            run: impl FnOnce(&ProofContext, Option<Descriptors<'_>>) -> T,
        ) -> T {
            let ctx = device.begin().unwrap();
            let meta = case.records;
            assert_eq!(source.trace_rows, 1 << 16);
            let mut records = RecordCounts::default();
            let mut wide = BigintCounts::default();
            for class in case.m {
                records[class.opcode as usize] = class.cycles.len() as u64;
            }
            for class in case.x {
                wide[class.ordinal] = class.rows.len() as u64;
            }
            let live = plan_bigint_records(&records, &wide, 16).unwrap().is_some();
            let packed = live.then(|| meta.pack_fixture(case.m, case.x).unwrap());
            let (first, second) = packed.unwrap_or_default();
            let mut expected = Vec::new();
            let write = |primary: PayloadWriter<'_>, secondary: Option<PayloadWriter<'_>>| {
                let slots = [Some((self.primary, primary)), self.secondary.zip(secondary)];
                let slabs = [first, second.unwrap_or_default()];
                for ((slot, writer), packed) in slots.into_iter().flatten().zip(slabs) {
                    let poison = if slot.family == Family::M { 0xa5 } else { 0x5a };
                    let mut bytes = vec![poison; 16 * slot.words];
                    let end = bytes.len() - 32;
                    assert!(packed.len() <= end);
                    // Leave alignment gaps and the previous occupant's suffix poisoned.
                    let wide = slot.family == Family::X;
                    let classes = meta.descriptors()[0].as_chunks::<CLASS_WORDS>().0;
                    for c in classes.iter().take(meta.compact().blocks().len()) {
                        if !live || (c[5] as u32 == 0) != wide {
                            continue;
                        }
                        let mut copy = |start: u64, len: u64| {
                            let span = start as usize..(start + len) as usize;
                            bytes[span.clone()].copy_from_slice(&packed[span]);
                        };
                        if wide {
                            let pitch = c[2] + (c[5] >> 32);
                            for word in 0..c[4].div_ceil(64) {
                                copy(c[0] + 8 * word * pitch, 8 * c[2]);
                            }
                        } else {
                            copy(c[0], c[2] * c[5]);
                        }
                        copy(c[1], c[2] * 4);
                    }
                    bytes[end..end + 8].copy_from_slice(&source.epoch.to_le_bytes());
                    bytes[end + 8..end + 16].copy_from_slice(&source.source_id.to_le_bytes());
                    let field = |&w| F128::from_raw(u128::from_le_bytes(w));
                    let fields: Vec<_> = bytes.as_chunks::<16>().0.iter().map(field).collect();
                    writer.write_payload(&ctx, source, &fields)?;
                    expected.push((slot, source, fields));
                }
                Ok(())
            };
            let bound = if live {
                let slabs = self.initialize(&ctx, source, meta, write).unwrap();
                Some(meta.bind(self, &ctx, case.fq, source, slabs).unwrap())
            } else {
                drop(self.fill(&ctx, source, write).unwrap());
                None
            };
            let result = run(&ctx, bound);
            assert_eq!(expected.len(), 1 + usize::from(self.secondary.is_some()));
            for (slot, generation, fields) in expected {
                assert_eq!(generation, source);
                let table = ctx.reserve(slot.id, slot.words).unwrap();
                assert_eq!(table.to_host().unwrap(), fields);
            }
            result
        }
    }
}
