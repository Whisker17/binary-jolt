//! Route generation: each router's forms toggled into its column domain.

#[cfg(any(test, feature = "fixture-generation"))]
use super::template::Reference;
use crate::points::PointsError;
use binary_jolt_arith::{Chunk, Layout};
#[cfg(any(test, feature = "test-utils"))]
use {
    super::{
        cancel_even_runs, factor_bits, source_list, Factor, RouteEntry, SourceWord,
        VARIANT_COUNT_SOURCES,
    },
    crate::{admission::bounds::MAX_ROUTE_ENTRIES_PER_ROUTER, ids::Router},
    binary_jolt_arith::{
        column::CONTROL_RESIDUAL,
        decode::{CrossingControl, RdWriteSource},
        load_form_for, shift_form, store_form_for,
        straddle::straddles,
        Form, LaneBlock, Source, Term, Variant, BRANCH_FORM,
    },
    std::collections::BTreeSet,
};

#[cfg(any(test, feature = "test-utils"))]
/// Collects one domain's route entries per router, before XOR cancellation.
pub(super) struct Builder<'a> {
    pub(super) wire_calls: usize,
    pub(super) layout: &'a Layout,
    straddle_load: bool,
    straddle_control: bool,
    pub(super) entries: [Vec<RouteEntry>; 5],
    /// The template generator's record of the layout-dependent sources, which it
    /// collects instead of resolving them.
    #[cfg(any(test, feature = "fixture-generation"))]
    pub(super) symbols: Option<Symbols>,
}

/// The Variant wires from the lowest address and from RAM address bits 3 and up.
#[cfg(any(test, feature = "fixture-generation"))]
#[derive(Debug, Default)]
pub(super) struct Symbols {
    /// `(reference, column, selector)` in wire order, before cancellation.
    pub(super) wires: Vec<(Reference, usize, usize)>,
    /// The RAM address bits in order of first use.
    pub(super) ram_order: Vec<u8>,
}

/// The `Layout::ram_ra` chunk and its digit bit that hold RAM address bit `bit >= 3`, the
/// word address bit `bit - 3`; `None` above the RAM exponent.
pub(super) fn ram_address_digit(layout: &Layout, bit: u8) -> Option<(Chunk, u8)> {
    let mut start = 3;
    layout.ram_ra().iter().find_map(|chunk| {
        let low = start;
        start += chunk.bits();
        (low..start).contains(&bit).then(|| (*chunk, bit - low))
    })
}

/// The committed columns whose indicators sum to digit bit `bit` of `chunk`, ascending.
pub(super) fn indicator_columns(
    chunk: Chunk,
    bit: u8,
) -> Result<impl Iterator<Item = usize>, PointsError> {
    let mask = chunk.digit_bit_mask(bit).map_err(|_| PointsError::Index {
        index: usize::from(bit),
        variables: usize::from(chunk.bits()),
    })?;
    Ok((1..=chunk.indicators())
        .filter(move |digit| (mask >> (digit - 1)) & 1 != 0)
        .map(move |digit| usize::from(chunk.start()) + digit - 1))
}

#[cfg(any(test, feature = "test-utils"))]
/// Where a domain places the outputs every router shares: the control bits, then the
/// residual blocks of `RdResidual`, `RamResidual` and `NextPCResidual`.
struct Residuals {
    control: usize,
    rd: usize,
    ram: usize,
    next_pc: usize,
}
#[cfg(any(test, feature = "test-utils"))]
impl<'a> Builder<'a> {
    pub(super) fn new(layout: &'a Layout, straddle_load: bool) -> Self {
        Self {
            layout,
            straddle_load,
            straddle_control: layout.configuration().zicclsm(),
            wire_calls: 0,
            entries: std::array::from_fn(|_| Vec::new()),
            #[cfg(any(test, feature = "fixture-generation"))]
            symbols: None,
        }
    }
    #[cfg(feature = "test-utils")]
    pub(super) fn without_straddle_control(mut self) -> Self {
        self.straddle_control = false;
        self
    }

    /// The defining entry sets in `Router` order, after XOR cancellation.
    pub(super) fn routes(mut self) -> Result<[Vec<RouteEntry>; 5], PointsError> {
        self.collect()?;
        Ok(self.entries.map(cancel_even_runs))
    }
    /// Toggles every router's entries.
    pub(super) fn collect(&mut self) -> Result<(), PointsError> {
        let layout = self.layout;
        let residuals = Residuals {
            control: CONTROL_RESIDUAL,
            rd: LaneBlock::RdResidual.start(),
            ram: LaneBlock::RamResidual.start(),
            next_pc: LaneBlock::NextPCResidual.start(),
        };
        for variant in layout.configuration().variants() {
            let index =
                layout
                    .configuration()
                    .selector(variant)
                    .ok_or(PointsError::MissingColumn {
                        column: variant.index(),
                    })?;
            let h = self.selector(Router::Variant, &[(Factor::Variant, index)])?;
            let line = variant.line_for(layout.configuration());
            self.toggle(
                Router::Variant,
                residuals.control,
                self.one(Router::Variant)?,
                h,
            )?;
            self.lane_rails(h, variant, line.rails)?;
            self.form(Router::Variant, residuals.control, h, variant, line.control)?;
            if self.straddle_control {
                let column = residuals.control + CrossingControl::BIT;
                for source in VARIANT_COUNT_SOURCES {
                    self.toggle(Router::Variant, column, source, h)?;
                }
                if let Some(control) = line.crossing_control {
                    let [low, _] = Layout::POS_RA;
                    for digit in control.digits() {
                        let source = self
                            .committed_index(usize::from(low.start()) + usize::from(digit) - 1)?;
                        self.toggle(Router::Variant, column, source, h)?;
                    }
                }
            }
            for bit in 0..64 {
                self.wire(
                    Router::Variant,
                    residuals.rd + usize::from(bit),
                    h,
                    variant,
                    Source::RdWriteValue,
                    bit,
                )?;
                self.wire(
                    Router::Variant,
                    residuals.next_pc + usize::from(bit),
                    h,
                    variant,
                    Source::NextPC,
                    bit,
                )?;
                if variant.binds_store_value() {
                    self.wire(
                        Router::Variant,
                        residuals.ram + usize::from(bit),
                        h,
                        variant,
                        Source::Inc,
                        bit,
                    )?;
                }
            }
            self.form(Router::Variant, residuals.rd, h, variant, line.rd_expected)?;
            self.form(
                Router::Variant,
                residuals.next_pc,
                h,
                variant,
                line.next_pc_expected,
            )?;
        }
        self.shift(&residuals)?;
        self.memory(&residuals)?;
        self.lane_compare()?;
        self.form(
            Router::Branch,
            residuals.next_pc,
            self.selector(
                Router::Branch,
                &[(Factor::Branch, 0), (Factor::ShouldBranch, 0)],
            )?,
            Variant::NOOP,
            BRANCH_FORM,
        )
    }
    /// `CarryStep`: each adder wire at its own row below 63 and at the row above it,
    /// with row 0's wires also at row 63, from block start `base`.
    pub(super) fn carry_step(
        &mut self,
        base: usize,
        h: usize,
        variant: Variant,
        forms: [Form; 3],
    ) -> Result<(), PointsError> {
        for form in forms {
            for term in form {
                for wire in term.wires() {
                    if wire.out < 63 {
                        self.wire(
                            Router::Variant,
                            base + usize::from(wire.out),
                            h,
                            variant,
                            wire.source,
                            wire.bit,
                        )?;
                    }
                    if wire.out > 0 {
                        self.wire(
                            Router::Variant,
                            base - 1 + usize::from(wire.out),
                            h,
                            variant,
                            wire.source,
                            wire.bit,
                        )?;
                    }
                    if wire.out == 0 {
                        self.wire(
                            Router::Variant,
                            base + 63,
                            h,
                            variant,
                            wire.source,
                            wire.bit,
                        )?;
                    }
                }
            }
        }
        Ok(())
    }
    /// `LessThan`: the compare line's bit-0 wires.
    pub(super) fn less_than(
        &mut self,
        column: usize,
        h: usize,
        variant: Variant,
        form: Form,
    ) -> Result<(), PointsError> {
        for term in form {
            for wire in term.wires().filter(|wire| wire.out == 0) {
                self.wire(Router::Variant, column, h, variant, wire.source, wire.bit)?;
            }
        }
        Ok(())
    }
    fn shift(&mut self, residuals: &Residuals) -> Result<(), PointsError> {
        let configuration = self.layout.configuration();
        let shifts: BTreeSet<_> = configuration
            .variants()
            .filter_map(|v| v.shift().map(|s| s.kind as usize))
            .collect();
        for kind in shifts {
            let shift = configuration
                .variants()
                .filter_map(|v| v.shift())
                .find(|s| s.kind as usize == kind)
                .ok_or(PointsError::Index {
                    index: kind,
                    variables: 3,
                })?;
            for pos in 0..64_u8 {
                self.form(
                    Router::Shift,
                    residuals.rd,
                    self.selector(
                        Router::Shift,
                        &[
                            (Factor::Pos(0), usize::from(pos & 7)),
                            (Factor::Pos(1), usize::from(pos >> 3)),
                            (Factor::ShiftKind, kind),
                        ],
                    )?,
                    Variant::NOOP,
                    shift_form(shift.kind, pos)
                        .map_err(|_| PointsError::Index {
                            index: usize::from(pos),
                            variables: 6,
                        })?
                        .terms(),
                )?;
            }
        }
        Ok(())
    }
    fn memory(&mut self, residuals: &Residuals) -> Result<(), PointsError> {
        let configuration = self.layout.configuration();
        for kind in configuration.access_kinds() {
            let index = configuration
                .access_selector(kind)
                .ok_or(PointsError::MissingColumn {
                    column: kind.index(),
                })?;
            for pos in 0..8_u8 {
                if configuration.zicclsm()
                    && !self.straddle_load
                    && !kind.is_store()
                    && straddles(kind, pos)
                {
                    continue;
                }
                let h = self.selector(
                    Router::Memory,
                    &[
                        (Factor::Pos(0), usize::from(pos)),
                        (Factor::AccessKind, index),
                    ],
                )?;
                let index_error = |_| PointsError::Index {
                    index: h,
                    variables: 7,
                };
                self.form(
                    Router::Memory,
                    residuals.rd,
                    h,
                    Variant::NOOP,
                    load_form_for(kind, pos, configuration)
                        .map_err(index_error)?
                        .terms(),
                )?;
                self.form(
                    Router::Memory,
                    residuals.ram,
                    h,
                    Variant::NOOP,
                    store_form_for(kind, pos, configuration)
                        .map_err(index_error)?
                        .terms(),
                )?;
            }
        }
        Ok(())
    }
    /// One selector per compare key kind and position, with the kind's key forms.
    pub(super) fn compare_keys(&self) -> Result<Vec<(usize, u8, Form, Form)>, PointsError> {
        let configuration = self.layout.configuration();
        let keys: BTreeSet<_> = configuration
            .variants()
            .filter_map(|v| v.key_kind().map(|k| k as usize))
            .collect();
        let mut selectors = Vec::with_capacity(64 * keys.len());
        for kind in keys {
            let key = configuration
                .variants()
                .filter_map(|v| v.key_kind())
                .find(|k| *k as usize == kind)
                .ok_or(PointsError::Index {
                    index: kind,
                    variables: 3,
                })?;
            let (left, right) = key.keys();
            for pos in 0..64_u8 {
                let h = self.selector(
                    Router::Compare,
                    &[
                        (Factor::Pos(0), usize::from(pos & 7)),
                        (Factor::Pos(1), usize::from(pos >> 3)),
                        (Factor::KeyKind, kind),
                    ],
                )?;
                selectors.push((h, pos, left, right));
            }
        }
        Ok(selectors)
    }
    pub(super) fn committed_index(&self, column: usize) -> Result<usize, PointsError> {
        source_list(Router::Variant, self.layout, self.straddle_load).committed_source(column)
    }
    pub(super) fn word(
        &self,
        router: Router,
        word: SourceWord,
        bit: u8,
    ) -> Result<usize, PointsError> {
        source_list(router, self.layout, self.straddle_load)
            .word_index(word)
            .map(|slot| slot * 64 + usize::from(bit))
            .ok_or(PointsError::MissingColumn {
                column: usize::from(bit),
            })
    }
    pub(super) fn one(&self, router: Router) -> Result<usize, PointsError> {
        source_list(router, self.layout, self.straddle_load).one_source()
    }
    pub(super) fn selector(
        &self,
        router: Router,
        values: &[(Factor, usize)],
    ) -> Result<usize, PointsError> {
        let mut selector = 0;
        let mut shift = 0;
        for factor in source_list(router, self.layout, self.straddle_load).factors {
            let bits = factor_bits(*factor, self.layout.configuration())?;
            let value = values
                .iter()
                .find(|(entry, _)| entry == factor)
                .map(|(_, value)| *value)
                .ok_or(PointsError::Index {
                    index: shift,
                    variables: shift + bits,
                })?;
            if value >= (1 << bits) {
                return Err(PointsError::Index {
                    index: value,
                    variables: bits,
                });
            }
            selector |= value << shift;
            shift += bits;
        }
        Ok(selector)
    }
    pub(super) fn toggle(
        &mut self,
        router: Router,
        column: usize,
        source: usize,
        selector: usize,
    ) -> Result<(), PointsError> {
        self.toggle_with_cap(
            router,
            column,
            source,
            selector,
            MAX_ROUTE_ENTRIES_PER_ROUTER,
        )
    }

    pub(super) fn toggle_with_cap(
        &mut self,
        router: Router,
        column: usize,
        source: usize,
        selector: usize,
        cap: usize,
    ) -> Result<(), PointsError> {
        let entries = self
            .entries
            .get_mut(router.index())
            .ok_or(PointsError::Index {
                index: router.index(),
                variables: 3,
            })?;
        if entries.len() >= cap {
            return Err(PointsError::TableIndex {
                index: entries.len(),
                entries: cap,
            });
        }
        entries.push(RouteEntry {
            column,
            source,
            selector,
        });
        Ok(())
    }
    pub(super) fn indicator(
        &mut self,
        column: usize,
        h: usize,
        chunk: Chunk,
        bit: u8,
    ) -> Result<(), PointsError> {
        for committed in indicator_columns(chunk, bit)? {
            self.toggle(Router::Variant, column, self.committed_index(committed)?, h)?;
        }
        Ok(())
    }
    fn lowest_address(&mut self, c: usize, h: usize, bit: u8) -> Result<(), PointsError> {
        #[cfg(any(test, feature = "fixture-generation"))]
        if let Some(symbols) = &mut self.symbols {
            symbols.wires.push((Reference::LowestAddress(bit), c, h));
            return Ok(());
        }
        if (self.layout.lowest_address() >> bit) & 1 != 0 {
            self.toggle(Router::Variant, c, self.one(Router::Variant)?, h)?;
        }
        Ok(())
    }
    fn ram_address(&mut self, c: usize, h: usize, bit: u8) -> Result<(), PointsError> {
        if bit < 3 {
            let low = self.layout.pos_ra().first().copied();
            return self.indicator(
                c,
                h,
                low.ok_or(PointsError::MissingColumn { column: c })?,
                bit,
            );
        }
        #[cfg(any(test, feature = "fixture-generation"))]
        if let Some(symbols) = &mut self.symbols {
            symbols.wires.push((Reference::RamAddress(bit), c, h));
            if !symbols.ram_order.contains(&bit) {
                symbols.ram_order.push(bit);
            }
            return Ok(());
        }
        match ram_address_digit(self.layout, bit) {
            Some((chunk, digit)) => self.indicator(c, h, chunk, digit),
            None => Ok(()),
        }
    }
    pub(super) fn form(
        &mut self,
        r: Router,
        base: usize,
        h: usize,
        v: Variant,
        form: &[Term],
    ) -> Result<(), PointsError> {
        for term in form {
            for wire in term.wires() {
                self.wire(r, base + usize::from(wire.out), h, v, wire.source, wire.bit)?;
            }
        }
        Ok(())
    }
    pub(super) fn wire(
        &mut self,
        r: Router,
        c: usize,
        h: usize,
        v: Variant,
        source: Source,
        bit: u8,
    ) -> Result<(), PointsError> {
        if self.wire_calls >= MAX_ROUTE_ENTRIES_PER_ROUTER {
            return Err(PointsError::Dimension {
                expected: MAX_ROUTE_ENTRIES_PER_ROUTER,
                actual: self.wire_calls + 1,
            });
        }
        self.wire_calls += 1;
        let i = usize::from(bit);
        if r != Router::Variant {
            let word = match source {
                Source::Rs1Value => SourceWord::Rs1Value,
                Source::Rs2Value => SourceWord::Rs2Value,
                Source::RdPreValue => SourceWord::RdPreValue,
                Source::Imm => SourceWord::Imm,
                Source::RamReadValue => SourceWord::RamReadValue,
                Source::FallThroughPC => SourceWord::FallThroughPC,
                Source::PCPlusImm => SourceWord::PCPlusImm,
                Source::One => SourceWord::One,
                Source::Inc => SourceWord::Inc,
                Source::RdWriteValue
                | Source::PrevAddress
                | Source::PrevFT2
                | Source::LowestAddress
                | Source::PC
                | Source::NextPC
                | Source::RamAddress
                | Source::Pos
                | Source::KeysDiffer
                | Source::ShouldBranch
                | Source::JalrLowBit => return Err(PointsError::MissingColumn { column: c }),
            };
            if word != SourceWord::One || bit == 0 {
                self.toggle(r, c, self.word(r, word, bit)?, h)?;
            }
            return Ok(());
        }
        match source {
            Source::RdWriteValue => {
                for term in v.rd_write_sources() {
                    self.toggle(
                        r,
                        c,
                        match term {
                            RdWriteSource::RdPreValue => {
                                self.word(r, SourceWord::RdPreValue, bit)?
                            }
                            RdWriteSource::Inc => self.word(r, SourceWord::Inc, bit)?,
                        },
                        h,
                    )?;
                }
            }
            Source::RdPreValue => {
                self.toggle(r, c, self.word(r, SourceWord::RdPreValue, bit)?, h)?;
            }
            Source::PrevAddress => {
                self.toggle(r, c, self.word(r, SourceWord::PrevAddress, bit)?, h)?;
            }
            Source::PrevFT2 => self.toggle(r, c, self.word(r, SourceWord::PrevFT2, bit)?, h)?,
            Source::LowestAddress => self.lowest_address(c, h, bit)?,
            Source::Rs1Value => self.toggle(r, c, self.word(r, SourceWord::Rs1Value, bit)?, h)?,
            Source::Rs2Value => self.toggle(r, c, self.word(r, SourceWord::Rs2Value, bit)?, h)?,
            Source::Imm => self.toggle(r, c, self.word(r, SourceWord::Imm, bit)?, h)?,
            Source::FallThroughPC => {
                self.toggle(r, c, self.word(r, SourceWord::FallThroughPC, bit)?, h)?;
            }
            Source::PCPlusImm => self.toggle(r, c, self.word(r, SourceWord::PCPlusImm, bit)?, h)?,
            Source::PC => self.toggle(r, c, self.word(r, SourceWord::PC, bit)?, h)?,
            Source::NextPC => self.toggle(r, c, self.word(r, SourceWord::NextPC, bit)?, h)?,
            Source::Inc => self.toggle(r, c, self.word(r, SourceWord::Inc, bit)?, h)?,
            Source::One => {
                if bit == 0 {
                    self.toggle(r, c, self.one(r)?, h)?;
                }
            }
            Source::KeysDiffer | Source::ShouldBranch | Source::JalrLowBit => {
                if bit == 0 {
                    let y = match source {
                        Source::KeysDiffer => self.layout.keys_differ(),
                        Source::ShouldBranch => self.layout.should_branch(),
                        Source::JalrLowBit => self.layout.jalr_low_bit(),
                        Source::PrevAddress
                        | Source::PrevFT2
                        | Source::LowestAddress
                        | Source::RdPreValue
                        | Source::Rs1Value
                        | Source::Rs2Value
                        | Source::RdWriteValue
                        | Source::Imm
                        | Source::FallThroughPC
                        | Source::PCPlusImm
                        | Source::PC
                        | Source::NextPC
                        | Source::Inc
                        | Source::RamReadValue
                        | Source::RamAddress
                        | Source::Pos
                        | Source::One => return Err(PointsError::MissingColumn { column: c }),
                    };
                    self.toggle(r, c, self.committed_index(y)?, h)?;
                }
            }
            Source::Pos => {
                if bit < 6 {
                    let chunk = self
                        .layout
                        .pos_ra()
                        .get(i / 3)
                        .copied()
                        .ok_or(PointsError::MissingColumn { column: c })?;
                    self.indicator(c, h, chunk, bit % 3)?;
                }
            }
            Source::RamAddress => self.ram_address(c, h, bit)?,
            Source::RamReadValue => return Err(PointsError::MissingColumn { column: c }),
        }
        Ok(())
    }
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    reason = "the fixture configuration and layout are valid"
)]
mod fused {
    use super::super::{source_list, RouteTensors, RouterSlots, SourceWord};
    use crate::ids::Router;
    use binary_jolt_arith::{Addon, Configuration, Layout};
    use std::collections::BTreeSet;

    // keep: (a) fused Memory routes build on every access kind and low offset
    #[test]
    fn fused_memory_routes_build_for_every_kind_and_offset() {
        let configuration = Configuration::RV64I
            .with(Addon::Zicclsm)
            .with(Addon::Xbigint);
        assert_eq!(
            RouterSlots::word_bits(Router::Memory, configuration),
            RouterSlots::word_bits(Router::Memory, Configuration::ALL_ON)
        );
        let layout = Layout::new_with_configuration(4, 6, 0x1000, configuration).unwrap();
        let routes = RouteTensors::lane(&layout, true).unwrap();
        assert_eq!(
            source_list(Router::Memory, &layout, true).words,
            [
                SourceWord::RamReadValue,
                SourceWord::RdPreValue,
                SourceWord::Inc
            ]
        );
        let words: BTreeSet<_> = routes
            .entries(Router::Memory)
            .unwrap()
            .iter()
            .map(|entry| entry.source / 64)
            .collect();
        assert_eq!(words, BTreeSet::from([0, 1, 2]));
    }
}
