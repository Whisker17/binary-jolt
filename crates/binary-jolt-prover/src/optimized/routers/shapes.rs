//! Router shapes from the verifier-owned source lists, slots and route tensors.

use binary_jolt_arith::Layout;
use binary_jolt_kernels::router::shape::{
    BitEntry, RouteEntry, RouterError, RouterShape, RouterShapeRequest, SelectorFactor, WordSource,
};
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_kernels::BinaryJoltKernelError;
use binary_jolt_verifier::ids::Router;
use binary_jolt_verifier::public::routes::lane::COLUMN_VARIABLES;
use binary_jolt_verifier::public::routes::{
    factor_bits, selector_slots_for, source_list, word_slots_for, Factor, RouteTensors, SourceList,
    SourceWord, ROUTERS, SHORT_VARIABLES, VARIANT_BITS_SOURCE, VARIANT_ONE_SOURCE,
};
use jolt_field::F128;
use jolt_kernels::KernelError;

pub(super) fn word_slot(word: SourceWord) -> WordSource {
    match word {
        SourceWord::Rs1Value => WordSource::Trace(TraceLayout::rs1_value()),
        SourceWord::Rs2Value => WordSource::Trace(TraceLayout::rs2_value()),
        SourceWord::RdPreValue => WordSource::Trace(TraceLayout::rd_pre_value()),
        SourceWord::RamReadValue => WordSource::Trace(TraceLayout::ram_read_value()),
        SourceWord::NextPC => WordSource::Trace(TraceLayout::next_pc()),
        SourceWord::Inc => WordSource::Trace(TraceLayout::inc_word()),
        SourceWord::Imm => WordSource::Bytecode(TraceLayout::imm()),
        SourceWord::FallThroughPC => WordSource::Bytecode(TraceLayout::fall_through_pc()),
        SourceWord::PCPlusImm => WordSource::Bytecode(TraceLayout::pc_plus_imm()),
        SourceWord::PC => WordSource::Bytecode(TraceLayout::pc()),
        SourceWord::One => WordSource::Bits(vec![BitEntry::One]),
        SourceWord::PrevAddress => WordSource::Trace(TraceLayout::prev_address()),
        SourceWord::PrevFT2 => WordSource::Trace(TraceLayout::prev_ft2()),
    }
}

fn factor_column(columns: &TraceLayout, factor: Factor) -> Result<usize, RouterError> {
    Ok(match factor {
        Factor::Variant => columns.variant(),
        Factor::Pos(digit) => columns.pos(usize::from(digit)).ok_or(RouterError::Column {
            column: usize::from(digit),
            columns: columns.pos_digits(),
        })?,
        Factor::ShiftKind => columns.shift_kind(),
        Factor::AccessKind => columns.access_kind(),
        Factor::KeyKind => columns.key_kind(),
        Factor::Branch => columns.branch(),
        Factor::ShouldBranch => columns.should_branch(),
    })
}

/// Converts the verifier-owned source lists, variable maps and route supports into
/// checked shapes in `ROUTERS` order. Passes additionally check columns against the source.
pub fn router_shapes(
    columns: &TraceLayout,
    layout: &Layout,
    tensors: &RouteTensors,
) -> Result<Vec<RouterShape>, KernelError<F128>> {
    ROUTERS
        .into_iter()
        .map(|router| {
            let route = tensors.entries(router).map_err(KernelError::backend)?;
            let log_outputs = COLUMN_VARIABLES;
            Ok(router_shape(
                columns,
                layout,
                router,
                route,
                log_outputs,
                tensors.straddle_load(),
            )
            .map_err(BinaryJoltKernelError::from)?)
        })
        .collect()
}

/// Source word `n` of a router as the kernels read it. For `Variant`,
/// `Bits` column `y` is source index `512 + y` (word 8 is `Inc`) and the constant is
/// source 768.
fn source_words(
    columns: &TraceLayout,
    layout: &Layout,
    description: &SourceList,
) -> Result<Vec<WordSource>, RouterError> {
    let mut words: Vec<_> = description.words.iter().copied().map(word_slot).collect();
    let Some(committed) = &description.committed else {
        return Ok(words);
    };
    let bits = VARIANT_BITS_SOURCE / 64..VARIANT_ONE_SOURCE / 64;
    let end = 64 * (bits.end - bits.start);
    if words.len() != bits.start + 1 || committed.start < 64 || committed.end > end {
        return Err(RouterError::Column {
            column: committed.end,
            columns: end,
        });
    }
    for word in words.len()..bits.end {
        let mut entries = Vec::new();
        for y in committed.clone().filter(|y| y / 64 + bits.start == word) {
            let (column, value) = columns.committed(y).ok_or(RouterError::Column {
                column: y,
                columns: layout.used_columns(),
            })?;
            entries.resize(y % 64, BitEntry::Zero);
            entries.push(BitEntry::Indicator { column, value });
        }
        words.push(if entries.is_empty() {
            WordSource::Zero
        } else {
            WordSource::Bits(entries)
        });
    }
    words.push(WordSource::Bits(vec![BitEntry::One]));
    Ok(words)
}

fn router_shape(
    columns: &TraceLayout,
    layout: &Layout,
    router: Router,
    route: Vec<RouteEntry>,
    log_outputs: usize,
    straddle_load: bool,
) -> Result<RouterShape, RouterError> {
    let description = source_list(router, layout, straddle_load);
    let mut words = source_words(columns, layout, &description)?;
    let word_slots = word_slots_for(router, layout.configuration());
    words.resize(1 << word_slots.len(), WordSource::Zero);
    let selectors = selector_slots_for(router, layout.configuration());
    let mut start = 0;
    let mut factors = Vec::with_capacity(description.factors.len());
    for &factor in description.factors {
        let column = factor_column(columns, factor)?;
        let width =
            factor_bits(factor, layout.configuration()).map_err(|_| RouterError::Column {
                column,
                columns: columns.pos_digits(),
            })?;
        let end = start + width;
        let slots = selectors.get(start..end).ok_or(RouterError::FactorWidth {
            column,
            expected: end,
            actual: selectors.len(),
        })?;
        factors.push(SelectorFactor {
            column,
            slots: slots.to_vec(),
        });
        start = end;
    }
    RouterShape::new(RouterShapeRequest {
        slots: SHORT_VARIABLES,
        sources: words,
        factors,
        word_slots: word_slots.collect(),
        log_outputs,
        route,
    })
}
