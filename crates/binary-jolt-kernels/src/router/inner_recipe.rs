//! Checked numeric contract for device inner preparation. BP supplies shapes
//! converted from the verifier's canonical route tensors; BC interprets the
//! descriptor and owns its device allocations.

use super::shape::{BitEntry, RouterShape, SlotVariable, WordSource};
use crate::source::layout::TraceLayout;
use crate::source::{ColumnDecode, TraceDecodePlan, TraceDecoder};
use binary_jolt_arith::bytecode::variant_code;
use binary_jolt_arith::{Configuration, Layout, Variant, MAX_CHUNKS};
use std::mem::size_of;
use thiserror::Error;

pub const INNER_DESCRIPTOR_BYTES: usize = 8192;
/// Every RAM chunk, the two position chunks and KeysDiffer: `Layout` splits the
/// RAM index into at most `MAX_CHUNKS` chunks. `cuda/inner/inner.cu` `launchable`
/// repeats this bound.
pub const INNER_HISTOGRAMS: usize = MAX_CHUNKS + Layout::POS_RA.len() + 1;

#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum InnerFoldError {
    #[error("device inner recipe is outside its checked descriptor surface: {0}")]
    Surface(&'static str),
    #[error("device inner capacity arithmetic overflow")]
    Overflow,
}

/// Byte offsets of the zero-padded descriptor sections. Records are encoded
/// little endian; headers contain sixteen u32s and other records four u32s.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InnerDescriptorLayout {
    pub shapes: u32,
    pub words: u32,
    pub bits: u32,
    pub factors: u32,
    pub histograms: u32,
    pub kinds: u32,
    pub columns: u32,
    pub direct: u32,
    pub controls: u32,
    pub used_bytes: u32,
}

/// Selectors, cycle words and row words of the five shapes in ROUTERS order:
/// the only representations the device fold is frozen to.
const RV64I_SHAPES: [(usize, usize, usize); 5] =
    [(64, 5, 4), (512, 1, 0), (128, 2, 0), (512, 3, 0), (1, 2, 0)];
/// Fused Zicclsm adds the increment to Memory's cycle words.
const ZICCLSM_SHAPES: [(usize, usize, usize); 5] =
    [(64, 5, 4), (512, 1, 0), (128, 3, 0), (512, 3, 0), (1, 2, 0)];
/// Index of the Branch shape in ROUTERS order.
const BRANCH: usize = 4;

#[derive(Clone, Debug)]
pub struct InnerFoldRecipe {
    trace: TraceLayout,
    decode: TraceDecodePlan,
    descriptor: [u8; INNER_DESCRIPTOR_BYTES],
    descriptor_layout: InnerDescriptorLayout,
    shapes: Vec<[u32; 16]>,
    words: Vec<[u32; 4]>,
    histograms: Vec<[u32; 4]>,
    route_indices: Vec<u32>,
    route_words: usize,
    outputs: usize,
    fold_cells: usize,
    cycle_cells: usize,
    row_bucket_cells: usize,
    direct_cells: usize,
    bytecode_marginal_cells: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InnerFoldCapacity {
    pub cycles: usize,
    pub rows: usize,
    pub shards: usize,
    pub cycle_cells: usize,
    pub padded_cycle_cells: usize,
    pub padded_rows: usize,
    pub row_bucket_cells: usize,
    pub fold_cells: usize,
    pub equality_cells: usize,
    pub direct_cells: usize,
    pub bytecode_marginal_cells: usize,
    pub cycle_bytes: usize,
    pub row_weight_bytes: usize,
    pub row_bucket_bytes: usize,
    pub equality_bytes: usize,
    pub direct_bytes: usize,
    pub bytecode_marginal_bytes: usize,
    pub pair_bytes: usize,
    pub control_reply_bytes: usize,
    pub scratch_bytes: usize,
    pub fold_bytes: usize,
    pub static_bytes: usize,
}

fn narrow(value: usize) -> Result<u32, InnerFoldError> {
    u32::try_from(value).map_err(|_| InnerFoldError::Overflow)
}

fn add(a: usize, b: usize) -> Result<usize, InnerFoldError> {
    a.checked_add(b).ok_or(InnerFoldError::Overflow)
}

fn mul(a: usize, b: usize) -> Result<usize, InnerFoldError> {
    a.checked_mul(b).ok_or(InnerFoldError::Overflow)
}

fn aligned(value: usize, alignment: usize) -> Result<usize, InnerFoldError> {
    Ok(add(value, alignment - 1)? / alignment * alignment)
}

impl InnerFoldRecipe {
    /// Configurations whose trace and static columns have native source forms.
    /// Present binary-family records require separate admission by the caller.
    pub fn supports_configuration(configuration: Configuration) -> bool {
        configuration.selector_bits() == 6
            && configuration.variant_count() <= TraceDecodePlan::VARIANT_ROWS
            && configuration.log_register_count() == 5
    }

    /// `shapes` must be the five canonical shapes in ROUTERS order. The recipe
    /// checks the bounded representation, not association with the intended
    /// relation: BP obtains that association from its verifier route tensors.
    pub fn new(
        trace: &TraceLayout,
        shapes: &[RouterShape],
        outputs: usize,
    ) -> Result<Self, InnerFoldError> {
        let surface = InnerFoldError::Surface;
        if shapes.len() != 5 || outputs != trace.layout().witness_columns() {
            return Err(surface("shape count or output domain"));
        }
        let configuration = trace.layout().configuration();
        if !Self::supports_configuration(configuration) {
            return Err(surface("configuration"));
        }
        if trace.layout().log_sheets() != 0 || trace.fields().packed::<u64>().is_err() {
            return Err(surface("single-sheet u64 source required"));
        }
        if !(1..=22).contains(&trace.layout().log_K_bytecode())
            || !(5..=26).contains(&trace.layout().log_K_ram())
        {
            return Err(surface("bytecode/RAM geometry"));
        }
        let decode = TraceDecoder::new(trace)
            .map_err(|_| surface("source decoder"))?
            .plan();
        if decode.kind_stride < 4 || TraceDecodePlan::VARIANT_ROWS != 64 {
            return Err(surface("kind decoder"));
        }
        let mut kinds = [[0; 4]; 64];
        for (row, values) in kinds
            .iter_mut()
            .zip(decode.kinds.chunks_exact(decode.kind_stride))
        {
            row.copy_from_slice(&values[..4]);
        }
        let mut histograms = Vec::new();
        let mut direct_cells = 0;
        for column in trace
            .ram_chunks()
            .iter()
            .copied()
            .chain((0..trace.pos_digits()).filter_map(|digit| trace.pos(digit)))
            .chain([trace.keys_differ()])
        {
            let width = trace.bits(column).ok_or(surface("histogram column"))?;
            let cells = 1usize
                .checked_shl(narrow(width)?)
                .ok_or(InnerFoldError::Overflow)?;
            histograms.push([
                narrow(column)?,
                narrow(width)?,
                narrow(direct_cells)?,
                narrow(direct_cells)?,
            ]);
            direct_cells = add(direct_cells, cells)?;
        }
        if histograms.len() > INNER_HISTOGRAMS {
            return Err(surface("histogram descriptor count"));
        }
        // The direct KeysDiffer histogram has one cell. Variant additionally
        // records ShouldBranch and JalrLowBit, independently of factor presence.
        let metadata_cells = add(direct_cells, 2)?;
        let mut words = Vec::new();
        let mut bits = Vec::new();
        let mut factors = Vec::new();
        let mut headers = Vec::new();
        let mut fold_cells = 0;
        let mut cycle_cells = 0;
        let mut row_bucket_cells = 0;
        let mut shape_counts = Vec::new();
        for (index, shape) in shapes.iter().enumerate() {
            if shape.slots() > 31 || shape.log_outputs() != outputs.ilog2() as usize {
                return Err(surface("shape slots or output domain"));
            }
            let selector_slots: Vec<_> = shape
                .factors()
                .iter()
                .flat_map(|factor| factor.slots.iter().copied())
                .collect();
            if shape.word_slots().windows(2).any(|pair| pair[0] >= pair[1])
                || selector_slots.windows(2).any(|pair| pair[0] >= pair[1])
            {
                return Err(surface("nonmonotone word or selector slots"));
            }
            let mut source_mask = 0u32;
            let mut word_mask = 0u32;
            let mut selector_mask = 0u32;
            for &(slot, variable) in shape.slot_map() {
                match variable {
                    SlotVariable::Bit(_) => source_mask |= 1u32 << slot,
                    SlotVariable::Word(_) => {
                        source_mask |= 1u32 << slot;
                        word_mask |= 1u32 << slot;
                    }
                    SlotVariable::Selector { .. } => selector_mask |= 1u32 << slot,
                }
            }
            let bank_start = words.len();
            let mut cycle_words = 0;
            let mut row_words = 0;
            for word in shape.sources() {
                let record = match word {
                    WordSource::Trace(source) => {
                        if *source >= TraceLayout::TRACE_WORDS {
                            return Err(surface("trace word"));
                        }
                        cycle_words += 1;
                        [1, narrow(*source)?, 0, 0]
                    }
                    WordSource::Bytecode(source) => {
                        if *source >= TraceLayout::BYTECODE_WORDS {
                            return Err(surface("bytecode word"));
                        }
                        if index == 0 {
                            row_words += 1;
                        } else {
                            cycle_words += 1;
                        }
                        [2, narrow(*source)?, 0, 0]
                    }
                    WordSource::Bits(entries) => {
                        let start = bits.len();
                        for entry in entries {
                            bits.push(match *entry {
                                BitEntry::Zero => [0, 0, 0, 0],
                                BitEntry::One => [1, 0, 0, 0],
                                BitEntry::Indicator { column, value }
                                | BitEntry::DigitBit { column, bit: value } => {
                                    let width = trace.bits(column).ok_or(surface("bit column"))?;
                                    let is_bit = matches!(entry, BitEntry::DigitBit { .. });
                                    if (is_bit && value >= width)
                                        || (!is_bit && value >= (1usize << width))
                                    {
                                        return Err(surface("bit value"));
                                    }
                                    let offset = if let Some(histogram) =
                                        histograms.iter().find(|h| h[0] as usize == column)
                                    {
                                        histogram[3] as usize
                                    } else if column == trace.should_branch() {
                                        direct_cells
                                    } else if column == trace.jalr_low_bit() {
                                        direct_cells + 1
                                    } else {
                                        return Err(surface("unsupported metadata column"));
                                    };
                                    [
                                        if is_bit { 3 } else { 2 },
                                        narrow(column)?,
                                        narrow(value)?,
                                        narrow(offset)?,
                                    ]
                                }
                            });
                        }
                        [3, 0, narrow(start)?, narrow(entries.len())?]
                    }
                    WordSource::Zero => [0; 4],
                };
                words.push(record);
            }
            let factor_start = factors.len();
            let mut selector_shift = 0;
            for factor in shape.factors() {
                if trace.bits(factor.column) != Some(factor.slots.len()) {
                    return Err(surface("selector width"));
                }
                let presence = match decode.columns.get(factor.column) {
                    Some(ColumnDecode::Field(field)) => u32::from(field.add == 0),
                    Some(ColumnDecode::Kind { selector }) if *selector < 4 => {
                        2 + narrow(*selector)?
                    }
                    _ => return Err(surface("selector decoder")),
                };
                factors.push([
                    narrow(factor.column)?,
                    narrow(factor.slots.len())?,
                    narrow(selector_shift)?,
                    presence,
                ]);
                selector_shift += factor.slots.len();
            }
            headers.push([
                narrow(selector_shift)?,
                narrow(shape.selectors())?,
                source_mask,
                word_mask,
                selector_mask,
                narrow(fold_cells)?,
                narrow(shape.fold_len())?,
                narrow(bank_start)?,
                narrow(shape.sources().len())?,
                narrow(factor_start)?,
                narrow(shape.factors().len())?,
                narrow(cycle_cells)?,
                narrow(row_bucket_cells)?,
                0,
                0,
                narrow(cycle_words)?,
            ]);
            fold_cells = add(fold_cells, shape.fold_len())?;
            cycle_cells = add(cycle_cells, mul(mul(shape.selectors(), cycle_words)?, 256)?)?;
            row_bucket_cells = add(
                row_bucket_cells,
                mul(mul(shape.selectors(), row_words)?, 256)?,
            )?;
            shape_counts.push((shape.selectors(), cycle_words, row_words));
        }
        let (frozen, word_cap) = if configuration.zicclsm() {
            (ZICCLSM_SHAPES, 27)
        } else {
            (RV64I_SHAPES, 25)
        };
        if shape_counts != frozen {
            return Err(surface("frozen word/selector layout"));
        }
        if words.len() > word_cap || factors.len() > 15 {
            return Err(surface("descriptor count"));
        }
        if configuration.ap() {
            // The Exit term adds the row's two Branch PCs at the one selector.
            let pcs = [
                WordSource::Bytecode(TraceLayout::fall_through_pc()),
                WordSource::Bytecode(TraceLayout::pc_plus_imm()),
            ];
            if shapes[BRANCH].sources() != pcs || shapes[BRANCH].selectors() != 1 {
                return Err(surface("Branch shape carrying Exit"));
            }
        }
        headers[0][13] = narrow(cycle_cells)?;
        cycle_cells = add(cycle_cells, mul(64, metadata_cells)?)?;
        for (header, shape) in headers.iter_mut().zip(shapes) {
            header[14] = narrow(cycle_cells)?;
            cycle_cells = add(cycle_cells, shape.selectors())?;
        }
        let direct_base = cycle_cells;
        cycle_cells = add(cycle_cells, direct_cells)?;
        let mut direct: Vec<[u32; 4]> = Vec::new();
        for committed in trace.layout().direct_columns().iter() {
            let (column, value) = trace
                .committed(committed)
                .ok_or(surface("direct committed column"))?;
            let (base, tag) =
                if let Some(histogram) = histograms.iter().find(|h| h[0] as usize == column) {
                    (histogram[2] as usize, 0)
                } else {
                    let mut base = 0;
                    let mut found = None;
                    for &bytecode in trace.bytecode_chunks() {
                        if bytecode == column {
                            found = Some(base);
                            break;
                        }
                        base += 1usize
                            << trace
                                .bits(bytecode)
                                .ok_or(surface("bytecode marginal width"))?;
                    }
                    (found.ok_or(surface("direct marginal column"))?, 1)
                };
            let output = add(Layout::INNER_BITS_START, committed)?;
            let source = add(base, value)?;
            if let Some(last) = direct.last_mut().filter(|last| {
                last[3] == tag
                    && last[0] as usize + last[2] as usize == output
                    && last[1] as usize + last[2] as usize == source
            }) {
                last[2] += 1;
            } else {
                direct.push([narrow(output)?, narrow(source)?, 1, tag]);
            }
        }
        let route_words = fold_cells.div_ceil(64);
        let route_indices = build_route_indices(shapes, &headers, outputs, fold_cells)?;
        let mut encoded = Vec::new();
        let mut section = |records: &[[u32; 4]]| -> Result<u32, InnerFoldError> {
            let start = narrow(encoded.len())?;
            for record in records {
                for word in record {
                    encoded.extend(word.to_le_bytes());
                }
            }
            Ok(start)
        };
        let shape_records: Vec<_> = headers
            .iter()
            .flat_map(|h| h.as_chunks::<4>().0.iter().copied())
            .collect();
        let shapes_offset = section(&shape_records)?;
        let words_offset = section(&words)?;
        let bits_offset = section(&bits)?;
        let factors_offset = section(&factors)?;
        let histograms_offset = section(&histograms)?;
        let kinds_offset = narrow(encoded.len())?;
        for row in kinds {
            for value in row {
                encoded.extend(value.to_le_bytes());
            }
        }
        let columns_offset = narrow(encoded.len())?;
        for column in &decode.columns {
            let record = match column {
                ColumnDecode::Field(field) => [
                    0,
                    narrow(field.shift)?,
                    narrow(field.mask as usize)?,
                    u32::from(field.add),
                ],
                ColumnDecode::Kind { selector } => [1, narrow(*selector)?, 0, 0],
                ColumnDecode::Register { slot } => [2, narrow(*slot)?, 0, 0],
            };
            for word in record {
                encoded.extend(word.to_le_bytes());
            }
        }
        let direct_offset = narrow(encoded.len())?;
        for record in &direct {
            for word in record {
                encoded.extend(word.to_le_bytes());
            }
        }
        // Bytecode stores catalogue variant codes, while packed trace digits
        // use selectors dense in the configured variant set.
        let row_variants_offset = narrow(encoded.len())?;
        let mut row_variants = [0u8; Variant::SELECTOR_ROWS + 1];
        for variant in configuration.variants() {
            let selector = configuration
                .selector(variant)
                .ok_or(surface("row variant selector"))?;
            row_variants[usize::from(variant_code(Some(variant)))] =
                u8::try_from(selector + 1).map_err(|_| InnerFoldError::Overflow)?;
        }
        encoded.extend(row_variants);
        encoded.resize(aligned(encoded.len(), size_of::<u32>())?, 0);
        let controls_offset = narrow(encoded.len())?;
        let controls = [
            narrow(direct_base)?,
            narrow(metadata_cells)?,
            narrow(direct_cells)?,
            narrow(fold_cells)?,
            narrow(outputs)?,
            narrow(decode.variant.shift)?,
            narrow(decode.variant.mask as usize)?,
            narrow(decode.bytecode_index.shift)?,
            narrow(decode.bytecode_index.mask as usize)?,
            narrow(decode.columns.len())?,
            narrow(direct.len())?,
            narrow(trace.should_branch())?,
            narrow(trace.jalr_low_bit())?,
            row_variants_offset,
        ];
        for word in controls {
            encoded.extend(word.to_le_bytes());
        }
        let used_bytes = narrow(encoded.len())?;
        let mut descriptor = [0u8; INNER_DESCRIPTOR_BYTES];
        descriptor
            .get_mut(..encoded.len())
            .ok_or(surface("descriptor bytes"))?
            .copy_from_slice(&encoded);
        let bytecode_marginal_cells = trace
            .layout()
            .bytecode_ra()
            .iter()
            .try_fold(0usize, |sum, chunk| add(sum, 1usize << chunk.bits()))?;
        Ok(Self {
            trace: trace.clone(),
            decode,
            descriptor,
            descriptor_layout: InnerDescriptorLayout {
                shapes: shapes_offset,
                words: words_offset,
                bits: bits_offset,
                factors: factors_offset,
                histograms: histograms_offset,
                kinds: kinds_offset,
                columns: columns_offset,
                direct: direct_offset,
                controls: controls_offset,
                used_bytes,
            },
            shapes: headers,
            words,
            histograms,
            route_indices,
            route_words,
            outputs,
            fold_cells,
            cycle_cells,
            row_bucket_cells,
            direct_cells,
            bytecode_marginal_cells,
        })
    }

    pub fn descriptor(&self) -> &[u8; INNER_DESCRIPTOR_BYTES] {
        &self.descriptor
    }
    pub fn descriptor_layout(&self) -> InnerDescriptorLayout {
        self.descriptor_layout
    }
    pub fn shape_headers(&self) -> &[[u32; 16]] {
        &self.shapes
    }
    pub fn word_descriptors(&self) -> &[[u32; 4]] {
        &self.words
    }
    pub fn histogram_descriptors(&self) -> &[[u32; 4]] {
        &self.histograms
    }
    /// CSR offsets followed by fold indices; repeated incidences cancel by XOR.
    pub fn route_indices(&self) -> &[u32] {
        &self.route_indices
    }
    pub fn route_words(&self) -> usize {
        self.route_words
    }
    /// Dense output-to-fold incidence; repeated incidences cancel by XOR.
    pub fn route_matrix(&self) -> Vec<u64> {
        dense_route_matrix(&self.route_indices, self.outputs, self.route_words)
    }
    pub fn trace_layout(&self) -> &TraceLayout {
        &self.trace
    }
    pub fn matches_layout(&self, trace: &TraceLayout) -> bool {
        self.trace.layout() == trace.layout()
    }
    pub fn decode_plan(&self) -> &TraceDecodePlan {
        &self.decode
    }
    /// Whether the Branch selector includes the additive Exit term.
    pub fn carries_exit(&self) -> bool {
        self.trace.layout().configuration().ap()
    }

    pub fn capacity(
        &self,
        cycles: usize,
        rows: usize,
    ) -> Result<InnerFoldCapacity, InnerFoldError> {
        if !(2..=1 << 26).contains(&cycles)
            || !cycles.is_power_of_two()
            || rows != 1usize << self.trace.layout().log_K_bytecode()
        {
            return Err(InnerFoldError::Surface("cycle or bytecode row domain"));
        }
        let shards = cycles.div_ceil(256).min(4);
        let padded_cycle_cells = aligned(self.cycle_cells, 16)?;
        let padded_rows = aligned(rows, 16)?;
        let log_t = cycles.ilog2();
        let equality_cells = add(1usize << log_t.div_ceil(2), 1usize << (log_t / 2))?;
        let cycle_bytes = mul(mul(16, shards + 1)?, padded_cycle_cells)?;
        let row_weight_bytes = mul(mul(16, shards + 1)?, padded_rows)?;
        let row_bucket_bytes = mul(mul(16, shards + 1)?, self.row_bucket_cells)?;
        let equality_bytes = aligned(mul(16, equality_cells)?, 256)?;
        let direct_bytes = aligned(mul(16, self.direct_cells)?, 256)?;
        let bytecode_marginal_bytes = aligned(mul(16, self.bytecode_marginal_cells)?, 256)?;
        let pair_bytes = mul(96, self.outputs)?;
        let control_reply_bytes = 4096 + 256;
        let scratch_bytes = [
            cycle_bytes,
            row_weight_bytes,
            row_bucket_bytes,
            equality_bytes,
            direct_bytes,
            bytecode_marginal_bytes,
            pair_bytes,
            control_reply_bytes,
        ]
        .into_iter()
        .try_fold(0, add)?;
        // B22 adds three B20 domains to the row-weight banks. At T26 the
        // four shards and merged bank require 16 * 5 bytes per row.
        let scratch_cap = (256 << 20) + 16 * 5 * ((1 << 22) - (1 << 20));
        if scratch_bytes > scratch_cap {
            return Err(InnerFoldError::Surface("B22 scratch cap"));
        }
        let fold_bytes = mul(16, self.fold_cells)?;
        let static_bytes = add(
            aligned(mul(8, self.outputs * self.route_words)?, 256)?,
            INNER_DESCRIPTOR_BYTES,
        )?;
        Ok(InnerFoldCapacity {
            cycles,
            rows,
            shards,
            cycle_cells: self.cycle_cells,
            padded_cycle_cells,
            padded_rows,
            row_bucket_cells: self.row_bucket_cells,
            fold_cells: self.fold_cells,
            equality_cells,
            direct_cells: self.direct_cells,
            bytecode_marginal_cells: self.bytecode_marginal_cells,
            cycle_bytes,
            row_weight_bytes,
            row_bucket_bytes,
            equality_bytes,
            direct_bytes,
            bytecode_marginal_bytes,
            pair_bytes,
            control_reply_bytes,
            scratch_bytes,
            fold_bytes,
            static_bytes,
        })
    }
}

/// Builds CSR offsets followed by fold indices over `outputs` output columns,
/// checking every incidence against `cell_bound`.
pub(super) fn build_route_indices(
    shapes: &[RouterShape],
    headers: &[[u32; 16]],
    outputs: usize,
    cell_bound: usize,
) -> Result<Vec<u32>, InnerFoldError> {
    let mut indices = vec![0u32; outputs + 1];
    for shape in shapes {
        for entry in shape.route() {
            let count = &mut indices[entry.column + 1];
            *count = count.checked_add(1).ok_or(InnerFoldError::Overflow)?;
        }
    }
    for output in 0..outputs {
        indices[output + 1] = indices[output + 1]
            .checked_add(indices[output])
            .ok_or(InnerFoldError::Overflow)?;
    }
    let mut cursors = indices[..outputs].to_vec();
    indices.resize(add(outputs + 1, indices[outputs] as usize)?, 0);
    for (shape, header) in shapes.iter().zip(headers) {
        for entry in shape.route() {
            let bit = add(
                header[5] as usize,
                shape.fold_index(entry.source, entry.selector),
            )?;
            if bit >= cell_bound {
                return Err(InnerFoldError::Surface("route outside the fold cells"));
            }
            let cursor = &mut cursors[entry.column];
            indices[outputs + 1 + *cursor as usize] = narrow(bit)?;
            *cursor += 1;
        }
    }
    Ok(indices)
}

/// Dense output-to-fold incidence from CSR indices; repeated incidences cancel by XOR.
pub(super) fn dense_route_matrix(indices: &[u32], outputs: usize, route_words: usize) -> Vec<u64> {
    let mut matrix = vec![0u64; outputs * route_words];
    for output in 0..outputs {
        for index in indices[output]..indices[output + 1] {
            let bit = indices[outputs + 1 + index as usize] as usize;
            matrix[output * route_words + bit / 64] ^= 1 << (bit % 64);
        }
    }
    matrix
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "fixture construction fails the test")]
mod tests;
