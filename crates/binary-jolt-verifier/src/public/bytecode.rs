//! Bytecode folds reconstruct the codec lanes and unmasked PC geometry.

mod halt;
pub use halt::HaltSuccessor;
pub(crate) use halt::HALT_COEFFICIENT_MAX;

use binary_jolt_arith::lanes::LaneLayout;
use binary_jolt_arith::{
    BitsRow, Bytecode, BytecodeRow, Codec, Configuration, Grid, KindSelector, Stride, Variant,
    SHEET_COLUMNS,
};
use jolt_field::JoltField;
#[cfg(not(target_os = "zkvm"))]
use rayon::prelude::{IndexedParallelIterator, ParallelIterator, ParallelSlice};

use crate::claims::bytecode_read::{
    BytecodeConsumer, BytecodeReadAddressChallenges, BytecodeReadAddressInputClaims,
};
use crate::ids::Router;
use crate::points::{self, PointsError, WordLift};
use crate::public::routes::{factor_slots, Factor, SHORT_VARIABLES};
use binary_jolt_arith::straddle::kind_code;
use std::ops::Range;
use std::sync::Arc;

/// Folds the `SHEET_COLUMNS` lanes of a packed static face.
/// The rows must have exactly the cube size of the low-variable-first point.
#[expect(
    clippy::indexing_slicing,
    reason = "each encoded u64 is paired with 64 columns; trailing_zeros of a nonzero u64 is below 64"
)]
pub fn packed_columns<F: JoltField>(
    rows: &[BitsRow],
    point: &[F],
) -> Result<[F; SHEET_COLUMNS], PointsError> {
    let equality = points::equality_table(point)?;
    if rows.len() != equality.len() {
        return Err(PointsError::Dimension {
            expected: equality.len(),
            actual: rows.len(),
        });
    }
    let fold = |rows: &[BitsRow], weights: &[F]| {
        let mut sums = [F::zero(); SHEET_COLUMNS];
        for (row, weight) in rows.iter().zip(weights) {
            for (word_columns, mut bits) in sums
                .as_chunks_mut::<64>()
                .0
                .iter_mut()
                .zip(row.iter().copied())
            {
                while bits != 0 {
                    word_columns[bits.trailing_zeros() as usize] += *weight;
                    bits &= bits - 1;
                }
            }
        }
        sums
    };
    let reduce = |mut sums: [F; SHEET_COLUMNS], other: [F; SHEET_COLUMNS]| {
        for (sum, value) in sums.iter_mut().zip(other) {
            *sum += value;
        }
        sums
    };
    const CHUNK_ROWS: usize = 4096;
    #[cfg(not(target_os = "zkvm"))]
    if rayon::current_num_threads() > 1 && rows.len() > CHUNK_ROWS {
        return Ok(rows
            .par_chunks(CHUNK_ROWS)
            .zip(equality.par_chunks(CHUNK_ROWS))
            .map(|(rows, weights)| fold(rows, weights))
            .reduce(|| [F::zero(); SHEET_COLUMNS], reduce));
    }
    Ok(rows
        .chunks(CHUNK_ROWS)
        .zip(equality.chunks(CHUNK_ROWS))
        .map(|(rows, weights)| fold(rows, weights))
        .fold([F::zero(); SHEET_COLUMNS], reduce))
}

/// Folds the static bytecode sheet at the address point.
pub fn packed_bytecode_columns<F: JoltField>(
    rows: &[BitsRow],
    point: &[F],
    configuration: Configuration,
) -> Result<Vec<F>, PointsError> {
    if point.len() > configuration.max_log_bytecode() {
        return Err(PointsError::Dimension {
            expected: configuration.max_log_bytecode(),
            actual: point.len(),
        });
    }
    Ok(packed_columns(rows, point)?.to_vec())
}

/// The table batch `memory.bytecode` reads: its packed rows, the codec that
/// packed them and the geometry of its address domain, taken together from one
/// program so the halt check, the column fold and the lane reconstruction agree.
/// A committed program has no rows here; the proof opens its columns.
#[derive(Clone, Copy, Debug)]
pub struct BytecodeView<'a> {
    rows: Option<&'a [BitsRow]>,
    codec: Codec,
    log_K: usize,
    extent: u64,
}

impl<'a> BytecodeView<'a> {
    pub(crate) fn new(
        rows: Option<&'a [BitsRow]>,
        codec: Codec,
        log_K: usize,
        extent: u64,
    ) -> Self {
        Self {
            rows,
            codec,
            log_K,
            extent,
        }
    }

    pub fn rows(&self) -> Option<&'a [BitsRow]> {
        self.rows
    }

    pub fn codec(&self) -> &Codec {
        &self.codec
    }

    pub fn configuration(&self) -> Configuration {
        self.codec.configuration()
    }

    pub fn pc_base(&self) -> u64 {
        self.codec.pc_base()
    }

    pub fn log_K(&self) -> usize {
        self.log_K
    }

    pub fn extent(&self) -> u64 {
        self.extent
    }
}

/// Earlier points needed by both phases. `new` validates their dimensions and
/// derives the overlapping kind points from the short point of batch `router.slots`.
#[derive(Clone)]
pub struct BytecodeReadPoints<F> {
    pub r_bit: Vec<F>,
    pub q_variant: Vec<F>,
    pub q_shift: Vec<F>,
    pub q_access: Vec<F>,
    pub q_key: Vec<F>,
    pub a_reg: Vec<F>,
    pub r_3: Vec<F>,
    pub r_4: Vec<F>,
    pub r_5: Vec<F>,
}

/// Coordinates of the native 32-address `Rs1Ra` point, a prefix of `a_reg`.
const RS1_VARIABLES: usize = Configuration::RV64I.log_register_count();

impl<F: JoltField> BytecodeReadPoints<F> {
    /// The `rv64i` points, with a five-coordinate register point.
    pub fn new(
        x: &[F],
        a_reg: Vec<F>,
        r_3: Vec<F>,
        r_4: Vec<F>,
        r_5: Vec<F>,
    ) -> Result<Self, PointsError> {
        Self::configured(Configuration::RV64I, x, a_reg, r_3, r_4, r_5)
    }

    /// Points whose register point has the configuration's
    /// `log_register_count` coordinates.
    pub fn configured(
        configuration: Configuration,
        x: &[F],
        a_reg: Vec<F>,
        r_3: Vec<F>,
        r_4: Vec<F>,
        r_5: Vec<F>,
    ) -> Result<Self, PointsError> {
        if x.len() != SHORT_VARIABLES {
            return Err(PointsError::Dimension {
                expected: SHORT_VARIABLES,
                actual: x.len(),
            });
        }
        let slice = |slots: Range<usize>| {
            x.get(slots.clone())
                .map(<[F]>::to_vec)
                .ok_or(PointsError::Dimension {
                    expected: slots.end,
                    actual: x.len(),
                })
        };
        let points = Self {
            r_bit: slice(0..6)?,
            q_variant: slice(factor_slots(Router::Variant, Factor::Variant)?)?,
            q_shift: slice(factor_slots(Router::Shift, Factor::ShiftKind)?)?,
            q_access: slice(factor_slots(Router::Memory, Factor::AccessKind)?)?,
            q_key: slice(factor_slots(Router::Compare, Factor::KeyKind)?)?,
            a_reg,
            r_3,
            r_4,
            r_5,
        };
        points.validate_for(configuration)?;
        Ok(points)
    }

    pub fn validate(&self) -> Result<(), PointsError> {
        self.validate_for(Configuration::RV64I)
    }

    pub fn validate_for(&self, configuration: Configuration) -> Result<(), PointsError> {
        for (point, expected) in [
            (&self.r_bit, 6),
            (&self.q_variant, Variant::SELECTOR_BITS),
            (&self.q_shift, KindSelector::Shift.bits()),
            (&self.q_access, KindSelector::Access.bits()),
            (&self.q_key, KindSelector::Key.bits()),
            (&self.a_reg, configuration.log_register_count()),
            (&self.r_4, self.r_3.len()),
            (&self.r_5, self.r_3.len()),
        ] {
            if point.len() != expected {
                return Err(PointsError::Dimension {
                    expected,
                    actual: point.len(),
                });
            }
        }
        Ok(())
    }

    /// Rs1 reads the native five-coordinate prefix of `a_reg`; Rs2 and Rd read
    /// all of it.
    pub fn input_points(
        &self,
        configuration: Configuration,
    ) -> BytecodeReadAddressInputClaims<Vec<F>> {
        let word = || self.r_bit.iter().chain(&self.r_3).copied().collect();
        let router = |point: &[F]| point.iter().chain(&self.r_3).copied().collect();
        let read = || self.a_reg.iter().chain(&self.r_4).copied().collect();
        let rs1 = self
            .a_reg
            .iter()
            .take(RS1_VARIABLES)
            .chain(&self.r_4)
            .copied()
            .collect();
        BytecodeReadAddressInputClaims {
            imm: word(),
            fall_through_pc: word(),
            pc_plus_imm: word(),
            pc: word(),
            next_pc: word(),
            variant: router(&self.q_variant),
            shift_kind: router(&self.q_shift),
            access_kind: router(&self.q_access),
            key_kind: router(&self.q_key),
            branch: self.r_3.clone(),
            rs1_ra: rs1,
            rs2_ra: read(),
            rd_wa_read: read(),
            rd_wa_write: self.a_reg.iter().chain(&self.r_5).copied().collect(),
            store: self.r_5.clone(),
            exit: configuration.ap().then(|| self.r_3.clone()),
            advice: None,
            pair: None,
            rs1_reflected: None,
            rs2_reflected: None,
            rd_read_reflected: None,
            rd_write_reflected: None,
        }
    }
}

/// Prepared public weights. Word coefficients scale bit weights before byte
/// tables are built; kind and register coefficients scale small selector tables.
pub struct BytecodeWeights<F: JoltField> {
    configuration: Configuration,
    extent: u64,
    consumers: Vec<(BytecodeConsumer, F)>,
    pair: Option<F>,
    lift: Arc<WordLift<F>>,
    imm: WordLift<F>,
    fall_through_pc: WordLift<F>,
    pc_plus_imm: WordLift<F>,
    coefficient_pc: F,
    coefficient_ft: F,
    variant: Vec<[F; 2]>,
    rs1: Vec<F>,
    rs2: Vec<F>,
    rd_read: Vec<F>,
    rd_write: Vec<F>,
    pc_folds: [F; 2],
}

/// The bounded numerical weights of [`BytecodeWeights::row_parts`]. Word maps
/// are unscaled lift, immediate, fall-through and PC-plus-immediate, in order.
/// Variant entries are router/store pairs indexed by the canonical variant;
/// invalid rows have no variant entry. Register maps are rs1, rs2, rd-read and
/// rd-write. Scalars are the geometric PC coefficient, Entry and Next.
pub struct BytecodeNumericalParts<'a, F> {
    pub word_weights: [&'a [F; 64]; 4],
    pub variants: &'a [[F; 2]],
    pub registers: [&'a [F]; 4],
    pub scalars: [F; 3],
}

impl<F: JoltField> BytecodeWeights<F> {
    /// Borrows the canonical weights without walking bytecode or trace rows.
    /// Numerical backends construct lookup tables from these same weights;
    /// selector classification and omitted-register conventions remain here
    /// and in the canonical bytecode codec.
    pub fn numerical_parts(&self) -> BytecodeNumericalParts<'_, F> {
        let [entry, next] = self.pc_folds;
        BytecodeNumericalParts {
            word_weights: [
                self.lift.weights(),
                self.imm.weights(),
                self.fall_through_pc.weights(),
                self.pc_plus_imm.weights(),
            ],
            variants: &self.variant,
            registers: [&self.rs1, &self.rs2, &self.rd_read, &self.rd_write],
            scalars: [self.coefficient_pc, entry, next],
        }
    }

    /// The `rv64i` weights, which have no consumer claim.
    pub fn new(
        points: &BytecodeReadPoints<F>,
        coefficients: &BytecodeReadAddressChallenges<F>,
    ) -> Result<Self, PointsError> {
        Self::configured(Configuration::RV64I, 0, points, coefficients, Vec::new())
    }

    /// Weights of a configuration with `extent` text rows, whose
    /// consumer claims carry these coefficients.
    pub fn configured(
        configuration: Configuration,
        extent: u64,
        points: &BytecodeReadPoints<F>,
        coefficients: &BytecodeReadAddressChallenges<F>,
        consumers: Vec<(BytecodeConsumer, F)>,
    ) -> Result<Self, PointsError> {
        let lift = Arc::new(WordLift::new(&points.r_bit)?);
        let pair = consumers
            .iter()
            .any(|(claim, _)| !matches!(claim, BytecodeConsumer::Exit | BytecodeConsumer::Advice));
        Self::with_lift(
            configuration,
            extent,
            points,
            coefficients,
            consumers,
            pair,
            lift,
        )
    }

    pub(crate) fn with_lift(
        configuration: Configuration,
        extent: u64,
        points: &BytecodeReadPoints<F>,
        coefficients: &BytecodeReadAddressChallenges<F>,
        mut consumers: Vec<(BytecodeConsumer, F)>,
        pair_occupied: bool,
        lift: Arc<WordLift<F>>,
    ) -> Result<Self, PointsError> {
        points.validate_for(configuration)?;
        if coefficients.capture.is_some() {
            return Err(PointsError::BytecodeConfiguration { configuration });
        }
        let weighted = |point: &[F], coefficient| {
            Ok::<_, PointsError>(
                points::eq_table(point)?
                    .into_iter()
                    .map(|weight| coefficient * weight)
                    .collect::<Vec<F>>(),
            )
        };
        let native = points::eq_table(points.a_reg.get(..RS1_VARIABLES).unwrap_or_default())?;
        let register = points::eq_table(&points.a_reg)?;
        let [pair, rs1_reflected, rs2_reflected, rd_read_reflected, rd_write_reflected] =
            if pair_occupied {
                let reflected = [
                    BytecodeConsumer::Pair,
                    BytecodeConsumer::Rs1Reflected,
                    BytecodeConsumer::Rs2Reflected,
                    BytecodeConsumer::RdReadReflected,
                    BytecodeConsumer::RdWriteReflected,
                ]
                .map(|target| {
                    consumers
                        .iter()
                        .find_map(|&(claim, value)| (claim == target).then_some(value))
                });
                consumers.retain(|(claim, _)| {
                    matches!(claim, BytecodeConsumer::Exit | BytecodeConsumer::Advice)
                });
                reflected
            } else {
                [None; 5]
            };
        let registers = |table: &[F], coefficient, reflected| {
            let mut weights: Vec<_> = table.iter().map(|weight| coefficient * *weight).collect();
            if let Some(reflected) = reflected {
                let flipped = table
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .flat_map(|pair| pair.iter().rev());
                for (weight, &flipped) in weights.iter_mut().zip(flipped) {
                    *weight += reflected * flipped;
                }
            }
            weights
        };
        let [imm, fall_through_pc, pc_plus_imm] = lift.scaled([
            coefficients.imm,
            coefficients.fall_through_pc,
            coefficients.pc_plus_imm,
        ]);
        let variants = weighted(&points.q_variant, coefficients.variant)?;
        let shifts = weighted(&points.q_shift, coefficients.shift_kind)?;
        let accesses = weighted(&points.q_access, coefficients.access_kind)?;
        let keys = weighted(&points.q_key, coefficients.key_kind)?;
        // Indexed by the catalogue discriminant; absent variants keep zero.
        let entries = configuration
            .variants()
            .map(|variant| variant.index() + 1)
            .max()
            .unwrap_or(0);
        let mut variant = vec![[F::zero(); 2]; entries];
        for (position, line) in configuration.variants().enumerate() {
            let mut router = Self::selector(&variants, position)?;
            for (selector, weights) in [
                (KindSelector::Shift, &shifts),
                (KindSelector::Access, &accesses),
                (KindSelector::Key, &keys),
            ] {
                if let Some(digit) = configuration.kind_digit(line, selector) {
                    router += Self::selector(weights, digit)?;
                }
            }
            if configuration
                .kind_digit(line, KindSelector::Branch)
                .is_some()
            {
                router += coefficients.branch;
            }
            if let Some((weight, code)) = coefficients.straddle.zip(
                line.line_for(configuration)
                    .access
                    .and_then(|access| access.kind)
                    .and_then(kind_code),
            ) {
                router += weight * tag_lift::<F>(u16::from(code));
            }
            let store = configuration
                .kind_digit(line, KindSelector::Store)
                .map_or_else(F::zero, |_| coefficients.store);
            if let Some(entry) = variant.get_mut(line.index()) {
                *entry = [router, store];
            }
        }
        let rs1 = registers(&native, coefficients.rs1_ra, rs1_reflected);
        let rs2 = registers(&register, coefficients.rs2_ra, rs2_reflected);
        let rd_read = registers(&register, coefficients.rd_wa_read, rd_read_reflected);
        let rd_write = registers(&register, coefficients.rd_wa_write, rd_write_reflected);
        Ok(Self {
            configuration,
            extent,
            consumers,
            pair,
            lift,
            imm,
            fall_through_pc,
            pc_plus_imm,
            coefficient_pc: coefficients.pc,
            coefficient_ft: coefficients.fall_through_pc,
            variant,
            rs1,
            rs2,
            rd_read,
            rd_write,
            pc_folds: [coefficients.entry, coefficients.next],
        })
    }

    #[inline(always)]
    pub fn lift(&self, word: u64) -> F {
        self.lift.evaluate(word)
    }

    pub fn configuration(&self) -> Configuration {
        self.configuration
    }

    fn selector<V: Copy>(table: &[V], index: usize) -> Result<V, PointsError> {
        table.get(index).copied().ok_or(PointsError::TableIndex {
            index,
            entries: table.len(),
        })
    }

    /// Unscaled `[H_Router, H_Read, H_Val, Pc]` at the supplied geometric PC.
    /// Geometry is unmasked even when the decoded row is invalid. The
    /// geometric fall-through is the next slot of the stride-four grid.
    #[inline(always)]
    pub fn row_parts(&self, row: &BytecodeRow, geometric_pc: u64) -> Result<[F; 4], PointsError> {
        let pc = self.lift(geometric_pc);
        let geometry = self
            .fall_through_pc
            .evaluate(Stride::FULL.next(geometric_pc))
            + self.coefficient_pc * pc;
        let Some(variant) = row.variant else {
            return Ok([geometry, F::zero(), F::zero(), pc]);
        };
        let [kind, store] = Self::selector(&self.variant, variant.index())?;
        let router = self.imm.evaluate(row.imm)
            + self.pc_plus_imm.evaluate(row.pc_plus_imm)
            + geometry
            + kind
            + self
                .consumers
                .iter()
                .fold(F::zero(), |sum, (claim, coefficient)| {
                    sum + *coefficient * tag_lift::<F>(claim.row_value(row))
                });
        let mut read = Self::selector(&self.rs1, usize::from(row.rs1))?
            + Self::selector(&self.rs2, usize::from(row.rs2))?
            + Self::selector(&self.rd_read, usize::from(row.rd))?;
        if let Some(coefficient) = self.pair.filter(|_| row.pair) {
            read += coefficient;
        }
        let val = Self::selector(&self.rd_write, usize::from(row.rd))? + store;
        Ok([router, read, val, pc])
    }

    /// Scales an unscaled PC fold into the Entry and Next folds.
    pub fn fold_pc(&self, [router, read, val, pc]: [F; 4]) -> [F; 5] {
        let [entry, next] = self.pc_folds;
        [router, read, val, entry * pc, next * pc]
    }

    /// Five `H_t[k]` values in `CycleWeight` order at the supplied geometric PC.
    pub fn row(&self, row: &BytecodeRow, geometric_pc: u64) -> Result<[F; 5], PointsError> {
        self.row_parts(row, geometric_pc)
            .map(|values| self.fold_pc(values))
    }

    /// Multilinear PC and fall-through lifts at a low-variable-first row point.
    /// The carry recurrence uses disjoint variables.
    /// As in `crate::points`, these identities require characteristic two.
    pub fn geometry(
        &self,
        pc_base: u64,
        a_bc: &[F],
        configuration: Configuration,
        extent: u64,
    ) -> Result<[F; 2], PointsError> {
        Bytecode::check_aperture(pc_base, extent, a_bc.len(), configuration)?;
        let stride = Grid::for_configuration(pc_base, extent, configuration).text_stride();
        let in_x_row = if configuration.ap() && u128::from(extent) < (1_u128 << a_bc.len()) {
            let less = a_bc.iter().enumerate().fold(F::zero(), |less, (bit, x)| {
                if (extent >> bit) & 1 == 0 {
                    (F::one() + *x) * less
                } else {
                    F::one() + *x + *x * less
                }
            });
            self.lift.weights().first().copied().unwrap_or_else(F::zero) * (F::one() + less)
        } else {
            F::zero()
        };
        // PC(k) = pc_base + s·k and FT(k) = PC(k + 1): slot bases of pc_base and
        // the next slot, above the `log_s` constant low bits.
        let base = stride.slots(pc_base);
        Ok([base, base.wrapping_add(1)].map(|base| {
            let mut carry = F::zero();
            let mut value = in_x_row;
            for (bit, weight) in self
                .lift
                .weights()
                .iter()
                .skip(stride.log() as usize)
                .enumerate()
            {
                let address = a_bc.get(bit).copied().unwrap_or_else(F::zero);
                let constant = (base >> bit) & 1 != 0;
                let sum = F::from_u64(u64::from(constant)) + address + carry;
                value += *weight * sum;
                let product = address * carry;
                carry = if constant {
                    address + carry + product
                } else {
                    product
                };
            }
            value
        }))
    }

    /// Reconstructs the five folds from all `SHEET_COLUMNS` codec-lane evaluations and
    /// unmasked geometry. The codec supplies the table's `pc_base` and the public
    /// high-word constants of the immediate and of `PCPlusImm`.
    /// Sparse register lanes are weighted by the names they hold, with register
    /// 0 as `Valid` minus the other lanes, and each consumer claim by its lanes.
    /// As in `crate::points`, selector reconstruction requires characteristic two.
    pub fn from_columns(
        &self,
        columns: &[F],
        codec: &Codec,
        a_bc: &[F],
    ) -> Result<[F; 5], PointsError> {
        let configuration = self.configuration;
        if columns.len() != SHEET_COLUMNS {
            return Err(PointsError::Dimension {
                expected: SHEET_COLUMNS,
                actual: columns.len(),
            });
        }
        if codec.configuration() != configuration {
            return Err(PointsError::BytecodeConfiguration {
                configuration: codec.configuration(),
            });
        }
        let layout = LaneLayout::new(configuration);
        let lane = |index| Self::selector(columns, index);
        let valid = layout
            .variant
            .clone()
            .map(|position| columns.get(position).copied().unwrap_or_else(F::zero))
            .fold(F::zero(), |sum, cell| sum + cell);
        let mut access = F::zero();
        let mut router = F::zero();
        let mut val = F::zero();
        for (variant, position) in configuration.variants().zip(layout.variant.clone()) {
            let column = lane(position)?;
            if variant.line_for(configuration).access.is_some() {
                access += column;
            }
            let [kind, store] = Self::selector(&self.variant, variant.index())?;
            router += kind * column;
            val += store * column;
        }
        let register = |start: usize, names: &mut dyn Iterator<Item = u8>, table: &[F]| {
            let zero = Self::selector(table, 0)?;
            let mut value = zero * valid;
            for (offset, name) in names.skip(1).enumerate() {
                value += (zero + Self::selector(table, usize::from(name))?) * lane(start + offset)?;
            }
            Ok::<_, PointsError>(value)
        };
        let rd =
            |table: &[F]| register(layout.rd.start, &mut configuration.register_names(), table);
        let mut read = register(layout.rs1.start, &mut (0..32), &self.rs1)?
            + register(
                layout.rs2.start,
                &mut configuration.register_names(),
                &self.rs2,
            )?
            + rd(&self.rd_read)?;
        if let Some(coefficient) = self.pair {
            read += coefficient * lane(layout.pair.start)?;
        }
        val += rd(&self.rd_write)?;
        let (imm_low, imm_high) = self.imm.weights().split_at(32);
        for (weight, position) in imm_low.iter().zip(layout.imm_low.clone()) {
            router += *weight * lane(position)?;
        }
        let (upper, wrapped) = codec.upper_words();
        for (bit, weight) in imm_high.iter().enumerate() {
            let high = lane(layout.sign_nonmem)?
                + F::from_u64(u64::from((upper >> bit) & 1)) * access
                + F::from_u64(u64::from(((upper ^ wrapped) >> bit) & 1))
                    * lane(layout.mem_upper_wrap)?;
            router += *weight * high;
        }
        // High bit j of PCPlusImm is bit_j(W_0)·Valid + Σ_d (bit_j(W_0) ⊕ bit_j(W_d))·flag_d
        // for the codec's high words W_d, so each term weighs a public subset of bits.
        let (pc_imm_low, pc_imm_high) = self.pc_plus_imm.weights().split_at(32);
        for (weight, position) in pc_imm_low.iter().zip(layout.pc_plus_imm_low.clone()) {
            router += *weight * lane(position)?;
        }
        let [below, flagged @ ..] = codec.pc_plus_imm_high_words();
        let subset = |bits: u32| {
            pc_imm_high
                .iter()
                .enumerate()
                .filter(|&(bit, _)| (bits >> bit) & 1 == 1)
                .fold(F::zero(), |sum, (_, weight)| sum + *weight)
        };
        router += subset(below) * valid;
        for (word, position) in flagged.into_iter().zip(layout.pc_plus_imm_high.clone()) {
            router += subset(below ^ word) * lane(position)?;
        }
        for (claim, coefficient) in &self.consumers {
            for (bit, position) in claim.lanes(&layout, configuration).enumerate() {
                router += *coefficient * tag_lift::<F>(1 << bit) * lane(position)?;
            }
        }
        let [pc, ft] = self.geometry(codec.pc_base(), a_bc, configuration, self.extent)?;
        router += self.coefficient_pc * pc + self.coefficient_ft * ft;
        Ok(self.fold_pc([router, read, val, pc]))
    }

    /// The five folds of [`Self::from_columns`] and an absent capture fold.
    pub fn from_columns_with_capture(
        &self,
        columns: &[F],
        codec: &Codec,
        a_bc: &[F],
    ) -> Result<([F; 5], Option<[F; 2]>), PointsError> {
        self.from_columns(columns, codec, a_bc)
            .map(|folds| (folds, None))
    }
}

/// The field element `Σ_i X^i·value_i` of a lane value, as for `Tag`.
fn tag_lift<F: JoltField>(value: u16) -> F {
    F::from_bytes_le_reduced(&value.to_le_bytes())
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "the dense oracle reads bounded fixtures and fails by assertions"
)]
mod tests;
