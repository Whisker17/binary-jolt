use crate::bytecode::BytecodeRow;
use crate::cycle::CycleFacts;
use crate::decode::{
    eval, load_form_for, shift_form, store_form_for, Rails, Source, Sources, BRANCH_FORM,
};
use crate::layout::{BitsRow, Layout};
use crate::recipe;
use crate::recipe::word::{
    ADD_LEFT, ADD_RIGHT, ADD_SUM, AND_LEFT, AND_OUT, AND_RIGHT, CARRY, CARRY_LEFT, CARRY_RIGHT,
    CARRY_STEP, COUNT, KEYS_DIFFER, KEY_DIFF, LEFT_KEY, LESS_THAN, RIGHT_KEY,
};
use crate::recipe::SOURCE_INPUTS;

mod lane;
pub use lane::{LaneBlock, LaneWitness};

/// Values supplied by the surrounding register, RAM and successor arguments.
///
/// The surrounding protocol owes five obligations against the one machine
/// state before the cycle: authenticate the row selected by `BytecodeRa`;
/// authenticate `Rs1Value` and `Rs2Value` as the contents of that row's `rs1`
/// and `rs2`, with `x0` reading zero; bind `NextPC` to the next cycle's PC or a
/// `FinalPC` accepted by `Bytecode::final_pc_index`; establish
/// `RdWriteValue = old_rd XOR ((1 XOR Store) AND Inc)`, where `old_rd` is the
/// content of that row's `rd`; and update the word at the committed RAM index
/// from its content `RamReadValue` to `RamReadValue XOR (Store AND Inc)`.
/// Register reads, `old_rd` and `RamReadValue` all come from that same state.
/// The local rows do not authenticate these reads, perform the lookups or
/// establish the two update identities.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BaseWords {
    pub rs1_value: u64,
    pub rs2_value: u64,
    pub rd_write_value: u64,
    pub rd_pre_value: u64,
    pub ram_read_value: u64,
    pub next_pc: u64,
    pub prev_address: u64,
    pub prev_ft2: u64,
}

impl BaseWords {
    /// Takes the read values, destination post-value and successor from facts.
    /// `ram_pre_value` is immaterial to local rows without an access kind.
    #[inline]
    pub fn from_facts(facts: &CycleFacts) -> Self {
        Self {
            rs1_value: facts.rs1_value,
            rs2_value: facts.rs2_value,
            rd_write_value: facts.rd_post_value,
            rd_pre_value: facts.rd_pre_value,
            ram_read_value: facts.ram_pre_value,
            next_pc: facts.next_pc,
            prev_address: facts.prev_address,
            prev_ft2: facts.prev_ft2,
        }
    }
}

/// `KeyDiff` below each position of `positions`, summed: bit `i` of the
/// result is `KeyDiff[i]` times the parity of the positions above `i`.
#[inline]
fn key_diff_below(key_diff: u64, positions: u64) -> u64 {
    let mut below = 0;
    let mut rest = positions;
    while rest != 0 {
        let p = rest.trailing_zeros();
        rest &= rest - 1;
        below ^= key_diff & ((1_u64 << p) - 1);
    }
    below
}

/// The rail's three lane words: the carry words with
/// `LaneA[63] = 0` on the adder, the AND words, and on a comparison
/// `KeysDiffer` at every row, `KeyDiffBelow + e_Pos` and `KeyDiff`; zero
/// without a rail. `positions` has bit `p` set for each hot position `p`.
#[inline]
fn rail_lanes(rail: &Rails, words: &[u64; COUNT], below: u64, positions: u64) -> [u64; 3] {
    let at = |w: u8| words.get(usize::from(w)).copied().unwrap_or(0);
    match rail {
        Rails::None => [0; 3],
        Rails::Adder { .. } => [
            at(CARRY_LEFT) & (u64::MAX >> 1),
            at(CARRY_RIGHT),
            at(CARRY_STEP),
        ],
        Rails::And { .. } => [at(AND_LEFT), at(AND_RIGHT), at(AND_OUT)],
        Rails::Compare { .. } => [
            0_u64.wrapping_sub(at(KEYS_DIFFER) & 1),
            below ^ positions,
            at(KEY_DIFF),
        ],
    }
}

/// Decode-form words and their residuals, all represented as bit vectors.
/// Addition of words in these definitions means XOR; a rail product means AND.
/// The six rail words evaluate the adder/AND forms of the selected line;
/// `LeftKey`, `RightKey` evaluate its key-kind forms and `LessThan` is bit 0
/// of its comparison output form. Absent rails evaluate to zero.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Words {
    pub add_left: u64,
    pub add_right: u64,
    pub add_sum: u64,
    pub and_left: u64,
    pub and_right: u64,
    pub and_out: u64,
    pub left_key: u64,
    pub right_key: u64,
    pub less_than: u64,
    pub carry: u64,
    pub carry_left: u64,
    pub carry_right: u64,
    pub carry_step: u64,
    pub key_diff: u64,
    pub right_key_bit: u64,
    pub shift_output: u64,
    pub load_output: u64,
    pub store_inc: u64,
    pub branch_output: u64,
    pub rd_expected: u64,
    pub next_pc_expected: u64,
    pub rd_residual: u64,
    pub ram_residual: u64,
    pub next_pc_residual: u64,
    pub control_residual: u64,
    /// `KeyDiff` masked below each hot position, summed over them.
    pub key_diff_below: u64,
    /// The one-lane relation's rail words `LaneA`, `LaneB`, `LaneC`.
    pub lane_a: u64,
    pub lane_b: u64,
    pub lane_c: u64,
}

impl Words {
    /// Evaluates the selected decode line. For invalid rows only
    /// `ControlResidual = 1` is nonzero.
    ///
    /// `Carry = AddLeft XOR AddRight XOR AddSum`,
    /// `CarryLeft = AddRight XOR AddSum`, `CarryRight = AddLeft XOR AddSum`,
    /// and `CarryStep = Carry XOR (Carry >> 1)` below bit 63, with
    /// `CarryStep[63] = Carry[0]`.
    /// With `f0 = full(PosRa_0)` and `f1 = full(PosRa_1)`, position p is hot
    /// when `f0[p % 8] AND f1[p / 8] = 1`; byte offset a is hot when `f0[a] = 1`.
    /// Selectors sum every hot pair, even on non-one-hot inputs.
    /// On comparisons, `KeyDiff = LeftKey XOR RightKey`, `KeyDiffBelow`
    /// sums the differences below each hot position, and `RightKeyBit`
    /// sums the right key's bits at those positions. These are zero off
    /// comparisons. The lane words are the rail's: the carry
    /// words with `LaneA[63] = 0`, the AND words, or on a comparison
    /// `KeysDiffer` at every bit, `KeyDiffBelow` plus the hot positions, and
    /// `KeyDiff`; zero without a rail. `ShiftOutput`, `LoadOutput`, `StoreInc` sum their positional
    /// forms, and `BranchOutput = ShouldBranch AND (FallThroughPC XOR PCPlusImm)`
    /// on branches. `RdExpected = line.rd_expected XOR ShiftOutput XOR LoadOutput`
    /// and `NextPCExpected = line.next_pc_expected XOR BranchOutput`.
    /// The residuals are `RdWriteValue XOR RdExpected`,
    /// `NextPC XOR NextPCExpected`, and `(Store AND Inc) XOR StoreInc`.
    /// On valid rows `ControlResidual = line.control`, in bits 1..=10.
    #[inline]
    pub fn compute(layout: &Layout, row: &BytecodeRow, base: &BaseWords, bits: &BitsRow) -> Self {
        let Some(variant) = row.variant else {
            return Self {
                control_residual: 1,
                ..Self::default()
            };
        };
        let line = variant.line_for(layout.configuration());
        let src = Sources::new(layout, row, base, bits);
        let mut inputs = [0; COUNT];
        if let Some((first, forms)) = recipe::rail_forms(&line.rails) {
            let first = usize::from(first);
            if let Some(slots) = inputs.get_mut(first..first + forms.len()) {
                slots.copy_from_slice(&forms.map(|form| eval(form, &src)));
            }
        }
        for (word, source) in SOURCE_INPUTS {
            if let Some(slot) = inputs.get_mut(usize::from(word)) {
                *slot = src.get(source);
            }
        }
        recipe::run_linear(&mut inputs);
        let at = |w: u8| inputs.get(usize::from(w)).copied().unwrap_or(0);
        let mut words = Self {
            add_left: at(ADD_LEFT),
            add_right: at(ADD_RIGHT),
            add_sum: at(ADD_SUM),
            and_left: at(AND_LEFT),
            and_right: at(AND_RIGHT),
            and_out: at(AND_OUT),
            left_key: at(LEFT_KEY),
            right_key: at(RIGHT_KEY),
            less_than: at(LESS_THAN),
            carry: at(CARRY),
            carry_left: at(CARRY_LEFT),
            carry_right: at(CARRY_RIGHT),
            carry_step: at(CARRY_STEP),
            key_diff: at(KEY_DIFF),
            ..Self::default()
        };
        let [low, high] = layout.pos_ra();
        let f0 = low.full(bits);
        let f1 = high.full(bits);
        let mut positions = 0;
        if line.shift.is_some() || variant.key_kind().is_some() {
            let mut hi = f1;
            while hi != 0 {
                let h = hi.trailing_zeros();
                hi &= hi - 1;
                let mut lo = f0;
                while lo != 0 {
                    let p = (h * 8 + lo.trailing_zeros()) as u8;
                    lo &= lo - 1;
                    if variant.key_kind().is_some() {
                        words.right_key_bit ^= (words.right_key >> p) & 1;
                        positions ^= 1_u64 << p;
                    }
                    if let Some(shift) = line.shift {
                        if let Ok(form) = shift_form(shift.kind, p) {
                            words.shift_output ^= eval(form.terms(), &src);
                        }
                    }
                }
            }
        }
        words.key_diff_below = key_diff_below(words.key_diff, positions);
        [words.lane_a, words.lane_b, words.lane_c] =
            rail_lanes(&line.rails, &inputs, words.key_diff_below, positions);
        if let Some(access) = line.access {
            if let Some(kind) = access.kind {
                let mut lo = f0;
                while lo != 0 {
                    let a = lo.trailing_zeros() as u8;
                    lo &= lo - 1;
                    if kind.is_store() {
                        if let Ok(form) = store_form_for(kind, a, layout.configuration()) {
                            words.store_inc ^= eval(form.terms(), &src);
                        }
                    } else if let Ok(form) = load_form_for(kind, a, layout.configuration()) {
                        words.load_output ^= eval(form.terms(), &src);
                    }
                }
            }
        }
        if line.branch.is_some() && src.get(Source::ShouldBranch) != 0 {
            words.branch_output = eval(BRANCH_FORM, &src);
        }
        words.rd_expected = eval(line.rd_expected, &src) ^ words.shift_output ^ words.load_output;
        words.next_pc_expected ^= eval(line.next_pc_expected, &src) ^ words.branch_output;
        if layout.configuration().ap() && row.exit {
            words.next_pc_expected ^= eval(BRANCH_FORM, &src);
        }
        words.rd_residual = base.rd_write_value ^ words.rd_expected;
        words.next_pc_residual = base.next_pc ^ words.next_pc_expected;
        words.ram_residual = if variant.binds_store_value() {
            layout.inc(bits)
        } else {
            0
        } ^ words.store_inc;
        words.control_residual = eval(line.control, &src)
            ^ line
                .crossing_control
                .map_or(0, |control| control.evaluate(f0));
        words
    }
}

pub mod column {
    pub const LESS_THAN: usize = 0;
    pub const CONTROL_RESIDUAL: usize = LESS_THAN + 1;
    pub const CONTROL_RESIDUAL_BITS: usize = 11;
    pub const RIGHT_KEY_BIT: usize = CONTROL_RESIDUAL + CONTROL_RESIDUAL_BITS;
}
