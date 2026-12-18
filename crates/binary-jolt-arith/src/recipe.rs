//! XOR-linear recipes for the cycle words and RAM address source.

use crate::decode::{Form, Rails, Source};
use crate::layout::WORD_BYTES;

/// How an [`Op`] reads its word `w` in the recipe.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum OpKind {
    /// `(w >> shift) & mask`.
    Right,
    /// `(w & mask) << shift`.
    Left,
}

/// One XOR term; `shift < 64`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Op {
    pub word: u8,
    pub kind: OpKind,
    pub shift: u8,
    pub mask: u64,
}

impl Op {
    const fn new(word: u8, kind: OpKind, shift: u8, mask: u64) -> Self {
        Self {
            word,
            kind,
            shift,
            mask,
        }
    }

    #[inline(always)]
    pub(crate) fn apply(self, w: u64) -> u64 {
        match self.kind {
            OpKind::Right => (w >> self.shift) & self.mask,
            OpKind::Left => (w & self.mask) << self.shift,
        }
    }
}

/// `words[target] ^= op(words[op.word])`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Step {
    pub target: u8,
    pub op: Op,
}

/// The words of [`STEPS`]: inputs, then derived words in evaluation order.
pub mod word {
    pub const ADD_LEFT: u8 = 0;
    pub const ADD_RIGHT: u8 = 1;
    pub const ADD_SUM: u8 = 2;
    pub const AND_LEFT: u8 = 3;
    pub const AND_RIGHT: u8 = 4;
    pub const AND_OUT: u8 = 5;
    pub const LEFT_KEY: u8 = 6;
    pub const RIGHT_KEY: u8 = 7;
    pub const COMPARE_OUT: u8 = 8;
    pub const KEYS_DIFFER: u8 = 9;
    pub const INPUTS: u8 = 10;
    pub const LESS_THAN: u8 = 10;
    pub const CARRY: u8 = 11;
    pub const CARRY_LEFT: u8 = 12;
    pub const CARRY_RIGHT: u8 = 13;
    pub const CARRY_STEP: u8 = 14;
    pub const KEY_DIFF: u8 = 15;
    pub const COUNT: usize = 16;
}

use ram_input::COUNT as RAM_INPUTS;
use word::*;

/// Input words read from sources rather than rails.
pub const SOURCE_INPUTS: [(u8, Source); 1] = [(KEYS_DIFFER, Source::KeysDiffer)];

const ALL: u64 = u64::MAX;

const fn step(target: u8, word: u8, kind: OpKind, shift: u8, mask: u64) -> Step {
    Step {
        target,
        op: Op::new(word, kind, shift, mask),
    }
}

const fn copy(target: u8, word: u8) -> Step {
    step(target, word, OpKind::Right, 0, ALL)
}

/// `LessThan` is bit 0 of the comparison output; `Carry = AddLeft ^ AddRight ^
/// AddSum`, `CarryLeft = AddRight ^ AddSum`, `CarryRight = AddLeft ^ AddSum`;
/// `CarryStep` is `Carry ^ (Carry >> 1)` below bit 63 with `Carry[0]` at bit 63;
/// `KeyDiff = LeftKey ^ RightKey`.
pub const STEPS: [Step; 13] = [
    step(LESS_THAN, COMPARE_OUT, OpKind::Right, 0, 1),
    copy(CARRY, ADD_LEFT),
    copy(CARRY, ADD_RIGHT),
    copy(CARRY, ADD_SUM),
    copy(CARRY_LEFT, ADD_RIGHT),
    copy(CARRY_LEFT, ADD_SUM),
    copy(CARRY_RIGHT, ADD_LEFT),
    copy(CARRY_RIGHT, ADD_SUM),
    step(CARRY_STEP, CARRY, OpKind::Right, 0, ALL >> 1),
    step(CARRY_STEP, CARRY, OpKind::Right, 1, ALL),
    step(CARRY_STEP, CARRY, OpKind::Left, 63, 1),
    copy(KEY_DIFF, LEFT_KEY),
    copy(KEY_DIFF, RIGHT_KEY),
];

/// The input words of [`RAM_ADDRESS`].
pub mod ram_input {
    pub const INDEX: u8 = 0;
    pub const POS: u8 = 1;
    pub const COUNT: usize = 2;
}

const LOG_WORD_BYTES: u8 = WORD_BYTES.trailing_zeros() as u8;

/// `RamAddress = RamIndex · WORD_BYTES + (Pos mod WORD_BYTES)`, wrapping, over
/// `[RamIndex, Pos]`.
pub const RAM_ADDRESS: [Op; 2] = [
    Op::new(
        ram_input::INDEX,
        OpKind::Left,
        LOG_WORD_BYTES,
        ALL >> LOG_WORD_BYTES,
    ),
    Op::new(ram_input::POS, OpKind::Right, 0, WORD_BYTES - 1),
];

/// The first word the line's three rail forms write, and the forms.
#[inline]
pub(crate) fn rail_forms(rails: &Rails) -> Option<(u8, [Form; 3])> {
    match *rails {
        Rails::None => None,
        Rails::Adder { left, right, sum } => Some((ADD_LEFT, [left, right, sum])),
        Rails::And { left, right, out } => Some((AND_LEFT, [left, right, out])),
        Rails::Compare { keys, less_than } => {
            let (left, right) = keys.keys();
            Some((LEFT_KEY, [left, right, less_than]))
        }
    }
}

#[inline(always)]
fn apply(words: &mut [u64; COUNT], step: Step) {
    let input = words.get(usize::from(step.op.word)).copied().unwrap_or(0);
    if let Some(target) = words.get_mut(usize::from(step.target)) {
        *target ^= step.op.apply(input);
    }
}

#[inline(always)]
pub(crate) fn run_linear(words: &mut [u64; COUNT]) {
    for step in STEPS {
        apply(words, step);
    }
}

/// Evaluates [`RAM_ADDRESS`].
#[inline(always)]
pub(crate) fn ram_address(ram_index: u64, pos: u64) -> u64 {
    let mut inputs = [0; RAM_INPUTS];
    for (input, value) in [(ram_input::INDEX, ram_index), (ram_input::POS, pos)] {
        if let Some(slot) = inputs.get_mut(usize::from(input)) {
            *slot = value;
        }
    }
    RAM_ADDRESS.iter().fold(0, |sum, op| {
        sum ^ op.apply(inputs.get(usize::from(op.word)).copied().unwrap_or(0))
    })
}

#[expect(
    clippy::indexing_slicing,
    reason = "evaluated at compile time, where an out-of-range index fails the build"
)]
const fn checked() -> bool {
    let mut i = 0;
    while i < RAM_ADDRESS.len() {
        let op = RAM_ADDRESS[i];
        if op.shift >= 64 || op.word as usize >= RAM_INPUTS {
            return false;
        }
        i += 1;
    }
    i = 0;
    while i < STEPS.len() {
        let Step { target, op } = STEPS[i];
        let ordered = i == 0 || STEPS[i - 1].target <= target;
        if target < INPUTS
            || target as usize >= COUNT
            || op.word >= target
            || op.shift >= 64
            || !ordered
        {
            return false;
        }
        i += 1;
    }
    WORD_BYTES.is_power_of_two()
}

const _: () = assert!(checked());
