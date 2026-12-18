//! One-block hashes rewrite the state in place before each Keccak permutation.

use core::marker::PhantomData;
use core::mem::MaybeUninit;

use crate::keccak::{RATE_LANES, State, permute};

/// Aligned lane stores into a block's 17 rate lanes, emitting no straddling RAM accesses.
pub struct Bytes(*mut u8);

impl Bytes {
    #[inline(always)]
    pub fn u64(&mut self, at: usize, value: u64) {
        assert!(at <= 8 * RATE_LANES - 8 && at.is_multiple_of(8));
        // SAFETY: `at` is 8-byte aligned inside the block's 17 lanes.
        unsafe { self.0.add(at).cast::<u64>().write(value) };
    }
}

/// A 17-lane Keccak block with zero capacity: each call stores the lanes in the bit set `COVER` whole, and may
/// store bytes of others; every other byte is fixed when the block is made.
pub struct Block<'a, const COVER: u32> {
    lanes: *mut u64,
    fixed: [u64; RATE_LANES],
    scratch: PhantomData<&'a mut State>,
}

impl<'a, const COVER: u32> Block<'a, COVER> {
    const WINDOW: () = assert!(COVER >> RATE_LANES == 0);

    /// A block in `scratch` whose fixed bytes are those of `fixed`.
    #[inline(always)]
    pub fn new(scratch: &'a mut MaybeUninit<State>, fixed: [u64; RATE_LANES]) -> Self {
        let () = Self::WINDOW;
        let lanes = core::hint::black_box(scratch.as_mut_ptr().cast::<u64>());
        Self {
            lanes,
            fixed,
            scratch: PhantomData,
        }
    }

    /// Lanes 0 to 2 of Keccak-f of the block after `write`.
    #[inline(always)]
    pub fn hash(&mut self, write: impl FnOnce(&mut Bytes)) -> [u64; 3] {
        macro_rules! fixed {
            ($($k:literal)*) => {$(
                if $k >= RATE_LANES || COVER >> $k & 1 == 0 {
                    let lane = if $k < RATE_LANES { self.fixed[$k % RATE_LANES] } else { 0 };
                    // SAFETY: `$k < 25`, inside the scratch state.
                    unsafe { self.lanes.add($k).write_volatile(lane) };
                }
            )*};
        }
        fixed!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24);
        write(&mut Bytes(self.lanes.cast()));
        // SAFETY: every lane outside `COVER` was just written, and `write` writes those in it.
        let state = unsafe { &mut *self.lanes.cast::<State>() };
        permute(state);
        [state[0], state[1], state[2]]
    }
}
