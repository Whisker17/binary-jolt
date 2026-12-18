//! Keccak-f[1600] on lanes: the permutation, a byte-stream sponge, lane messages absorbed a block a call, and the
//! guest input as aligned words. Every hash writes into a state its caller provides: nothing state-sized moves.
//!
//! Keccak-256 here is the original Keccak (first padding byte `0x01`); SHAKE256's is `0x1F`. Both have rate 136 bytes,
//! 17 lanes, and read their output from lane 0 up, little endian.

#[cfg(not(target_os = "none"))]
use alloc::vec::Vec;
use core::mem::MaybeUninit;

pub type State = [u64; 25];

pub const RATE_LANES: usize = 17;
/// The first padding byte of Keccak-256.
pub const KECCAK_PAD: u8 = 0x01;
/// The first padding byte of SHAKE256.
pub const SHAKE_PAD: u8 = 0x1F;
/// The last padding bit, as the top byte of lane 16.
pub const PAD_LAST: u64 = 0x80 << 56;

/// Permutes `state` in place: `KeccakF` in the guest.
#[inline(always)]
pub fn permute(state: &mut State) {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    // SAFETY: KeccakF reads and writes the 25 aligned lanes at `x10` and nothing else.
    unsafe {
        core::arch::asm!(
            ".insn r 0x0b, 0, 0x61, x0, x0, x0",
            in("x10") state.as_mut_ptr(),
            options(nostack, preserves_flags),
        );
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    keccak256::keccak_f(state);
}

/// XORs `block` into the rate, then permutes: `KeccakFXor` in the guest.
#[inline(always)]
pub fn absorb_block(state: &mut State, block: &[u64; RATE_LANES]) {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    // SAFETY: KeccakFXor reads the 17 aligned lanes at `x11`, and reads and writes the 25 at `x10`.
    unsafe {
        core::arch::asm!(
            ".insn r 0x0b, 1, 0x61, x0, x0, x0",
            in("x10") state.as_mut_ptr(),
            in("x11") block.as_ptr(),
            options(nostack, preserves_flags),
        );
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    {
        for (lane, word) in state.iter_mut().zip(block) {
            *lane ^= word;
        }
        keccak256::keccak_f(state);
    }
}

/// The all-zero state, written lane by lane.
#[inline(always)]
pub fn zeroed() -> State {
    *zero_state(&mut MaybeUninit::uninit())
}

#[inline(always)]
pub(crate) fn zero_state(state: &mut MaybeUninit<State>) -> &mut State {
    let base = core::hint::black_box(state.as_mut_ptr().cast::<u64>());
    for k in 0..25 {
        // SAFETY: `k < 25`, inside the state.
        unsafe { base.add(k).write_volatile(0) };
    }
    // SAFETY: every lane was written.
    unsafe { state.assume_init_mut() }
}

/// Writes `rate` into lanes `0..17`, zeros the 8 capacity lanes, and runs `KeccakF` in place.
#[inline(always)]
pub fn permute_block(state: &mut MaybeUninit<State>, rate: [u64; RATE_LANES]) -> &mut State {
    let base = core::hint::black_box(state.as_mut_ptr().cast::<u64>());
    for (k, lane) in rate.into_iter().enumerate() {
        // SAFETY: `k < 17 < 25`, inside the state.
        unsafe { base.add(k).write_volatile(lane) };
    }
    for k in RATE_LANES..25 {
        // SAFETY: `k < 25`, inside the state.
        unsafe { base.add(k).write_volatile(0) };
    }
    // SAFETY: every lane was written.
    let state = unsafe { state.assume_init_mut() };
    permute(state);
    state
}

/// A sponge fed whole bytes, any number a call; it permutes every full block.
pub struct Sponge<'a> {
    state: &'a mut State,
    lane: usize,
    pending: u64,
    bits: u32,
}

impl<'a> Sponge<'a> {
    /// A sponge into `state`, which must be all zero.
    #[inline(always)]
    pub fn new(state: &'a mut State) -> Self {
        Self {
            state,
            lane: 0,
            pending: 0,
            bits: 0,
        }
    }

    #[inline(always)]
    fn emit(&mut self, lane: u64) {
        self.state[self.lane] ^= lane;
        self.lane += 1;
        if self.lane == RATE_LANES {
            permute(self.state);
            self.lane = 0;
        }
    }

    /// Absorbs the low `bits` bits of `value` (`0 < bits <= 64`, a multiple of 8; higher bits zero).
    #[inline(always)]
    pub fn push(&mut self, value: u64, bits: u32) {
        debug_assert!(bits > 0 && bits <= 64 && bits.is_multiple_of(8));
        debug_assert!(bits == 64 || value >> bits == 0);
        if self.bits == 0 {
            if bits == 64 {
                self.emit(value);
            } else {
                (self.pending, self.bits) = (value, bits);
            }
            return;
        }
        let total = self.bits + bits;
        let joined = self.pending | value << self.bits;
        if total < 64 {
            (self.pending, self.bits) = (joined, total);
            return;
        }
        let carry = value >> (64 - self.bits);
        self.emit(joined);
        (self.pending, self.bits) = (if total == 64 { 0 } else { carry }, total - 64);
    }

    /// Absorbs `len` bytes at byte `at` of `input`.
    #[inline(always)]
    pub fn push_bytes(&mut self, input: &Input<'_>, at: usize, len: usize) {
        let mut k = 0;
        while k + 8 <= len {
            self.push(input.lane(at + k), 64);
            k += 8;
        }
        if k < len {
            let bits = 8 * (len - k) as u32;
            self.push(input.lane(at + k) & ((1 << bits) - 1), bits);
        }
    }

    /// Absorbs `bytes`.
    pub fn push_slice(&mut self, bytes: &[u8]) {
        let (lanes, tail) = bytes.as_chunks::<8>();
        for lane in lanes {
            self.push(u64::from_le_bytes(*lane), 64);
        }
        for &byte in tail {
            self.push(u64::from(byte), 8);
        }
    }

    /// Absorbs whole blocks of aligned lanes; only at a block boundary.
    pub fn absorb_blocks(&mut self, blocks: &[[u64; RATE_LANES]]) {
        debug_assert!(self.lane == 0 && self.bits == 0);
        for block in blocks {
            absorb_block(self.state, block);
        }
    }

    /// Pads with first byte `pad` and permutes: the output is the state's lanes from 0.
    #[inline(always)]
    pub fn finish(self, pad: u8) {
        self.state[self.lane] ^= self.pending | u64::from(pad) << self.bits;
        self.state[RATE_LANES - 1] ^= PAD_LAST;
        permute(self.state);
    }
}

/// Lanes of a message padded to whole blocks: `bytes` the message's length.
pub const fn padded_lanes(bytes: usize) -> usize {
    (bytes / (8 * RATE_LANES) + 1) * RATE_LANES
}

/// A message of whole lanes written in order into a buffer of `L` lanes, its length padded to whole blocks
/// ([`padded_lanes`]), and absorbed with `KeccakFXor`.
pub struct Lanes<'a, const L: usize> {
    lanes: &'a mut MaybeUninit<[u64; L]>,
    len: usize,
}

impl<'a, const L: usize> Lanes<'a, L> {
    const BLOCKS: () = assert!(L.is_multiple_of(RATE_LANES));

    #[inline(always)]
    pub fn new(lanes: &'a mut MaybeUninit<[u64; L]>) -> Self {
        let () = Self::BLOCKS;
        Self { lanes, len: 0 }
    }

    #[inline(always)]
    pub fn push(&mut self, lane: u64) {
        assert!(self.len < L);
        // SAFETY: `len < L`, inside the buffer.
        unsafe {
            self.lanes
                .as_mut_ptr()
                .cast::<u64>()
                .add(self.len)
                .write(lane)
        };
        self.len += 1;
    }

    /// Pads with first byte `pad` and hashes into `state`, which must be all zero.
    #[inline(always)]
    pub fn finish(self, state: &mut State, pad: u8) {
        assert!(self.len < L && L - self.len <= RATE_LANES);
        let base = self.lanes.as_mut_ptr().cast::<u64>();
        // SAFETY: lanes `len..L` are inside the buffer; volatile keeps the run of stores from becoming a `memset`.
        unsafe {
            base.add(self.len).write_volatile(u64::from(pad));
            for k in self.len + 1..L {
                base.add(k).write_volatile(0);
            }
            *base.add(L - 1) |= PAD_LAST;
        }
        // SAFETY: every lane is written.
        let lanes = unsafe { self.lanes.assume_init_ref() };
        for block in lanes.as_chunks::<RATE_LANES>().0 {
            absorb_block(state, block);
        }
    }
}

/// The guest input: `len` bytes in aligned words, readable for two words past `len`.
#[derive(Clone, Copy)]
pub struct Input<'a> {
    words: &'a [u64],
    len: usize,
}

impl<'a> Input<'a> {
    pub fn new(words: &'a [u64], len: usize) -> Option<Self> {
        (len.checked_add(16)? <= 8 * words.len()).then_some(Self { words, len })
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Whether bytes `at..at + len` lie inside the input.
    pub fn holds(&self, at: usize, len: usize) -> bool {
        at.checked_add(len).is_some_and(|end| end <= self.len)
    }

    pub fn bytes(&self) -> &'a [u8] {
        // SAFETY: `len <= 8 * words.len()`, and a u64 slice is readable as bytes.
        unsafe { core::slice::from_raw_parts(self.words.as_ptr().cast(), self.len) }
    }

    /// The whole 17-lane blocks of the first `end` bytes, `end` a multiple of 8.
    pub fn blocks(&self, end: usize) -> &'a [[u64; RATE_LANES]] {
        let words = &self.words[..end / 8];
        words.as_chunks::<RATE_LANES>().0
    }

    /// The 8 bytes at byte `at`, little endian: past `len`, the input's padding; zero from `len + 8`.
    #[inline(always)]
    pub fn lane(&self, at: usize) -> u64 {
        if at >= self.len + 8 {
            return 0;
        }
        let (word, shift) = (at / 8, 8 * (at % 8) as u32);
        // SAFETY: `at < len + 8` and `len + 16 <= 8 words.len()`, so `word + 1 < words.len()`.
        let (low, high) = unsafe {
            (
                *self.words.get_unchecked(word),
                *self.words.get_unchecked(word + 1),
            )
        };
        low >> shift | (high << 1) << (63 - shift)
    }

    /// The `N` words from word `word`, if inside the input.
    #[inline(always)]
    pub fn array<const N: usize>(&self, word: usize) -> Option<&'a [u64; N]> {
        let end = word.checked_add(N)?;
        if end.checked_mul(8)? > self.len {
            return None;
        }
        self.words.get(word..end)?.first_chunk::<N>()
    }

    /// The `K` lanes from byte `at`, as [`Input::lane`] reads them, from `K + 1` aligned words.
    #[inline(always)]
    pub fn lanes<const K: usize>(&self, at: usize) -> [u64; K] {
        let mut out = [0; K];
        if at.checked_add(8 * K).is_none_or(|end| end > self.len + 8) {
            for (k, lane) in out.iter_mut().enumerate() {
                *lane = self.lane(at.saturating_add(8 * k));
            }
            return out;
        }
        let (word, shift) = (at / 8, 8 * (at % 8) as u32);
        // SAFETY: `at + 8 K <= len + 8` and `len + 16 <= 8 words.len()`, so `word + K < words.len()`.
        let words = unsafe { self.words.get_unchecked(word..word + K + 1) };
        for (k, lane) in out.iter_mut().enumerate() {
            *lane = words[k] >> shift | (words[k + 1] << 1) << (63 - shift);
        }
        out
    }

    /// The byte at `at`.
    #[inline(always)]
    pub fn byte(&self, at: usize) -> u8 {
        self.lane(at) as u8
    }
}

/// `bytes` as words padded for [`Input`], for host callers.
#[cfg(not(target_os = "none"))]
pub fn padded_words(bytes: &[u8]) -> Vec<u64> {
    let mut words = alloc::vec![0u64; bytes.len().div_ceil(8) + 2];
    for (word, chunk) in words.iter_mut().zip(bytes.chunks(8)) {
        let mut lane = [0; 8];
        lane[..chunk.len()].copy_from_slice(chunk);
        *word = u64::from_le_bytes(lane);
    }
    words
}

/// Byte `b` of a state's output.
#[inline(always)]
pub fn out_byte(state: &State, b: usize) -> u8 {
    (state[b / 8] >> (8 * (b % 8))) as u8
}

/// Keccak-256 of the first `len` bytes of `input`, whole blocks absorbed with `KeccakFXor`.
pub fn keccak256_prefix(input: &Input<'_>, len: usize) -> [u8; 32] {
    let whole = len - len % (8 * RATE_LANES);
    let mut state = zeroed();
    let mut sponge = Sponge::new(&mut state);
    sponge.absorb_blocks(input.blocks(whole));
    sponge.push_bytes(input, whole, len - whole);
    sponge.finish(KECCAK_PAD);
    let mut out = [0; 32];
    for (chunk, lane) in out.as_chunks_mut::<8>().0.iter_mut().zip(state) {
        chunk.copy_from_slice(&lane.to_le_bytes());
    }
    out
}

// keep: (a) bulk lane reads match single reads across the fast path boundary and never wrap
#[test]
fn lanes_at_input_and_address_boundaries() {
    let words = [1, 2, 3, 4, 5, 6];
    let input = Input::new(&words, 29).unwrap();
    let last_fast = input.len() + 8 - 3 * 8;
    for at in [
        last_fast - 1,
        last_fast,
        last_fast + 1,
        usize::MAX - 16,
        usize::MAX - 7,
        usize::MAX,
    ] {
        let expected = core::array::from_fn(|k| input.lane(at.saturating_add(8 * k)));
        assert_eq!(input.lanes::<3>(at), expected, "at {at}");
    }
}
