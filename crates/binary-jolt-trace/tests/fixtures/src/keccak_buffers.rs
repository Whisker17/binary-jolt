use core::{mem::MaybeUninit, ptr::write_volatile};

/// Initializes in place without pulling precompiled RV64IMAC memset into RV64I guests.
#[inline]
pub fn filled<const N: usize>(storage: &mut MaybeUninit<[u64; N]>, value: u64) -> &mut [u64; N] {
    let words = storage.as_mut_ptr().cast::<u64>();
    for index in 0..N {
        // SAFETY: storage has N aligned, writable words; each is initialized once.
        unsafe { write_volatile(words.add(index), value) };
    }
    // SAFETY: every element was initialized above, and storage is exclusively borrowed.
    unsafe { storage.assume_init_mut() }
}
