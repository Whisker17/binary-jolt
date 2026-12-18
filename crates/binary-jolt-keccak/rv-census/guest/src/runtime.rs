//! Profiling services for the RV census and the GF128 guest contract.

use crate::envelope::{INPUT_ADDRESS, INPUT_LIMIT, OUTPUT_ADDRESS, OUTPUT_BYTES};
use crate::guest_main as entry;
use crate::{entropy::Entropy, outer::ENTROPY_LIMIT};
use getrandom::Error;
use std::slice;

const TRACK_ALLOCATOR_STATS: bool = true;

include!("runtime_core.rs");

static mut ENTROPY: Option<Entropy> = None;

pub fn install_entropy(bytes: Vec<u8>) -> Result<(), u64> {
    let tape = Entropy::new(bytes, ENTROPY_LIMIT)?;
    // SAFETY: one hart installs exactly one owned tape before any std HashMap initialization.
    unsafe {
        let state = &mut *ptr::addr_of_mut!(ENTROPY);
        if state.is_some() {
            return Err(55);
        }
        *state = Some(tape);
    }
    Ok(())
}

pub fn entropy_consumed() -> u64 {
    // SAFETY: no concurrent access to the owned profiling tape.
    unsafe {
        (&*ptr::addr_of!(ENTROPY))
            .as_ref()
            .map_or(0, |state| state.consumed() as u64)
    }
}

pub fn stats() -> Stats {
    // SAFETY: the guest has one hart and no interrupt handlers.
    unsafe { STATS }
}

pub fn bounds() -> (u64, u64) {
    (
        ptr::addr_of!(__stack_top) as u64,
        ptr::addr_of!(__heap_end) as u64,
    )
}

pub fn input() -> Result<&'static [u8], u64> {
    // SAFETY: the aperture contains this aligned word even for empty inputs.
    let len = unsafe { ptr::read_volatile(INPUT_ADDRESS as *const u64) } as usize;
    if !(size_of::<u64>()..=INPUT_LIMIT).contains(&len) {
        return Err(1);
    }
    // SAFETY: the checked length stays inside the immutable public input aperture.
    Ok(unsafe { slice::from_raw_parts(ptr::with_exposed_provenance(INPUT_ADDRESS), len) })
}

fn report_failure() {
    let snapshot = stats();
    for (index, value) in [
        snapshot.allocations,
        snapshot.reallocations,
        snapshot.deallocations,
        snapshot.live,
        snapshot.peak,
        snapshot.retained,
        snapshot.requested,
        entropy_consumed(),
    ]
    .into_iter()
    .enumerate()
    {
        output(index + 2, value);
    }
    output(16, entropy_consumed());
}

#[no_mangle]
pub unsafe extern "C" fn sys_rand(buffer: *mut u32, words: usize) {
    entropy_words(buffer, words);
}

unsafe fn entropy_words(buffer: *mut u32, words: usize) {
    let Some(count) = words.checked_mul(4) else {
        output(0, 109);
        census_abort();
    };
    entropy_bytes(buffer.cast(), count);
}

// getrandom 0.4 retains this symbol name for its custom backend.
#[no_mangle]
pub unsafe extern "Rust" fn __getrandom_v03_custom(dest: *mut u8, len: usize) -> Result<(), Error> {
    entropy_bytes(dest, len);
    Ok(())
}

unsafe fn entropy_bytes(buffer: *mut u8, count: usize) {
    if count == 0 {
        return;
    }
    let Some(state) = (&mut *ptr::addr_of_mut!(ENTROPY)).as_mut() else {
        output(0, 110);
        census_abort();
    };
    let bytes = match state.take(count) {
        Ok(bytes) => bytes,
        Err(code) => {
            output(0, code);
            census_abort();
        }
    };
    ptr::copy_nonoverlapping(bytes.as_ptr(), buffer, count);
}
