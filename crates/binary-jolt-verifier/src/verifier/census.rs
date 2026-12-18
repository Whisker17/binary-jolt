//! Census-only call boundaries. Distinct constants prevent linker folding; the
//! host observes these symbols without adding output writes to the verifier.

#[inline(never)]
pub(super) fn main_opening_begin() {
    let _ = std::hint::black_box(0_u64);
}

#[inline(never)]
pub(super) fn main_opening_end() {
    let _ = std::hint::black_box(1_u64);
}

#[inline(never)]
pub(super) fn auxiliary_opening_begin() {
    let _ = std::hint::black_box(2_u64);
}

#[inline(never)]
pub(super) fn auxiliary_opening_end() {
    let _ = std::hint::black_box(3_u64);
}

#[inline(never)]
pub(super) fn advice_opening_begin() {
    let _ = std::hint::black_box(4_u64);
}

#[inline(never)]
pub(super) fn advice_opening_end() {
    let _ = std::hint::black_box(5_u64);
}
