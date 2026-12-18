//! Nested phase markers for the opt-in Node census guest.

#[cfg(target_os = "zkvm")]
use std::sync::OnceLock;

#[derive(Clone, Copy)]
#[repr(usize)]
pub enum RowPhase {
    Decode,
    Shape,
    Terminal,
    Merkle,
    Whir,
    SumcheckGkr,
    BitzPrime,
    Runtime,
}

impl RowPhase {
    pub const NAMES: [&str; 8] = [
        "decode",
        "shape",
        "terminal",
        "merkle",
        "whir",
        "sumcheck_gkr",
        "bitz_prime",
        "runtime",
    ];

    pub const ENTER: u64 = 0x80;
    pub const LEAVE: u64 = 0x90;
}

#[cfg(target_os = "zkvm")]
static OBSERVER: OnceLock<fn(u64)> = OnceLock::new();

#[cfg(target_os = "zkvm")]
pub fn observe(write: fn(u64)) {
    let _observer = OBSERVER.get_or_init(|| write);
}

#[cfg(target_os = "zkvm")]
pub(crate) struct Span(u64);

#[cfg(target_os = "zkvm")]
impl Span {
    #[inline]
    pub(crate) fn enter(phase: RowPhase) -> Self {
        let phase = phase as u64;
        if let Some(write) = OBSERVER.get() {
            write(RowPhase::ENTER + phase);
        }
        Self(phase)
    }
}

#[cfg(target_os = "zkvm")]
impl Drop for Span {
    #[inline]
    fn drop(&mut self) {
        if let Some(write) = OBSERVER.get() {
            write(RowPhase::LEAVE + self.0);
        }
    }
}
