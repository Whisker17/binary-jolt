//! Rejection-sampling behavior with scripted bit sources.
#![expect(
    clippy::unwrap_used,
    reason = "test fixtures and assertions fail by panicking"
)]

use binary_jolt_integer::{
    range_bits, sample_below, with_modulus, BitSource, SampleError, MAX_SAMPLE_ATTEMPTS,
};

/// Replays a fixed list of values and records each requested bit count.
struct Script {
    values: Vec<u128>,
    requests: Vec<u32>,
}

impl Script {
    fn new(values: &[u128]) -> Self {
        Self {
            values: values.iter().rev().copied().collect(),
            requests: Vec::new(),
        }
    }
}

impl BitSource for Script {
    fn draw_bits(&mut self, count: u32) -> u128 {
        self.requests.push(count);
        self.values.pop().unwrap()
    }
}

// keep: (c) sample width at power-of-two boundaries
#[test]
fn range_bits_is_ceil_log2() {
    let cases = [
        (1u128, 0u32),
        (2, 1),
        (3, 2),
        (4, 2),
        (5, 3),
        (1 << 64, 64),
        ((1 << 64) + 1, 65),
        (1 << 127, 127),
        ((1 << 127) + 1, 128),
        (u128::MAX, 128),
    ];
    for (m, bits) in cases {
        assert_eq!(range_bits(m), bits, "m = {m}");
    }
}

// keep: (e) range sampling discards out-of-range draws
#[test]
fn rejects_values_at_or_above_the_bound() {
    let mut source = Script::new(&[7, 5, 4]);
    assert_eq!(sample_below(&mut source, 5), Ok(4));
    assert_eq!(source.requests, vec![3, 3, 3]);
}

/// Counts through every 3-bit value in order.
struct Cycle {
    next: u128,
}

impl BitSource for Cycle {
    fn draw_bits(&mut self, count: u32) -> u128 {
        assert_eq!(count, 3);
        let value = self.next;
        self.next = (self.next + 1) % 8;
        value
    }
}

// keep: (c) uniform sampler outputs over a complete input cycle
#[test]
fn one_full_cycle_of_draws_yields_each_value_once() {
    // A reduction modulo the bound would map 5, 6 and 7 onto 0, 1 and 2.
    let mut source = Cycle { next: 0 };
    let outputs: Vec<u128> = (0..5)
        .map(|_| sample_below(&mut source, 5).unwrap())
        .collect();
    assert_eq!(outputs, vec![0, 1, 2, 3, 4]);
    assert_eq!(source.next, 5);
    assert_eq!(sample_below(&mut source, 5), Ok(0));
    assert_eq!(source.next, 1);
}

// keep: (e) sampling fails when the retry budget is exhausted
#[test]
fn exhaustion_fails_after_the_cap() {
    let mut calls = 0u32;
    let mut always_bound = |_: u32| {
        calls += 1;
        5
    };
    assert_eq!(
        sample_below(&mut always_bound, 5),
        Err(SampleError::Exhausted {
            attempts: MAX_SAMPLE_ATTEMPTS
        })
    );
    assert_eq!(calls, 256);

    let mut source = Script::new(&[5; 255].into_iter().chain([2]).collect::<Vec<_>>());
    assert_eq!(sample_below(&mut source, 5), Ok(2));
}

// keep: (e) sampling rejects sources that exceed the requested width
#[test]
fn overwide_source_output_fails_closed() {
    let mut source = Script::new(&[8]);
    assert_eq!(
        sample_below(&mut source, 5),
        Err(SampleError::SourceOverflow { count: 3, value: 8 })
    );
    let mut source = Script::new(&[1]);
    assert_eq!(
        sample_below(&mut source, 1),
        Err(SampleError::SourceOverflow { count: 0, value: 1 })
    );
}

// keep: (e) empty range rejection and full-width edge cases
#[test]
fn degenerate_and_full_width_bounds() {
    let mut source = Script::new(&[]);
    assert_eq!(sample_below(&mut source, 0), Err(SampleError::EmptyRange));
    assert_eq!(source.requests, Vec::<u32>::new());

    let mut source = Script::new(&[0]);
    assert_eq!(sample_below(&mut source, 1), Ok(0));
    assert_eq!(source.requests, vec![0]);

    let mut source = Script::new(&[u128::MAX, u128::MAX - 1]);
    assert_eq!(sample_below(&mut source, u128::MAX), Ok(u128::MAX - 1));
    assert_eq!(source.requests, vec![128, 128]);
}

// keep: (e) field sampling discards noncanonical draws
#[test]
fn field_sampling_rejects_out_of_range_residues() {
    let q = (1u128 << 116) + 33;
    with_modulus(q, |fq| {
        let mut source = Script::new(&[q, (1 << 117) - 1, q - 1]);
        let element = fq.sample(&mut source).unwrap();
        assert_eq!(fq.to_canonical(element), q - 1);
        assert_eq!(source.requests, vec![117, 117, 117]);
    })
    .unwrap();
}
