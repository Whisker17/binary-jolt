use binary_jolt_arith::integer::{
    bigint::{BigintClass, BigintRecord, WideViewKind},
    SliceRead,
};
use binary_jolt_isa::{
    BigintFlavour, BigintOperation, PortCall, PortCounts, SourceExecutionError, SourceTraceError,
};
use common::protected_words::ProtectedWords;
use jolt_riscv::JOLT_SUCCESS_WORD;
use num_bigint::BigUint;
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::{array, convert::Infallible};

use super::{integer, setup, Collected, SourceSinkError, SourceTracerBackend, ENTRY};

type Words = [u64; BigintFlavour::WORDS];

const ZERO: Words = [0; BigintFlavour::WORDS];
const ONE: Words = [1, 0, 0, 0];
const TWO: Words = [2, 0, 0, 0];
const MAX: Words = [u64::MAX; BigintFlavour::WORDS];
const OPERAND: Words = [0x0102_0304_0506_0708, 0x0910_1112_1314_1516, 17, 18];
const OLD_C: Words = [19, 20, 21, 22];
const DISJOINT: [usize; 3] = [0, 4, 8];

fn words(value: &BigUint) -> Words {
    let mut limbs = value.to_u64_digits();
    assert!(limbs.len() <= BigintFlavour::WORDS);
    limbs.resize(BigintFlavour::WORDS, 0);
    limbs.try_into().unwrap()
}

fn hex_words(hex: &str) -> Words {
    words(&BigUint::parse_bytes(hex.as_bytes(), 16).unwrap())
}

fn view_words(class: &BigintClass, record: &BigintRecord, view: usize) -> Words {
    array::from_fn(|word| {
        class
            .read_slice(
                record.logical_words(),
                SliceRead {
                    view,
                    lo: word as u32 * u64::BITS,
                    mask: u64::MAX,
                },
            )
            .unwrap()
    })
}

fn trace_calls(
    calls: &[BigintFlavour],
    bases: [usize; 3],
    buffers: [Words; 3],
) -> ([u64; 3], Result<Collected, SourceSinkError<Infallible>>) {
    let backend = SourceTracerBackend::with_chunk_size(0, 2);
    let program: Vec<_> = calls
        .iter()
        .map(|flavour| flavour.word())
        .chain([JOLT_SUCCESS_WORD])
        .collect();
    let mut execution = setup(&backend, &program);
    let cpu = &mut execution.cpu;
    let data = cpu.ram.jolt_device.memory_layout.heap_end - 0x200;
    let addresses = bases.map(|base| data + 8 * base as u64);
    cpu.x[10..13].copy_from_slice(&addresses.map(|address| address as i64));
    for (word, value) in buffers.into_iter().flatten().enumerate() {
        cpu.ram.store_doubleword_raw(data + 8 * word as u64, value);
    }
    let result = backend
        .stream(execution, Collected::default(), true)
        .map(|output| output.trace);
    (addresses, result)
}

fn assert_arithmetic_vector(
    class: &BigintClass,
    bases: [usize; 3],
    buffers: [Words; 3],
    expected: Words,
) {
    let flavour = class.flavour();
    let memory = buffers.as_flattened();
    let pre_words: [Words; 3] = bases.map(|base| {
        memory[base..base + BigintFlavour::WORDS]
            .try_into()
            .unwrap()
    });
    let (record, writer) = match flavour.operation() {
        BigintOperation::MulMod => {
            let [a, b, _] = pre_words;
            (class.encode_mulmod_words(&a, &b).unwrap(), 2)
        }
        BigintOperation::InvMod => {
            let [b, _, _] = pre_words;
            (class.encode_invmod_words(&b).unwrap(), 1)
        }
    };

    let (addresses, trace) = trace_calls(&[flavour], bases, buffers);
    let trace = trace.unwrap();
    let [fact] = trace.ports.as_slice() else {
        panic!("expected one fact for {flavour:?}, got {:?}", trace.ports);
    };
    let [emitted] = trace.records.bigint.as_slice() else {
        panic!(
            "expected one record for {flavour:?}, got {:?}",
            trace.records.bigint
        );
    };
    assert_eq!((emitted.cycle, emitted.flavour), (0, flavour));
    assert_eq!((fact.cycle, fact.call), (0, PortCall::Bigint(flavour)));
    assert_eq!(fact.ports.len(), writer + 1, "{flavour:?} at {bases:?}");
    for (index, port) in fact.ports.iter().enumerate() {
        assert_eq!(port.first_address, addresses[index]);
        assert_eq!(port.pre_words, pre_words[index], "{flavour:?} port {index}");
        if index < writer {
            assert!(port.xor_deltas.is_none());
            assert_eq!(view_words(class, &record, index), pre_words[index]);
        }
    }

    let writer = &fact.ports[writer];
    let deltas: Words = writer.xor_deltas.as_deref().unwrap().try_into().unwrap();
    let source_c: Words = array::from_fn(|word| writer.pre_words[word] ^ deltas[word]);
    let view = class
        .views()
        .iter()
        .position(|view| view.kind == WideViewKind::C)
        .unwrap();
    assert_eq!(source_c, expected, "{flavour:?} at {bases:?}");
    assert_eq!(source_c, view_words(class, &record, view), "{flavour:?} C");
    assert_eq!(*emitted.outputs.result(), expected, "{flavour:?} record C");

    let modulus = integer(&flavour.modulus());
    let c = integer(emitted.outputs.result());
    let q = integer(emitted.outputs.quotient());
    let s = integer(emitted.outputs.slack());
    assert!(c < modulus, "{flavour:?} range of C");
    assert_eq!(s, &modulus - 1u32 - &c, "{flavour:?} S");
    let first = integer(&pre_words[0]);
    match flavour.operation() {
        BigintOperation::MulMod => {
            assert_eq!(
                first * integer(&pre_words[1]),
                q * modulus + c,
                "{flavour:?} Q"
            );
        }
        BigintOperation::InvMod => {
            assert_eq!(c * first, q * modulus + 1u32, "{flavour:?} Q");
        }
    }
}

// keep: (d) PR19–21 use these class IDs and catalogue moduli for records and links.
#[test]
fn class_ids_and_moduli_match_the_flavour_catalogue() {
    for flavour in BigintFlavour::all() {
        let class = BigintClass::new(flavour);
        assert_eq!(class.class_id(), 13 + usize::from(flavour.index()));
        assert_eq!(*class.modulus(), integer(&flavour.modulus()));
    }
}

// keep: (c) emitted bigint records satisfy the quotient and slack identities at operand boundaries and seeded random inputs.
#[test]
fn arithmetic_boundaries_match_source_and_class_outputs() {
    let mut rng = StdRng::seed_from_u64(847);
    for flavour in BigintFlavour::all() {
        let class = BigintClass::new(flavour);
        let modulus = integer(&flavour.modulus());
        let last_residue = words(&(&modulus - 1u32));
        let unreduced_one = words(&(&modulus + 1u32));
        match flavour.operation() {
            BigintOperation::MulMod => {
                let edges = [
                    [ZERO, OPERAND],
                    [ONE, OPERAND],
                    [last_residue, last_residue],
                    [flavour.modulus(), ONE],
                    [unreduced_one, OPERAND],
                    [MAX, MAX],
                ];
                for [a, b] in edges.into_iter().chain((0..16).map(|_| rng.gen())) {
                    let c = words(&((integer(&a) * integer(&b)) % &modulus));
                    assert_arithmetic_vector(&class, DISJOINT, [a, b, OLD_C], c);
                }
            }
            BigintOperation::InvMod => {
                let edges = [ONE, TWO, last_residue, unreduced_one, MAX];
                let exponent = &modulus - 2u32;
                for b in edges.into_iter().chain((0..16).map(|_| rng.gen())) {
                    let c = words(&integer(&b).modpow(&exponent, &modulus));
                    assert_arithmetic_vector(&class, DISJOINT, [b, OLD_C, ZERO], c);
                }
                let max = integer(&MAX);
                let mut b = BigUint::ZERO;
                while b <= max {
                    let (_, result) = trace_calls(&[flavour], DISJOINT, [words(&b), OLD_C, ZERO]);
                    assert!(
                        matches!(
                            result,
                            Err(SourceSinkError::Trace(SourceExecutionError::Source(
                                SourceTraceError::NonInvertibleBigint { pc: ENTRY }
                            )))
                        ),
                        "{flavour:?} at {b:x}: {result:?}",
                    );
                    b += &modulus;
                }
            }
        }
    }
}

// keep: (d) PR19–21 use pre-call operands for the aliased RAM ports.
#[test]
fn aliased_ports_use_pre_call_operands() {
    let mul = BigintClass::new(BigintFlavour::from_slot(0, false).unwrap());
    assert_arithmetic_vector(
        &mul,
        [0, 4, 0],
        [OPERAND, TWO, OLD_C],
        hex_words("2400000000000000221220222426282a2c020406080a0c0e10"),
    );
    assert_arithmetic_vector(
        &mul,
        [0, 0, 8],
        [OPERAND, TWO, OLD_C],
        hex_words("58bcd32ca640fdd9ac228c324daed8e084ffef0f7ddf48c04acff429d7b6c59a"),
    );
    assert_arithmetic_vector(
        &mul,
        [0, 4, 2],
        [[3, 1, 0, 0], [5, 2, 0, 0], OLD_C],
        [15, 11, 2, 0],
    );

    let inv = BigintClass::new(BigintFlavour::from_slot(0, true).unwrap());
    let inverse_of_two = words(&((inv.modulus() + 1u32) >> 1usize));
    for output in [0, 1] {
        assert_arithmetic_vector(&inv, [0, output, 8], [TWO, OLD_C, ZERO], inverse_of_two);
    }
    assert_protected_advice_aliases(inv.flavour());
}

fn assert_protected_advice_aliases(flavour: BigintFlavour) {
    let backend = SourceTracerBackend::with_chunk_size(0, 2);
    for b in [ONE, TWO] {
        let advice: Vec<_> = b.into_iter().flat_map(u64::to_le_bytes).collect();
        for trusted in [false, true] {
            let mut execution = setup(&backend, &[flavour.word(), JOLT_SUCCESS_WORD]);
            let cpu = &mut execution.cpu;
            let device = &mut cpu.ram.jolt_device;
            let layout = &device.memory_layout;
            let address = if trusted {
                device.trusted_advice.clone_from(&advice);
                layout.trusted_advice_start
            } else {
                device.untrusted_advice.clone_from(&advice);
                layout.untrusted_advice_start
            };
            let domain = layout.max_ram_k().unwrap() as u64;
            cpu.ram.source_protected_words =
                Some(ProtectedWords::new(layout, ENTRY, 2, domain).unwrap());
            cpu.x[10..12].fill(address as i64);

            let result = backend.stream(execution, Collected::default(), true);
            if b == ONE {
                let output = result.unwrap();
                let preserved = if trusted {
                    output.device.trusted_advice
                } else {
                    output.device.untrusted_advice
                };
                assert_eq!(preserved, advice);
                let [event] = output.trace.ports.as_slice() else {
                    panic!("expected one protected inverse call");
                };
                assert_eq!((event.cycle, event.call), (0, PortCall::Bigint(flavour)));
                let port = &event.ports[1];
                assert_eq!(port.pre_words, ONE);
                assert_eq!(port.xor_deltas.as_deref(), Some(ZERO.as_slice()));
            } else {
                assert!(
                    matches!(
                        result,
                        Err(SourceSinkError::Trace(SourceExecutionError::Source(
                            SourceTraceError::OutOfBounds { pc: ENTRY, address: rejected }
                        ))) if rejected == address
                    ),
                    "{result:?}"
                );
            }
        }
    }
}

// keep: (d) PR20 uses these dummy RAM views as V_dummy in the prefix check.
#[test]
fn dummy_ram_views_match_port_order_and_values() {
    for flavour in BigintFlavour::all() {
        let class = BigintClass::new(flavour);
        let dummy = class.dummy();
        let views: Vec<_> = class
            .views()
            .iter()
            .enumerate()
            .filter(|(_, view)| {
                matches!(
                    view.kind,
                    WideViewKind::A | WideViewKind::B | WideViewKind::C
                )
            })
            .map(|(index, view)| (view.kind, view_words(&class, &dummy, index)))
            .collect();
        let expected: &[_] = match flavour.operation() {
            BigintOperation::MulMod => &[
                (WideViewKind::A, ZERO),
                (WideViewKind::B, ZERO),
                (WideViewKind::C, ZERO),
            ],
            BigintOperation::InvMod => &[(WideViewKind::B, ONE), (WideViewKind::C, ONE)],
        };
        assert_eq!(views, expected, "{flavour:?}");
    }
}

fn assert_class_counts(
    trace: &Collected,
    calls: usize,
    classes: &[(BigintFlavour, &[usize])],
    words: usize,
) {
    assert_eq!(trace.ports.len(), calls);
    for (cycle, fact) in trace.ports.iter().enumerate() {
        assert_eq!(fact.cycle, cycle);
    }
    for &(flavour, cycles) in classes {
        let actual: Vec<_> = trace
            .ports
            .iter()
            .filter(|fact| fact.call == PortCall::Bigint(flavour))
            .map(|fact| fact.cycle)
            .collect();
        assert_eq!(actual, cycles, "{flavour:?}");
    }
    assert_eq!(
        trace.counts,
        PortCounts {
            rows: calls,
            words,
            writes: 4 * calls,
        }
    );
}

// keep: (d) PR20 uses the inverse-only trace to check counts with nonzero dummy views.
#[test]
fn inverse_only_trace_preserves_class_order_and_counts() {
    let inv = BigintFlavour::from_slot(0, true).unwrap();
    let calls = [inv; 3];
    let (_, trace) = trace_calls(&calls, DISJOINT, [TWO, OLD_C, ZERO]);
    assert_class_counts(&trace.unwrap(), calls.len(), &[(inv, &[0, 1, 2])], 3 * 8);
}

// keep: (d) PR19–21 use interleaved calls to check unequal per-class counts and links.
#[test]
fn mixed_trace_preserves_order_and_unequal_class_counts() {
    let mul = BigintFlavour::from_slot(0, false).unwrap();
    let inv = BigintFlavour::from_slot(1, true).unwrap();
    let calls = [mul, inv, mul, mul];
    let (_, trace) = trace_calls(&calls, DISJOINT, [TWO, OPERAND, OLD_C]);
    assert_class_counts(
        &trace.unwrap(),
        calls.len(),
        &[(mul, &[0, 2, 3]), (inv, &[1])],
        3 * 12 + 8,
    );
}
