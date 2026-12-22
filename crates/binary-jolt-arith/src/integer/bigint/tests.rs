use std::path::Path;
use std::process::Command;

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::Value;

use super::*;
use crate::integer::{InRing, Lowering};

fn big_uint(words: &[u64]) -> BigUint {
    BigUint::new(
        words
            .iter()
            .flat_map(|word| [*word as u32, (*word >> 32) as u32])
            .collect(),
    )
}

fn values(class: &BigintClass, words: &[u64]) -> Vec<BigUint> {
    let record = big_uint(words);
    class
        .views()
        .iter()
        .map(|view| (&record >> view.offset) & ((BigUint::from(1u32) << view.width) - 1u32))
        .collect()
}

fn view(class: &BigintClass, kind: WideViewKind) -> &WideView {
    class.views().iter().find(|view| view.kind == kind).unwrap()
}

fn eval(class: &BigintClass, words: &[u64], form: &LinearForm) -> BigInt {
    form.lower(&InRing::<BigInt>::default())
        .eval_with(
            |slice| class.read_slice(words, slice),
            |sum, coefficient, bits| sum + coefficient * bits,
        )
        .unwrap()
}

fn residual(class: &BigintClass, words: &[u64], equation: &Equation) -> BigInt {
    let [product] = equation.products.as_slice() else {
        panic!("every bigint row must have exactly one product");
    };
    eval(class, words, &product.left) * eval(class, words, &product.right)
        - eval(class, words, &equation.rhs)
}

fn label(kind: WideViewKind) -> &'static str {
    match kind {
        WideViewKind::A => "A",
        WideViewKind::B => "B",
        WideViewKind::C => "C",
        WideViewKind::Slack => "S",
        WideViewKind::Quotient => "Q",
    }
}

fn from_hex(value: &Value) -> BigInt {
    let value = value.as_str().unwrap();
    if let Some(magnitude) = value.strip_prefix("-0x") {
        -BigInt::parse_bytes(magnitude.as_bytes(), 16).unwrap()
    } else {
        BigInt::parse_bytes(value.strip_prefix("0x").unwrap().as_bytes(), 16).unwrap()
    }
}

// keep: (c) bigint checker against independent class vectors
#[test]
fn checker_matches_all_256_bit_classes() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output = Command::new("python3")
        .args(["-B", "scripts/binary_jolt_bigint_check.py", "--json"])
        .current_dir(root)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let rows: Vec<Value> = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(rows.len(), 10);
    let classes: Vec<_> = BigintClass::all().collect();
    assert_eq!(classes.len(), 10);
    for (ordinal, (class, row)) in classes.iter().zip(&rows).enumerate() {
        assert_eq!(class.ordinal(), ordinal);
        assert_eq!(class.class_id(), 13 + ordinal);
        let flavour = class.flavour();
        assert_eq!(flavour.prime_slot(), row["slot"].as_u64().unwrap() as usize);
        let op = if row["op"] == "MULMOD" {
            BigintOperation::MulMod
        } else {
            assert_eq!(row["op"], "INVMOD");
            BigintOperation::InvMod
        };
        assert_eq!(flavour.operation(), op);
        assert_eq!(
            *class.modulus(),
            from_hex(&row["modulus"]).to_biguint().unwrap()
        );
        let modulus_words: Vec<u64> = row["modulus_words"]
            .as_array()
            .unwrap()
            .iter()
            .map(|word| u64::try_from(from_hex(word)).unwrap())
            .collect();
        assert_eq!(flavour.modulus().as_slice(), modulus_words);
        assert_eq!(u64::from(class.width()), row["width"].as_u64().unwrap());
        assert_eq!(
            class.logical_bits(),
            class.views().iter().map(|view| view.width).sum::<u32>()
        );
        assert_eq!(
            u64::from(class.logical_bits()),
            row["logical_bits"].as_u64().unwrap()
        );
        assert_eq!(
            u64::from(class.hint_bits()),
            row["advice_bits"].as_u64().unwrap()
        );

        let dummy = class.dummy();
        let offsets: Vec<_> = class.views().iter().map(|view| view.offset).collect();
        for (view, value) in class
            .views()
            .iter()
            .zip(values(class, dummy.logical_words()))
        {
            let width = match view.kind {
                WideViewKind::A | WideViewKind::B | WideViewKind::C => "width",
                WideViewKind::Slack => "slack_bits",
                WideViewKind::Quotient => "quotient_bits",
            };
            assert_eq!(u64::from(view.width), row[width].as_u64().unwrap());
            assert_eq!(
                value,
                from_hex(&row["dummy"][label(view.kind)])
                    .to_biguint()
                    .unwrap()
            );
        }

        let corners = row["corners"].as_array().unwrap();
        assert_eq!(corners.len(), 1 << class.views().len());
        for corner in corners {
            let record = class.views().iter().fold(BigUint::ZERO, |record, view| {
                let value = from_hex(&corner["views"][label(view.kind)]);
                record | (value.to_biguint().unwrap() << view.offset)
            });
            let mut words = record.to_u64_digits();
            words.resize(class.logical_bits().div_ceil(u64::BITS) as usize, 0);
            for (equation, key) in class.equations().iter().zip(["main", "guard"]) {
                assert_eq!(residual(class, &words, equation), from_hex(&corner[key]));
            }
        }

        for (equation, (bounds, bits)) in class
            .equations()
            .iter()
            .zip([("main_interval", "main_D"), ("guard_interval", "guard_D")])
        {
            let (low, high) = equation.residual_interval(&offsets).unwrap();
            assert_eq!(low, from_hex(&row[bounds][0]));
            assert_eq!(high, from_hex(&row[bounds][1]));
            assert_eq!(low.bits().max(high.bits()), row[bits].as_u64().unwrap());
            assert_eq!(
                residual(class, dummy.logical_words(), equation),
                BigInt::ZERO
            );
        }
        let exact_bound = ["main_interval", "guard_interval"]
            .into_iter()
            .flat_map(|key| row[key].as_array().unwrap().iter().map(from_hex))
            .map(|value| value.magnitude().clone())
            .max()
            .unwrap();
        assert_eq!(class.residual_bound(), BigInt::from(exact_bound));
        assert_eq!(class.residual_bits(), row["D"].as_u64().unwrap());
    }
    for slot in 5..=16 {
        assert!(BigintFlavour::from_slot(slot, false).is_none());
        assert!(BigintFlavour::from_slot(slot, true).is_none());
    }
}

fn operand_words(value: &BigUint) -> [u64; BigintFlavour::WORDS] {
    let digits = value.to_u64_digits();
    let mut words = [0; BigintFlavour::WORDS];
    words[..digits.len()].copy_from_slice(&digits);
    words
}

fn assert_record(class: &BigintClass, input: BigintInput<'_>, expected_c: BigUint) -> Vec<BigUint> {
    let record = match input {
        BigintInput::MulMod { a, b } => {
            class.encode_mulmod_words(&operand_words(a), &operand_words(b))
        }
        BigintInput::InvMod { b } => class.encode_invmod_words(&operand_words(b)),
    }
    .unwrap();
    let words = record.logical_words();
    assert!(big_uint(words).bits() <= u64::from(class.logical_bits()));
    let values = values(class, words);
    let p = class.modulus();
    let (c, s, q) = match (input, values.as_slice()) {
        (BigintInput::MulMod { a, b }, [record_a, record_b, c, s, q]) => {
            assert_eq!((record_a, record_b, c), (a, b, &expected_c));
            assert_eq!(a * b, q * p + c);
            (c, s, q)
        }
        (BigintInput::InvMod { b }, [record_b, c, s, q]) => {
            assert_eq!((record_b, c), (b, &expected_c));
            assert_eq!(b * c, q * p + 1u32);
            (c, s, q)
        }
        _ => panic!("wrong record layout"),
    };
    assert!(c < p);
    assert_eq!(c + s, p - 1u32);
    for equation in class.equations() {
        assert_eq!(residual(class, words, equation), BigInt::ZERO);
    }
    let slack_width = class.views()[class.views().len() - 2].width;
    assert_eq!(big_uint(record.advice_words()), s + (q << slack_width));
    values
}

// keep: (c) bigint record rows against independent modular arithmetic
#[test]
fn records_satisfy_rows_at_edges_and_random_inputs() {
    let mut rng = ChaCha8Rng::seed_from_u64(17);
    let one = BigUint::from(1u32);
    for class in BigintClass::all() {
        let p = class.modulus();
        let max = (&one << class.width()) - &one;
        let edges = [
            BigUint::ZERO,
            one.clone(),
            p - 1u32,
            p.clone(),
            p + 1u32,
            max,
        ];
        let random: Vec<_> = (0..20)
            .map(|_| BigUint::new(rng.gen::<[u32; 8]>().to_vec()))
            .collect();
        let top_bit_record = match class.flavour().operation() {
            BigintOperation::MulMod => {
                for a in &edges {
                    for b in &edges {
                        drop(assert_record(
                            &class,
                            BigintInput::MulMod { a, b },
                            a * b % p,
                        ));
                    }
                }
                for [a, b] in random.as_chunks::<2>().0 {
                    drop(assert_record(
                        &class,
                        BigintInput::MulMod { a, b },
                        a * b % p,
                    ));
                }
                let a = edges.last().unwrap();
                assert_record(&class, BigintInput::MulMod { a, b: a }, a * a % p)
            }
            BigintOperation::InvMod => {
                for b in edges
                    .iter()
                    .chain(&random)
                    .filter(|b| *b % p != BigUint::ZERO)
                {
                    drop(assert_record(
                        &class,
                        BigintInput::InvMod { b },
                        b.modpow(&(p - 2u32), p),
                    ));
                }
                let b = (edges.last().unwrap() / p) * p - 1u32;
                assert_record(&class, BigintInput::InvMod { b: &b }, p - 1u32)
            }
        };
        let q = top_bit_record.last().unwrap();
        assert_eq!(q.bits(), u64::from(class.views().last().unwrap().width));
    }
}

// keep: (e) bigint guard rejects noncanonical outputs
#[test]
fn guard_has_no_slack_for_noncanonical_outputs() {
    for class in BigintClass::all() {
        let guard = &class.equations()[1];
        let c_view = view(&class, WideViewKind::C);
        let slack = view(&class, WideViewKind::Slack);
        let offsets: Vec<_> = class.views().iter().map(|view| view.offset).collect();
        let coefficients = guard.rhs.bit_coefficients::<BigInt>(&offsets).unwrap();
        let slack_coefficients: Vec<_> = coefficients
            .coefficients
            .iter()
            .filter(|(bit, _)| (slack.offset..slack.offset + slack.width).contains(bit))
            .collect();
        assert_eq!(slack_coefficients.len(), slack.width as usize);
        assert!(slack_coefficients
            .iter()
            .all(|(_, coefficient)| coefficient > &BigInt::ZERO));

        // With S zero the residual is already negative. Each slack bit
        // decreases it, so no assignment of slack bits can make it zero.
        for delta in [0u32, 1] {
            let words = ((class.modulus() + delta) << c_view.offset).to_u64_digits();
            let mut words = words;
            words.resize(class.logical_bits().div_ceil(u64::BITS) as usize, 0);
            assert_eq!(residual(&class, &words, guard), -BigInt::from(delta + 1));
        }
    }
}

// keep: (c) result-only inverses must match full records even for unreduced port words.
#[test]
fn execution_inverse_matches_record_arithmetic() {
    let mut rng = ChaCha8Rng::seed_from_u64(23);
    for flavour in BigintFlavour::all().filter(|f| f.is_inverse()) {
        let check = |b| {
            let input = BigintInput::InvMod { b: &b };
            assert_eq!(
                BigintOutputs::result_from_words(flavour, input),
                BigintOutputs::from_words(flavour, input).map(|output| *output.result()),
                "{flavour:?} {b:?}"
            );
        };
        check([u64::MAX; WORDS]);
        for bit in 0..WIDTH {
            check(operand_words(&(BigUint::from(1_u32) << bit)));
        }
        let p = catalogue_modulus(flavour);
        let mut multiple = BigUint::ZERO;
        while multiple.bits() <= u64::from(WIDTH) {
            check(operand_words(&multiple));
            if multiple != BigUint::ZERO {
                check(operand_words(&(&multiple - 1_u32)));
            }
            check(operand_words(&(&multiple + 1_u32)));
            multiple += p;
        }
        for _ in 0..256 {
            check(rng.gen());
        }
    }
}

// keep: (e) inversion rejects all representable multiples of the modulus
#[test]
fn inversion_rejects_every_representable_multiple() {
    for class in BigintClass::all().filter(|class| class.flavour().is_inverse()) {
        let mut b = BigUint::ZERO;
        let mut rejected = 0;
        while b.bits() <= u64::from(class.width()) {
            assert_eq!(
                class.encode_invmod_words(&operand_words(&b)),
                Err(BigintError::NonInvertible)
            );
            b += class.modulus();
            rejected += 1;
        }
        assert_eq!(rejected, [2, 2, 2, 2, 6][class.flavour().prime_slot()]);
        assert_eq!(
            class.encode(BigintInput::InvMod { b: &b }),
            Err(BigintError::InputWidth(class.width()))
        );
    }
}

struct Modulo(BigInt);

impl Lowering for Modulo {
    type Value = BigInt;

    fn lift(&self, value: u64) -> BigInt {
        BigInt::from(value) % &self.0
    }

    fn add(&self, a: BigInt, b: BigInt) -> BigInt {
        (a + b) % &self.0
    }

    fn neg(&self, value: BigInt) -> BigInt {
        (&self.0 - value) % &self.0
    }
}

// keep: (c) wide-bit forms against direct modular evaluation
#[test]
fn wide_forms_lower_modulo_several_primes() {
    let mut rng = ChaCha8Rng::seed_from_u64(24);
    for class in BigintClass::all() {
        let count = class.logical_bits().div_ceil(u64::BITS) as usize;
        for words in [
            vec![0; count],
            vec![u64::MAX; count],
            (0..count).map(|_| rng.gen()).collect(),
        ] {
            let values: Vec<_> = values(&class, &words)
                .into_iter()
                .map(BigInt::from)
                .collect();
            let p = BigInt::from(class.modulus().clone());
            let one = BigInt::from(1);
            let expected = match values.as_slice() {
                [a, b, c, s, q] => [
                    a.clone(),
                    b.clone(),
                    &p * q + c,
                    BigInt::ZERO,
                    one.clone(),
                    c + s - &p + &one,
                ],
                [b, c, s, q] => [
                    c.clone(),
                    b.clone(),
                    &p * q + &one,
                    BigInt::ZERO,
                    one.clone(),
                    c + s - &p + &one,
                ],
                _ => panic!("wrong record layout"),
            };
            for q in [65_537, (1u128 << 61) - 1, (1u128 << 127) - 1] {
                let lowering = Modulo(BigInt::from(q));
                for (form, expected) in class
                    .equations()
                    .iter()
                    .flat_map(Equation::forms)
                    .zip(&expected)
                {
                    let lowered = form.lower_wide(&lowering);
                    for (index, (_, slice)) in lowered.slices.iter().enumerate() {
                        assert!(lowered.slices[..index]
                            .iter()
                            .all(|(_, earlier)| earlier != slice));
                    }
                    let actual = lowered
                        .eval_with(
                            |slice| class.read_slice(&words, slice),
                            |sum, coefficient, bits| (sum + coefficient * bits) % &lowering.0,
                        )
                        .unwrap();
                    let expected = ((expected % &lowering.0) + &lowering.0) % &lowering.0;
                    assert_eq!(actual, expected);
                }
            }
        }
    }
}

// keep: (c) wide slices reconstruct the expected cross-word bits
#[test]
fn wide_slice_reads_across_word_boundaries() {
    let class = BigintClass::new(BigintFlavour::from_slot(0, false).unwrap());
    let slice = SliceRead {
        view: 0,
        lo: 63,
        mask: u64::MAX,
    };
    assert_eq!(class.read_slice(&[1 << 63, 0x42], slice), Some(0x85));
    assert_eq!(class.read_slice(&[1 << 63], slice), None);
    assert_eq!(
        class.read_slice(&[0; 5], SliceRead { lo: 255, ..slice }),
        None
    );
}

// keep: (d) bigint advice bits map to the correct committed positions
#[test]
fn advice_layout_covers_each_bit_in_whole_and_split_records() {
    for class in BigintClass::all() {
        let (block_widths, split_widths, chunk_count): (&[u32], &[u32], usize) =
            match class.flavour().operation() {
                BigintOperation::MulMod => (&[512, 1], &[1024, 256, 1], 9),
                BigintOperation::InvMod => (&[512], &[1024], 8),
            };
        assert_eq!(
            class
                .advice_blocks()
                .map(|block| block.width())
                .collect::<Vec<_>>(),
            block_widths
        );
        let chunks: Vec<_> = class.advice_chunks().collect();
        assert_eq!(chunks.len(), chunk_count);
        let mut next = 0;
        for chunk in &chunks {
            assert_eq!(chunk.first(), next);
            assert_eq!(chunk.first() % chunk.width(), 0);
            assert!(chunk.width() <= u64::BITS);
            next += chunk.width();
        }
        assert_eq!(next, class.hint_bits());

        let advice_offset = view(&class, WideViewKind::Slack).offset;
        let whole = [class.logical_bits().next_power_of_two()];
        for widths in [&whole[..], split_widths] {
            let mut offset = 0;
            let rectangles: Vec<_> = widths
                .iter()
                .map(|&width| {
                    let start = offset;
                    offset += width;
                    start..offset
                })
                .collect();
            let contained = |start, width| {
                assert_eq!(
                    rectangles
                        .iter()
                        .filter(|rect| rect.contains(&start) && rect.contains(&(start + width - 1)))
                        .count(),
                    1
                );
            };
            for chunk in &chunks {
                contained(advice_offset + chunk.first(), chunk.width());
            }
            for offset in (0..advice_offset).step_by(u64::BITS as usize) {
                contained(offset, u64::BITS);
            }
        }
        let dummy = class.dummy();
        let values = values(&class, dummy.logical_words());
        let [.., s, q] = values.as_slice() else {
            panic!("missing advice views");
        };
        let slack_width = view(&class, WideViewKind::Slack).width;
        assert_eq!(big_uint(dummy.advice_words()), s + (q << slack_width));
    }
}
