use super::*;

// keep: (d) shared and ungrouped port relations must agree through the common transcript and the ordered tensor claims
#[test]
fn mixed_port_rounds() {
    for (suite, digest) in [
        (
            HashSuite::Sha3_256,
            "d4eec732d30e972ed23d60687aa3c304053994a8c97f4920af35d5876ab18e61",
        ),
        (
            HashSuite::Keccak256,
            "3fb99d26bbf1d932d0af62df8b46f2614adfc1a90302ea0c9dd05061112fb22b",
        ),
    ] {
        let mut fixtures = vec![sponge(8)];
        fixtures.extend((0..10).map(|i| class(i, 8, 3)));
        fixtures.extend([
            crossing(Family::StraddleLoad, 26),
            crossing(Family::StraddleStore, 11),
        ]);
        let batch = cases(fixtures, true, suite);
        assert_eq!(check_batch(&batch, suite), digest);
    }
}

// keep: (d) occupancy and protection control the presence of record rounds, virtual read targets and each separate parameter draw
#[test]
fn optional_port_families() {
    for (fixtures, protected, digest) in [
        (
            vec![sponge(6)],
            true,
            "94b584fc18dc0df40e881ff5c74177b0698e1dcab920adb7ce3ac49870def3d8",
        ),
        (
            vec![sponge(7), class(0, 7, 3), class(1, 7, 3)],
            false,
            "8d0802d13e93a45690a245d64edf6c8b16eeea037caa5cb222ff696875ad7217",
        ),
        (
            vec![crossing(Family::StraddleLoad, 1)],
            false,
            "b371babd1bc7dd53dc02031430b6be5bf241ea3ef5c1ecdba1cda9e1c35f6a0f",
        ),
        (
            vec![crossing(Family::StraddleStore, 1)],
            true,
            "0c5941508aa71eb58fd9baa3190caccbe8a66133b96156358b5827c2b5795fd0",
        ),
        (
            crossings(),
            false,
            "ba2079fba05dce5c6cb9dd8b0ae02ac8b670f4ce55e05d1f0da60c32fe4d7586",
        ),
    ] {
        let batch = cases(fixtures, protected, HashSuite::Sha3_256);
        assert_eq!(check_batch(&batch, HashSuite::Sha3_256), digest);
    }
}

// keep: (c) the ten X classes select precisely their live prefixes and retain distinct weight and byte-address links
#[test]
fn class_counts_and_link_targets() {
    let fixtures = (0..10)
        .map(|index| class(index, 8, 1 + u32::from(index % 3)))
        .collect();
    let cases = cases(fixtures, true, HashSuite::Keccak256);
    assert_eq!(cases.len(), 10);
    for (index, case) in cases.iter().enumerate() {
        let family = &case.fixture.family;
        let Selector::Tiles(tiles) = &family.selector else {
            panic!("missing class")
        };
        let live = 1 + index % 3;
        assert_eq!(tiles.class() as usize, index);
        assert_eq!(tiles.live(), live as u64);
        let point = &case.draws.tau;
        let expected: F128 = (0..live).map(|g| at(point, g)).sum();
        assert_eq!(tiles.mass(tiles.class(), point).unwrap(), expected);
        assert_eq!(
            tiles.mass((index as u8 + 1) % 10, point).unwrap(),
            F128::zero()
        );
        for g in 0..4 {
            assert_eq!(tiles.selects(tiles.class(), g), g < live);
        }
        assert_eq!(
            sums(&case.bank(&case.fixture.records).provers),
            case.targets
        );
    }
}

// keep: (c) a maximal affine addend aliases Generate and Propagate after their different public constants are removed
#[test]
fn shared_carry_field() {
    use binary_jolt_verifier::stages::reduce::ports::CarryKind;

    let mut fixture = class(0, 8, 3);
    // Chunk 6 can generate a carry into chunk 7, whose addend is 7.
    fixture.family.ram = ram_at(8, 0x7e40_0000);
    let suite = HashSuite::Sha3_256;
    let batch = cases(vec![fixture], true, suite);
    let case = &batch[0];
    let family = &case.fixture.family;
    let ends = prove(&batch, false);
    let mut hash = Sha3_256::new();
    let end = replay(case, &ends, &mut hash);
    let carry = |kind| Functional::Carry {
        port: 0,
        chunk: 7,
        kind,
        addend: 7,
    };
    let keys = [
        (CarryKind::Generate, F128::zero()),
        (CarryKind::Propagate, F128::one()),
    ];
    let (_, &linear) = end
        .fields
        .iter()
        .zip(&end.values)
        .find(|(field, _)| {
            keys.iter()
                .all(|&(kind, c)| field.functionals.contains(&(carry(kind), c)))
        })
        .unwrap();
    assert_ne!(linear, F128::zero());
    assert_ne!(linear, F128::one());
    let reads = case.draws.reads(family);
    for (kind, constant) in keys {
        let read = reads.read(family, carry(kind)).unwrap().unwrap();
        let mut expected = F128::zero();
        for g in 0..4 {
            let base = case.fixture.records.get(g).map_or(0, |row| row.bases[0]);
            let digit = base >> 22;
            let selected = match kind {
                CarryKind::Generate => digit + 7 >= 8,
                CarryKind::Propagate => digit + 7 == 7,
            };
            let bit = F128::from_raw(u128::from(selected));
            assert_eq!(
                read.evaluate(&family.bases[0].encode(base).unwrap())
                    .unwrap(),
                bit
            );
            expected += at(&end.record, g) * bit;
        }
        assert_eq!(expected, linear + constant);
    }
    tensors(&batch, vec![end], &mut hash, suite);
}
