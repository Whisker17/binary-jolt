use super::*;
use binary_jolt_verifier::whir::{code::encode_by_definition, fold::FoldForm, params::Queries};
use jolt_field::F128;

fn fields(bytes: &[u8]) -> impl Iterator<Item = F128> + '_ {
    let (words, tail) = bytes.as_chunks::<16>();
    assert!(tail.is_empty());
    words
        .iter()
        .map(|&b| F128::from_raw(u128::from_le_bytes(b)))
}

fn positions(queries: Queries, d: usize, events: &[TranscriptEvent<F128>]) -> Vec<usize> {
    let Queries::Count(count) = queries else {
        return (0..1 << d).collect();
    };
    let mut xs: Vec<_> = events
        .iter()
        .flat_map(|event| {
            let TranscriptEvent::Challenges(draw) = event else {
                unreachable!()
            };
            let [word] = draw.as_slice() else {
                unreachable!()
            };
            (0..4).map(move |i| (word.to_raw() >> (32 * i)) as usize & ((1 << d) - 1))
        })
        .take(count as usize)
        .collect();
    assert_eq!(xs.len(), count as usize);
    xs.sort_unstable();
    xs.dedup();
    xs
}

impl Run {
    pub(super) fn first_difference(
        &self,
        tape: &RecordedTranscript,
        proof: &[u8],
        kind: &str,
    ) -> Option<usize> {
        let levels = self.schedule.levels();
        let last = levels.len() - 1;
        let l = &levels[last];
        let prefix = self
            .dump
            .iter()
            .take_while(|(k, _)| k.name != "whir.final")
            .filter(|(_, v)| {
                matches!(
                    v,
                    Item::Absorb { .. } | Item::Squeeze(_) | Item::Challenges(_)
                )
            })
            .count();
        assert_eq!(&tape.events()[..prefix], &self.tape.events()[..prefix]);
        let suffix = &tape.events()[prefix..];
        let message = |i: usize| {
            let TranscriptEvent::Absorb(bytes) = &suffix[i] else {
                unreachable!()
            };
            fields(bytes)
        };
        let mut coefficients: Vec<_> = message(0).collect();
        let overflow = l.overflow_len() != 0;
        // Moving the correction across the equality appends X_(2^c) times the overflow.
        if overflow {
            coefficients.extend(message(1));
            coefficients.resize(2 << l.c, F128::from_raw(0));
        }
        let code =
            encode_by_definition(&coefficients, l.c + usize::from(overflow), l.d, 1).unwrap();
        let start = 1 + usize::from(overflow) + 2 * usize::from(l.grind_bits.is_some());
        let xs = positions(l.queries, l.d, &suffix[start..]);
        let at = self.opening
            + self
                .dump
                .iter()
                .filter(|(k, _)| k.stage == "open")
                .take_while(|(k, _)| *k != key("open", "whir.leaves", last))
                .map(|entry| wire_bytes(entry).len())
                .sum::<usize>();
        let mut draws = self.tape.events()[..prefix]
            .iter()
            .rev()
            .filter_map(|event| match event {
                TranscriptEvent::Challenges(values) => Some(values[0]),
                _ => None,
            });
        let mut challenges: Vec<_> = (0..l.k)
            .map(|_| {
                let b = match l.kind.fold_form() {
                    FoldForm::Scalar => F128::from_raw(0),
                    FoldForm::Affine => draws.next().unwrap(),
                };
                (draws.next().unwrap(), b)
            })
            .collect();
        challenges.reverse();
        let mut first = None;
        for (&x, leaf) in xs
            .iter()
            .zip(proof[at..at + xs.len() * l.leaf_bytes].chunks_exact(l.leaf_bytes))
        {
            let mut folded = F128::from_raw(0);
            for (lane, value) in fields(leaf).enumerate() {
                folded += challenges
                    .iter()
                    .enumerate()
                    .fold(value, |product, (bit, &(a, b))| {
                        product
                            * if lane & (1 << bit) == 0 {
                                F128::from_raw(1) + a
                            } else {
                                a + b * F128::from_raw(x as u128)
                            }
                    });
            }
            let differs = folded != code[x];
            assert_eq!(differs, kind == "final_value" || x >= 1 << l.c);
            if differs {
                first.get_or_insert(x);
            }
        }
        first
    }
}
