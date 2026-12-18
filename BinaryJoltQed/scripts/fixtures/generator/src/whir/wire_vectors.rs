use super::{case, fields, hex, ok, outcome, splice, TRACE_SET};
use crate::{fixed_transcript, pattern};
use binary_jolt_arith::Configuration;
use binary_jolt_verifier::{
    commitment::{BitsCommitmentScheme, BitsGeometry, BitsOpening, BitsWire},
    error::ProofDecodeError,
    grinding::GrindBits,
    native_nonce,
    whir::{
        fold::{FoldForm, RoundRecord},
        merkle::Leaves,
        params::{ParameterSet, Queries, Schedule, TraceContext, TraceOpening},
        wire::{WhirCommitment, WhirLevelMessage, WhirLevelProof, WhirOpeningProof},
        WhirBits,
    },
};
use jolt_field::{Zero, F128};
use serde_json::{json, Value};

fn commitments(cases: &mut Vec<Value>) {
    for id in [0, 7, 255] {
        cases.push(case(
            "trace_set",
            id.to_string(),
            json!({"set":id,"log_rows":1}),
            outcome(ParameterSet::trace(id).map(ParameterSet::id)),
        ));
    }
    let root = pattern(32, 255);
    let samples = pattern(32, 53);
    let mut check = |id: &str, log_rows, bytes: &[u8], valid: bool| {
        let g = BitsGeometry { log_rows };
        let decoded = WhirCommitment::read_for(bytes, g, TraceOpening::Public);
        assert_eq!(decoded.is_some(), valid, "{id}");
        let rust = if let Some(cm) = decoded {
            let mut written = vec![];
            cm.write(&mut written);
            assert_eq!(written, bytes);
            ok(json!({"set":cm.parameters.id(),"root":hex(&cm.root),"samples":fields(&cm.samples)}))
        } else {
            let err = WhirBits::preparse_planned_backend(
                bytes,
                &[],
                g,
                TraceOpening::Public,
                Configuration::RV64I,
            )
            .err()
            .unwrap();
            assert_eq!(err, ProofDecodeError::Scheme);
            json!({"error":format!("{err:?}")})
        };
        cases.push(case(
            "commitment",
            id,
            json!({"log_rows":log_rows,"bytes":hex(bytes)}),
            rust,
        ));
    };
    let full = [root.as_slice(), &samples].concat();
    check("bare_ff", 1, &root, true);
    check("bare_ff01", 1, &[&[255, 1][..], &root[2..]].concat(), true);
    check("sampled_ff", 12, &full, true);
    // Changing a bare length makes the reader interpret the root's ff02 as a set prefix.
    let exact = [&[255, 5][..], &root].concat();
    let sampled = [exact.as_slice(), &samples].concat();
    for (bytes, log_rows) in [(&exact, 11), (&sampled, 12)] {
        let cm = WhirCommitment::read(bytes, BitsGeometry { log_rows }).unwrap();
        assert_eq!(cm.parameters.id(), 5);
    }
    check("missing_samples", 12, &exact, false);
    check("unexpected_samples", 11, &sampled, false);
    check("truncated_sample", 12, &sampled[..sampled.len() - 1], false);
    check("truncated_root", 1, &exact[..exact.len() - 1], false);
    check("trailing", 1, &[exact.as_slice(), &[0]].concat(), false);
    check("empty", 1, &[], false);
    check("marker_only", 1, &[255], false);
    check("bad_marker", 1, &[&[254, 2][..], &root].concat(), false);
    for set in [0, 1, 2, 3, 4, 5, 6, 255] {
        check(
            &format!("explicit_{set}"),
            1,
            &[&[255, set][..], &root].concat(),
            (2..=6).contains(&set),
        );
    }
    check(
        "prefixed_samples",
        10,
        &[&[255, 2][..], &full].concat(),
        true,
    );
    check(
        "short_prefixed",
        10,
        &[&[255, 2][..], &root].concat(),
        false,
    );
}

fn opening(schedule: &Schedule, parameters: ParameterSet) -> WhirOpeningProof {
    let mut counter = 0u128;
    let mut field = || {
        counter += 1;
        F128::from_raw(counter.rotate_left(71) ^ counter)
    };
    let levels = schedule
        .levels()
        .iter()
        .enumerate()
        .map(|(i, l)| {
            let rounds = (0..l.k)
                .map(|_| match l.kind.fold_form() {
                    FoldForm::Scalar => RoundRecord::Scalar([field(), field()]),
                    FoldForm::Affine => RoundRecord::Affine([field(), field(), field(), field()]),
                })
                .collect();
            let overflow = (0..l.overflow_len()).map(|_| field()).collect();
            let message = if i + 1 == schedule.levels().len() {
                WhirLevelMessage::Final {
                    values: (0..1 << schedule.res()).map(|_| field()).collect(),
                    overflow,
                }
            } else {
                WhirLevelMessage::Intermediate {
                    root: [0xa5; 32],
                    values: (0..schedule.samples_after(i)).map(|_| field()).collect(),
                    overflow,
                }
            };
            let (count, siblings) = match l.queries {
                Queries::All => (1 << l.d, 0),
                Queries::Count(_) => (1, 1),
            };
            let width = l.leaf_bytes / 8;
            WhirLevelProof {
                rounds,
                round_nonces: l.fold_grind_bits.iter().map(|b| b.map(|_| 0)).collect(),
                batch_nonce: i
                    .checked_sub(1)
                    .and_then(|j| schedule.levels()[j].next_batch_grind_bits)
                    .map(|_| 0),
                message,
                nonce: l.grind_bits.map(|_| 0),
                leaves: Leaves::new(
                    (0..count * width)
                        .map(|j| 0xdead_beef_0000_0000 + j as u64)
                        .collect(),
                    width,
                )
                .unwrap(),
                digests: vec![[0x0123456789abcdef; 4]; siblings],
            }
        })
        .collect();
    WhirOpeningProof {
        parameters,
        levels,
        bridge_nonce: schedule.parameters().bridge_grind_bits.map(|_| 0),
        closing_rounds: (0..schedule.res()).map(|_| [field(), field()]).collect(),
        closing_nonces: schedule
            .parameters()
            .closing_grind_bits
            .iter()
            .map(|b| b.map(|_| 0))
            .collect(),
    }
}

fn typed(cases: &mut Vec<Value>, g: BitsGeometry, s: &Schedule, p: &WhirOpeningProof, base: &str) {
    let mut reject = |id: &str, mutant: WhirOpeningProof| {
        let result = mutant.write_for_schedule(&mut vec![], s);
        assert!(result.is_err(), "{id}");
        cases.push(case(
            "typed",
            id,
            json!({"base":base,"mutation":id}),
            outcome(result),
        ));
    };
    let mut bad = p.clone();
    if s.levels().len() > 1 {
        bad.levels[1].batch_nonce = None;
        reject("batch", bad.clone());
        bad.levels[1].round_nonces[0] = None;
        reject("fold_and_batch", bad);
        let mut bad = p.clone();
        bad.levels[0].nonce = None;
        reject("positions", bad);
        let mut bad = p.clone();
        let WhirLevelMessage::Intermediate { overflow, .. } = &mut bad.levels[0].message else {
            unreachable!()
        };
        overflow.pop();
        reject("overflow", bad);
        return;
    }
    bad.levels[0].rounds[0] = RoundRecord::Affine([F128::zero(); 4]);
    reject("form", bad);
    let mut bad = p.clone();
    bad.levels[0].leaves = Leaves::new(vec![0; 2 * p.levels[0].leaves.len()], 2).unwrap();
    reject("width", bad);
    let mut bad = p.clone();
    let WhirLevelMessage::Final { values, .. } = &mut bad.levels[0].message else {
        unreachable!()
    };
    values.pop();
    reject("final_values", bad);
    let mut bad = p.clone();
    bad.bridge_nonce = None;
    reject("bridge", bad);
    let mut bad = p.clone();
    bad.closing_nonces[0] = None;
    reject("closing", bad);

    // Keep the geometry fixed and retain two samples for an exact opening.
    let mut tape = fixed_transcript(0);
    let cm = WhirCommitment {
        parameters: p.parameters,
        root: [0; 32],
        samples: vec![F128::zero(); 2],
    };
    let state = WhirBits::verify_commit_with_schedule(
        g,
        s.clone().with_johnson_level(0).unwrap(),
        &cm,
        &mut tape,
    )
    .unwrap();
    let req = BitsOpening {
        geometry: g,
        column_point: &[F128::zero(); 8],
        row_point: &[F128::zero(); 2],
        columns: &[F128::zero(); 256],
    };
    let result = WhirBits::verify_opening_with_schedule(s.clone(), state, &req, p, &mut tape);
    assert!(result.is_err());
    cases.push(case(
        "typed",
        "retained_samples",
        json!({"base":base,"retained_samples":2}),
        outcome(result),
    ));
}

pub(super) fn read(
    bytes: &[u8],
    g: BitsGeometry,
    cm: &WhirCommitment,
) -> Result<WhirOpeningProof, ProofDecodeError> {
    let scan =
        WhirBits::check_borrowed_opening(bytes, g, TraceOpening::Public, Configuration::RV64I, cm)
            .unwrap();
    let decoded = WhirOpeningProof::read_with_parameters(bytes, g, cm.parameters);
    assert_eq!(scan.is_ok(), decoded.is_some());
    scan?;
    let proof = decoded.unwrap();
    let mut written = vec![];
    proof.write(&mut written);
    assert_eq!(written, bytes);
    Ok(proof)
}

fn openings(cases: &mut Vec<Value>, log_rows: usize, base: &str) {
    let g = BitsGeometry { log_rows };
    let parameters = ParameterSet::trace(TRACE_SET).unwrap();
    let s = TraceContext::new(g, parameters).unwrap().into_schedule();
    let cm = WhirCommitment {
        parameters,
        root: [0; 32],
        samples: vec![F128::zero(); s.commit_samples()],
    };
    let p = opening(&s, parameters);
    let mut bytes = vec![];
    p.write_for_schedule(&mut bytes, &s).unwrap();
    assert_eq!(read(&bytes, g, &cm).unwrap(), p);
    cases.push(case(
        "opening",
        base,
        json!({"log_rows":log_rows,"set":parameters.id(),"bytes":hex(&bytes)}),
        ok(()),
    ));
    typed(cases, g, &s, &p, base);
    let mut edit =
        |id: &str, at: usize, remove: usize, insert: &[u8], zeros: usize, valid: bool| {
            let (input, changed) = splice(base, &bytes, at, remove, insert, zeros);
            let result = read(&changed, g, &cm);
            assert_eq!(result.is_ok(), valid, "{base} {id}");
            let rust = match result {
                Ok(_) => ok(()),
                Err(err) => {
                    assert_eq!(err, ProofDecodeError::Scheme);
                    json!({"error":format!("{err:?}")})
                }
            };
            cases.push(case("opening", format!("{base}_{id}"), input, rust));
            changed
        };
    edit("trailing", bytes.len(), 0, &[1], 0, false);
    edit("prefix", 0, 0, &[255, 1], 0, false);
    edit("overlong_nonce", 0, 8, &[0; 9], 0, false);
    edit("overflow_nonce", 0, 8, &u64::MAX.to_le_bytes(), 0, false);
    let mut at = 0;
    let mut nonces = vec![];
    let mut cuts = vec![];
    let mut site = |at: &mut usize, id: String, bits: Option<GrindBits>| {
        if let Some(bits) = bits {
            nonces.push((id, *at, bits));
            assert_eq!(native_nonce::read(&bytes, at, bits), Some(0));
        }
    };
    site(&mut at, "bridge".into(), s.parameters().bridge_grind_bits);
    for (i, (level, proof)) in s.levels().iter().zip(&p.levels).enumerate() {
        if i > 0 {
            site(
                &mut at,
                format!("batch_{i}"),
                s.levels()[i - 1].next_batch_grind_bits,
            );
        }
        for (j, &bits) in level.fold_grind_bits.iter().enumerate() {
            at += 16 * level.kind.fold_form().slots();
            if j == 0 {
                cuts.push((format!("round_{i}"), at - 1));
            }
            site(&mut at, format!("fold_{i}_{j}"), bits);
        }
        if i + 1 < s.levels().len() {
            at += 32;
            cuts.push((format!("root_{i}"), at - 1));
            at += 16 * (level.overflow_len() + s.samples_after(i));
        } else {
            at += 16 * ((1 << s.res()) + level.overflow_len());
        }
        if level.overflow_len() > 0 {
            let after = 16 * s.samples_after(i);
            cuts.push((format!("overflow_{i}"), at - after - 1));
            if after == 0 {
                cuts.push(("final_values".into(), at - 16 * level.overflow_len() - 1));
            }
        }
        if s.samples_after(i) > 0 || level.overflow_len() == 0 {
            cuts.push((format!("message_{i}"), at - 1));
        }
        site(&mut at, format!("positions_{i}"), level.grind_bits);
        let n = proof.leaves.len();
        assert_eq!(bytes[at..at + 4], (n as u32).to_le_bytes());
        let max = match level.queries {
            Queries::All => n,
            Queries::Count(q) => (q as usize).min(1 << level.d),
        };
        let size = n * level.leaf_bytes;
        let m = proof.digests.len();
        let block_len = 4 + size + 4 + 32 * m;
        for (label, count) in [("low", n - 1), ("high", max + 1)] {
            let id = format!("leaves_{i}_{label}");
            let changed = if count == 0 {
                edit(&id, at, block_len, &[0; 8], 0, false)
            } else {
                edit(
                    &id,
                    at,
                    4 + size,
                    &(count as u32).to_le_bytes(),
                    count * level.leaf_bytes,
                    false,
                )
            };
            let pos = at + 4 + count * level.leaf_bytes;
            let digests = u32::from_le_bytes(changed[pos..pos + 4].try_into().unwrap()) as usize;
            match level.queries {
                Queries::All => assert_eq!(digests, 0),
                Queries::Count(_) => assert!(digests <= count * level.d),
            }
            assert_eq!(&changed[pos + 4 + 32 * digests..], &bytes[at + block_len..]);
        }
        cuts.push((format!("leaf_count_{i}"), at + 3));
        at += 4 + size;
        cuts.push((format!("leaves_{i}"), at - 1));
        assert_eq!(bytes[at..at + 4], (m as u32).to_le_bytes());
        let excess = if level.queries == Queries::All {
            1
        } else {
            n * level.d + 1
        };
        edit(
            &format!("digests_{i}_high"),
            at,
            4 + 32 * m,
            &(excess as u32).to_le_bytes(),
            32 * excess,
            false,
        );
        cuts.push((format!("digest_count_{i}"), at + 3));
        at += 4 + 32 * m;
        if m > 0 {
            cuts.push((format!("digests_{i}"), at - 1));
        }
    }
    for (j, &bits) in s.parameters().closing_grind_bits.iter().enumerate() {
        at += 32;
        if j == 0 {
            cuts.push(("closing".into(), at - 1));
        }
        site(&mut at, format!("closing_{j}"), bits);
    }
    assert_eq!(at, bytes.len());
    let last_nonce = nonces.last().unwrap().1;
    assert_eq!(last_nonce + 8, bytes.len());
    edit("truncated_nonce", last_nonce + 7, 1, &[], 0, false);
    for (id, end) in cuts {
        edit(
            &format!("truncated_{id}"),
            end,
            bytes.len() - end,
            &[],
            0,
            false,
        );
    }
    for (id, at, bits) in nonces {
        let max = (bits.nonce_bound() - 1) as u32;
        let mut encoded = vec![];
        native_nonce::write(&mut encoded, bits, max).unwrap();
        edit(&format!("{id}_max"), at, 8, &encoded, 0, true);
        edit(&format!("{id}_short"), at, 8, &[0; 7], 0, false);
        let excessive = bits.nonce_bound().to_le_bytes();
        edit(&format!("{id}_excessive"), at, 8, &excessive, 0, false);
    }
}

pub(super) fn vectors() -> Vec<Value> {
    let mut cases = vec![];
    commitments(&mut cases);
    openings(&mut cases, 2, "exact");
    openings(&mut cases, 15, "sampled");
    cases
}
