use super::*;
use crate::element;
use binary_jolt_verifier::{
    grinding::GrindingError,
    whir::{code::encode_by_definition, error::WhirError},
};
use jolt_field::F128;
use jolt_verifier::error::VerifierError;

impl Run {
    pub(super) fn hint_prediction(
        &self,
        level: usize,
        at: usize,
        sibling: bool,
        proof: &[u8],
    ) -> Value {
        let bound = inspect(&self.bytes, self.pp.verifier(), &self.statement)
            .unwrap()
            .byte_bound();
        if proof.len() as u64 > bound {
            return json!({"error":"Wire","at":0,"cause":"Length"});
        }
        let size = |name| match self.entry(key("open", name, level)) {
            Item::Bytes(bytes) => bytes.len(),
            _ => unreachable!(),
        };
        let rows = size("whir.leaves");
        let digests = size("whir.siblings");
        let start = if sibling { at - rows } else { at };
        for (offset, len) in [(start, rows), (start + rows, digests)] {
            if offset + len > proof.len() {
                return json!({"error":"Wire","at":offset,"cause":"Truncated"});
            }
        }
        authentication(level)
    }

    pub(super) fn nonces(&self, corpus: &mut Corpus) {
        let reads = verified_reads(self.pp.verifier(), &self.statement, &self.bytes);
        let checked = inspect_checked(&self.bytes, self.pp.verifier(), &self.statement).unwrap();
        let work = decoded_work(
            &checked,
            &self.bytes,
            reads.nonce_offsets().map(|(at, _)| at),
        )
        .unwrap();
        let mut offsets = reads.nonce_offsets();
        let mut keys = self
            .dump
            .iter()
            .filter(|(_, v)| matches!(v, Item::Work { .. }));
        assert_eq!(work.len(), self.tape.grinds().len());
        for (work, g) in work.iter().zip(self.tape.grinds()) {
            let (k, _) = keys.next().unwrap();
            assert_eq!((work.bits, work.nonce), (g.bits, g.nonce));
            let Some(old) = g.nonce else { continue };
            let (at, bits) = offsets.next().unwrap();
            let pow = prepare_public_grind(&self.tape.inner_at(g.event)).unwrap();
            let nonce = (0..bits.nonce_bound())
                .find(|word| pow.check_word(*word).trailing_zeros() < g.bits)
                .unwrap();
            assert_ne!(old, nonce);
            let (kind, target, expected) = match work.site {
                Site::Native(FrontEndSite::Round { index, .. }) => (
                    "native_pow",
                    json!({"batch":k.stage,"round":index}),
                    json!({"name":format!("{}.sumcheck",k.stage),"round":index}),
                ),
                Site::Native(FrontEndSite::Phase(phase)) => (
                    "phase_pow",
                    json!({"batch":k.stage,"phase":format!("{phase:?}")}),
                    json!({"name":format!("{}.pow.{}",k.stage,usize::from(k.stage=="memory.read"))}),
                ),
                Site::Whir(OpeningSite::Grind {
                    phase,
                    level,
                    round,
                    ..
                }) => (
                    "whir_pow",
                    json!({"phase":format!("{phase:?}"),"level":level,"round":round}),
                    json!({"error":"PhaseProofOfWork","phase":format!("{phase:?}"),"level":level,"round":round}),
                ),
                _ => unreachable!(),
            };
            let mut proof = self.bytes.clone();
            proof[at..at + 8].copy_from_slice(&nonce.to_le_bytes());
            let input = json!({
                "target": target, "at": at, "nonce": nonce, "bits": g.bits,
                "check": hex(&pow.check_word(nonce).to_le_bytes())
            });
            self.stream(corpus, kind, input, expected, &proof, None);
        }
        assert!(keys.next().is_none() && offsets.next().is_none());
    }
}

fn site(symbol: &str, branch: &str, coords: &Value) -> Value {
    let mut check = json!({"symbol":symbol,"branch":branch});
    for field in ["batch", "part", "phase", "level", "round"] {
        if !coords[field].is_null() {
            check[field] = coords[field].clone();
        }
    }
    check
}

pub(super) fn record_code(dump: &Dump, run: &Run, observed: &mut Value) {
    let level = run.schedule.levels().len() - 1;
    let l = &run.schedule.levels()[level];
    let get = |name| {
        &dump
            .iter()
            .find(|(k, _)| k.name == name && (name == "whir.final" || k.index == level))
            .unwrap()
            .1
    };
    let (Item::Positions(positions), Item::Fields(values), Item::Absorb { bytes, .. }) =
        (get("whir.positions"), get("whir.folded"), get("whir.final"))
    else {
        unreachable!()
    };
    let message: Vec<_> = bytes
        .as_chunks::<16>()
        .0
        .iter()
        .map(|&b| F128::from_raw(u128::from_le_bytes(b)))
        .collect();
    let code = encode_by_definition(&message, l.c, l.d, 1).unwrap();
    assert_eq!(positions.len(), values.len());
    if let Some((&i, &v)) = positions
        .iter()
        .zip(values)
        .find(|&(&i, _)| observed["position"] == i)
    {
        observed["actual"] = json!(element(v));
        observed["expected"] = json!(element(code[i]));
    }
}

pub(super) fn observe(
    error: Option<Error>,
    dump: &Dump,
    input: &Value,
    run: &Run,
) -> (Value, Option<Value>) {
    let Some(error) = error else {
        return (json!({"error":"Accepted"}), None);
    };
    let name = rejection_name(&error);
    let end = dump.last().map(|(k, _)| k.name);
    let cause = match &error {
        Error::Batch { source, .. } => source.as_ref(),
        _ => &error,
    };
    let (mut reason, check) = match cause {
        Error::Opening(source) => {
            let (reason, symbol, branch) = match source.downcast_ref::<WhirError>() {
                Some(WhirError::ClosingIdentityMismatch) if end == Some("whir.closing") => {
                    let Item::Fields(sides) = &dump.last().unwrap().1 else {
                        unreachable!()
                    };
                    assert_ne!(sides[0], sides[1]);
                    (
                        json!({"error":"ClosingIdentityMismatch"}),
                        "whir/verify/body/ordered.rs::Messages::run",
                        "sigma != expected",
                    )
                }
                Some(WhirError::FinalCodeMismatch { position }) if end == Some("whir.folded") => (
                    json!({"error":"FinalCodeMismatch","level":run.schedule.levels().len()-1,"position":position}),
                    "whir/verify/body.rs::Walk::complete",
                    "folded != code",
                ),
                Some(WhirError::MerkleAuthentication { level }) if end == Some("whir.siblings") => {
                    assert_eq!(dump.last().unwrap().0.index, *level);
                    let Item::Positions(xs) = &dump
                        .iter()
                        .find(|(k, _)| *k == key("open", "whir.positions", *level))
                        .unwrap()
                        .1
                    else {
                        unreachable!()
                    };
                    assert!(
                        !xs.is_empty()
                            && xs.windows(2).all(|w| w[0] < w[1])
                            && xs.last().unwrap() < &(1 << run.schedule.levels()[*level].d)
                    );
                    (
                        authentication(*level),
                        "whir/merkle.rs::verify_multiproof_in",
                        "root mismatch",
                    )
                }
                Some(WhirError::CountMismatch {
                    level,
                    part,
                    expected,
                    actual,
                }) if end == Some("whir.siblings") => (
                    json!({"error":"CountMismatch","level":level,"part":format!("{part:?}"),"expected":expected,"actual":actual}),
                    "whir/merkle.rs::verify_multiproof_in",
                    if actual < expected {
                        "missing"
                    } else {
                        "extra"
                    },
                ),
                Some(WhirError::PhaseProofOfWork {
                    phase,
                    level,
                    round,
                }) => (
                    json!({"error":"PhaseProofOfWork","phase":format!("{phase:?}"),"level":level,"round":round}),
                    "whir/verify.rs::check_site",
                    "check_pow",
                ),
                _ => return (json!({"name":name,"detail":format!("{error:?}")}), None),
            };
            let check = site(symbol, branch, &reason);
            (reason, check)
        }
        Error::Wire { at, error } => {
            let (symbol, branch) = if *at == 0 {
                (
                    "proof/execution_header/stream.rs::check_length",
                    "over bound",
                )
            } else {
                (
                    "proof/stream.rs::Stream::span",
                    if input["at"] == *at && input["part"] == "leaf" {
                        "rows"
                    } else {
                        "siblings"
                    },
                )
            };
            (
                if *at == 0 {
                    json!({"error":"Wire","cause":format!("{error:?}"),"at":at,"stage":"header"})
                } else {
                    json!({"error":"Wire","cause":format!("{error:?}"),"at":at,"level":input["level"],"part":branch})
                },
                if *at == 0 {
                    site(symbol, branch, &Value::Null)
                } else {
                    site(
                        symbol,
                        branch,
                        &json!({"level":input["level"],"part":branch}),
                    )
                },
            )
        }
        Error::Verifier(VerifierError::StageClaimOutputMismatch { stage: 3 })
            if name == "router.slots.terminal" && end == Some("claim.expected") =>
        {
            let reason = json!({"error":"StageClaimOutputMismatch","batch":"router.slots","upstream_stage":3});
            let check = site(
                "bitz/bridge/slots/stream.rs::verify_inputs",
                "coefficient * term != value",
                &reason,
            );
            (reason, check)
        }
        Error::TerminalMismatch { batch } if end == Some("claim.expected") => {
            let reason = json!({"error":"TerminalMismatch","batch":batch});
            (
                reason.clone(),
                site(
                    "stages/hosted.rs::HostedRounds::check_terminal",
                    "expected != value",
                    &reason,
                ),
            )
        }
        Error::Verifier(VerifierError::StageClaimSumcheckFailed { .. })
        | Error::Grinding(GrindingError::PredicateFailed { .. }) => {
            if end != Some("squeeze") || input["nonce"].is_null() {
                return (json!({"name":name,"detail":format!("{error:?}")}), None);
            }
            let batch = dump.last().unwrap().0.stage;
            let (reason, symbol, branch) = if matches!(cause, Error::Verifier(_)) {
                let round = dump
                    .iter()
                    .rev()
                    .find(|(k, _)| k.stage == batch && k.name == "round")
                    .unwrap()
                    .0
                    .index;
                (
                    json!({"error":"StageClaimSumcheckFailed","batch":batch,"round":round}),
                    "sumcheck/stream.rs::Channel::reduce_window",
                    "ProofOfWorkRejected",
                )
            } else {
                (
                    json!({"error":"PredicateFailed","batch":batch,"phase":input["target"]["phase"]}),
                    "grinding/vector/stream.rs::Reading::phase",
                    "PredicateFailed",
                )
            };
            (reason.clone(), site(symbol, branch, &reason))
        }
        _ => return (json!({"name":name,"detail":format!("{error:?}")}), None),
    };
    reason["name"] = json!(name);
    if let Some((k, _)) = dump.last() {
        reason["stage"] = json!(k.stage);
    }
    (reason, Some(check))
}

pub(super) fn check_prefix(run: &Run, dump: &Dump, input: &Value, observed: &Value) {
    let next = run.dump.get(dump.len()).map(|(k, _)| k.name);
    match observed["error"].as_str().unwrap() {
        "Scheme" => assert!(dump.is_empty()),
        "Wire" if observed["at"] == 0 => assert!(dump.is_empty()),
        "Wire" => assert_eq!(next, Some("whir.positions")),
        "ClosingIdentityMismatch" => assert_eq!(next, None),
        "FinalCodeMismatch" => assert_eq!(next, Some("whir.closing.round")),
        "MerkleAuthentication" | "CountMismatch" => assert_eq!(next, Some("whir.folded")),
        "TerminalMismatch" | "StageClaimOutputMismatch" => {
            assert_eq!(next, Some("claimed"));
            let (last, expected) = dump.last().unwrap();
            let actual = &dump
                .iter()
                .find(|(k, _)| *k == key(last.stage, "claim.final", 0))
                .unwrap()
                .1;
            assert_ne!(actual, expected);
        }
        "PredicateFailed" | "StageClaimSumcheckFailed" | "PhaseProofOfWork" => {
            let [.., (
                _,
                Item::Work {
                    bits,
                    nonce: Some(word),
                },
            ), (_, Item::Absorb { bytes, .. }), (_, Item::Squeeze(out))] = dump.as_slice()
            else {
                panic!("incomplete failing grind")
            };
            assert_eq!(input["nonce"], *word);
            assert_eq!(input["bits"], *bits);
            assert_eq!(bytes, &word.to_le_bytes());
            assert_eq!(input["check"], hex(out));
            assert_eq!(&dump[..dump.len() - 3], &run.dump[..dump.len() - 3]);
        }
        _ => unreachable!(),
    }
}
