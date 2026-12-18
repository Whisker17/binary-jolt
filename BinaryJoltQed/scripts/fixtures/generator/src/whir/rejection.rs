//! Registered public proofs and their first failing verifier prefixes.
mod compact;
mod counted;
mod coverage;
mod prediction;
#[path = "../../../../../../crates/binary-jolt-prover/tests/support/replay_json.rs"]
mod replay_json;
mod sites;
pub(crate) use coverage::coverage;

use super::{case, hex, ok, splice, Fixture};
use crate::runs::{request, verified_reads};
use binary_jolt_arith::Configuration;
use binary_jolt_prover::{
    backend::BinaryJoltBackend,
    plane::BinaryJoltWitness,
    prover::{
        mutant::{prove_mutant_recorded, rejection_name, Change},
        prove_with_transcript, ProverPreprocessing,
    },
    test_programs::{program_fixture_in, Program},
};
use binary_jolt_transcript::prepare_public_grind;
use binary_jolt_verifier::{
    admission::{descriptor::rows, Admission, DescriptorPolicy},
    commitment::BitsGeometry,
    error::BinaryJoltVerifierError as Error,
    grinding::FrontEndSite,
    hash_suite::HashSuite,
    program::ProgramMode,
    proof::{inspect, inspect_checked, stream::ReadSection},
    statement::Statement,
    test_utils::{
        dump::{decoded_work, verify_dump, Dump, Key, Site, Value as Item},
        rejection::BATCHES,
    },
    transcript::RecordedTranscript,
    verifier::verify,
    whir::{
        params::{OpeningSite, ParameterSet, Schedule, TraceContext},
        WhirBits,
    },
};
use jolt_transcript::TranscriptEvent;
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

#[derive(Default)]
struct Corpus {
    proofs: Vec<Value>,
    reasons: Vec<Value>,
    sites: Vec<Value>,
    counts: BTreeMap<String, usize>,
}

struct Run {
    id: String,
    pp: ProverPreprocessing<WhirBits>,
    statement: Statement,
    witness: BinaryJoltWitness,
    bytes: Vec<u8>,
    tape: RecordedTranscript,
    dump: Dump,
    schedule: Schedule,
    opening: usize,
}

pub(super) fn vectors() -> [(&'static str, Vec<Value>); 3] {
    let mut corpus = Corpus::default();
    for (suite, logs) in [
        (HashSuite::Sha3_256, &[11, 12, 15][..]),
        (HashSuite::Keccak256, &[11, 12][..]),
    ] {
        for &log in logs {
            let start = corpus.proofs.len();
            let run = Run::honest(&mut corpus, suite, log);
            run.messages(&mut corpus);
            run.nonces(&mut corpus);
            run.counted(&mut corpus);
            compact::pack(&mut corpus.proofs[start..], &run);
        }
    }
    [
        ("rejections", corpus.proofs),
        ("reasons", corpus.reasons),
        ("sites", corpus.sites),
    ]
}

fn key(stage: &'static str, name: &'static str, index: usize) -> Key {
    Key { stage, name, index }
}

fn wire_bytes((k, value): &(Key, Item)) -> &[u8] {
    match value {
        Item::Absorb { bytes, tag: None } => bytes,
        Item::Bytes(bytes) if matches!(k.name, "whir.leaves" | "whir.siblings") => bytes,
        _ => &[],
    }
}

fn check_events(dump: &Dump, tape: &RecordedTranscript, complete: bool) {
    let mut events = tape.events().iter();
    let mut grinds = tape.grinds().iter();
    for (i, (key, value)) in dump.iter().enumerate() {
        let event = match value {
            Item::Absorb { bytes, .. } => TranscriptEvent::Absorb(bytes.clone()),
            Item::Challenges(draw) => TranscriptEvent::Challenges(draw.clone()),
            Item::Squeeze(bytes) => TranscriptEvent::Squeeze(bytes.len()),
            Item::Work { bits, nonce } => {
                let grind = grinds.next().unwrap();
                assert_eq!(
                    (grind.bits, grind.nonce, grind.event),
                    (*bits, *nonce, tape.events().len() - events.len())
                );
                if let Some(word) = nonce {
                    let expected = prepare_public_grind(&tape.inner_at(grind.event))
                        .unwrap()
                        .check_word(*word);
                    assert!(expected.trailing_zeros() >= *bits);
                    assert_eq!(
                        dump[i + 2].1,
                        Item::Squeeze(expected.to_le_bytes().to_vec())
                    );
                }
                continue;
            }
            _ => continue,
        };
        assert_eq!(events.next(), Some(&event), "{key:?}");
    }
    if complete {
        assert_eq!((events.len(), grinds.len()), (0, 0));
    }
}

impl Run {
    fn honest(corpus: &mut Corpus, suite: HashSuite, log: u8) -> Self {
        let id = format!("{}_{log}_{}", if log == 15 { "B" } else { "A" }, suite.id());
        let program = Program::Separating;
        let (statement, source, witness) = program_fixture_in(program, log, ProgramMode::Public);
        let row = rows::fixture_for(Configuration::RV64I, 1, suite).unwrap();
        let admission = Admission::admit(DescriptorPolicy::release(), &row.encode()).unwrap();
        let pp = ProverPreprocessing::<WhirBits>::admitted(
            Arc::clone(source.shared_bytecode().bytecode()),
            source.image(),
            source.config(),
            (),
            &admission,
            source.program().metadata().entry_pc,
        )
        .unwrap();
        let (bytes, tape) = prove_with_transcript::<WhirBits, RecordedTranscript>(
            &pp,
            &statement,
            &witness,
            &BinaryJoltBackend::optimized(),
        )
        .unwrap();
        let reads = verified_reads(pp.verifier(), &statement, &bytes);
        let opening = reads.section_start(ReadSection::MainOpening).unwrap();
        let checked = inspect_checked(&bytes, pp.verifier(), &statement).unwrap();
        let (result, dump) = verify_dump(request(pp.verifier(), &statement, &bytes));
        result.unwrap();
        replay_json::check_keys(&dump, &checked);
        check_events(&dump, &tape, true);
        let set = u8::try_from(row.fields().parameter_set).unwrap();
        let schedule = TraceContext::new(
            BitsGeometry {
                log_rows: checked.log_T(),
            },
            ParameterSet::trace(set).unwrap(),
        )
        .unwrap()
        .into_schedule();
        assert_eq!(schedule.levels().len(), if log == 15 { 2 } else { 1 });
        let body = inspect(&bytes, pp.verifier(), &statement)
            .unwrap()
            .body_offset();
        assert!(dump.iter().flat_map(wire_bytes).eq(&bytes[body..]));
        let input = json!({
            "program": program.name(), "suite": suite.id(), "set": set, "log_rows": log,
            "descriptor": hex(&row.encode()), "registration": hex(&row.digest().0),
            "header": hex(&bytes[..body]), "opening": opening,
            "inputs": replay_json::inputs(&pp,&checked,&witness)
        });
        corpus
            .proofs
            .push(case("honest", &id, input, ok(replay_json::entries(&dump))));
        Self {
            id,
            pp,
            statement,
            witness,
            bytes,
            tape,
            dump,
            schedule,
            opening,
        }
    }

    fn entry(&self, k: Key) -> &Item {
        &self.dump.iter().find(|(s, _)| *s == k).unwrap().1
    }

    fn messages(&self, corpus: &mut Corpus) {
        let mut change = |kind: &str, k: Key, byte, target: Value, expected: Value| {
            let edit = Change {
                key: k,
                byte,
                xor: 1,
            };
            let input = json!({"stage":k.stage,"name":k.name,"index":k.index,"byte":byte,"xor":1,"target":target});
            let result = prove_mutant_recorded(
                &self.pp,
                &self.statement,
                &self.witness,
                &self.pp.registered_parameters().unwrap(),
                &self.dump,
                edit,
            );
            match result {
                Ok((proof, tape)) => {
                    let mut expected = expected;
                    if matches!(kind, "last_overflow" | "final_value") {
                        expected["position"] = json!(self.first_difference(&tape, &proof, kind));
                    }
                    self.stream(corpus, kind, input, expected, &proof, Some(&tape))
                }
                Err(error) => corpus.record(
                    self,
                    kind,
                    input,
                    expected,
                    json!({"error":"ProverStopped","detail":error.to_string()}),
                    None,
                    &vec![],
                ),
            }
        };
        for stage in BATCHES {
            let error = if stage == "router.slots" {
                "StageClaimOutputMismatch"
            } else {
                "TerminalMismatch"
            };
            change(
                "native_round",
                key(stage, "round", 0),
                0,
                json!({"batch":stage,"round":0}),
                json!({"name":format!("{stage}.terminal"),"error":error}),
            );
        }
        change(
            "column",
            key("reduce.cycles", "claimed", 0),
            0,
            json!({"column":0}),
            json!({"name":"reduce.cycles.terminal","error":"TerminalMismatch"}),
        );
        let closing = json!({"error":"ClosingIdentityMismatch"});
        let mut fold = 0;
        let levels = self.schedule.levels();
        for (level, l) in levels.iter().enumerate() {
            let target = json!({"level":level});
            let (stage, root) = if level == 0 {
                ("commit", "commitment")
            } else {
                ("open", "whir.root")
            };
            change(
                "root",
                key(stage, root, level.saturating_sub(1)),
                0,
                target.clone(),
                authentication(level),
            );
            let samples = if level == 0 {
                self.schedule.commit_samples()
            } else {
                self.schedule.samples_after(level - 1)
            };
            for i in 0..samples {
                change(
                    if level == 0 {
                        "commit_answer"
                    } else {
                        "sample"
                    },
                    key(stage, "whir.ood", level.saturating_sub(1)),
                    16 * i,
                    json!({"level":level,"sample":i}),
                    closing.clone(),
                );
            }
            for round in 0..l.k {
                change(
                    "fold",
                    key("open", "whir.round", fold),
                    0,
                    json!({"level":level,"round":round}),
                    closing.clone(),
                );
                fold += 1;
            }
            let last = level + 1 == levels.len();
            let code = json!({"error":"FinalCodeMismatch","level":level});
            if l.overflow_len() > 0 {
                change(
                    if last {
                        "last_overflow"
                    } else {
                        "earlier_overflow"
                    },
                    key("open", "whir.overflow", level),
                    0,
                    target.clone(),
                    if last { code.clone() } else { closing.clone() },
                );
            }
            if last {
                change("final_value", key("open", "whir.final", 0), 0, target, code);
            }
        }
        for round in 0..self.schedule.res() {
            change(
                "closing",
                key("open", "whir.closing.round", round),
                0,
                json!({"level":levels.len(),"round":round}),
                closing.clone(),
            );
        }
        self.hints(corpus);
    }

    fn hints(&self, corpus: &mut Corpus) {
        let mut at = self.opening;
        for (k, v) in self.dump.iter().filter(|(k, _)| k.stage == "open") {
            match v {
                Item::Absorb { bytes, .. } => at += bytes.len(),
                Item::Bytes(bytes) if matches!(k.name, "whir.leaves" | "whir.siblings") => {
                    assert_eq!(&self.bytes[at..at + bytes.len()], bytes);
                    let level = k.index;
                    let (label, width) = if k.name == "whir.leaves" {
                        ("leaf", self.schedule.levels()[level].leaf_bytes)
                    } else {
                        ("sibling", 32)
                    };
                    if bytes.is_empty() {
                        continue;
                    }
                    let mut changed = (Change {
                        key: *k,
                        byte: 0,
                        xor: 1,
                    })
                    .patch(&self.pp, &self.statement, &self.bytes, &self.dump)
                    .unwrap();
                    self.stream(
                        corpus,
                        label,
                        json!({"level":level,"at":at}),
                        authentication(level),
                        &changed,
                        None,
                    );
                    for op in ["remove", "insert", "shift"] {
                        changed.clone_from(&self.bytes);
                        match op {
                            "remove" => {
                                changed.drain(at..at + width);
                            }
                            "insert" => {
                                changed.splice(at..at, vec![0; width]);
                            }
                            _ => changed[at..at + bytes.len()].rotate_left(width),
                        }
                        assert_ne!(changed, self.bytes);
                        let prediction =
                            self.hint_prediction(level, at, label == "sibling", &changed);
                        self.stream(
                            corpus,
                            &format!("{label}_{op}"),
                            json!({"level":level,"part":label,"at":at,"width":width}),
                            prediction,
                            &changed,
                            None,
                        );
                    }
                    at += bytes.len();
                }
                _ => {}
            }
        }
        assert_eq!(at, self.bytes.len());
    }

    fn stream(
        &self,
        corpus: &mut Corpus,
        kind: &str,
        mut input: Value,
        expected: Value,
        proof: &[u8],
        tape: Option<&RecordedTranscript>,
    ) {
        let req = || request(self.pp.verifier(), &self.statement, proof);
        let result = verify(req());
        let (recorded, dump) = verify_dump(req());
        assert_eq!(format!("{recorded:?}"), format!("{result:?}"));
        if let Some(tape) = tape {
            check_events(&dump, tape, dump.len() == self.dump.len());
        }
        let (mut observed, check) = sites::observe(result.err(), &dump, &input, self);
        if observed["error"] == "FinalCodeMismatch" {
            sites::record_code(&dump, self, &mut observed);
        }
        input["wire"] = delta(&self.id, &self.bytes, proof);
        corpus.record(self, kind, input, expected, observed, check, &dump);
    }
}

fn authentication(level: usize) -> Value {
    json!({"error":"MerkleAuthentication","level":level})
}

fn delta(base: &str, honest: &[u8], changed: &[u8]) -> Value {
    let at = honest
        .iter()
        .zip(changed)
        .take_while(|(a, b)| a == b)
        .count();
    let tail = honest[at..]
        .iter()
        .rev()
        .zip(changed[at..].iter().rev())
        .take_while(|(a, b)| a == b)
        .count();
    let data = &changed[at..changed.len() - tail];
    let zeros = data.iter().rev().take_while(|&&b| b == 0).count();
    let (patch, reconstructed) = splice(
        base,
        honest,
        at,
        honest.len() - at - tail,
        &data[..data.len() - zeros],
        zeros,
    );
    assert_eq!(reconstructed, changed);
    patch
}

impl Corpus {
    #[expect(
        clippy::too_many_arguments,
        reason = "paired observations and their replay witness"
    )]
    fn record(
        &mut self,
        run: &Run,
        kind: &str,
        mut input: Value,
        expected: Value,
        observed: Value,
        check: Option<Value>,
        dump: &Dump,
    ) {
        let prefix = format!("{}_{kind}", run.id);
        let index = self.counts.entry(prefix.clone()).or_default();
        let id = format!("{prefix}_{index}");
        *index += 1;
        let matched = expected
            .as_object()
            .unwrap()
            .iter()
            .all(|(k, v)| observed[k] == *v);
        let covered = matched && check.is_some();
        if covered {
            sites::check_prefix(run, dump, &input, &observed);
        }
        if !covered {
            eprintln!("uncovered {id}: {expected} -> {observed}");
        }
        input["base"] = json!(run.id);
        let changes: Dump = dump
            .iter()
            .enumerate()
            .filter_map(|(i, (key, value))| {
                let (want, old) = &run.dump[i];
                assert_eq!(key, want, "{id} entry {i}");
                assert_eq!(std::mem::discriminant(value), std::mem::discriminant(old));
                (value != old).then(|| (*key, value.clone()))
            })
            .collect();
        self.proofs.push(case(
            kind,
            &id,
            input,
            ok(json!({"length":dump.len(),"replace":replay_json::entries(&changes)})),
        ));
        self.reasons.push(case(
            kind,
            &id,
            json!({"expected":expected}),
            json!({"observed":observed,"matched":matched}),
        ));
        self.sites.push(case(
            kind,
            &id,
            json!({"base":run.id}),
            json!({"check":check,"covered":covered}),
        ));
    }
}
