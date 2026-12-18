use super::*;
use crate::whir::wire_vectors;
use binary_jolt_verifier::{
    commitment::{BitsCommitmentScheme, BitsOpening},
    test_utils::{dump::opening_dump, rejection::decode_name},
    transcript::preamble,
    whir::{
        params::{Queries, TraceOpening},
        wire::{WhirCommitment, WhirOpeningProof},
    },
};
use jolt_field::F128;
use jolt_transcript::{Encoding, FieldTranscript, Transcript};

struct Encoded<'a>(&'a [u8]);
impl Encoding for Encoded<'_> {
    fn encode(&self) -> impl AsRef<[u8]> {
        self.0
    }
}

fn replay(prefix: &[(Key, Item)], tape: &mut RecordedTranscript) {
    let mut skip = 0;
    for (k, v) in prefix {
        if skip > 0 {
            skip -= 1;
            continue;
        }
        match v {
            Item::Work { bits, nonce } => {
                tape.check_public_grind(*bits, *nonce)
                    .unwrap_or_else(|_| panic!("at {k:?}"));
                if nonce.is_some() {
                    skip = 2
                }
            }
            Item::Absorb { bytes, .. } => tape.append(&Encoded(bytes)),
            Item::Challenges(xs) => assert_eq!(tape.challenge_vector(xs.len()).unwrap(), *xs),
            Item::Squeeze(_) => unreachable!(),
            _ => {}
        }
    }
}

impl Run {
    pub(super) fn counted(&self, corpus: &mut Corpus) {
        let pp = self.pp.verifier();
        let header = inspect(&self.bytes, pp, &self.statement).unwrap();
        let checked = inspect_checked(&self.bytes, pp, &self.statement).unwrap();
        let geometry = BitsGeometry {
            log_rows: checked.log_T(),
        };
        let parameters = ParameterSet::trace(header.parameter_set()).unwrap();
        let cm = WhirCommitment::read_stream(
            &mut header.stream(),
            parameters,
            self.schedule.commit_samples(),
        )
        .unwrap();
        let fields = |name| match self.entry(key("open", name, 0)) {
            Item::Fields(v) => v.as_slice(),
            _ => unreachable!(),
        };
        let columns: Vec<_> = self
            .dump
            .iter()
            .filter_map(|(k, v)| match v {
                Item::Absorb { bytes, .. } if k.stage == "reduce.cycles" && k.name == "claimed" => {
                    Some(F128::from_raw(u128::from_le_bytes(
                        bytes.as_slice().try_into().unwrap(),
                    )))
                }
                _ => None,
            })
            .collect();
        let req = BitsOpening {
            geometry,
            column_point: fields("trace.column"),
            row_point: fields("trace.row"),
            columns: &columns,
        };
        let start = self
            .dump
            .iter()
            .position(|(k, _)| *k == key("open", "trace.column", 0))
            .unwrap()
            + 1;
        let (prefix, opening) = self.dump.split_at(start);
        let mut tape = preamble::<WhirBits, RecordedTranscript>(&checked, parameters.id()).unwrap();
        replay(prefix, &mut tape);
        assert_eq!(tape.events(), &self.tape.events()[..tape.events().len()]);
        let mut base = vec![];
        let mut raw = vec![];
        let mut counts = vec![];
        let mut nonces = vec![];
        let mut grinds = self
            .schedule
            .grind_sites(true, None)
            .filter(|s| matches!(s, OpeningSite::Grind { bits: Some(_), .. }));
        for (k, v) in opening {
            let bytes = match v {
                Item::Bytes(bytes) if matches!(k.name, "whir.leaves" | "whir.siblings") => {
                    let level = k.index;
                    let l = &self.schedule.levels()[level];
                    let (part, width) = if k.name == "whir.leaves" {
                        ("Leaves", l.leaf_bytes)
                    } else {
                        ("Digests", 32)
                    };
                    let count = bytes.len() / width;
                    assert_eq!(count * width, bytes.len());
                    counts.push((base.len(), level, part, width, count));
                    base.extend_from_slice(&u32::try_from(count).unwrap().to_le_bytes());
                    bytes
                }
                Item::Absorb { bytes, .. } => {
                    if k.name == "nonce" {
                        nonces.push((base.len(), grinds.next().unwrap()));
                    }
                    bytes
                }
                _ => continue,
            };
            raw.extend_from_slice(bytes);
            base.extend_from_slice(bytes);
        }
        assert!(grinds.next().is_none());
        assert_eq!(raw, self.bytes[self.opening..]);
        let read = |bytes: &[u8]| wire_vectors::read(bytes, geometry, &cm);
        let honest = read(&base).unwrap();
        let state = || {
            WhirBits::verify_commit(
                &(),
                pp.hash_suite(),
                geometry,
                TraceOpening::Public,
                &cm,
                &mut self.tape.inner_at(0),
            )
            .unwrap()
        };
        let verify = |bytes: &[u8], decoded: &WhirOpeningProof| {
            let mut recorded =
                preamble::<WhirBits, RecordedTranscript>(&checked, parameters.id()).unwrap();
            replay(prefix, &mut recorded);
            let plain = WhirBits::verify_opening_bytes(
                state(),
                &req,
                bytes,
                &mut tape.inner_at(tape.events().len()),
            );
            let (verdict, dump) = opening_dump(prefix, &mut recorded, |tr| {
                WhirBits::verify_opening(&(), state(), &req, decoded, tr)
            });
            assert_eq!(verdict, plain);
            (verdict, dump)
        };
        let (result, dump) = verify(&base, &honest);
        result.unwrap();
        assert_eq!(dump.len(), self.dump.len());
        for (x, y) in dump.iter().zip(&self.dump) {
            assert_eq!(x, y);
        }
        let id = format!("{}_counted", self.id);
        corpus.proofs.push(case(
            "standalone",
            &id,
            json!({"base":self.id,"leaf_bytes":self.schedule.levels().iter().map(|l| l.leaf_bytes).collect::<Vec<_>>()}),
            ok(()),
        ));
        let mut emit = |kind: &str,
                        mut input: Value,
                        changed: Vec<u8>,
                        expected: Value,
                        branch: &str| {
            input["wire"] = delta(&id, &base, &changed);
            let (observed, check, dump) = match read(&changed) {
                Err(e) => {
                    let mut check = input.clone();
                    check.as_object_mut().unwrap().remove("wire");
                    check["symbol"] = json!(if input["phase"] == "Bridge" {
                        "whir/wire.rs::WhirOpeningSpan::read_prefix"
                    } else {
                        "whir/wire.rs::WhirOpeningProof::scan_body"
                    });
                    check["branch"] = json!(branch);
                    (
                        json!({"name":decode_name(&e),"error":format!("{e:?}"),"stage":"decode"}),
                        Some(check),
                        vec![],
                    )
                }
                Ok(decoded) => {
                    let (verdict, dump) = verify(&changed, &decoded);
                    let (observed, check) = sites::observe(
                        verdict.err().map(|e| Error::Opening(Box::new(e))),
                        &dump,
                        &input,
                        self,
                    );
                    (observed, check, dump)
                }
            };
            corpus.record(self, kind, input, expected, observed, check, &dump);
        };
        for (at, level, part, width, count) in counts {
            let l = &self.schedule.levels()[level];
            let leaves = honest.levels[level].leaves.len();
            let mut resize = |n: usize, branch: &str, valid: bool| {
                let mut changed = base.clone();
                changed[at..at + 4].copy_from_slice(&u32::try_from(n).unwrap().to_le_bytes());
                let start = at + 4 + count.min(n) * width;
                changed.splice(
                    start..at + 4 + count * width,
                    std::iter::repeat_n(0, n.saturating_sub(count) * width),
                );
                let expected = if valid {
                    json!({"error":"CountMismatch","level":level,"part":part,"expected":count,"actual":n})
                } else {
                    json!({"error":"Scheme"})
                };
                emit(
                    if valid {
                        "count_mismatch"
                    } else {
                        "count_grammar"
                    },
                    json!({"level":level,"part":part,"count":n,"at":at,"width":width}),
                    changed,
                    expected,
                    branch,
                );
            };
            match (l.queries, part) {
                (Queries::All, "Leaves") => resize(count - 1, "exact leaves != capacity", false),
                (Queries::All, _) => resize(1, "exact digests != 0", false),
                (Queries::Count(q), "Leaves") => {
                    resize(0, "sampled leaves == 0", false);
                    resize(
                        (q as usize).min(1 << l.d) + 1,
                        "sampled leaves > capacity",
                        false,
                    );
                    resize(count - 1, "derived leaves", true);
                }
                (Queries::Count(_), _) => {
                    resize(leaves * l.d + 1, "sampled digests > leaves * depth", false);
                    resize(count - 1, "missing sibling", true);
                    resize(count + 1, "extra sibling", true);
                }
            }
        }
        for (at, site) in nonces {
            let OpeningSite::Grind {
                phase,
                level,
                round,
                bits: Some(bits),
            } = site
            else {
                unreachable!()
            };
            let mut changed = base.clone();
            changed[at..at + 8].copy_from_slice(&bits.nonce_bound().to_le_bytes());
            emit(
                "malformed_nonce",
                json!({"at":at,"phase":format!("{phase:?}"),"level":level,"round":round}),
                changed,
                json!({"error":"Scheme"}),
                "nonce out of range",
            );
        }
    }
}
