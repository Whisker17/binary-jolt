use super::{case, hex, ok, splice};
use crate::runs::request;
use binary_jolt_verifier::{
    commitment::BitsGeometry,
    error::{BinaryJoltVerifierError, ProofDecodeError},
    grinding::GrindBits,
    proof::{
        inspect,
        stream::{ProofReads, ReadSection, Stream},
    },
    statement::CheckedInputs,
    test_utils::dump::{verify_dump, Dump, Value as Observation},
    verifier::verify,
    whir::{
        fold::FoldForm,
        merkle::sibling_count,
        params::{ParameterSet, Schedule, TraceContext},
        wire::WhirCommitment,
        WhirBits,
    },
};
use serde_json::{json, Value};

struct Span {
    kind: &'static str,
    offset: usize,
    length: usize,
    details: Value,
}

impl Span {
    fn value(&self) -> Value {
        let mut value = self.details.clone();
        value["kind"] = json!(self.kind);
        value["offset"] = json!(self.offset);
        value["length"] = json!(self.length);
        value
    }
}

struct Opening<'a> {
    cursor: Stream<'a>,
    spans: Vec<Span>,
}

impl Opening<'_> {
    fn read(&mut self, kind: &'static str, details: Value, read: impl FnOnce(&mut Stream<'_>)) {
        let offset = self.cursor.position();
        read(&mut self.cursor);
        self.spans.push(Span {
            kind,
            offset,
            length: self.cursor.position() - offset,
            details,
        });
    }

    fn nonce(&mut self, kind: &'static str, level: usize, bits: Option<GrindBits>) {
        let details = json!({"level":level,"bits":bits.map(GrindBits::get)});
        self.read(kind, details, |s| {
            s.nonce(bits).unwrap();
        });
    }

    fn round(
        &mut self,
        kind: &'static str,
        level: usize,
        round: usize,
        form: FoldForm,
        bits: Option<GrindBits>,
    ) {
        let details = json!({
            "level":level, "round":round, "count":form.slots(), "bits":bits.map(GrindBits::get),
        });
        self.read(kind, details, |s| {
            s.round(form.slots(), bits).unwrap();
        });
    }

    fn vector(&mut self, kind: &'static str, level: usize, count: usize) {
        self.read(kind, json!({"level":level,"count":count}), |s| {
            s.vector(count).unwrap();
        });
    }

    fn walk(mut self, schedule: &Schedule, dump: Dump) -> Vec<Span> {
        let mut hints = dump.into_iter().filter_map(|(key, value)| {
            matches!(key.name, "whir.positions" | "whir.leaves" | "whir.siblings").then_some(value)
        });
        self.nonce("bridge", 0, schedule.parameters().bridge_grind_bits);
        let levels = schedule.levels();
        for (i, level) in levels.iter().enumerate() {
            if i > 0 {
                self.nonce("batch", i, levels[i - 1].next_batch_grind_bits);
            }
            for (j, &bits) in level.fold_grind_bits.iter().enumerate() {
                self.round("fold", i, j, level.kind.fold_form(), bits);
            }
            let last = i + 1 == levels.len();
            if last {
                self.vector("final_values", i, 1 << schedule.res());
            } else {
                self.read("root", json!({"level":i}), |s| {
                    s.digest().unwrap();
                });
            }
            self.vector("overflow", i, level.overflow_len());
            if !last {
                self.vector("samples", i, schedule.samples_after(i));
            }
            self.nonce("positions", i, level.grind_bits);
            let (
                Some(Observation::Positions(positions)),
                Some(Observation::Bytes(rows)),
                Some(Observation::Bytes(digests)),
            ) = (hints.next(), hints.next(), hints.next())
            else {
                panic!("missing verified hints at level {i}");
            };
            let count = sibling_count(level.d, &positions).unwrap();
            self.read("rows", json!({
                "level":i, "positions":positions, "width":level.leaf_bytes, "count":positions.len(),
            }), |s| {
                assert_eq!(s.rows(positions.len(), level.leaf_bytes).unwrap(), rows);
            });
            self.read("siblings", json!({"level":i,"count":count}), |s| {
                assert_eq!(s.siblings(count).unwrap(), digests);
            });
        }
        assert!(hints.next().is_none());
        for (j, &bits) in schedule.parameters().closing_grind_bits.iter().enumerate() {
            self.round("closing", levels.len(), j, FoldForm::Scalar, bits);
        }
        self.cursor.finish().unwrap();
        self.spans
    }
}

// Cross-check the replay against the verifier's captured reads. A short round
// reports the nonce offset only after the entire coefficient block is present.
fn opening_cuts(reads: &ProofReads, spans: &[Span], offset: usize) -> Vec<(String, usize, usize)> {
    let mut rounds = reads.round_offsets().filter(|&at| at >= offset);
    let mut fields = reads.field_spans().filter(|range| range.start >= offset);
    let mut nonces = reads
        .nonce_sites()
        .filter(|(section, _, _)| *section == ReadSection::MainOpening)
        .peekable();
    let mut cuts = vec![];
    for (index, span) in spans.iter().enumerate() {
        let at = span.offset;
        let end = at + span.length;
        match span.kind {
            "fold" | "closing" => assert_eq!(rounds.next(), Some(at)),
            "final_values" | "overflow" | "samples" => assert_eq!(fields.next(), Some(at..end)),
            _ => {}
        }
        let payload_end = if let Some((_, nonce, bits)) = nonces.next_if(|&(_, at, _)| at < end) {
            assert_eq!(nonce + 8, end);
            assert_eq!(span.details["bits"], bits.get());
            cuts.push((format!("{index}_{}_nonce", span.kind), end - 1, nonce));
            nonce
        } else {
            assert!(span.details["bits"].is_null());
            end
        };
        if payload_end > at {
            cuts.push((format!("{index}_{}", span.kind), payload_end - 1, at));
        }
    }
    assert!(rounds.next().is_none() && fields.next().is_none() && nonces.next().is_none());
    cuts
}

fn wire(error: BinaryJoltVerifierError, expected: ProofDecodeError, offset: usize) -> Value {
    let BinaryJoltVerifierError::Wire { at, error } = error else {
        panic!("expected a wire rejection, got {error:?}");
    };
    assert_eq!((at, &error), (offset, &expected));
    json!({"error":"Wire","at":at,"cause":format!("{error:?}")})
}

// Counts are arguments to Stream, never words in a production opening.
fn count_cases(base: &str, bytes: &[u8], span: &Span, width: usize) -> Vec<Value> {
    let offset = span.offset;
    let rest = &bytes[offset..];
    [
        (
            "past_end",
            rest.len() / width + 1,
            ProofDecodeError::Truncated,
        ),
        ("overflow", usize::MAX / width + 1, ProofDecodeError::Length),
    ]
    .into_iter()
    .map(|(id, count, cause)| {
        let mut cursor = Stream::new(rest, offset);
        let result = match span.kind {
            "rows" => cursor.rows(count, width),
            "siblings" => cursor.siblings(count),
            _ => unreachable!(),
        };
        assert_eq!(cursor.position(), offset);
        case(
            "stream_count",
            format!("{base}_{}_{id}", span.kind),
            json!({"base":base,"offset":offset,"kind":span.kind,"width":width,"count":count}),
            wire(result.unwrap_err(), cause, offset),
        )
    })
    .collect()
}

pub(super) fn vectors(
    id: &str,
    checked: &CheckedInputs<'_, WhirBits>,
    bytes: &[u8],
    reads: &ProofReads,
    mut input: Value,
    preamble: &Value,
) -> Vec<Value> {
    let pp = checked.preprocessing();
    let statement = checked.statement();
    let header = inspect(bytes, pp, statement).unwrap();
    let parameters = ParameterSet::trace(header.parameter_set()).unwrap();
    let geometry = BitsGeometry {
        log_rows: checked.log_T(),
    };
    let schedule = TraceContext::new(geometry, parameters)
        .unwrap()
        .into_schedule();
    let (verdict, dump) = verify_dump(request(pp, statement, bytes));
    verdict.unwrap();
    let mut body = header.stream();
    let commitment = body.position();
    assert_eq!(reads.section_start(ReadSection::Body), Some(commitment));
    WhirCommitment::read_stream(&mut body, parameters, schedule.commit_samples()).unwrap();
    let offset = reads.section_start(ReadSection::MainOpening).unwrap();
    assert_eq!(reads.section_start(ReadSection::AuxiliaryOpening), None);
    assert_eq!(reads.section_start(ReadSection::AdviceOpening), None);
    let opening = Opening {
        cursor: Stream::new(&bytes[offset..], offset),
        spans: vec![],
    };
    let spans = opening.walk(&schedule, dump);
    let mut cuts = opening_cuts(reads, &spans, offset);

    input["prefix"] = json!(hex(&bytes[..offset]));
    input["bytes"] = json!(hex(&bytes[offset..]));
    input["descriptor"] = json!(hex(&pp.admission().selected_row().encode()));
    let result = json!({
        "preamble":preamble, "byte_bound":header.byte_bound(),
        "commitment":{"offset":commitment,"length":body.position() - commitment},
        "offset":offset,"length":bytes.len() - offset,
        "messages":spans.iter().map(Span::value).collect::<Vec<_>>(),
    });
    let mut cases = vec![case("stream", id, input, ok(result))];
    let reject = |name: String, at, remove, insert: &[u8], expected, error_at| {
        let (input, changed) = splice(id, bytes, at, remove, insert, 0);
        let err = verify(request(pp, statement, &changed)).expect_err(&name);
        case(
            "stream",
            format!("{id}_{name}"),
            input,
            wire(err, expected, error_at),
        )
    };
    cuts.push(("commitment_root".into(), commitment + 31, commitment));
    if schedule.commit_samples() > 0 {
        cuts.push((
            "commitment_samples".into(),
            body.position() - 1,
            commitment + 32,
        ));
    }
    for (name, end, at) in cuts {
        cases.push(reject(
            format!("truncated_{name}"),
            end,
            bytes.len() - end,
            &[],
            ProofDecodeError::Truncated,
            at,
        ));
    }
    let (cause, at) = if bytes.len() as u64 == header.byte_bound() {
        (ProofDecodeError::Length, 0)
    } else {
        (ProofDecodeError::TrailingBytes, bytes.len())
    };
    cases.push(reject("trailing".into(), bytes.len(), 0, &[0], cause, at));
    let (at, bits) = reads.nonce_offsets().find(|&(at, _)| at >= offset).unwrap();
    cases.push(reject(
        "nonce_bound".into(),
        at,
        8,
        &bits.nonce_bound().to_le_bytes(),
        ProofDecodeError::ProofShape,
        at,
    ));
    for (kind, width) in [("rows", schedule.levels()[0].leaf_bytes), ("siblings", 32)] {
        let span = spans.iter().find(|span| span.kind == kind).unwrap();
        cases.extend(count_cases(id, bytes, span, width));
    }
    cases
}
