use super::*;
use binary_jolt_verifier::{
    grinding::{PhaseSite, PhaseTable, RoundBatch},
    test_utils::rejection::{inventory, Coverage},
    whir::{
        error::WhirPhase,
        params::{Level, Queries},
    },
};
use std::collections::HashSet;

const MERKLE: &str = "whir/merkle.rs::verify_multiproof_in";
const SCANNER: &str = "whir/wire.rs::WhirOpeningProof::scan_body";
const HOSTED: &str = "stages/hosted.rs::HostedRounds::check_terminal";
const STREAM: &str = "proof/stream.rs::Stream::span";

fn required() -> HashSet<Value> {
    let mut ids = HashSet::new();
    for (base, log) in [
        ("A_11_1", 11),
        ("A_11_2", 11),
        ("A_12_1", 12),
        ("A_12_2", 12),
        ("B_15_1", 15),
    ] {
        let (_, _, witness) = program_fixture_in(Program::Separating, log, ProgramMode::Public);
        let layout = witness.layout();
        let t = usize::from(log);
        let native = PhaseTable::new(t, layout.log_K_bytecode(), layout.log_K_ram(), None).unwrap();
        let schedule = TraceContext::new(
            BitsGeometry { log_rows: t },
            ParameterSet::trace(5).unwrap(),
        )
        .unwrap()
        .into_schedule();
        let mut plan = Plan {
            base,
            ids: &mut ids,
        };
        plan.native(&native);
        plan.opening(&schedule, log);
    }
    ids
}

struct Plan<'a> {
    base: &'a str,
    ids: &'a mut HashSet<Value>,
}

impl Plan<'_> {
    fn add(&mut self, op: &str, target: &Value, symbol: &str, branch: &str, mut check: Value) {
        check["symbol"] = json!(symbol);
        check["branch"] = json!(branch);
        assert!(self.ids.insert(json!([self.base, op, target, check])));
    }

    fn at(&mut self, op: &str, coords: &Value, symbol: &str, branch: &str) {
        self.add(op, coords, symbol, branch, coords.clone());
    }

    fn closing(&mut self, op: &str, target: &Value) {
        self.add(
            op,
            target,
            "whir/verify/body/ordered.rs::Messages::run",
            "sigma != expected",
            json!({}),
        );
    }

    fn native(&mut self, native: &PhaseTable) {
        for batch in BATCHES {
            let (symbol, branch) = if batch == "router.slots" {
                (
                    "bitz/bridge/slots/stream.rs::verify_inputs",
                    "coefficient * term != value",
                )
            } else {
                (HOSTED, "expected != value")
            };
            self.add(
                "native_round",
                &json!({"batch":batch,"round":0}),
                symbol,
                branch,
                json!({"batch":batch}),
            );
        }
        self.add(
            "column",
            &json!({"column":0}),
            HOSTED,
            "expected != value",
            json!({"batch":"reduce.cycles"}),
        );
        for (site, _) in native.nonce_sites() {
            match site {
                FrontEndSite::Round { batch, index } => {
                    let batch = match batch {
                        RoundBatch::Outer => "spartan.outer",
                        RoundBatch::Slots => "router.slots",
                        RoundBatch::Cycles => "router.cycles",
                        RoundBatch::Read => "memory.read",
                        RoundBatch::Value => "memory.value",
                        RoundBatch::Bytecode => "memory.bytecode",
                        RoundBatch::Reduction => "reduce.cycles",
                        other => panic!("unclassified public round {other:?}"),
                    };
                    let coords = json!({"batch":batch,"round":index});
                    self.at(
                        "native_pow",
                        &coords,
                        "sumcheck/stream.rs::Channel::reduce_window",
                        "ProofOfWorkRejected",
                    );
                }
                FrontEndSite::Phase(phase) => {
                    let batch = match phase {
                        PhaseSite::F2 => "spartan.outer",
                        PhaseSite::Output => "memory.read",
                        other => panic!("unclassified public phase {other:?}"),
                    };
                    let coords = json!({"batch":batch,"phase":format!("{phase:?}")});
                    self.at(
                        "phase_pow",
                        &coords,
                        "grinding/vector/stream.rs::Reading::phase",
                        "PredicateFailed",
                    );
                }
            }
        }
    }

    fn opening(&mut self, schedule: &Schedule, log: u8) {
        for site in schedule.grind_sites(true, None) {
            if let OpeningSite::Grind {
                phase,
                level,
                round,
                bits: Some(_),
            } = site
            {
                let coords = json!({"phase":format!("{phase:?}"),"level":level,"round":round});
                self.at(
                    "whir_pow",
                    &coords,
                    "whir/verify.rs::check_site",
                    "check_pow",
                );
                let reader = if phase == WhirPhase::Bridge {
                    "whir/wire.rs::WhirOpeningSpan::read_prefix"
                } else {
                    SCANNER
                };
                self.at("malformed_nonce", &coords, reader, "nonce out of range");
            }
        }
        let levels = schedule.levels();
        for round in 0..schedule.res() {
            self.closing("closing", &json!({"level":levels.len(),"round":round}));
        }
        for (level, l) in levels.iter().enumerate() {
            let target = json!({"level":level});
            for round in 0..l.k {
                self.closing("fold", &json!({"level":level,"round":round}));
            }
            let (op, n) = if level == 0 {
                ("commit_answer", schedule.commit_samples())
            } else {
                ("sample", schedule.samples_after(level - 1))
            };
            for sample in 0..n {
                self.closing(op, &json!({"level":level,"sample":sample}));
            }
            if level + 1 == levels.len() {
                for op in ["final_value", "last_overflow"] {
                    if op == "final_value" || l.overflow_len() != 0 {
                        self.at(
                            op,
                            &target,
                            "whir/verify/body.rs::Walk::complete",
                            "folded != code",
                        );
                    }
                }
            } else if l.overflow_len() != 0 {
                self.closing("earlier_overflow", &target);
            }
            self.hints(log, level, l);
        }
    }

    fn hints(&mut self, log: u8, level: usize, l: &Level) {
        let target = json!({"level":level});
        for op in [
            "root",
            "leaf",
            "leaf_remove",
            "leaf_insert",
            "leaf_shift",
            "sibling",
            "sibling_remove",
            "sibling_insert",
            "sibling_shift",
        ] {
            // At the PR boundary a row can exhaust the stream or exceed the admission bound.
            match (log, op) {
                (11, "leaf_insert") => self.add(
                    op,
                    &target,
                    "proof/execution_header/stream.rs::check_length",
                    "over bound",
                    json!({}),
                ),
                (11, "leaf_remove") => self.add(
                    op,
                    &target,
                    STREAM,
                    "rows",
                    json!({"level":level,"part":"rows"}),
                ),
                (12, "leaf_remove") => self.add(
                    op,
                    &target,
                    STREAM,
                    "siblings",
                    json!({"level":level,"part":"siblings"}),
                ),
                (_, s) if s.starts_with("sibling") && l.queries == Queries::All => (),
                _ => self.at(op, &target, MERKLE, "root mismatch"),
            }
        }
        let mut count = |part: &str, branch: &str| {
            let coords = json!({"level":level,"part":part});
            let (op, symbol) = match branch {
                "missing" | "extra" => ("count_mismatch", MERKLE),
                _ => ("count_grammar", SCANNER),
            };
            self.at(op, &coords, symbol, branch);
        };
        match l.queries {
            Queries::All => {
                count("Leaves", "exact leaves != capacity");
                count("Digests", "exact digests != 0");
            }
            Queries::Count(_) => {
                count("Leaves", "sampled leaves == 0");
                count("Leaves", "sampled leaves > capacity");
                count("Digests", "sampled digests > leaves * depth");
                count("Leaves", "missing");
                count("Digests", "missing");
                count("Digests", "extra");
            }
        }
    }
}

fn witness(proof: &Value, site: &Value) -> Value {
    let input = &proof["input"];
    let target = match proof["op"].as_str().unwrap() {
        "count_grammar" | "count_mismatch" => json!({"part":input["part"],"level":input["level"]}),
        "malformed_nonce" => {
            json!({"phase":input["phase"],"level":input["level"],"round":input["round"]})
        }
        _ => input
            .get("target")
            .cloned()
            .unwrap_or_else(|| json!({"level":input["level"]})),
    };
    let mut check = site["rust"]["check"].clone();
    for field in ["at", "count", "width"] {
        check.as_object_mut().unwrap().remove(field);
    }
    json!([input["base"], proof["op"], target, check])
}

pub(crate) fn coverage(files: &[Fixture]) -> Result<(), String> {
    let cases = |name: &str| {
        files.iter().find(|f| f.name == name).unwrap().body["cases"]
            .as_array()
            .unwrap()
    };
    let proofs = cases("whir/rejections.json")
        .iter()
        .filter(|r| r["op"] != "honest" && r["op"] != "standalone");
    let reasons = cases("whir/reasons.json");
    let sites = cases("whir/sites.json");
    assert_eq!(reasons.len(), sites.len());
    assert_eq!(proofs.clone().count(), sites.len());
    check(proofs.zip(reasons).zip(sites))
}

fn check<'a>(
    rows: impl Iterator<Item = ((&'a Value, &'a Value), &'a Value)>,
) -> Result<(), String> {
    let mut required = required();
    let mut names: BTreeSet<_> = inventory()
        .into_iter()
        .filter_map(|(name, coverage)| (coverage == Coverage::Whir).then_some(name))
        .collect();
    for ((proof, reason), site) in rows {
        for field in ["id", "op"] {
            assert_eq!(proof[field], reason[field]);
            assert_eq!(proof[field], site[field]);
        }
        assert_eq!(proof["input"]["base"], site["input"]["base"]);
        if site["rust"]["covered"] != true || reason["rust"]["matched"] != true {
            return Err(format!("uncovered WHIR case {}", reason["id"]));
        }
        let id = witness(proof, site);
        if !required.remove(&id) {
            return Err(format!("unclassified or repeated WHIR site {id}"));
        }
        names.remove(reason["rust"]["observed"]["name"].as_str().unwrap());
    }
    if !required.is_empty() {
        return Err(format!(
            "missing {} WHIR sites including {}",
            required.len(),
            required.iter().min_by_key(|id| id.to_string()).unwrap()
        ));
    }
    if !names.is_empty() {
        return Err(format!("missing WHIR reasons {names:?}"));
    }
    Ok(())
}

// keep: (b) Shared reason names must not mask missing coordinates or misattributed checks.
#[test]
fn coverage_requires_each_scheduled_site() {
    use crate::{publish, ROOT};
    use std::{fs, path::Path};
    let saved = |name| {
        let path = publish::fixture_path(Path::new(ROOT), name, false).unwrap();
        let mut file: Value = serde_json::from_slice(&fs::read(path).unwrap()).unwrap();
        file["fixtures"]["cases"].take()
    };
    let proofs = saved("whir/rejections.json");
    let reasons = saved("whir/reasons.json");
    let sites = saved("whir/sites.json");
    let rows = proofs
        .as_array()
        .unwrap()
        .iter()
        .filter(|p| p["input"].get("wire").is_some())
        .zip(reasons.as_array().unwrap());
    let all = rows.clone().zip(sites.as_array().unwrap());
    check(all.clone()).unwrap();
    let no_decoder = all
        .clone()
        .filter(|((_, r), _)| r["rust"]["observed"]["error"] != "Scheme");
    assert!(check(no_decoder)
        .unwrap_err()
        .starts_with("missing 92 WHIR sites"));
    let no_later_folds = all.filter(|((p, _), _)| {
        let t = &p["input"]["target"];
        !(p["op"] == "whir_pow" && t["phase"] == "Fold" && t["round"] != 0)
    });
    assert!(check(no_later_folds)
        .unwrap_err()
        .starts_with("missing 22 WHIR sites"));
    let mut wrong = sites.clone();
    let slots = wrong
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|s| s["op"] == "native_round" && s["rust"]["check"]["batch"] == "router.slots")
        .unwrap();
    slots["rust"]["check"]["symbol"] = json!(HOSTED);
    assert!(check(rows.zip(wrong.as_array().unwrap()))
        .unwrap_err()
        .starts_with("unclassified"));
}
