//! Exact sweeps shared by the Python CLIs and the CPU fixture driver.
use std::collections::BTreeMap;
use std::error::Error;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};
use std::result::Result as StdResult;

use binary_jolt_arith::LOG_T_MAX;
use binary_jolt_verifier::bitz::plan::{
    vector_frontiers, BitzVersion, IntegerClass, Layout, Part, PlanError, Weight,
};
use num::{BigUint, One};
use rayon::prelude::*;
use serde_json::{json, Value};

use crate::certificate::{check_static, check_trace};
use crate::compose::{
    committed_extremes, image_bounds, public_extremes, security_level, trunc3_log2, Bound,
};
use crate::cost::STATIC_ROW_EXPONENTS;
use crate::exact::{Dyadic, FIELD_BITS};
use crate::join::committed_openings;
use crate::{parameter_sets, parse_manifest, trace_parameter_sets, RowId};

type Result<T> = StdResult<T, Box<dyn Error>>;

pub fn compute(root: &Path, name: &str) -> Result<Value> {
    let request = Command::new("python3")
        .args(["-B", "scripts/binary_jolt_sweeps.py", name])
        .current_dir(root)
        .stderr(Stdio::inherit())
        .output()?;
    if !request.status.success() {
        return Err(format!("{name} sweep inputs failed").into());
    }
    match name {
        "bitz" => bitz(&request.stdout),
        "public" | "transcript" => transcript(root, &request.stdout, name == "transcript"),
        _ => Err(format!("unknown sweep {name}").into()),
    }
}

/// Run the canonical Python renderer with the sweep from this build.
pub fn publish(root: &Path, name: &str, flag: &str) -> Result<()> {
    let script = match name {
        "bitz" => "scripts/binary_jolt_bitz_planner_vectors.py",
        "transcript" => "scripts/binary_jolt_transcript_policy.py",
        _ => return Err(format!("unknown fixture {name}").into()),
    };
    let data = serde_json::to_vec(&compute(root, name)?)?;
    let mut child = crate::catalogue::command(
        root,
        &"python3".into(),
        &[if name == "bitz" { "-I" } else { "-B" }, script, flag],
        None,
    )
    .env("BINARY_JOLT_SWEEP_STDIN", name)
    .stdin(Stdio::piped())
    .spawn()?;
    let sent = child
        .stdin
        .take()
        .ok_or("missing sweep pipe")?
        .write_all(&data);
    let status = child.wait()?;
    sent?;
    if !status.success() {
        return Err(format!("{script} {flag} exited with {status}").into());
    }
    Ok(())
}

fn bitz(input: &[u8]) -> Result<Value> {
    type Model = BTreeMap<String, [u64; 2]>;
    type Census = [u64; IntegerClass::COUNT];
    let (models, counts): (Vec<Model>, Vec<Census>) = serde_json::from_slice(input)?;
    let layouts = counts
        .par_iter()
        .map(|counts| {
            let layout = Layout::exhaustive(counts)?;
            let sizes: Vec<_> = layout.rectangles.iter().map(|rect| rect.size).collect();
            let split: Vec<_> = layout
                .rectangles
                .iter()
                .filter(|rect| matches!(rect.part, Part::Bit(_)))
                .map(|rect| rect.class as usize)
                .collect();
            Ok((counts, layout.log_N, sizes, split))
        })
        .collect::<StdResult<Vec<_>, PlanError>>()?;
    let mut results = Vec::new();
    for model in models {
        let mut v = BitzVersion::DEFAULT;
        let weight = |key: &str| {
            let [num, den] = model[key];
            Weight::new(num, den)
        };
        v.weights.h = weight("w_h");
        v.weights.fq = weight("w_fq");
        v.weights.perm = weight("w_perm");
        v.weights.exp = weight("w_exp");
        v.weights.trial_division = weight("w_td");
        v.gkr_round_h = model["gkr_round_h"];
        v.gkr_layer_h = model["gkr_layer_h"];
        let buckets = (1..=v.r_log_cap)
            .into_par_iter()
            .map(|r| {
                vector_frontiers(v, r).map(|rows| {
                    rows.into_iter()
                        .map(|chains| {
                            chains
                                .into_iter()
                                .map(|levels| {
                                    levels
                                        .as_slice()
                                        .iter()
                                        .map(|l| (l.n(), l.r(), l.is_terminal()))
                                        .collect::<Vec<_>>()
                                })
                                .collect::<Vec<_>>()
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect::<StdResult<Vec<_>, _>>()?;
        results.push(buckets);
    }
    Ok(serde_json::to_value((results, layouts))?)
}

type Runs = Vec<(usize, u32, u64)>;

fn segment(runs: Runs) -> Bound {
    Bound::of_iter(
        runs.into_iter().flat_map(|(count, bits, loss)| {
            std::iter::repeat_n((bits, Dyadic::units(loss)), count)
        }),
    )
}

fn row(t: u32, set: u8, bound: &Bound, v: u64) -> StdResult<Value, &'static str> {
    assert_eq!(bound.eta, Dyadic::units(1u32));
    let pair = |x: &Dyadic| [x.num().to_string(), (BigUint::one() << x.exp()).to_string()];
    let level = |average| {
        let text = trunc3_log2(
            &security_level(bound, v, average).ok_or("security level below one query")?,
        );
        Ok::<_, &'static str>(text.trim_end_matches('0').trim_end_matches('.').to_owned())
    };
    Ok(
        json!({"set_id": set, "t": t, "w": 8, "eta": pair(&bound.eta), "FV": pair(&bound.fv),
           "K": bound.k, "G": bound.g, "avg": level(true)?, "wc": level(false)?, "q": FIELD_BITS.to_string()}),
    )
}

fn transcript(root: &Path, input: &[u8], committed: bool) -> Result<Value> {
    let layouts: Vec<Vec<(usize, usize, Runs, Runs)>> = serde_json::from_slice(input)?;
    if layouts.len() != usize::from(LOG_T_MAX) {
        return Err("incomplete transcript layout domain".into());
    }
    let fronts: Vec<_> = layouts
        .into_par_iter()
        .map(|layouts| {
            layouts
                .into_iter()
                .map(|(b, a, head, tail)| ((b, a), segment(head), segment(tail)))
                .collect::<Vec<_>>()
        })
        .collect();
    let manifest = parse_manifest(
        &fs::read_to_string(root.join("scripts/binary_jolt_johnson_schedules.json"))?,
        &parameter_sets(),
    )?;
    let traces = manifest
        .traces
        .par_iter()
        .map(|r| check_trace(&manifest, r.id))
        .collect::<StdResult<Vec<_>, _>>()?;
    let sets = trace_parameter_sets();
    let mut bounds: BTreeMap<_, Vec<_>> = BTreeMap::new();
    if committed {
        let statics = STATIC_ROW_EXPONENTS
            .map(|b| check_static(&manifest, b))
            .collect::<StdResult<Vec<_>, _>>()?;
        for opening in committed_openings(&traces, &statics, &sets) {
            let entries = bounds.entry((opening.set.id(), opening.t)).or_default();
            assert_eq!(entries.len() + 2, opening.b_s as usize);
            entries.push((opening.commit, opening.bound));
        }
    }
    let images = image_bounds();
    let jobs: Vec<_> = sets
        .iter()
        .flat_map(|&set| (1..=u32::from(LOG_T_MAX)).map(move |t| (set, t)))
        .collect();
    let rows = jobs
        .par_iter()
        .map(|&(set, t)| {
            let trace = traces
                .iter()
                .find(|r| r.id == RowId::Trace { t, set })
                .ok_or("missing transcript row")?;
            let layouts = &fronts[(t - 1) as usize];
            let p = public_extremes(
                trace,
                layouts
                    .iter()
                    .map(|(layout, head, tail)| (*layout, head.then(tail))),
            );
            let mut public = row(t, set.id(), &p.bound, 1 << 21)?;
            public["arg"] = json!(p.arg);
            let mut phase = Value::Null;
            if committed {
                let c = committed_extremes(
                    layouts
                        .iter()
                        .map(|(layout, head, tail)| (*layout, head, tail)),
                    &bounds[&(set.id(), t)],
                    &images,
                );
                phase = row(t, set.id(), &c.bound, 1 << 30)?;
                phase["arg"] = json!(c.arg);
                phase["K_arg"] = json!(c.k_arg);
                phase["G_arg"] = json!(c.g_arg);
            }
            Ok((public, phase))
        })
        .collect::<StdResult<Vec<_>, &'static str>>()?;
    let (public, phases): (Vec<_>, Vec<_>) = rows.into_iter().unzip();
    Ok(
        json!({"public": public, "committed": phases.chunks(usize::from(LOG_T_MAX)).collect::<Vec<_>>() }),
    )
}
