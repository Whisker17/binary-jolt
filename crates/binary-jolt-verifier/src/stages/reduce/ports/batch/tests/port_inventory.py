#!/usr/bin/env python3
"""Capture the base and compare the live port fixtures.

From the worktree, run this command to print the fixture digests:
    python3 -B <this path> base
Replace base with check to compare the worktree.
The probes run in scratch copies and leave the verifier under test unchanged.
"""

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

BASE = "18ef26351540d41b3c61472537187fce29345284"
VERIFIER = Path("crates/binary-jolt-verifier/src")
PORTS = VERIFIER / "stages/reduce/ports"
ROUTES = (
    "prover_and_verifier_transcripts_match_event_by_event",
    "zero_round_record_suffix_verifies",
    "keccak_port_link_proves_overlapping_inputs_and_the_25_word_carry",
    "protected_mixed_key_follows_the_core_transcript",
    "zicclsm_only_keys_prove_in_both_modes_for_every_occupancy",
)
GENERATED = "cached_leaf_matches_online_admission"


def patch(path, before, after):
    source = path.read_text()
    if source.count(before) != 1:
        raise ValueError(f"missing or ambiguous probe anchor in {path}: {before}")
    path.write_text(source.replace(before, after))


def instrument(root, base):
    carrier = root / PORTS / "batch/carrier.rs"
    port_dir = root / PORTS
    terminal = (
        "        Ok(self.member.terminal(read, &pushed, point)?)"
        if base else
        "        Ok(evaluate_products(&values, terms).map_err(PortError::from)?)"
    )
    write_terminal = r"""
        let endpoint = self.end.endpoint.get().unwrap();
        let keys: Vec<_> = endpoint.fields.iter().map(|field| &field.functionals).collect();
        port_inventory(&format!(
            "terminal {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?} {:?}",
            relation, columns, self.degrees(), equality, coefficients, factors, indices,
            self.input_claim(), point, self.output_claims(), (keys, value)
        ));
        Ok(value)
"""
    base_capture = r"""
        let value = self.member.terminal(read, &pushed, point)?;
        let (relation, equality, coefficients, factors) = match &self.member {
            CheckMember::Built(member) => (
                member.check().relation(),
                member.point(),
                member.check().terms().iter().map(|term| term.coefficient).collect::<Vec<_>>(),
                member.check().terms().iter().map(|term| term.factors.as_slice()).collect::<Vec<_>>(),
            ),
            CheckMember::Planned { plan, replayed } => (
                plan.relation,
                replayed.point.as_slice(),
                replayed.coefficients.clone(),
                plan.factors.iter().map(Vec::as_slice).collect::<Vec<_>>(),
            ),
        };
        let columns = self.member.columns();
        let endpoint = self.end.endpoint.get().unwrap();
        let openings: Vec<_> = endpoint.fields.iter().flat_map(|field| &field.functionals).collect();
        let indices: Vec<_> = columns.iter().filter_map(|column| match column {
            PortColumn::Read(key) => Some(openings.iter().position(|(functional, _)| functional == key)),
            _ => None,
        }).collect();
"""
    head_capture = r"""
        let value = evaluate_products(&values, terms).map_err(PortError::from)?;
        let relation = self.member.relation;
        let columns = &self.member.columns;
        let equality = self.point;
        let factors = self.member.products().map(|(_, (left, right))| {
            left.iter().chain(right).copied().collect::<Vec<_>>()
        }).collect::<Vec<_>>();
        let indices = self.member.openings.iter().map(|index| index.map(|i| i.get() - 1)).collect::<Vec<_>>();
"""
    patch(carrier, terminal, (base_capture if base else head_capture) + write_terminal)
    with carrier.open("a") as out:
        out.write(r"""

pub(super) fn port_inventory(line: &str) {
    use std::io::Write as _;
    if let (Ok(dir), Ok(case)) = (std::env::var("PORT_INVENTORY_DIR"), std::env::var("NEXTEST_TEST_NAME")) {
        let path = std::path::Path::new(&dir).join(case);
        let mut file = std::fs::OpenOptions::new().create(true).append(true).open(path).unwrap();
        file.write_all(format!("{line}\n").as_bytes()).unwrap();
    }
}
""")
    geometry = port_dir / "batch/geometry.rs"
    # Record each real admission before any standalone preparation can alter its schedule.
    patch(geometry, "        schedule.groups = phase_groups(&families, plan, fields, links);",
          "        schedule.groups = phase_groups(&families, plan, fields, links);\n"
          '        super::carrier::port_inventory(&format!("admission {schedule:?}"));')

    # The registered-header fixture already exercises the generated and online
    # admissions. The probe runs each resulting plan to its terminal point.
    proof_test = root / VERIFIER / "proof/advice_admission_tests.rs"
    anchor = ("    assert_eq!(hit_ports.endpoint_groups(), online_ports.endpoint_groups());"
              if base else "    assert_eq!(hit_ports, online_ports);")
    patch(proof_test, anchor, anchor + r"""
    for (route, checked) in [("generated", &hit), ("online", &online)] {
        crate::stages::reduce::ports::inventory_generated(
            route, checked.port_families(), checked.port_links(),
            checked.port_plan().fields(hit_ports.protected()),
        );
    }""")
    with (port_dir / "batch.rs").open("a") as out:
        out.write("\n#[cfg(test)]\npub(crate) use carrier::inventory_generated;\n")
    with (root / PORTS.with_suffix(".rs")).open("a") as out:
        out.write("\n#[cfg(test)]\npub(crate) use batch::inventory_generated;\n")
    generated = r"""

#[cfg(test)]
pub(crate) fn inventory_generated(
    route: &str,
    ports: &PortFamilies,
    router: &crate::stages::router::cycles::ports::PortLinks,
    fields: RamPortFields,
) {
    use super::{draw_parameters, late_links, LateInputs};
    use crate::stages::reduce::ports::batch::parameter_groups;
    use crate::grinding::{PhaseTable, VectorProver};
    use crate::stages::router::cycles::ports::{ClassLinkValues, PortLinkValues};
    use crate::stages::router::cycles::straddle::StraddleDraws;
    use crate::stages::reduce::ports::StraddleBound;
    use crate::transcript::recorded_fixture;
    use binary_jolt_arith::straddle::Family;
    use super::VirtualView;

    port_inventory(&format!("{route} {:?}", ports.schedule()));
    let families = ports.families();
    let first = families.first().unwrap();
    let samples = |seed: usize, len: usize| {
        (seed..seed + len).map(|n| F128::from_raw(n as u128)).collect::<Vec<_>>()
    };
    let scalar = F128::from_raw(1009);
    let mut transcript = recorded_fixture(b"port-inventory-generated");
    let router_draws = router.draw(&mut transcript).unwrap();
    let values = PortLinkValues {
        classes: vec![ClassLinkValues { z_link: scalar, weight: scalar }; router.classes.len()],
        ..PortLinkValues::default()
    };
    let cycle_bits = first.family.cycle.bits();
    let r_3 = samples(61, cycle_bits);
    let straddle_records = Family::ALL.map(|family| {
        families.iter()
            .find(|g| g.family.lowering.straddle_family() == Some(family))
            .map(|g| g.family.records)
    });
    let straddle = StraddleDraws::draw(cycle_bits, straddle_records, &mut transcript)
        .unwrap().points(r_3.clone());
    let late = LateInputs { draws: &router_draws, values: &values, r_3: &r_3, keccak_addresses: &[scalar] };
    let points = PortPoints {
        a_ram: samples(31, first.family.ram.log_K_ram()),
        r_bit: samples(71, 6),
        r_3: late.class_point(router),
        r_4: samples(81, cycle_bits),
        r_5: samples(121, cycle_bits),
        straddle: Some(straddle),
    };
    let links = late_links(ports, router, late).unwrap();
    let phases = PhaseTable::for_phases([parameter_groups(families.iter().map(|g| &g.family), fields)]).unwrap();
    let mut vectors = VectorProver::for_statement(phases.planned_phases());
    let draws = draw_parameters(families.iter().map(|g| &g.family), fields, &mut transcript, &mut vectors).unwrap();
    let pushed = |port: usize, _: crate::bitz::bridge::ports::PortView, _: &[F128]| Ok(F128::from_raw(301 + port as u128));
    let inputs: Vec<_> = draws.iter().zip(families).map(|(draws, g)| FamilyInput {
        draws,
        bound: FamilyBound {
            link: g.family.lowering.straddle_family().map(|_| StraddleBound {
                weights: scalar, count: scalar, link: scalar,
            }),
            access: Some(scalar),
            written: Some(scalar),
            protected: draws.mu.map(|_| scalar),
            residual: draws.mu_prime.map(|_| scalar),
            virtual_view: Some(VirtualView { fold: scalar, pushed: &pushed }),
        },
    }).collect();
    let sent: Vec<_> = ports.schedule().fields.iter().map(|&len| samples(401, len)).collect();
    let mut ends = family_ends(families, &points, &sent, GROUPS);
    for (end, link) in ends.iter_mut().zip(&links) {
        end.link = link.as_ref().map(super::LateLink::family);
    }
    let checks = family_checks(&inputs, fields, &ends, PLANS).unwrap();
    let terminal = samples(701, ports.schedule().members.iter().map(|degrees| degrees.len()).max().unwrap_or(0));
    for check in checks {
        let suffix = terminal.get(terminal.len() - check.degrees().len()..).unwrap();
        let _ = check.expected_final_claim(suffix).unwrap();
    }
}
"""
    if base:
        generated = generated.replace("GROUPS", "ports.endpoint_groups()").replace("PLANS", "ports.plans()")
    else:
        generated = generated.replace("GROUPS", "ports.endpoint_plans()").replace("PLANS", "ports.plans()")
    with carrier.open("a") as out:
        out.write(generated)


def run(root, out, base):
    env = {**os.environ, "PORT_INVENTORY_DIR": str(out)}
    for crate, cases in (("binary-jolt-verifier", [GENERATED if base else "block_preflight_matches_online_admission"]), ("binary-jolt-prover", ROUTES)):
        selection = " | ".join(f"test(/{case}$/)" for case in cases)
        subprocess.run(
            ["cargo", "nextest", "run", "--cargo-quiet", "-p", crate,
             "--features", "test-utils", "-E", selection], cwd=root, env=env, check=True,
        )
    for path in sorted(out.iterdir()):
        content = path.read_bytes()
        lines = content.splitlines()
        terminals = sum(line.startswith(b"terminal ") for line in lines)
        if not terminals:
            raise ValueError(f"no terminals captured for {path.name}")
        yield f"{path.name} {len(lines)} {terminals} {hashlib.sha256(content).hexdigest()}"
    if len(list(out.iterdir())) != len(ROUTES) + 1:
        raise ValueError("a named fixture did not produce a capture")


# keep: (d) Compare live port binding and opening order against the epoch-3 base.
def main(mode):
    base = mode == "base"
    if not base and mode != "check":
        raise SystemExit("use base or check")
    with tempfile.TemporaryDirectory(prefix="port-inventory-") as scratch:
        root = Path(scratch) / "src"
        root.mkdir()
        out = Path(scratch) / "out"
        out.mkdir()
        repo = Path(__file__).resolve().parents[8]
        if base:
            with subprocess.Popen(["git", "-C", repo, "archive", BASE], stdout=subprocess.PIPE) as archive:
                subprocess.run(["tar", "-x", "-C", root], stdin=archive.stdout, check=True)
                if archive.wait():
                    raise RuntimeError("cannot archive the base verifier")
        else:
            subprocess.run(["rsync", "-a", "--exclude=.git", "--exclude=target", "./", root], check=True)
        subprocess.run(["git", "init", "-q", root], check=True)
        common = subprocess.run(
            ["git", "-C", repo, "rev-parse", "--path-format=absolute", "--git-common-dir"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        (root / ".git/objects/info/alternates").write_text(f"{common}/objects\n")
        subprocess.run(["git", "update-ref", "HEAD", BASE], cwd=root, check=True)
        instrument(root, base)
        try:
            observed = "\n".join(run(root, out, base)) + "\n"
        finally:
            if destination := os.environ.get("PORT_INVENTORY_COPY"):
                shutil.copytree(out, destination, dirs_exist_ok=True)
    print(observed, end="")
    if not base:
        recorded = Path(__file__).with_suffix(".sha256").read_text()
        if recorded != observed:
            raise SystemExit("the ordered terminal inventory differs from the base capture")


if __name__ == "__main__":
    main(sys.argv[1])
