use super::joint::{Binary, Joint, Keccak};
use super::*;

// keep: (c) each role has independent caps before and after joint substitutions.
#[test]
fn role_caps() -> Result<(), Error> {
    for (role, reserved, submissions, joint) in [
        (Role::Single, 3199, 36, 2830),
        (Role::First, 3226, 38, 2854),
        (Role::Middle, 3116, 38, 2680),
        (Role::Last, 3090, 35, 2657),
    ] {
        let budget = Budget::advised(role, Front::Shared { layers: 6, lone: 0 })?;
        assert_eq!(
            (budget.kernels, budget.submissions),
            (reserved, submissions)
        );
        let plan = occupied(role);
        assert_eq!(plan.cap(6)?, joint);
        assert_eq!(plan.fused_budget(6)?.kernels, joint - 2);
        let jobs = plan.jobs()?;
        assert_eq!(
            jobs.iter().filter(|id| id.op == "cycles.finish").count(),
            26
        );
        assert_eq!(
            jobs.contains(&Id::new("output.words", 0)),
            !role.has_output()
        );
        assert_eq!(jobs.iter().collect::<HashSet<_>>().len(), jobs.len());
    }
    assert_eq!(Front::Keccak.common()?, 1295);
    assert_eq!(Front::Arithmetic.common()?, 3759);
    assert!(Front::Shared { layers: 7, lone: 0 }.common().is_err());
    assert_eq!(
        Control::ALL.map(|c| c.retained().kernels),
        [3549, 1080, 3617, 3601, 1080]
    );
    Ok(())
}

fn occupied(role: Role) -> Joint {
    Joint {
        role,
        read: 4,
        value: 4,
        slices: 2,
        extra_sheets: 0,
        binary: None,
        m: true,
        x: true,
        k: Some(Keccak::Shared),
        ports: true,
    }
}

// keep: (c) Only displaced physical IDs offset the binary jobs. RAM stays live.
#[test]
fn binary_delta() -> Result<(), Error> {
    for (mixed, legacy, four, one) in [(true, 112, 51, 57), (false, 138, 77, 83)] {
        let mut plan = occupied(Role::First);
        plan.x = mixed;
        plan.m = mixed;
        if !mixed {
            plan.k = Some(Keccak::Standalone);
        }
        let baseline = plan.jobs()?;
        plan.read = 1;
        plan.value = 1;
        let small = plan.jobs()?;
        plan.binary = Some(Binary::ClOnly);
        let cl = plan.jobs()?;
        assert!(small
            .iter()
            .filter(|id| id.op.starts_with("register."))
            .all(|id| cl.contains(id)));
        plan.binary = Some(Binary::Gf {
            replaced_static: [true; 2],
        });
        plan.extra_sheets = 1;
        plan.read = 8;
        plan.value = 5;
        let jobs = plan.jobs()?;
        assert_eq!(jobs.len() - baseline.len(), four);
        assert_eq!(jobs.len() - small.len(), one);
        assert!(baseline
            .iter()
            .filter(|id| id.op.starts_with("ram."))
            .all(|id| jobs.contains(id)));
        assert_eq!(
            jobs.iter().filter(|id| id.op == "binary.finish").count(),
            if mixed { 0 } else { 26 }
        );
        plan.verify(&jobs)?;
        let mut wrong = jobs.clone();
        wrong.push(Id::new("binary.finish", 0));
        assert!(plan.verify(&wrong).is_err());
        let mut displaced = Vec::new();
        for (op, n) in [("read", 67), ("value", 53), ("static", 2)] {
            displaced.extend((0..n).map(|i| Id::new(op, i)));
        }
        assert_eq!(plan.legacy_extra(&displaced)?, legacy);
        assert_eq!(plan.legacy_extra(&displaced[..121])?, legacy + 1);
        displaced.push(displaced[0]);
        assert!(plan.legacy_extra(&displaced).is_err());
        plan.slices = 8;
        assert!(plan.jobs().is_err());
    }
    Ok(())
}

fn node(id: Id, kind: Kind, after: Vec<Id>) -> Node {
    Node {
        id,
        owner: "I",
        after,
        kind,
    }
}

fn fixture() -> Manifest {
    let a = Id::new("prepare", 0);
    Manifest {
        key: CaptureKey {
            device: 0,
            context: 1,
            program: [1; 32],
            key: [2; 32],
            suite: HashSuite::Sha3_256,
            route: 3,
            parameters: [3; 32],
            version: 1,
            launch_abi: 1,
            layout_generation: 9,
            schedule: [4; 32],
            bindings: vec![(256, 4096)],
            slots: vec![26],
            levels: vec![(6, 4)],
            presence: 1,
            slices: vec![1],
            ticks: vec![1],
            degrees: vec![2],
            windows: None,
        },
        submissions: vec![Submission {
            stream: 1,
            kind: Launch::Captured,
            nodes: vec![
                node(a, Kind::Kernel, vec![]),
                node(
                    Id::new("child", 0),
                    Kind::Child(vec![
                        node(Id::new("interpret", 0), Kind::Interpret, vec![a]),
                        node(Id::new("clear", 0), Kind::Memset, vec![a]),
                    ]),
                    vec![a],
                ),
            ],
        }],
    }
}

// keep: (e) Recycled pointers, altered child dependencies and duplicate launches invalidate a capture.
#[test]
fn graph_receipts() -> Result<(), Error> {
    let plan = fixture();
    let budget = Budget {
        kernels: 2,
        submissions: 1,
    };
    let totals = plan.verify(&plan, budget, 2, None)?;
    assert_eq!(
        (
            totals.kernels,
            totals.interpreters,
            totals.memsets,
            totals.children
        ),
        (2, 1, 1, 1)
    );
    assert_eq!(Error::Enqueues(201).launch_flags(), (true, false));
    assert_eq!(Error::Enqueues(1001).launch_flags(), (true, true));
    let mut observed = plan.clone();
    observed.key.bindings.clear();
    assert!(observed.verify(&observed, budget, 2, None).is_err());
    observed = plan.clone();
    observed.key.layout_generation += 1;
    assert!(plan.verify(&observed, budget, 2, None).is_err());
    observed = plan.clone();
    let nodes = &mut observed.submissions[0].nodes;
    let Kind::Child(children) = &mut nodes[1].kind else {
        return Err(Error::Mismatch);
    };
    children[1].after.clear();
    assert!(plan.verify(&observed, budget, 2, None).is_err());
    observed.submissions[0]
        .nodes
        .push(plan.submissions[0].nodes[0].clone());
    assert!(observed.verify(&observed, budget, 2, None).is_err());
    observed
        .submissions
        .resize(100, plan.submissions[0].clone());
    assert_eq!(
        observed.verify(&observed, budget, 2, None),
        Err(Error::Enqueues(100))
    );
    Ok(())
}

fn children(plan: &mut Manifest) -> Result<&mut Vec<Node>, Error> {
    match &mut plan.submissions[0].nodes[1].kind {
        Kind::Child(nodes) => Ok(nodes),
        _ => Err(Error::Shape),
    }
}

fn joint_fixture(joint: Joint, hosted: &[u16]) -> Result<Manifest, Error> {
    let mut plan = fixture();
    let mut nodes = Vec::new();
    let mut previous = None;
    for id in joint.jobs()? {
        let mut after: Vec<_> = previous.into_iter().collect();
        if id.op == "bytecode.equality" {
            nodes.push(node(Id::WEIGHTS_CLEAR, Kind::Memset, after.clone()));
        } else if id.op == "bytecode.scatter" {
            after.push(Id::WEIGHTS_CLEAR);
        }
        nodes.push(node(id, Kind::JointKernel, after));
        previous = Some(id);
    }
    plan.key.windows = Some(joint.windows(hosted)?);
    plan.submissions[0].nodes[1].kind = Kind::Child(nodes);
    Ok(plan)
}

// keep: (e) The expanded child graph must contain every joint producer, even if both receipts omit it.
#[test]
fn joint_manifest() -> Result<(), Error> {
    let joint = occupied(Role::First);
    assert!(Joint {
        ports: false,
        ..joint
    }
    .jobs()
    .is_err());
    let jobs = joint.jobs()?;
    let budget = joint.fused_budget(6)?;
    let hosted = &[19, 20, 23][..];
    let mut plan = joint_fixture(joint, hosted)?;
    let totals = plan.verify(&plan, budget, 4, Some((joint, hosted)))?;
    assert_eq!(totals.joint, jobs);
    assert_eq!((totals.memsets, totals.kernels), (1, jobs.len() + 1));
    assert!(plan
        .verify(&plan, budget, 4, Some((joint, &[19, 20, 24])))
        .is_err());
    assert_eq!((totals.submissions, totals.api_calls), (1, 4));
    for missing in [
        Id::new("cycles.finish", 25),
        Id::new("register.claims", 0),
        Id::new("register.value_copy", 1),
        Id::new("ports.close", 1),
    ] {
        let mut unordered = plan.clone();
        if let Kind::Child(children) = &mut unordered.submissions[0].nodes[1].kind {
            for node in children.iter_mut().filter(|n| n.id == missing) {
                node.after.clear();
            }
        }
        assert!(
            unordered
                .verify(&unordered, budget, 4, Some((joint, hosted)))
                .is_err(),
            "{missing:?}"
        );
    }
    if let Kind::Child(children) = &mut plan.submissions[0].nodes[1].kind {
        let _ = children.pop();
    }
    assert_eq!(
        plan.verify(&plan, budget, 4, Some((joint, hosted))),
        Err(Error::Mismatch)
    );
    Ok(())
}

// keep: (c) Read has one interpreter per round and Output pads after its own 25 draws.
#[test]
fn joint_round_windows() -> Result<(), Error> {
    for role in [Role::First, Role::Middle, Role::Last, Role::Single] {
        let joint = occupied(role);
        let windows = joint.windows(&[24, 10, 0])?;
        let jobs = joint.jobs()?;
        let mut rounds = Vec::new();
        for driver in &windows.drivers {
            assert_eq!(jobs.iter().filter(|&&id| id == driver.grid).count(), 1);
            if driver.grid.op == "ram.driver" {
                rounds.extend(driver.rounds.clone());
            }
        }
        assert_eq!(rounds, (0..51).collect::<Vec<_>>());
        assert_eq!(windows.registers, 20..51);
        assert_eq!(windows.output, (!role.has_output()).then_some(0..25));
        assert_eq!(windows.bytecode, [5..24, 0..24, 14..24, 24..24]);
    }
    Ok(())
}

// keep: (e) Only a shared transcript places X between K split absorption and K RAM registration.
#[test]
fn registration_order() -> Result<(), Error> {
    let x = Id::new("x.registration", 0);
    let head = Id::new("k.head", 0);
    let split = Id::new("k.tail", 6);
    let ram = Id::new("k.tail", 7);
    for (k, order) in [
        (Keccak::Shared, [head, split, x, ram]),
        (Keccak::Standalone, [x, head, split, ram]),
    ] {
        let joint = Joint {
            k: Some(k),
            ..occupied(Role::First)
        };
        let jobs = joint.jobs()?;
        assert_eq!(jobs[1..5], order);
        let budget = Budget::advised(joint.role, Front::Keccak)?;
        let plan = joint_fixture(joint, &[])?;
        let verify = |graph: &Manifest| graph.verify(graph, budget, 1, Some((joint, &[])));
        let _ = verify(&plan)?;
        let original = jobs.iter().position(|id| *id == x).ok_or(Error::Shape)?;
        for (index, &id) in jobs.iter().enumerate().take(5).skip(1) {
            let mut disconnected = plan.clone();
            let target = &mut children(&mut disconnected)?[index];
            assert_eq!(target.id, id);
            target.after.clear();
            assert!(verify(&disconnected).is_err());
            let mut moved = jobs.clone();
            moved.swap(original, index);
            assert_eq!(joint.verify(&moved).is_ok(), original == index);
        }
    }
    Ok(())
}

fn reject_early_preparation(input: Id) -> Result<(), Error> {
    let joint = occupied(Role::First);
    let mut plan = joint_fixture(joint, &[])?;
    for job in children(&mut plan)?.iter_mut().filter(|n| n.id == input) {
        job.after = vec![Id::new("value.driver", 0)];
    }
    assert_eq!(
        plan.verify(&plan, joint.fused_budget(6)?, 1, Some((joint, &[]))),
        Err(Error::Operation(input))
    );
    Ok(())
}

// keep: (b) Clearing weights before the last Value copy can overwrite live sources.
#[test]
fn weights_clear_waits_for_value() -> Result<(), Error> {
    reject_early_preparation(Id::WEIGHTS_CLEAR)
}

// keep: (b) Equality needs the final Value challenge even when the clear is ordered.
#[test]
fn equality_waits_for_value() -> Result<(), Error> {
    reject_early_preparation(Id::new("bytecode.equality", 0))
}

// keep: (b) Joining both inputs at the driver still leaves scatter free to read stale data.
#[test]
fn scatter_requires_both_inputs() -> Result<(), Error> {
    let joint = occupied(Role::First);
    let budget = joint.fused_budget(6)?;
    let scatter = Id::new("bytecode.scatter", 0);
    for input in [Id::new("bytecode.equality", 0), Id::WEIGHTS_CLEAR] {
        let mut plan = joint_fixture(joint, &[])?;
        for node in children(&mut plan)? {
            if node.id == scatter {
                node.after.retain(|&id| id != input);
            } else if node.id.op == joint.bytecode_driver() {
                node.after.push(input);
            }
        }
        assert_eq!(
            plan.verify(&plan, budget, 1, Some((joint, &[]))),
            Err(Error::Operation(scatter))
        );
    }
    Ok(())
}

// keep: (b) Nested launches cannot bypass fusion by relabeling the 26 pruned binary finishes.
#[test]
fn reject_relabelled_finishes() -> Result<(), Error> {
    let joint = Joint {
        binary: Some(Binary::ClOnly),
        ..occupied(Role::First)
    };
    let budget = Budget::advised(joint.role, Front::Shared { layers: 6, lone: 0 })?;
    let mut plan = joint_fixture(joint, &[])?;
    let verify = |graph: &Manifest| graph.verify(graph, budget, 1, Some((joint, &[])));
    assert!(verify(&plan)?.kernels + 26 <= budget.kernels);
    children(&mut plan)?
        .extend((0..26).map(|round| node(Id::new("binary.finish", round), Kind::Kernel, vec![])));
    let first = Id::new("binary.finish", 0);
    assert_eq!(verify(&plan), Err(Error::Operation(first)));
    for kind in [
        Kind::Interpret,
        Kind::Copy,
        Kind::Memset,
        Kind::Event,
        Kind::Diagnostic,
        Kind::Child(vec![]),
    ] {
        assert_eq!(first.check_kind(&kind), Err(Error::Operation(first)));
    }
    assert!(Id::WEIGHTS_CLEAR.check_kind(&Kind::Kernel).is_err());
    Ok(())
}
