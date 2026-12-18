fn with_node(root: &Root, check: impl FnOnce(NodeContext<'_>, NodeProof<'_, WhirBits>)) {
    with_root_node(root, |node| {
        let receipt = decode_output(&node.statement.device.outputs).unwrap();
        check(NodeContext::from_bytes(&receipt.context).unwrap(), node);
    });
}

// keep: (e) even under the expected key, Node requires the canonical public input layout
#[test]
fn rejects_old_node_public_layout_under_current_key() {
    with_node(fresh::aggregate_root(), |context, node| {
        assert_eq!(
            node.preprocessing.key().unwrap().to_bytes(),
            fresh::aggregate_root().upper_key
        );
        assert!(verify_execution(VerifyRequest::bytes(
            node.preprocessing,
            node.statement,
            node.proof,
            ByteAdmission::Execution,
            Single(AdvicePolicy::Require)
        ))
        .is_ok());
        let mut old_statement = node.statement.clone();
        let mut old_input = Vec::new();
        for word in [97_u64, 1, 2] {
            old_input.extend(word.to_le_bytes());
        }
        old_statement.device.inputs = old_input;
        let mut decoded = false;
        assert!(matches!(
            context.verify_child(
                NodeProof {
                    statement: &old_statement,
                    ..node
                },
                || decoded = true,
            ),
            Err(JoinError::NodeStatement)
        ));
        assert!(!decoded);
    });
}

// keep: (e) a bare proof cannot satisfy the node key's advice requirement
#[test]
fn requires_advice_for_a_new_node_key() {
    with_node(fresh::aggregate_root(), |context, node| {
        let digest = node.preprocessing.descriptor_digest().unwrap();
        let native = embedded_offset(node.proof, &digest.0);
        let mut bare = Vec::new();
        ProofKind::Integer.write(&mut bare);
        bare.extend_from_slice(&node.proof[native..]);
        let mut decoded = false;
        let result = context.verify_child(
            NodeProof {
                proof: &bare,
                ..node
            },
            || decoded = true,
        );
        assert!(!decoded);
        assert!(matches!(
            result,
            Err(JoinError::Chunk { source, .. })
                if matches!(*source, BinaryJoltVerifierError::ProofDecode(
                    ProofDecodeError::Format(FormatError::DisallowedKind(3))
                ))
        ));
    });
}

// keep: (e) verifies a current node whose declared and authenticated advice lengths agree
#[test]
fn fresh_advised_node_checks_the_authenticated_advice_length() {
    with_node(fresh::aggregate_root(), |context, node| {
        assert_advised_node(context, node, 2);
    });
}

fn assert_advised_node(context: NodeContext<'_>, node: NodeProof<'_, WhirBits>, end: u32) {
    assert!(NodePublicInput::parse(&node.statement.device.inputs).is_ok());
    let child = context.verify_child(node, || {}).unwrap();
    assert_eq!((child.receipt().start, child.receipt().end), (0, end));
}

// keep: (e) verifies the padded CPU proof before enforcing the node's declared length
#[test]
fn fresh_node_rejects_an_authenticated_advice_length_that_differs_from_the_declaration() {
    let padded = fresh::padded_aggregate_root();
    with_node(&padded, assert_advice_length_mismatch);
}

fn assert_advice_length_mismatch(context: NodeContext<'_>, node: NodeProof<'_, WhirBits>) {
    let declared = NodePublicInput::parse(&node.statement.device.inputs)
        .unwrap()
        .advice_bytes;
    let authenticated = verify_execution(VerifyRequest::required_bytes(
        node.preprocessing,
        node.statement,
        node.proof,
    ))
    .unwrap();
    assert_eq!(authenticated, declared + 1);
    assert!(matches!(
        context.verify_child(node, || {}),
        Err(JoinError::NodeStatement)
    ));
}

// keep: (e) the node compares the authenticated advice length to the declaration
#[test]
fn recursive_advice_checks_the_authenticated_length() {
    let padded = fresh::padded_aggregate_root();
    let canonical = fresh::aggregate_root();
    let check = |root: &Root, extra| {
        with_root_node(root, |node| {
            let input = NodePublicInput::parse(&node.statement.device.inputs).unwrap();
            let mut joined = NodeContext::from_bytes(input.context)
                .unwrap()
                .join(NodeChildren::new(ChildKind::Recursive, 2).unwrap());
            let authenticated = verify_execution(VerifyRequest::required_bytes(
                node.preprocessing,
                node.statement,
                node.proof,
            ))
            .unwrap();
            assert_eq!(authenticated, input.advice_bytes + extra);
            assert!(matches!(
                CheckedNodeReceipt::for_frame(node.statement, NodeKind::Group),
                Err(JoinError::NodeOutput),
            ));
            let receipt = CheckedNodeReceipt::for_frame(node.statement, NodeKind::Upper).unwrap();
            let result =
                joined.push_checked_recursive(receipt, node.preprocessing, node.proof, || {});
            if extra == 0 {
                result.unwrap();
            } else {
                assert!(matches!(result, Err(JoinError::NodeStatement)));
            }
        });
    };
    check(canonical, 0);
    check(&padded, 1);
}
