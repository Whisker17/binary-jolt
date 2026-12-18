use super::*;

impl Model {
    fn encode_codeword(
        &self,
        codeword: u64,
        bases: u64,
        message: u64,
        (message_len, code_len, bases_len): (u64, u64, u64),
        (code_log, lanes_log, high): (u32, u32, u32),
    ) {
        let (c, d) = (
            (message_len.ilog2() - lanes_log) as usize,
            code_log as usize,
        );
        assert_eq!(high as usize + 1, c);
        let table = DomainTable::new(c, d).unwrap();
        let encoder = Encoder::new(&table, c, d, 1 << lanes_log).unwrap();
        let layers = encoder.layer_bases().unwrap();
        let expected: Vec<u64> = layers.iter().flatten().flat_map(|&v| limbs(v)).collect();
        assert_eq!(self.words(bases, 2 * bases_len), expected);
        let rows = self.words(message, 2 * message_len);
        let encoded = encoder.encode_rows(rows.as_chunks::<4>().0).unwrap();
        assert_eq!(encoded.len() as u64, code_len);
        self.put(codeword, &encoded);
    }

    fn hash_merkle_tree(
        &self,
        codeword: u64,
        nodes: u64,
        leaves: u64,
        leaf_words: u64,
        suite: HashSuite,
    ) {
        assert!(leaf_words.is_power_of_two() && (2..=LEAF_BYTES / 8).contains(&leaf_words));
        *self.suite.lock().unwrap() = Some(suite);
        let words = self.words(codeword, leaves * leaf_words);
        let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let mut tree: Vec<Digest> = bytes
            .chunks_exact(leaf_words as usize * 8)
            .map(|leaf| hash_leaf(suite, leaf))
            .collect();
        let (mut start, mut width) = (0, leaves as usize);
        while width > 1 {
            for pair in 0..width / 2 {
                let parent = hash_node(suite, &tree[start + 2 * pair], &tree[start + 2 * pair + 1]);
                tree.push(parent);
            }
            (start, width) = (start + width, width / 2);
        }
        let words: Vec<u64> = tree
            .as_flattened()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&b| u64::from_le_bytes(b))
            .collect();
        self.write(nodes, &words);
    }

    /// Each kernel's definition. Later transform passes and the parent bands
    /// are no-ops: the first pass and the leaf launch write their whole result.
    pub(super) fn run(&self, launch: ArenaLaunch) {
        match launch {
            ArenaLaunch::Transform {
                codeword,
                bases,
                message,
                message_len,
                code_len,
                bases_len,
                code_log,
                lanes_log,
                high,
                count,
                blocks,
            } => {
                assert_eq!(blocks, blocks_for(code_len >> count).unwrap());
                if message == codeword {
                    assert!(high + 1 < code_log && message_len == code_len);
                    return;
                }
                self.encode_codeword(
                    codeword,
                    bases,
                    message,
                    (message_len, code_len, bases_len),
                    (code_log, lanes_log, high),
                );
            }
            ArenaLaunch::TransformMerkle {
                codeword,
                bases,
                message,
                nodes,
                message_len,
                code_len,
                bases_len,
                leaves,
                code_log,
                lanes_log,
                high,
                count,
                blocks,
                suite,
            } => {
                assert_eq!(blocks, blocks_for(code_len >> count).unwrap());
                assert_eq!(high + 1, count);
                assert!((3..=5).contains(&lanes_log));
                let max_count = if lanes_log == 5 { 7 } else { 8 };
                assert!((5..=max_count).contains(&count));
                assert_eq!(leaves, 1_u64 << code_log);
                if message == codeword {
                    assert!(high + 1 < code_log && message_len == code_len);
                } else {
                    self.encode_codeword(
                        codeword,
                        bases,
                        message,
                        (message_len, code_len, bases_len),
                        (code_log, lanes_log, high),
                    );
                }
                self.hash_merkle_tree(codeword, nodes, leaves, 2_u64 << lanes_log, suite);
            }
            ArenaLaunch::MerkleBottom {
                codeword,
                nodes,
                leaves,
                leaf_words,
                blocks,
                suite,
            } => {
                assert_eq!(blocks, blocks_for(leaves.div_ceil(2)).unwrap());
                self.hash_merkle_tree(codeword, nodes, leaves, leaf_words, suite);
            }
            ArenaLaunch::MerkleBand {
                nodes_len,
                children,
                blocks,
                suite,
                ..
            } => {
                assert_eq!(*self.suite.lock().unwrap(), Some(suite));
                assert!(children.is_power_of_two() && 4 * children <= nodes_len + 1);
                assert_eq!(blocks, blocks_for((children / 4).max(1)).unwrap());
            }
            ArenaLaunch::Samples {
                message,
                tables,
                partials,
                len,
                low_len,
                high_len,
                blocks,
            } => {
                assert_eq!(blocks, blocks_for(len).unwrap());
                let g = self.values(message, len);
                let table = self.values(tables, (low_len + high_len) * OOD_SAMPLES as u64);
                let (low, high) = table.split_at(low_len as usize * OOD_SAMPLES);
                let mut answers = vec![F128::from_raw(0); OOD_SAMPLES * blocks as usize];
                for (s, answer) in answers.iter_mut().take(OOD_SAMPLES).enumerate() {
                    for (t, &value) in g.iter().enumerate() {
                        let (l, h) = (t % low_len as usize, t / low_len as usize);
                        *answer +=
                            value * low[s * low_len as usize + l] * high[s * high_len as usize + h];
                    }
                }
                self.put(partials, &answers);
            }
            ArenaLaunch::Reduce {
                partials,
                answers,
                len,
            } => {
                let values = self.values(partials, len * OOD_SAMPLES as u64);
                let mut sums = [F128::from_raw(0); OOD_SAMPLES];
                for chunk in values.as_chunks::<OOD_SAMPLES>().0 {
                    sums.iter_mut()
                        .zip(chunk)
                        .for_each(|(sum, &value)| *sum += value);
                }
                self.put(answers, &sums);
            }
            ArenaLaunch::Regenerate {
                message,
                tables: _,
                steps,
                positions,
                leaves,
                domain,
                log_positions,
                queries,
                slabs,
            } => {
                let highs = 1_u64 << (log_positions - log_positions.min(LOW_BITS));
                assert!(slabs.is_power_of_two() && u64::from(slabs) <= highs);
                let c = log_positions as usize;
                let kappa = self.values(steps, c.max(2) as u64 - 1);
                let m = self.values(message, (LANES as u64) << c);
                for (q, x) in self
                    .words(positions, u64::from(queries))
                    .into_iter()
                    .enumerate()
                {
                    if x >= domain {
                        continue;
                    }
                    let mut w = vec![F128::from_raw(u128::from(x))];
                    for l in 1..c {
                        w.push(kappa[l - 1] * (w[l - 1] * w[l - 1] + w[l - 1]));
                    }
                    let at = leaves + q as u64 * LEAF_BYTES;
                    let mut leaf = self.values(at, LANES as u64);
                    for (position, lanes) in m.as_chunks::<LANES>().0.iter().enumerate() {
                        let basis = (0..c)
                            .filter(|&bit| position >> bit & 1 == 1)
                            .fold(F128::from_raw(1), |product, bit| product * w[bit]);
                        leaf.iter_mut()
                            .zip(lanes)
                            .for_each(|(sum, &v)| *sum += v * basis);
                    }
                    self.put(at, &leaf);
                }
            }
            ArenaLaunch::Grind {
                predicate,
                control,
                bound,
                mask,
                nonce_word,
                blocks,
            } => {
                assert!((1..=1024).contains(&blocks) && mask & (mask + 1) == 0);
                let seed: [u64; 25] = self.words(predicate, 25).try_into().unwrap();
                let [cursor, minimum, checks] = self.words(control, 3)[..] else {
                    unreachable!()
                };
                let limit = bound.min(minimum);
                let hit = (cursor..limit).find(|&nonce| {
                    let mut state = seed;
                    state[nonce_word as usize] = nonce;
                    Keccak::new().with_f1600(|permute| permute(&mut state));
                    state[0] & mask == 0
                });
                let reply = match hit {
                    Some(nonce) => [nonce + 1, nonce, checks + nonce - cursor + 1],
                    None => [limit, minimum, checks + limit - cursor],
                };
                self.write(control, &reply);
            }
            ArenaLaunch::Digests {
                nodes,
                nodes_len,
                indices,
                indices_len,
                output,
                first,
                count,
                blocks,
            } => {
                assert_eq!(blocks, blocks_for(count * 4).unwrap());
                let index = self.words(indices, indices_len);
                for (i, &node) in index[first as usize..][..count as usize].iter().enumerate() {
                    if node < nodes_len {
                        self.write(output + 32 * i as u64, &self.words(nodes + 32 * node, 4));
                    }
                }
            }
            ArenaLaunch::BridgeTables { .. }
            | ArenaLaunch::BridgeWeight { .. }
            | ArenaLaunch::ExpandSamples { .. }
            | ArenaLaunch::Affine { .. }
            | ArenaLaunch::Scalar { .. }
            | ArenaLaunch::ScalarReduce { .. } => self.fold(launch),
            ArenaLaunch::GatherOracle { .. }
            | ArenaLaunch::Zero { .. }
            | ArenaLaunch::Scatter { .. }
            | ArenaLaunch::Transpose { .. }
            | ArenaLaunch::Merge { .. }
            | ArenaLaunch::Interleave { .. }
            | ArenaLaunch::SampleWeight { .. } => self.kept(launch),
        }
    }
}
