#![expect(clippy::unwrap_used, reason = "a failed plan fails the test")]

use std::ops::Range;

use super::{NodeDispatch, Plan, PlanError, Schedule, Tree};
use crate::{block_stream::CHUNK_CAP, PipelineResult};

fn shape(tree: &Tree) -> String {
    match tree {
        Tree::Chunk(index) => index.to_string(),
        Tree::Merge(children) => {
            let children: Vec<_> = children.iter().map(shape).collect();
            format!("({})", children.join(" "))
        }
    }
}

fn balanced(chunks: usize, arity: usize) -> String {
    shape(&Tree::balanced(chunks, arity).unwrap())
}

#[derive(Debug, PartialEq)]
enum Dispatch {
    Leaf(Range<usize>),
    Merge(Range<usize>, Vec<Range<usize>>),
}

impl Dispatch {
    fn interval(&self) -> &Range<usize> {
        match self {
            Self::Leaf(interval) | Self::Merge(interval, _) => interval,
        }
    }
}

/// A node program whose output is its interval; it records each dispatch.
#[derive(Default)]
struct Record(Vec<Dispatch>);

impl NodeDispatch<usize, Range<usize>> for Record {
    fn leaf(&mut self, interval: Range<usize>, chunk: usize) -> PipelineResult<Range<usize>> {
        assert_eq!(interval, chunk..chunk + 1);
        self.0.push(Dispatch::Leaf(interval.clone()));
        Ok(interval)
    }

    fn merge(
        &mut self,
        interval: Range<usize>,
        children: Vec<Range<usize>>,
    ) -> PipelineResult<Range<usize>> {
        self.0.push(Dispatch::Merge(interval.clone(), children));
        Ok(interval)
    }
}

/// Queues every leaf in chunk order, proving ready nodes after each leaf or once at the end.
fn dispatches(tree: &Tree, chunks: usize, each_leaf: bool) -> Vec<Dispatch> {
    let mut schedule = Schedule::new(Plan::new(tree, chunks).unwrap());
    let mut record = Record::default();
    for chunk in 0..chunks {
        schedule.queue(chunk, chunk).unwrap();
        if each_leaf {
            schedule.run(&mut record).unwrap();
        }
    }
    schedule.run(&mut record).unwrap();
    assert_eq!(schedule.root().unwrap(), 0..chunks);
    record.0
}

fn planned_merges(tree: &Tree, out: &mut Vec<(Range<usize>, Vec<Range<usize>>)>) -> Range<usize> {
    match tree {
        Tree::Chunk(index) => *index..index + 1,
        Tree::Merge(children) => {
            let children: Vec<_> = children
                .iter()
                .map(|child| planned_merges(child, out))
                .collect();
            let interval = children[0].start..children[children.len() - 1].end;
            out.push((interval.clone(), children));
            interval
        }
    }
}

// keep: (a) a tree needs two to CHUNK_CAP chunks, arity two or more, and adjacent children
#[test]
fn tree_plan_refuses_one_chunk() {
    for chunks in [0, 1, CHUNK_CAP as usize + 1, usize::MAX] {
        assert_eq!(
            Tree::balanced(chunks, 2).err(),
            Some(PlanError::Chunks(chunks))
        );
    }
    for arity in [0, 1] {
        assert_eq!(
            Tree::balanced(4, arity).err(),
            Some(PlanError::Arity(arity))
        );
    }
    assert_eq!(balanced(4, usize::MAX), "(0 1 2 3)");
    for tree in [
        Tree::Merge(vec![Tree::Chunk(1), Tree::Chunk(0)]),
        Tree::Merge(vec![Tree::Chunk(0), Tree::Chunk(2)]),
        Tree::Merge(vec![Tree::Merge(vec![Tree::Chunk(0), Tree::Chunk(1)])]),
        Tree::Chunk(0),
    ] {
        assert_eq!(Plan::new(&tree, 2).err(), Some(PlanError::Shape));
    }
}

// keep: (a) the default tree over two chunks is the single U over both leaves
#[test]
fn tree_plan_two_chunks_is_one_merge() {
    assert_eq!(balanced(2, 2), "(0 1)");
}

// keep: (a) an odd last node moves up unchanged
#[test]
fn tree_plan_three_chunks() {
    assert_eq!(balanced(3, 2), "((0 1) 2)");
}

// keep: (a) the reference block's nine chunks
#[test]
fn tree_plan_nine_chunks() {
    assert_eq!(balanced(9, 2), "((((0 1) (2 3)) ((4 5) (6 7))) 8)");
}

// keep: (a) the arity sets the children per merge
#[test]
fn tree_plan_arity_three_differs_from_arity_two() {
    assert_eq!(balanced(3, 3), "(0 1 2)");
    assert_eq!(balanced(9, 3), "((0 1 2) (3 4 5) (6 7 8))");
    assert_ne!(balanced(3, 3), balanced(3, 2));
    assert_ne!(balanced(9, 3), balanced(9, 2));
}

// keep: (d) arity 2 gives the tree the deleted shell driver's planner built, so roots do not change
#[test]
fn tree_plan_matches_prove_tree_default_shape() {
    for (chunks, arity, expected) in [
        (2, 2, "(0 1)"),
        (3, 2, "((0 1) 2)"),
        (4, 2, "((0 1) (2 3))"),
        (5, 2, "(((0 1) (2 3)) 4)"),
        (9, 2, "((((0 1) (2 3)) ((4 5) (6 7))) 8)"),
        (3, 3, "(0 1 2)"),
        (9, 3, "((0 1 2) (3 4 5) (6 7 8))"),
    ] {
        assert_eq!(balanced(chunks, arity), expected);
    }
    // The shell planner: nodes = [tuple(nodes[i:i+2]) if i + 1 < len(nodes) else nodes[i] ...]
    for chunks in 2..=16 {
        let mut level: Vec<String> = (0..chunks).map(|index| index.to_string()).collect();
        while level.len() > 1 {
            level = level
                .chunks(2)
                .map(|pair| match pair {
                    [left, right] => format!("({left} {right})"),
                    [node] => node.clone(),
                    _ => unreachable!(),
                })
                .collect();
        }
        assert_eq!(balanced(chunks, 2), level[0], "{chunks} chunks");
    }
}

// keep: (e) a merge is proved only after its children, and only from their outputs in order
#[test]
fn node_waits_for_exactly_its_children() {
    for (chunks, arity) in [(5, 2), (9, 2), (9, 3), (16, 4)] {
        let tree = Tree::balanced(chunks, arity).unwrap();
        let mut planned = Vec::new();
        let _ = planned_merges(&tree, &mut planned);
        for each_leaf in [true, false] {
            let dispatches = dispatches(&tree, chunks, each_leaf);
            assert_eq!(dispatches.len(), chunks + planned.len());
            for (position, dispatch) in dispatches.iter().enumerate() {
                let Dispatch::Merge(interval, children) = dispatch else {
                    continue;
                };
                let (_, expected) = planned.iter().find(|(node, _)| node == interval).unwrap();
                assert_eq!(children, expected);
                for child in children {
                    assert!(dispatches[..position]
                        .iter()
                        .any(|earlier| earlier.interval() == child));
                }
            }
        }
    }
    let mut schedule =
        Schedule::<usize, Range<usize>>::new(Plan::new(&Tree::balanced(2, 2).unwrap(), 2).unwrap());
    schedule.queue(0, 0).unwrap();
    assert_eq!(schedule.queue(0, 0), Err(PlanError::Order));
    assert_eq!(schedule.queue(2, 2), Err(PlanError::Order));
}

// keep: (a) in prepared and export mode a merge is proved before a later chunk's leaf
#[test]
fn merge_runs_when_its_last_child_finishes() {
    let tree = Tree::balanced(3, 2).unwrap();
    for each_leaf in [true, false] {
        assert_eq!(
            dispatches(&tree, 3, each_leaf),
            [
                Dispatch::Leaf(0..1),
                Dispatch::Leaf(1..2),
                Dispatch::Merge(0..2, vec![0..1, 1..2]),
                Dispatch::Leaf(2..3),
                Dispatch::Merge(0..3, vec![0..2, 2..3]),
            ]
        );
    }
}

// keep: (a) adaptive budget grouping avoids row and advice overflows while keeping small runs together
#[test]
fn adaptive_grouping_respects_row_and_advice_caps() {
    use super::{ChunkBudget, GroupBudget};

    struct RecordGrouped(Vec<Dispatch>);
    impl NodeDispatch<(), Range<usize>> for RecordGrouped {
        fn leaf(&mut self, interval: Range<usize>, (): ()) -> PipelineResult<Range<usize>> {
            self.0.push(Dispatch::Leaf(interval.clone()));
            Ok(interval)
        }
        fn merge(
            &mut self,
            interval: Range<usize>,
            children: Vec<Range<usize>>,
        ) -> PipelineResult<Range<usize>> {
            self.0.push(Dispatch::Merge(interval.clone(), children));
            Ok(interval)
        }
    }

    let run_plan = |chunks: &[ChunkBudget], budget: GroupBudget| {
        let plan = Plan::grouped(chunks, budget).unwrap();
        let leaves = plan.leaf_count();
        let mut schedule = Schedule::new(plan);
        for index in 0..leaves {
            schedule.queue(index, ()).unwrap();
        }
        let mut record = RecordGrouped(Vec::new());
        schedule.run(&mut record).unwrap();
        assert_eq!(schedule.root().unwrap(), 0..chunks.len());
        record.0
    };

    let budget = GroupBudget {
        advice_cap: 1 << 22,
        row_cap: 1 << 26,
        fixed_advice: 2_048,
        per_child_advice: 1_056,
        fixed_rows: 300_000,
    };
    let heavy = [
        ChunkBudget {
            advice_bytes: 690_000,
            estimated_rows: 29_800_000,
        },
        ChunkBudget {
            advice_bytes: 867_000,
            estimated_rows: 27_400_000,
        },
        ChunkBudget {
            advice_bytes: 860_000,
            estimated_rows: 31_000_000,
        },
        ChunkBudget {
            advice_bytes: 778_000,
            estimated_rows: 17_600_000,
        },
    ];
    assert_eq!(
        run_plan(&heavy, budget),
        [
            Dispatch::Leaf(0..2),
            Dispatch::Leaf(2..4),
            Dispatch::Merge(0..4, vec![0..2, 2..4]),
        ]
    );
    for rows in [&[23; 4][..], &[19, 26, 29, 27, 20], &[23; 8]] {
        let n = rows.len();
        let chunks: Vec<_> = rows
            .iter()
            .map(|&millions| ChunkBudget {
                advice_bytes: 880_000,
                estimated_rows: millions * 1_000_000,
            })
            .collect();
        let intervals: Vec<_> = (0..n).step_by(2).map(|i| i..n.min(i + 2)).collect();
        let mut expected: Vec<_> = intervals.iter().cloned().map(Dispatch::Leaf).collect();
        expected.push(Dispatch::Merge(0..n, intervals));
        assert_eq!(run_plan(&chunks, budget), expected);
    }
    let light = [ChunkBudget {
        advice_bytes: 600_000,
        estimated_rows: 15_000_000,
    }; 4];
    assert_eq!(run_plan(&light, budget), [Dispatch::Leaf(0..4)]);
    let wide_advice = [ChunkBudget {
        advice_bytes: 2_200_000,
        estimated_rows: 5_000_000,
    }; 2];
    assert_eq!(
        run_plan(&wide_advice, budget),
        [
            Dispatch::Leaf(0..1),
            Dispatch::Leaf(1..2),
            Dispatch::Merge(0..2, vec![0..1, 1..2]),
        ]
    );
}
