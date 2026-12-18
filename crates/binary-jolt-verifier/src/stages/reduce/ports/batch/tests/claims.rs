use super::*;
use crate::points::equality_table;
use crate::stages::link::keccak::RoutedClaims;
use crate::stages::reduce::cycles::family::{FamilyClaims, TensorClaim};
use crate::stages::reduce::ports::{EndpointField, SegmentWeights};
use binary_jolt_arith::family::segments::Rect;

fn claim(value: u128) -> TensorClaim {
    TensorClaim {
        reads: Vec::new(),
        value: F128::from_raw(value),
    }
}

// keep: (e) port claims join their kind's prefix claims, which then register once each in key order; a port group without its prefix rejects
#[test]
fn port_claims_complete_keccak_and_xbigint_groups_in_order() {
    let ports = PortClaims {
        keccak: vec![claim(20), claim(21)],
        bigint: vec![claim(60)],
        ..PortClaims::default()
    };
    let keccak = RoutedClaims {
        claims: vec![claim(2)],
        ram: Vec::new(),
        deferred_ports: Vec::new(),
    };
    let (keccak, bigint) = ports
        .clone()
        .join(Some(keccak), Some(vec![claim(6)]))
        .unwrap();
    let mut claims = FamilyClaims::default();
    claims.extend_bigint(bigint.unwrap()).unwrap();
    claims.extend_keccak(keccak.unwrap()).unwrap();
    let values: Vec<_> = claims.ordered().iter().map(|claim| claim.value).collect();
    assert_eq!(values, [2, 20, 21, 6, 60].map(F128::from_raw));
    assert!(ports.join(None, Some(vec![claim(6)])).is_err());
}

/// Rectangles stacked by row in one 64-column sheet, each spanning its
/// segment's weight cube times the record coordinates.
fn stacked(segments: usize, fields: &[EndpointField], records: usize) -> Vec<Rect> {
    let mut variables = vec![0; segments];
    for read in fields.iter().flat_map(|field| &field.reads) {
        let columns = read.weights.values().count();
        variables[read.segment] = columns.next_power_of_two().ilog2() as usize + records;
    }
    let mut row = 0;
    (variables.into_iter())
        .map(|size| {
            let log_columns = size.min(6) as u32;
            let rect = Rect {
                column: 0,
                row,
                log_columns,
                log_rows: size as u32 - log_columns,
            };
            row += 1 << rect.log_rows;
            rect
        })
        .collect()
}

// keep: (c) each port tensor claim, summed over its rectangles' cells, equals its field
// evaluated directly on its segments
#[test]
fn port_tensor_claims_match_direct_segment_evaluation() {
    let families = mixed();
    let fields = fields(&families, true);
    let draws = draws(&families, fields);
    let points = points(4);
    let mut random = random_fields(5);
    for (geometry, draws) in families.iter().zip(&draws) {
        let family = &geometry.family;
        let lane: Vec<_> = random.by_ref().take(family.lane_bits()).collect();
        let record: Vec<_> = random.by_ref().take(family.records).collect();
        let reads = PortReads::compile(family, &points, &lane, Some(&draws.mirror)).unwrap();
        let sent = family.endpoint(&reads, &points, &lane).unwrap();
        let segments = 1 + sent
            .iter()
            .flat_map(|f| &f.reads)
            .map(|r| r.segment)
            .max()
            .unwrap();
        let rects = stacked(segments, &sent, family.records);
        let rows = rects
            .iter()
            .map(|rect| rect.row + (1 << rect.log_rows))
            .max()
            .unwrap();
        let sheet: Vec<F128> = random.by_ref().take(64 * rows as usize).collect();
        let cell = |(column, row): (usize, u64)| sheet[row as usize * 64 + column];
        let eq = equality_table(&record).unwrap();
        let values: Vec<_> = (sent.iter())
            .map(|field| {
                let mut value = F128::zero();
                for read in &field.reads {
                    let rect = rects[read.segment];
                    let weights: Vec<_> = read.weights.values().collect();
                    let low = weights.len().next_power_of_two().ilog2();
                    for (g, &eq_g) in eq.iter().enumerate() {
                        for (i, &weight) in weights.iter().enumerate() {
                            let x = (i as u64) | ((g as u64) << low);
                            value += weight * eq_g * cell(rect.cell(x));
                        }
                    }
                }
                value
            })
            .collect();
        let geometry = PortGeometry {
            id: geometry.id,
            family: family.clone(),
            rects,
        };
        let endpoint = PortEndpoint {
            fields: sent,
            values: values.clone(),
            record,
        };
        let claims = tensor_claims(&geometry, endpoint).unwrap();
        assert_ne!(claims.len(), 0);
        assert_eq!(claims.len(), values.len());
        for claim in &claims {
            let mut sum = F128::zero();
            for read in &claim.reads {
                let rect = read.rect;
                for row in rect.row..rect.row + (1 << rect.log_rows) {
                    for column in rect.column..rect.column + (1 << rect.log_columns) {
                        sum += read.lifted_at_cell(column, row) * cell((column, row));
                    }
                }
            }
            assert_eq!(sum, claim.value, "family {}", geometry.id);
        }
    }
}

// keep: (e) a word read whose record point is one coordinate long or short, or whose rectangle is one row bit tall, leaves its rectangle
#[test]
fn tensor_claims_reject_a_word_read_outside_its_rectangle() {
    let families = mixed();
    let draws = draws(&families, fields(&families, true));
    let points = points(4);
    let mut random = random_fields(7);
    let family = &families[0].family;
    let lane: Vec<_> = random.by_ref().take(family.lane_bits()).collect();
    let record: Vec<_> = random.by_ref().take(family.records).collect();
    let reads = PortReads::compile(family, &points, &lane, Some(&draws[0].mirror)).unwrap();
    let sent = family.endpoint(&reads, &points, &lane).unwrap();
    let segments = 1 + sent
        .iter()
        .flat_map(|f| &f.reads)
        .map(|r| r.segment)
        .max()
        .unwrap();
    let rects = stacked(segments, &sent, family.records);
    let words: Vec<_> = (sent.into_iter())
        .filter(|field| {
            (field.reads.iter()).all(|read| matches!(read.weights, SegmentWeights::Words { .. }))
        })
        .collect();
    let word = words[0].reads[0].segment;
    let claims = |rects: Vec<Rect>, record: Vec<F128>| {
        let geometry = PortGeometry {
            id: families[0].id,
            family: family.clone(),
            rects,
        };
        let values = vec![F128::zero(); words.len()];
        tensor_claims(
            &geometry,
            PortEndpoint {
                fields: words.clone(),
                values,
                record,
            },
        )
    };
    assert_eq!(
        claims(rects.clone(), record.clone()).unwrap().len(),
        words.len()
    );
    let mut taller = rects.clone();
    taller[word].log_rows += 1;
    let longer = [record.as_slice(), &[F128::from_raw(1)]].concat();
    let shorter = record[1..].to_vec();
    for (rects, record) in [(rects.clone(), longer), (rects, shorter), (taller, record)] {
        let error = claims(rects, record).err().map(|error| error.to_string());
        let expected = "port family geometry: a segment read outside its rectangle";
        assert_eq!(error.as_deref(), Some(expected));
    }
}

// keep: (c) hosted port producers place unequal batch suffixes across column, cycle, and sheet bits
#[test]
fn randomized_mixed_port_terminals() {
    use crate::admission::descriptor::rows;
    use crate::admission::{Admission, DescriptorPolicy, Dimensions};
    use crate::stages::reduce::cycles::family::tests::check_producer_terminal;
    use crate::stages::reduce::ports::reads::PortTables;

    let configuration = Configuration::RV64I
        .with(Addon::Xkeccak)
        .with(Addon::Xbigint);
    let descriptor = rows::fixture(configuration, 1).unwrap();
    let admission = Admission::admit(DescriptorPolicy::release(), &descriptor.encode()).unwrap();
    let row = admission.resolve_row(&descriptor.digest()).unwrap();
    let sponge = RamPortPlan::keccak_family(KeccakPartition::Sponge);
    let plan = RamPortPlan::of_configuration(configuration, &[(sponge, 4), (1536, 2)]).unwrap();
    let log_t = 6;
    row.validate_dimensions(Dimensions {
        trace_bits: log_t as u8,
        ram_bits: 8,
        bytecode_bits: 4,
    })
    .unwrap();
    for seed in 1..=6 {
        let mut random = random_fields(0x5c52 + seed);
        let mut families = mixed();
        let mut next_row = 0u64;
        for geometry in &mut families {
            for (segment, prefix) in segment_variables(&geometry.family) {
                let prefix = prefix.unwrap();
                let size = prefix + geometry.family.records;
                let width = if prefix >= 11 {
                    4
                } else {
                    6 + (random.next().unwrap().to_raw() as usize & 1)
                };
                let log_columns = if prefix < 4 { size } else { size.min(width) } as u32;
                let log_rows = size as u32 - log_columns;
                next_row = next_row.next_multiple_of(1 << log_rows);
                let rect = Rect {
                    column: 0,
                    row: next_row,
                    log_columns,
                    log_rows,
                };
                next_row += 1 << log_rows;
                geometry
                    .rects
                    .resize(geometry.rects.len().max(segment + 1), rect);
                geometry.rects[segment] = rect;
            }
        }
        let admitted = PortFamilies::new(families, (&plan, &[3, 1]), true, (log_t, 8)).unwrap();
        let batch: Vec<_> = random.by_ref().take(8).collect();
        let points = points(seed);
        let draws = draws(admitted.families(), admitted.fields());
        let mut tables = PortTables::default();
        let mut cells = Vec::new();
        let mut endpoints = Vec::new();
        for ((geometry, plan), (endpoint, draws)) in admitted
            .families()
            .iter()
            .zip(admitted.plans())
            .zip(admitted.endpoint_plans().iter().zip(&draws))
        {
            let family = &geometry.family;
            let suffix = family.lane_bits() + family.records;
            let (lane, record) = batch[batch.len() - suffix..].split_at(family.lane_bits());
            let reads = plan
                .reads
                .bind(
                    family,
                    &points,
                    lane,
                    Some(&draws.mirror),
                    (&mut tables, suffix),
                )
                .unwrap();
            let fields = family.endpoint_with_groups(&reads, Some(endpoint)).unwrap();
            let eq = equality_table(record).unwrap();
            let mut splits = Vec::new();
            let mut reaches_sheet = false;
            for field in &fields {
                let mut opened = Vec::new();
                for read in &field.reads {
                    let rect = geometry.rects[read.segment];
                    let prefix = read.weights.values().count().next_power_of_two().ilog2();
                    splits.push((
                        rect.log_columns.saturating_sub(prefix),
                        prefix.saturating_sub(rect.log_columns),
                    ));
                    reaches_sheet |= prefix as usize > rect.log_columns as usize + log_t;
                    for (vertex, weight) in read.weights.values().enumerate() {
                        for (rank, &eq) in eq.iter().enumerate() {
                            let (column, row) = rect.cell((vertex | rank << prefix) as u64);
                            opened.push((column, row, weight * eq));
                        }
                    }
                }
                cells.push(opened);
            }
            if geometry.id == 512 {
                assert!(reaches_sheet);
                assert!(splits.iter().any(|&(columns, _)| columns > 0));
                assert!(splits.iter().any(|&(columns, _)| columns == 0));
            }
            endpoints.push(PortEndpoint {
                values: vec![F128::zero(); fields.len()],
                fields,
                record: record.to_vec(),
            });
        }
        let claims = PortClaims::new(admitted.families(), endpoints).unwrap();
        let log_sheets = (next_row.next_power_of_two().ilog2() as usize) - log_t;
        assert!(log_sheets > 0);
        check_producer_terminal(
            [claims.keccak, claims.bigint].concat(),
            cells,
            (log_t, log_sheets, 0),
            seed as u64,
        );
    }
}

// keep: (c) word and pointer claims exclude the public suffix of each port record cube
#[test]
fn port_word_pieces_match_dense_rank_weights() {
    use crate::stages::reduce::ports::{straddle_family, SegmentRead};
    use binary_jolt_arith::family::capacity::spans;
    use binary_jolt_arith::family::segments::Placement;
    use binary_jolt_arith::straddle::Family;
    use std::sync::Arc;

    for capacity in [1u32, 13, 28, 511] {
        let records = (capacity - 1).bit_width() as usize;
        let mut bigint = mulmod_family(records, 1);
        bigint.selector = Selector::Tiles(TileTable::with_capacity(0, 1, capacity).unwrap());
        let ram = Layout::new(1, 8, 0x7fff_8000).unwrap();
        let straddles = Family::ALL.map(|kind| {
            let family = straddle_family(
                kind,
                records,
                PointerLayout::affine(6, 2).unwrap(),
                PointerLayout::affine(8, 2).unwrap(),
                &ram,
                TileTable::scalar_fixture(kind, 1, capacity),
            )
            .unwrap();
            (kind.ram_port_id(), family)
        });
        for (id, family) in std::iter::once((1536, bigint)).chain(straddles) {
            let mut variables: Vec<_> = segment_variables(&family).collect();
            variables.sort_unstable();
            let logs = variables
                .into_iter()
                .flat_map(|(_, width)| {
                    spans(u64::from(capacity)).map(move |log| log + width.unwrap() as u32)
                })
                .collect::<Vec<_>>();
            let placement = Placement::new(&ram, 12, &logs).unwrap();
            let (segment, weights) = if let Some((_, word)) = family.segments.words.first() {
                (
                    word.segment,
                    SegmentWeights::Words {
                        bits: Arc::new(random_fields(5).take(64).collect()),
                        lanes: Arc::new(random_fields(7).take(1 << word.lane_bits).collect()),
                    },
                )
            } else {
                assert_eq!(
                    family.lowering.straddle_family(),
                    Some(Family::StraddleLoad)
                );
                let block = &family.segments.cycle.blocks[0];
                (
                    block.segment,
                    SegmentWeights::Columns(random_fields(5).take(block.columns.len()).collect()),
                )
            };
            let columns = weights.values().collect::<Vec<_>>();
            let read = SegmentRead { segment, weights };
            let record = random_fields(11).take(records).collect::<Vec<_>>();
            let eq = equality_table(&record).unwrap();
            let endpoint = PortEndpoint {
                fields: vec![EndpointField {
                    reads: vec![read],
                    functionals: Vec::new(),
                    deferred: None,
                }],
                values: vec![F128::zero()],
                record,
            };
            let geometry = PortGeometry {
                id,
                family,
                rects: placement.rects().to_vec(),
            };
            let claims = tensor_claims(&geometry, endpoint).unwrap();
            assert_eq!(claims.len(), 1);
            let mut rank = 0;
            assert_eq!(claims[0].reads.len(), capacity.count_ones() as usize);
            for (read, log) in claims[0].reads.iter().zip(spans(u64::from(capacity))) {
                for local in 0..1 << log {
                    for (i, &column) in columns.iter().enumerate() {
                        let (x, y) = read.rect.cell((local * columns.len() + i) as u64);
                        assert_eq!(read.lifted_at_cell(x, y), column * eq[rank]);
                    }
                    rank += 1;
                }
            }
            assert_eq!(rank, capacity as usize);
            if id == 1536 {
                let cycle = &geometry.family.cycle;
                let mut weights = vec![F128::zero(); cycle.aux_columns()];
                weights[cycle.chunks()[0].columns.start] = F128::from_raw(1);
                let check = |record: Vec<F128>| {
                    let dense = equality_table(&record).unwrap();
                    let endpoint = PortEndpoint {
                        fields: vec![EndpointField {
                            reads: vec![SegmentRead {
                                segment: 1,
                                weights: SegmentWeights::Columns(weights.clone()),
                            }],
                            functionals: Vec::new(),
                            deferred: None,
                        }],
                        values: vec![F128::from_raw(1)],
                        record,
                    };
                    let claims = tensor_claims(&geometry, endpoint).unwrap();
                    assert_eq!(
                        claims[0].value,
                        dense[..capacity as usize].iter().copied().sum::<F128>()
                    );
                };
                check(random_fields(11).take(records).collect());
                if capacity == 13 {
                    check([1, 0, 1, 1].map(F128::from_raw).to_vec());
                }
            }
        }
    }
}
