//! Many continuations open the same committed rows at different positions.
use super::*;
use std::collections::HashMap;

#[derive(Default)]
struct Blocks {
    data: Vec<String>,
    indices: HashMap<String, usize>,
}

impl Blocks {
    fn intern(&mut self, value: &mut Value, offset: usize) {
        const WIDTH: usize = 512; // hex digits
        let Some(s) = value.as_str().filter(|s| s.len() >= WIDTH) else {
            return;
        };
        let mut indices = vec![];
        let mut at = 0;
        while at < s.len() {
            let end = (at + WIDTH - (2 * offset + at) % WIDTH).min(s.len());
            let block = &s[at..end];
            let index = *self.indices.entry(block.to_owned()).or_insert_with(|| {
                self.data.push(block.to_owned());
                self.data.len() - 1
            });
            indices.push(index);
            at = end;
        }
        assert!(
            indices
                .iter()
                .map(|&i| self.data[i].as_str())
                .collect::<String>()
                == s
        );
        *value = json!({"blocks":indices});
    }
}

pub(super) fn pack(cases: &mut [Value], run: &Run) {
    let (base, mutants) = cases.split_first_mut().unwrap();
    let mut pool = Blocks::default();
    let mut points = vec![];
    let mut point_ids = HashMap::new();
    let mut first = run.opening;
    for (k, v) in &run.dump {
        if k.name == "whir.leaves" {
            break;
        }
        if let Item::Absorb { bytes, .. } = v {
            if k.stage == "open" {
                first += bytes.len()
            }
        }
    }
    for case in mutants {
        if case["op"] == "standalone" {
            continue;
        }
        if let Some(wire) = case["input"].get_mut("wire") {
            let at = wire["at"].as_u64().unwrap() as usize;
            pool.intern(&mut wire["insert"], at.wrapping_sub(first) % 256);
        }
        for change in case["rust"]["value"]["replace"].as_array_mut().unwrap() {
            match change["name"].as_str().unwrap() {
                "whir.leaves" | "whir.siblings" => pool.intern(&mut change["value"], 0),
                "opening" => {
                    let point = change["value"]["point"].take();
                    let index = *point_ids.entry(point.clone()).or_insert_with(|| {
                        points.push(point);
                        points.len() - 1
                    });
                    change["value"]["point"] = json!(index);
                }
                _ => {}
            }
        }
    }
    base["input"]["blocks"] = json!(pool.data);
    base["input"]["points"] = json!(points);
}
