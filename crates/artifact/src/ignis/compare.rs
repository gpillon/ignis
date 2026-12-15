//! Two `.ignis` models compared object by object (GitHub #963): which objects
//! are the same bytes under the same description in the same part, which
//! differ, and which one side alone holds, grouped by name with its numbers
//! replaced, so that thousands of expert records read as one line.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::Arc;

use super::{read as read_files, Model, ModelName};
use crate::{fail, ArtifactIdentity, Object, Reader, Result};

/// How an object of one model stands to the other's of its name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Difference {
    /// The same description, other bytes.
    Bytes,
    /// Another description: kind, format, layout, shape or size.
    Descriptor,
    /// The same description and bytes, in another part.
    Part,
    /// One side alone holds it.
    OnlyA,
    OnlyB,
}

impl Difference {
    fn name(self) -> &'static str {
        match self {
            Difference::Bytes => "other bytes",
            Difference::Descriptor => "another description",
            Difference::Part => "in another part",
            Difference::OnlyA => "only in a",
            Difference::OnlyB => "only in b",
        }
    }
}

/// The objects of one name pattern that differ in one way.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Group {
    /// The name with every run of digits replaced by `N`.
    pub pattern: String,
    pub difference: Difference,
    pub count: u64,
    /// The first number of each name, as `layers.N`'s layer, in order.
    pub numbers: Vec<u64>,
}

/// What [`compare`] found.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Comparison {
    pub a: ModelName,
    pub b: ModelName,
    /// Each part by name, and whether its hash and identity are the other
    /// side's (`None` when one side alone has it).
    pub parts: Vec<(String, Option<bool>)>,
    pub objects_a: u64,
    pub objects_b: u64,
    /// The objects that are the same, and their bytes.
    pub same: u64,
    pub same_bytes: u64,
    pub groups: Vec<Group>,
}

impl Comparison {
    /// The objects that differ in any way, one side's alone included.
    pub fn differing(&self) -> u64 {
        self.groups.iter().map(|group| group.count).sum()
    }
}

/// `numbers` as ranges: `3-31`, `0-2, 32-39`.
fn ranges(numbers: &[u64]) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut at = 0;
    while at < numbers.len() {
        let mut end = at;
        while end + 1 < numbers.len() && numbers[end + 1] == numbers[end] + 1 {
            end += 1;
        }
        out.push(if end == at { numbers[at].to_string() } else { format!("{}-{}", numbers[at], numbers[end]) });
        at = end + 1;
    }
    out.join(", ")
}

impl std::fmt::Display for Comparison {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "a: {}", self.a)?;
        writeln!(f, "b: {}", self.b)?;
        for (part, same) in &self.parts {
            let said = match same {
                Some(true) => "the same recorded hash",
                Some(false) => "another recorded hash",
                None => "on one side only",
            };
            writeln!(f, "part {part}: {said}")?;
        }
        writeln!(
            f,
            "objects: {} in a, {} in b; {} the same ({} bytes), {} not",
            self.objects_a,
            self.objects_b,
            self.same,
            self.same_bytes,
            self.differing()
        )?;
        for group in &self.groups {
            let numbers = if group.numbers.is_empty() { String::new() } else { format!(" [{}]", ranges(&group.numbers)) };
            writeln!(f, "  {} {}: {}{numbers}", group.count, group.difference.name(), group.pattern)?;
        }
        Ok(())
    }
}

/// `name` with every run of digits replaced by `N`, and its first number.
fn pattern(name: &str) -> (String, Option<u64>) {
    let (mut out, mut first, mut digits) = (String::with_capacity(name.len()), None, String::new());
    for c in name.chars().chain(std::iter::once('\0')) {
        if c.is_ascii_digit() {
            digits.push(c);
            continue;
        }
        if !digits.is_empty() {
            out.push('N');
            first = first.or(digits.parse().ok());
            digits.clear();
        }
        if c != '\0' {
            out.push(c);
        }
    }
    (out, first)
}

/// An object's description without where it is.
fn described(object: &Object) -> Object {
    let mut object = object.clone();
    match &mut object {
        Object::Tensor(t) => t.offset = 0,
        Object::Resource(r) => r.offset = 0,
    }
    object
}

/// The model any of whose files `path` is, every part's objects readable.
fn opened(path: &Path) -> Result<(Arc<Model>, Reader)> {
    let (model, files) = read_files(path)?;
    if model.is_added() {
        return Err(fail(format!("{} holds parts added to a model, and is not one", path.display())));
    }
    if let Some((part, file)) = model.parts().iter().zip(model.missing()).find_map(|(part, missing)| missing.as_ref().map(|file| (part, file))) {
        return Err(fail(format!("the {} part of {} is not all there: {file}", part.name, path.display())));
    }
    let identity = ArtifactIdentity { model_id: model.name().model_id.clone(), weights_id: model.name().weights_id.clone() };
    let reader = model.reader(&files, |_| true, identity, &model.name().hash)?;
    Ok((model, reader))
}

/// Compare the models of the `.ignis` files `a` and `b`, every byte of both.
pub fn compare(a: &Path, b: &Path, progress: &mut dyn FnMut(&str)) -> Result<Comparison> {
    let (model_a, reader_a) = opened(a)?;
    let (model_b, reader_b) = opened(b)?;
    let part_name = |model: &Model, at: usize| model.parts()[at].name.clone();
    let mut theirs: HashMap<&str, (usize, &Object)> = model_b.objects().iter().map(|(part, object)| (object.name(), (*part, object))).collect();
    let mut groups: BTreeMap<(String, Difference), (u64, Vec<u64>)> = BTreeMap::new();
    let mut note = |name: &str, difference: Difference| {
        let (pattern, first) = pattern(name);
        let entry = groups.entry((pattern, difference)).or_default();
        entry.0 += 1;
        entry.1.extend(first);
    };
    let (mut same, mut same_bytes, mut read) = (0u64, 0u64, 0u64);
    for (part, object) in model_a.objects() {
        let name = object.name();
        let Some((other_part, other)) = theirs.remove(name) else {
            note(name, Difference::OnlyA);
            continue;
        };
        let difference = if described(object) != described(other) {
            Some(Difference::Descriptor)
        } else if reader_a.payload_at(object)?.data != reader_b.payload_at(other)?.data {
            Some(Difference::Bytes)
        } else if part_name(&model_a, *part) != part_name(&model_b, other_part) {
            Some(Difference::Part)
        } else {
            None
        };
        match difference {
            Some(difference) => note(name, difference),
            None => {
                same += 1;
                same_bytes += object.bytes();
            }
        }
        let before = read >> 30;
        read += object.bytes();
        if read >> 30 != before && (read >> 30) % 4 == 0 {
            progress(&format!("{} GiB of a compared", read >> 30));
        }
    }
    for (_, object) in model_b.objects() {
        if theirs.remove(object.name()).is_some() {
            note(object.name(), Difference::OnlyB);
        }
    }
    let groups = groups
        .into_iter()
        .map(|((pattern, difference), (count, mut numbers))| {
            numbers.sort_unstable();
            numbers.dedup();
            Group { pattern, difference, count, numbers }
        })
        .collect();
    let mut parts: Vec<(String, Option<bool>)> = Vec::new();
    for part in model_a.parts() {
        let other = model_b.parts().iter().find(|other| other.name == part.name);
        parts.push((part.name.clone(), other.map(|other| (&other.sha256, &other.identity) == (&part.sha256, &part.identity))));
    }
    for part in model_b.parts().iter().filter(|part| !model_a.parts().iter().any(|other| other.name == part.name)) {
        parts.push((part.name.clone(), None));
    }
    Ok(Comparison {
        a: model_a.name().clone(),
        b: model_b.name().clone(),
        parts,
        objects_a: model_a.objects().len() as u64,
        objects_b: model_b.objects().len() as u64,
        same,
        same_bytes,
        groups,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_name_is_its_pattern_and_its_first_number() {
        assert_eq!(pattern("layers.31.mlp.experts.255.down_proj"), ("layers.N.mlp.experts.N.down_proj".into(), Some(31)));
        assert_eq!(pattern("frontend/config.json"), ("frontend/config.json".into(), None));
        assert_eq!(pattern("mtp.layers.0.q_proj"), ("mtp.layers.N.q_proj".into(), Some(0)));
        assert_eq!(ranges(&[0, 1, 2, 5, 7, 8]), "0-2, 5, 7-8");
        assert_eq!(ranges(&[]), "");
    }
}
