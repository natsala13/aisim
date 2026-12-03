// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub(super) fn folded<'a>(names: impl Iterator<Item = &'a String>) -> Vec<String> {
    names
        .map(|s| s.to_ascii_lowercase())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// On 0.31 NIXL takes one name per distinct static attention class. The GPU
/// runner uses the same layer getter unless FastPrefill substitutes a wrapper.
/// Cacheless attention layers are absent from the GPU cache groups.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
pub(super) struct ClassCount {
    // The previous writer used the greater of the dotted class count and physical name count.
    pub count: usize,
    // Older records already distinguished complete static coverage from partial GPU groups.
    pub complete: bool,
    // The preceding compact writer retained only distinct dotted class paths.
    // With no group strings left, that count has no verified upper bound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upper_bound: Option<usize>,
}

impl ClassCount {
    pub fn exact(self) -> bool {
        self.upper_bound == Some(self.count)
    }

    /// For each observed inventory, constrain the extra classes selecting
    /// absent names (maximum) and present names (minimum).
    pub fn possible_wires(
        self,
        names: &[String],
        limits: &BTreeMap<Vec<usize>, (usize, usize)>,
        budget: &mut usize,
    ) -> Option<Vec<String>> {
        let maximum = self.upper_bound?;
        if names.is_empty() || maximum.saturating_sub(self.count) >= 256 {
            return None;
        }
        let mut remaining = *budget;
        let mut wires = Vec::new();
        for count in self.count..=maximum {
            let extra = count.checked_sub(names.len())?;
            if extra > remaining {
                return None;
            }
            let mut assignments = vec![0; extra];
            loop {
                remaining = remaining.checked_sub(1 + limits.len().saturating_mul(extra))?;
                if limits
                    .iter()
                    .all(|(ids, &(maximum_missing, minimum_present))| {
                        let missing = assignments
                            .iter()
                            .filter(|id| ids.binary_search(id).is_ok())
                            .count();
                        missing <= maximum_missing && extra - missing >= minimum_present
                    })
                {
                    let mut ids = assignments.iter().peekable();
                    let mut wire = String::new();
                    for (i, name) in names.iter().enumerate() {
                        let mut copies = 1;
                        while ids.next_if_eq(&&i).is_some() {
                            copies += 1;
                        }
                        for _ in 0..copies {
                            remaining = remaining.checked_sub(name.len() + 1)?;
                            if !wire.is_empty() {
                                wire.push(',');
                            }
                            wire.push_str(name);
                        }
                    }
                    wires.push(wire);
                }
                let Some(i) = assignments.iter().rposition(|&j| j + 1 < names.len()) else {
                    break;
                };
                if wires.len() >= 256 {
                    return None;
                }
                let next = assignments[i] + 1;
                assignments[i..].fill(next);
            }
        }
        *budget = remaining;
        Some(wires)
    }
}

/// All static layers are represented. The observer retains the display-name union
/// and dotted classes per GPU group, without assigning each name to a class.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
pub(super) struct ClassGroups {
    pub groups: usize,
    pub minimum: usize,
    pub maximum: usize,
}

/// Bounds on distinct names that NIXL selects from the physical display-name union.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
pub(super) struct SelectedNames {
    pub minimum_observed: usize,
    pub maximum_unobserved: usize,
    // Older snapshots retain only the two name bounds above. Preserve their
    // projection when rechecking a source-bound worker digest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class_bounds: Option<SelectedClasses>,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Deserialize, Serialize)]
pub(super) struct SelectedClasses {
    pub minimum_observed: usize,
    pub maximum_unobserved: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct PhysicalSelection<'a> {
    pub names: &'a [String],
    pub selected: SelectedNames,
    pub classes: (usize, usize),
    pub groups: Option<usize>,
}

impl PhysicalSelection<'_> {
    pub fn minimum_observed_classes(&self) -> usize {
        self.selected
            .class_bounds
            .map_or(0, |c| c.minimum_observed)
            .max(
                self.classes
                    .0
                    .saturating_sub(self.selected.maximum_unobserved),
            )
            .max(self.selected.minimum_observed)
    }

    /// Every observed name absent from the selection uses a GPU group slot.
    /// The remaining groups can account for singleton class registrations.
    pub fn maximum_classes_with(&self, distinct_observed: usize) -> usize {
        self.groups.map_or(self.classes.1, |groups| {
            groups
                .saturating_sub(self.names.len() - distinct_observed)
                .saturating_add(self.selected.maximum_unobserved)
                .min(self.classes.1)
        })
    }

    fn accepts_counts(self, count: usize, seen: usize, missing: usize, distinct: bool) -> bool {
        let observed_classes = self.minimum_observed_classes();
        let maximum = self.maximum_classes_with(seen);
        if seen < self.selected.minimum_observed || missing > self.selected.maximum_unobserved {
            return false;
        }
        if distinct {
            // Each missing distinct name needs a class of its own; extra classes
            // may repeat any retained name before 0.32/0.33 deduplicate the set.
            let classes = count
                .max(self.classes.0)
                .max(observed_classes.saturating_add(missing));
            classes <= maximum && (seen > 0 || classes <= self.selected.maximum_unobserved)
        } else {
            count >= self.classes.0 && count <= maximum && count - missing >= observed_classes
        }
    }

    fn requires_observed_name(&self) -> bool {
        self.selected.minimum_observed > 0 || self.classes.0 > self.selected.maximum_unobserved
    }

    fn requires_observed_end(&self) -> bool {
        self.requires_observed_name() && self.selected.maximum_unobserved <= 1
    }

    fn name_count(self, distinct: bool) -> (usize, usize) {
        if distinct {
            (
                self.selected.minimum_observed.max(1),
                self.classes.1.min(
                    self.names
                        .len()
                        .saturating_add(self.selected.maximum_unobserved),
                ),
            )
        } else {
            self.classes
        }
    }

    /// Match a concrete registration against sorted, nonempty literal names.
    fn matches_wire(self, wire: &str, distinct: bool, budget: &mut usize) -> Option<bool> {
        let (_, maximum) = self.name_count(distinct);
        let mut pending = vec![(wire, "", 0usize, 0usize, 0usize)];
        while let Some((remaining, previous, count, seen, missing)) = pending.pop() {
            for end in remaining
                .match_indices(',')
                .map(|(i, _)| i)
                .chain(std::iter::once(remaining.len()))
            {
                *budget = budget.checked_sub(end + 1)?;
                let name = &remaining[..end];
                if name.is_empty() || name < previous || distinct && name == previous {
                    continue;
                }
                let known = self
                    .names
                    .binary_search_by(|n| n.as_str().cmp(name))
                    .is_ok();
                let missing = missing + usize::from(!known);
                let count = count + 1;
                if missing > self.selected.maximum_unobserved || count > maximum {
                    continue;
                }
                let seen = seen + usize::from(known && previous != name);
                if end == remaining.len() {
                    if self.accepts_counts(count, seen, missing, distinct) {
                        return Some(true);
                    }
                } else if count < maximum {
                    pending.push((&remaining[end + 1..], name, count, seen, missing));
                }
            }
        }
        Some(false)
    }

    /// With at most two classes, the part beside a retained end is one literal
    /// name. Its lexical order must agree with the ends fixed by the other workers.
    fn permits_sorted_ends(&self, first: &str, last: &str, budget: &mut usize) -> Option<bool> {
        if self.classes.1 > 2 || !self.requires_observed_end() {
            return Some(true);
        }
        for name in self.names {
            *budget = budget.checked_sub(name.len() + first.len() + last.len() + 1)?;
            if extend_end(first, name, true).is_some() {
                let rest = first
                    .strip_prefix(name)
                    .and_then(|tail| tail.strip_prefix(','));
                // When the other name starts inside a longer measured prefix,
                // appending more components cannot change an earlier differing byte.
                if rest.is_none_or(|start| {
                    start >= name.as_str()
                        || name
                            .strip_prefix(start)
                            .and_then(|tail| tail.bytes().next())
                            .is_some_and(|byte| byte <= b',')
                }) {
                    return Some(true);
                }
            }
            if extend_end(last, name, false).is_none() {
                continue;
            }
            if first.is_empty()
                || first < name.as_str()
                    && name
                        .strip_prefix(first)
                        .is_none_or(|tail| tail.as_bytes()[0] >= b',')
            {
                return Some(true);
            }
            // Extending the prefix would exceed this suffix. The preceding
            // name must end at or inside the prefix, with both ends still intact.
            for cut in first
                .match_indices(',')
                .map(|(i, _)| i)
                .chain(std::iter::once(first.len()))
            {
                let other = &first[..cut];
                *budget = budget.checked_sub(cut + name.len() + 1)?;
                if !other.is_empty() && other <= name.as_str() {
                    let wire = format!("{other},{name}");
                    if extend_end(first, &wire, true) == Some(wire.as_str())
                        && extend_end(last, &wire, false) == Some(wire.as_str())
                    {
                        return Some(true);
                    }
                }
            }
        }
        Some(false)
    }
}

impl ClassGroups {
    pub fn observed(rank: &Value, names: &[String]) -> Option<(Self, SelectedNames)> {
        if names.is_empty()
            || rank
                .pointer("/resolved_config/cache_config/kv_sharing_fast_prefill")?
                .as_bool()?
        {
            return None;
        }
        let context = rank
            .pointer("/resolved_config/compilation_config/static_forward_context")?
            .as_object()?;
        // The observer initially stores these fields inside cache, then moves them
        // to top-level for its indexed record. Either form can retain the full roster.
        let nested = &rank["cache"]["attention_groups"];
        let top = &rank["attention_groups"];
        let nested_names = &rank["cache"]["attention_backends"];
        if !nested.is_null() && !top.is_null() && nested != top
            || !nested_names.is_null() && super::Worker::names(nested_names) != names
        {
            return None;
        }
        let groups = top.as_array().or_else(|| nested.as_array())?;
        let mut layers = BTreeMap::new();
        let mut classes = BTreeMap::<_, (usize, usize)>::new();
        let mut unidentified = 0;
        let mut multilayer = 0;
        let mut unidentified_multilayer = 0;
        for group in groups {
            let id = group["kv_cache_group_id"].as_u64()?;
            let group_layers = group["layer_names"].as_array()?;
            if group_layers.is_empty() {
                return None;
            }
            for layer in group_layers {
                let layer = layer.as_str().filter(|s| super::known(s))?;
                if layers.insert(layer, id).is_some() {
                    return None;
                }
            }
            let class = group["backend_class"].as_str().filter(|s| s.contains('.'));
            let multi = usize::from(group_layers.len() > 1);
            multilayer += multi;
            if let Some(class) = class {
                let (groups, multi_groups) = classes.entry(class).or_default();
                *groups += 1;
                *multi_groups += multi;
            } else {
                unidentified += 1;
                unidentified_multilayer += multi;
            }
        }
        for path in ["/cache/groups", "/raw_cache_config/groups"] {
            if let Some(groups) = rank.pointer(path) {
                let mut physical = BTreeMap::new();
                for (id, group) in groups.as_array()?.iter().enumerate() {
                    for layer in group["layer_names"].as_array()? {
                        if physical.insert(layer.as_str()?, id as u64).is_some() {
                            return None;
                        }
                    }
                }
                if physical != layers {
                    return None;
                }
            }
        }
        if context.len() != layers.len() || layers.keys().any(|name| !context.contains_key(*name)) {
            return None;
        }
        // The worker keys classes by (module, qualname). The observer joined those two
        // strings with a dot, so repeated paths can hide different importable classes.
        let minimum = classes.len().max(1);
        // GPU groups follow the allocated cache order. NIXL walks local static layers.
        // A multi-layer group can therefore report a different same-tuple class object.
        // An independently keyed single-layer class still selects an observed name.
        let mut stable = 0usize;
        let mut upper = unidentified;
        let mut unobserved = unidentified_multilayer;
        for (path, (count, multi)) in classes {
            let splits = path.bytes().filter(|&c| c == b'.').count();
            upper += count.min(splits);
            // KV specs and query head counts can split one class tuple across GPU groups.
            unobserved += multi.min(splits);
            stable += usize::from(multi == 0);
        }
        // An unidentified multilayer group can overwrite one singleton-only tuple.
        stable = stable
            .saturating_sub(unidentified_multilayer)
            .max(usize::from(multilayer == 0));
        (names.len() <= groups.len() && minimum <= upper).then(|| {
            let minimum_observed = names
                .len()
                .saturating_sub(groups.len() - minimum)
                .saturating_sub(multilayer)
                .max(usize::from(stable > 0));
            let maximum_unobserved = multilayer.min(upper - minimum_observed);
            let unobserved = unobserved.min(upper - stable);
            let class_bounds = (unobserved < maximum_unobserved
                || stable > minimum_observed.max(minimum.saturating_sub(maximum_unobserved))
                || names.len().saturating_sub(groups.len() - stable) > minimum_observed)
                .then_some(SelectedClasses {
                    minimum_observed: stable,
                    maximum_unobserved: unobserved,
                });
            (
                Self {
                    groups: groups.len(),
                    minimum,
                    maximum: upper,
                },
                SelectedNames {
                    minimum_observed,
                    maximum_unobserved,
                    class_bounds,
                },
            )
        })
    }

    // Previous writers assumed that every reported display name survived the
    // dictionary keyed by backend.full_cls_name(). Keep their projection reproducible.
    pub fn former_count(self, names: usize) -> Option<ClassCount> {
        let count = self.minimum.max(names);
        (count <= self.maximum).then_some(ClassCount {
            count,
            complete: true,
            upper_bound: Some(self.maximum),
        })
    }
}

/// The oldest anonymous projection retained only the union of several workers' folded names.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct Key<'a> {
    pub names: &'a [String],
    pub exact: bool,
    // A former anonymous union or repeated physical class can lose display names.
    pub minimum_names: Option<usize>,
    // None uses the distinct-name rule of 0.32 and 0.33.
    pub classes: Option<ClassCount>,
    pub physical: Option<PhysicalSelection<'a>>,
}

impl Key<'_> {
    fn accepts_count(&self, count: usize, distinct_names: usize) -> bool {
        self.physical
            .is_none_or(|p| p.accepts_counts(count, distinct_names, 0, self.classes.is_none()))
    }

    pub fn fixed(&self) -> bool {
        self.exact
            && self.minimum_names.is_none()
            && self
                .classes
                .is_none_or(|n| n.exact() && (n.count == self.names.len() || self.names.len() == 1))
    }

    /// Small former compact lists still have a finite set of possible original
    /// strings. Every mandatory folded name contributed at least one spelling.
    fn case_wires(&self, budget: &mut usize) -> Option<Vec<String>> {
        if self.exact || self.minimum_names.is_some() || self.classes.is_some() {
            return None;
        }
        if self.names.iter().map(|n| n.len() + 1).sum::<usize>() > *budget {
            return None;
        }
        let mut possibilities = 1usize;
        let mut spellings = Vec::new();
        for name in self.names {
            let letters = name.bytes().filter(u8::is_ascii_alphabetic).count();
            // Four letters alone admit 65,535 nonempty subsets of spellings.
            if letters >= 4 || name.len() > *budget {
                return None;
            }
            let variants = 1usize << letters;
            possibilities = possibilities.checked_mul((1 << variants) - 1)?;
            if possibilities > 256 {
                return None;
            }
            let mut group = vec![name.to_ascii_lowercase().into_bytes()];
            for i in 0..name.len() {
                if name.as_bytes()[i].is_ascii_alphabetic() {
                    for id in 0..group.len() {
                        let mut variant = group[id].clone();
                        variant[i].make_ascii_uppercase();
                        group.push(variant);
                    }
                }
            }
            spellings.push(
                group
                    .into_iter()
                    .map(|v| String::from_utf8(v).unwrap())
                    .collect::<Vec<_>>(),
            );
        }
        let mut remaining = *budget;
        let mut wires = Vec::with_capacity(possibilities);
        for mut choice in 0..possibilities {
            let mut names = Vec::new();
            for group in &spellings {
                let members = (1 << group.len()) - 1;
                let mask = (choice % members) + 1;
                choice /= members;
                for (i, name) in group.iter().enumerate() {
                    if mask & (1 << i) != 0 {
                        remaining = remaining.checked_sub(name.len() + 1)?;
                        names.push(name.as_str());
                    }
                }
            }
            names.sort_unstable();
            wires.push(names.join(","));
        }
        *budget = remaining;
        Some(wires)
    }

    /// Enumerate assignments of extra classes to the observed names when the
    /// complete count is known. Keep bulky or incomplete captures symbolic.
    pub fn possible_wires(&self, budget: &mut usize) -> Option<Vec<String>> {
        if let Some(minimum) = self.minimum_names {
            if !self.exact
                || self.names.len() > 8
                || self.names.iter().map(|n| n.len() + 1).sum::<usize>() > *budget
            {
                return None;
            }
            let mut remaining = *budget;
            let mut wires = BTreeSet::new();
            for mask in 1usize..(1 << self.names.len()) {
                if (mask.count_ones() as usize) < minimum {
                    continue;
                }
                let names: Vec<_> = self
                    .names
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| mask & (1 << i) != 0)
                    .map(|(_, n)| n.clone())
                    .collect();
                let (min, max) = match self.classes {
                    Some(c) => (c.count.max(names.len()), c.upper_bound?),
                    None => (names.len(), names.len()),
                };
                if max.saturating_sub(min) >= 256 {
                    return None;
                }
                for count in min..=max {
                    if !self.accepts_count(count, names.len()) {
                        continue;
                    }
                    let key = Key {
                        names: &names,
                        minimum_names: None,
                        physical: None,
                        classes: self.classes.map(|c| ClassCount {
                            count,
                            upper_bound: Some(count),
                            ..c
                        }),
                        ..*self
                    };
                    if key.fixed() {
                        let mut wire = String::new();
                        for name in key.wire_names() {
                            remaining = remaining.checked_sub(name.len() + 1)?;
                            if !wire.is_empty() {
                                wire.push(',');
                            }
                            wire.push_str(name);
                        }
                        wires.insert(wire);
                    } else {
                        wires.extend(key.possible_wires(&mut remaining)?);
                    }
                    if wires.len() > 256 {
                        return None;
                    }
                }
            }
            *budget = remaining;
            return Some(wires.into_iter().collect());
        }
        if self.classes.is_none() {
            return self.case_wires(budget);
        }
        let classes = self
            .classes
            .filter(|c| self.exact && c.exact() && !self.fixed())?;
        classes.possible_wires(self.names, &BTreeMap::new(), budget)
    }

    fn wire_names(&self) -> impl Iterator<Item = &str> {
        let count = self.classes.map_or(self.names.len(), |n| n.count);
        self.names.iter().cycle().take(count).map(String::as_str)
    }

    fn wire_bytes(&self) -> impl Iterator<Item = u8> {
        self.wire_names()
            .flat_map(|n| n.bytes().chain(std::iter::once(b',')))
    }

    /// A sorted wire can contain literal commas inside a display name. Check every
    /// possible boundary on short wires, including an unobserved name from a
    /// multi-layer GPU group, under the same budget as the other archive checks.
    pub fn can_include(&self, physical: PhysicalSelection, distinct_names: bool) -> bool {
        let PhysicalSelection {
            names: observed,
            selected,
            mut classes,
            ..
        } = physical;
        if distinct_names {
            classes.0 = selected.minimum_observed.max(1);
        }
        let parts = |n: &str| n.bytes().filter(|&b| b == b',').count() + 1;
        let max_names = self
            .classes
            .map_or_else(|| self.exact.then_some(self.names.len()), |c| c.upper_bound);
        let max_parts = self.names.iter().map(|n| parts(n)).max().unwrap_or(0);
        if max_names.is_some_and(|n| n.saturating_mul(max_parts) < classes.0) {
            return false;
        }
        // With one unobserved name, a retained name must start or end the
        // wire. Repeating a mandatory name on 0.31 cannot change either end.
        if physical.requires_observed_end()
            && self.exact
            && self.minimum_names.is_none()
            && let (Some(first), Some(last)) = (self.names.first(), self.names.last())
            && !observed.iter().any(|n| {
                n.split(',').next() == first.split(',').next()
                    || n.rsplit(',').next() == last.rsplit(',').next()
            })
        {
            return false;
        }
        let required_classes = if distinct_names {
            selected.minimum_observed
        } else {
            physical.minimum_observed_classes()
        };
        if self.exact && self.minimum_names.is_none() && physical.requires_observed_name() {
            if required_classes > selected.minimum_observed
                && self.contains_observed_names(physical, required_classes) == Some(false)
            {
                return false;
            }
            if let Some(fits) = shared_class_wire(&[self], &[physical], distinct_names, 65_536)
                && (!fits || physical.requires_observed_end())
            {
                return fits;
            }
        }
        if self.exact
            && self.minimum_names.is_none()
            && let (Some(first), Some(last)) = (self.names.first(), self.names.last())
            && physical.permits_sorted_ends(first, last, &mut 65_536) == Some(false)
        {
            return false;
        }
        if self
            .names
            .iter()
            .chain(observed)
            .map(|n| n.len() + 1)
            .sum::<usize>()
            > 65_536
        {
            return true;
        }
        if self.fixed() {
            let count = self.classes.map_or(self.names.len(), |c| c.count);
            let size =
                count.saturating_mul(self.names.iter().map(|n| n.len() + 1).max().unwrap_or(0));
            if size <= 65_536 {
                let mut wire = String::with_capacity(size);
                for name in self.wire_names() {
                    if !wire.is_empty() {
                        wire.push(',');
                    }
                    wire.push_str(name);
                }
                return physical
                    .matches_wire(&wire, distinct_names, &mut 65_536)
                    .unwrap_or(true);
            }
        }
        let fold = |s: &str| {
            if self.exact {
                s.to_owned()
            } else {
                s.to_ascii_lowercase()
            }
        };
        let parts: BTreeSet<_> = self
            .names
            .iter()
            .flat_map(|n| n.split(',').map(fold))
            .collect();
        if observed
            .iter()
            .filter(|n| n.split(',').all(|p| parts.contains(&fold(p))))
            .count()
            < selected.minimum_observed
        {
            return false;
        }
        if self.exact && self.minimum_names.is_none() && observed.iter().any(|n| n.contains(',')) {
            return self
                .contains_observed_names(physical, selected.minimum_observed)
                .unwrap_or(true);
        }
        true
    }

    /// A literal name contributes consecutive components. On 0.31 an unspecified
    /// class count permits repetitions of each mandatory name in its sorted position.
    fn contains_observed_names(
        &self,
        physical: PhysicalSelection,
        required_classes: usize,
    ) -> Option<bool> {
        let mut budget = 65_536usize;
        let mut parts = Vec::new();
        let mut repeats = BTreeMap::new();
        let mut starts = BTreeMap::<_, Vec<_>>::new();
        for name in self.names {
            budget = budget.checked_sub(name.len() + 1)?;
            let begin = parts.len();
            for part in name.split(',') {
                starts.entry(part).or_default().push(parts.len());
                parts.push(part);
            }
            if self.classes.is_some() {
                repeats.insert(parts.len() - 1, begin);
            }
        }
        let mut matched = 0;
        let mut copies = 0usize;
        let mut at_end = false;
        for name in physical.names {
            budget = budget.checked_sub(name.len() + 1)?;
            let mut query = name.split(',');
            let Some(indices) = starts.get(query.next().unwrap()) else {
                continue;
            };
            budget = budget.checked_sub(indices.len())?;
            let mut positions: BTreeSet<_> = indices.iter().map(|&i| (i, i == 0)).collect();
            // Sorted classes selecting the same name occur consecutively.
            // Count their possible copies even when other names were omitted.
            let limit = required_classes.saturating_sub(copies).max(1);
            for n in 0..limit {
                if n != 0 {
                    query = name.split(',');
                }
                for part in query.by_ref() {
                    let mut next = BTreeSet::new();
                    for (i, from_start) in positions {
                        budget = budget.checked_sub(1 + part.len())?;
                        for j in [Some(i + 1), repeats.get(&i).copied()]
                            .into_iter()
                            .flatten()
                        {
                            if parts.get(j) == Some(&part) {
                                next.insert((j, from_start));
                            }
                        }
                    }
                    positions = next;
                    if positions.is_empty() {
                        break;
                    }
                }
                if positions.is_empty() {
                    break;
                }
                copies += 1;
                if n == 0 {
                    matched += 1;
                    at_end |= positions
                        .iter()
                        .any(|&(i, from_start)| from_start || i + 1 == parts.len());
                }
            }
        }
        Some(
            matched >= physical.selected.minimum_observed
                && copies >= required_classes
                && (at_end || !physical.requires_observed_end()),
        )
    }

    pub fn overlaps(&self, other: &Self) -> bool {
        if self.fixed() && other.fixed() {
            // Compare joined bytes, since display names can themselves contain commas.
            if let ([a], [b]) = (self.names, other.names) {
                let length = |k: &Self| {
                    (k.names[0].len() as u128 + 1) * k.classes.map_or(1, |n| n.count) as u128
                };
                // Repeated strings of equal length match exactly when their periods commute.
                return length(self) == length(other) && format!("{a},{b}") == format!("{b},{a}");
            }
            return self.wire_bytes().eq(other.wire_bytes());
        }
        let case_known = self.exact && other.exact;
        let components = |names: &[String]| {
            names
                .iter()
                .flat_map(|n| {
                    n.split(',').map(|s| {
                        if case_known {
                            s.to_owned()
                        } else {
                            s.to_ascii_lowercase()
                        }
                    })
                })
                .collect::<BTreeSet<_>>()
        };
        let a = components(self.names);
        let b = components(other.names);
        // Membership of each comma-delimited component survives case folding.
        let possible = match (self.minimum_names.is_some(), other.minimum_names.is_some()) {
            (true, true) => !a.is_disjoint(&b),
            (true, false) => b.is_subset(&a),
            (false, true) => a.is_subset(&b),
            (false, false) => a == b,
        };
        if !possible {
            return false;
        }
        let same_count_possible = |a: &Self, b: &Self| {
            // Only an exact wire or a verified complete class inventory sets an upper bound.
            let max = if a.fixed() || a.exact && a.classes.is_none() {
                Some(a.classes.map_or(a.names.len(), |n| n.count))
            } else {
                a.classes.and_then(|n| n.upper_bound)
            };
            let min = b
                .classes
                .map_or(b.minimum_names.unwrap_or(b.names.len()), |n| n.count);
            max.is_none_or(|upper| upper >= min)
        };
        if !self
            .names
            .iter()
            .chain(other.names)
            .any(|n| n.contains(','))
        {
            if case_known {
                return common_name_counts([self, other].into_iter(), a.intersection(&b).count());
            }
            return same_count_possible(self, other) && same_count_possible(other, self);
        }
        let physical_subset = [self, other]
            .iter()
            .any(|key| key.physical.is_some() && key.minimum_names.is_some());
        if !physical_subset
            && (self.names == other.names
                && same_count_possible(self, other)
                && same_count_possible(other, self)
                || self.minimum_names.is_some()
                    && other.minimum_names.is_some()
                    && self.names.iter().any(|n| other.names.contains(n)))
        {
            return true;
        }
        if !component_counts_fit(self, other) || !compatible_ends(self, other) {
            return false;
        }
        if let Some(equal) = historical_wires_overlap(self, other) {
            return equal;
        }
        possible_join(self, other)
    }
}

// A complete physical inventory can force several registered classes to select
// the same literal. The nearest known neighbors bound an unobserved name
// even when it contains a comma.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum NameMatch {
    Known(usize, usize),
    Other {
        left: Option<usize>,
        right: Option<usize>,
        bytes: usize,
        above_left: bool,
        below_right: bool,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct NamePosition {
    part: NameMatch,
    count: usize,
    seen: usize,
    other_count: usize,
}

impl PhysicalSelection<'_> {
    /// Begin a new name after a separator or at the start of the wire.
    fn next_names(
        self,
        prior: Option<(usize, NamePosition)>,
        distinct: bool,
        budget: &mut usize,
        next: &mut Vec<NamePosition>,
    ) -> Option<()> {
        let (minimum, maximum) = self.name_count(distinct);
        let previous = prior.map(|(i, _)| i);
        let (count, seen, other_count) =
            prior.map_or((0, 0, 0), |(_, p)| (p.count, p.seen, p.other_count));
        if count >= maximum {
            return Some(());
        }
        let count = count + 1;
        let first = previous.map_or(0, |i| i + usize::from(distinct));
        for i in first..self.names.len() {
            *budget = budget.checked_sub(1)?;
            let observed = seen + usize::from(previous != Some(i));
            if observed.saturating_add(maximum - count) >= self.selected.minimum_observed {
                next.push(NamePosition {
                    part: NameMatch::Known(i, 0),
                    count,
                    seen: observed,
                    other_count,
                });
            }
        }
        if other_count < self.selected.maximum_unobserved {
            // Guess the next known name, if any. The unobserved literal may
            // contain separators, so try its legal end at each such byte.
            for right in (first..self.names.len())
                .map(Some)
                .chain(std::iter::once(None))
            {
                *budget = budget.checked_sub(1)?;
                if right.is_some()
                    && (count == maximum
                        || seen.saturating_add(maximum - count) < self.selected.minimum_observed)
                    || right.is_none()
                        && (count
                            .saturating_add(self.selected.maximum_unobserved - other_count - 1)
                            < minimum
                            || seen < self.selected.minimum_observed)
                {
                    continue;
                }
                next.push(NamePosition {
                    part: NameMatch::Other {
                        left: previous,
                        right,
                        bytes: 0,
                        above_left: previous.is_none(),
                        below_right: right.is_none(),
                    },
                    count,
                    seen,
                    other_count: other_count + 1,
                });
            }
        }
        Some(())
    }

    fn start_names(self, distinct: bool, budget: &mut usize) -> Option<Vec<NamePosition>> {
        let mut starts = Vec::new();
        self.next_names(None, distinct, budget, &mut starts)?;
        Some(starts)
    }

    fn other_can_end(self, part: NameMatch, distinct: bool) -> bool {
        let NameMatch::Other {
            left,
            right,
            bytes,
            above_left,
            below_right,
        } = part
        else {
            return false;
        };
        bytes != 0
            && (above_left || left.is_some_and(|i| !distinct && bytes == self.names[i].len()))
            && (below_right
                || right.is_some_and(|i| {
                    bytes < self.names[i].len() || !distinct && bytes == self.names[i].len()
                }))
    }

    fn accepts_names(self, positions: &[NamePosition], distinct: bool) -> bool {
        positions.iter().any(|p| {
            self.accepts_counts(p.count, p.seen, p.other_count, distinct)
                && match p.part {
                    NameMatch::Known(i, bytes) => bytes == self.names[i].len(),
                    NameMatch::Other { right: None, .. } => self.other_can_end(p.part, distinct),
                    _ => false,
                }
        })
    }

    fn advance_names(
        self,
        positions: &[NamePosition],
        ch: char,
        distinct: bool,
        budget: &mut usize,
    ) -> Option<Vec<NamePosition>> {
        let mut next = Vec::new();
        for &p in positions {
            *budget = budget.checked_sub(1)?;
            match p.part {
                NameMatch::Known(i, bytes) => {
                    let name = &self.names[i];
                    if name[bytes..].starts_with(ch) {
                        next.push(NamePosition {
                            part: NameMatch::Known(i, bytes + ch.len_utf8()),
                            ..p
                        });
                    } else if bytes == name.len() && ch == ',' {
                        self.next_names(Some((i, p)), distinct, budget, &mut next)?;
                    }
                }
                NameMatch::Other {
                    left,
                    right,
                    bytes,
                    above_left,
                    below_right,
                } => {
                    if ch == ',' && self.other_can_end(p.part, distinct) {
                        if let Some(i) = right {
                            next.push(NamePosition {
                                part: NameMatch::Known(i, 0),
                                count: p.count + 1,
                                seen: p.seen + usize::from(left != right),
                                ..p
                            });
                        }
                        // Consecutive omitted names share the same recorded neighbors.
                        // Their mutual order remains uncertain until a concrete wire is checked.
                        if p.other_count < self.selected.maximum_unobserved
                            && self.name_count(distinct).1 - p.count > usize::from(right.is_some())
                        {
                            next.push(NamePosition {
                                part: NameMatch::Other {
                                    left,
                                    right,
                                    bytes: 0,
                                    above_left: left.is_none(),
                                    below_right: right.is_none(),
                                },
                                count: p.count + 1,
                                other_count: p.other_count + 1,
                                ..p
                            });
                        }
                    }
                    let expected = |i: usize| self.names[i][bytes..].chars().next();
                    let lower = left.filter(|_| !above_left).and_then(expected);
                    let upper = right.filter(|_| !below_right).and_then(expected);
                    if lower.is_some_and(|c| ch < c) || !below_right && upper.is_none_or(|c| ch > c)
                    {
                        continue;
                    }
                    let above_left = above_left || lower.is_none_or(|c| ch > c);
                    let below_right = below_right || upper.is_some_and(|c| ch < c);
                    // Once both comparisons are settled, only nonemptiness matters.
                    let bytes = if above_left && below_right {
                        1
                    } else {
                        bytes + ch.len_utf8()
                    };
                    next.push(NamePosition {
                        part: NameMatch::Other {
                            left,
                            right,
                            bytes,
                            above_left,
                            below_right,
                        },
                        ..p
                    });
                }
            }
        }
        next.sort_unstable();
        next.dedup();
        Some(next)
    }
}

fn extend_end<'a>(end: &'a str, name: &'a str, first: bool) -> Option<&'a str> {
    let (short, long) = if end.len() < name.len() {
        (end, name)
    } else {
        (name, end)
    };
    (short.is_empty()
        || short == long
        || if first {
            long.strip_prefix(short).is_some_and(|s| s.starts_with(','))
        } else {
            long.strip_suffix(short).is_some_and(|s| s.ends_with(','))
        })
    .then_some(long)
}

/// With at most one unobserved name, at least one selected physical name must
/// begin or end the wire. Retain the longest required prefix and suffix across
/// these workers. Nested literals such as "A" and "A,B" can occupy the same end.
fn common_observed_ends(keys: &BTreeSet<Key>, inventories: &BTreeSet<PhysicalSelection>) -> bool {
    let mut required: Vec<_> = inventories
        .iter()
        .filter(|p| p.requires_observed_end())
        .collect();
    if required.is_empty() || required.len() + keys.len() < 3 {
        return true;
    }
    required.sort_unstable_by_key(|p| p.names.len());
    // Every mandatory inventory fixes both outermost names, even when 0.31
    // omitted how many distinct classes selected each of those names.
    let mut fixed = ("", "");
    for key in keys.iter().filter(|k| k.exact && k.minimum_names.is_none()) {
        if let (Some(first), Some(last)) = (key.names.first(), key.names.last()) {
            let (Some(prefix), Some(suffix)) = (
                extend_end(fixed.0, first, true),
                extend_end(fixed.1, last, false),
            ) else {
                return false;
            };
            fixed = (prefix, suffix);
        }
    }
    let mut ends = BTreeSet::from([fixed]);
    let mut budget = 65_536usize;
    for physical in &required {
        let mut next = BTreeSet::new();
        for (first, last) in ends {
            for name in physical.names {
                let Some(left) = budget.checked_sub(name.len() + 1) else {
                    return true;
                };
                budget = left;
                if let Some(prefix) = extend_end(first, name, true) {
                    next.insert((prefix, last));
                }
                if let Some(suffix) = extend_end(last, name, false) {
                    next.insert((first, suffix));
                }
            }
        }
        if next.is_empty() {
            return false;
        }
        ends = next;
    }
    ends.into_iter().any(|(first, last)| {
        required.iter().all(|p| {
            p.permits_sorted_ends(first, last, &mut budget)
                .unwrap_or(true)
        })
    })
}

/// Without literal commas the wire fixes both the distinct names and their
/// total occurrences. Keeping more shared names can only loosen the group
/// capacity bound, up to the smallest registered class upper bound.
fn common_name_counts<'a>(keys: impl Iterator<Item = &'a Key<'a>> + Clone, common: usize) -> bool {
    let mut distinct = common;
    let mut minimum = 0;
    for key in keys.clone() {
        if let Some(bound) = key.classes.and_then(|n| n.upper_bound) {
            distinct = distinct.min(bound);
        }
        if let Some(p) = key.physical {
            distinct = distinct.min(p.classes.1);
        }
        minimum = minimum.max(key.classes.map_or(0, |n| n.count));
    }
    let count = minimum.max(distinct);
    keys.into_iter().all(|key| {
        distinct >= key.minimum_names.unwrap_or(key.names.len())
            && key.classes.map_or(count == distinct, |c| {
                c.upper_bound.is_none_or(|max| count <= max)
            })
            && key.accepts_count(count, distinct)
    })
}

/// All peers on this TP rank must select the same packed wire.
pub(super) fn common_packed_wire(
    keys: &BTreeSet<Key>,
    physical: &BTreeSet<PhysicalSelection>,
    distinct_names: bool,
) -> bool {
    if !physical.is_empty() {
        let mut partial: Vec<_> = physical
            .iter()
            .copied()
            .filter(|p| p.requires_observed_name() || !keys.is_empty() && p.classes.1 != usize::MAX)
            .collect();
        partial
            .sort_unstable_by_key(|p| (!p.requires_observed_end(), p.selected.maximum_unobserved));
        let declared: Vec<_> = keys
            .iter()
            .filter(|k| k.exact && k.minimum_names.is_none())
            .collect();
        // Check the exact single-unknown languages first so a less complete
        // archive cannot exhaust the work budget of an already proved conflict.
        let single = partial.partition_point(PhysicalSelection::requires_observed_end);
        for n in [single, partial.len()] {
            if n > 0
                && n + declared.len() > 1
                && let Some(fits) =
                    shared_class_wire(&declared, &partial[..n], distinct_names, 65_536)
                && (!fits || n == single && n == physical.len() && declared.len() == keys.len())
            {
                return fits;
            }
            if single == partial.len() {
                break;
            }
        }
    }
    if !common_observed_ends(keys, physical) {
        return false;
    }
    if keys.len() < 2 {
        return true;
    }
    // Without embedded commas the wire uniquely determines its names and class count.
    if keys
        .iter()
        .all(|key| key.names.iter().all(|n| !n.contains(',')))
    {
        let smallest = keys.iter().min_by_key(|key| key.names.len()).unwrap();
        let common = smallest
            .names
            .iter()
            .filter(|n| keys.iter().all(|key| key.names.binary_search(n).is_ok()))
            .count();
        return common_name_counts(keys.iter(), common);
    }
    let mut budget = 65_536usize;
    for name in keys.iter().flat_map(|key| key.names) {
        let Some(left) = budget.checked_sub(name.len() + 1) else {
            return true;
        };
        budget = left;
    }
    // A standalone name outside every compound contributes one component per
    // class on every peer. If the class counts cannot be equal, deleting all
    // those components must leave a nonempty common wire.
    let counts = || keys.iter().filter_map(|k| k.classes);
    if let (Some(min), Some(max)) = (
        counts().map(|c| c.count).max(),
        counts().filter_map(|c| c.upper_bound).min(),
    ) && min > max
    {
        let compound: BTreeSet<_> = keys
            .iter()
            .flat_map(|k| k.names)
            .filter(|n| n.contains(','))
            .flat_map(|n| n.split(','))
            .collect();
        let mut single: Option<&str> = None;
        for key in keys {
            let mut related = key
                .names
                .iter()
                .filter(|n| n.contains(',') || compound.contains(n.as_str()));
            let Some(name) = related.next() else {
                return false;
            };
            if related.next().is_none() {
                // Two single words have a common positive power exactly when
                // concatenating them in either order gives the same sequence.
                if let Some(other) = single
                    && !name
                        .split(',')
                        .chain(other.split(','))
                        .eq(other.split(',').chain(name.split(',')))
                {
                    return false;
                }
                single = Some(name);
            }
        }
    }
    // With embedded commas, compare all mandatory 0.31 inventories component by
    // component. Other workers can still restrict the bounded concrete wires.
    let keys: Vec<_> = keys
        .iter()
        .filter(|k| k.classes.is_some() && k.minimum_names.is_none())
        .collect();
    if keys.len() < 2 {
        return true;
    }
    shared_class_wire(&keys, &[], false, budget).unwrap_or(true)
}

/// Intersect the observed names and bounded unknown classes on every worker
/// with the sorted declared inventories. The release decides whether equal
/// names from different classes are retained.
fn shared_class_wire(
    keys: &[&Key],
    physical: &[PhysicalSelection],
    distinct: bool,
    mut budget: usize,
) -> Option<bool> {
    let possible = match_class_wire(keys, physical, distinct, &mut budget, false)?;
    // Consecutive omitted names may compare differently with each other even when
    // they have the same recorded neighbors. Check their actual literals on
    // every common declared wire reachable within the remaining budget.
    if possible && !keys.is_empty() && physical.iter().any(|p| p.selected.maximum_unobserved > 1) {
        match_class_wire(keys, physical, distinct, &mut budget, true)
    } else {
        Some(possible)
    }
}

fn match_class_wire(
    keys: &[&Key],
    physical: &[PhysicalSelection],
    distinct: bool,
    budget: &mut usize,
    compare_omitted: bool,
) -> Option<bool> {
    let mut alphabet = BTreeSet::from([',', char::MIN]);
    for name in keys
        .iter()
        .flat_map(|k| k.names)
        .chain(physical.iter().flat_map(|p| p.names))
    {
        // The declared-only caller already counted its input before comparing
        // class counts and discarding optional keys.
        if !physical.is_empty() {
            *budget = budget.checked_sub(name.len() + 1)?;
        }
        if keys.is_empty() {
            // Comparisons distinguish literal characters and the intervals between
            // them. With no direct names, one scalar per interval suffices.
            for ch in name.chars().chain(std::iter::once(',')) {
                alphabet.insert(ch);
                alphabet.extend((ch..=char::MAX).nth(1));
            }
        }
    }
    let alphabet: Vec<_> = alphabet.into_iter().map(|ch| ch.to_string()).collect();
    let inventories: Vec<_> = keys
        .iter()
        .map(|key| {
            let names: Vec<_> = key
                .names
                .iter()
                .map(|n| n.split(',').collect::<Vec<_>>())
                .collect();
            let bounds = key.classes.unwrap_or(ClassCount {
                count: names.len(),
                upper_bound: Some(names.len()),
                complete: true,
            });
            (names, bounds)
        })
        .collect();
    // Each declared position is (name, next component, classes consumed).
    let starts = physical
        .iter()
        .map(|p| p.start_names(distinct, budget))
        .collect::<Option<Vec<_>>>()?;
    let mut pending = vec![(
        vec![vec![(0usize, 0usize, 1usize)]; keys.len()],
        starts,
        false,
        compare_omitted.then(String::new),
    )];
    let mut visited = BTreeSet::new();
    while let Some((declared, selected, started, wire)) = pending.pop() {
        if !visited.insert((declared.clone(), selected.clone(), started, wire.clone())) {
            continue;
        }
        if declared
            .iter()
            .zip(&inventories)
            .all(|(states, (names, _))| states.iter().any(|&(name, _, _)| name == names.len()))
            && physical
                .iter()
                .zip(&selected)
                .all(|(p, states)| p.accepts_names(states, distinct))
        {
            let mut fits = true;
            if let Some(wire) = &wire {
                for p in physical
                    .iter()
                    .filter(|p| p.selected.maximum_unobserved > 1)
                {
                    if !p.matches_wire(wire, distinct, budget)? {
                        fits = false;
                        break;
                    }
                }
            }
            if fits {
                return Some(true);
            }
        }
        let mut common = BTreeMap::<_, Vec<Vec<_>>>::new();
        for (w, (states, (names, bounds))) in declared.iter().zip(&inventories).enumerate() {
            let mut next = BTreeMap::<_, Vec<_>>::new();
            for &(i, part, used) in states {
                *budget = budget.checked_sub(1)?;
                let Some(name) = names.get(i) else { continue };
                let positions = next.entry(name[part]).or_default();
                if part + 1 < name.len() {
                    positions.push((i, part + 1, used));
                } else {
                    // An older observation only bounded the count below. Once that
                    // minimum is met, further repeats have identical continuations.
                    let next_count = if bounds.upper_bound.is_some() {
                        used.saturating_add(1)
                    } else {
                        used.saturating_add(1).min(bounds.count)
                    };
                    if bounds
                        .upper_bound
                        .is_none_or(|max| max.saturating_sub(used) > names.len() - i - 1)
                    {
                        positions.push((i, 0, next_count));
                    }
                    if i + 1 < names.len() {
                        positions.push((i + 1, 0, next_count));
                    } else if used >= bounds.count {
                        positions.push((names.len(), 0, used));
                    }
                }
            }
            for positions in next.values_mut() {
                positions.sort_unstable();
                positions.dedup();
            }
            if w == 0 {
                common.extend(next.into_iter().map(|(part, states)| (part, vec![states])));
            } else {
                common.retain(|part, workers| {
                    next.remove(part).is_some_and(|states| {
                        workers.push(states);
                        true
                    })
                });
            }
            if common.is_empty() {
                break;
            }
        }
        if keys.is_empty() {
            common.extend(alphabet.iter().map(|ch| (ch.as_str(), Vec::new())));
        }
        for (part, next_declared) in common {
            let mut next_selected = Vec::with_capacity(physical.len());
            for (p, positions) in physical.iter().zip(&selected) {
                let mut positions = positions.clone();
                // Direct declarations emit complete comma-separated components.
                // The unconstrained alphabet emits one character at a time.
                for ch in (started && !keys.is_empty())
                    .then_some(',')
                    .into_iter()
                    .chain(part.chars())
                {
                    positions = p.advance_names(&positions, ch, distinct, budget)?;
                    if positions.is_empty() {
                        break;
                    }
                }
                if positions.is_empty() {
                    break;
                }
                next_selected.push(positions);
            }
            if next_selected.len() == physical.len() {
                let next_wire = if let Some(wire) = &wire {
                    *budget = budget.checked_sub(wire.len() + part.len() + 1)?;
                    let mut next = wire.clone();
                    if started {
                        next.push(',');
                    }
                    next.push_str(part);
                    Some(next)
                } else {
                    None
                };
                pending.push((next_declared, next_selected, true, next_wire));
            }
        }
    }
    Some(false)
}

fn historical_wires_overlap(left: &Key, right: &Key) -> Option<bool> {
    if left.exact || right.exact {
        return None;
    }
    let mut budget = 65_536;
    let a = left.case_wires(&mut budget)?;
    let mut b = right.case_wires(&mut budget)?;
    b.sort_unstable();
    Some(a.iter().any(|wire| b.binary_search(wire).is_ok()))
}

// Each required name contributes its comma-delimited components at least once.
// With deduplication by display name, a folded name has at most two spellings
// per ASCII letter. Bounds on a component survive unrelated names in the wire.
fn component_counts_fit(left: &Key, right: &Key) -> bool {
    fn bounds(key: &Key) -> BTreeMap<String, (usize, usize)> {
        let mut bounds = BTreeMap::new();
        for name in key.names {
            let copies = match key.classes {
                Some(c) => c.upper_bound.unwrap_or(usize::MAX),
                None if key.exact => 1,
                None => {
                    let letters = name.bytes().filter(u8::is_ascii_alphabetic).count();
                    1usize
                        .checked_shl(letters.min(usize::BITS as usize) as u32)
                        .unwrap_or(usize::MAX)
                }
            };
            for part in name.split(',') {
                let (min, max) = bounds
                    .entry(part.to_ascii_lowercase())
                    .or_insert((0usize, 0usize));
                *min += usize::from(key.minimum_names.is_none());
                *max = max.saturating_add(copies);
            }
        }
        bounds
    }
    let a = bounds(left);
    let b = bounds(right);
    let fits = |(part, (min, _)): (&String, &(usize, usize)),
                other: &BTreeMap<String, (usize, usize)>| {
        *min <= other.get(part).map_or(0, |(_, max)| *max)
    };
    a.iter().all(|entry| fits(entry, &b)) && b.iter().all(|entry| fits(entry, &a))
}

// Within an independent set of components, a singleton can contribute only
// entire repeats of the same sequence. All names here are mandatory and folded.
fn permits_single_name(one: &[&str], other: &[&str]) -> bool {
    let [atom] = one else { return true };
    let pattern: Vec<_> = atom.split(',').collect();
    if pattern.len() == 1 {
        return true;
    }
    let words: Vec<Vec<_>> = other.iter().map(|n| n.split(',').collect()).collect();
    // The search below visits each (starting offset, component) at most once
    // per name. Leave larger uncertain projections to the other linear checks.
    if pattern
        .len()
        .saturating_mul(words.iter().map(Vec::len).sum())
        > 8192
    {
        return true;
    }
    let mut forward = vec![Vec::new(); pattern.len()];
    let mut reverse = forward.clone();
    let mut offsets = Vec::new();
    for word in words {
        let mut starts = Vec::new();
        for start in 0..pattern.len() {
            if word
                .iter()
                .enumerate()
                .all(|(i, part)| *part == pattern[(start + i) % pattern.len()])
            {
                let end = (start + word.len()) % pattern.len();
                forward[start].push(end);
                reverse[end].push(start);
                starts.push((start, end));
            }
        }
        if starts.is_empty() {
            return false;
        }
        offsets.push(starts);
    }
    fn reachable(graph: &[Vec<usize>]) -> Vec<bool> {
        let mut seen = vec![false; graph.len()];
        seen[0] = true;
        let mut pending = vec![0];
        while let Some(node) = pending.pop() {
            for &next in &graph[node] {
                if !seen[next] {
                    seen[next] = true;
                    pending.push(next);
                }
            }
        }
        seen
    }
    // Every mandatory name must occur on a walk from the start of the
    // singleton to another complete repetition. Its casing and order may be lost.
    let from_start = reachable(&forward);
    let to_start = reachable(&reverse);
    offsets.iter().all(|edges| {
        edges
            .iter()
            .any(|&(start, end)| from_start[start] && to_start[end])
    })
}

// Removing an independent set of comma-delimited components from either wire
// preserves the order of everything else. Each remaining mandatory component
// group must have a possible common first and last word, however names were cased.
fn compatible_ends(left: &Key, right: &Key) -> bool {
    let lowercase = |k: &Key| {
        k.names
            .iter()
            .map(|n| n.to_ascii_lowercase())
            .collect::<Vec<_>>()
    };
    let a = lowercase(left);
    let b = lowercase(right);
    fn ends(names: &[String], first: bool) -> BTreeSet<&str> {
        names
            .iter()
            .map(|n| {
                let mut parts = n.split(',');
                if first {
                    parts.next().unwrap()
                } else {
                    parts.next_back().unwrap()
                }
            })
            .collect()
    }
    let first = &ends(&a, true) & &ends(&b, true);
    let last = &ends(&a, false) & &ends(&b, false);
    if first.is_empty() || last.is_empty() {
        return false;
    }
    if left.minimum_names.is_some() || right.minimum_names.is_some() {
        return true;
    }
    let mut links: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    let mut names = [BTreeMap::new(), BTreeMap::new()];
    for (index, workers) in names.iter_mut().zip([&a, &b]) {
        for name in workers {
            let mut parts = name.split(',');
            let head = parts.next().unwrap();
            index
                .entry(head)
                .or_insert_with(Vec::new)
                .push(name.as_str());
            links.entry(head).or_default();
            for part in parts {
                links.entry(head).or_default().push(part);
                links.entry(part).or_default().push(head);
            }
        }
    }
    let mut differing = [Vec::new(), Vec::new()];
    while let Some((word, mut pending)) = links.pop_first() {
        let mut has_first = first.contains(word);
        let mut has_last = last.contains(word);
        let mut component = vec![word];
        while let Some(next) = pending.pop() {
            if let Some(mut neighbors) = links.remove(next) {
                pending.append(&mut neighbors);
                has_first |= first.contains(next);
                has_last |= last.contains(next);
                component.push(next);
            }
        }
        let [left, right] = names.each_mut().map(|index| {
            component
                .iter()
                .filter_map(|word| index.remove(word))
                .flatten()
                .collect::<Vec<_>>()
        });
        if !has_first
            || !has_last
            || !permits_single_name(&left, &right)
            || !permits_single_name(&right, &left)
        {
            return false;
        }
        if left != right {
            differing[0].extend(left.into_iter().map(str::to_owned));
            differing[1].extend(right.into_iter().map(str::to_owned));
        }
    }
    if !left.exact
        && !right.exact
        && !differing[0].is_empty()
        && (differing[0].len() < a.len() || differing[1].len() < b.len())
    {
        // Deleting disjoint complete names preserves the relative order and
        // spelling of all remaining components in a possible shared wire.
        let [a, b] = &differing;
        let reduced_left = Key { names: a, ..*left };
        let reduced_right = Key { names: b, ..*right };
        if historical_wires_overlap(&reduced_left, &reduced_right) == Some(false) {
            return false;
        }
    }
    true
}

#[derive(Clone, Default)]
struct Prefix {
    wire: String,
    last: usize,
    used: u64,
    count: usize,
}

impl Prefix {
    fn complete(&self, key: &Key) -> bool {
        !self.wire.is_empty()
            && (key.fixed()
                || self.used.count_ones() as usize >= key.minimum_names.unwrap_or(key.names.len()))
            && key.classes.is_none_or(|n| self.count >= n.count)
            && key.accepts_count(
                self.count,
                if key.fixed() {
                    key.names.len()
                } else {
                    self.used.count_ones() as usize
                },
            )
    }
}

// Walk both partitions of the same wire string, extending only its shorter prefix.
// Against an exact peer the substrings give the original spelling and sort order.
// Two lossy peers can only exclude an order when the smallest case spelling of one
// name already sorts after the largest spelling of the next. Case and multiplicity
// were both lost. Keep the match inconclusive when the bounded exclusions run out.
fn possible_join(left: &Key, right: &Key) -> bool {
    let keys = [left, right];
    const MAX_WIRE: usize = 4096;
    if keys.iter().any(|k| {
        (!k.fixed() && k.names.len() > 64)
            || k.classes.is_some_and(|n| {
                n.count > MAX_WIRE
                    || k.names.len() == 1 && n.count.saturating_mul(k.names[0].len() + 1) > MAX_WIRE
            })
            || k.names.iter().map(String::len).sum::<usize>() + k.names.len() > MAX_WIRE
    }) {
        return true;
    }
    let fixed = |k: &Key| {
        if k.fixed() {
            Prefix {
                wire: k.wire_names().collect::<Vec<_>>().join(","),
                count: k.classes.map_or(k.names.len(), |n| n.count),
                ..Default::default()
            }
        } else {
            Prefix::default()
        }
    };
    let mut pending = VecDeque::from([[fixed(left), fixed(right)]]);
    let mut steps = 0;
    while let Some(parts) = pending.pop_front() {
        if parts[0].wire == parts[1].wire && parts.iter().zip(keys).all(|(p, k)| p.complete(k)) {
            return true;
        }
        let i = if left.fixed() || !right.fixed() && parts[1].wire.len() < parts[0].wire.len() {
            1
        } else {
            0
        };
        let current = &parts[i];
        let peer = &parts[1 - i];
        let start = current.wire.len() + usize::from(!current.wire.is_empty());
        if keys[i]
            .classes
            .and_then(|n| n.upper_bound)
            .is_some_and(|maximum| current.count >= maximum)
            || keys[1 - i].fixed() && start >= peer.wire.len()
        {
            continue;
        }
        for (id, name) in keys[i].names.iter().enumerate() {
            steps += 1;
            if steps > 8192 {
                return true;
            }
            let fixed_peer = keys[1 - i].fixed();
            let case_known = keys.iter().all(|k| k.exact);
            let folded;
            let candidate = if fixed_peer {
                let Some(actual) = peer.wire.get(start..start + name.len()).filter(|s| {
                    if keys[i].exact {
                        *s == name
                    } else {
                        s.eq_ignore_ascii_case(name)
                    }
                }) else {
                    continue;
                };
                actual
            } else if case_known {
                name
            } else {
                folded = name.to_ascii_lowercase();
                &folded
            };
            if !current.wire.is_empty() {
                let last = &current.wire[current.last..];
                let increasing = if fixed_peer || case_known {
                    last.cmp(candidate)
                } else {
                    last.to_ascii_uppercase().as_str().cmp(candidate)
                };
                if increasing.is_gt() || increasing.is_eq() && keys[i].classes.is_none() {
                    continue;
                }
            }
            let mut next = current.clone();
            if start != 0 {
                next.wire.push(',')
            }
            next.last = start;
            next.wire.push_str(candidate);
            next.used |= 1 << id;
            next.count += 1;
            let (short, long) = if next.wire.len() <= peer.wire.len() {
                (&next.wire, &peer.wire)
            } else {
                (&peer.wire, &next.wire)
            };
            if !short.is_empty()
                && !(short == long
                    || long
                        .strip_prefix(short)
                        .is_some_and(|tail| tail.starts_with(',')))
            {
                continue;
            }
            if next.wire.len() > MAX_WIRE || pending.len() >= 256 {
                return true;
            }
            let mut pair = parts.clone();
            pair[i] = next;
            pending.push_back(pair);
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optional_display_names_must_share_one_wire_across_all_peers() {
        let groups = [["A", "B"], ["A", "C"], ["B", "C"]].map(|pair| pair.map(str::to_owned));
        let keys = groups.each_ref().map(|names| Key {
            names,
            physical: None,
            exact: true,
            minimum_names: Some(1),
            classes: None,
        });
        assert!(
            keys[0].overlaps(&keys[1]) && keys[0].overlaps(&keys[2]) && keys[1].overlaps(&keys[2])
        );
        assert!(!common_packed_wire(
            &BTreeSet::from(keys),
            &BTreeSet::new(),
            true
        ));
        assert!(common_packed_wire(
            &BTreeSet::from([keys[0], keys[1]]),
            &BTreeSet::new(),
            true
        ));
    }

    #[test]
    fn complete_historical_compounds_keep_mandatory_component_order() {
        let mut left: Vec<_> = (0..64).map(|i| format!("q{i:02}")).collect();
        left.push("shared,custom".into());
        let mut right = left.clone();
        left.push("kv,index".into());
        right.push("index,kv".into());
        left.sort();
        right.sort();
        let old = |names| Key {
            names,
            physical: None,
            exact: false,
            minimum_names: None,
            classes: None,
        };
        assert!(!old(&left).overlaps(&old(&right)));
        assert!(old(&left).overlaps(&old(&left)));
    }

    #[test]
    fn a_long_name_can_remain_ambiguous_after_the_original_case_was_lost() {
        let suffix = "z".repeat(50_000);
        let left = [format!("{suffix},v"), "u".into()];
        let right = [format!("u,{suffix}"), "v".into()];
        let key = |names| Key {
            names,
            physical: None,
            exact: false,
            minimum_names: None,
            classes: None,
        };
        assert!(key(&left).overlaps(&key(&right)));
    }
}
