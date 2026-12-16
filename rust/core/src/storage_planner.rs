// SPDX-License-Identifier: Apache-2.0

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::collections::{HashMap, HashSet};

type OwnerGroups = Vec<(usize, Vec<usize>)>;

/// Plans storage operations over batch positions and process-local L1 IDs.
#[pyclass(frozen, module = "lmcache.v1.distributed._rust_core")]
pub(super) struct StoragePlanner {
    owners: HashSet<usize>,
}

#[pymethods]
impl StoragePlanner {
    #[new]
    fn new(owners: Vec<usize>) -> Self {
        Self {
            owners: owners.into_iter().collect(),
        }
    }

    /// Validate the entire answer and select the first position of each key
    /// within its policy group. The facade retains the exact supplied keys.
    fn plan_writes(
        &self,
        py: Python<'_>,
        requested: Vec<usize>,
        placements: Vec<(usize, Vec<Option<usize>>)>,
    ) -> PyResult<OwnerGroups> {
        py.detach(|| {
            for (owner, _) in &placements {
                if !self.owners.contains(owner) {
                    return Err(PyValueError::new_err(format!(
                        "The write policy selected unregistered L1 manager: {owner}"
                    )));
                }
            }
            let mut slots = vec![(0usize, None); requested.len()];
            let invalid =
                || PyValueError::new_err("The write policy must place every key exactly once");
            for slot in requested {
                slots.get_mut(slot).ok_or_else(invalid)?.0 += 1;
            }
            let mut plan = Vec::with_capacity(placements.len());
            for (owner, positions) in placements {
                let mut unique = Vec::new();
                for (position, slot) in positions.into_iter().enumerate() {
                    let slot = slot.ok_or_else(invalid)?;
                    let (remaining, assigned) = slots.get_mut(slot).ok_or_else(invalid)?;
                    *remaining = remaining.checked_sub(1).ok_or_else(invalid)?;
                    if let Some(previous) = *assigned {
                        if previous != owner {
                            return Err(PyValueError::new_err(
                                "The write policy must use one L1 manager per distinct key",
                            ));
                        }
                    } else {
                        *assigned = Some(owner);
                        unique.push(position);
                    }
                }
                plan.push((owner, unique));
            }
            if slots.iter().any(|(remaining, _)| *remaining != 0) {
                return Err(invalid());
            }
            Ok(plan)
        })
    }

    /// Partition original positions by their captured owners, in encounter order.
    fn group_owners(&self, py: Python<'_>, owners: Vec<Option<usize>>) -> PyResult<OwnerGroups> {
        py.detach(|| {
            let mut groups: OwnerGroups = Vec::new();
            let mut indices = HashMap::new();
            for (position, owner) in owners.into_iter().enumerate() {
                let owner = self.registered_owner(owner)?;
                let index = *indices.entry(owner).or_insert_with(|| {
                    let index = groups.len();
                    groups.push((owner, Vec::new()));
                    index
                });
                groups[index].1.push(position);
            }
            Ok(groups)
        })
    }

    /// Validate all owners before a read or combined completion starts.
    fn validate_owners(&self, py: Python<'_>, owners: Vec<Option<usize>>) -> PyResult<()> {
        py.detach(|| {
            owners
                .into_iter()
                .try_for_each(|owner| self.registered_owner(owner).map(|_| ()))
        })
    }

    /// Split observed read locks from the positions that still need probing.
    fn partition_probe(&self, py: Python<'_>, hits: Vec<bool>) -> (Vec<usize>, Vec<usize>) {
        py.detach(|| {
            let mut held = Vec::new();
            let mut pending = Vec::new();
            for (position, hit) in hits.into_iter().enumerate() {
                if hit {
                    held.push(position);
                } else {
                    pending.push(position);
                }
            }
            (held, pending)
        })
    }

    /// Pick the first L1 with the adapter's highest-priority available tags.
    fn affinity(
        &self,
        wanted: Vec<(String, String)>,
        available: Vec<(String, String)>,
    ) -> Option<usize> {
        wanted
            .iter()
            .find_map(|tags| available.iter().position(|candidate| candidate == tags))
    }

    /// Return positions whose locks can still be returned to an abandoned caller.
    fn live_read_positions(&self, py: Python<'_>, age: f64, ttls: Vec<f64>) -> Vec<usize> {
        py.detach(|| {
            ttls.into_iter()
                .enumerate()
                .filter_map(|(pos, ttl)| (age < ttl).then_some(pos))
                .collect()
        })
    }
}

impl StoragePlanner {
    fn registered_owner(&self, owner: Option<usize>) -> PyResult<usize> {
        owner
            .filter(|owner| self.owners.contains(owner))
            .ok_or_else(|| PyValueError::new_err("Operation requires a registered L1 owner"))
    }
}
