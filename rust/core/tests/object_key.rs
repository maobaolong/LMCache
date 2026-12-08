// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, HashMap, HashSet};

use lmcache_rust_core::ObjectKey;

fn sample_key() -> ObjectKey {
    ObjectKey {
        chunk_hash: vec![0, 1],
        model_name: "model".into(),
        kv_rank: -1,
        object_group_id: 0,
        cache_salt: "salt".into(),
        tags: BTreeMap::from([
            ("tenant".into(), "a".into()),
            ("project".into(), "search".into()),
        ]),
    }
}

#[test]
fn tag_insertion_order_does_not_change_key_lookup() {
    let mut other_tags = BTreeMap::new();
    other_tags.insert("project".into(), "search".into());
    other_tags.insert("tenant".into(), "a".into());
    let same_key = ObjectKey {
        tags: other_tags,
        ..sample_key()
    };
    let entries = HashMap::from([(sample_key(), 42)]);

    assert_eq!(entries.get(&same_key), Some(&42));
}

#[test]
fn every_identity_field_distinguishes_keys() {
    let keys = HashSet::from([
        sample_key(),
        ObjectKey {
            chunk_hash: vec![0, 2],
            ..sample_key()
        },
        ObjectKey {
            model_name: "other".into(),
            ..sample_key()
        },
        ObjectKey {
            kv_rank: 0,
            ..sample_key()
        },
        ObjectKey {
            object_group_id: 1,
            ..sample_key()
        },
        ObjectKey {
            cache_salt: "other".into(),
            ..sample_key()
        },
        ObjectKey {
            tags: BTreeMap::from([
                ("tenant".into(), "b".into()),
                ("project".into(), "search".into()),
            ]),
            ..sample_key()
        },
    ]);

    assert_eq!(keys.len(), 7);
}
