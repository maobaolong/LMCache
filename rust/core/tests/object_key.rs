// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;

use lmcache_rust_core::ObjectKey;

#[test]
fn equal_keys_find_the_same_entry() {
    let key = ObjectKey::new(vec![0, 1], "model".to_owned(), 0);
    let same_key = ObjectKey::new(vec![0, 1], "model".to_owned(), 0);
    let entries = HashMap::from([(key, 42)]);

    assert_eq!(entries.get(&same_key), Some(&42));
}

#[test]
fn changing_any_field_distinguishes_keys() {
    let key = ObjectKey::new(vec![0, 1], "model".to_owned(), 0);

    assert_ne!(key, ObjectKey::new(vec![0, 2], "model".to_owned(), 0));
    assert_ne!(key, ObjectKey::new(vec![0, 1], "other".to_owned(), 0));
    assert_ne!(key, ObjectKey::new(vec![0, 1], "model".to_owned(), 1));
}
