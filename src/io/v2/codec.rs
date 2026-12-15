//! Pure JSON disk codecs for native RustPower v2 files (zero extra dependencies, zero solver coupling).

use std::fs;
use std::path::Path;

use serde::{Serialize, de::DeserializeOwned};

/// Load any native v2 schema document from a UTF-8 JSON file.
pub fn load_v2_json<T: DeserializeOwned>(path: impl AsRef<Path>) -> Result<T, String> {
    let raw = fs::read_to_string(path.as_ref())
        .map_err(|e| format!("failed to read {}: {e}", path.as_ref().display()))?;
    serde_json::from_str(&raw)
        .map_err(|e| format!("failed to parse JSON {}: {e}", path.as_ref().display()))
}

/// Save any native v2 schema document to a pretty UTF-8 JSON file.
pub fn save_v2_json<T: Serialize>(value: &T, path: impl AsRef<Path>) -> Result<(), String> {
    if let Some(parent) = path.as_ref().parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create dir {}: {e}", parent.display()))?;
    }
    let body = serde_json::to_string_pretty(value)
        .map_err(|e| format!("failed to serialize JSON: {e}"))?;
    fs::write(path.as_ref(), body)
        .map_err(|e| format!("failed to write {}: {e}", path.as_ref().display()))
}
