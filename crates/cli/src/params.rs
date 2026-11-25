//! Parameter parsing helpers for the CLI.
use serde_json::{Map, Value};
use std::path::Path;

/// Parse `key=value`, splitting on the first '='. The value is JSON if it parses, else a string.
pub fn parse_kv(s: &str) -> Result<(String, Value), String> {
    let (k, v) = s.split_once('=').ok_or_else(|| format!("expected key=value, got '{s}'"))?;
    if k.is_empty() {
        return Err("empty parameter key".to_string());
    }
    let val = serde_json::from_str::<Value>(v).unwrap_or_else(|_| Value::String(v.to_string()));
    Ok((k.to_string(), val))
}

/// Build the params object: the optional JSON file first, then `-p` overrides.
pub fn build_params(file: Option<&Path>, overrides: &[(String, Value)]) -> Result<Value, String> {
    let mut map = Map::new();
    if let Some(p) = file {
        let text = std::fs::read_to_string(p).map_err(|e| format!("cannot read {}: {e}", p.display()))?;
        match serde_json::from_str::<Value>(&text) {
            Ok(Value::Object(o)) => map = o,
            Ok(_) => return Err(format!("{} must contain a JSON object", p.display())),
            Err(e) => return Err(format!("{}: {e}", p.display())),
        }
    }
    for (k, v) in overrides {
        map.insert(k.clone(), v.clone());
    }
    Ok(Value::Object(map))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn kv_cases() {
        assert_eq!(parse_kv("a=1"), Ok(("a".into(), json!(1))));
        assert_eq!(parse_kv("a=true"), Ok(("a".into(), json!(true))));
        assert_eq!(parse_kv("a=hello"), Ok(("a".into(), json!("hello"))));
        assert_eq!(parse_kv("a="), Ok(("a".into(), json!(""))));
        assert!(parse_kv("=1").is_err());
        assert!(parse_kv("novalue").is_err());
        assert_eq!(parse_kv("a=b=c"), Ok(("a".into(), json!("b=c"))));
    }

    #[test]
    fn overrides_win() {
        let v = build_params(None, &[("a".into(), json!(1)), ("a".into(), json!(2))]).expect("params");
        assert_eq!(v, json!({"a": 2}));
    }
}
