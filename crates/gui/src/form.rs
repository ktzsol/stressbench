//! Run-setup form model generated from a workload's params JSON Schema.
use serde_json::{Map, Value};
use workload_api::Descriptor;

/// Widget kind of a form field.
#[derive(Debug, Clone, PartialEq)]
pub enum FieldKind {
    /// Whole number with optional bounds.
    Integer {
        /// Inclusive minimum.
        min: Option<i64>,
        /// Inclusive maximum.
        max: Option<i64>,
    },
    /// Floating point number with optional bounds.
    Number {
        /// Inclusive minimum.
        min: Option<f64>,
        /// Inclusive maximum.
        max: Option<f64>,
    },
    /// Checkbox.
    Boolean,
    /// String from a fixed set.
    Enum(Vec<String>),
    /// Free string.
    Text,
    /// Anything else, edited as raw JSON text.
    Json,
}

/// Current value of a form field (Enum, Text and Json all use `Text`).
#[derive(Debug, Clone, PartialEq)]
pub enum FieldValue {
    /// Integer.
    Int(i64),
    /// Float.
    Num(f64),
    /// Boolean.
    Bool(bool),
    /// Text.
    Text(String),
}

/// One form field.
#[derive(Debug, Clone)]
pub struct Field {
    /// Property key.
    pub key: String,
    /// Display label.
    pub label: String,
    /// Help text.
    pub help: Option<String>,
    /// Per-option hint, parallel to the `FieldKind::Enum` options; empty when the schema gives none or the list
    /// does not match the options one-to-one.
    pub option_help: Vec<String>,
    /// Special widget requested by the schema's "x-widget" string (e.g. "volume"); None = the default widget.
    pub widget: Option<String>,
    /// Widget kind.
    pub kind: FieldKind,
    /// Default JSON value.
    pub default: Value,
    /// Current value.
    pub value: FieldValue,
}

/// Form state for one workload.
pub struct FormState {
    /// Workload id.
    pub workload_id: String,
    /// Fields in schema order.
    pub fields: Vec<Field>,
    validator: jsonschema::Validator,
}

fn kind_zero(kind: &FieldKind) -> Value {
    match kind {
        FieldKind::Integer { min, .. } => Value::from(min.unwrap_or(0)),
        FieldKind::Number { min, .. } => {
            serde_json::Number::from_f64(min.unwrap_or(0.0)).map_or(Value::Null, Value::Number)
        }
        FieldKind::Boolean => Value::Bool(false),
        FieldKind::Enum(v) => Value::String(v.first().cloned().unwrap_or_default()),
        FieldKind::Text => Value::String(String::new()),
        FieldKind::Json => Value::Null,
    }
}

fn value_from_default(kind: &FieldKind, default: &Value) -> FieldValue {
    match kind {
        FieldKind::Integer { min, .. } => FieldValue::Int(default.as_i64().or(*min).unwrap_or(0)),
        FieldKind::Number { min, .. } => FieldValue::Num(default.as_f64().or(*min).unwrap_or(0.0)),
        FieldKind::Boolean => FieldValue::Bool(default.as_bool().unwrap_or(false)),
        FieldKind::Enum(_) | FieldKind::Text => {
            FieldValue::Text(default.as_str().unwrap_or_default().to_string())
        }
        FieldKind::Json => FieldValue::Text(
            serde_json::to_string_pretty(default).unwrap_or_else(|_| "null".into()),
        ),
    }
}

/// Builds the field list from a JSON Schema `properties` object. Fields follow the schema's `x-order` array when
/// present (keys it does not list come last); otherwise, and within equal rank, alphabetical.
pub fn fields_from_schema(schema: &Value, defaults: &Value) -> Vec<Field> {
    let Some(props) = schema.get("properties").and_then(Value::as_object) else {
        return Vec::new();
    };
    let order: Vec<&str> = schema
        .get("x-order")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let rank = |key: &str| order.iter().position(|k| *k == key).unwrap_or(usize::MAX);
    let mut fields: Vec<Field> = props
        .iter()
        .map(|(key, p)| {
            let kind = match p.get("type").and_then(Value::as_str) {
                Some("integer") => FieldKind::Integer {
                    min: p.get("minimum").and_then(Value::as_i64),
                    max: p.get("maximum").and_then(Value::as_i64),
                },
                Some("number") => FieldKind::Number {
                    min: p.get("minimum").and_then(Value::as_f64),
                    max: p.get("maximum").and_then(Value::as_f64),
                },
                Some("boolean") => FieldKind::Boolean,
                Some("string") => match p.get("enum").and_then(Value::as_array) {
                    Some(a) if !a.is_empty() && a.iter().all(Value::is_string) => FieldKind::Enum(
                        a.iter()
                            .filter_map(|v| v.as_str().map(String::from))
                            .collect(),
                    ),
                    _ => FieldKind::Text,
                },
                _ => FieldKind::Json,
            };
            let default = p
                .get("default")
                .or_else(|| defaults.get(key))
                .cloned()
                .unwrap_or_else(|| kind_zero(&kind));
            let value = value_from_default(&kind, &default);
            let option_help = match (&kind, p.get("enumDescriptions").and_then(Value::as_array)) {
                (FieldKind::Enum(opts), Some(a)) if a.len() == opts.len() && a.iter().all(Value::is_string) => a
                    .iter()
                    .filter_map(|v| v.as_str().map(String::from))
                    .collect(),
                _ => Vec::new(),
            };
            Field {
                key: key.clone(),
                label: p
                    .get("title")
                    .and_then(Value::as_str)
                    .unwrap_or(key)
                    .to_string(),
                help: p
                    .get("description")
                    .and_then(Value::as_str)
                    .map(String::from),
                option_help,
                widget: p.get("x-widget").and_then(Value::as_str).map(String::from),
                kind,
                default,
                value,
            }
        })
        .collect();
    fields.sort_by(|a, b| (rank(&a.key), &a.key).cmp(&(rank(&b.key), &b.key)));
    fields
}

impl FormState {
    /// Builds the form for a workload descriptor.
    pub fn from_descriptor(d: &Descriptor) -> Result<Self, String> {
        let validator = jsonschema::validator_for(&d.params_schema)
            .map_err(|e| format!("params_schema: {e}"))?;
        Ok(Self {
            workload_id: d.id.clone(),
            fields: fields_from_schema(&d.params_schema, &d.default_params),
            validator,
        })
    }

    /// Restores every value to its default.
    pub fn reset(&mut self) {
        for f in &mut self.fields {
            f.value = value_from_default(&f.kind, &f.default);
        }
    }

    /// Builds the params object from all fields and validates it against the schema.
    pub fn build_params(&self) -> Result<Value, Vec<String>> {
        self.build_params_shown(None)
    }

    /// Like `build_params`, but every field whose key is not in `shown` is emitted exactly as `build_params()` emits
    /// that field at its default value (reset state), and only shown fields can produce errors. `shown = None` ==
    /// `build_params()`.
    pub fn build_params_shown(&self, shown: Option<&[&str]>) -> Result<Value, Vec<String>> {
        let mut errors = Vec::new();
        let mut obj = Map::new();
        for f in &self.fields {
            let v = if shown.is_none_or(|s| s.contains(&f.key.as_str())) {
                field_json(f, &f.value)
            } else {
                field_json(f, &value_from_default(&f.kind, &f.default))
            };
            match v {
                Ok(v) => {
                    obj.insert(f.key.clone(), v);
                }
                Err(e) => errors.push(e),
            }
        }
        let obj = Value::Object(obj);
        errors.extend(self.validator.iter_errors(&obj).map(|e| e.to_string()));
        if errors.is_empty() {
            Ok(obj)
        } else {
            Err(errors)
        }
    }
}

/// JSON for one field holding `value`, or the error line for it.
fn field_json(f: &Field, value: &FieldValue) -> Result<Value, String> {
    match (&f.kind, value) {
        (FieldKind::Integer { .. }, FieldValue::Int(i)) => Ok(Value::from(*i)),
        (FieldKind::Number { .. }, FieldValue::Num(n)) => serde_json::Number::from_f64(*n)
            .map(Value::Number)
            .ok_or_else(|| format!("{}: value must be finite", f.label)),
        (FieldKind::Boolean, FieldValue::Bool(b)) => Ok(Value::Bool(*b)),
        (FieldKind::Enum(_) | FieldKind::Text, FieldValue::Text(s)) => Ok(Value::String(s.clone())),
        (FieldKind::Json, FieldValue::Text(s)) => {
            serde_json::from_str(s).map_err(|e| format!("{}: invalid JSON: {e}", f.label))
        }
        _ => Err(format!("{}: value does not match the field type", f.label)),
    }
}

/// (field label, selected option, hint) for every Enum field of `form` whose selected option has a hint, in form order.
pub fn selected_option_hints(form: &FormState) -> Vec<(String, String, String)> {
    form.fields
        .iter()
        .filter_map(|f| {
            let (FieldKind::Enum(opts), FieldValue::Text(s)) = (&f.kind, &f.value) else {
                return None;
            };
            let i = opts.iter().position(|o| o == s)?;
            let hint = f.option_help.get(i)?;
            Some((f.label.clone(), s.clone(), hint.clone()))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn defaults_roundtrip_for_all_workloads() {
        for f in workloads_cpu::factories()
            .into_iter()
            .chain(workloads_mem::factories())
            .chain(workloads_gpu::factories())
            .chain(workloads_storage::factories())
            .chain(workloads_sys::factories())
        {
            let d = f.descriptor();
            let form = FormState::from_descriptor(&d).unwrap();
            let p = form
                .build_params()
                .unwrap_or_else(|e| panic!("{}: {e:?}", d.id));
            for (k, v) in d.default_params.as_object().unwrap() {
                assert_eq!(p.get(k), Some(v), "{}: key {k}", d.id);
            }
        }
    }

    fn fft_form() -> FormState {
        let d = workloads_cpu::factories()
            .into_iter()
            .map(|f| f.descriptor())
            .find(|d| d.id == "cpu.heat")
            .unwrap();
        FormState::from_descriptor(&d).unwrap()
    }

    fn field<'a>(form: &'a mut FormState, k: &str) -> &'a mut Field {
        form.fields.iter_mut().find(|f| f.key == k).unwrap()
    }

    #[test]
    fn fft_kinds_and_range_validation() {
        let mut form = fft_form();
        assert_eq!(
            field(&mut form, "size_log2").kind,
            FieldKind::Integer {
                min: Some(4),
                max: Some(22)
            }
        );
        assert_eq!(
            field(&mut form, "isa").kind,
            FieldKind::Enum(
                ["auto", "sse2", "avx2", "avx512"]
                    .map(String::from)
                    .to_vec()
            )
        );
        field(&mut form, "size_log2").value = FieldValue::Int(30);
        assert!(!form.build_params().unwrap_err().is_empty());
    }

    #[test]
    fn handwritten_schema_and_json_errors() {
        let schema = json!({"type":"object","properties":{
            "a":{"type":"number"},"b":{"type":"boolean"},"c":{"type":"string"},"d":{"type":"array"}}});
        let kinds: Vec<_> = fields_from_schema(&schema, &json!({}))
            .into_iter()
            .map(|f| f.kind)
            .collect();
        assert_eq!(
            kinds,
            vec![
                FieldKind::Number {
                    min: None,
                    max: None
                },
                FieldKind::Boolean,
                FieldKind::Text,
                FieldKind::Json
            ]
        );
        let d = Descriptor {
            id: "x".into(),
            version: "1".into(),
            class: workload_api::WorkloadClass::Cpu,
            name: "x".into(),
            description: String::new(),
            stresses: Vec::new(),
            params_schema: schema,
            default_params: json!({}),
            ops_unit: "op".into(),
            requirements: Default::default(),
            contract_version: workload_api::CONTRACT_VERSION,
        };
        let mut form = FormState::from_descriptor(&d).unwrap();
        field(&mut form, "d").value = FieldValue::Text("[1,2".into());
        let errs = form.build_params().unwrap_err();
        assert!(errs.iter().any(|e| e.contains("invalid JSON")), "{errs:?}");
    }

    #[test]
    fn reset_restores_defaults() {
        let mut form = fft_form();
        let before = form.build_params().unwrap();
        field(&mut form, "isa").value = FieldValue::Text("sse2".into());
        assert_ne!(form.build_params().unwrap(), before);
        form.reset();
        assert_eq!(form.build_params().unwrap(), before);
    }

    #[test]
    fn hidden_fields_are_built_at_their_defaults() {
        let mut form = fft_form();
        let before = form.build_params().unwrap();
        field(&mut form, "isa").value = FieldValue::Text("sse2".into());
        field(&mut form, "rounds").value = FieldValue::Int(-5);
        // `rounds` hidden: its bad value is neither sent nor validated; `isa` shown: sent as set.
        let p = form.build_params_shown(Some(&["isa"])).unwrap();
        assert_eq!(p["isa"], "sse2");
        assert_eq!(p["rounds"], before["rounds"]);
        assert!(form.build_params_shown(Some(&["rounds"])).is_err());
        assert_eq!(form.build_params_shown(None), form.build_params());
    }

    fn form_for(schema: Value) -> FormState {
        let d = Descriptor {
            id: "x".into(),
            version: "1".into(),
            class: workload_api::WorkloadClass::Cpu,
            name: "x".into(),
            description: String::new(),
            stresses: Vec::new(),
            params_schema: schema,
            default_params: json!({}),
            ops_unit: "op".into(),
            requirements: Default::default(),
            contract_version: workload_api::CONTRACT_VERSION,
        };
        FormState::from_descriptor(&d).unwrap()
    }

    fn keys(form: &FormState) -> Vec<&str> {
        form.fields.iter().map(|f| f.key.as_str()).collect()
    }

    #[test]
    fn x_order_and_enum_descriptions() {
        let form = form_for(json!({"$schema":"https://json-schema.org/draft/2020-12/schema","type":"object",
            "additionalProperties":false,"x-order":["b","a"],
            "properties":{"a":{"type":"string","enum":["x","y"],"enumDescriptions":["hx","hy"]},
                "b":{"type":"integer"},"c":{"type":"boolean"}}}));
        assert_eq!(keys(&form), ["b", "a", "c"]);
        let a = form.fields.iter().find(|f| f.key == "a").unwrap();
        assert_eq!(a.option_help, ["hx", "hy"]);
        assert!(form.build_params().is_ok());
    }

    #[test]
    fn selected_option_hints_only_for_hinted_enums() {
        let mut form = form_for(json!({"type":"object","properties":{
            "a":{"type":"string","enum":["x","y"],"enumDescriptions":["hx","hy"]},
            "b":{"type":"string","enum":["p","q"]},
            "c":{"type":"integer"}}}));
        let a = form.fields.iter_mut().find(|f| f.key == "a").unwrap();
        a.value = FieldValue::Text("y".into());
        let hints = selected_option_hints(&form);
        assert_eq!(hints, [(a_label(&form), "y".to_string(), "hy".to_string())]);
    }

    fn a_label(form: &FormState) -> String {
        form.fields.iter().find(|f| f.key == "a").unwrap().label.clone()
    }

    #[test]
    fn mismatched_or_misplaced_enum_descriptions_are_dropped() {
        let form = form_for(json!({"type":"object","properties":{
            "a":{"type":"string","enum":["x","y"],"enumDescriptions":["only one"]},
            "b":{"type":"string","enumDescriptions":["no enum"]},
            "c":{"type":"string","enum":["x","y"],"enumDescriptions":["h",1]}}}));
        assert!(form.fields.iter().all(|f| f.option_help.is_empty()));
    }

    #[test]
    fn x_widget_is_read_from_the_schema() {
        let form = form_for(json!({"type":"object","properties":{
            "a":{"type":"string","x-widget":"volume"},"b":{"type":"string"}}}));
        let widget = |k: &str| form.fields.iter().find(|f| f.key == k).unwrap().widget.clone();
        assert_eq!(widget("a").as_deref(), Some("volume"));
        assert_eq!(widget("b"), None);
        let d = workloads_storage::factories()
            .into_iter()
            .map(|f| f.descriptor())
            .find(|d| d.id == "storage.responsiveness")
            .unwrap();
        let storage = FormState::from_descriptor(&d).unwrap();
        let dir = storage.fields.iter().find(|f| f.key == "dir").unwrap();
        assert_eq!(dir.widget.as_deref(), Some("volume"));
    }

    #[test]
    fn no_x_order_is_alphabetical() {
        let form = form_for(json!({"type":"object","properties":{
            "c":{"type":"integer"},"a":{"type":"integer"},"b":{"type":"integer"}}}));
        assert_eq!(keys(&form), ["a", "b", "c"]);
    }
}
