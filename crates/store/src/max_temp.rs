//! Hottest temperature reading of a run, recomputed on read; nothing is persisted.
use crate::link_health::LINK_MAX_SQL;
use crate::{RunId, Store, StoreError};
use rusqlite::{OptionalExtension, params};

/// Hottest temperature reading of a run.
#[derive(Debug, Clone, PartialEq)]
pub struct MaxTemp {
    /// Channel id ("<provider>.<channel>").
    pub channel_id: String,
    /// Human channel name (ChannelDesc.name; falls back to the id when blank).
    pub channel_name: String,
    /// Highest finite value, °C.
    pub value: f64,
}

impl Store {
    /// Max over every `ChannelKind::TemperatureC` channel of the run (from runs.channels_json). Ok(None) when the run has
    /// no temperature channel, no finite sample, or channels_json does not parse. Err(NotFound(id)) for a missing run.
    pub fn max_temperature(&self, id: RunId) -> Result<Option<MaxTemp>, StoreError> {
        let json: String = self
            .conn
            .query_row("SELECT channels_json FROM runs WHERE id = ?1", params![id], |r| r.get(0))
            .optional()?
            .ok_or(StoreError::NotFound(id))?;
        let Ok(channels) = serde_json::from_str::<Vec<telemetry::ChannelDesc>>(&json) else { return Ok(None) };
        let mut best: Option<MaxTemp> = None;
        for ch in channels.iter().filter(|c| c.kind == telemetry::ChannelKind::TemperatureC) {
            let max: Option<f64> = self.conn.query_row(LINK_MAX_SQL, params![id, ch.id], |r| r.get(0))?;
            let Some(value) = max.filter(|v| v.is_finite()) else { continue };
            if best.as_ref().is_none_or(|b| value > b.value) {
                let name = if ch.name.trim().is_empty() { ch.id.clone() } else { ch.name.clone() };
                best = Some(MaxTemp { channel_id: ch.id.clone(), channel_name: name, value });
            }
        }
        Ok(best)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::{RunEvent, RunSpec, RunStatus, RunSummary, SystemInfo};
    use telemetry::{ChannelDesc, ChannelKind, Reading};
    use workload_api::{CONTRACT_VERSION, Descriptor, Mode, Requirements, WorkloadClass};

    fn desc(id: &str, name: &str, kind: ChannelKind) -> ChannelDesc {
        ChannelDesc { id: id.into(), name: name.into(), unit: "x".into(), kind }
    }

    fn reading(channel: &str, value: f64) -> Reading {
        Reading { channel: channel.into(), value }
    }

    /// Records a finished run with the given channels and one telemetry batch per `samples` entry.
    fn record(store: &mut Store, channels: Vec<ChannelDesc>, samples: Vec<Vec<Reading>>) -> RunId {
        let descriptor = Descriptor {
            id: "t.mt".into(),
            version: "1".into(),
            class: WorkloadClass::Cpu,
            name: "mt".into(),
            description: "mt".into(),
            stresses: Vec::new(),
            params_schema: serde_json::json!({"type": "object"}),
            default_params: serde_json::json!({}),
            ops_unit: "op".into(),
            requirements: Requirements::default(),
            contract_version: CONTRACT_VERSION,
        };
        let mut rec = store.recorder();
        let id = rec
            .record(&RunEvent::Started {
                run_id: uuid::Uuid::new_v4(),
                started_at: chrono::Utc::now(),
                spec: RunSpec::new("t.mt", Mode::Bench),
                descriptor,
                resolved_params: serde_json::json!({}),
                threads: 1,
                channels,
                system: SystemInfo::default(),
                affinity: Vec::new(),
                cycle: Vec::new(),
            })
            .unwrap()
            .unwrap();
        for (i, readings) in samples.into_iter().enumerate() {
            rec.record(&RunEvent::Telemetry { t_ns: i as u64 + 1, readings }).unwrap();
        }
        rec.record(&RunEvent::Finished(RunSummary {
            status: RunStatus::Completed,
            wall_ns: 10,
            iterations: 0,
            errors: 0,
            repeats: Vec::new(),
            failure: None,
            hw_errors: 0,
            hw_memory_errors: 0,
            hw_sources: Vec::new(),
            abort: None,
            abandoned_workers: 0,
        }))
        .unwrap();
        rec.finish().unwrap();
        id
    }

    #[test]
    fn max_temperature_picks_hottest_temperature_channel() {
        let mut store = Store::open_in_memory().unwrap();
        let channels = vec![
            desc("a.clock", "Clock", ChannelKind::ClockMhz),
            desc("a.t1", "Package", ChannelKind::TemperatureC),
            desc("a.t2", "  ", ChannelKind::TemperatureC),
            desc("a.t3", "Idle", ChannelKind::TemperatureC),
        ];
        let id = record(
            &mut store,
            channels,
            vec![
                vec![reading("a.clock", 5000.0), reading("a.t1", 60.0), reading("a.t2", 71.5), reading("a.t3", 30.0)],
                vec![reading("a.clock", 5200.0), reading("a.t1", 65.0), reading("a.t2", 70.0), reading("a.t3", 31.0)],
            ],
        );
        let got = store.max_temperature(id).unwrap().unwrap();
        // The blank-named channel wins and falls back to its id; the hotter clock channel is ignored.
        assert_eq!(got, MaxTemp { channel_id: "a.t2".into(), channel_name: "a.t2".into(), value: 71.5 });
    }

    #[test]
    fn max_temperature_tie_keeps_earlier_channel() {
        let mut store = Store::open_in_memory().unwrap();
        let channels = vec![desc("a.t1", "One", ChannelKind::TemperatureC), desc("a.t2", "Two", ChannelKind::TemperatureC)];
        let id = record(&mut store, channels, vec![vec![reading("a.t1", 50.0), reading("a.t2", 50.0)]]);
        assert_eq!(store.max_temperature(id).unwrap().unwrap().channel_id, "a.t1");
    }

    #[test]
    fn max_temperature_none_without_temperature_channel_or_sample() {
        let mut store = Store::open_in_memory().unwrap();
        let no_temp = record(
            &mut store,
            vec![desc("a.clock", "Clock", ChannelKind::ClockMhz)],
            vec![vec![reading("a.clock", 5000.0)]],
        );
        assert_eq!(store.max_temperature(no_temp).unwrap(), None);
        let no_sample = record(&mut store, vec![desc("a.t1", "One", ChannelKind::TemperatureC)], Vec::new());
        assert_eq!(store.max_temperature(no_sample).unwrap(), None);
        let none = record(&mut store, Vec::new(), Vec::new());
        assert_eq!(store.max_temperature(none).unwrap(), None);
    }

    #[test]
    fn max_temperature_unparsable_channels_json_is_none() {
        let mut store = Store::open_in_memory().unwrap();
        let id = record(&mut store, Vec::new(), Vec::new());
        store.conn.execute("UPDATE runs SET channels_json = 'not json' WHERE id = ?1", params![id]).unwrap();
        assert_eq!(store.max_temperature(id).unwrap(), None);
    }

    #[test]
    fn max_temperature_missing_run_is_not_found() {
        let store = Store::open_in_memory().unwrap();
        assert!(matches!(store.max_temperature(42), Err(StoreError::NotFound(42))));
    }
}
