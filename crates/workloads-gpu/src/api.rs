//! The `api` selector of `gpu.raster` and `gpu.ray`: one descriptor each, backed by the Vulkan or the D3D12 build of the
//! same generic workload. The chosen API is the only one tried: when it cannot open a usable device the error is
//! `Unsupported` with a hint to try the other one (there is no fallback). Safe code only.
use serde_json::Value;
use workload_api::{ErrorKind, IterationResult, VerifyLevel, VerifyOutcome, WlError, WorkerCtx, Workload};

/// The graphics API a raster or ray workload runs on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Api {
    D3d12,
    Vulkan,
}

impl Api {
    /// The value of the `api` parameter.
    pub(crate) fn name(self) -> &'static str {
        match self {
            Api::D3d12 => "d3d12",
            Api::Vulkan => "vulkan",
        }
    }

    pub(crate) fn other(self) -> Api {
        match self {
            Api::D3d12 => Api::Vulkan,
            Api::Vulkan => Api::D3d12,
        }
    }
}

/// The `api` param: absent = d3d12 (the default); an unknown or non-string value is a Config error.
pub(crate) fn parse_api(params: &Value) -> Result<Api, WlError> {
    match params.get("api") {
        None => Ok(Api::D3d12),
        Some(Value::String(s)) if s == "d3d12" => Ok(Api::D3d12),
        Some(Value::String(s)) if s == "vulkan" => Ok(Api::Vulkan),
        Some(v) => Err(WlError::new(ErrorKind::Config, format!("api must be \"d3d12\" or \"vulkan\", got {v}"))),
    }
}

/// An `Unsupported` error gains " (try api=<other>)"; every other kind is returned unchanged.
pub(crate) fn unavailable_hint(e: WlError, api: Api) -> WlError {
    if e.kind == ErrorKind::Unsupported {
        WlError::new(ErrorKind::Unsupported, format!("{} (try api={})", e.message, api.other().name()))
    } else {
        e
    }
}

type Make = fn() -> Box<dyn Workload>;

/// Picks the backend at `prepare` from the `api` param and delegates everything to it.
pub(crate) struct ApiSwitch {
    vk: Make,
    /// None where there is no D3D12 build (non-Windows).
    dx: Option<Make>,
    inner: Option<Box<dyn Workload>>,
}

impl ApiSwitch {
    pub(crate) fn new(vk: Make, dx: Option<Make>) -> ApiSwitch {
        ApiSwitch { vk, dx, inner: None }
    }
}

impl Workload for ApiSwitch {
    fn prepare(&mut self, ctx: &WorkerCtx, params: &Value) -> Result<(), WlError> {
        let api = parse_api(params)?;
        if let Some(mut old) = self.inner.take() {
            old.teardown();
        }
        let make = match api {
            Api::Vulkan => self.vk,
            Api::D3d12 => match self.dx {
                Some(make) => make,
                None => {
                    return Err(unavailable_hint(
                        WlError::new(ErrorKind::Unsupported, "DirectX 12 needs Windows"),
                        Api::D3d12,
                    ));
                }
            },
        };
        let inner = self.inner.insert(make());
        inner.prepare(ctx, params).map_err(|e| unavailable_hint(e, api))
    }

    fn run_iteration(&mut self, ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
        match self.inner.as_mut() {
            Some(w) => w.run_iteration(ctx),
            None => Err(WlError::new(ErrorKind::Internal, "run_iteration before prepare")),
        }
    }

    fn verify(&mut self, ctx: &WorkerCtx, level: VerifyLevel) -> VerifyOutcome {
        match self.inner.as_mut() {
            Some(w) => w.verify(ctx, level),
            None => VerifyOutcome::Pass,
        }
    }

    fn teardown(&mut self) {
        if let Some(w) = self.inner.as_mut() {
            w.teardown();
        }
    }

    fn describe(&self) -> Option<Value> {
        self.inner.as_ref()?.describe()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::cell::Cell;
    use workload_api::CancelToken;

    fn ctx() -> WorkerCtx {
        WorkerCtx { worker_index: 0, worker_count: 1, seed: 1, cancel: CancelToken::new() }
    }

    #[test]
    fn parse_api_values() {
        assert_eq!(parse_api(&json!({})).unwrap(), Api::D3d12);
        assert_eq!(parse_api(&json!({ "api": "d3d12" })).unwrap(), Api::D3d12);
        assert_eq!(parse_api(&json!({ "api": "vulkan" })).unwrap(), Api::Vulkan);
        for bad in [json!({ "api": "both" }), json!({ "api": 42 }), json!({ "api": null }), json!({ "api": "Vulkan" })] {
            assert_eq!(parse_api(&bad).expect_err(&bad.to_string()).kind, ErrorKind::Config, "{bad}");
        }
        assert_eq!((Api::D3d12.name(), Api::Vulkan.name()), ("d3d12", "vulkan"));
        assert_eq!((Api::D3d12.other(), Api::Vulkan.other()), (Api::Vulkan, Api::D3d12));
    }

    #[test]
    fn unavailable_hint_only_on_unsupported() {
        let u = unavailable_hint(WlError::new(ErrorKind::Unsupported, "no device"), Api::D3d12);
        assert_eq!((u.kind, u.message.as_str()), (ErrorKind::Unsupported, "no device (try api=vulkan)"));
        let u = unavailable_hint(WlError::new(ErrorKind::Unsupported, "no device"), Api::Vulkan);
        assert_eq!(u.message, "no device (try api=d3d12)");
        for kind in [ErrorKind::Config, ErrorKind::Internal, ErrorKind::HardwareFault, ErrorKind::Resource] {
            let e = unavailable_hint(WlError::new(kind, "x"), Api::Vulkan);
            assert_eq!((e.kind, e.message.as_str()), (kind, "x"));
        }
    }

    thread_local! {
        /// Teardowns seen by the stubs of the current test thread.
        static TEARDOWNS: Cell<u32> = const { Cell::new(0) };
    }

    fn teardowns() -> u32 {
        TEARDOWNS.with(Cell::get)
    }

    /// Prepare fails with the given error kind; counts teardowns.
    struct Failing(ErrorKind);

    impl Workload for Failing {
        fn prepare(&mut self, _ctx: &WorkerCtx, _params: &Value) -> Result<(), WlError> {
            Err(WlError::new(self.0, "no usable device"))
        }
        fn run_iteration(&mut self, _ctx: &WorkerCtx) -> Result<IterationResult, WlError> {
            Err(WlError::new(ErrorKind::Internal, "stub"))
        }
        fn verify(&mut self, _ctx: &WorkerCtx, _level: VerifyLevel) -> VerifyOutcome {
            VerifyOutcome::Pass
        }
        fn teardown(&mut self) {
            TEARDOWNS.with(|c| c.set(c.get() + 1));
        }
    }

    fn unsupported() -> Box<dyn Workload> {
        Box::new(Failing(ErrorKind::Unsupported))
    }

    fn config() -> Box<dyn Workload> {
        Box::new(Failing(ErrorKind::Config))
    }

    #[test]
    fn bad_api_is_config_before_any_backend_is_built() {
        fn unreachable_make() -> Box<dyn Workload> {
            panic!("no backend may be built for a bad api");
        }
        let mut w = ApiSwitch::new(unreachable_make, Some(unreachable_make));
        let e = w.prepare(&ctx(), &json!({ "api": "both" })).expect_err("bad api");
        assert_eq!(e.kind, ErrorKind::Config, "{e}");
        assert!(w.describe().is_none());
    }

    #[test]
    fn unavailable_backend_gets_the_other_api_hint_and_no_fallback() {
        let mut w = ApiSwitch::new(unsupported, Some(unsupported));
        let e = w.prepare(&ctx(), &json!({ "api": "vulkan" })).expect_err("unsupported");
        assert_eq!((e.kind, e.message.as_str()), (ErrorKind::Unsupported, "no usable device (try api=d3d12)"));
        let e = w.prepare(&ctx(), &json!({})).expect_err("unsupported");
        assert_eq!(e.message, "no usable device (try api=vulkan)");
        // Other kinds pass through unchanged.
        let mut w = ApiSwitch::new(config, Some(config));
        let e = w.prepare(&ctx(), &json!({ "api": "vulkan" })).expect_err("config");
        assert_eq!((e.kind, e.message.as_str()), (ErrorKind::Config, "no usable device"));
    }

    #[test]
    fn missing_d3d12_build_is_unsupported_with_a_vulkan_hint() {
        let mut w = ApiSwitch::new(config, None);
        let e = w.prepare(&ctx(), &json!({ "api": "d3d12" })).expect_err("no d3d12");
        assert_eq!(e.kind, ErrorKind::Unsupported);
        assert!(e.message.contains("try api=vulkan"), "{e}");
        assert!(e.message.contains("needs Windows"), "{e}");
        // The Vulkan arm is still reachable.
        assert_eq!(w.prepare(&ctx(), &json!({ "api": "vulkan" })).expect_err("config").kind, ErrorKind::Config);
    }

    #[test]
    fn without_a_backend_it_behaves_like_an_unprepared_workload() {
        let mut w = ApiSwitch::new(unsupported, None);
        let e = w.run_iteration(&ctx()).expect_err("unprepared");
        assert_eq!(e.kind, ErrorKind::Internal);
        assert_eq!(w.verify(&ctx(), VerifyLevel::Full), VerifyOutcome::Pass);
        assert!(w.describe().is_none());
        w.teardown();
    }

    #[test]
    fn a_new_prepare_tears_the_previous_backend_down_first() {
        let before = teardowns();
        let mut w = ApiSwitch::new(unsupported, Some(unsupported));
        let _ = w.prepare(&ctx(), &json!({ "api": "vulkan" }));
        assert_eq!(teardowns(), before, "nothing to tear down yet");
        let _ = w.prepare(&ctx(), &json!({ "api": "d3d12" }));
        assert!(teardowns() > before, "the first backend must be torn down");
        let after_second = teardowns();
        w.teardown();
        assert!(teardowns() > after_second, "teardown delegates to the stored backend");
    }
}
