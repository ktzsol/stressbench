/*
 * Stressbench workload plugin ABI, version 1 (C header).
 *
 * This header mirrors crates/plugin-abi/src/lib.rs, which is the NORMATIVE text; a test keeps the two in sync.
 * A plugin is a DLL exporting `stressbench_plugin_entry_v1` (SB_ENTRY_SYMBOL, type SbEntryV1). The host loads it by
 * absolute path, validates the table and never unloads it.
 *
 * Contract summary (see lib.rs for the full wording):
 *  (a) The entry function may be called more than once per process, from any thread, and returns an equivalent table.
 *  (b) Every pointer reachable from the returned SbPluginV1 stays valid for the process lifetime.
 *  (c) create / descriptor reads may be concurrent; one instance is used by one thread at a time.
 *  (d) Never unwind or throw across the boundary (catch everything inside each export).
 *  (e) Out-strings stay valid until the next call on the same instance or destroy; the host copies them at once.
 *  (f) ctx and its cancel callback are valid only during the call.
 *  (g) run_iteration takes roughly 20-100 ms and returns a full iteration or an error; cancellation is enforced
 *      only between iterations.
 *  (h) verify reports faults since the previous verify, then resets.
 *  (i) Abandoned instances (stuck workers) are never torn down or destroyed.
 *  (j) Strings are UTF-8, not NUL-terminated; ptr may be NULL only when len == 0.
 *  (k) descriptor_json is a JSON object of workload descriptor fields without contract_version; the id is
 *      <class>.<vendor>.<name> (class cpu|mem|gpu|storage), vendor "stressbench" is reserved, ids equal to a
 *      built-in are rejected.
 *  (l) teardown may follow a failed prepare; destroy may run without prepare/teardown; describe is called only after
 *      a successful prepare; create returning NULL is a Resource error.
 *  (m) The describe JSON object is stored with the run. For class gpu it SHOULD contain "kind":"gpu", a non-empty
 *      "name", and either "pci_bus_id" ("DDDD:BB:DD.F" hex) or "api" ("vulkan"|"d3d12") with
 *      "vulkan_index"/"d3d12_index" (the GPU's position in the device order: DXGI high-performance order on
 *      Windows, software adapters skipped, for either API); otherwise runs compare as "unresolved" GPU identity.
 *      The key "plugin" is reserved (the host overwrites it).
 */
#ifndef STRESSBENCH_PLUGIN_H
#define STRESSBENCH_PLUGIN_H

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define SB_EXPORT __declspec(dllexport)
#else
#define SB_EXPORT
#endif

#define SB_ABI_VERSION 1u
#define SB_CONTRACT_VERSION 1u
#define SB_ABI_HASH 0xdaa656b8980a1cd6ULL
#define SB_ENTRY_SYMBOL "stressbench_plugin_entry_v1"

/* SbStatus values. */
#define SB_OK 0
#define SB_ERR 1
#define SB_NONE 2

/* Error kinds (SbErrorV1.kind). */
#define SB_KIND_CONFIG 0u
#define SB_KIND_RESOURCE 1u
#define SB_KIND_HARDWARE_FAULT 2u
#define SB_KIND_UNSUPPORTED 3u
#define SB_KIND_INTERNAL 4u

/* Verify levels and outcomes. */
#define SB_VERIFY_QUICK 0u
#define SB_VERIFY_FULL 1u
#define SB_OUTCOME_PASS 0u
#define SB_OUTCOME_FAIL 1u

typedef int32_t SbStatus;

/* Borrowed UTF-8 string (not NUL-terminated). */
typedef struct SbStr {
    const uint8_t* ptr;
    size_t len;
} SbStr;

/* Host information passed to the entry function. */
typedef struct SbHostV1 {
    size_t struct_size;
    uint32_t abi_version;
    SbStr host_version;
} SbHostV1;

/* Per-call worker context. */
typedef struct SbWorkerCtxV1 {
    size_t struct_size;
    uint32_t worker_index;
    uint32_t worker_count;
    uint64_t seed;
    const void* cancel_data;
    bool (*is_cancelled)(const void* cancel_data);
} SbWorkerCtxV1;

/* Error out-parameter. */
typedef struct SbErrorV1 {
    uint32_t kind;
    SbStr message;
} SbErrorV1;

/* Result of one iteration. */
typedef struct SbIterationV1 {
    uint64_t ops;
    uint64_t bytes;
    SbStr extra_json;
} SbIterationV1;

/* Result of a verify call. */
typedef struct SbVerifyV1 {
    uint32_t outcome;
    uint64_t errors;
    SbStr detail;
} SbVerifyV1;

typedef void* (*SbCreateFn)(const void* factory_data);
typedef void (*SbDestroyFn)(void* inst);
typedef SbStatus (*SbPrepareFn)(void* inst, const SbWorkerCtxV1* ctx, SbStr params_json, SbErrorV1* err);
typedef SbStatus (*SbRunIterationFn)(void* inst, const SbWorkerCtxV1* ctx, SbIterationV1* out, SbErrorV1* err);
typedef void (*SbVerifyFn)(void* inst, const SbWorkerCtxV1* ctx, uint32_t level, SbVerifyV1* out);
typedef void (*SbTeardownFn)(void* inst);
typedef SbStatus (*SbDescribeFn)(void* inst, SbStr* out_json);

/* One workload declared by a plugin. create/destroy/prepare/run_iteration/verify are required (non-NULL);
 * teardown and describe are optional (NULL when absent). */
typedef struct SbWorkloadV1 {
    size_t struct_size;
    SbStr descriptor_json;
    const void* factory_data;
    void* (*create)(const void* factory_data);
    void (*destroy)(void* inst);
    SbStatus (*prepare)(void* inst, const SbWorkerCtxV1* ctx, SbStr params_json, SbErrorV1* err);
    SbStatus (*run_iteration)(void* inst, const SbWorkerCtxV1* ctx, SbIterationV1* out, SbErrorV1* err);
    void (*verify)(void* inst, const SbWorkerCtxV1* ctx, uint32_t level, SbVerifyV1* out);
    void (*teardown)(void* inst);
    SbStatus (*describe)(void* inst, SbStr* out_json);
} SbWorkloadV1;

/* The table a plugin returns from its entry function. */
typedef struct SbPluginV1 {
    size_t struct_size;
    uint32_t abi_version;
    uint64_t abi_hash;
    uint32_t contract_version;
    SbStr name;
    SbStr version;
    size_t workload_count;
    const SbWorkloadV1* workloads;
} SbPluginV1;

/* The exported entry function: declare it as
 *   SB_EXPORT const SbPluginV1* stressbench_plugin_entry_v1(const SbHostV1* host);
 */
typedef const SbPluginV1* (*SbEntryV1)(const SbHostV1* host);

#ifdef __cplusplus
}
#endif

#endif /* STRESSBENCH_PLUGIN_H */
