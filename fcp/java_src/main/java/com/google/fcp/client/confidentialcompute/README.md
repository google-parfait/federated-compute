# Confidential Compute Client

## Overview

The confidential compute client uploads data from a device to a confidential
aggregation running in a trusted execution environment (TEE). It checks in with
the federated compute server and opens an upload session, verifies the TEE's
attestation against the caller's endorsement options, encrypts the data to the
attested key, and uploads the ciphertext. Only the TEE can decrypt it.

## Requirements

The minimum Android SDK version is 24 (Android 7.0).

-   **API 24 and 25:** the library uses `java.time`, so the app must enable core
    library desugaring.
-   **API 24 to 29:** payload encryption uses AES-GCM-SIV, which the platform
    security provider only implements from API 30. On older versions the app
    must install a provider that implements `AES/GCM-SIV/NoPadding` before the
    first call to `encode`. With Google Play services, call
    `ProviderInstaller.installIfNeeded(context)` (or `installIfNeededAsync`)
    once at startup, for example in `Application.onCreate()`. Without such a
    provider `encode` fails with `PayloadEncodingException` and nothing is
    uploaded. On API 29 the platform provider may already implement it,
    depending on the version of the Conscrypt Mainline module on the device; the
    call is still required because that cannot be relied on.

## Usage Workflow

1.  **Build**: Create a `ConfidentialCompute` with its builder. Set the API key
    and an Android `Context`. The other settings have defaults, including the
    server URL, which comes from `setFlags`.
2.  **Fetch**: Call `workloadSetFetcher().fetch(logSourceName)` for a private
    log source. It checks in, requests task assignments, opens an upload session
    per assigned set and downloads the session's encryption config. It returns
    the workload sets the device may contribute to, each carrying the unverified
    encryption config and endorsements and single-use upload tokens.
3.  **Encode**: For each set, select fresh, uncontributed local data with
    `WorkloadSet.selectorSpec()` and call
    `payloadEncoder().encode(workloadSet, endorsementOptions, inputs)`. This
    verifies the encryption config against your endorsement options, builds the
    checkpoint and encrypts it to the verified key. A verification failure fails
    `encode` with `PayloadEncodingException`. To upload the rows of a SQL query
    result instead, pass its `Cursor` to
    `encode(workloadSet, endorsementOptions, rows)`, or pass a
    `Map<String, ? extends Cursor>` keyed by query name for multi-query plans;
    the encoder closes every cursor when encoding ends, and a workload set with
    a privacy ID requires a `confidential_compute_event_time` column.
4.  **Upload**: Call `payloadUploader().upload(workloadSet, payload)`. Then mark
    the data as contributed or roll it back, as described below.

Every stage returns a `ListenableFuture` and runs its work on the builder's
executor, one call at a time. A call holds no thread while one of its HTTP
requests is in flight or while it waits to poll the server again. Cancelling the
future of a fetch or an upload cancels the request in flight.

The fetcher keeps the population eligibility specs, plans, endorsements and
encryption configs it downloads in a SQLite database in the app's cache
directory, `fcp_resource_cache.db`, and does not download them again until they
expire or are evicted (LRU), as long as
`FcpClientFlags.maxResourceCacheSizeBytes()` is positive (16 MiB by default).
When `HttpTransport.cachesResources()` returns `true`, the fetcher skips this
SQLite cache so resources are not stored twice.

Call `clearResourceCache()` to delete `fcp_resource_cache.db` and its SQLite
sidecars from the cache directory of the application. The process shares this
cache for the configured context. When no cache files exist, the call returns
without opening SQLite. `clearResourceCache()` preserves
sampling-without-replacement history and the seed for privacy IDs, which keeps
DP bounds on contributions intact. It does not clear stores that the caller
manages or caches owned by replaced stages or custom `HttpTransport` engines.

## Your Data Store: Contribute Each Record Once

The data you pass to `encode` must be fresh: records that have never been
contributed to that workload set. The server cannot detect a record uploaded
twice, so this is the caller's job, and getting it wrong breaks the privacy
guarantees of the workloads.

Your data store must use one of two designs for each workload set.

**Hand each record out once.** After a record has been returned for a set, never
return it for that set again, whatever happens to the upload.

**Roll back when nothing was stored.** Mark records as contributed when you
return them for a set, then undo that only when the payload is known not to have
been stored. `PrivateLogger` does this. Roll back when:

-   the upload fails with `UploadAbortedException`, or
-   encoding fails, or you never call `upload`.

In every other case, including any other upload failure, the records count as
contributed and must not be returned for that set again.

## Code Structure

-   `:api` (`com.google.fcp.client.confidentialcompute`): the stage interfaces
    and value types callers use, such as `WorkloadSet` and `EncodedPayload`.
-   `:confidentialcompute`: `ConfidentialCompute` and its builder, which create
    the default stages.
-   `http`: `HttpTransport`, for callers that supply their own HTTP stack, and
    `UrlConnectionHttpTransport`, the default below API 34 or when `HttpEngine`
    is unavailable.
-   `http/cronet`: `CronetHttpTransport`, for callers using Cronet directly.
-   `http/httpengine`: `HttpEngineHttpTransport`, the default on API 34+.
-   `internal/*`: the default stages (`fetch`, `encode`, `upload`), resource
    cache (`cache`), crypto, HTTP transport and sampling without replacement
    (`swor`). Visible only within this package tree.

Callers depend on `:api` and `:confidentialcompute`, plus `http` if they set an
HTTP transport. No target exports another, so each caller lists the targets
whose types it uses.

```
+----------------------------------------------------------------------+
|                         Application / Caller                         |
+----------------------------------------------------------------------+
            |                                          |
            | Builds                                   | Calls stages
            v                                          v
+------------------------------+        +------------------------------+
| :confidentialcompute         |        | :api                         |
| ConfidentialCompute          |        | WorkloadSetFetcher           |
| ConfidentialCompute.Builder  |        | ConfidentialPayloadEncoder   |
+------------------------------+        | ConfidentialPayloadUploader  |
            |                           | WorkloadSet, EncodedPayload  |
            | Creates                   +------------------------------+
            v                                          ^
                                                       | Implements
+----------------------------------------------------------------------+
|                     internal/* (default stages)                      |
|          fetch, encode, upload, cache, crypto, http, swor            |
+----------------------------------------------------------------------+
```

## Replacing a Stage

Pass your own implementation to `setWorkloadSetFetcher`, `setPayloadEncoder` or
`setPayloadUploader`. The builder then creates defaults only for the other
stages, and a setting such as the API key is required only if a default stage
uses it. A replacement encoder verifies `WorkloadSet.encryptionConfig()` and
`WorkloadSet.signedEndorsements()` against the endorsement options passed to
`encode` and encrypts to the verified key; a replacement uploader sends the
payload with `WorkloadSet.uploadTokens()`.

## Privacy IDs

Privacy IDs are per-device, per-workload-set identifiers stored only in the
encrypted portion of an upload, so they are only accessible within the TEE. They
allow a TEE pipeline to group and bound a device's contributions to a
differentially private aggregation across multiple uploads without linking
across workload sets. When a workload set's plan configures a privacy ID,
`encode` writes one into the encrypted checkpoint from a persisted per-device
seed kept out of app backups.

## Sampling Without Replacement

The default fetcher and uploader apply sampling without replacement (SWOR): a
device does not contribute to the same workload set again within the set's SWOR
period. SWOR is on by default and needs the builder's `Context` to store upload
times; `disableSwor()` turns it off. It is needed until every workload in a
workload set uses privacy IDs. See `internal/swor/SworTracker`.

## Diagnostic Events

The default stages report each step of a check-in, task assignment, encode and
upload as a `DiagnosticEvent`. Each event carries a wall-clock timestamp and a
duration measured with a monotonic clock. Events go to the `StabilityMonitor`
passed to `setStabilityMonitor`; the default monitor logs them to logcat at
verbose level. The client does not send events anywhere itself, so the app
decides whether and where to log them.

Most event kinds correspond to a `PhaseLogger` call in the C++ client, so an app
can report similar metrics for both clients. The kinds may change as the client
evolves.

Replaced stages log nothing unless they do so themselves. Querying the inputs is
not a stage, so code that calls the stages directly logs its own `QUERY_*`
events to the same monitor; the private logger connector does this.
