/*
 * Copyright 2026 Google LLC
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef FCP_CLIENT_DIAGNOSTICS_DIAGNOSTIC_LOGGER_H_
#define FCP_CLIENT_DIAGNOSTICS_DIAGNOSTIC_LOGGER_H_

namespace fcp::client::diagnostics {

// Codes reported to a DiagnosticLogger. They carry no context, so they must
// be as detailed as possible: some platforms (e.g. Chrome) only see the
// integer value, and the absl::Status details (message, payloads) aren't
// available there. Rules:
//
// - Every distinct failure cause gets its own code. Never reuse a generic
//   code for a new cause: add a new value instead. A generic "unclassified"
//   error code is only a last resort, for failures no code path classified.
// - Values have 4 digits and are grouped by kind: info codes (kInfo...) from
//   1000, successes (kSuccess...) from 2000, and errors (kError...) from 3000,
//   each numbered sequentially. A new value is appended at the end of its
//   kind's range.
// - Values are stable once released: never renumber, and never reuse removed
//   values.
// - Names start with kSuccess for successes, kInfo for normal events that are
//   neither successes nor errors, and kError for errors.
//
// Callers log at most one cause code per failure, where it happens.
enum class DiagnosticCode : int {
  // Never logged; the zero value.
  kUnknown = 0,

  // ----- Info: 1000 and up -----

  // The stored privacy ID seed was corrupt and was dropped or replaced with a
  // new seed; the operation continued.
  kInfoCorruptPrivacyIdSeedReplaced = 1000,

  // The server rejected the eligibility check-in.
  kInfoCheckinRejected = 1001,

  // There were fewer input entries than the workload set's
  // min_output_row_count; the workload set was skipped.
  kInfoInsufficientEntries = 1002,

  // Upload found no entries in the retention window; no check-in was performed.
  kInfoNothingToUpload = 1003,

  // Retention cleanup deleted entries that were never contributed to any
  // workload set.
  kInfoEntriesExpiredUncontributed = 1004,

  // ----- Successes: 2000 and up -----

  // A log entry was stored successfully.
  kSuccessLogged = 2000,

  // A workload set's batch was uploaded and submitted.
  kSuccessUploaded = 2001,

  // ----- Errors: 3000 and up -----

  // A write to a SQLite store found a transaction already open on its shared
  // connection, i.e. one the client opened, and was refused
  // (FAILED_PRECONDITION) instead of joining it. The client must not keep
  // transactions open on a connection it shares with FCP.
  kErrorSqliteTransactionOpen = 3000,

  // Creating a privacy ID seed failed: it couldn't be generated, or the store
  // didn't return a valid seed after storing it.
  kErrorPrivacyIdSeedCreation = 3001,

  // An HTTP request failed without an HTTP response (e.g. a connection, DNS,
  // TLS or timeout error), whatever status the HttpClient reported.
  kErrorHttpTransport = 3002,

  // A request got an HTTP 401 or 403 response.
  kErrorHttpPermissionDenied = 3003,

  // A request got an HTTP 409 response.
  kErrorHttpConflict = 3004,

  // A request got an HTTP 429 (too many requests) response.
  kErrorHttpTooManyRequests = 3005,

  // A request got an HTTP 5xx response.
  kErrorHttpServerError = 3006,

  // A request got an HTTP 4xx response other than 401, 403, 409 and 429.
  kErrorHttpClientError = 3007,

  // A request got a non-2xx HTTP response outside 4xx and 5xx (e.g. an
  // unfollowed 3xx redirect).
  kErrorHttpUnexpectedStatus = 3008,

  // The HttpClientFactory returned no HttpClient.
  kErrorHttpClientUnavailable = 3009,

  // The HttpClient broke its contract (e.g. returned a different number of
  // statuses than it got requests).
  kErrorHttpClientMisbehaved = 3010,

  // A successful response's body was larger than the allowed size.
  kErrorHttpResponseTooLarge = 3011,

  // A URI to request isn't https:// (or http://localhost if allowed), so it
  // isn't requested.
  kErrorInsecureUri = 3012,

  // A request couldn't be built from server-provided values (e.g. a forwarding
  // target, an extra header or an ID).
  kErrorRequestCreation = 3013,

  // A server response or resource couldn't be parsed.
  kErrorInvalidResponse = 3014,

  // A parsed server response lacks a required field.
  kErrorResponseMissingField = 3015,

  // A long-running operation completed with an error.
  kErrorOperationFailed = 3016,

  // A long-running operation wasn't done after the maximum number of polls.
  kErrorOperationTimeout = 3017,

  // A gzipped resource isn't valid gzip.
  kErrorResourceDecompression = 3018,

  // A gzipped resource would decompress to more than the allowed size.
  kErrorResourceDecompressedTooLarge = 3019,

  // A workload set's plan is not supported (e.g. missing an ExampleQuerySpec,
  // unsupported output data type, or reserved output tensor name).
  kErrorUnsupportedWorkloadSet = 3020,

  // A workload set's plan requests rotating privacy IDs (windowing_schedule),
  // which are not supported.
  kErrorPrivacyIdsUnsupported = 3021,

  // A workload set's plan references an unsupported output column.
  kErrorPlanUnknownColumn = 3022,

  // A workload set's plan has no entry output column.
  kErrorPlanMissingEntryColumn = 3023,

  // The server returned no_eligibility_eval_configured, which does not support
  // multiple task assignment.
  kErrorNoEligibilityEvalConfigured = 3024,

  // The workload set fetcher is missing a required dependency (such as
  // server_uri or http_client_factory).
  kErrorFetcherMissingDependency = 3025,

  // The AttestationMeasurementProvider returned an error.
  kErrorAttestationMeasurement = 3026,

  // A task assignment from the server had an empty task name.
  kErrorTaskAssignmentEmptyName = 3027,

  // The server assigned a task that was not requested.
  kErrorTaskAssignmentNotRequested = 3028,

  // The server returned more than one assignment for the same task.
  kErrorTaskAssignmentDuplicate = 3029,

  // A task assignment does not use confidential aggregation.
  kErrorNotConfidentialAggregation = 3030,

  // The payload encoder is missing a required dependency (such as
  // endorsement_options or client_state_store).
  kErrorEncoderMissingDependency = 3031,

  // Attestation verification of the workload set's encryption key or pipeline
  // configuration failed.
  kErrorAttestation = 3032,

  // Compressing the serialized checkpoint failed.
  kErrorCompression = 3033,

  // Encrypting the compressed checkpoint failed.
  kErrorEncryption = 3034,

  // Building or serializing the checkpoint failed.
  kErrorCheckpointSerialization = 3035,

  // The payload uploader is missing a required dependency (such as
  // http_client_factory).
  kErrorUploaderMissingDependency = 3036,

  // Inserting a log entry into LogStorage failed.
  kErrorStorageInsert = 3037,

  // Selecting and marking a batch in LogStorage failed.
  kErrorStorageSelect = 3038,

  // Rolling back a contributed batch in LogStorage failed.
  kErrorStorageRollback = 3039,

  // Deleting expired entries in LogStorage failed.
  kErrorStorageCleanup = 3040,

  // Updating ClientStateStore failed.
  kErrorClientStateUpdate = 3041,

  // Counting pending entries in LogStorage failed.
  kErrorStorageCount = 3042,

  // PrivateLogger::Create rejected an invalid configuration.
  kErrorInvalidConfig = 3043,

  // Serializing an event proto in PrivateLogger::Log failed.
  kErrorSerialization = 3044,

  // PrivateLogger::Upload was called while another upload was already running.
  kErrorUploadAlreadyRunning = 3045,

  // PrivateLogger::Upload was stopped by cancellation.
  kErrorAborted = 3046,

  // The upload byte budget capped a batch below a workload set's
  // min_output_row_count while more entries remained.
  kErrorBatchLimitBelowMinRows = 3047,

  // A workload set's upload failed before the server stored the payload; its
  // entries were rolled back.
  kErrorUploadRequeued = 3048,

  // A workload set's upload failed with an unknown server outcome (or rollback
  // failed); its entries remain marked as contributed.
  kErrorUploadNotRequeued = 3049,
};

// Receives DiagnosticCodes, e.g. to forward them to the platform's
// monitoring. Must be thread-safe if codes are logged from several threads.
// Codes are plain integers; a richer event API may be added later.
class DiagnosticLogger {
 public:
  virtual ~DiagnosticLogger() = default;

  virtual void LogCode(DiagnosticCode code) = 0;
};

// A DiagnosticLogger that drops every code.
class NoOpDiagnosticLogger : public DiagnosticLogger {
 public:
  void LogCode(DiagnosticCode code) override {}
};

}  // namespace fcp::client::diagnostics

#endif  // FCP_CLIENT_DIAGNOSTICS_DIAGNOSTIC_LOGGER_H_
