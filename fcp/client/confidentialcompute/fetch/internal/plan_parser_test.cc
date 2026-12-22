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
#include "fcp/client/confidentialcompute/fetch/internal/plan_parser.h"

#include <string>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "fcp/client/confidentialcompute/fetch/workload_set.h"
#include "fcp/client/diagnostics/diagnostic_logger.h"
#include "fcp/client/diagnostics/test_diagnostic_loggers.h"
#include "fcp/confidentialcompute/constants.h"
#include "fcp/protos/data_type.pb.h"
#include "fcp/protos/plan.pb.h"

namespace fcp::client::confidentialcompute::internal {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::fcp::client::diagnostics::DiagnosticCode;
using ::fcp::client::diagnostics::RecordingDiagnosticLogger;
using ::google::internal::federated::plan::ClientOnlyPlan;
using ::google::internal::federated::plan::DataType;
using ::google::internal::federated::plan::ExampleQuerySpec;
using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::Pair;

TEST(PlanParserTest, ParsesValidPlanWithMultipleQueriesAndSuffixes) {
  ClientOnlyPlan plan;
  ExampleQuerySpec* spec = plan.mutable_phase()->mutable_example_query_spec();

  ExampleQuerySpec::ExampleQuery* query1 = spec->add_example_queries();
  query1->set_min_output_row_count(3);
  ExampleQuerySpec::OutputVectorSpec entry_spec;
  entry_spec.set_vector_name(
      absl::StrCat("q1/", fcp::confidential_compute::kPrivateLoggerEntryKey));
  entry_spec.set_data_type(DataType::BYTES);
  (*query1->mutable_output_vector_specs())["out_entry"] = entry_spec;

  ExampleQuerySpec::ExampleQuery* query2 = spec->add_example_queries();
  query2->set_min_output_row_count(10);
  ExampleQuerySpec::OutputVectorSpec time_spec;
  time_spec.set_vector_name(
      absl::StrCat("q2/", fcp::confidential_compute::kEventTimeColumnName));
  time_spec.set_data_type(DataType::STRING);
  (*query2->mutable_output_vector_specs())["out_time"] = time_spec;

  RecordingDiagnosticLogger logger;
  absl::StatusOr<PlanInfo> info =
      ExtractPlanInfo(plan.SerializeAsString(), logger);
  ASSERT_THAT(info, IsOk());
  EXPECT_THAT(
      info->output_vector_names,
      ElementsAre(
          Pair("out_entry",
               absl::StrCat("q1/",
                            fcp::confidential_compute::kPrivateLoggerEntryKey)),
          Pair("out_time",
               absl::StrCat("q2/",
                            fcp::confidential_compute::kEventTimeColumnName))));
  EXPECT_EQ(info->min_output_row_count, 10);
  EXPECT_EQ(info->privacy_id_mode, PrivacyIdMode::kNone);
  EXPECT_THAT(logger.codes(), IsEmpty());
}

TEST(PlanParserTest, StaticPrivacyIdConfigSetsStaticMode) {
  ClientOnlyPlan plan;
  ExampleQuerySpec* spec = plan.mutable_phase()->mutable_example_query_spec();
  spec->mutable_privacy_id_config();
  ExampleQuerySpec::OutputVectorSpec entry_spec;
  entry_spec.set_vector_name(fcp::confidential_compute::kPrivateLoggerEntryKey);
  entry_spec.set_data_type(DataType::STRING);
  (*spec->add_example_queries()->mutable_output_vector_specs())["entry"] =
      entry_spec;

  RecordingDiagnosticLogger logger;
  absl::StatusOr<PlanInfo> info =
      ExtractPlanInfo(plan.SerializeAsString(), logger);
  ASSERT_THAT(info, IsOk());
  EXPECT_EQ(info->privacy_id_mode, PrivacyIdMode::kStatic);
  EXPECT_THAT(logger.codes(), IsEmpty());
}

TEST(PlanParserTest, RejectsUnparseablePlan) {
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(ExtractPlanInfo("not a proto", logger),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorInvalidResponse));
}

TEST(PlanParserTest, RejectsMissingExampleQuerySpec) {
  ClientOnlyPlan plan;
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(ExtractPlanInfo(plan.SerializeAsString(), logger),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorUnsupportedWorkloadSet));
}

TEST(PlanParserTest, RejectsEmptyExampleQueries) {
  ClientOnlyPlan plan;
  plan.mutable_phase()->mutable_example_query_spec();
  RecordingDiagnosticLogger logger;
  EXPECT_THAT(ExtractPlanInfo(plan.SerializeAsString(), logger),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorUnsupportedWorkloadSet));
}

TEST(PlanParserTest, RejectsRotatingPrivacyIds) {
  ClientOnlyPlan plan;
  ExampleQuerySpec* spec = plan.mutable_phase()->mutable_example_query_spec();
  spec->mutable_privacy_id_config()->mutable_windowing_schedule();
  ExampleQuerySpec::OutputVectorSpec entry_spec;
  entry_spec.set_vector_name(fcp::confidential_compute::kPrivateLoggerEntryKey);
  entry_spec.set_data_type(DataType::STRING);
  (*spec->add_example_queries()->mutable_output_vector_specs())["entry"] =
      entry_spec;

  RecordingDiagnosticLogger logger;
  EXPECT_THAT(ExtractPlanInfo(plan.SerializeAsString(), logger),
              StatusIs(absl::StatusCode::kUnimplemented));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorPrivacyIdsUnsupported));
}

TEST(PlanParserTest, RejectsReservedPrivacyIdOutputNameWithStaticPrivacyId) {
  ClientOnlyPlan plan;
  ExampleQuerySpec* spec = plan.mutable_phase()->mutable_example_query_spec();
  spec->mutable_privacy_id_config();
  ExampleQuerySpec::ExampleQuery* query = spec->add_example_queries();
  ExampleQuerySpec::OutputVectorSpec entry_spec;
  entry_spec.set_vector_name(fcp::confidential_compute::kPrivateLoggerEntryKey);
  entry_spec.set_data_type(DataType::STRING);
  (*query->mutable_output_vector_specs())["entry"] = entry_spec;
  ExampleQuerySpec::OutputVectorSpec reserved_spec;
  reserved_spec.set_vector_name(
      fcp::confidential_compute::kEventTimeColumnName);
  reserved_spec.set_data_type(DataType::STRING);
  (*query->mutable_output_vector_specs())
      [fcp::confidential_compute::kPrivacyIdColumnName] = reserved_spec;

  RecordingDiagnosticLogger logger;
  EXPECT_THAT(ExtractPlanInfo(plan.SerializeAsString(), logger),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorUnsupportedWorkloadSet));
}

TEST(PlanParserTest, RejectsUnsupportedDataType) {
  ClientOnlyPlan plan;
  ExampleQuerySpec::OutputVectorSpec entry_spec;
  entry_spec.set_vector_name(fcp::confidential_compute::kPrivateLoggerEntryKey);
  entry_spec.set_data_type(DataType::INT64);
  (*plan.mutable_phase()
        ->mutable_example_query_spec()
        ->add_example_queries()
        ->mutable_output_vector_specs())["entry"] = entry_spec;

  RecordingDiagnosticLogger logger;
  EXPECT_THAT(ExtractPlanInfo(plan.SerializeAsString(), logger),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorUnsupportedWorkloadSet));
}

TEST(PlanParserTest, RejectsUnknownColumn) {
  ClientOnlyPlan plan;
  ExampleQuerySpec::ExampleQuery* query =
      plan.mutable_phase()->mutable_example_query_spec()->add_example_queries();
  ExampleQuerySpec::OutputVectorSpec entry_spec;
  entry_spec.set_vector_name(fcp::confidential_compute::kPrivateLoggerEntryKey);
  entry_spec.set_data_type(DataType::STRING);
  (*query->mutable_output_vector_specs())["entry"] = entry_spec;
  ExampleQuerySpec::OutputVectorSpec unknown_spec;
  unknown_spec.set_vector_name("other_column");
  unknown_spec.set_data_type(DataType::STRING);
  (*query->mutable_output_vector_specs())["other"] = unknown_spec;

  RecordingDiagnosticLogger logger;
  EXPECT_THAT(ExtractPlanInfo(plan.SerializeAsString(), logger),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorPlanUnknownColumn));
}

TEST(PlanParserTest, RejectsMissingEntryColumn) {
  ClientOnlyPlan plan;
  ExampleQuerySpec::OutputVectorSpec time_spec;
  time_spec.set_vector_name(fcp::confidential_compute::kEventTimeColumnName);
  time_spec.set_data_type(DataType::STRING);
  (*plan.mutable_phase()
        ->mutable_example_query_spec()
        ->add_example_queries()
        ->mutable_output_vector_specs())["time"] = time_spec;

  RecordingDiagnosticLogger logger;
  EXPECT_THAT(ExtractPlanInfo(plan.SerializeAsString(), logger),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorPlanMissingEntryColumn));
}

TEST(PlanParserTest, RejectsDirectExampleQueryAlone) {
  ClientOnlyPlan plan;
  plan.mutable_phase()
      ->mutable_example_query_spec()
      ->add_example_queries()
      ->set_direct_output_tensor_name("direct_out");

  RecordingDiagnosticLogger logger;
  EXPECT_THAT(ExtractPlanInfo(plan.SerializeAsString(), logger),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorUnsupportedWorkloadSet));
}

TEST(PlanParserTest, RejectsDirectExampleQueryMixedWithStructuredQuery) {
  ClientOnlyPlan plan;
  ExampleQuerySpec* spec = plan.mutable_phase()->mutable_example_query_spec();
  ExampleQuerySpec::OutputVectorSpec entry_spec;
  entry_spec.set_vector_name(fcp::confidential_compute::kPrivateLoggerEntryKey);
  entry_spec.set_data_type(DataType::STRING);
  (*spec->add_example_queries()->mutable_output_vector_specs())["entry"] =
      entry_spec;
  spec->add_example_queries()->set_direct_output_tensor_name("direct_out");

  RecordingDiagnosticLogger logger;
  EXPECT_THAT(ExtractPlanInfo(plan.SerializeAsString(), logger),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorUnsupportedWorkloadSet));
}

TEST(PlanParserTest, RejectsEmptyOutputTensorName) {
  ClientOnlyPlan plan;
  ExampleQuerySpec::OutputVectorSpec entry_spec;
  entry_spec.set_vector_name(fcp::confidential_compute::kPrivateLoggerEntryKey);
  entry_spec.set_data_type(DataType::STRING);
  (*plan.mutable_phase()
        ->mutable_example_query_spec()
        ->add_example_queries()
        ->mutable_output_vector_specs())[""] = entry_spec;

  RecordingDiagnosticLogger logger;
  EXPECT_THAT(ExtractPlanInfo(plan.SerializeAsString(), logger),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorUnsupportedWorkloadSet));
}

TEST(PlanParserTest, RejectsDuplicateOutputTensorNameAcrossQueries) {
  ClientOnlyPlan plan;
  ExampleQuerySpec* spec = plan.mutable_phase()->mutable_example_query_spec();
  ExampleQuerySpec::OutputVectorSpec entry_spec;
  entry_spec.set_vector_name(fcp::confidential_compute::kPrivateLoggerEntryKey);
  entry_spec.set_data_type(DataType::STRING);
  (*spec->add_example_queries()->mutable_output_vector_specs())["dup"] =
      entry_spec;
  ExampleQuerySpec::OutputVectorSpec time_spec;
  time_spec.set_vector_name(fcp::confidential_compute::kEventTimeColumnName);
  time_spec.set_data_type(DataType::STRING);
  (*spec->add_example_queries()->mutable_output_vector_specs())["dup"] =
      time_spec;

  RecordingDiagnosticLogger logger;
  EXPECT_THAT(ExtractPlanInfo(plan.SerializeAsString(), logger),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(logger.codes(),
              ElementsAre(DiagnosticCode::kErrorUnsupportedWorkloadSet));
}

}  // namespace
}  // namespace fcp::client::confidentialcompute::internal
