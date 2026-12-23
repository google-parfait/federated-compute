/*
 * Copyright 2024 Google LLC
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

#include "fcp/confidentialcompute/dp_aggregation/domain_spec.h"

#include <cstdint>
#include <utility>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "fcp/aggregation/core/datatype.h"
#include "fcp/aggregation/core/tensor.h"
#include "fcp/aggregation/core/tensor.pb.h"
#include "fcp/aggregation/testing/test_data.h"
#include "fcp/testing/testing.h"

namespace fcp::confidentialcompute {
namespace {

using ::absl_testing::StatusIs;
using ::fcp::aggregation::CreateTestData;
using ::fcp::aggregation::DT_FLOAT;
using ::fcp::aggregation::DT_INT32;
using ::fcp::aggregation::DT_STRING;
using ::fcp::aggregation::string_view;
using ::fcp::aggregation::Tensor;

TEST(DomainSpecTest, IsMember_NumericalTypes) {
  FCP_ASSERT_OK_AND_ASSIGN(
      Tensor t1,
      Tensor::Create(DT_INT32, {3}, CreateTestData<int32_t>({1, 2, 3})));
  FCP_ASSERT_OK_AND_ASSIGN(
      Tensor t2,
      Tensor::Create(DT_FLOAT, {2}, CreateTestData<float>({1.1, 2.2})));

  std::vector<Tensor> tensors;
  tensors.push_back(std::move(t1));
  tensors.push_back(std::move(t2));
  DomainSpec domain_spec(TensorSpan{tensors});

  // Column 0 (INT32)
  FCP_ASSERT_OK_AND_ASSIGN(bool result0_1, domain_spec.IsMember<int32_t>(1, 0));
  EXPECT_TRUE(result0_1);

  FCP_ASSERT_OK_AND_ASSIGN(bool result0_4, domain_spec.IsMember<int32_t>(4, 0));
  EXPECT_FALSE(result0_4);

  // Column 1 (FLOAT)
  FCP_ASSERT_OK_AND_ASSIGN(bool result1_1, domain_spec.IsMember<float>(1.1, 1));
  EXPECT_TRUE(result1_1);

  FCP_ASSERT_OK_AND_ASSIGN(bool result1_3, domain_spec.IsMember<float>(3.3, 1));
  EXPECT_FALSE(result1_3);
}

TEST(DomainSpecTest, IsMember_StringType) {
  FCP_ASSERT_OK_AND_ASSIGN(
      Tensor t1, Tensor::Create(DT_STRING, {2},
                                CreateTestData<string_view>({"abc", "def"})));

  std::vector<Tensor> tensors_str;
  tensors_str.push_back(std::move(t1));
  DomainSpec domain_spec(TensorSpan{tensors_str});

  FCP_ASSERT_OK_AND_ASSIGN(bool result_abc,
                           domain_spec.IsMember<string_view>("abc", 0));
  EXPECT_TRUE(result_abc);

  FCP_ASSERT_OK_AND_ASSIGN(bool result_ghi,
                           domain_spec.IsMember<string_view>("ghi", 0));
  EXPECT_FALSE(result_ghi);
}

TEST(DomainSpecTest, IsMember_WrongType_ReturnsInvalidArgument) {
  FCP_ASSERT_OK_AND_ASSIGN(
      Tensor t1,
      Tensor::Create(DT_INT32, {3}, CreateTestData<int32_t>({1, 2, 3})));
  std::vector<Tensor> tensors_err;
  tensors_err.push_back(std::move(t1));
  DomainSpec domain_spec(TensorSpan{tensors_err});

  auto result = domain_spec.IsMember<float>(1.1, 0);
  EXPECT_THAT(result, StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(DomainSpecTest, IsMember_OutOfBoundsIndex_ReturnsInvalidArgument) {
  FCP_ASSERT_OK_AND_ASSIGN(
      Tensor t1,
      Tensor::Create(DT_INT32, {3}, CreateTestData<int32_t>({1, 2, 3})));
  std::vector<Tensor> tensors_oob;
  tensors_oob.push_back(std::move(t1));
  DomainSpec domain_spec(TensorSpan{tensors_oob});

  EXPECT_THAT(domain_spec.IsMember<int32_t>(1, -1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(domain_spec.IsMember<int32_t>(1, 1),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

TEST(DomainSpecTest, GetColumnDomain_ValidatesOnceAndChecksMembership) {
  FCP_ASSERT_OK_AND_ASSIGN(
      Tensor t1,
      Tensor::Create(DT_INT32, {3}, CreateTestData<int32_t>({10, 20, 30})));
  std::vector<Tensor> tensors;
  tensors.push_back(std::move(t1));
  DomainSpec domain_spec(TensorSpan{tensors});

  FCP_ASSERT_OK_AND_ASSIGN(const TypedColumnDomainSpec<int32_t>* col_domain,
                           domain_spec.GetColumnDomain<int32_t>(0));
  EXPECT_TRUE(col_domain->IsMember(10));
  EXPECT_TRUE(col_domain->IsMember(30));
  EXPECT_FALSE(col_domain->IsMember(15));

  EXPECT_THAT(domain_spec.GetColumnDomain<float>(0),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(domain_spec.GetColumnDomain<int32_t>(-1),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_THAT(domain_spec.GetColumnDomain<int32_t>(1),
              StatusIs(absl::StatusCode::kInvalidArgument));
}

}  // namespace
}  // namespace fcp::confidentialcompute
