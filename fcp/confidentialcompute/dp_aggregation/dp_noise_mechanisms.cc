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
#include "fcp/confidentialcompute/dp_aggregation/dp_noise_mechanisms.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>

#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "algorithms/numerical-mechanisms.h"
#include "algorithms/partition-selection.h"
#include "fcp/confidentialcompute/dp_aggregation/dp_fedsql_constants.h"

namespace fcp::confidentialcompute {
namespace internal_dp_noise_mechanisms {
using differential_privacy::GaussianPartitionSelection;
using differential_privacy::SafeAdd;

constexpr double kMaxSensitivity = std::numeric_limits<double>::infinity();

// Calculate L1 sensitivity from norm bounds, under replacement DP.
// A non-positive norm bound means it was not specified.
double CalculateL1Sensitivity(int64_t l0_bound, double linfinity_bound,
                              double l1_bound) {
  double l1_sensitivity = kMaxSensitivity;
  if (l0_bound > 0 && linfinity_bound > 0) {
    l1_sensitivity = fmin(l1_sensitivity, 2.0 * l0_bound * linfinity_bound);
  }
  if (l1_bound > 0) {
    l1_sensitivity = fmin(l1_sensitivity, 2.0 * l1_bound);
  }
  return l1_sensitivity;
}

// Calculate L2 sensitivity from norm bounds, under replacement DP.
// A non-positive norm bound means it was not specified.
double CalculateL2Sensitivity(int64_t l0_bound, double linfinity_bound,
                              double l2_bound) {
  double l2_sensitivity = kMaxSensitivity;
  if (l0_bound > 0 && linfinity_bound > 0) {
    l2_sensitivity =
        fmin(l2_sensitivity, sqrt(2.0 * l0_bound) * linfinity_bound);
  }
  if (l2_bound > 0) {
    l2_sensitivity = fmin(l2_sensitivity, 2.0 * l2_bound);
  }
  return l2_sensitivity;
}

// Computes threshold needed when Gaussian noise is used to ensure DP of open-
// domain histograms.
absl::StatusOr<double> CalculateGaussianThreshold(
    double epsilon, double delta_for_noising, double delta_for_thresholding,
    int64_t l0_sensitivity, double linfinity_bound, double l2_sensitivity) {
  ABSL_CHECK(epsilon > 0 && delta_for_noising > 0 &&
             delta_for_thresholding > 0 && l0_sensitivity > 0 &&
             linfinity_bound > 0 && l2_sensitivity > 0)
      << "CalculateGaussianThreshold: All inputs must be positive";
  ABSL_CHECK(delta_for_noising < 1) << "CalculateGaussianThreshold: "
                                    << "delta_for_noising must be less than 1.";
  ABSL_CHECK(delta_for_thresholding < 1)
      << "CalculateGaussianThreshold: "
      << "delta_for_thresholding must be less than 1.";

  double stdev = differential_privacy::GaussianMechanism::CalculateStddev(
      epsilon, delta_for_noising, l2_sensitivity);
  ABSL_ASSIGN_OR_RETURN(
      double library_threshold,
      GaussianPartitionSelection::CalculateThresholdFromStddev(
          stdev, delta_for_thresholding, l0_sensitivity));

  return SafeAdd(linfinity_bound - 1, library_threshold).value;
}

// Computes threshold needed when Laplace noise is used to ensure DP of open-
// domain histograms.
absl::StatusOr<double> CalculateLaplaceThreshold(double epsilon, double delta,
                                                 int64_t l0_sensitivity,
                                                 double linfinity_bound,
                                                 double l1_sensitivity) {
  ABSL_CHECK(epsilon > 0 && delta > 0 && l0_sensitivity > 0 &&
             linfinity_bound > 0 && l1_sensitivity > 0)
      << "CalculateLaplaceThreshold: All inputs must be positive";
  ABSL_CHECK(delta < 1) << "CalculateLaplaceThreshold: delta must be less "
                        << "than 1";

  // If probability of failing to drop a small value is
  // 1- pow(1 - delta, 1 / l0_sensitivity)
  // then the overall privacy failure probability is delta
  // Below: numerically stable version of 1- pow(1 - delta, 1 / l0_sensitivity)
  // Adapted from PartitionSelectionStrategy::CalculateAdjustedDelta.
  double adjusted_delta = -std::expm1(log1p(-delta) / l0_sensitivity);

  double laplace_tail_bound;
  if (adjusted_delta > 0.5) {
    laplace_tail_bound =
        (l1_sensitivity / epsilon) * std::log(2 * (1 - adjusted_delta));
  } else {
    laplace_tail_bound =
        -(l1_sensitivity / epsilon) * (std::log(2 * adjusted_delta));
  }

  return linfinity_bound + laplace_tail_bound;
}
}  // namespace internal_dp_noise_mechanisms

// Given parameters for an DP aggregation, create a Gaussian mechanism for that
// aggregation (or return error status). If threshold_by_value is true, then
// split delta and compute a post-aggregation threshold.
absl::StatusOr<DPHistogramBundle> CreateGaussianMechanism(
    double epsilon, double delta, int64_t l0_bound, double linfinity_bound,
    double l2_bound, bool threshold_by_value) {
  if (epsilon <= 0 || epsilon >= kEpsilonThreshold) {
    return absl::InvalidArgumentError(
        absl::StrCat("CreateGaussianMechanism: Epsilon must be positive "
                     "and smaller than ",
                     kEpsilonThreshold));
  }
  if (delta <= 0 || delta >= 1) {
    return absl::InvalidArgumentError(
        "CreateGaussianMechanism: Delta must lie within (0, 1).");
  }

  // The following parameter determines how much of delta is consumed for
  // thresholding (when threshold_by_value is true). Currently set to 0.5, but
  // this could be optimized down the line.
  double fractionForThresholding = threshold_by_value ? 0.5 : 0.0;
  double delta_for_thresholding = delta * fractionForThresholding;
  double delta_for_noising = delta - delta_for_thresholding;

  double l2_sensitivity = internal_dp_noise_mechanisms::CalculateL2Sensitivity(
      l0_bound, linfinity_bound, l2_bound);

  differential_privacy::GaussianMechanism::Builder gaussian_builder;
  gaussian_builder.SetL2Sensitivity(l2_sensitivity)
      .SetEpsilon(epsilon)
      .SetDelta(delta_for_noising);

  DPHistogramBundle dp_histogram;
  ABSL_ASSIGN_OR_RETURN(dp_histogram.mechanism, gaussian_builder.Build());
  dp_histogram.use_laplace = false;

  if (threshold_by_value) {
    bool valid_linf = linfinity_bound > 0 && std::isfinite(linfinity_bound);
    bool valid_l0 = l0_bound > 0 && std::isfinite(l0_bound);

    if (!valid_l0 || !valid_linf) {
      return absl::InvalidArgumentError(
          "CreateGaussianMechanism: Open-domain DP "
          "histogram algorithm requires valid l0_bound "
          "and linfinity_bound.");
    }
    if (l0_bound > std::numeric_limits<int64_t>::max() / 2) {
      return absl::InvalidArgumentError(
          "CreateGaussianMechanism: l0_bound is too large, as it will cause "
          "overflow when calculating sensitivity.");
    }
    // If delta is subnormal (e.g. std::numeric_limits<double>::denorm_min()),
    // the previous check passes but an underflow occurs when splitting delta.
    if (delta_for_noising <= 0 || delta_for_thresholding <= 0) {
      return absl::InvalidArgumentError(
          "CreateGaussianMechanism: delta_for_noising or "
          "delta_for_thresholding is too close to 0.");
    }

    // Calculate the threshold which we will impose on noisy sums.
    // Note that l0_sensitivity = 2 * l0_bound because we target replacement DP.
    ABSL_ASSIGN_OR_RETURN(
        dp_histogram.threshold,
        internal_dp_noise_mechanisms::CalculateGaussianThreshold(
            epsilon, delta_for_noising, delta_for_thresholding,
            /*l0_sensitivity=*/2 * l0_bound, linfinity_bound, l2_sensitivity));
  }
  return dp_histogram;
}

// Given parameters for an DP aggregation, create a Laplace mechanism for that
// aggregation (or return error status).
absl::StatusOr<DPHistogramBundle> CreateLaplaceMechanism(
    double epsilon, double delta, int64_t l0_bound, double linfinity_bound,
    double l1_bound, bool threshold_by_value) {
  if (epsilon <= 0 || epsilon >= kEpsilonThreshold) {
    return absl::InvalidArgumentError(
        absl::StrCat("CreateLaplaceMechanism: Epsilon must be positive "
                     "and smaller than ",
                     kEpsilonThreshold));
  }

  double l1_sensitivity = internal_dp_noise_mechanisms::CalculateL1Sensitivity(
      l0_bound, linfinity_bound, l1_bound);

  differential_privacy::LaplaceMechanism::Builder laplace_builder;
  laplace_builder.SetL1Sensitivity(l1_sensitivity).SetEpsilon(epsilon);

  DPHistogramBundle dp_histogram;
  ABSL_ASSIGN_OR_RETURN(dp_histogram.mechanism, laplace_builder.Build());
  dp_histogram.use_laplace = true;

  if (threshold_by_value) {
    bool valid_linf = linfinity_bound > 0 && std::isfinite(linfinity_bound);
    bool valid_l0 = l0_bound > 0 && std::isfinite(l0_bound);
    bool valid_delta = delta > 0 && delta < 1;

    if (!valid_delta || !valid_l0 || !valid_linf) {
      return absl::InvalidArgumentError(
          "CreateLaplaceMechanism: Open-domain DP "
          "histogram algorithm requires valid delta, "
          "l0_bound, and linfinity_bound.");
    }
    if (l0_bound > std::numeric_limits<int64_t>::max() / 2) {
      return absl::InvalidArgumentError(
          "CreateLaplaceMechanism: l0_bound is too large, as it will cause "
          "overflow when calculating sensitivity.");
    }
    // Calculate the threshold which we will impose on noisy sums.
    // Note that l0_sensitivity = 2 * l0_bound because we target replacement DP.
    ABSL_ASSIGN_OR_RETURN(
        dp_histogram.threshold,
        internal_dp_noise_mechanisms::CalculateLaplaceThreshold(
            epsilon, delta, 2 * l0_bound, linfinity_bound, l1_sensitivity));
  }

  return dp_histogram;
}

// Given parameters for an DP histogram aggregation, create a mechanism for that
// aggregation (or return error status). The mechanism will be either Laplace
// or Gaussian, whichever has less variance for the same DP parameters.
absl::StatusOr<DPHistogramBundle> CreateDPHistogramBundle(
    double epsilon, double delta, int64_t l0_bound, double linfinity_bound,
    double l1_bound, double l2_bound, bool threshold_by_value) {
  // First we determine if we are able to make Gaussian or Laplace mechanisms
  // from the given parameters.
  double l1_sensitivity = internal_dp_noise_mechanisms::CalculateL1Sensitivity(
      l0_bound, linfinity_bound, l1_bound);
  double l2_sensitivity = internal_dp_noise_mechanisms::CalculateL2Sensitivity(
      l0_bound, linfinity_bound, l2_bound);
  bool laplace_is_possible =
      (epsilon > 0 && epsilon < kEpsilonThreshold &&
       l1_sensitivity != internal_dp_noise_mechanisms::kMaxSensitivity);
  bool gaussian_is_possible =
      (epsilon > 0 && epsilon < kEpsilonThreshold && delta > 0 && delta < 1 &&
       l2_sensitivity != internal_dp_noise_mechanisms::kMaxSensitivity);

  if (!laplace_is_possible && !gaussian_is_possible) {
    return absl::InvalidArgumentError(absl::StrCat(
        "CreateDPHistogramBundle: Unable to make either a Laplace or a"
        " Gaussian DP mechanism. Relevant parameters:"
        "\n l0_bound: ",
        l0_bound, "\n linfinity_bound: ", linfinity_bound,
        "\n l1_bound: ", l1_bound, "\n l2_bound: ", l2_bound,
        "\n epsilon: ", epsilon, "\n delta: ", delta));
  }

  // When only one mechanism can be made, make it.
  if (!laplace_is_possible && gaussian_is_possible) {
    return CreateGaussianMechanism(epsilon, delta, l0_bound, linfinity_bound,
                                   l2_bound, threshold_by_value);
  }
  if (laplace_is_possible && !gaussian_is_possible) {
    return CreateLaplaceMechanism(epsilon, delta, l0_bound, linfinity_bound,
                                  l1_bound, threshold_by_value);
  }

  // When both mechanisms can be made, use the one with smaller variance.
  // This is a simple heuristic that will minimize average error across the
  // domain of composite keys. An alternative would be to minimize the
  // maximum error using tail bounds.

  auto laplace_mechanism = CreateLaplaceMechanism(
      epsilon, delta, l0_bound, linfinity_bound, l1_bound, threshold_by_value);
  auto gaussian_mechanism = CreateGaussianMechanism(
      epsilon, delta, l0_bound, linfinity_bound, l2_bound, threshold_by_value);
  if (!laplace_mechanism.ok() && !gaussian_mechanism.ok()) {
    auto error_message = absl::StrCat(
        "CreateDPHistogramBundle: Both Laplace and Gaussian "
        "mechanisms failed to be created. Laplace error: ",
        laplace_mechanism.status().ToString(),
        "\n Gaussian error: ", gaussian_mechanism.status().ToString());
    if (laplace_mechanism.status().code() ==
            absl::StatusCode::kInvalidArgument ||
        gaussian_mechanism.status().code() ==
            absl::StatusCode::kInvalidArgument) {
      return absl::InvalidArgumentError(error_message);
    }
    return absl::InternalError(error_message);
  }

  // When only one mechanism was successfully created, return it.
  if (!laplace_mechanism.ok() && gaussian_mechanism.ok()) {
    return gaussian_mechanism;
  }
  if (laplace_mechanism.ok() && !gaussian_mechanism.ok()) {
    return laplace_mechanism;
  }

  // When both mechanisms are possible, choose the one with smaller variance.
  if (gaussian_mechanism->mechanism->GetVariance() <
      laplace_mechanism->mechanism->GetVariance()) {
    return gaussian_mechanism;
  }
  return laplace_mechanism;
}

PositiveLaplaceMechanism::PositiveLaplaceMechanism(
    std::unique_ptr<differential_privacy::NumericalMechanism>&& mechanism,
    double offset)
    : mechanism_(std::move(mechanism)),
      offset_for_doubles_(offset),
      offset_for_integers_(static_cast<int64_t>(std::ceil(offset))) {}

double PositiveLaplaceMechanism::AddDoubleNoise(double value) {
  // If we shift the result of the Laplace mechanism by a positive offset, it
  // drives down the probability that the noised value is less than the input.
  double noisy_value =
      mechanism_->AddNoise<double>(value) + offset_for_doubles_;
  // But we want the probability to be 0, so we reset the noisy value to be
  // `value` when it dips below. This manipulation of the distribution forces
  // us to use delta > 0; refer to Create to understand how offset is chosen
  // to achieve the target delta.
  return (noisy_value < value) ? value : noisy_value;
}

int64_t PositiveLaplaceMechanism::AddIntNoise(int64_t value) {
  int64_t noisy_value =
      differential_privacy::SafeAdd<int64_t>(
          mechanism_->AddNoise<int64_t>(value), offset_for_integers_)
          .value;
  return (noisy_value < value) ? value : noisy_value;
}

absl::StatusOr<std::unique_ptr<PositiveLaplaceMechanism>>
PositiveLaplaceMechanism::Create(double epsilon, double delta,
                                 double sensitivity) {
  bool valid_epsilon = epsilon > 0 && epsilon < kEpsilonThreshold;
  bool valid_delta = delta > 0 && delta < 1;

  if (!valid_epsilon) {
    return absl::InvalidArgumentError(absl::StrCat(
        "PositiveLaplaceMechanism::Create: Epsilon must be positive "
        "and smaller than ",
        kEpsilonThreshold));
  }
  if (!valid_delta) {
    return absl::InvalidArgumentError(
        "PositiveLaplaceMechanism::Create: Delta must be within (0, 1).");
  }
  if (sensitivity <= 0) {
    return absl::InvalidArgumentError(
        "PositiveLaplaceMechanism::Create: Sensitivity must be positive.");
  }

  differential_privacy::LaplaceMechanism::Builder builder;
  builder.SetL1Sensitivity(sensitivity).SetEpsilon(epsilon);
  ABSL_ASSIGN_OR_RETURN(auto mechanism, builder.Build());

  // When we feed `x` to PositiveLaplaceMechanism::AddNoise, the numbers in the
  // interval I := [`x`, `x+sensitivity`] are possible outputs. But when we feed
  // in `x+sensitivity`, only `x+sensitivity` is a possible output because we
  // reset smaller values to that value.
  // We set `offset` such that `delta` is an upper bound on the probability
  // mass placed on I by PositiveLaplaceMechanism::AddNoise(x).
  double offset = sensitivity + std::abs(mechanism->Quantile(delta));

  if (!std::isfinite(offset) ||
      offset >= static_cast<double>(std::numeric_limits<int64_t>::max())) {
    return absl::InvalidArgumentError(
        "PositiveLaplaceMechanism::Create: Input parameters yield an offset "
        "that exceeds the int64_t range; please use less extreme values.");
  }

  return std::make_unique<PositiveLaplaceMechanism>(std::move(mechanism),
                                                    offset);
}

}  // namespace fcp::confidentialcompute
