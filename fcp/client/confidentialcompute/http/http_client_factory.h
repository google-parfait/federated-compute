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
#ifndef FCP_CLIENT_CONFIDENTIALCOMPUTE_HTTP_HTTP_CLIENT_FACTORY_H_
#define FCP_CLIENT_CONFIDENTIALCOMPUTE_HTTP_HTTP_CLIENT_FACTORY_H_

#include <memory>

#include "fcp/client/confidentialcompute/http/http_client.h"

namespace fcp::client::confidentialcompute {

// Creates the HttpClients the confidential compute client uses. Implemented by
// the client (the platform). Must be thread-safe: CreateHttpClient() may be
// called from several threads at once.
class HttpClientFactory {
 public:
  virtual ~HttpClientFactory() = default;

  // Returns a new HttpClient for one operation (e.g. one upload). Never null.
  virtual std::unique_ptr<HttpClient> CreateHttpClient() const = 0;
};

}  // namespace fcp::client::confidentialcompute

#endif  // FCP_CLIENT_CONFIDENTIALCOMPUTE_HTTP_HTTP_CLIENT_FACTORY_H_
