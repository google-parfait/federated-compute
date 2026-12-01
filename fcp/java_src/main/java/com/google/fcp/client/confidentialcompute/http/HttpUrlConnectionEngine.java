// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
package com.google.fcp.client.confidentialcompute.http;

import java.io.IOException;
import java.net.HttpURLConnection;
import java.net.URL;

/**
 * Opens the {@link HttpURLConnection}s of a {@link UrlConnectionHttpTransport}. Lets a caller run
 * that transport on default URL connections, a Cronet engine, or a test fake.
 */
@FunctionalInterface
public interface HttpUrlConnectionEngine {
  /** Opens connections via {@link URL#openConnection()}. */
  HttpUrlConnectionEngine DEFAULT = url -> (HttpURLConnection) url.openConnection();

  /**
   * Opens, but does not connect, an HttpURLConnection for url; the caller sets method, headers and
   * timeouts.
   */
  HttpURLConnection openConnection(URL url) throws IOException;
}
