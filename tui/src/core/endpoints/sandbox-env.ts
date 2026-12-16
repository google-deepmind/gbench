// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Is gbench tui itself running inside a Docker Sandbox (like an agent session)?
// Then localhost is the microVM's own, and the host's model servers are at
// host.docker.internal.

import { existsSync } from "node:fs"

export interface SandboxEnv {
  inside: boolean
  name?: string
}

export function detectSandbox(env: NodeJS.ProcessEnv = process.env, fileExists: (p: string) => boolean = existsSync): SandboxEnv {
  const name = env.SANDBOX_NAME || env.SANDBOX_VM_ID
  if (name) return { inside: true, name }
  if (fileExists("/etc/sandbox-persistent.sh")) return { inside: true }
  return { inside: false }
}
