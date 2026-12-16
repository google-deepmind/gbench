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

// Wires gbench tui together once per process: config, the gbench client, a
// cached probe of this machine and the runner. The TUI and the CLI share it.

import { GbenchClient } from "../gbench/client.ts"
import { Config } from "./config.ts"
import { cachedMachine, type MachineStatus } from "./machine.ts"
import { detectSandbox, type SandboxEnv } from "./endpoints/sandbox-env.ts"
import { resolvePaths } from "./paths.ts"
import { Runner } from "./runner.ts"

export interface Services {
  config: Config
  gbench: GbenchClient
  sandbox: SandboxEnv
  /** This machine's bubblewrap / Docker / architecture (cached for 60 s). */
  machine(force?: boolean): Promise<MachineStatus>
  runner: Runner
  env: NodeJS.ProcessEnv
}

export function createServices(env: NodeJS.ProcessEnv = process.env): Services {
  const config = new Config(resolvePaths(env))
  const gbench = new GbenchClient({ cacheDir: config.paths.cache, env })
  const machine = cachedMachine(env)
  const runner = new Runner({ config, gbench, machine, env })
  return { config, gbench, sandbox: detectSandbox(env), machine, runner, env }
}
