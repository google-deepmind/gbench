#!/usr/bin/env node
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

// gbench tui / gbtui entry point: no arguments → the TUI; anything else → the CLI.

import "./cli/commands/system.ts"
import "./cli/commands/endpoint.ts"
import "./cli/commands/local.ts"
import "./cli/commands/run.ts"
import "./cli/commands/results.ts"
import "./cli/commands/mem.ts"
import "./cli/commands/data.ts"
import "./cli/commands/analysis.ts"
import { dispatch, usage } from "./cli/registry.ts"
import { createServices } from "./core/services.ts"

const argv = process.argv.slice(2)

if (argv.length === 0 || argv[0] === "tui") {
  const { runTui } = await import("./ui/app.ts")
  await runTui(createServices())
} else if (argv[0] === "--help" || argv[0] === "-h" || argv[0] === "help") {
  process.stdout.write(`${usage()}\n`)
} else if (argv[0] === "--version") {
  const { VERSION } = await import("./assets.ts")
  const { SCHEMA_VERSION } = await import("./cli/envelope.ts")
  process.stdout.write(`gbench tui ${VERSION} (agent contract ${SCHEMA_VERSION})\n`)
} else {
  process.exitCode = await dispatch(argv, () => createServices())
}
