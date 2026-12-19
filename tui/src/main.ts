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

// gbench tui entry point: the terminal UI. It takes no command; --version and
// --help answer without opening it.

const argv = process.argv.slice(2)
const USAGE = "usage: gbench tui            open the terminal UI\n       gbench tui --version  print the version\n"

const worker = process.env.GBTUI_JOB_WORKER
if (worker && argv.length === 0) {
  // A queued batch job (core/jobs.ts), started by the TUI: not for people to run.
  delete process.env.GBTUI_JOB_WORKER
  const { createServices } = await import("./core/services.ts")
  const { runJob } = await import("./core/jobs.ts")
  process.exitCode = await runJob(createServices(), worker)
} else if (argv.length === 0) {
  const { createServices } = await import("./core/services.ts")
  const { runTui } = await import("./ui/app.ts")
  await runTui(createServices())
} else if (argv.length === 1 && (argv[0] === "--version" || argv[0] === "-V")) {
  const { VERSION } = await import("./assets.ts")
  process.stdout.write(`gbench tui ${VERSION}\n`)
} else if (argv.length === 1 && (argv[0] === "--help" || argv[0] === "-h")) {
  process.stdout.write(USAGE)
} else {
  process.stderr.write(`gbench tui: unexpected argument ${JSON.stringify(argv[0])}\n${USAGE}`)
  process.exitCode = 2
}
