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

// gbench's official contract lives in its repository (docs/cli-reference.md,
// docs/results.md, docs/scaffold-versioning.md, docs/environment-variables.md),
// next to this tui/ folder: gbench tui ships inside gbench, from the same
// commit. $GBENCH_SRC points elsewhere when needed.

import { existsSync, readFileSync } from "node:fs"
import { join } from "node:path"
import { fileURLToPath } from "node:url"

const FILES = ["docs/cli-reference.md", "docs/results.md", "docs/scaffold-versioning.md", "docs/environment-variables.md", "gbench/core/scaffold.py"]

/** The gbench repository holding the contract files; undefined when they are not there. */
export function gbenchSource(): string | undefined {
  const env = process.env.GBENCH_SRC
  if (env && FILES.every((f) => existsSync(join(env, f)))) return env
  // tui/test/contract → the gbench repository root.
  const repo = fileURLToPath(new URL("../../../", import.meta.url))
  return FILES.every((f) => existsSync(join(repo, f))) ? repo : undefined
}

export function read(dir: string, file: string): string {
  return readFileSync(join(dir, file), "utf8")
}
