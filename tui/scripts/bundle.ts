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

// Builds the single-file bundle gbench ships: gbench/tui/dist/gbtui.mjs, run by
// `gbench tui` (gbench/tui/__init__.py) with the Node from nodejs-wheel-binaries.
//   npm run bundle   (runs scripts/gen-assets.ts first)
// The output is committed: rebuild it with Node 24 whenever tui/ changes (CI
// checks that the committed file matches a fresh build).

import { build } from "esbuild"
import { readFileSync } from "node:fs"
import { fileURLToPath } from "node:url"

const out = fileURLToPath(new URL("../../gbench/tui/dist/gbtui.mjs", import.meta.url))
const { version } = JSON.parse(readFileSync(new URL("../package.json", import.meta.url), "utf8")) as { version: string }

const banner = [
  `// gbtui ${version}: the terminal UI and agent CLI of gbench (\`gbench tui\`).`,
  "// Generated from tui/ by `npm --prefix tui run bundle`; do not edit.",
  "// Licensed under the Apache License, Version 2.0 (see tui/LICENSE); bundled",
  "// dependencies keep their own licenses (see tui/package-lock.json).",
].join("\n")

await build({
  entryPoints: [fileURLToPath(new URL("../src/main.ts", import.meta.url))],
  outfile: out,
  bundle: true,
  platform: "node",
  format: "esm",
  target: "node24",
  banner: { js: banner },
  legalComments: "eof",
  logLevel: "warning",
})
// Every runtime dependency is ESM. A CommonJS one would reach require(), which
// an ES module lacks: fail here rather than at run time on a user's machine.
if (readFileSync(out, "utf8").includes("__require(")) {
  throw new Error("the bundle calls require(): add a createRequire banner in scripts/bundle.ts")
}
console.log(out)
