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

import { test } from "node:test"
import assert from "node:assert/strict"
import { buildScript, buildUntilReady, buildWarnings, describePlan, parseChecks, type InfraPlan } from "../../src/core/provision.ts"
import type { Services } from "../../src/core/services.ts"

// Reasons as gbench 0.6.0's preflight words them.
const checks = [
  { name: "docker daemon", ok: true, kind: "global" },
  { name: "gsm8k", ok: true, kind: "suite" },
  { name: "aime", ok: false, kind: "suite", reason: "image 'gbench-matharena:b89f2f0a' not found. Build the grader image LOCALLY (gbench never pulls it):   docker build -t gbench-matharena:b89f2f0a -f docker/matharena.Dockerfile docker " },
  { name: "hmmt", ok: false, kind: "suite", reason: "image 'gbench-matharena:b89f2f0a' not found. Build the grader image LOCALLY (gbench never pulls it):   docker build -t gbench-matharena:b89f2f0a -f docker/matharena.Dockerfile docker " },
  { name: "bfcl", ok: false, kind: "suite", reason: "the BFCL harness image 'gbench-bfcl:2026.3.23' is not built. Build it LOCALLY from the gbench repository root (gbench never pulls it): `docker build -t gbench-bfcl:2026.3.23 -f gbench/docker/bfcl.Dockerfile gbench/docker`." },
  { name: "multipl_e", ok: false, kind: "suite", reason: "image 'gbench-multipl-e:3025a531' not found. Build the evaluator LOCALLY:   docker build -t gbench-multipl-e-src:3025a531 -f docker/multipl_e.Dockerfile docker   docker run --rm gbench-multipl-e-src:3025a531 | docker build -t gbench-multipl-e:3025a531 - See docs/evals/multipl_e.md" },
  { name: "livebench", ok: false, kind: "suite", reason: "[INFRA REQUIRED] image 'gbench-livebench:0baa4aa7' not found. Build it with a LiveBench checkout as the context:   git -C /path/to/LiveBench checkout 0baa4aa7   docker build -t gbench-livebench:0baa4aa7 -f docker/livebench.Dockerfile /path/to/LiveBench" },
  { name: "codeforces", ok: false, kind: "suite", reason: "[INFRA REQUIRED] the generated_tests mirror is required. hf download open-r1/codeforces --repo-type dataset" },
  { name: "omnidocbench", ok: false, kind: "suite", reason: "[INFRA REQUIRED] image 'gbench-omnidocbench:193627ae' not found. Build it from an OmniDocBench git checkout at 193627ae:\n  git -C $GBENCH_PREREQS_DIR/OmniDocBench checkout 193627ae\n  docker build -t gbench-omnidocbench:193627ae -f docker/omnidocbench.Dockerfile $GBENCH_PREREQS_DIR/OmniDocBench\n(Override the tag with GBENCH_OMNIDOCBENCH_IMAGE.)" },
  { name: "x", ok: false, kind: "suite", reason: "docker build -t x:1 -f docker/x.Dockerfile ~/src/x and docker build -t y:1 -f docker/y.Dockerfile ../y" },
]

test("parseChecks: images to build, shared images once, manual steps apart", () => {
  const p = parseChecks(checks)
  assert.deepEqual(p.builds.map((b) => b.tag), ["gbench-matharena:b89f2f0a", "gbench-bfcl:2026.3.23", "gbench-multipl-e-src:3025a531", "gbench-multipl-e:3025a531"])
  assert.deepEqual(p.builds[0]?.suites, ["aime", "hmmt"])
  assert.equal(p.builds[1]?.context, "gbench/docker")
  assert.equal(p.builds[3]?.pipeFrom, "gbench-multipl-e-src:3025a531")
  assert.deepEqual(p.buildable, ["aime", "hmmt", "bfcl", "multipl_e"])
  // A context outside the gbench repo, or a dataset: shown, never run.
  assert.deepEqual(p.manual.map((m) => m.suites[0]), ["livebench", "codeforces", "omnidocbench", "x"])
})

test("buildScript checks out the installed gbench commit and builds from its root", () => {
  const p = parseChecks(checks)
  const s = buildScript({ commit: "4af37e665f07", checked: [], ...p }, "~/.cache/gbtui/gbench-src/4af37e665f07")
  assert.match(s, /SRC="\$HOME\/\.cache\/gbtui\/gbench-src\/4af37e665f07"/)
  assert.match(s, /git -C "\$SRC" -c advice.detachedHead=false checkout --quiet --force '4af37e665f07'/)
  assert.match(s, /git -C "\$SRC" reset --quiet --hard '4af37e665f07'/)
  assert.match(s, /docker build -t 'gbench-bfcl:2026.3.23' -f 'gbench\/docker\/bfcl.Dockerfile' 'gbench\/docker'/)
  assert.match(s, /docker run --rm 'gbench-multipl-e-src:3025a531' \| docker build -t 'gbench-multipl-e:3025a531' -/)
  assert.ok(s.indexOf("multipl-e-src") < s.indexOf("| docker build"))
})

test("gbench installed from a local directory builds from that directory, edits included", () => {
  const p = parseChecks(checks)
  const s = buildScript({ commit: undefined, gbenchVersion: "0.6.0", source: "/home/me/gbench", checked: [], ...p }, "~/.cache/gbtui/gbench-src/0.6.0")
  assert.match(s, /^set -euo pipefail\ncd '\/home\/me\/gbench'\n/)
  assert.doesNotMatch(s, /git (clone|-C)/)
  assert.match(s, /docker build -t 'gbench-bfcl:2026.3.23' -f 'gbench\/docker\/bfcl.Dockerfile' 'gbench\/docker'/)
})

// A machine and a catalog, as the services give them; only what buildWarnings reads.
function svcOn(arch: "arm64" | "amd64", gbenchEnv: Record<string, string> = {}): Services {
  const catalog = { suites: [
    { name: "swe_bench_pro", cls: "docker", amd64Only: true },
    { name: "aime", cls: "docker", amd64Only: false },
  ] }
  return {
    env: {},
    config: { settings: { gbenchEnv } },
    gbench: { load: async () => ({ catalog }) },
    machine: async () => ({ arch, bwrap: { ok: false, reason: "" }, docker: { ok: true, reason: "", arch } }),
  } as unknown as Services
}

const sweProPlan: InfraPlan = {
  builds: [{ tag: "gbench-swe-bench-pro-v2:x", dockerfile: "gbench/docker/swe_bench_pro_v2.Dockerfile", context: "gbench/docker", suites: ["swe_bench_pro"] }],
  manual: [], buildable: ["swe_bench_pro"], checked: ["swe_bench_pro"],
} as InfraPlan

test("an x86_64-only image to build on arm64 is warned about before the build, never silently", async () => {
  const w = await buildWarnings(svcOn("arm64"), sweProPlan)
  assert.equal(w.length, 1)
  assert.match(w[0] ?? "", /swe_bench_pro has x86_64-only images and this machine is arm64: .*DOCKER_DEFAULT_PLATFORM=linux\/amd64/)
  assert.match(describePlan({ ...sweProPlan, warnings: w }), /^⚠ swe_bench_pro has x86_64-only images/)
  // With the platform set in Settings → gBench environment the build is emulated: still said, as a cost.
  assert.match((await buildWarnings(svcOn("arm64", { DOCKER_DEFAULT_PLATFORM: "linux/amd64" }), sweProPlan))[0] ?? "", /under amd64 emulation/)
  // An x86_64 machine, or images that exist for arm64: nothing to say.
  assert.deepEqual(await buildWarnings(svcOn("amd64"), sweProPlan), [])
  const aime = { ...sweProPlan, builds: [{ ...sweProPlan.builds[0]!, suites: ["aime"] }] } as InfraPlan
  assert.deepEqual(await buildWarnings(svcOn("arm64"), aime), [])
})

test("buildUntilReady builds the images gBench names one after another, never the same one twice", async () => {
  const img = (tag: string) => ({ tag, dockerfile: `docker/${tag}.Dockerfile`, context: "docker", suites: ["swe_bench_live"] })
  const plan = (...tags: string[]): InfraPlan => ({ builds: tags.map(img), manual: [], buildable: ["swe_bench_live"], checked: ["swe_bench_live"] })
  const req = {} as never
  const svc = {} as Services
  // gBench names gbench-swe-bench-live first, gbench-sweagent-for-eval once it exists.
  const afterEachBuild = [["sweagent"], []]
  let checks = 0
  const builtOrder: string[] = []
  const lines: string[] = []
  const ok = await buildUntilReady(svc, plan("live"), req, (l) => lines.push(l), {
    build: async (_s, p) => (builtOrder.push(...p.builds.map((b) => b.tag)), true),
    check: async () => plan(...(afterEachBuild[checks++] ?? [])),
  })
  assert.deepEqual(builtOrder, ["live", "sweagent"])
  assert.deepEqual(ok.built, ["live", "sweagent"])
  assert.equal(ok.ok, true)
  assert.match(lines.join("\n"), /gBench now asks for another image: sweagent/)
  // An image that is still missing after its build is not rebuilt in a loop: not ok.
  let builds = 0
  const stuck = await buildUntilReady(svc, plan("x"), req, () => {}, { build: async () => (builds++, true), check: async () => plan("x") })
  assert.equal(builds, 1)
  assert.equal(stuck.ok, false)
  // A failed build stops at once.
  const failed = await buildUntilReady(svc, plan("x"), req, () => {}, { build: async () => false, check: async () => plan() })
  assert.deepEqual(failed, { ok: false, built: [], remaining: plan("x") })
})
