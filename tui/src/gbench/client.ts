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

// The single entry point the rest of gbench tui uses to talk to gbench.
// Its flags and catalog come from `python -m gbench.tui.catalog`, cached per
// gbench version and install, so an upgrade is picked up on the next start.

import { readFileSync, realpathSync, statSync, writeFileSync } from "node:fs"
import { join } from "node:path"
import { ensureDir } from "../core/paths.ts"
import { buildArgv, type RunSpec } from "./argv.ts"
import type { Capabilities } from "./capabilities.ts"
import { fromJson, type Catalog, type CatalogJson } from "./catalog.ts"
import { gbenchEnv, gbenchPython, locateGbench, runGbench, type GbenchInstall } from "./locate.ts"
import { run } from "../core/proc.ts"

/** How gbench tui comes with gbench, and how to fix a broken install. */
export const INSTALL = 'pip install "gbench[tui]"'

/** Changes whenever the gbench executable is reinstalled or upgraded. */
function installStamp(bin: string): string {
  try {
    const real = realpathSync(bin)
    return `${real}@${statSync(real).mtimeMs}`
  } catch {
    return bin
  }
}

export class GbenchMissingError extends Error {
  readonly hint?: string
  constructor(message: string, hint?: string) {
    super(message)
    this.name = "GbenchMissingError"
    this.hint = hint
  }
}

export interface GbenchInfo {
  install: GbenchInstall
  capabilities: Capabilities
  catalog: Catalog
}

interface CacheFile {
  /** Version text plus the executable's identity (git installs all say 0.6.0). */
  key: string
  catalog: CatalogJson
}

export class GbenchClient {
  readonly cacheDir: string
  private readonly env: NodeJS.ProcessEnv
  private info?: GbenchInfo

  constructor(opts: { cacheDir: string; env?: NodeJS.ProcessEnv }) {
    this.cacheDir = opts.cacheDir
    this.env = opts.env ?? process.env
  }

  /** Discovers gbench (once per process). Throws GbenchMissingError with a fix hint. */
  async load(force = false): Promise<GbenchInfo> {
    if (this.info && !force) return this.info
    const install = locateGbench(this.env)
    if (!install) throw new GbenchMissingError("gbench is not installed", `start the TUI as gbench tui (${INSTALL})`)
    const v = await runGbench(install.bin, ["--version"], { timeoutMs: 60_000 })
    const versionText = `${v.stdout}${v.stderr}`
    if (v.code !== 0) {
      throw new GbenchMissingError(`gbench --version failed (exit ${v.code}): ${versionText.trim().split("\n").pop() ?? ""}`, `reinstall: ${INSTALL}`)
    }
    const cachePath = join(ensureDir(join(this.cacheDir, "gbench")), "catalog.json")
    let cached: CacheFile | undefined
    try {
      cached = JSON.parse(readFileSync(cachePath, "utf8")) as CacheFile
    } catch {
      cached = undefined
    }
    const key = `${versionText.trim()}|${installStamp(install.bin)}`
    if (force || !cached?.catalog || cached.key !== key) {
      const py = gbenchPython(install.bin, this.env)
      // -P (Python 3.11+, gbench's floor): the working directory is not put on sys.path, so a
      // folder named gbench there (the parent of a checkout) cannot shadow the installed gbench.
      const r = await run(py, ["-P", "-m", "gbench.tui.catalog"], { env: gbenchEnv(this.env), timeoutMs: 120_000 })
      let catalog: CatalogJson
      try {
        if (r.code !== 0) throw new Error((r.stderr || r.stdout).trim().split("\n").pop() ?? `exit ${r.code}`)
        catalog = JSON.parse(r.stdout) as CatalogJson
      } catch (e) {
        throw new GbenchMissingError(`${py} -m gbench.tui.catalog failed: ${(e as Error).message}`, `this gbench predates gbench tui, or GBTUI_PYTHON is not its Python; reinstall: ${INSTALL}`)
      }
      cached = { key, catalog }
      writeFileSync(cachePath, JSON.stringify(cached))
    }
    let parsed: ReturnType<typeof fromJson>
    try {
      parsed = fromJson(cached.catalog)
    } catch (e) {
      throw new GbenchMissingError((e as Error).message, `install the gbench this TUI came with: ${INSTALL}`)
    }
    this.info = { install, capabilities: parsed.capabilities, catalog: parsed.catalog }
    return this.info
  }

  async argv(spec: RunSpec): Promise<string[]> {
    const { capabilities } = await this.load()
    return buildArgv(spec, capabilities)
  }

  /** `gbench … --dry-run`: gbench's own validation of a spec. */
  async dryRun(spec: RunSpec): Promise<{ ok: boolean; output: string }> {
    const { install } = await this.load()
    const r = await runGbench(install.bin, await this.argv({ ...spec, dryRun: true }), { timeoutMs: 180_000 })
    return { ok: r.code === 0, output: `${r.stdout}${r.stderr}` }
  }
}
