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

// JSON as Python's json module writes it. gBench writes its result files
// with json.dump, whose default (allow_nan=True) emits NaN, Infinity and
// -Infinity for float values that have no number (t_eval's metrics on a
// one-sample run, for one). JSON.parse refuses the whole file for them.

/** Parses JSON, reading Python's NaN / Infinity / -Infinity outside strings as null. */
export function parsePyJson(text: string): unknown {
  try {
    return JSON.parse(text)
  } catch (e) {
    if (!/NaN|Infinity/.test(text)) throw e
    return JSON.parse(nonFiniteToNull(text))
  }
}

function nonFiniteToNull(text: string): string {
  let out = ""
  let inString = false
  for (let i = 0; i < text.length; i++) {
    const c = text[i]!
    if (inString) {
      out += c
      if (c === "\\") out += text[++i] ?? ""
      else if (c === '"') inString = false
      continue
    }
    if (c === '"') {
      inString = true
      out += c
      continue
    }
    const word = text.startsWith("-Infinity", i) ? "-Infinity" : text.startsWith("Infinity", i) ? "Infinity" : text.startsWith("NaN", i) ? "NaN" : ""
    if (word) {
      out += "null"
      i += word.length - 1
    } else out += c
  }
  return out
}
