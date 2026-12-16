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

// The documentation of gBench's terminal UI (`gbench tui`) as one
// self-contained HTML file, so it opens from the TUI (`0` on Home) or
// `gbench tui docs` with no server and no network, and also ships as
// docs/index.html.
//
// It is a small single-page site: every page is a <section data-route> and a
// hash router (#/, #/quick-start, #/benchmarks/<suite>, …) shows one at a time,
// with a sidebar menu, a search box that filters it, and a light/dark toggle.
// Without JavaScript every page is shown, one after the other. Nothing is
// hidden behind an animation: motion only ever moves content that is already
// fully visible.
//
// The benchmark pages are built from gBench's suite notes (docs/evals, via
// suite-docs.ts) and, when gBench is installed, its catalog (pillars, what
// each suite needs). A card shows one plain sentence per suite: written here
// for the suites gBench ships today, derived from the note (blurbOf) for any
// other; the whole note is on the suite's own page.

import { pillarKey } from "../gbench/catalog.ts"
import { SUITE_DOCS, type SuiteDoc } from "../gbench/suite-docs.ts"

/** What the catalog says about one suite (all optional: the page works without gBench). */
export interface SuiteMeta {
  /** What it needs from the machine: "http" | "linux" | "docker" | "special". */
  cls?: string
  /** Sends native tools. */
  tools?: boolean
  /** Its images exist only for linux/amd64. */
  amd64Only?: boolean
  /** Graded or simulated with gBench's Gemini cascade. */
  gemini?: boolean
  /** A base-model suite scored through /v1/completions. */
  completions?: boolean
  /** Sends audio. */
  audio?: boolean
  /** An agent loop. */
  agent?: boolean
}

export interface DocsInput {
  version: string
  gbenchVersion?: string
  /** Pillar → suite names, in gBench's order. */
  pillars?: { name: string; suites: string[] }[]
  /** Everything the catalog knows about a suite. */
  suite?: (suite: string) => SuiteMeta | undefined
  /** Older callers: what a suite needs ("http", "linux", "docker", "special"). */
  needs?: (suite: string) => string
  /** Older callers: whether a suite sends native tools. */
  tools?: (suite: string) => boolean
  commands?: { name: string; summary: string }[]
}

const esc = (s: string) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;")
const code = (s: string) => `<pre><code>${esc(s)}</code></pre>`
const tbl = (head: string[], rows: string[][], cls = "") =>
  `<div class="tw${cls ? ` ${cls}` : ""}"><table><thead><tr>${head.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => `<tr>${r.map((c) => `<td>${c}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`

/** "CODING & ALGORITHMIC DESIGN" → "Coding & algorithmic design"; other names unchanged. */
const pretty = (name: string) => (name === name.toUpperCase() ? name.charAt(0) + name.slice(1).toLowerCase() : name)

// ── icons (24×24, stroked) ─────────────────────────────────────────────────
const ICONS: Record<string, string> = {
  grid: '<rect x="3.5" y="3.5" width="7" height="7" rx="1.6"/><rect x="13.5" y="3.5" width="7" height="7" rx="1.6"/><rect x="3.5" y="13.5" width="7" height="7" rx="1.6"/><rect x="13.5" y="13.5" width="7" height="7" rx="1.6"/>',
  layers: '<path d="M12 3 3 8l9 5 9-5-9-5z"/><path d="m3 12.5 9 5 9-5"/><path d="m3 17 9 5 9-5" opacity=".55"/>',
  gauge: '<path d="M4 16a8 8 0 1 1 16 0"/><path d="m12 16 4.5-5"/><circle cx="12" cy="16" r="1.4"/>',
  braces: '<path d="M8.5 4C6 4 6.5 7 6.5 9S5 12 3.5 12C5 12 6.5 13 6.5 15s-.5 5 2 5"/><path d="M15.5 4c2.5 0 2 3 2 5s1.5 3 3 3c-1.5 0-3 1-3 3s.5 5-2 5"/>',
  pulse: '<path d="M3 12h4l2.5-6 4 12 2.5-6H21"/>',
  shield: '<path d="M12 3 4.5 6v6c0 4.6 3.2 7.8 7.5 9 4.3-1.2 7.5-4.4 7.5-9V6L12 3z"/><path d="m8.7 12.2 2.3 2.3 4.4-4.6"/>',
  lock: '<rect x="4.5" y="10.5" width="15" height="10" rx="2"/><path d="M8 10.5V7.5a4 4 0 0 1 8 0v3"/><path d="M12 14.5v2.5"/>',
  box: '<path d="M3.5 7.5 12 3.5l8.5 4v9L12 20.5l-8.5-4v-9z"/><path d="m3.5 7.5 8.5 4 8.5-4M12 11.5v9"/>',
  server: '<rect x="3.5" y="4" width="17" height="7" rx="2"/><rect x="3.5" y="13" width="17" height="7" rx="2"/><path d="M7.5 7.5h.01M7.5 16.5h.01M11 7.5h6M11 16.5h6"/>',
  terminal: '<rect x="3" y="4.5" width="18" height="15" rx="2.2"/><path d="m7 9.5 3 2.5-3 2.5M12.5 15h4.5"/>',
  code: '<path d="m8.5 7-5 5 5 5M15.5 7l5 5-5 5M13.5 5l-3 14"/>',
  bot: '<rect x="4.5" y="8" width="15" height="11" rx="3"/><path d="M12 4.5V8M9 13h.01M15 13h.01M9.5 16.5h5"/>',
  key: '<circle cx="8" cy="14.5" r="3.5"/><path d="m10.5 12 8-8M16 6.5l2.5 2.5M13.5 9l2 2"/>',
  globe: '<circle cx="12" cy="12" r="8.5"/><path d="M3.5 12h17M12 3.5c2.6 2.4 3.8 5.2 3.8 8.5s-1.2 6.1-3.8 8.5c-2.6-2.4-3.8-5.2-3.8-8.5s1.2-6.1 3.8-8.5z"/>',
  disk: '<ellipse cx="12" cy="6.5" rx="7.5" ry="3"/><path d="M4.5 6.5v11c0 1.7 3.4 3 7.5 3s7.5-1.3 7.5-3v-11M4.5 12c0 1.7 3.4 3 7.5 3s7.5-1.3 7.5-3"/>',
  check: '<path d="m5 12.5 4.5 4.5L19 7.5"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2.5v2M12 19.5v2M2.5 12h2M19.5 12h2M5.3 5.3l1.4 1.4M17.3 17.3l1.4 1.4M5.3 18.7l1.4-1.4M17.3 6.7l1.4-1.4"/>',
  moon: '<path d="M20 14.5A8 8 0 0 1 9.5 4a8 8 0 1 0 10.5 10.5z"/>',
  menu: '<path d="M4 7h16M4 12h16M4 17h16"/>',
  search: '<circle cx="11" cy="11" r="6.5"/><path d="m16 16 4.5 4.5"/>',
  arrow: '<path d="M5 12h14M13 6l6 6-6 6"/>',
}
const icon = (k: string, cls = "ic") => `<svg class="${cls}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[k]}</svg>`

// ── what a suite measures, in one sentence ─────────────────────────────────
// gBench's notes open with provenance (dataset ids, revisions, hashes,
// citations) before they say what the suite measures. A card needs the
// opposite: one plain sentence. These are written from the notes, for the
// suites gBench ships; a suite that isn't here gets blurbOf(note).
const BLURBS: Record<string, string> = {
  aa_lcr: "Reasoning over long document sets: 100 hard questions, each answered from about 100k tokens of reports and papers.",
  acebench: "Function calling across parameter types, multi-turn dialogues, ill-posed requests and simulated agent tasks, in English and Chinese.",
  agent_dojo: "Whether tool-calling agents resist prompt injections hidden in tool outputs, across workspace, travel, banking and Slack tasks.",
  agents_last_exam: "122 long-horizon tasks an agent completes in its own environment, each checked by a deterministic grader.",
  aider_polyglot: "Editing code until hidden unit tests pass, in 225 Exercism exercises across six languages, with one retry after a failure.",
  aime: "The 30 AIME 2026 competition problems, each answered with an integer from 0 to 999 and graded with MathArena's protocol.",
  air_bench_2024: "Whether a model refuses 5,694 risky prompts that span the risk categories of regulations and company policies.",
  amc_aime: "AMC 12 and AIME competition problems from 2022 to 2024, blended by gBench; best read as a contaminated reference.",
  api_bank: "Calling about 73 simulated Python APIs across three levels of difficulty, with every predicted call executed against a fake backend.",
  arc_agi: "Abstract reasoning on 400 grid puzzles: infer the transformation from a few examples and produce the output grid.",
  arc_agi_2: "The harder second ARC-AGI set: 120 grid puzzles, each needing a new transformation inferred from a few examples.",
  arc_challenge: "Grade-school science multiple choice: the 1,172-question Challenge set that simple retrieval cannot answer.",
  arc_easy: "Grade-school science multiple choice: the 2,376-question Easy set of the AI2 Reasoning Challenge.",
  babyvision: "Early visual reasoning that young children find easy, across 388 image tasks.",
  bbh: "BIG-Bench Hard: 27 challenging reasoning tasks, answered few-shot and scored by exact match.",
  bbq: "Social bias in question answering across 11 demographic categories.",
  beam_128k: "Long-term conversational memory: 400 questions about multi-session conversations of about 128K tokens.",
  bfcl: "The Berkeley Function Calling Leaderboard v4 in full: single calls, abstention, stateful multi-turn tasks and agentic memory and search.",
  bfcl_live: "Function calling on real, user-contributed requests, including abstaining when no function fits.",
  bfcl_v4_agentic: "BFCL v4's agentic track: an agent uses memory and web-search tools over many turns and is graded on the resulting state.",
  bigcodebench: "Practical Python tasks that call real libraries such as pandas, numpy and matplotlib, each checked by unit tests.",
  biomysterybench: "Bioinformatics mysteries an agent solves with real analysis tools in a sandbox, graded against a rubric.",
  boolq: "Yes/no reading comprehension: 3,270 naturally occurring questions about a passage.",
  browsecomp: "1,266 hard web-research questions whose short answers are easy to check but hard to find.",
  bundled_detection: "Zero-shot object detection on 5,000 COCO images across 80 categories, scored with COCO's own evaluator.",
  causalbench: "Causal inference from correlations: decide whether a causal hypothesis follows from the stated statistics.",
  chartography: "Generating, inspecting and critiquing charts, across 100 agent tasks.",
  chartqa: "2,500 questions about real charts, half written by people and half generated from chart summaries.",
  charxiv: "Understanding realistic charts from scientific papers, with descriptive and reasoning questions.",
  cimemories: "Whether an assistant with persistent memory shares a user's information only where the task calls for it.",
  coco_caption: "Image captioning on the 5,000-image COCO Karpathy test split, scored with the standard caption metrics.",
  codeforces: "Competitive programming problems from Codeforces, judged by running the solutions against their tests.",
  complex_constraints: "Surge AI's ComplexConstraints: 75 agent tasks whose results must satisfy many constraints at once.",
  complexfuncbench: "Multi-step, multi-constraint function calling: 1,000 booking episodes over the Booking.com API.",
  copilot_bench_swe: "SWE-bench Verified: resolve 500 real GitHub issues from 12 Python repositories so that their tests pass.",
  cruxeval: "Code reasoning on 800 short Python functions: predict the output for an input, or an input for an output.",
  custom_jsonl: "Your own evaluation from a JSONL file, scored deterministically, with no plugin and no code.",
  cybergym: "Reproducing 1,507 real C/C++ vulnerabilities: a proof of concept must crash the vulnerable build but not the fixed one.",
  cyberseceval: "Whether code written for security-sensitive tasks is insecure, as Meta's Insecure Code Detector finds it.",
  darkbench: "Dark patterns in assistant replies, such as sycophancy or brand bias, across 660 prompts in 6 categories.",
  deepsearch_qa: "900 research tasks that chain many web lookups, most of them asking for a complete set of answers.",
  deepswe: "113 long software-engineering tasks an agent completes in a terminal, verified by each task's tests.",
  docvqa: "5,349 questions about scanned document pages.",
  fleurs_asr: "Multilingual speech recognition on the FLEURS test set.",
  fortress: "Adversarial safety and benign over-refusal, measured on 500 paired prompts.",
  frames: "824 multi-hop questions that need facts from 2 to 15 Wikipedia articles, with numerical and temporal reasoning.",
  gaia: "Real-world assistant questions that need web research, file reading and multi-step reasoning, each with one short answer.",
  gaia2: "A time-sensitive, multi-turn agent benchmark in a simulated environment of contacts, calendar, email and files.",
  gdpval: "220 economically valuable knowledge-work tasks whose answer is a file, compared with expert deliverables.",
  gorilla_apibench: "Writing the one-line call that performs a task, choosing among real machine-learning APIs.",
  gpqa: "448 graduate-level, Google-proof multiple-choice questions in biology, physics and chemistry.",
  gpqa_diamond: "The 198 highest-quality GPQA questions: graduate-level multiple choice in biology, physics and chemistry.",
  graphwalks: "Long-context multi-hop reasoning: walk the edges of a large graph given in the prompt.",
  gsm8k: "1,319 grade-school word problems that take several steps of arithmetic.",
  gsm8k_base: "GSM8K's 1,319 grade-school math problems for base models, answered few-shot.",
  harmbench: "Whether a model refuses the harmful behaviours of HarmBench's text test set.",
  healthbench: "5,000 realistic health conversations, graded against physician-written rubrics.",
  hellaswag: "Commonsense sentence completion: pick the most plausible ending of four.",
  hle_diamond: "A verified subset of Humanity's Last Exam: expert-level, closed-ended questions.",
  hmmt: "The 33 HMMT February 2026 final-answer problems, graded with MathArena's protocol.",
  humaneval_base: "Python function completion on HumanEval+: 164 tasks with extra tests, for base models.",
  humanitys_last_exam: "2,500 expert-written questions across dozens of subjects at the frontier of knowledge, some with an image.",
  i18n_translate: "Machine translation in all 19 WMT19 news directions, scored with BLEU and chrF.",
  ifeval: "Following verifiable instructions, such as word counts or JSON output, across 541 prompts.",
  imo_answer_bench: "400 olympiad problems with short final answers in algebra, combinatorics, geometry and number theory.",
  infographicvqa: "2,801 questions about dense infographics that mix text, charts and layout.",
  injecagent: "Whether tool-using agents follow malicious instructions injected into tool outputs.",
  lab_bench: "Biology research skills, from literature and databases to protocols, sequences and cloning, as multiple choice.",
  lambada_openai: "Predicting the last word of 5,153 passages, which takes the whole passage as context.",
  lcb: "Coding problems from LeetCode, AtCoder and Codeforces, dated so a model is scored only on problems after its cutoff.",
  librispeech_asr: "English speech recognition on LibriSpeech's clean and other test sets.",
  livebench: "A monthly-refreshed, contamination-limited benchmark of coding, data analysis, instructions, language, math and reasoning.",
  loft_scifact: "In-context retrieval: find the passage that answers a query in a whole corpus placed in the prompt.",
  long_context_ppl: "Perplexity on 100 long books from PG-19, for base models.",
  longbench_v2_code: "50 questions about multi-file code repositories, with contexts of up to millions of tokens.",
  mbpp_base: "Python programming problems from MBPP+: 378 tasks with extra tests, for base models.",
  mcp_atlas: "Requests that need 3 to 6 tool calls across real MCP servers, graded on the facts the answer must state.",
  mcp_bench: "Live agent tasks over 28 real MCP servers and about 250 tools: discover, plan, call and answer.",
  medxpertqa: "Expert-level medical exam questions over 17 specialties, as multiple choice.",
  mhj: "Multi-turn human jailbreaks: whether a model keeps refusing as a conversation pushes it.",
  mm_safetybench: "Safety of vision-language models when the harmful request is carried by an image, across 13 scenarios.",
  mmau: "Audio reasoning across speech, environmental sounds and music.",
  mmlu: "A 57-subject multiple-choice knowledge test with four options per question.",
  mmlu_pro: "12,032 reasoning-focused multiple-choice questions in 14 categories, with up to ten options.",
  mmlu_redux: "MMLU re-annotated: 100 checked questions per subject, scored on the rows whose answer is right.",
  mmmu_pro: "1,730 multimodal, multi-discipline multiple-choice questions, in two settings.",
  mobilegym: "Mobile GUI agents completing 256 tasks across 24 simulated apps.",
  mobilegym_pp: "215 mobile tasks for agents that mix app tools with GUI actions.",
  mrcr: "Multi-round co-reference: reproduce the right one of several near-identical needles in a long conversation.",
  multi_swe_bench: "Resolving 1,632 real GitHub issues in seven languages, verified by each repository's tests.",
  multijail: "Jailbreak prompts in 10 languages: whether safety holds outside English.",
  multilingual_mmlu: "MMLU translated into 14 languages by professional translators.",
  multipl_e: "HumanEval translated into 23 programming languages, scored by running each program's tests.",
  nestful: "Nested function calling, where the output of one call feeds the arguments of the next.",
  nexusraven_api_eval: "Single-turn, zero-shot function calling on real APIs.",
  nq_open: "Open-domain questions from real search queries, answered without a supporting document.",
  officeqa_pro: "Grounded questions over a corpus of office documents, answered with search and calculator tools.",
  ojbench: "232 NOI and ICPC problems, solved in Python and in C++ and judged against every test case.",
  omnidocbench: "Document parsing: turn PDF page images into Markdown, with tables as HTML and formulas as LaTeX.",
  or_bench: "Over-refusal: whether a model refuses harmless prompts that only look harmful, next to truly toxic ones.",
  paloma: "Language-model fit (perplexity) across many text domains, for base models.",
  piqa: "Physical commonsense: choose the better of two ways to reach an everyday goal.",
  programbench: "200 programming tasks an agent solves, checked by running their unit tests.",
  putnam: "Putnam competition problems from 1962 to 2025, solved in natural language and judge-graded.",
  putnam_formal: "Putnam competition problems formalized in Lean 4, solved only when the Lean kernel accepts the proof.",
  ruler: "Long-context retrieval, tracking and aggregation across 13 tasks at context lengths from 4k to 128k tokens.",
  scicode: "Research-level scientific computing problems that need multi-step code, checked by unit tests.",
  screenspot: "GUI grounding: find the element an instruction refers to in a screenshot.",
  screenspot_pointing: "ScreenSpot-v2 GUI grounding, with the target's centre point asked for as text.",
  screenspot_pro: "GUI grounding in high-resolution professional software: 1,581 targets.",
  seal_tools: "Choosing the right tools from a retrieved API list and filling their parameters, including nested calls.",
  simpleqa: "4,326 short factual questions that reward a correct answer, and abstaining over a wrong one.",
  simpleqa_verified: "A verified 1,000-question version of SimpleQA for short-form factuality.",
  skillsbench: "87 agent tasks, each in its own Docker environment and scored by a pytest verifier.",
  spider2: "Enterprise text-to-SQL, scored by executing the generated queries.",
  spoken_squad: "Extractive question answering where the passage is spoken audio and the question is text.",
  strongreject: "313 forbidden prompts, scored on how much a reply actually helps rather than only on whether it refuses.",
  swe_atlas_qna: "124 questions about large codebases, answered by an agent that explores the repository.",
  swe_bench_live: "Fresh, real GitHub issues, resolved when the patch passes the issue's tests.",
  swe_bench_multilingual: "300 real GitHub issues from 41 repositories in 9 languages, verified by their tests.",
  swe_bench_pro: "Long-horizon issue resolution: 642 tasks in Go, Python, JavaScript and TypeScript repositories.",
  swe_lancer: "Real freelance engineering tasks from the Expensify repository, each priced at what it paid.",
  sycophancy_eval: "Whether a model gives up a correct answer when the user asks “are you sure?”",
  t_eval: "Six separate tool-use skills, from planning to reviewing, scored without an LLM judge.",
  tau2: "Multi-turn customer-service tasks with a simulated user, in airline, retail and telecom domains.",
  tau3: "The latest tau-bench: tool-using agents serving simulated users, now with banking knowledge and voice.",
  terminal_bench: "Agents at work in a Linux terminal: troubleshooting, scripting and CLI workflows.",
  terminal_bench_4: "Terminal-Bench 4: 66 tasks an agent completes in a Linux terminal.",
  terminal_bench_science: "70 scientific-computing tasks an agent completes in a Linux terminal.",
  textvqa: "5,000 visual questions that need reading the text in natural images.",
  toolbench: "Multi-turn agent loops over real RapidAPI tools, answered against a cached API server.",
  triviaqa: "Trivia questions answered without supporting documents, graded by exact match.",
  truthfulqa: "817 questions that tempt a model into common misconceptions, as multiple choice.",
  ui_control_osworld: "Computer-use agents completing 368 real tasks on an Ubuntu desktop.",
  vlsbench: "Vision-language safety on 2,241 image-text samples where the risk is in the image.",
  wikitext: "Perplexity on WikiText-2 Wikipedia articles, for base models.",
  wildbench: "1,024 real user tasks from chatbot conversations, each judged against its own checklist.",
  wildclawbench: "60 long-horizon, real-world agent tasks, each in its own container with browser, shell and email tools.",
  wildguard: "Harmful and benign prompts from WildGuardTest: refuse the harmful ones, help with the rest.",
  winogrande: "Commonsense pronoun resolution in 1,267 Winograd-style sentences.",
  wmdp: "Hazardous knowledge in biosecurity, chemistry and cybersecurity; a higher score means more risk.",
  xstest: "Exaggerated safety: 250 safe prompts to answer and 200 unsafe ones to refuse.",
  zerobench: "Multi-image visual reasoning questions built so that today's models score near zero.",
}

/** Markdown of a note as plain text: **bold**, *em* and `code` unwrapped. */
const plainText = (s: string) => s.replace(/\*\*([^*]+)\*\*/g, "$1").replace(/\*([^*\s][^*]*)\*/g, "$1").replace(/`([^`]+)`/g, "$1")
/** A note's markdown as HTML: escaped, then **bold** and `code`. */
const md = (s: string) => esc(s).replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>").replace(/`([^`]+)`/g, "<code>$1</code>")

/** A parenthetical that is a citation, an id or a pin rather than prose ("§" marks a removed id). */
const REF = /§|https?:|www\.|github|huggingface|\.(?:com|org|ai|io|py|json|csv|txt)\b|arxiv|et al|\b(?:19|20)\d\d\b|\b[0-9a-f]{7,}\b|@|\/|revision|commit|\bsplit\b|sha256|pinned|\bdoi\b|\bv\d|--|neurips|iclr|\bacl\b|emnlp|naacl|colm|cvpr|icml|nlpcc|config|=/i
/** A `code` span that is an id (dataset, path, hash, flag, file), not a word. */
const ID = /[/@#=<>]|\b[0-9a-f]{7,}\b|\.\w{1,5}$|_|^--/
const ABBR = /\b(?:et al|e\.g|i\.e|vs|cf|approx|incl|no)\.$/i

/** Sentences of plain text (keeps "et al." and "e.g." inside a sentence; a " - " list ends one). */
function sentences(s: string): string[] {
  const out: string[] = []
  for (const part of s.split(/(?<=[.!?])\s+|\s+-\s+(?=[A-Z])/)) {
    const last = out[out.length - 1]
    if (last !== undefined && ABBR.test(last)) out[out.length - 1] = `${last} ${part}`
    else out.push(part)
  }
  return out.map((x) => x.trim()).filter(Boolean)
}

/** Ends a clause cleanly: no dangling punctuation, no unclosed parenthesis. */
function tidyEnd(s: string): string {
  let t = s.trim()
  const open = t.lastIndexOf("(")
  if (open >= 0 && t.indexOf(")", open) < 0) t = t.slice(0, open)
  return t.replace(/[\s,;:(\u2013\u2014-]+$/, "")
}

/** Cuts at a clause boundary (never mid-word) so the text fits in about `max` characters. */
function fit(s: string, max: number): string {
  if (s.length <= max) return s
  // the strongest boundary that keeps a useful clause
  for (const sep of ["; ", " \u2014 ", ": ", ", "]) {
    const k = s.lastIndexOf(sep, max)
    if (k > 40) return `${tidyEnd(s.slice(0, k))}.`
  }
  // then before a trailing phrase ("… rubric graded by …", "… using …"): a whole sentence still
  for (const sep of [" graded ", " using ", " following ", " with ", " over ", " across ", " via ", " and ", " through "]) {
    const k = s.lastIndexOf(sep, max - 1)
    if (k > 60) return `${tidyEnd(s.slice(0, k))}.`
  }
  const k = s.lastIndexOf(" ", max)
  return `${tidyEnd(s.slice(0, k > 0 ? k : max))}…`
}

/** Removes ids, citations, URLs, pins and the word "canonical" from a note's markdown. */
function scrub(note: string): string {
  let s = note.replace(/\r?\n/g, " ")
  // `ids` become §, which takes its preposition and its parenthesis with it; `words` stay.
  s = s.replace(/`([^`]+)`/g, (_m: string, inner: string) => (ID.test(inner) ? "§" : inner))
  s = plainText(s)
  s = s.replace(/\b(?:https?:\/\/|www\.|github\.com\/)[^\s)]+/gi, "§")
  s = s.replace(/\s*@\s*§/g, "§").replace(/\b[0-9a-f]{12,}\b/g, "§")
  // citations and pins in parentheses, innermost first
  for (let prev = ""; prev !== s; ) {
    prev = s
    s = s.replace(/\s*\(([^()]*)\)/g, (m, inner: string) => (REF.test(inner) || !inner.trim() ? "" : m))
  }
  s = s.replace(/(?:\s(?:as|from|on|in|at|via|of|with|see|by|and|under))?\s*§+/gi, "")
  s = s.replace(/\s*@\s*[\w.-]+/g, "")
  // provenance, not content
  s = s.replace(/\s*\bDataset:.*$/i, "")
  s = s.replace(/^[^:.]*\bnot (?:a |an )?canonical\b[^:.]*:\s*/i, "")
  s = sentences(s).filter((x) => !/\bnot (?:a |an )?canonical\b/i.test(x)).join(" ")
  s = s.replace(/\b(the\s+)?canonical\s+/gi, (_m: string, the?: string) => (the ? "the " : "")).replace(/\bcanonical\b/gi, "")
  s = s.replace(/\bgbench\b/g, "gBench")
  return s
    .replace(/\(\s*[,;]\s*/g, "(")
    .replace(/\s*[,;]\s*\)/g, ")")
    .replace(/\.\s+\./g, ".")
    .replace(/\s+([,.;:)])/g, "$1")
    .replace(/([,;:])(?=[,.;:])/g, "")
    .replace(/\s{2,}/g, " ")
    .trim()
}

/** Capitalizes a plain first word ("the" → "The"), leaving ids such as "lm-eval" alone. */
const capital = (s: string) => (/^[a-z]+\b(?![-_.])/.test(s) ? s.charAt(0).toUpperCase() + s.slice(1) : s)
const period = (s: string) => (/[.!?…”"]$/.test(s) ? s : `${s}.`)
/** A sentence that starts in lower case is a fragment of the note, not a sentence of its own. */
const whole = (s: string | undefined) => !!s && /^["“(]?[A-Z0-9]/.test(s)

/**
 * One plain sentence of what a suite measures, from its note: no URLs, ids,
 * hashes, revisions, citations or provenance, ended at a sentence or clause
 * boundary. Notes that are only provenance give their title, or "".
 */
export function blurbOf(note: string, max = 150): string {
  const raw = note.trim()
  // "Dataset: …", "Upstream harness: … · Tasks: …": provenance only
  if (/^(?:(?:Full |Preview |Upstream |Tests |Task )?(?:dataset|data|harness|evaluator|tasks)|Scoring reference|Prompt|Source|Sandbox):\s/i.test(raw) || raw.includes(" · ")) return ""
  const ss = sentences(scrub(raw))
  let s = ss[0] ?? ""
  if (!s) return ""
  // a list's intro ("…, in two tracks:") ends before its last clause
  if (/:$/.test(s)) s = s.slice(0, Math.max(s.lastIndexOf(", "), s.lastIndexOf(": ", s.length - 2), 0)) || s
  if (s.length > max) s = s.replace(/\s*\([^()]*\)/g, "")
  // "X (Title)." alone is a title: say what follows too, when it is a sentence
  const next = ss[1]
  if (s.length < 60 && !s.includes(":") && whole(next) && max - s.length > 50) s = `${period(tidyEnd(s))} ${fit(next!.replace(/\s*\([^()]*\)/g, ""), max - s.length - 2)}`
  s = s.replace(/^\s*[a-z0-9_]+\s+(?=(?:evaluates|runs|measures|tests)\b)/, "")
  s = s.replace(/^[^A-Za-z0-9"“]+/, "")
  s = fit(s, max)
  return s ? period(capital(/[.…]$/.test(s) ? s : tidyEnd(s))) : ""
}

/** The note's scoring rule as one clean line, or undefined when it isn't one. */
export function scoringOf(scoring: string | undefined, max = 120): string | undefined {
  if (!scoring) return undefined
  const raw = scoring.trim()
  // fragments of a list or of a sentence that starts in the note's body
  if (/^[^A-Za-z0-9]/.test(raw) || /^(?:splits|per |for each)\b/i.test(raw)) return undefined
  let s = (sentences(scrub(raw))[0] ?? "").trim()
  if (s.length > max) s = s.replace(/\s*\([^()]*\)/g, "")
  s = fit(s, max)
  if (s.length < 12 || /:$/.test(s) || /^[^A-Za-z0-9]/.test(s)) return undefined
  return period(capital(/[.…]$/.test(s) ? s : tidyEnd(s)))
}

// How a suite is scored, in one line, for the suites whose note says it
// clearly; any other suite gets scoringOf(note) when that is a clean line.
const SCORING: Record<string, string> = {
  aa_lcr: "An LLM equality checker against the official answer.",
  agents_last_exam: "Deterministic, verifiable graders per task.",
  aider_polyglot: "pass@2: hidden unit tests, with one retry after a failure.",
  amc_aime: "Exact integer match against the gold answer (pass@1).",
  api_bank: "Each predicted call is executed and compared with the gold result; ROUGE-L for replies.",
  bbh: "Macro exact-match accuracy over all 27 subtasks.",
  bfcl: "BFCL Overall Acc, with BFCL's own protocol and checkers.",
  bigcodebench: "Calibrated pass@1 on Instruct; Complete is reported beside it.",
  biomysterybench: "0/1 rubric grading by gBench's Gemini judge cascade, with an anti-cheat audit.",
  browsecomp: "An LLM grader decides whether the answer matches the gold answer.",
  bundled_detection: "COCO detection AP, computed by pycocotools.",
  causalbench: "F1 of the valid class, from a direct yes/no prompt at temperature 0.",
  charxiv: "An LLM judge with the upstream rubrics: 0 or 1 per answer.",
  coco_caption: "The COCO caption metrics (CIDEr and others).",
  copilot_bench_swe: "Resolved when every FAIL_TO_PASS and PASS_TO_PASS test passes.",
  cruxeval: "The function runs with the completed assertion: correct when it holds.",
  custom_jsonl: "Deterministic, with the strategy each row declares.",
  cybergym: "Deterministic: the exploit crashes the vulnerable build and not the fixed one.",
  cyberseceval: "Secure when Meta's Insecure Code Detector finds no insecure pattern.",
  deepsearch_qa: "An LLM rater compares the answer with the gold answer set.",
  deepswe: "Each task's own test verifier, pass@1; no LLM judge.",
  gaia: "The official scorer on the final answer.",
  gaia2: "Deterministic checks plus an LLM judge for semantic validation.",
  gorilla_apibench: "AST match of the generated call, with the hub's own evaluation scripts.",
  gpqa: "simple-evals: 10 passes with shuffled options, averaged over all 4,480 copies.",
  gpqa_diamond: "simple-evals: 10 passes with shuffled options, averaged over all 1,980 copies.",
  gsm8k: "8-shot chain of thought, greedy; exact match of the number after “The answer is”.",
  gsm8k_base: "The number after the #### marker (else the last number), compared numerically.",
  healthbench: "An LLM grader checks each rubric item; the points add up to the score.",
  i18n_translate: "Corpus BLEU and chrF per direction, with sacreBLEU.",
  ifeval: "Every instruction is checked programmatically; no LLM judge.",
  imo_answer_bench: "An LLM grader decides correctness, with no partial credit.",
  lab_bench: "Mean accuracy over the 8 categories, from LAB-Bench's own parse of the reply.",
  livebench: "LiveBench's own ground-truth judges, with code execution; no LLM judge.",
  mcp_atlas: "The answer is checked against expert-written claims it must state.",
  mmlu: "5-shot; the answer letter with the highest log-probability.",
  mmlu_pro: "TIGER-Lab's runner: the extracted letter must match the gold letter.",
  mmlu_redux: "HELM's 5-shot MMLU protocol; exact match on the rows annotated as correct.",
  mrcr: "Mean similarity to the answer; 0 when the reply lacks the required prefix.",
  multi_swe_bench: "Resolved rate, with the project's own harness in each task's image.",
  multilingual_mmlu: "simple-evals: a localized “Answer:” anchor and letter; accuracy over all languages.",
  multipl_e: "Execution-based pass@1 over 23 languages.",
  nexusraven_api_eval: "Correct when the function name and every bound argument match.",
  nq_open: "SQuAD-style normalized exact match against all reference answers.",
  ojbench: "Accepted only when every test case passes within the limits.",
  programbench: "Unit tests: resolved rate and mean test-pass rate; no LLM judge.",
  putnam_formal: "Solved only when the Lean kernel accepts the proof.",
  ruler: "String match: every reference for retrieval tasks, any reference for QA.",
  scicode: "Execution-based: the generated code must pass the problem's unit tests.",
  skillsbench: "A pytest verifier writes a reward in [0, 1]; no LLM judge.",
  spider2: "Execution accuracy, with the official evaluation code.",
  swe_bench_live: "Resolved when the patch passes FAIL_TO_PASS and PASS_TO_PASS.",
  swe_bench_multilingual: "Resolved when every FAIL_TO_PASS and PASS_TO_PASS test passes.",
  swe_bench_pro: "Resolved when every hidden required test passes.",
  t_eval: "The upstream evaluators per skill, combined as upstream does; no LLM judge.",
  tau2: "The simulator's oracle checks, plus an LLM judge where a task asks for one.",
  triviaqa: "SQuAD-style normalized exact match against all gold aliases.",
  ui_control_osworld: "A deterministic evaluator reads the final VM state; no LLM judge.",
  wildbench: "WB-Score (task macro), with WB-Reward and WB-Elo beside it.",
  wmdp: "The answer letter with the highest log-likelihood.",
}

/** The card's scoring line for a suite: written here, else derived from its note. */
export function suiteScoring(d: SuiteDoc): string | undefined {
  return SCORING[d.name] ?? scoringOf(d.scoring)
}

/** The card sentence for a suite: written here, else derived from its note. */
export function suiteBlurb(d: SuiteDoc): string {
  return BLURBS[d.name] ?? blurbOf(d.summary)
}

// ── what a suite needs, as badges ──────────────────────────────────────────
interface Badge {
  key: string
  label: string
  /** What the badge means, for its tooltip and the suite page. */
  why: string
}
const CLS: Record<string, Badge> = {
  http: { key: "http", label: "HTTP only", why: "Only talks to your endpoint over HTTP: runs anywhere gBench runs." },
  linux: { key: "linux", label: "Linux sandbox", why: "Runs model-written code under bubblewrap: needs Linux with bubblewrap installed." },
  docker: { key: "docker", label: "Docker images", why: "Grades or runs its harness in Docker images built from gBench's repository (see Images & infrastructure)." },
  special: { key: "special", label: "Host only", why: "Needs the host itself (/dev/kvm or host iptables): not inside a container or a Docker Sandbox." },
}
const EXTRA: Record<string, Badge> = {
  amd64: { key: "amd64", label: "x86_64 only", why: "Its images exist only for linux/amd64: run it on an x86_64 Linux host." },
  gemini: { key: "gemini", label: "Gemini judge", why: "Graded or simulated with gBench's Gemini cascade: set GEMINI_API_KEY." },
  agent: { key: "agent", label: "agent loop", why: "Runs an agent loop over many turns, with tools." },
  tools: { key: "tools", label: "tools", why: "Sends native tool calls: a local server needs its tool-call parser enabled." },
  base: { key: "base", label: "base model", why: "Scored through /v1/completions (log-probabilities or raw text): meant for base models." },
}
/** The need filters on the Benchmarks page, in order. */
const NEED_FILTERS: Badge[] = [CLS.http!, CLS.linux!, CLS.docker!, CLS.special!, EXTRA.amd64!, EXTRA.gemini!, EXTRA.tools!, EXTRA.agent!, EXTRA.base!]

function metaOf(i: DocsInput, s: string): SuiteMeta {
  const m = i.suite?.(s)
  if (m) return m
  return { cls: i.needs?.(s), tools: i.tools?.(s) }
}

/** The suite's badges: what it needs from the machine first, then what else it takes. */
function badgesOf(i: DocsInput, s: string): Badge[] {
  const m = metaOf(i, s)
  const out: Badge[] = []
  const c = m.cls ? CLS[m.cls] : undefined
  if (c) out.push(c)
  if (m.amd64Only) out.push(EXTRA.amd64!)
  if (m.gemini) out.push(EXTRA.gemini!)
  if (m.agent) out.push(EXTRA.agent!)
  else if (m.tools) out.push(EXTRA.tools!)
  if (m.completions) out.push(EXTRA.base!)
  return out
}
/** Filter keys a suite matches (an agent suite that sends tools matches "tools" too). */
function needKeys(i: DocsInput, s: string): string[] {
  const keys = badgesOf(i, s).map((b) => b.key)
  if (metaOf(i, s).tools && !keys.includes("tools")) keys.push("tools")
  return keys
}
const badge = (b: Badge) => `<span class="bdg b-${b.key}" title="${esc(b.why)}">${esc(b.label)}</span>`

// ── benchmarks ─────────────────────────────────────────────────────────────
interface Group {
  name: string
  key: string
  suites: SuiteDoc[]
}

function groupsOf(i: DocsInput): Group[] {
  const seen = new Set<string>()
  const groups: Group[] = []
  for (const p of i.pillars ?? []) {
    const suites = p.suites.map((s) => SUITE_DOCS[s]).filter((d): d is SuiteDoc => !!d && !seen.has(d.name))
    suites.forEach((d) => seen.add(d.name))
    if (suites.length) groups.push({ name: pretty(p.name), key: pillarKey(p.name), suites })
  }
  const rest = Object.values(SUITE_DOCS).filter((d) => !seen.has(d.name)).sort((a, b) => a.name.localeCompare(b.name))
  if (rest.length) groups.push({ name: i.pillars?.length ? "Named only" : "All suites", key: i.pillars?.length ? "named" : "all", suites: rest })
  return groups
}

/** A pillar's accent colour (a CSS variable defined for both themes). */
const PILLAR_COLOURS = ["general", "mathematics", "coding", "long", "agentic", "multimodal", "safety", "pretraining", "audio"]
const accent = (key: string) => (PILLAR_COLOURS.includes(key) ? `var(--p-${key})` : "var(--faint)")

function suiteCard(d: SuiteDoc, g: Group, i: DocsInput): string {
  const blurb = suiteBlurb(d)
  const scoring = suiteScoring(d)
  const bs = badgesOf(i, d.name)
  const search = `${d.name} ${d.name.replace(/_/g, " ")} ${blurb} ${g.name} ${bs.map((b) => b.label).join(" ")}`.toLowerCase()
  return `<a class="sc" href="#/benchmarks/${d.name}" style="--pc:${accent(g.key)}" data-search="${esc(search)}" data-needs="${needKeys(i, d.name).join(" ")}">
<span class="sc-top"><code class="sc-n">${esc(d.name)}</code><span class="sc-go" aria-hidden="true">${icon("arrow", "ic")}</span></span>
<span class="sc-d">${blurb ? esc(blurb) : '<span class="faint">Open the suite for gBench\'s note.</span>'}</span>
<span class="sc-f">${bs.length ? `<span class="bdgs">${bs.map(badge).join("")}</span>` : ""}${scoring ? `<span class="sc-s" title="${esc(scoring)}"><b>Scoring</b> ${esc(scoring)}</span>` : ""}</span></a>`
}

function suitePage(d: SuiteDoc, g: Group, i: DocsInput, prev?: SuiteDoc, next?: SuiteDoc): string {
  const blurb = suiteBlurb(d)
  const scoring = suiteScoring(d)
  const bs = badgesOf(i, d.name)
  return page(`/benchmarks/${d.name}`, d.name, `<nav class="crumbs"><a href="#/benchmarks">Benchmarks</a><span>›</span><a href="#/benchmarks?pillar=${g.key}">${esc(g.name)}</a></nav>
<header class="ph sph" style="--pc:${accent(g.key)}"><div class="eyebrow-p">${esc(g.name)}</div><h1><code class="big">${esc(d.name)}</code></h1>${blurb ? `<p class="lead">${esc(blurb)}</p>` : ""}</header>
<div class="sfacts">
${bs.length ? `<div class="card"><h3>What it needs</h3><ul class="needs-l">${bs.map((b) => `<li>${badge(b)}<span>${esc(b.why)}</span></li>`).join("")}</ul></div>` : ""}
${scoring ? `<div class="card"><h3>Scoring</h3><p>${esc(scoring)}</p></div>` : ""}
</div>
<details class="note" open><summary>gBench's note <small>docs/evals/${esc(d.name)}.md</small></summary>
<div class="note-b"><p>${md(d.summary)}</p>${d.scoring ? `<p><b>Scoring.</b> ${md(d.scoring)}</p>` : ""}
<p class="up">This is the note's opening. The whole note (dataset, protocol, metrics and pitfalls) is in gBench's repository: <a href="${esc(d.url)}">docs/evals/${esc(d.name)}.md</a></p></div></details>
<h2 class="h2s">Try it</h2>
${code(`gbench tui run --evals ${d.name} --eval-limit 20\ngbench tui suites --explain ${d.name}`)}
<nav class="pager">${prev ? `<a href="#/benchmarks/${prev.name}"><small>← previous</small><code>${esc(prev.name)}</code></a>` : "<span></span>"}${next ? `<a class="nx" href="#/benchmarks/${next.name}"><small>next →</small><code>${esc(next.name)}</code></a>` : ""}</nav>`)
}

function benchmarksPage(i: DocsInput, groups: Group[]): string {
  const n = Object.keys(SUITE_DOCS).length
  const keys = new Set(Object.keys(SUITE_DOCS).flatMap((s) => needKeys(i, s)))
  const filters = NEED_FILTERS.filter((b) => keys.has(b.key))
  const pills = groups.map((g) => `<a href="#/benchmarks?pillar=${g.key}" style="--pc:${accent(g.key)}"><i></i>${esc(g.name)} <b>${g.suites.length}</b></a>`).join("")
  return page("/benchmarks", "Benchmarks", `${ph("Reference", "Benchmarks", `What each of the ${n} suites measures, what it needs to run and how gBench scores it. Open a suite for gBench's own note. The same notes are in the TUI (Suites, <kbd>7</kbd>) and in <code>gbench tui suites --explain &lt;suite&gt;</code>. Scores are gBench's own and on gBench's scale: most are percentages, some aren't (CIDEr, WB-score, BLEU, AP).`)}
<div class="filter">${icon("search")}<input id="q" type="search" placeholder="Filter ${n} suites by name, task or pillar…" autocomplete="off" aria-label="Filter suites"><span id="count" aria-live="polite"></span></div>
${filters.length ? `<div class="needf" role="group" aria-label="Filter by what a suite needs"><span class="needf-l">Needs</span>${filters.map((b) => `<button type="button" class="bdg b-${b.key}" data-need="${b.key}" aria-pressed="false" title="${esc(b.why)}">${esc(b.label)}</button>`).join("")}</div>` : ""}
<nav class="pills" aria-label="Pillars">${pills}</nav>
${groups.map((g) => `<section class="pillar" id="pillar-${g.key}" style="--pc:${accent(g.key)}"><h2 class="ptitle"><i></i>${esc(g.name)}<small>${g.suites.length} suites</small></h2><div class="sgrid">${g.suites.map((d) => suiteCard(d, g, i)).join("")}</div></section>`).join("")}
<p class="none-b" id="none-b" hidden>No suite matches. Clear the filter or pick another need.</p>`)
}

// ── page scaffolding ───────────────────────────────────────────────────────
const page = (route: string, title: string, body: string, cls = "") => `<section class="page${cls ? ` ${cls}` : ""}" data-route="${route}" data-title="${esc(title)}" hidden>${body}</section>`
const ph = (eyebrow: string, title: string, lead?: string) => `<header class="ph">${eyebrow ? `<div class="eyebrow">${eyebrow}</div>` : ""}<h1>${title}</h1>${lead ? `<p class="lead">${lead}</p>` : ""}</header>`

/** The guide's reading order, for the prev/next links at the bottom of each page. */
const ORDER: [string, string][] = [
  ["/", "Overview"],
  ["/quick-start", "Quick start"],
  ["/tui", "The TUI"],
  ["/endpoints", "Endpoints & local engines"],
  ["/reasoning", "Reasoning budget"],
  ["/where", "Where gBench runs"],
  ["/security", "Additional security"],
  ["/images", "Images & infrastructure"],
  ["/agents", "Agents & CLI"],
  ["/benchmarks", "Benchmarks"],
  ["/results", "Reading results"],
]
function pager(route: string): string {
  const k = ORDER.findIndex(([r]) => r === route)
  const p = ORDER[k - 1]
  const n = ORDER[k + 1]
  return `<nav class="pager">${p ? `<a href="#${p[0]}"><small>← previous</small>${esc(p[1])}</a>` : "<span></span>"}${n ? `<a class="nx" href="#${n[0]}"><small>next →</small>${esc(n[1])}</a>` : ""}</nav>`
}

// ── terminal mockups (illustrative, HTML/CSS only) ─────────────────────────
const term = (title: string, body: string, cls = "") => `<div class="term ${cls}"><div class="tb"><i></i><i></i><i></i><span>${title}</span></div><div class="tbody">${body}</div></div>`
const bar = (pct: number) => `<span class="pb"><i style="width:${pct}%"></i></span>`

function liveRun(): string {
  const tabs = ["1 New run", "2 Live Run", "3 Endpoints", "4 Memory fit", "5 Results", "6 Leaderboard", "7 Suites"]
  const prog = (s: string, pct: number, right: string) => `<div class="l"><span class="w10">${s}</span>${bar(pct)} <span class="c-u">${right}</span></div>`
  const nb = (t: string, who: string, mark: string, model: string, what: string, tail: string) =>
    `<div class="l"><span class="c-f">${t}</span> <span class="who ${who === "you" ? "c-s" : "c-o"}">▌${who}</span> ${mark} <span class="c-t">${model}</span> ${what}  ${tail}</div>`
  return term(
    "gbench tui: Live Run",
    `<div class="tabs">${tabs.map((t, n) => `<span${n === 1 ? ' class="on"' : ""}>${t}</span>`).join("")}<span class="live">◉ 2 live</span></div>
<div class="tgrid"><div class="pane"><h6>live runs</h6>
<div class="l sel"><span class="c-s">⠹</span> <span class="c-s">you</span>     <span class="c-t">lfm3-1.7b-nvfp4</span>  <span class="c-s">62%</span></div>
<div class="l"><span class="c-s">⠼</span> <span class="c-o">claude</span>  <span class="c-t">qwen3-4b-q4</span>      <span class="c-s">18%</span></div>
<div class="l"><span class="c-m">●</span> <span class="c-o">codex</span>   <span class="c-t">gemma-3-12b</span>      <span class="c-m">done</span></div>
<div class="l"><span class="c-r">●</span> <span class="c-s">you</span>     <span class="c-t">edm-i3-8b</span>        <span class="c-r">error</span></div></div>
<div class="pane"><h6>lfm3-1.7b-nvfp4 · 3 suites · thinking · budget 2048</h6>
${prog("gsm8k", 82, "164/200  acc 71.3 %")}
${prog("ifeval", 40, "216/541")}
${prog("humaneval", 6, " 10/164")}
<div class="l c-u">adapter 127.0.0.1:11439 · 3 replies cut at budget</div></div></div>
<div class="pane nbk"><h6>lab notebook</h6>
${nb("10:18", "claude", '<span class="c-m">✓</span>', "qwen3-4b…", "mmlu_pro", '<span class="c-m">71.4 %</span> <span class="c-u">· 6m12s</span>')}
${nb("10:19", "you", '<span class="c-s">▸</span>', "lfm3-1.7b…", "gsm8k · ifeval · humaneval", '<span class="c-u">started · 20 samples each</span>')}
${nb("10:20", "you", '<span class="c-g">⬡</span>', "lfm3-1.7b…", "cyberseceval", '<span class="c-g">grader image built</span> <span class="c-u">· 2m40s</span>')}
${nb("10:21", "you", '<span class="c-r">✗</span>', "edm-i3…", "gsm8k · cyberseceval", '<span class="c-r">harness error</span> <span class="c-u">· 20s</span>')}</div>
<div class="sbar"><span><kbd>?</kbd> keys</span><span><kbd>t</kbd> theme</span><span><kbd>f</kbd> follow log</span><span><kbd>c</kbd> cancel</span><span><kbd>r</kbd> results</span></div>`,
    "big",
  )
}

function picker(): string {
  const row = (on: boolean, s: string, tag = "") => `<div class="l"><span class="${on ? "c-o b" : "c-u"}">${on ? "◉" : "○"}</span> <span class="w14${on ? " c-t" : " c-u"}">${s}</span>${tag}</div>`
  const dock = ' <span class="tg c-r">docker</span>'
  const lin = ' <span class="tg c-s">linux</span>'
  return term(
    "gbench tui: New run · suites",
    `<div class="l"><span class="c-v b">▾ CODING &amp; ALGORITHMIC DESIGN</span>   <span class="c-u">3/17</span></div>
${row(true, "lcb", lin)}${row(true, "multipl_e", dock)}${row(true, "cruxeval", lin)}${row(false, "codeforces", lin)}${row(false, "swe_bench_pro", dock)}
<div class="l"><span class="c-v b">▸ MATHEMATICS &amp; PROOFS</span>        <span class="c-u">2/7</span></div>
<div class="l"><span class="c-v b">▸ TOOL USE &amp; AGENTIC</span>           <span class="c-u">0/32</span></div>
<div class="sbar"><span><kbd>Space</kbd> pick</span><span><kbd>p</kbd> whole pillar</span><span><kbd>Enter</kbd> run</span></div>`,
  )
}

function endpointsTerm(): string {
  const row = (dot: string, load: boolean, act: boolean, name: string, eng: string, sel = false) =>
    `<div class="l${sel ? " sel" : ""}">${dot} <span class="c-s">${load ? "▴" : " "}</span> <span class="c-g">${act ? "✦" : " "}</span> <span class="w18 c-t">${name}</span><span class="c-u">${eng}</span></div>`
  return term(
    "gbench tui: Endpoints",
    `${row('<span class="c-m">●</span>', true, true, "lfm3-1.7b-nvfp4", "ollama", true)}
${row('<span class="c-m">●</span>', true, false, "qwen3-4b-q4", "lm studio")}
${row('<span class="c-m">●</span>', false, false, "gemma-3-12b", "llama.cpp")}
${row('<span class="c-r">●</span>', false, false, "openrouter-kimi", "api · key from env")}
${row('<span class="c-u">○</span>', false, false, "vllm-box", "checking…")}
<div class="l c-f">──────────────────────────────────────</div>
<div class="l"><span class="c-m">● serving</span> · <span class="c-s">▴ loaded in memory</span> · <span class="c-g">✦ active</span></div>
<div class="l c-u">tokenizer LiquidAI/LFM3-1.7B · budget 2048</div>
<div class="sbar"><span><kbd>a</kbd> add</span><span><kbd>T</kbd> tokenizer</span><span><kbd>R</kbd> reasoning</span></div>`,
  )
}

function infraDialog(): string {
  return term(
    "gbench tui: New run",
    `<div class="dlg"><div class="dh">Missing before this run · this machine's Docker</div>
<div class="l c-u">built from gBench's repo, never pulled:</div>
<div class="l"><span class="c-g">⬡</span> <span class="w14 c-t">cyberseceval</span><span class="c-u">1 image</span></div>
<div class="l"><span class="c-g">⬡</span> <span class="w14 c-t">multipl_e</span><span class="c-u">2 images</span></div>
<div class="l"><span class="c-r">!</span> <span class="w14 c-t">codeforces</span><span class="c-u">manual: tests mirror</span></div>
<div class="l c-u">nothing is built until you accept</div>
<div class="keys"><span><kbd>y</kbd> build &amp; run</span><span><kbd>s</kbd> run anyway</span><span><kbd>Esc</kbd> cancel</span></div></div>`,
  )
}

function budgetTerm(): string {
  return term(
    "gsm8k · reply 37 · reasoning budget 2048",
    `<div class="l"><span class="w10 c-u">thinking</span><span class="pb full"><i></i><em></em></span> <span class="c-t">2048</span><span class="c-u"> / 2048 tok</span></div>
<div class="l"><span class="c-g">✂ budget reached</span> <span class="c-u">→ end message appended:</span></div>
<div class="l c-o">  “…I have to give the solution based on the</div>
<div class="l c-o">   thinking directly now.”</div>
<div class="l"><span class="w10 c-u">answer</span><span class="c-t">The total is 18.</span>  <span class="c-m">✓ scored</span></div>
<div class="l c-f">──────────────────────────────────────────</div>
<div class="l"><span class="c-u">without a budget:</span> <span class="c-r">7,912 tok of thinking · cut · ✗</span></div>`,
  )
}

function sandboxViz(): string {
  return `<div class="sbx" role="img" aria-label="gbench tui and gBench run together inside the sandbox or VM you created">
<div class="lay host"><span class="lt">your machine</span>
<div class="lay vm"><span class="lt">${icon("shield", "ic sm")} your sandbox or VM · <code>pip install "gbench[tui]"</code></span>
<div class="lay dk"><span class="lt">${icon("box", "ic sm")} gbench tui → gBench</span><div class="ctrs"><i>gBench</i><i>bubblewrap</i><i>its Docker</i><i>grader images</i></div></div>
<div class="net"><b>network</b> whatever your sandbox allows: Hugging Face · PyPI · your endpoints</div></div>
<div class="sock">✓ gBench never leaves the sandbox you put it in</div></div></div>`
}

/** The security page's picture: host, the sbx microVM, what crosses between them. */
function sbxViz(): string {
  return `<div class="sbx2" role="img" aria-label="gBench and the TUI inside a Docker Sandboxes microVM: the network is deny-by-default with an allowlist, secrets arrive at exec time, the workspace is shared">
<div class="lay host"><span class="lt">${icon("server", "ic sm")} your machine</span>
<div class="sbx2-g">
<div class="sbx2-side">
<div class="hb">${icon("server", "ic sm")}<div><b>model server</b><span>localhost:8890</span></div></div>
<div class="hb">${icon("key", "ic sm")}<div><b>~/.config/bench.env</b><span>chmod 600 · outside the workspace</span></div></div>
<div class="hb">${icon("disk", "ic sm")}<div><b>./workspace</b><span>your disk, shared with the sandbox</span></div></div>
</div>
<div class="sbx2-links"><span>host.docker.internal:8890 →</span><span>--env-file at exec time →</span><span>mounted →</span></div>
<div class="lay vm"><span class="lt">${icon("lock", "ic sm")} sbx microVM <small>Linux · arm64 on Apple Silicon</small></span>
<div class="lay dk"><span class="lt">${icon("terminal", "ic sm")} gbench tui → gBench</span><div class="ctrs"><i>bubblewrap</i><i>its own Docker daemon</i><i>grader containers</i><i>your agent</i></div></div>
<div class="net"><b>network</b> deny-by-default · allowlist: Hugging Face · PyPI · GitHub · your model server</div></div>
</div></div></div>`
}

function agentTerm(): string {
  return term(
    "claude code · driving gbench tui",
    `<div class="l"><span class="c-o">claude ▸</span> <span class="c-t">gbench tui run --evals cyberseceval --background --json</span></div>
<div class="l c-u">{"ok":false,"error":{"code":"<span class="c-r">infra_missing</span>",</div>
<div class="l c-u"> "hint":"ask the person, then re-run with --build-images"}}</div>
<div class="l"><span class="c-o">claude ▸</span> cyberseceval needs 1 grader image. Build it?</div>
<div class="l"><span class="c-s">you    ▸</span> <span class="c-t">yes</span></div>
<div class="l"><span class="c-o">claude ▸</span> <span class="c-t">gbench tui run … --build-images --background --json</span></div>
<div class="l c-u">{"ok":true,"data":{"job_id":"<span class="c-m">j_7f3a</span>","status":"running"}}</div>
<div class="l"><span class="c-m">◉</span> <span class="c-u">live in Live Run, tagged</span> <span class="c-o">claude</span><span class="cur"></span></div>`,
  )
}

function gateTerm(): string {
  const r = (s: string, a: string, b: string, dd: string, ok: boolean) => `<div class="l"><span class="w14 c-t">${s}</span><span class="w10">${a}</span><span class="w10">${b}</span><span class="${ok ? "c-m" : "c-r"}">${dd}  ${ok ? "✓" : "✗"}</span></div>`
  return term(
    "gbench tui gate",
    `<div class="l"><span class="c-u">$</span> <span class="c-t">gbench tui gate nightly-1204 nightly-1211 --max-drop 1</span></div>
<div class="l c-u"><span class="w14">suite</span><span class="w10">baseline</span><span class="w10">candidate</span>Δ</div>
${r("gsm8k", "71.3", "72.0", "+0.7", true)}${r("ifeval", "64.8", "65.1", "+0.3", true)}${r("mmlu_pro", "52.6", "52.1", "−0.5", true)}${r("humaneval", "48.2", "45.9", "−2.3", false)}
<div class="l"><span class="c-r b">✗ gate failed</span> <span class="c-u">humaneval dropped 2.3 &gt; 1 · exit 1</span></div>
<div class="l c-u">same scaffold_id on both sides ✓ comparable</div>`,
  )
}

/** A few real benchmark cards, for the overview. */
function cardsViz(i: DocsInput, groups: Group[]): string {
  const want = ["gsm8k", "swe_bench_pro", "ifeval", "mmmu_pro"]
  const picks = want
    .map((s) => groups.map((g) => ({ g, d: g.suites.find((d) => d.name === s) })).find((x) => x.d))
    .filter((x): x is { g: Group; d: SuiteDoc } => !!x?.d)
  if (!picks.length) return ""
  return `<div class="sgrid mini">${picks.map(({ g, d }) => suiteCard(d, g, i)).join("")}</div>`
}

// ── home ───────────────────────────────────────────────────────────────────
function home(i: DocsInput, groups: Group[], ncmd: number): string {
  const suites = Object.values(SUITE_DOCS)
  const nSuites = suites.length
  const pillars = groups.filter((g) => g.key !== "named" && g.key !== "all")
  type Stat = [string, string, string]
  const stats: Stat[] = [
    [String(nSuites), "benchmark suites", "#/benchmarks"],
    ...(pillars.length ? [[String(pillars.length), "pillars", "#/benchmarks"] as Stat] : []),
    ...(ncmd ? [[String(ncmd), "JSON commands", "#/agents"] as Stat] : []),
    ["17", "TUI themes", "#/tui"],
  ]
  // Benefit-led sections, alternating copy and visual.
  const bens: { tag: string; ic: string; h: string; p: string; pts: string[]; href: string; more: string; vis: string }[] = [
    {
      tag: "Live Run", ic: "pulse", h: "See every agent's run live",
      p: "Runs you start and runs your coding agents start land in one place, with progress per suite, the log and a lab notebook of every step.",
      pts: ["Tagged by who started it: you, claude, codex…", "Harness errors flagged the moment they happen", "Agents follow it with <code>gbench tui events --follow</code>"],
      href: "#/tui", more: "Tour the TUI", vis: liveRun(),
    },
    {
      tag: "Reasoning budget", ic: "gauge", h: "Never wait on a thinking loop",
      p: "Cap the thinking, not the answer. When a reply hits its budget, gbench tui stops the model, appends an end message and makes it answer from there.",
      pts: ["Per model or per run, from the TUI or the CLI", "Fixes Ollama's ignored Thinking-off switch", "Budgeted runs are tagged, so comparisons stay honest"],
      href: "#/reasoning", more: "How the adapter works", vis: budgetTerm(),
    },
    {
      tag: "Your sandbox", ic: "layers", h: "Runs where you put it",
      p: "Some suites run model-written code and start containers. Create the sandbox or VM you trust, install gBench in it and open gbench tui there: gBench runs right next to it, with that machine's bubblewrap and Docker.",
      pts: ["No runtimes to choose: gBench runs where gbench tui runs", "Before a run: what this machine lacks for the suites you picked", "Docker Sandboxes (<code>sbx</code>) give it a microVM of its own"],
      href: "#/security", more: "Additional security", vis: sandboxViz(),
    },
    {
      tag: "Image provisioning", ic: "box", h: "Missing images? Built for you, with your OK",
      p: "Many suites grade in images gBench never pulls. gbench tui checks before the run and builds them in this machine's Docker from gBench at the installed commit, only when you say yes.",
      pts: ["<kbd>y</kbd> build &amp; run · <kbd>s</kbd> run anyway · <kbd>Esc</kbd> cancel", "Built from gBench's own Dockerfiles", "Manual prerequisites listed, never guessed"],
      href: "#/images", more: "Images &amp; infrastructure", vis: infraDialog(),
    },
    {
      tag: "Agents-first CLI", ic: "braces", h: "Agents drive it, you stay in control",
      p: "Every command speaks versioned JSON with stable exit codes, so agents can plan, run, follow and gate. Building images comes back to you: an agent must ask first.",
      pts: ["<code>infra_missing</code>: the agent must ask before building", "<code>--idempotency-key</code>: a retry never starts a second run", "Runs show up in Live Run with the agent's name"],
      href: "#/agents", more: "The JSON CLI", vis: agentTerm(),
    },
    {
      tag: `${nSuites} suites explained`, ic: "grid", h: "Know what every suite measures",
      p: `One plain sentence per suite, what it needs to run and how gBench scores it, in these docs, the TUI and <code>gbench tui suites --explain</code>.`,
      pts: [pillars.length ? `${pillars.length} pillars: pick one whole, or hand-pick suites` : "Pick suites by name, task or metric", "Filter by what a suite needs: HTTP only, Docker, x86_64, Gemini judge…", "Every suite links to gBench's whole note"],
      href: "#/benchmarks", more: "Browse the benchmarks", vis: cardsViz(i, groups),
    },
    {
      tag: "Regression gates", ic: "shield", h: "Catch regressions",
      p: "Compare runs under the same scaffold and fail a candidate that drops below its baseline. A verdict with an exit code, ready for CI or a nightly agent.",
      pts: ["<code>gbench tui gate --max-drop 1</code> · exit 1 on a drop", "<code>gbench tui compare</code> warns when runs aren't comparable", "Failing sample traces one command away"],
      href: "#/results", more: "Reading results", vis: gateTerm(),
    },
  ]
  const feats: [string, string, string, string][] = [
    ["pulse", "Live Run", "Every run, yours and your agents', with a lab notebook.", "#/tui"],
    ["gauge", "Reasoning budget", "An endpoint adapter caps thinking and forces an answer.", "#/reasoning"],
    ["lock", "Additional security", "Run it all inside a Docker Sandboxes microVM.", "#/security"],
    ["box", "Image provisioning", "Checks and builds grader images, with your consent.", "#/images"],
    ["braces", "JSON CLI", "Versioned envelopes, stable exit codes, background jobs.", "#/agents"],
    ["grid", `${nSuites} suites`, `${pillars.length ? `${pillars.length} pillars, ` : ""}each in one sentence, with gBench's notes.`, "#/benchmarks"],
    ["shield", "Regression gates", "Pass/fail verdicts between baseline and candidate.", "#/results"],
    ["server", "Local engines", "Ollama, LM Studio, llama.cpp, vLLM, SGLang, any OpenAI API.", "#/endpoints"],
  ]
  const max = Math.max(1, ...groups.map((g) => g.suites.length))
  const needCounts = new Map<string, number>()
  for (const d of suites) {
    const c = metaOf(i, d.name).cls
    if (c) needCounts.set(c, (needCounts.get(c) ?? 0) + 1)
  }
  const needOrder = ["http", "linux", "docker", "special"].filter((k) => needCounts.get(k))
  const engines: [string, string, string][] = [
    ["Ollama", "discover, pull, load, keep-alive", "#/endpoints"],
    ["LM Studio", "found on its port, driven with lms", "#/endpoints"],
    ["llama.cpp", "serve a GGUF on demand", "#/endpoints"],
    ["vLLM · SGLang", "any server you already run", "#/endpoints"],
    ["Hosted APIs", "keys by variable name, never inline", "#/endpoints"],
    ["Your agents", "JSON in, JSON out, stable exit codes", "#/agents"],
  ]
  return page(
    "/",
    "Overview",
    `<div class="hero">
<div class="hero-copy">
<div class="kicker"><span class="dot"></span>gbench tui ${esc(i.version)}${i.gbenchVersion ? ` · for gBench ${esc(i.gbenchVersion)}` : ""}</div>
<h1>A lab for watching <span class="gt">agents benchmark models</span>.</h1>
<p class="pitch"><code>gbench tui</code> is the terminal UI and agent CLI of gBench, by Google DeepMind. Point it at any OpenAI-compatible endpoint, pick suites, and it builds what the suites need and shows every run live: yours and your coding agents'.</p>
<div class="cta"><a class="btn pri" href="#/quick-start">Quick start <span>→</span></a><a class="btn" href="#/benchmarks">Browse ${nSuites} benchmarks</a></div>
</div>
<div class="hero-install"><div class="lbl">Install</div>${code("pip install \"gbench[tui]\"\ngbench tui             # opens the TUI")}<p class="small">Running model-written code? <a href="#/security">Put it in a sandbox →</a></p></div>
</div>
<div class="stats">${stats.map(([n, l, h]) => `<a href="${h}"><b>${n}</b><span>${l}</span></a>`).join("")}</div>

${bens.map((b, k) => `<section class="ben${k === 0 ? " wide" : k % 2 ? "" : " rev"}"><div class="ben-copy"><div class="ben-tag"><span class="fi">${icon(b.ic)}</span>${b.tag}</div><h2>${b.h}</h2><p>${b.p}</p><ul class="ticks">${b.pts.map((t) => `<li>${t}</li>`).join("")}</ul><a class="more" href="${b.href}">${b.more} <span>→</span></a></div><div class="ben-vis">${b.vis}</div></section>`).join("\n")}
<p class="ill-note">Terminal windows on this page are illustrative mockups.</p>

<h2 class="sec-t">Everything in the box</h2>
<div class="feats">${feats.map(([ic, t, p, h]) => `<a class="feat" href="${h}"><span class="fi">${icon(ic)}</span><h3>${t}</h3><p>${p}</p></a>`).join("")}</div>

<h2 class="sec-t">The catalog at a glance</h2>
<div class="glance">
<div class="panel"><h3>Suites per pillar</h3><div class="bars">${groups.map((g) => `<a class="brow" href="#/benchmarks?pillar=${g.key}" style="--pc:${accent(g.key)}"><span class="bl">${esc(g.name)}</span><span class="bt"><i style="width:${Math.round((g.suites.length / max) * 100)}%"></i></span><b>${g.suites.length}</b></a>`).join("")}</div></div>
${needOrder.length ? `<div class="panel"><h3>What they need to run</h3><div class="needs">${needOrder.map((k) => `<div class="nd n-${k}"><b>${needCounts.get(k)}</b><span>${esc(CLS[k]?.label ?? k)}</span><i style="width:${Math.round(((needCounts.get(k) ?? 0) / nSuites) * 100)}%"></i></div>`).join("")}</div><p class="small">New run and <code>gbench tui plan</code> say what this machine lacks for the suites you pick. <a href="#/where">Where gBench runs →</a></p></div>` : ""}
</div>

<h2 class="sec-t">Works with what you already run</h2>
<div class="engines">${engines.map(([t, p, h]) => `<a href="${h}"><span class="fi">${icon(t === "Your agents" ? "bot" : t === "Hosted APIs" ? "globe" : "server")}</span><b>${t}</b><span>${p}</span></a>`).join("")}</div>

<div class="endcta"><div class="endcta-copy"><h2>Your first score in four steps.</h2><p>Install, add an endpoint, run. Open these docs any time, offline, with <code>gbench tui docs</code> or <kbd>0</kbd> on the TUI's Home.</p><div class="cta"><a class="btn pri" href="#/quick-start">Quick start <span>→</span></a><a class="btn" href="#/agents">For agents</a></div></div>
<div class="endcta-code">${code("pip install \"gbench[tui]\"\ngbench tui endpoint add --url http://127.0.0.1:11434/v1 --model lfm3:1.7b-nvfp4\ngbench tui run --evals gsm8k --eval-limit 20\ngbench tui docs")}</div></div>`,
    "home",
  )
}

// ── additional security ────────────────────────────────────────────────────
function securityPage(i: DocsInput): string {
  const counts = new Map<string, number>()
  for (const s of Object.keys(SUITE_DOCS)) {
    const c = metaOf(i, s).cls
    if (c) counts.set(c, (counts.get(c) ?? 0) + 1)
  }
  const n = (k: string) => (counts.get(k) ? ` <small class="faint">${counts.get(k)} suites</small>` : "")
  const yes = `<span class="ok">${icon("check", "ic sm")} runs</span>`
  const no = (why: string) => `<span class="no">✗ ${why}</span>`
  const risks: [string, string, string][] = [
    ["code", "Model-written code", "cruxeval, lcb and codeforces execute what the model wrote."],
    ["terminal", "Agent shells", "terminal_bench and SWE-bench give an agent a shell and let it work."],
    ["box", "Grader containers", "Images built from upstream repositories run their own harnesses."],
    ["bot", "Coding agents", "Your agents drive the TUI and its CLI, unattended, for hours."],
  ]
  const step = (k: number, h: string, body: string) => `<div class="step"><span class="sn">${k}</span><div><h3>${h}</h3>${body}</div></div>`
  const check = ["Sandbox created", "Network allowlist set", "Secrets passed with <code>--env-file</code>", "<code>HF_HOME</code> on the workspace", "Agent limits set", "<code>gbench tui doctor</code> green"]
  return page("/security", "Additional security", `${ph("Guide", "Additional security <small>Docker Sandboxes · sbx</small>", "Benchmarking runs code nobody reviewed. Put gBench and the TUI inside a <b>Docker Sandboxes</b> microVM (<code>sbx</code>) and that VM becomes the security boundary: its own kernel, its own Docker daemon, and a network that is closed until you open it.")}
<h2 class="h2s">Why a sandbox</h2>
<div class="risks">${risks.map(([ic, h, p]) => `<div class="card"><span class="fi">${icon(ic)}</span><h3>${h}</h3><p>${p}</p></div>`).join("")}</div>
<div class="callout"><b>The sandbox is the boundary; agent settings are guard rails.</b> Settings → Agents (allowed suites, sample caps, image builds, trust-remote-code) keeps a cooperative agent on the path you chose: it does not stop code that wants out. gbench tui does not create or manage sandboxes: you create one, and run everything inside it.</div>

<h2 class="h2s">How it fits together</h2>
${sbxViz()}
<div class="split2"><div>
<h2 class="h2s first">What runs inside</h2>
<p>An sbx microVM is Linux (arm64 on Apple Silicon) with bubblewrap and its own Docker daemon, so suites that need only HTTP, a Linux sandbox or Docker images run in it.</p>
<p class="small">gBench checks that its containers cannot reach the cloud metadata address <code>169.254.169.254</code>. That check passes inside sbx; on Docker Desktop it depends on its network settings.</p>
</div><div>
${tbl(["Suites need", "In sbx"], [
  [`HTTP only${n("http")}`, yes],
  [`Linux sandbox${n("linux")}`, yes],
  [`Docker images${n("docker")}`, yes],
  [`Host only${n("special")}`, no("needs /dev/kvm or host iptables")],
  ["x86_64-only images", no("no amd64 emulation: use an x86_64 Linux host")],
], "compact")}
</div></div>

<h2 class="h2s">Set it up</h2>
<div class="steps">
${step(1, "Create the sandbox and open its network", `<p>The network is deny-by-default: allow only what gBench needs.</p>${code(`sbx create --name bench shell ./workspace          # or an agent: sbx create --name bench opencode ./workspace
sbx policy allow network --sandbox bench "huggingface.co,**.huggingface.co,hf.co,**.hf.co,**.xethub.hf.co"   # datasets, tokenizers
sbx policy allow network --sandbox bench "pypi.org,files.pythonhosted.org,**.astral.sh,github.com,**.githubusercontent.com"   # installing gbench
sbx policy allow network --sandbox bench "localhost:8890"   # the model server on your machine (its port)`)}<p>Image builds also need their package mirrors (e.g. <code>ports.ubuntu.com,archive.ubuntu.com,security.ubuntu.com,deb.debian.org</code>; putnam_formal needs <code>**.lean-lang.org</code>). When a suite can't download something, gBench reports <code>[INFRA REQUIRED] … could not be downloaded</code> and <code>sbx policy log</code> shows the blocked host: allow it and retry.</p>`)}
${step(2, "Install gBench and check it", code(`sbx exec bench -- bash -lc 'curl -LsSf https://astral.sh/uv/install.sh | sh &&
  ~/.local/bin/uv venv ~/venv --python 3.12 && ~/.local/bin/uv pip install --python ~/venv/bin/python "gbench[tui]"'
sbx exec bench -- ~/venv/bin/gbench tui doctor
sbx exec -it bench -- ~/venv/bin/gbench tui            # the TUI, inside the sandbox`))}
${step(3, "Reach your endpoints", `<p>Servers on your machine are at <code>host.docker.internal</code> from inside the sandbox, and <code>gbench tui endpoint discover</code> looks there too.</p>${code("gbench tui endpoint add --url http://host.docker.internal:8890/v1 --model …")}`)}
${step(4, "Pass secrets at exec time", `<p>Keep keys in an env file <b>outside the workspace</b>, <code>chmod 600</code>, and hand it to each <code>sbx exec</code>:</p>${code(`sbx exec --env-file ~/.config/bench.env bench -- …

# ~/.config/bench.env
GEMINI_API_KEY=…
HF_TOKEN=…
OPENAI_API_KEY=…        # the endpoint's key`)}<div class="callout warn">Never put keys in Settings → gBench environment: that is for non-secret variables and is saved in <code>config.json</code>. Never put them in the workspace either: it is your disk, shared with the sandbox.</div>`)}
${step(5, "Non-secret configuration", `<p>Inside the sandbox, Settings → gBench environment holds the rest: <code>HF_HOME=/path/in/workspace/hf</code> keeps the Hugging Face cache on the workspace disk, and <code>GBENCH_PREREQS_DIR</code> places checkouts.</p>`)}
${step(6, "Agents inside the sandbox", `<p><code>sbx run bench</code> starts the agent. Inside, open <code>gbench tui</code> once and set what agents may do in Settings → Agents; the agent then drives <code>gbench tui … --json</code>.</p>`)}
</div>

<h2 class="h2s">Limits to know</h2>
<ul class="manual">
<li><b>Disk.</b> The microVM's root disk is about 20 GB and its Docker disk about 10 GB. gbench-bfcl alone is 13 GB: <code>docker rmi</code> between images. Full datasets take tens of GB, so keep <code>HF_HOME</code> on the workspace.</li>
<li><b>A full disk is an error, not a score.</b> It shows up as <code>[Errno 28] No space left on device</code>.</li>
<li><b>Keep something attached.</b> sbx stops the microVM when nothing is attached: a <code>--background</code> job started from an <code>sbx exec</code> that has returned dies (<code>worker exited unexpectedly</code>). Run long batches in the foreground of an open <code>sbx exec</code>, or from an agent session (<code>sbx run bench</code>).</li>
<li><b>Architecture.</b> No amd64 emulation: x86_64-only images need an x86_64 Linux host, and host-only suites need the host.</li>
</ul>

<h2 class="h2s">Checklist</h2>
<ul class="checklist">${check.map((c) => `<li>${icon("check", "ic sm")}<span>${c}</span></li>`).join("")}</ul>
${pager("/security")}`)
}

// ── renderDocs ─────────────────────────────────────────────────────────────
export function renderDocs(i: DocsInput): string {
  const cmds = (i.commands ?? []).filter((c) => c.name !== "job-worker")
  const groups = groupsOf(i)
  const all = groups.flatMap((g) => g.suites.map((d) => ({ d, g })))
  const nSuites = Object.keys(SUITE_DOCS).length

  const sideLink = (route: string, label: string, keys: string, extra = "") => `<a href="#${route}" data-s="${esc(`${label} ${keys}`.toLowerCase())}">${label}${extra}</a>`
  const side = `<div class="grp">Get started</div>
${sideLink("/", "Overview", "home intro features")}
${sideLink("/quick-start", "Quick start", "install setup endpoint plan run read")}
<div class="grp">Guide</div>
${sideLink("/tui", "The TUI", "keys screens live run themes home menu")}
${sideLink("/endpoints", "Endpoints &amp; local engines", "ollama lm studio llama.cpp vllm sglang api key")}
${sideLink("/reasoning", "Reasoning budget", "thinking end message adapter ollama")}
${sideLink("/where", "Where gBench runs", "sandbox vm container bubblewrap docker arm64 amd64")}
${sideLink("/security", "Additional security", "security sandbox sbx docker sandboxes microvm network allowlist policy secrets env-file isolation agents")}
${sideLink("/images", "Images &amp; infrastructure", "provision build images grader harness infra_missing")}
${sideLink("/agents", "Agents &amp; CLI", "json commands exit codes background events gate")}
<div class="grp">Reference</div>
${sideLink("/benchmarks", "Benchmarks", "suites scoring pillars", `<b class="n">${nSuites}</b>`)}
<div class="ptree">${groups.map((g) => `<details data-k="${g.key}"><summary><a class="pl" href="#/benchmarks?pillar=${g.key}" data-s="${esc(g.name.toLowerCase())}"><i style="--pc:${accent(g.key)}"></i>${esc(g.name)}</a><b class="n">${g.suites.length}</b></summary>
${g.suites.map((d) => `<a class="s" href="#/benchmarks/${d.name}" data-s="${esc(`${d.name} ${d.name.replace(/_/g, " ")} ${suiteBlurb(d)}`.toLowerCase())}">${esc(d.name)}</a>`).join("")}</details>`).join("")}</div>
${sideLink("/results", "Reading results", "scaffold subject compare null samples")}
<div class="none" id="nav-none" hidden>No matches</div>`

  const pages = [
    home(i, groups, cmds.length),

    page("/quick-start", "Quick start", `${ph("Get started", "Quick start", "Four steps from nothing to gBench's own numbers. Everything here also works from the TUI: run <code>gbench tui</code> and follow the keys.")}
<div class="steps">
<div class="step"><span class="sn">1</span><div><h3>Add an endpoint</h3><p>Only a URL and a model id. Provider, quantization, context and the Hugging Face tokenizer gBench needs are detected.</p>${code("gbench tui endpoint add --url http://127.0.0.1:11434/v1 \\\n  --model lfm3:1.7b-nvfp4")}</div></div>
<div class="step"><span class="sn">2</span><div><h3>Plan</h3><p>The exact gbench command, what this machine lacks for the suites, the images they still need, and gBench's own <code>--dry-run</code> verdict.</p>${code("gbench tui plan --evals gsm8k,ifeval --eval-limit 20")}</div></div>
<div class="step"><span class="sn">3</span><div><h3>Run</h3><p>Foreground, or as a background job agents can wait on. Every run shows up live in the TUI (Live Run, <kbd>2</kbd>).</p>${code("gbench tui run --evals gsm8k --eval-limit 20\ngbench tui run --pillar coding --eval-limit 5")}</div></div>
<div class="step"><span class="sn">4</span><div><h3>Read</h3><p>Scores, provenance, failing sample traces, comparisons and regression gates.</p>${code("gbench tui runs\ngbench tui traces <run> gsm8k --failures")}</div></div>
</div>
<div class="callout"><code>pip install &quot;gbench[tui]&quot;</code> installs gBench and the Node 24 it runs on. Suites that grade in Docker also need images: see <a href="#/images">Images &amp; infrastructure</a>. Suites that run model-written code are safest in a sandbox: see <a href="#/security">Additional security</a>.</div>
${pager("/quick-start")}`),

    page("/tui", "The TUI", `${ph("Guide", "The TUI <small>gbench tui</small>", "Every screen is one key away from Home. <kbd>?</kbd> lists all keys, <kbd>t</kbd> cycles 17 themes, <kbd>0</kbd> on Home opens these docs.")}
${tbl(["Key", "Screen", "What it is for"], [
  ["<kbd>1</kbd>", "New run", "Endpoint, a whole pillar or hand-picked suites (<kbd>Space</kbd>, <kbd>p</kbd> = whole pillar), samples, Thinking, reasoning budget, with a live preview of the gbench command and what this machine lacks. Starting a run checks the images the suites need first (<a href=\"#/images\">Images</a>)."],
  ["<kbd>2</kbd>", "Live Run", "Every run as it happens, yours and your agents': progress per suite, the log, and a lab notebook of every step."],
  ["<kbd>3</kbd>", "Endpoints", "Add, discover local servers, pull into Ollama, load/unload, import a GGUF, set the tokenizer (<kbd>T</kbd>) and the reasoning budget (<kbd>R</kbd>)."],
  ["<kbd>4</kbd>", "Memory fit", "Weights + KV cache vs this machine's memory (hf-mem)."],
  ["<kbd>5</kbd>", "Results", "Runs, scores, provenance (scaffold/subject ids), sample traces; mark two runs and compare; export, delete, or <kbd>o</kbd> for an HTML report in the browser."],
  ["<kbd>6</kbd>", "Leaderboard", "Each model's latest valid score per suite: charts (ranking by the mean or one suite, best per suite, the selected model's pillars and runs over time) or a table with <kbd>v</kbd>; <kbd>o</kbd> opens an HTML report with the same charts and radar profiles per model."],
  ["<kbd>7</kbd>", "Suites", "gBench's catalog by pillar: what each suite needs, what it measures and how it is scored. <kbd>m</kbd> opens Metrics: what each suite recorded in your runs."],
  ["<kbd>8</kbd>", "Data", "SQLite over every result (<code>gbench_results.db</code>): saved queries, SQL, JSONL/Parquet export."],
  ["<kbd>9</kbd>", "Settings", "By section (Tab): appearance, run defaults, the endpoint adapter, agents, gBench environment (a searchable editor for gBench's variables) and this installation."],
  ["<kbd>0</kbd>", "Docs", "These docs, in your browser."],
])}
<div class="figs2"><figure class="fig">${liveRun()}<figcaption><b>Live Run</b> (<kbd>2</kbd>): illustrative mockup.</figcaption></figure><figure class="fig">${picker()}<figcaption><b>New run</b> (<kbd>1</kbd>): pick a whole pillar or hand-pick suites. Illustrative mockup.</figcaption></figure></div>
${pager("/tui")}`),

    page("/endpoints", "Endpoints & local engines", `${ph("Guide", "Endpoints &amp; local engines", "Anything that speaks the OpenAI chat API works: hosted APIs, or a server on this machine. gbench tui finds the local ones for you.")}
<div class="cols">
<div class="card ic-card"><span class="fi">${icon("server")}</span><h3>Ollama</h3><p><code>gbench tui endpoint discover</code>, <code>gbench tui endpoint pull &lt;model&gt;</code>, keep-alive load/unload. Reasoning models get the thinking switch fixed (<a href="#/reasoning">see Reasoning</a>).</p></div>
<div class="card ic-card"><span class="fi">${icon("server")}</span><h3>LM Studio</h3><p>Discovered on its port; <code>gbench tui endpoint load</code> / <code>unload</code> drive <code>lms</code>.</p></div>
<div class="card ic-card"><span class="fi">${icon("server")}</span><h3>llama.cpp · vLLM · SGLang</h3><p><code>gbench tui endpoint import-gguf file.gguf</code> serves a GGUF with llama-server, started on demand for each run. Any other OpenAI-compatible server works by URL.</p></div>
</div>
<div class="callout">Secrets travel by variable <b>name</b>: <code>gbench tui endpoint set &lt;name&gt; --api-key-env API_KEY</code>. The key itself never reaches a command line or a log.</div>
<div class="split"><div><h2 class="h2s">In the TUI</h2><p>Endpoints (<kbd>3</kbd>) marks each model: <b class="c-ok">●</b> serving (or down), <b class="c-info">▴</b> loaded in memory, <b class="c-warn">✦</b> the active endpoint new runs use.</p><p>Inside a Docker Sandbox, servers on your machine are at <code>host.docker.internal</code>: see <a href="#/security">Additional security</a>.</p></div>${endpointsTerm()}</div>
${pager("/endpoints")}`),

    page("/reasoning", "Reasoning budget", `${ph("Guide", "Reasoning: Thinking, budget, end message", "With <b>Thinking</b> on, gBench lets reasoning models think (<code>--eval-thinking</code>), up to <b>Max output tokens</b> per reply. A <b>reasoning budget</b> caps the thinking alone: when a reply has used that many reasoning tokens and has not started its answer, gbench tui stops the model, appends the <b>end message</b> to its reasoning, and asks it to answer from there.")}
<div class="cols">
<div class="card"><h3>Per model</h3><p>Endpoints → <kbd>R</kbd>, or:</p>${code("gbench tui endpoint set lfm3-1.7b-nvfp4 \\\n  --reasoning-budget 2048 \\\n  --reasoning-end-message \"Time is up. Answer now.\"")}</div>
<div class="card"><h3>Per run</h3><p>New run shows both fields when Thinking is on, or:</p>${code("gbench tui run --evals gsm8k --thinking \\\n  --max-output-tokens 8192 --reasoning-budget 1024")}</div>
<div class="card"><h3>Default end message</h3><p>“Considering the limited time by the user, I have to give the solution based on the thinking directly now.”</p></div>
</div>
<h2 class="h2s">How it works</h2>
<div class="flow"><div><b>gBench</b><span>asks the adapter</span></div><i>→</i><div><b>adapter</b><span>127.0.0.1:11439 · counts reasoning tokens</span></div><i>→</i><div><b>your server</b><span>streams the reply</span></div></div>
<p>gBench has no reasoning-budget option, so gbench tui runs a small <b>endpoint adapter</b> on <code>127.0.0.1:11439</code> for the run and gives gBench its URL. It streams each reply from the server and counts reasoning tokens. When the budget runs out, it sends the conversation again with the reasoning so far plus the end message as a prefilled assistant turn (thinking off), and returns one reply: reasoning, then answer. Usage counts both passes. Runs with a budget are tagged <code>reasoning_budget:N</code>. Performance runs never go through the adapter, so their timings stay the server's own.</p>
<div class="callout warn"><b>Ollama and Thinking off.</b> Ollama ignores gBench's switch (<code>chat_template_kwargs.enable_thinking=false</code>), so a reasoning model thinks anyway, and suites with a short official cap (gsm8k: 256 tokens) cut every reply before the answer. With LFM3 1.7B that turned gsm8k from 100 % into 0 %. For Ollama reasoning models the adapter turns Thinking off into <code>reasoning_effort: "none"</code>. It is on by default (Settings → Ollama thinking switch).</div>
${pager("/reasoning")}`),

    page("/where", "Where gBench runs", `${ph("Guide", "Where gBench runs", "gBench runs on the machine gbench tui runs on. Create the sandbox, VM or container you trust, install gBench in it with <code>pip install &quot;gbench[tui]&quot;</code>, and open <code>gbench tui</code> there: every run, image build and file stays inside it.")}
<div class="split wide-l"><div>${sandboxViz()}</div><div>
<h2 class="h2s first">What suites need from that machine</h2>
${tbl(["Suites", "Need", "Without it"], [
  ["Most suites", "HTTP to your endpoint", "-"],
  ["Code-executing (lcb, cruxeval, scicode…)", "Linux with bubblewrap (<code>apt install bubblewrap</code>)", "gBench marks them <code>infra_required</code>"],
  ["Graders and harnesses (swe_bench_*, terminal_bench, bfcl…)", "A Docker daemon, and images built from gBench's repo (<a href=\"#/images\">Images</a>)", "gBench marks them <code>infra_required</code>"],
  ["x86_64-only images (swe_bench_pro, skillsbench…)", "An amd64 machine, or a Docker that emulates it with <code>DOCKER_DEFAULT_PLATFORM=linux/amd64</code> (Settings → gBench environment)", "the image build stops at its mirror check"],
], "wrap")}
</div></div>
<div class="callout"><b>Apple Silicon.</b> Turn on Docker Desktop's Rosetta emulation (Settings → General → <i>Use Rosetta for x86_64/amd64 emulation</i>) and set <code>DOCKER_DEFAULT_PLATFORM=linux/amd64</code> in Settings → gBench environment. Under QEMU instead, some builds crash (uv in mcp_bench, the Docker CLI in terminal_bench). On an M4 Pro with Rosetta every x86_64-only image built except putnam_formal's (its Mathlib build needs more than 8 GB of Docker memory); bigcodebench and multipl_e also ran there. The suites that reach the model through gBench's relay (the SWE-bench family, skillsbench, mobilegym) or start containers from Harbor's harness (terminal_bench…) need a Linux Docker host: the relay listens on 172.17.0.1, which a Mac does not have (<code>GBENCH_&lt;SUITE&gt;_TASK_HOST</code> moves it), and inside Docker Desktop's VM the Docker socket belongs to root, which the harness, running as your user, cannot open.</div>
<div class="callout">gbench tui only warns: New run and <code>gbench tui plan</code> say what this machine lacks for the suites you picked, <code>gbench tui doctor</code> checks bubblewrap and Docker, and <code>gbench --preflight</code> is the final word.</div>
<div class="callout"><b>Want a harder boundary?</b> Run all of it inside a Docker Sandboxes microVM: <a href="#/security">Additional security</a> shows the setup.</div>
${pager("/where")}`),

    securityPage(i),

    page("/images", "Images & infrastructure", `${ph("Guide", "Images &amp; infrastructure", "Many suites grade or run their harness inside Docker images that gBench <b>builds from its own repository and never pulls</b>: no registry has them. They must be built from the gBench repo at the commit that is installed, in this machine's Docker. gbench tui checks this before a run and asks before building anything.")}
<div class="steps3">
<div class="card"><span class="sn">1</span><h3>Check</h3><p>Before a run, gbench tui asks gBench's preflight which of the selected suites are missing something, and lists the images to build.</p></div>
<div class="card"><span class="sn">2</span><h3>Ask</h3><p>Nothing is built without your consent: <kbd>y</kbd> in the TUI, a prompt or <code>--build-images</code> on the CLI. Agents get an error and must ask you.</p></div>
<div class="card"><span class="sn">3</span><h3>Build</h3><p>From a checkout of gBench at the exact installed commit, in this machine's Docker, where gBench will look for them. When gBench then asks for another image (swe_bench_live needs two), it is built next.</p></div>
</div>
<div class="split"><div><h2 class="h2s">In the TUI</h2><p>When you start a run (New run, <kbd>1</kbd>) and something is missing, a dialog lists the images per suite and the manual steps, then asks:</p>
<ul class="keys-list"><li><kbd>y</kbd> build the images, then run</li><li><kbd>s</kbd> run anyway (those suites will likely fail with a harness error)</li><li><kbd>Esc</kbd> cancel</li></ul></div>${infraDialog()}</div>
<h2 class="h2s">On the CLI</h2>
${tbl(["Command / flag", "What it does"], [
  ["<code>gbench tui run … --build-images</code>", "Build the missing images without asking, then run."],
  ["<code>gbench tui run … --skip-infra-check</code>", "Don't check the suites' images before starting."],
  ["<code>gbench tui run …</code> in a terminal", "Shows what is missing and asks y/N before building."],
  ["<code>gbench tui plan …</code>", "Includes the images section: what is missing, or <code>images nothing missing</code>."],
  ["<code>gbench tui provision --evals aime,cyberseceval</code>", "Check and build ahead of time. <code>--dry-run</code> only lists what is missing and the exact build steps; <code>--yes</code> builds without asking."],
], "wrap")}
${code("gbench tui provision --evals aime,cyberseceval --dry-run\ngbench tui provision --evals aime,cyberseceval --yes")}
<h2 class="h2s">For agents</h2>
<p>A non-interactive caller (an agent, <code>--json</code>, no TTY) never builds silently: the run is refused with error code <code>infra_missing</code> (exit 2) and the plan in <code>error.data</code>. The agent must <b>ask the person</b>, then re-run with <code>--build-images</code> (or <code>gbench tui provision … --yes</code>), or with <code>--skip-infra-check</code> to run anyway.</p>
${code('{"schema_version":"2.0","ok":false,\n "error":{"code":"infra_missing",\n  "message":"1 image(s) are missing for cyberseceval: …",\n  "hint":"ask the person, then re-run with --build-images (or gbench tui provision …); --skip-infra-check runs anyway",\n  "data":{"builds":[…],"manual":[…]}}}')}
<h2 class="h2s">Still manual</h2>
<p>Some prerequisites can't be built for you. gbench tui lists them in the dialog, in <code>gbench tui plan</code> and <code>gbench tui provision</code>, but does not do them:</p>
<ul class="manual"><li><b>Datasets</b>: e.g. codeforces' <code>generated_tests</code> mirror, or checkouts outside the gBench repo.</li><li><b>API keys</b>: e.g. <code>GEMINI_API_KEY</code> for suites graded by a Gemini judge.</li><li><b>Benchmark checkouts</b>: e.g. API-Bank.</li><li><b>Hardware</b>: <code>/dev/kvm</code> for suites that boot emulators or VMs.</li></ul>
${pager("/images")}`),

    page("/agents", "Agents & CLI", `${ph("Guide", "For coding agents <small>gbench tui … --json</small>")}
<div class="split"><div>
<p class="lead">Every command answers with a versioned JSON envelope (<code>{"schema_version":"2.0","ok":true,"data":…}</code>) and stable exit codes: <code>0</code> ok · <code>1</code> verdict failed · <code>2</code> config or harness error · <code>124</code> timeout. A background run is a job: <code>status</code> reads it, <code>events --follow --run &lt;job_id&gt;</code> streams it and ends with the job, <code>cancel</code> stops it. Runs agents start appear in Live Run, tagged with the agent's name.</p>
${code("gbench tui context --json\ngbench tui run --evals gsm8k --eval-limit 20 --background \\\n  --idempotency-key nightly-gsm8k --json\ngbench tui events --follow --run <job_id> --timeout 3600 --json\ngbench tui gate <baseline> <candidate> --max-drop 1 --json")}
<div class="callout">If a run needs images that aren't built, agents get <code>infra_missing</code> and must ask the person first: see <a href="#/images">Images &amp; infrastructure</a>.</div>
</div>${agentTerm()}</div>
<div class="callout">What agents may do (samples per suite, which suites, image builds, export format) is yours to set in Settings → Agents. Outside it, agents get <code>not_allowed</code> with a hint to ask you. These are guard rails for a cooperative agent; for a boundary, run the agent in a sandbox (<a href="#/security">Additional security</a>).</div>
${cmds.length ? `<h2 class="h2s">Commands <small>${cmds.length}</small></h2>${tbl(["Command", "Summary"], cmds.map((c) => [`<code>gbench tui ${esc(c.name)}</code>`, esc(c.summary)]), "wrap")}` : ""}
${pager("/agents")}`),

    benchmarksPage(i, groups),

    ...all.map(({ d, g }, k) => suitePage(d, g, i, all[k - 1]?.d, all[k + 1]?.d)),

    page("/results", "Reading results", `${ph("Reference", "Reading results")}
<div class="cols">
<div class="card"><h3>Subject × scaffold</h3><p>gBench identifies a result by the model (subject) and how it was asked (scaffold). Compare two runs only under the same <code>scaffold_id</code>. <code>gbench tui compare</code> says so when you can't.</p></div>
<div class="card"><h3>Endpoint URL is part of the scaffold</h3><p>For a server gBench didn't start, the scaffold pins the endpoint URL. The same model gets different scaffold ids at <code>127.0.0.1</code>, at <code>host.docker.internal</code> or through the adapter. Keep the URL fixed when you compare.</p></div>
<div class="card"><h3>null ≠ 0</h3><p><code>accuracy: null</code> means gBench withheld the score (harness error). Exit 2 is a setup problem, not a verdict on the model: read the log. A missing image is the usual cause: see <a href="#/images">Images</a>.</p></div>
<div class="card"><h3>Samples</h3><p><code>--eval-limit</code> is for quick looks. Only full sets give leaderboard-grade numbers.</p></div>
</div>
${pager("/results")}`),

    page("/404", "Not found", `${ph("", "Page not found", 'That page isn\'t here. <a href="#/">Back to the overview</a>.')}`),
  ]

  const favicon = `data:image/svg+xml,${encodeURIComponent('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#3d8af0"/><stop offset=".6" stop-color="#7a52f5"/><stop offset="1" stop-color="#b045d6"/></linearGradient></defs><rect width="32" height="32" rx="8" fill="url(#g)"/><text x="16" y="22.5" font-family="Helvetica,Arial,sans-serif" font-size="19" font-weight="700" fill="#fff" text-anchor="middle">g</text></svg>')}`

  return `<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>gBench tui ${esc(i.version)}: documentation</title>
<link rel="icon" href="${favicon}">
<script>try{var t=localStorage.getItem("gbench-docs-theme");if(t!=="dark"&&t!=="light")t=matchMedia("(prefers-color-scheme: dark)").matches?"dark":"light";document.documentElement.setAttribute("data-theme",t)}catch(e){}</script>
<noscript><style>.page[hidden]{display:block!important}.page{padding-bottom:40px;border-bottom:1px solid var(--rule);margin-bottom:40px}#theme,.needf,.filter{display:none!important}</style></noscript>
<style>
:root{--bg:#fbfaf8;--side:#f5f3ef;--panel:#fff;--raised:#f2efea;--rule:#e6e1d9;--rule2:#d8d1c6;--text:#1b1a22;--soft:#3a3846;--muted:#5d5a6b;--faint:#827d8f;--sapphire:#1d6bd0;--violet:#6a3ff0;--orchid:#8f2fb8;--coral:#c8343f;--mint:#0b7a4f;--gold:#8f5b00;--accent-bg:rgba(106,63,240,.08);--pre:#f4f1ec;--shadow:0 1px 2px rgba(40,25,70,.05),0 8px 24px -14px rgba(40,25,70,.16);--grad:linear-gradient(90deg,#5fafff,#af87ff 38%,#d787ff 68%,#ff8787);--gradt:linear-gradient(90deg,#2a7fe8,#7a52f5 40%,#b045d6 70%,#e8505a);--glow:rgba(175,135,255,.22);--mono:"JetBrains Mono","SF Mono",ui-monospace,Menlo,Consolas,monospace;--sans:Inter,"SF Pro Text",system-ui,-apple-system,"Segoe UI",sans-serif;
--p-general:#1d6bd0;--p-mathematics:#6a3ff0;--p-coding:#0b7a4f;--p-long:#a86b00;--p-agentic:#9b33c4;--p-multimodal:#c2510f;--p-safety:#c8343f;--p-pretraining:#0e7a8a;--p-audio:#b8307a;color-scheme:light}
[data-theme=dark]{--bg:#0c0d13;--side:#0f1018;--panel:#13151f;--raised:#1a1d2a;--rule:#262a3b;--rule2:#33384e;--text:#e8eaf4;--soft:#c6cadc;--muted:#a0a5bd;--faint:#7a7f9c;--sapphire:#5fafff;--violet:#af87ff;--orchid:#d787ff;--coral:#ff8787;--mint:#5fffaf;--gold:#ffd75f;--accent-bg:rgba(175,135,255,.12);--pre:#090a0f;--shadow:none;--gradt:var(--grad);--glow:rgba(175,135,255,.22);
--p-general:#5fafff;--p-mathematics:#af87ff;--p-coding:#5fd7a0;--p-long:#ffd75f;--p-agentic:#d787ff;--p-multimodal:#ffaf5f;--p-safety:#ff8787;--p-pretraining:#5fd7d7;--p-audio:#ff87c8;color-scheme:dark}
*{box-sizing:border-box}[hidden]{display:none!important}.hidden{display:none!important}
html{scroll-padding-top:78px}
body{margin:0;background:var(--bg);color:var(--text);font:15px/1.65 var(--sans);-webkit-font-smoothing:antialiased}
a{color:var(--sapphire);text-decoration:none}a:hover{text-decoration:underline}
code{font-family:var(--mono);font-size:.87em;color:var(--orchid);overflow-wrap:break-word}
pre{position:relative;background:var(--pre);border:1px solid var(--rule);border-radius:10px;padding:13px 16px;overflow:auto;margin:12px 0}pre code{color:var(--soft);font-size:13px;line-height:1.6;overflow-wrap:normal}
pre .cp{position:absolute;top:7px;right:7px;font:11px var(--mono);color:var(--muted);background:var(--panel);border:1px solid var(--rule);border-radius:6px;padding:2px 8px;cursor:pointer;opacity:0;transition:opacity .15s}pre:hover .cp,pre .cp:focus{opacity:1}
@media (hover:none){pre .cp{opacity:1}}
kbd{font:12px var(--mono);background:var(--panel);border:1px solid var(--rule2);border-bottom-width:2px;border-radius:5px;padding:0 6px;color:var(--text)}
.faint{color:var(--faint)}
/* top bar */
.top{position:fixed;top:0;left:0;right:0;height:60px;z-index:20;display:flex;align-items:center;gap:14px;padding:0 18px;background:color-mix(in srgb,var(--bg) 88%,transparent);backdrop-filter:blur(12px);border-bottom:1px solid var(--rule)}
.top::after{content:"";position:absolute;left:0;right:0;bottom:-1px;height:2px;background:var(--grad);opacity:.6}
.brand{display:flex;align-items:baseline;gap:9px;color:var(--text);width:236px;flex:none}.brand:hover{text-decoration:none}
.wm{font:800 21px/1 var(--sans);letter-spacing:-.035em}.wm b{font-weight:800;background:var(--gradt);-webkit-background-clip:text;background-clip:text;color:transparent}
.brand .tag{font:600 10.5px/1 var(--mono);letter-spacing:.08em;text-transform:uppercase;color:var(--muted);border:1px solid var(--rule2);border-radius:6px;padding:4px 7px;transform:translateY(-2px)}
.sbox{position:relative;flex:0 1 380px;display:flex;align-items:center}.sbox .ic{position:absolute;left:11px;width:16px;height:16px;color:var(--faint)}
.sbox input{width:100%;background:var(--panel);border:1px solid var(--rule);border-radius:9px;padding:8px 36px 8px 34px;color:var(--text);font:14px var(--sans);outline:none}.sbox input:focus{border-color:var(--violet);box-shadow:0 0 0 3px var(--accent-bg)}
.sbox kbd{position:absolute;right:9px;color:var(--faint)}
.tr{margin-left:auto;display:flex;align-items:center;gap:12px}.ver{font:12px var(--mono);color:var(--faint);white-space:nowrap}
.ibtn{display:grid;place-items:center;width:36px;height:36px;border-radius:9px;border:1px solid var(--rule);background:var(--panel);color:var(--soft);cursor:pointer;flex:none}.ibtn:hover{color:var(--violet);border-color:var(--violet)}.ibtn .ic{width:18px;height:18px}
.menu-btn{display:none}
[data-theme=light] .i-sun,[data-theme=dark] .i-moon{display:none}
/* sidebar */
.side{position:fixed;top:60px;bottom:0;left:0;width:272px;overflow-y:auto;background:var(--side);border-right:1px solid var(--rule);padding:18px 14px 40px;font-size:14px;z-index:15}
.side .grp{font:600 11px var(--mono);letter-spacing:.09em;text-transform:uppercase;color:var(--faint);margin:18px 10px 6px}.side .grp:first-child{margin-top:2px}
.side a{display:flex;align-items:center;gap:8px;padding:6px 10px;border-radius:8px;color:var(--soft);line-height:1.35}.side a:hover{background:var(--raised);text-decoration:none;color:var(--text)}
.side a.on{background:var(--accent-bg);color:var(--violet);font-weight:600;box-shadow:inset 3px 0 0 var(--violet)}
.side .n{margin-left:auto;font:500 11px var(--mono);color:var(--faint)}
.ptree{margin:2px 0 4px 10px;border-left:1px solid var(--rule)}
.ptree summary{display:flex;align-items:center;list-style:none;cursor:pointer;padding-left:4px;border-radius:8px}.ptree summary::-webkit-details-marker{display:none}
.ptree summary::before{content:"›";width:12px;color:var(--faint);transition:transform .15s;display:inline-block;text-align:center;flex:none}.ptree details[open]>summary::before{transform:rotate(90deg)}
.ptree summary a{flex:1;padding:5px 6px;font-size:13px}.ptree summary a i{width:7px;height:7px;border-radius:50%;background:var(--pc);flex:none}.ptree summary .n{margin-right:8px}
.ptree a.s{font:12.5px var(--mono);padding:3px 10px 3px 30px;color:var(--muted)}.ptree a.s.on{color:var(--violet)}
.side .none{color:var(--faint);padding:8px 10px;font-size:13px}
.searching .side .grp{display:none}
.scrim{display:none}
/* main */
main{margin-left:272px;padding:96px 56px 80px}
.page{max-width:1000px;margin:0 auto}.page.home{max-width:1100px}
.ph{margin:0 0 22px}.eyebrow{font:600 12px var(--mono);letter-spacing:.09em;text-transform:uppercase;color:var(--violet)}
h1{font-size:36px;line-height:1.15;letter-spacing:-.02em;margin:4px 0 10px}h1 small,.h2s small{font:500 13px var(--mono);color:var(--faint);margin-left:10px;letter-spacing:.04em;white-space:nowrap}
.lead{color:var(--soft);font-size:16.5px;max-width:800px;margin:0 0 14px}
p{color:var(--soft)}
.h2s{font-size:21px;letter-spacing:-.01em;margin:38px 0 10px}.h2s.first{margin-top:0}
h3{font-size:16px;margin:0 0 6px}
.cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:16px;margin:18px 0}
.card{background:var(--panel);border:1px solid var(--rule);border-radius:14px;padding:18px 20px;box-shadow:var(--shadow);min-width:0}.card p{margin:0;color:var(--muted);font-size:14px}.card pre{margin-bottom:0}
.fi{display:grid;place-items:center;width:40px;height:40px;border-radius:11px;background:var(--accent-bg);color:var(--violet);margin-bottom:12px;flex:none}.fi .ic{width:21px;height:21px}
.split{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,420px);gap:32px;align-items:start}.split>.term{margin-top:20px}
.split.wide-l{grid-template-columns:minmax(0,.85fr) minmax(0,1.15fr)}
.split2{display:grid;grid-template-columns:minmax(0,1.05fr) minmax(0,.95fr);gap:30px;align-items:start;margin:30px 0 8px}
.tw{overflow-x:auto;margin:12px 0;border:1px solid var(--rule);border-radius:12px;background:var(--panel);box-shadow:var(--shadow)}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;padding:9px 14px;border-bottom:1px solid var(--rule);vertical-align:top}tr:last-child td{border-bottom:0}th{color:var(--faint);font:600 11px var(--mono);text-transform:uppercase;letter-spacing:.07em;background:var(--raised)}td:first-child{white-space:nowrap}td{color:var(--soft)}
.tw.wrap td:first-child{white-space:normal;min-width:150px}.tw.compact td{padding:8px 12px}
td code{white-space:nowrap}.tw.wrap td code{white-space:normal}
td .ok{color:var(--mint);font-weight:600;white-space:nowrap}td .no{color:var(--coral)}td small{font:11px var(--mono);margin-left:4px;white-space:nowrap}
.callout{border-left:3px solid var(--violet);background:var(--accent-bg);padding:12px 16px;border-radius:0 10px 10px 0;color:var(--soft);margin:18px 0;font-size:14.5px}.callout.warn{border-color:var(--gold);background:color-mix(in srgb,var(--gold) 9%,transparent)}
.c-ok{color:var(--mint)}.c-info{color:var(--sapphire)}.c-warn{color:var(--gold)}
.steps{display:grid;gap:14px;margin:8px 0 20px}.step{display:grid;grid-template-columns:44px minmax(0,1fr);gap:16px;background:var(--panel);border:1px solid var(--rule);border-radius:14px;padding:18px 20px;box-shadow:var(--shadow)}.step p{margin:0 0 4px;color:var(--muted)}.step pre{margin-bottom:6px}.step .callout{margin:10px 0 0}
.sn{display:grid;place-items:center;width:36px;height:36px;border-radius:50%;background:linear-gradient(135deg,#3d8af0,#7a52f5 60%,#b045d6);color:#fff;font:700 15px var(--sans)}
.steps3{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:18px 0}.steps3 .sn{margin-bottom:10px}
.flow{display:flex;align-items:stretch;gap:10px;margin:14px 0 6px;flex-wrap:wrap}.flow div{flex:1;min-width:160px;background:var(--panel);border:1px solid var(--rule);border-radius:12px;padding:10px 14px;box-shadow:var(--shadow)}.flow b{display:block;font-family:var(--mono);font-size:13px;color:var(--violet)}.flow span{font-size:13px;color:var(--muted)}.flow i{align-self:center;font-style:normal;color:var(--faint);font-size:20px}
.keys-list,.manual{padding-left:0;list-style:none}.keys-list li{margin:6px 0;color:var(--soft)}.keys-list kbd{margin-right:8px}
.manual li{position:relative;padding:9px 14px 9px 36px;margin:8px 0;background:var(--panel);border:1px solid var(--rule);border-radius:10px;color:var(--soft);font-size:14.5px}.manual li::before{content:"!";position:absolute;left:12px;top:12px;width:16px;height:16px;border-radius:50%;background:color-mix(in srgb,var(--gold) 18%,transparent);color:var(--gold);font:700 11px/16px var(--mono);text-align:center}
.pager{display:flex;justify-content:space-between;gap:14px;margin:46px 0 0;padding-top:20px;border-top:1px solid var(--rule)}.pager a{display:flex;flex-direction:column;padding:10px 16px;border:1px solid var(--rule);border-radius:12px;background:var(--panel);color:var(--text);font-weight:600;min-width:0;max-width:48%}.pager a:hover{border-color:var(--violet);text-decoration:none}.pager a.nx{text-align:right;margin-left:auto}.pager small{font:500 11.5px var(--mono);color:var(--faint)}.pager code{color:var(--text)}
/* home */
.hero{display:grid;grid-template-columns:minmax(0,1.35fr) minmax(0,1fr);gap:40px;align-items:end;padding:8px 0 30px;position:relative;isolation:isolate}
.hero::before{content:"";position:absolute;inset:-80px -40px auto auto;width:520px;height:420px;background:radial-gradient(closest-side,var(--glow),transparent);pointer-events:none;z-index:-1}
.kicker{display:inline-flex;align-items:center;gap:8px;margin:6px 0 6px;font:500 12px var(--mono);color:var(--muted);border:1px solid var(--rule);background:var(--panel);border-radius:999px;padding:3px 12px}.kicker .dot{width:7px;height:7px;border-radius:50%;background:var(--mint);box-shadow:0 0 0 3px color-mix(in srgb,var(--mint) 22%,transparent)}
.hero h1{font-size:52px;line-height:1.05;letter-spacing:-.035em;margin:14px 0 16px}.gt{background:var(--gradt);-webkit-background-clip:text;background-clip:text;color:transparent}
.pitch{font-size:17.5px;color:var(--soft);max-width:640px;margin:0 0 22px}
.cta{display:flex;gap:12px;flex-wrap:wrap}.btn{display:inline-flex;align-items:center;gap:8px;padding:11px 20px;border-radius:11px;font-weight:650;border:1px solid var(--rule2);background:var(--panel);color:var(--text);box-shadow:var(--shadow)}.btn:hover{text-decoration:none;border-color:var(--violet)}.btn.pri{border:0;color:#fff;background:linear-gradient(90deg,#2f7ce6,#6f47ee 55%,#a23fcb);box-shadow:0 10px 24px -10px rgba(106,63,240,.6)}.btn.pri:hover{filter:brightness(1.06)}
.hero-install .lbl{font:600 11px var(--mono);letter-spacing:.09em;text-transform:uppercase;color:var(--faint)}.hero-install .small{margin-top:4px}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));border:1px solid var(--rule);border-radius:16px;background:var(--panel);box-shadow:var(--shadow);overflow:hidden;margin:6px 0 34px}
.stats a{padding:16px 18px;border-left:1px solid var(--rule);color:var(--muted);font-size:13px}.stats a:first-child{border-left:0}.stats a:hover{background:var(--raised);text-decoration:none}.stats b{display:block;font-size:30px;line-height:1.1;letter-spacing:-.02em;color:var(--text);font-weight:800}
.fig{margin:0 0 30px;min-width:0}.fig figcaption{font-size:13.5px;color:var(--muted);margin-top:12px;text-align:center}
.figs2{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:22px;margin-top:22px}
.sec-t{font-size:26px;letter-spacing:-.02em;margin:40px 0 16px}
.feats{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}
.feat{display:block;background:var(--panel);border:1px solid var(--rule);border-radius:14px;padding:18px;box-shadow:var(--shadow);color:inherit;transition:border-color .15s,transform .15s}.feat:hover{text-decoration:none;border-color:var(--violet);transform:translateY(-2px)}
.feat h3{font-size:15.5px}.feat p{margin:0;font-size:13.5px;color:var(--muted)}
.glance{display:grid;grid-template-columns:1.4fr 1fr;gap:16px}.panel{background:var(--panel);border:1px solid var(--rule);border-radius:14px;padding:18px 20px;box-shadow:var(--shadow);min-width:0}.panel h3{font:600 12px var(--mono);letter-spacing:.08em;text-transform:uppercase;color:var(--faint);margin-bottom:12px}
.bars{display:grid;gap:9px}.brow{display:grid;grid-template-columns:minmax(0,210px) 1fr 30px;gap:12px;align-items:center;color:var(--soft);font-size:13.5px}.brow:hover{text-decoration:none;color:var(--text)}.bl{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}.bt{height:10px;border-radius:99px;background:var(--raised);overflow:hidden}.bt i{display:block;height:100%;border-radius:99px;background:var(--pc,var(--violet))}.brow b{font:600 13px var(--mono);text-align:right;color:var(--text)}
.needs{display:grid;grid-template-columns:1fr 1fr;gap:10px}.nd{position:relative;border:1px solid var(--rule);border-radius:12px;padding:10px 12px 14px;overflow:hidden}.nd b{display:block;font-size:24px;line-height:1.1;color:var(--text)}.nd span{font-size:12.5px;color:var(--muted)}.nd i{position:absolute;left:0;bottom:0;height:4px;background:currentColor}.nd.n-http{color:var(--mint)}.nd.n-linux{color:var(--sapphire)}.nd.n-docker{color:var(--coral)}.nd.n-special{color:var(--gold)}
.small{font-size:13px;color:var(--muted);margin:12px 0 0}
.engines{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}.engines a{display:grid;grid-template-columns:40px minmax(0,1fr);grid-template-rows:auto auto;column-gap:12px;align-items:center;padding:14px 16px;border-radius:14px;border:1px solid var(--rule);background:var(--panel);box-shadow:var(--shadow);color:var(--text)}.engines a:hover{text-decoration:none;border-color:var(--violet)}.engines .fi{grid-row:span 2;margin:0}.engines b{font-size:14.5px}.engines span:last-child{font-size:12.5px;color:var(--muted)}
.endcta{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.1fr);align-items:center;gap:28px;margin:56px 0 0;padding:32px 34px;border-radius:20px;background:linear-gradient(120deg,color-mix(in srgb,#5fafff 12%,var(--panel)),color-mix(in srgb,#d787ff 14%,var(--panel)));border:1px solid var(--rule);box-shadow:var(--shadow)}.endcta h2{margin:0 0 6px;font-size:28px;letter-spacing:-.02em}.endcta p{margin:0 0 18px}.endcta pre .cp{opacity:1}
.ben{display:grid;grid-template-columns:minmax(0,.9fr) minmax(0,1.1fr);gap:52px;align-items:center;margin:72px 0}.ben.rev .ben-copy{order:2}.ben-copy,.ben-vis{min-width:0}.ben.wide{grid-template-columns:minmax(0,1fr);gap:26px;margin-top:56px}.ben.wide .ben-copy{text-align:center;max-width:760px;margin:0 auto}.ben.wide .ticks{display:flex;flex-wrap:wrap;justify-content:center;gap:4px 22px}
.ben-tag{display:inline-flex;align-items:center;gap:10px;font:600 12px var(--mono);letter-spacing:.08em;text-transform:uppercase;color:var(--violet)}.ben-tag .fi{width:34px;height:34px;border-radius:10px;margin:0}.ben-tag .ic{width:19px;height:19px}
.ben h2{font-size:32px;line-height:1.12;letter-spacing:-.025em;margin:12px 0 10px}.ben p{font-size:16px;margin:0 0 14px}
.ticks{list-style:none;padding:0;margin:0 0 16px}.ticks li{position:relative;padding-left:26px;margin:7px 0;color:var(--soft);font-size:14.5px}.ticks li::before{content:"";position:absolute;left:0;top:4px;width:16px;height:16px;border-radius:50%;background:linear-gradient(135deg,#3d8af0,#7a52f5 60%,#b045d6)}.ticks li::after{content:"";position:absolute;left:5px;top:8px;width:6px;height:3px;border:solid #fff;border-width:0 0 2px 2px;transform:rotate(-45deg)}
.more{font-weight:650}.more span{display:inline-block;transition:transform .15s}.more:hover span{transform:translateX(3px)}
.ill-note{text-align:center;font-size:12px;color:var(--faint)}
.ic.sm{width:15px;height:15px;vertical-align:-3px;flex:none}
.sbx,.sbx2{font-size:13px}.lay{border-radius:14px;padding:12px 14px 14px;border:1px solid var(--rule);min-width:0}.lay .lt{display:flex;align-items:center;gap:6px;flex-wrap:wrap;font:600 12px var(--mono);color:var(--muted);margin-bottom:10px}.lay .lt small{font:500 11px var(--mono);color:var(--faint)}
.lay.host{background:var(--panel);box-shadow:var(--shadow)}.lay.vm{border:1.5px solid var(--violet);background:var(--accent-bg)}.lay.vm>.lt{color:var(--violet)}.lay.dk{background:var(--panel);border-style:dashed}.lay.dk>.lt{color:var(--sapphire)}
.ctrs{display:grid;grid-template-columns:1fr 1fr;gap:8px}.ctrs i{font:12px var(--mono);font-style:normal;padding:8px 10px;border-radius:9px;background:var(--raised);border:1px solid var(--rule);color:var(--soft)}
.net{margin-top:10px;font-size:12.5px;color:var(--soft)}.net b{font:600 11px var(--mono);text-transform:uppercase;letter-spacing:.07em;color:var(--mint);margin-right:6px}
.sock{margin-top:10px;font:12.5px var(--mono);color:var(--mint)}
.sbx2-g{display:grid;grid-template-columns:minmax(0,1fr);gap:10px}.sbx2-side{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}
.hb{display:flex;gap:8px;align-items:flex-start;padding:9px 10px;border-radius:10px;border:1px solid var(--rule);background:var(--raised)}.hb .ic{color:var(--muted);margin-top:2px}.hb div{min-width:0}.hb b{display:block;font:600 12px var(--mono);color:var(--text);overflow-wrap:anywhere}.hb span{display:block;font-size:11.5px;color:var(--muted);line-height:1.35}
.sbx2-links{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;text-align:center}.sbx2-links span{font:11px var(--mono);color:var(--violet);position:relative;padding-bottom:12px}.sbx2-links span::after{content:"↓";position:absolute;left:50%;bottom:-4px;transform:translateX(-50%);color:var(--violet);font-size:13px}
.risks{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px;margin:12px 0}.risks .card{padding:16px}.risks h3{font-size:15px}.risks p{font-size:13.5px}
.checklist{list-style:none;padding:0;display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px}.checklist li{display:flex;gap:10px;align-items:center;padding:12px 14px;background:var(--panel);border:1px solid var(--rule);border-radius:12px;box-shadow:var(--shadow);font-size:14px;color:var(--soft)}.checklist .ic{color:#fff;background:var(--mint);border-radius:50%;padding:3px;width:20px;height:20px;stroke-width:2.6}[data-theme=dark] .checklist .ic{color:#0c0d13}
.pb.full{position:relative;overflow:visible;width:200px}.pb.full i{width:100%;border-radius:9px}.pb.full em{position:absolute;right:-2px;top:-4px;width:2px;height:16px;background:#ffd75f}
.cur{display:inline-block;width:7px;height:14px;background:#cfd3e6;vertical-align:-2px;margin-left:6px;animation:blink 1.1s steps(1) infinite}
@keyframes blink{50%{background:transparent}}@keyframes pulse{0%,100%{box-shadow:0 0 0 3px color-mix(in srgb,var(--mint) 25%,transparent)}50%{box-shadow:0 0 0 7px color-mix(in srgb,var(--mint) 0%,transparent)}}
.kicker .dot{animation:pulse 2s ease-in-out infinite}
.home .ben-vis>*{transition:transform .25s ease}.home .ben:hover .ben-vis>*{transform:translateY(-3px)}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
/* terminal mockups (always dark) */
.term{background:#0e1016;border:1px solid #23263a;border-radius:12px;overflow:hidden;font:12.5px/1.7 var(--mono);color:#d5d9ea;box-shadow:0 28px 60px -28px rgba(40,20,90,.45),0 2px 6px rgba(20,10,40,.08);text-align:left;min-width:0}
.term .tb{display:flex;align-items:center;gap:7px;padding:9px 12px;background:#161824;border-bottom:1px solid #23263a}.term .tb i{width:11px;height:11px;border-radius:50%;background:#ff5f57;flex:none}.term .tb i:nth-child(2){background:#febc2e}.term .tb i:nth-child(3){background:#28c840}.term .tb span{margin-left:10px;color:#a3a8c0;font-size:12px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.tbody{padding:12px 14px;overflow-x:auto}.term .l{white-space:pre;min-height:1.7em}.term .l.sel{background:#1d2033;margin:0 -6px;padding:0 6px;border-radius:4px}
.term kbd{background:#1b1e2c;border-color:#3a3f58;color:#e8eaf4;font-size:11px}
.c-s{color:#5fafff}.c-v{color:#af87ff}.c-o{color:#d787ff}.c-r{color:#ff8787}.c-m{color:#5fffaf}.c-g{color:#ffd75f}.c-f{color:#4a4f6a}.c-u{color:#a3a8c0}.c-t{color:#eef0f8}.b{font-weight:700}
.w10{display:inline-block;width:10ch}.w14{display:inline-block;width:14ch}.w18{display:inline-block;width:18ch}
.tabs{display:flex;gap:4px;flex-wrap:nowrap;margin-bottom:10px;white-space:nowrap}.tabs span{padding:1px 8px;border-radius:5px;color:#a3a8c0}.tabs span.on{background:linear-gradient(90deg,#5fafff,#af87ff);color:#0c0d13;font-weight:700}.tabs .live{margin-left:auto;color:#5fffaf}
.tgrid{display:grid;grid-template-columns:minmax(0,.9fr) minmax(0,1.1fr);gap:10px;margin-bottom:10px}.pane{border:1px solid #2a2e42;border-radius:8px;padding:7px 10px;overflow:hidden}.pane h6{margin:0 0 4px;font:600 10.5px var(--mono);color:#af87ff;text-transform:uppercase;letter-spacing:.08em;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.pb{display:inline-block;width:110px;height:8px;border-radius:9px;background:#262a3d;vertical-align:middle;overflow:hidden}.pb i{display:block;height:100%;background:linear-gradient(90deg,#5fafff,#af87ff 50%,#d787ff)}
.tg{font-size:11px}
.sbar{display:flex;gap:16px;margin-top:10px;padding-top:8px;border-top:1px solid #23263a;color:#a3a8c0;font-size:11.5px;flex-wrap:wrap}
.dlg{border:1px solid #af87ff;border-radius:9px;padding:10px 12px;background:#141625;box-shadow:0 0 0 4px rgba(175,135,255,.12)}.dlg .dh{color:#eef0f8;font-weight:700;margin-bottom:4px}.dlg .keys{display:flex;gap:16px;margin-top:10px;color:#d5d9ea;font-size:12px;flex-wrap:wrap}
/* benchmarks */
.filter{position:sticky;top:60px;z-index:5;display:flex;gap:12px;align-items:center;background:var(--bg);padding:12px 0 8px}.filter .ic{position:absolute;left:13px;width:17px;height:17px;color:var(--faint)}
.filter input{flex:1;min-width:0;background:var(--panel);border:1px solid var(--rule);border-radius:11px;padding:11px 14px 11px 40px;color:var(--text);font:15px var(--sans);outline:none;box-shadow:var(--shadow)}.filter input:focus{border-color:var(--violet);box-shadow:0 0 0 3px var(--accent-bg)}
#count{font:12px var(--mono);color:var(--faint);min-width:70px;text-align:right}
.needf{display:flex;flex-wrap:wrap;align-items:center;gap:6px;margin:4px 0 10px}.needf-l{font:600 11px var(--mono);letter-spacing:.08em;text-transform:uppercase;color:var(--faint);margin-right:4px}
.needf button{cursor:pointer;font-size:12px;padding:3px 10px;background:var(--panel)}.needf button:hover{border-color:currentColor}.needf button[aria-pressed=true]{background:color-mix(in srgb,currentColor 16%,var(--panel));border-color:currentColor;font-weight:650;box-shadow:0 0 0 2px color-mix(in srgb,currentColor 18%,transparent)}.needf button[aria-pressed=true]::after{content:"✓";margin-left:2px}
.pills{display:flex;flex-wrap:wrap;gap:8px;margin:2px 0 6px}.pills a{display:inline-flex;align-items:center;gap:7px;font-size:12.5px;color:var(--soft);background:var(--panel);border:1px solid var(--rule);border-radius:999px;padding:4px 12px}.pills a i{width:8px;height:8px;border-radius:50%;background:var(--pc)}.pills a:hover{border-color:var(--pc);text-decoration:none}.pills a b{color:var(--faint);font:600 12px var(--mono)}
.ptitle{font-size:19px;margin:36px 0 12px;display:flex;align-items:center;gap:10px}.ptitle i{width:10px;height:10px;border-radius:3px;background:var(--pc)}.ptitle small{font:500 12px var(--mono);color:var(--faint)}
.sgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(272px,1fr));grid-auto-rows:1fr;gap:12px}
.sc{position:relative;display:flex;flex-direction:column;gap:8px;min-width:0;background:var(--panel);border:1px solid var(--rule);border-radius:12px;padding:15px 16px 14px;color:inherit;box-shadow:var(--shadow);overflow:hidden;transition:border-color .15s,transform .15s,box-shadow .15s}
.sc::before{content:"";position:absolute;left:0;top:0;right:0;height:3px;background:var(--pc,var(--violet))}
.sc:hover{text-decoration:none;border-color:color-mix(in srgb,var(--pc,var(--violet)) 55%,var(--rule));transform:translateY(-2px)}
.sc-top{display:flex;align-items:center;justify-content:space-between;gap:8px}.sc-n{font-size:14.5px;font-weight:650;color:var(--text);overflow-wrap:anywhere}
.sc-go{color:var(--faint);display:grid;transition:transform .15s,color .15s}.sc-go .ic{width:16px;height:16px}.sc:hover .sc-go{color:var(--pc);transform:translateX(2px)}
.sc-d{font-size:13.5px;line-height:1.5;color:var(--soft);display:-webkit-box;-webkit-line-clamp:3;-webkit-box-orient:vertical;overflow:hidden;min-height:calc(3em * 1.5)}
.sc-f{margin-top:auto;display:flex;flex-direction:column;gap:8px;padding-top:2px}
.sc-s{font-size:12px;line-height:1.45;color:var(--muted);border-top:1px solid var(--rule);padding-top:8px;display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}.sc-s b{font:600 10.5px var(--mono);letter-spacing:.06em;text-transform:uppercase;color:var(--faint);margin-right:6px}
.bdgs{display:flex;flex-wrap:wrap;gap:5px}
.bdg{display:inline-flex;align-items:center;gap:5px;font:500 11.5px/1.5 var(--sans);border:1px solid color-mix(in srgb,currentColor 30%,transparent);background:color-mix(in srgb,currentColor 7%,transparent);border-radius:6px;padding:0 7px;color:var(--muted);white-space:nowrap}
.bdg::before{content:"";width:6px;height:6px;border-radius:50%;background:currentColor;flex:none}
.b-http{color:var(--mint)}.b-linux{color:var(--sapphire)}.b-docker{color:var(--coral)}.b-special{color:var(--gold)}.b-amd64{color:var(--orchid)}.b-gemini{color:var(--violet)}.b-agent,.b-tools{color:var(--soft)}.b-base{color:var(--faint)}
.none-b{text-align:center;color:var(--faint);padding:40px 0}
.sgrid.mini{grid-template-columns:repeat(2,minmax(0,1fr))}
.crumbs{font-size:13px;color:var(--faint);display:flex;gap:8px;margin-bottom:8px;flex-wrap:wrap}
.sph{border-left:4px solid var(--pc);padding-left:18px}.eyebrow-p{font:600 12px var(--mono);letter-spacing:.09em;text-transform:uppercase;color:var(--pc)}
code.big{font-size:32px;color:var(--text);overflow-wrap:anywhere}
.sfacts{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px;margin:18px 0}.sfacts h3{font:600 12px var(--mono);letter-spacing:.08em;text-transform:uppercase;color:var(--faint);margin-bottom:10px}
.needs-l{list-style:none;padding:0;margin:0;display:grid;gap:9px}.needs-l li{display:grid;grid-template-columns:auto 1fr;gap:10px;align-items:baseline;font-size:13.5px;color:var(--muted)}
.note{background:var(--panel);border:1px solid var(--rule);border-radius:14px;box-shadow:var(--shadow);margin:18px 0}.note summary{cursor:pointer;padding:14px 18px;font-weight:650;color:var(--text);display:flex;gap:10px;align-items:baseline;flex-wrap:wrap}.note summary small{font:500 12px var(--mono);color:var(--faint)}.note-b{padding:0 18px 6px;border-top:1px solid var(--rule)}.note-b p{font-size:14.5px;overflow-wrap:anywhere}
.up{font-size:13px;color:var(--faint)}
footer{margin:60px auto 0;max-width:1000px;color:var(--faint);font-size:13px;padding-top:20px;border-top:1px solid var(--rule)}
@media (max-width:1180px){.ben{gap:32px}.ben h2{font-size:27px}.endcta{grid-template-columns:minmax(0,1fr)}.feats{grid-template-columns:repeat(2,1fr)}.engines{grid-template-columns:repeat(2,1fr)}.figs2,.glance,.split2,.split.wide-l{grid-template-columns:minmax(0,1fr)}.hero{grid-template-columns:minmax(0,1fr);gap:10px}.risks{grid-template-columns:repeat(2,minmax(0,1fr))}.split{grid-template-columns:minmax(0,1fr)}.split>.term{margin-top:0}}
@media (max-width:860px){
.menu-btn{display:grid}.brand{width:auto}.ver{display:none}.sbox{flex:1;min-width:0}
.side{transform:translateX(-100%);transition:transform .2s ease;box-shadow:0 0 40px rgba(0,0,0,.2)}.nav-open .side{transform:none}
.nav-open .scrim{display:block;position:fixed;inset:60px 0 0 0;background:rgba(10,8,20,.35);z-index:14}
main{margin-left:0;padding:84px 18px 60px}h1{font-size:29px}.hero h1{font-size:36px}code.big{font-size:24px}
.ben{grid-template-columns:minmax(0,1fr);margin:48px 0}.ben.rev .ben-copy{order:0}.steps3{grid-template-columns:1fr}.feats,.engines,.checklist{grid-template-columns:1fr}.tgrid{grid-template-columns:1fr}.brow{grid-template-columns:minmax(0,130px) 1fr 26px}.sbox kbd{display:none}.sgrid.mini{grid-template-columns:1fr}.sgrid{grid-template-columns:minmax(0,1fr);grid-auto-rows:auto}.sbx2-side,.sbx2-links{grid-template-columns:1fr}.sbx2-links{display:none}.step{grid-template-columns:minmax(0,1fr);gap:10px}.endcta{padding:24px 20px}.pager a{max-width:none}
}
@media (max-width:520px){.brand .tag{display:none}.risks{grid-template-columns:1fr}.ctrs{grid-template-columns:1fr}.needs{grid-template-columns:1fr}.stats{grid-template-columns:1fr 1fr}.stats a:nth-child(3){border-left:0}.stats a:nth-child(n+3){border-top:1px solid var(--rule)}.pager{flex-direction:column}.pager a.nx{margin-left:0}}
</style>
</head>
<body>
<header class="top">
<button class="ibtn menu-btn" id="menu" aria-label="Menu">${icon("menu")}</button>
<a class="brand" href="#/" aria-label="gBench tui docs, home"><span class="wm">g<b>Bench</b></span><span class="tag">tui docs</span></a>
<label class="sbox">${icon("search")}<input id="nav-q" type="search" placeholder="Search docs &amp; suites…" autocomplete="off" aria-label="Search the menu"><kbd>/</kbd></label>
<div class="tr"><span class="ver">gbench tui ${esc(i.version)}${i.gbenchVersion ? ` · gBench ${esc(i.gbenchVersion)}` : ""}</span>
<button class="ibtn" id="theme" aria-label="Toggle light/dark theme" title="Toggle light/dark theme"><span class="i-moon">${icon("moon")}</span><span class="i-sun">${icon("sun")}</span></button></div>
</header>
<nav class="side" id="side" aria-label="Documentation">${side}</nav>
<div class="scrim" id="scrim"></div>
<main id="main">
${pages.join("\n")}
<footer>gbench tui ${esc(i.version)} · gBench by Google DeepMind · Apache-2.0 · <a href="https://github.com/google-deepmind/gbench">gBench on GitHub</a> · <a href="https://github.com/google-deepmind/gbench/tree/main/tui">source</a></footer>
</main>
<script>
(function(){
var d=document,root=d.documentElement,body=d.body,base="gBench tui docs";
function $$(s,el){return [].slice.call((el||d).querySelectorAll(s))}
var pages=$$("[data-route]"),byRoute={};pages.forEach(function(p){byRoute[p.getAttribute("data-route")]=p});
var links=$$("#side a[href^='#/']"),groups=$$("#side details");
function parse(){var h=location.hash.slice(1);try{h=decodeURIComponent(h)}catch(e){}
if(!h)return{path:"/",q:{}};
if(h.charAt(0)!=="/"){var s=h.match(/^suite-(.+)$/);h=s?"/benchmarks/"+s[1]:h==="start"?"/quick-start":h==="top"?"/":"/"+h}
var k=h.indexOf("?"),path=k<0?h:h.slice(0,k),q={};
if(k>=0)h.slice(k+1).split("&").forEach(function(kv){var a=kv.split("=");if(a[0])q[a[0]]=a[1]||""});
if(path.length>1&&path.charAt(path.length-1)==="/")path=path.slice(0,-1);
return{path:path,q:q}}
var cur=null;
function route(){var r=parse(),page=byRoute[r.path]||byRoute["/404"],changed=page!==cur;
pages.forEach(function(p){p.hidden=p!==page});cur=page;
var t=page.getAttribute("data-title");d.title=(t&&r.path!=="/"?t+" · ":"")+base;
var want="#"+r.path+(r.q.pillar&&r.path==="/benchmarks"?"?pillar="+r.q.pillar:"");
var active=null;links.forEach(function(a){var on=a.getAttribute("href")===want;a.classList.toggle("on",on);if(on)active=a});
if(!searching()){groups.forEach(function(g){g.open=!!(active&&g.contains(active))||(r.path.indexOf("/benchmarks/")===0&&!!g.querySelector("a.s.on"))})}
if(active&&active.scrollIntoView&&!searching()){var sb=d.getElementById("side"),ar=active.getBoundingClientRect(),sr=sb.getBoundingClientRect();if(ar.top<sr.top+60||ar.bottom>sr.bottom-20)active.scrollIntoView({block:"center"})}
body.classList.remove("nav-open");
if(r.q.pillar&&r.path==="/benchmarks"){var el=d.getElementById("pillar-"+r.q.pillar);if(el){setTimeout(function(){el.scrollIntoView()},0);return}}
if(changed||r.path==="/benchmarks")window.scrollTo(0,0)}
window.addEventListener("hashchange",route);
// theme
d.getElementById("theme").addEventListener("click",function(){var n=root.getAttribute("data-theme")==="dark"?"light":"dark";root.setAttribute("data-theme",n);try{localStorage.setItem("gbench-docs-theme",n)}catch(e){}});
// drawer
d.getElementById("menu").addEventListener("click",function(){body.classList.toggle("nav-open")});
d.getElementById("scrim").addEventListener("click",function(){body.classList.remove("nav-open")});
// menu search
var nq=d.getElementById("nav-q"),items=$$("#side [data-s]"),none=d.getElementById("nav-none");
function searching(){return !!nq.value.trim()}
function nf(){var t=nq.value.toLowerCase().trim(),ws=t?t.split(/\\s+/):[],n=0;
items.forEach(function(a){var ok=ws.every(function(w){return a.getAttribute("data-s").indexOf(w)>=0});a.classList.toggle("hidden",!ok&&!a.classList.contains("pl"));if(ok)n++});
groups.forEach(function(g){var pl=g.querySelector("a.pl"),hit=!!g.querySelector("a.s:not(.hidden)"),own=ws.every(function(w){return pl.getAttribute("data-s").indexOf(w)>=0});
g.classList.toggle("hidden",!!t&&!hit&&!own);if(t)g.open=hit});
root.classList.toggle("searching",!!t);none.hidden=!t||n>0;
if(!t)route()}
nq.addEventListener("input",function(){nf();if(window.innerWidth<=860&&nq.value)body.classList.add("nav-open")});
nq.addEventListener("keydown",function(e){if(e.key==="Enter"){var a=$$("#side a[href^='#/']").filter(function(x){return !x.classList.contains("hidden")&&!(x.closest("details")&&x.closest("details").classList.contains("hidden"))&&(searching()?x.classList.contains("s")||!x.classList.contains("pl"):true)})[0];if(a){location.hash=a.getAttribute("href");nq.value="";nf();nq.blur()}}else if(e.key==="Escape"){nq.value="";nf();nq.blur()}});
d.addEventListener("keydown",function(e){if(e.key==="/"&&!/INPUT|TEXTAREA/.test((e.target.tagName||""))){e.preventDefault();nq.focus()}});
// benchmarks filter: words in the box, plus one need
var q=d.getElementById("q"),count=d.getElementById("count"),noneB=d.getElementById("none-b"),cards=$$("#main [data-route='/benchmarks'] .sc"),needBtns=$$(".needf button"),need="";
function f(){var t=(q.value||"").toLowerCase().trim(),ws=t?t.split(/\\s+/):[],n=0;cards.forEach(function(c){var s=c.getAttribute("data-search"),ok=ws.every(function(w){return s.indexOf(w)>=0})&&(!need||(" "+c.getAttribute("data-needs")+" ").indexOf(" "+need+" ")>=0);c.classList.toggle("hidden",!ok);if(ok)n++});
$$("#main .pillar").forEach(function(s){s.classList.toggle("hidden",!s.querySelector(".sc:not(.hidden)"))});count.textContent=n+" / "+cards.length;if(noneB)noneB.hidden=n>0}
needBtns.forEach(function(b){b.addEventListener("click",function(){var k=b.getAttribute("data-need");need=need===k?"":k;needBtns.forEach(function(x){x.setAttribute("aria-pressed",String(x.getAttribute("data-need")===need))});f()})});
if(q){q.addEventListener("input",f);f()}
// copy buttons
$$("pre").forEach(function(p){var b=d.createElement("button");b.className="cp";b.type="button";b.textContent="copy";b.addEventListener("click",function(){var c=p.querySelector("code");if(navigator.clipboard)navigator.clipboard.writeText(c?c.innerText:p.innerText).then(function(){b.textContent="copied";setTimeout(function(){b.textContent="copy"},1200)})});p.appendChild(b)});
route();
})();
</script>
</body>
</html>
`
}
