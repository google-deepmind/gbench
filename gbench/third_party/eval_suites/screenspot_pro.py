# -*- coding: utf-8 -*-
# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Evaluation Suite: screenspot_pro
# Description: ScreenSpot-Pro (1,581 high-resolution professional GUI grounding targets)

"""ScreenSpot-Pro with the gbench text pointing prompt (registered as `screenspot_pro`).

Loads the official `likaixin/ScreenSpot-Pro` dataset (MIT, 26 `annotations/*.json` files,
1,581 targets across 6 application groups: `Dev`, `CAD`, `Creative`, `Scientific`, `Office`,
`OS` x 2 `ui_type`: `text`, `icon`) at a pinned HuggingFace commit.

Unlike ScreenSpot-v2 (which stores `[x, y, w, h]`), ScreenSpot-Pro annotations store pixel
bounding boxes directly as `[x1, y1, x2, y2]` alongside `img_size: [W, H]` (verified against
upstream `eval_screenspot_pro.py`). Normalizing to `[x1/W, y1/H, x2/W, y2/H]` allows reusing
`screenspot_pointing.py`'s exact pointing prompt and point-in-bbox click accuracy scorer.

As with `screenspot_pointing`, `screenspot_pro` uses gbench's model-agnostic `Point: (x, y)`
prompt in `[0, 1000]`, so results are marked `leaderboard_comparable=False`.

Sampling: follows gbench's rule (1.0 with `--thinking`, 0.0 without; override globally with
`--temperature` or per suite with `GBENCH_SCREENSPOT_PRO_TEMPERATURE`); `OFFICIAL_SAMPLING`
sends no fixed upstream temperature or `max_tokens`.
"""

import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

from .base import OfficialSampling, is_scored, run_eval_suite
from .limit_plan import base_attempts, eval_limit_plan
from .metrics import record_budget_cutoffs
from .sampling import parse_shard, shard_select, stratified_indices
from .screenspot_pointing import _eval_screenspot_pointing, image_data_url
from .swebench_common import infra_required

logger = logging.getLogger(__name__)

EVAL_NAME = "screenspot_pro"
DOCS_URL = f"docs/evals/{EVAL_NAME}.md"

#: Official ScreenSpot-Pro release on HuggingFace Hub (MIT), pinned.
DATASET = "likaixin/ScreenSpot-Pro"
DATASET_REVISION = "210e78d3844251110bff86c95835ebd37a6930fa"
N_TARGETS = 1581

#: All 26 ScreenSpot-Pro annotation files in deterministic order.
ANNOTATION_FILES: Tuple[str, ...] = (
    "annotations/android_studio_macos.json",
    "annotations/autocad_windows.json",
    "annotations/blender_windows.json",
    "annotations/davinci_macos.json",
    "annotations/eviews_windows.json",
    "annotations/excel_macos.json",
    "annotations/fruitloops_windows.json",
    "annotations/illustrator_windows.json",
    "annotations/inventor_windows.json",
    "annotations/linux_common_linux.json",
    "annotations/macos_common_macos.json",
    "annotations/matlab_macos.json",
    "annotations/origin_windows.json",
    "annotations/photoshop_windows.json",
    "annotations/powerpoint_windows.json",
    "annotations/premiere_windows.json",
    "annotations/pycharm_macos.json",
    "annotations/quartus_windows.json",
    "annotations/solidworks_windows.json",
    "annotations/stata_windows.json",
    "annotations/unreal_engine_windows.json",
    "annotations/vivado_windows.json",
    "annotations/vmware_macos.json",
    "annotations/vscode_macos.json",
    "annotations/windows_common_windows.json",
    "annotations/word_macos.json",
)

GROUPS: Tuple[str, ...] = ("Dev", "CAD", "Creative", "Scientific", "Office", "OS")
UI_TYPES: Tuple[str, ...] = ("text", "icon")
CELLS: Tuple[str, ...] = tuple(f"{g}/{u}" for g in GROUPS for u in UI_TYPES)

OFFICIAL_SAMPLING = OfficialSampling(
    reference="likaixin/ScreenSpot-Pro eval_screenspot_pro.py (model-specific grounding config; "
              "no temperature or max_tokens mandated)",
    send_temperature=False,
    send_max_tokens=False,
)


def _fetch_file(filename: str) -> str:
    """Download one pinned file from `likaixin/ScreenSpot-Pro` via `hf_hub_download`."""
    from huggingface_hub import hf_hub_download
    try:
        return hf_hub_download(
            DATASET, filename, repo_type="dataset", revision=DATASET_REVISION)
    except Exception as e:  # noqa: BLE001
        raise infra_required(
            EVAL_NAME,
            f"{DATASET}@{DATASET_REVISION[:8]} {filename} could not be downloaded "
            f"({type(e).__name__}: {e})",
            DOCS_URL,
        ) from e


def normalized_xyxy_box(bbox: List[float], width: int, height: int) -> List[float]:
    """ScreenSpot-Pro pixel `[x1, y1, x2, y2]` -> normalized `[x1/W, y1/H, x2/W, y2/H]`."""
    x1, y1, x2, y2 = (float(v) for v in bbox[:4])
    return [x1 / width, y1 / height, x2 / width, y2 / height]


def screenspot_pro_targets(
    limit: Optional[int] = None,
    seed: str = EVAL_NAME,
) -> List[Dict[str, Any]]:
    """Load ScreenSpot-Pro targets (limit: stratified by `group/ui_type`), fetching images on demand."""
    items: List[Dict[str, Any]] = []
    for ann_file in ANNOTATION_FILES:
        path = _fetch_file(ann_file)
        with open(path, encoding="utf-8") as fh:
            rows = json.load(fh)
        if not isinstance(rows, list):
            raise RuntimeError(f"{EVAL_NAME}: {ann_file} is not a JSON list")
        items.extend(rows)

    if not items:
        raise RuntimeError(f"{EVAL_NAME}: loaded 0 targets from {DATASET}@{DATASET_REVISION[:8]}")

    keep = stratified_indices(
        [f"{r.get('group', 'Unknown')}/{r.get('ui_type', 'text')}" for r in items],
        limit,
        seed=seed,
    )
    logger.info("Loading %d of %d ScreenSpot-Pro targets from %s@%s.",
                len(keep), len(items), DATASET, DATASET_REVISION[:8])

    targets: List[Dict[str, Any]] = []
    images: Dict[str, Tuple[str, int, int]] = {}
    for i in keep:
        item = items[i]
        instruction = item.get("instruction", "")
        img_rel = item.get("img_filename")
        bbox = item.get("bbox")
        if not img_rel or not bbox or len(bbox) < 4:
            raise RuntimeError(
                f"{EVAL_NAME}: target missing img_filename or bbox (id={item.get('id')!r})"
            )
        if img_rel not in images:
            img_path = _fetch_file(f"images/{img_rel}")
            with open(img_path, "rb") as fh:
                images[img_rel] = image_data_url(fh.read())
        data_url, actual_w, actual_h = images[img_rel]
        img_size = item.get("img_size")
        if isinstance(img_size, list) and len(img_size) >= 2 and img_size[0] and img_size[1]:
            w, h = int(img_size[0]), int(img_size[1])
        else:
            w, h = actual_w, actual_h
        group = str(item.get("group") or "Unknown")
        ui_type = str(item.get("ui_type") or "text")
        targets.append({
            "id": item.get("id"),
            "group": group,
            "ui_type": ui_type,
            "application": item.get("application"),
            "platform": item.get("platform"),
            "instruction": instruction,
            "img_filename": img_rel,
            "image_url": data_url,
            "box": normalized_xyxy_box(bbox, w, h),
        })
    return targets


def _load_screenspot_pro_samples(
    enable_thinking: bool = False,
    limit: Optional[int] = None,
) -> List[Tuple[List[Dict[str, Any]], Any, Dict[str, Any]]]:
    """ScreenSpot-Pro targets formatted with the gbench pointing prompt."""
    samples: List[Tuple[List[Dict[str, Any]], Any, Dict[str, Any]]] = []
    for target in screenspot_pro_targets(limit, seed=EVAL_NAME):
        instruction, box = target["instruction"], target["box"]
        gold_point = {
            "x": (box[0] + box[2]) / 2.0 * 1000.0,
            "y": (box[1] + box[3]) / 2.0 * 1000.0,
            "bbox": box,
            "bbox_normalized": True,
        }
        if enable_thinking:
            prompt = (
                f"Target Element: {instruction}\n"
                "Locate the precise semantic keypoint/center coordinate for the target element "
                "in the image. Analyze the visual boundaries step by step, then output the final "
                "point in the format: Point: (x, y) where x and y are in [0, 1000]."
            )
        else:
            prompt = (
                f"Target Element: {instruction}\n"
                "Output the normalized keypoint coordinate [x, y] within [0, 1000] corresponding "
                "to the center of the target element. Format: Point: (x, y)"
            )
        messages = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": target["image_url"]}},
                {"type": "text", "text": prompt},
            ],
        }]
        samples.append((
            messages,
            gold_point,
            {
                "category": f"{target['group']}/{target['ui_type']}",
                "group": target["group"],
                "ui_type": target["ui_type"],
                "application": target["application"],
                "platform": target["platform"],
                "img_filename": target["img_filename"],
            },
        ))
    return samples


def cell_accuracies(traces: List[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    """Accuracy x100 per `group/ui_type` cell (None for an empty cell), over scored targets."""
    out: Dict[str, Optional[float]] = {}
    for cell in CELLS:
        hits = [bool(t.get("is_correct")) for t in traces
                if t.get("category") == cell and is_scored(t)]
        out[cell] = round(100.0 * sum(hits) / len(hits), 2) if hits else None
    return out


def run_screenspot_pro(
    model_name: str,
    base_url: str,
    concurrency: int,
    enable_thinking: bool = False,
    **kwargs,
) -> Dict[str, Any]:
    """Run ScreenSpot-Pro with the gbench pointing prompt."""
    samples = _load_screenspot_pro_samples(
        enable_thinking=enable_thinking,
        limit=kwargs.get("limit"),
    )
    on_shard = shard_select(samples, parse_shard(os.environ.get("GBENCH_SHARD")))
    eval_plan = eval_limit_plan(
        EVAL_NAME, kwargs.get("limit"), len(on_shard), attempts=base_attempts())
    result = run_eval_suite(
        eval_name=EVAL_NAME,
        model_name=model_name,
        base_url=base_url,
        concurrency=concurrency,
        samples=samples,
        eval_fn=_eval_screenspot_pointing,
        thinking=enable_thinking,
        extra_payload=kwargs.get("extra_payload"),
        limit=None,
        max_output_tokens=kwargs.get("max_output_tokens"),
        official_sampling=OFFICIAL_SAMPLING,
    )
    result["eval_limit_plan"] = eval_plan
    traces = result.get("sample_traces") or []
    result["metric"] = (
        "ScreenSpot-Pro click accuracy over all targets (predicted point inside normalized "
        "[x1, y1, x2, y2] target box) under a gbench 'Point: (x, y)' prompt; per group/ui_type "
        "cell in screenspot_pro_cells"
    )
    result["screenspot_pro_cells"] = cell_accuracies(traces)
    result["dataset"] = f"{DATASET}@{DATASET_REVISION} ({len(ANNOTATION_FILES)} apps, {N_TARGETS:,})"
    reasons = [
        "gbench pointing prompt: ScreenSpot-Pro defines no model-agnostic prompt (published "
        "models use model-specific grounding formats)"
    ]
    if kwargs.get("limit"):
        reasons.append(f"--eval-limit {kwargs['limit']} subset of the {N_TARGETS:,} targets")
    if os.environ.get("GBENCH_SHARD"):
        reasons.append(f"GBENCH_SHARD {os.environ['GBENCH_SHARD']} shard")
    if (result.get("official_sampling") or {}).get("temperature_matches_official") is False:
        reasons.append(f"temperature {result.get('temperature')} (upstream uses each model's own "
                       "generation config)")
    from .vqa_common import lost_requests_reason
    lost = lost_requests_reason(traces)
    if lost:
        reasons.append(lost)
    cut = record_budget_cutoffs(result)
    if cut:
        reasons.append(cut)
    result["leaderboard_comparable"] = False
    result["leaderboard_comparable_reason"] = "; ".join(reasons)
    return result
