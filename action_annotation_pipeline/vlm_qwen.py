"""Local Qwen3-VL discovery and labeling for actor-centric fight windows."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from common import (
    PipelineError,
    canonical_fighter_for_track,
    load_fighter_map,
    load_manifest,
    read_json,
    read_jsonl,
    write_json,
    write_jsonl,
)
from schema import DEFAULT_LIMB, DEFAULT_SURFACE, effector_id, technique_family


SYSTEM_PROMPT = """You are a conservative combat-sports video annotator.
Describe only actions supported by the supplied frames. Do not copy a common action pattern, assume that a
motion proposal is correct, or force an event when the actor is only moving, holding guard, or being attacked.
Return machine-readable JSON only and follow the user's taxonomy exactly."""

VERIFICATION_PROMPT = """Independently audit the untrusted provisional annotation below against the same ordered
video frames. Return a complete replacement JSON object using the original schema and taxonomy.
The acting fighter is fighter {actor_id}: the GREEN full-scene box and the bottom-left ACTOR crop. Delete every
event initiated by the orange-boxed/bottom-right opponent. Do not convert an opponent attack into an actor attack.
In clinch, a folded rising leg contacting with the knee is a knee, not a roundhouse. A roundhouse requires a visible
lateral leg swing/hip turn; a teep requires a straight pushing extension. Downgrade contact to uncertain/attempted
unless the impact point is visible. Prefer events=[] over an invented action. Use only relative offsets in the
{duration:.3f}-second window and at most four events. Do not explain outside JSON.
UNTRUSTED PROVISIONAL JSON:
{provisional}"""

ACTOR_GATE_PROMPT = """Inspect the ordered actor-only video crop as a strict binary gate.
Every frame is an enlarged crop of candidate fighter {actor_id}; ignore any partial opponent pixels that enter the crop.
Decide whether this actor visibly INITIATES at least one committed attack, defense, clinch change, or balance
event in this {duration:.3f}-second window. Being hit, receiving a kick, holding guard, circling, or merely reacting
does not count. A block/parry/check counts only if this actor visibly performs it. If the crop shows only receiving
or reacting to an opponent action, set actor_action_visible=false and opponent_only=true. Use observable evidence only."""


PROMPT = """Propose Muay Thai temporal annotations for human review.
The ordered composite frames cover {window_start:.3f} to {window_end:.3f} seconds at {fps:.1f} FPS.
{frame_layout}
Find ZERO OR MORE committed actions by fighter {actor_id}. Include combinations as separate events.
Return at most four events, ordered by time. Label ONLY actions initiated by fighter {actor_id}; an opponent's
block, counter, or movement is context for target/outcome and must not be emitted as this actor's event.
Include discrete attacks, defenses, clinch changes, and balance events represented by the allowed taxonomy;
do not label ordinary guard holding, circling, feints, or stance adjustment as a committed action.
Use the fighter's anatomical left/right, never screen-left/screen-right. Use unknown when hidden.
Allowed techniques: {techniques}.
Use these exact categorical values:
- anatomical_side: {anatomical_sides}
- effector_limb: {effector_limbs}
- stance_at_start: {stance_classes}
- stance_role: {stance_roles}
- target_zone: {target_zones}
- outcome: {outcomes}
- contact_surface: {contact_surfaces}
- visibility: {visibility_levels}

Return exactly one JSON object with these top-level keys: contains_action (boolean), window_summary (string),
events (array), no_action_confidence (number 0..1), and no_action_reason (string). Do not use Markdown.
Every event object must contain start_offset_sec, peak_offset_sec, end_offset_sec, technique,
technique_candidates (one to three objects containing technique and confidence), anatomical_side,
effector_limb, stance_at_start, stance_role, target_zone, outcome, contact_surface, visibility, confidence,
uncertainty_flags (array), classification_reason, boundary_reason, and visual_evidence (array).
Offsets are relative to the start of this window, in seconds. Boundaries must be ordered and inside the window.
Never copy the absolute timestamps printed on the frames into offset fields.
If no committed action occurs, return contains_action=false, events=[], a confidence from 0 to 1,
and a concise no_action_reason describing the observable normal movement. Never omit the window assessment.
Reasons must cite short observable visual evidence, not hidden reasoning or speculation.
Do not reuse fixed offsets or a generic jab/kick pattern. Infer each label and boundary from these frames.
If the subtype is genuinely unclear but the action family is visible, choose the matching other_punch,
other_kick, other_knee, other_elbow, or other_defense class. Do not invent contact or anatomical side.
Use clean_contact or partial_contact only when the impact point is directly visible; otherwise use attempted,
blocked, missed, or uncertain. Delete any proposed event that is actually performed by the opponent.
Predictions are proposals, not verified truth."""

TECHNIQUE_ALIASES = {
    "roundhouse": "roundhouse_kick",
    "round_kick": "roundhouse_kick",
    "low_kick": "roundhouse_kick",
    "body_kick": "roundhouse_kick",
    "head_kick": "roundhouse_kick",
    "front_kick": "teep",
    "push_kick": "teep",
    "straight_punch": "cross",
    "rear_straight": "cross",
    "spinning_back_fist": "spinning_backfist",
    "punch": "other_punch",
    "kick": "other_kick",
    "knee": "other_knee",
    "elbow": "other_elbow",
    "defense": "other_defense",
}


CATEGORICAL_DEFAULTS = {
    "anatomical_side": "unknown",
    "stance_at_start": "unknown",
    "stance_role": "unknown",
    "target_zone": "unknown",
    "outcome": "uncertain",
    "visibility": "unknown",
}

CATEGORICAL_ALIASES = {
    "anatomical_side": {
        "l": "left", "left_side": "left", "left_hand": "left", "left_leg": "left",
        "r": "right", "right_side": "right", "right_hand": "right", "right_leg": "right",
        "both": "bilateral", "both_sides": "bilateral", "none": "not_applicable",
    },
    "effector_limb": {
        "arm": "hand", "fist": "hand", "punching_hand": "hand",
        "arms": "both_arms", "both_arms/hands": "both_arms", "both_hands": "both_arms",
        "shin": "leg", "body": "whole_body", "none": "not_applicable",
    },
    "stance_at_start": {
        "neutral": "square", "squared": "square", "switching": "transitioning",
        "unclear": "unknown", "none": "unknown",
    },
    "stance_role": {
        "front": "lead", "front_side": "lead", "back": "rear", "back_side": "rear",
        "both": "bilateral", "none": "not_applicable",
    },
    "target_zone": {
        "face": "head", "chin": "head", "neck": "head",
        "torso": "body", "chest": "body", "abdomen": "body", "midsection": "body", "ribs": "body",
        "leg": "general_leg", "thigh": "general_leg", "calf": "general_leg",
        "front_leg": "lead_leg", "back_leg": "rear_leg", "none": "not_applicable",
    },
    "outcome": {
        "attempt": "attempted", "thrown": "attempted",
        "landed": "clean_contact", "hit": "clean_contact", "contact": "clean_contact",
        "glancing": "partial_contact", "deflected": "blocked", "guarded": "blocked",
        "captured": "caught", "evaded": "dodged", "avoided": "dodged",
        "whiffed": "missed", "unclear": "uncertain", "unknown": "uncertain",
        "none": "not_applicable",
    },
    "contact_surface": {
        "hand": "fist", "knuckle": "fist", "knuckles": "fist", "arm": "forearm",
        "leg": "shin", "none": "not_applicable",
    },
    "visibility": {
        "clear": "visible", "fully_visible": "visible", "partial": "partially_occluded",
        "occluded": "partially_occluded", "mostly_occluded": "heavily_occluded",
        "hidden": "heavily_occluded", "unclear": "unknown",
    },
}


def _label_token(value: Any) -> str:
    token = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    while "__" in token:
        token = token.replace("__", "_")
    return token


def repair_vlm_payload(payload: dict[str, Any], schema: dict[str, Any] | None) -> list[str]:
    """Canonicalize safe Qwen aliases/defaults while preserving the raw response for audit."""
    repairs: list[str] = []
    events = payload.get("events")
    if isinstance(events, dict):
        payload["events"] = [events]
        events = payload["events"]
        repairs.append("events:object_to_array")
    if not isinstance(events, list) or not schema:
        return repairs

    categorical = {
        "anatomical_side": "anatomical_sides",
        "effector_limb": "effector_limbs",
        "stance_at_start": "stance_classes",
        "stance_role": "stance_roles",
        "target_zone": "target_zones",
        "outcome": "outcomes",
        "contact_surface": "contact_surfaces",
        "visibility": "visibility_levels",
    }
    for index, event in enumerate(events):
        if not isinstance(event, dict):
            continue
        technique = _normalize_technique(event.get("technique"))
        family = technique_family(schema, technique) or ""
        defaults = {
            **CATEGORICAL_DEFAULTS,
            "effector_limb": DEFAULT_LIMB.get(family, "unknown"),
            "contact_surface": DEFAULT_SURFACE.get(family, "unknown"),
        }
        for field, schema_field in categorical.items():
            allowed = set(schema.get(schema_field, []))
            original = event.get(field)
            token = _label_token(original)
            normalized = CATEGORICAL_ALIASES.get(field, {}).get(token, token)
            if normalized not in allowed:
                normalized = str(defaults.get(field, "unknown"))
            if normalized != original:
                event[field] = normalized
                repairs.append(f"events[{index}].{field}:{original!r}->{normalized!r}")

        candidates = event.get("technique_candidates")
        if not isinstance(candidates, list) or not candidates:
            confidence = max(0.0, min(1.0, float(event.get("confidence", 0.0))))
            event["technique_candidates"] = [{"technique": technique, "confidence": confidence}]
            repairs.append(f"events[{index}].technique_candidates:defaulted")
        else:
            for candidate_index, candidate in enumerate(candidates):
                if not isinstance(candidate, dict):
                    continue
                original = candidate.get("technique")
                normalized = _normalize_technique(original)
                if normalized != original:
                    candidate["technique"] = normalized
                    repairs.append(
                        f"events[{index}].technique_candidates[{candidate_index}]:{original!r}->{normalized!r}"
                    )
    return repairs


def repair_event_boundaries(payload: dict[str, Any], task: dict[str, Any]) -> list[str]:
    """Convert unmistakable absolute video times to required window-relative offsets."""
    repairs: list[str] = []
    events = payload.get("events")
    if not isinstance(events, list):
        return repairs
    window_start = float(task["start_sec"])
    window_end = float(task["end_sec"])
    duration = window_end - window_start
    fields = ("start_offset_sec", "peak_offset_sec", "end_offset_sec")
    for index, event in enumerate(events):
        if not isinstance(event, dict):
            continue
        try:
            values = [_finite_number(event.get(field), f"events[{index}].{field}") for field in fields]
        except ValueError:
            continue
        already_relative = all(-1e-6 <= value <= duration + 1e-6 for value in values)
        unmistakably_absolute = all(window_start - 1e-3 <= value <= window_end + 1e-3 for value in values)
        if already_relative or not unmistakably_absolute:
            continue
        for field, value in zip(fields, values):
            event[field] = max(0.0, min(duration, value - window_start))
        repairs.append(f"events[{index}].boundaries:absolute_to_relative")
    # Structured generation can still collapse a proposed event to a single
    # timestamp.  Such an interval cannot produce a trainable clip.  Do not
    # discard the other valid actions in the same combination window merely
    # because one generated sub-event is degenerate.
    retained: list[dict[str, Any]] = []
    for index, event in enumerate(events):
        if not isinstance(event, dict):
            retained.append(event)
            continue
        try:
            start = _finite_number(event.get("start_offset_sec"), f"events[{index}].start_offset_sec")
            end = _finite_number(event.get("end_offset_sec"), f"events[{index}].end_offset_sec")
        except ValueError:
            retained.append(event)
            continue
        if end - start < 0.03:
            repairs.append(f"events[{index}].dropped:duration_below_0.03")
            continue
        retained.append(event)
    if len(retained) != len(events):
        payload["events"] = retained
        payload["contains_action"] = bool(retained)
        if not retained:
            payload["no_action_confidence"] = max(0.0, min(1.0, float(payload.get("no_action_confidence", 0.5))))
            payload["no_action_reason"] = str(payload.get("no_action_reason", "")).strip() or (
                "No trainable-duration committed action remained after boundary validation."
            )
    return repairs


def _json_object(text: str) -> dict[str, Any]:
    decoder = json.JSONDecoder()
    errors: list[str] = []
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            value, _ = decoder.raw_decode(text[index:])
        except json.JSONDecodeError as exc:
            errors.append(str(exc))
            continue
        if not isinstance(value, dict):
            continue
        if not isinstance(value.get("events", []), list):
            raise ValueError("model output events must be an array")
        return value
    detail = f" ({errors[-1]})" if errors else ""
    raise ValueError(f"model output contained no valid JSON object{detail}")


def _finite_number(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number") from exc
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite")
    return number


def _content_fingerprint(paths: list[Path], parameters: dict[str, Any]) -> str:
    """Fingerprint one Qwen run without hashing multi-gigabyte model shards."""
    digest = hashlib.sha256(json.dumps(parameters, sort_keys=True, default=str).encode("utf-8"))
    for path in paths:
        path = path.resolve()
        digest.update(str(path).encode("utf-8"))
        if not path.is_file():
            digest.update(b"missing")
            continue
        stat = path.stat()
        digest.update(str(stat.st_size).encode("ascii"))
        # Video bytes and proposal JSONL are already content-hashed by the
        # outer stage. Hash small contracts/configs here and use stable file
        # metadata for large media so per-window resume stays inexpensive.
        if stat.st_size <= 64 * 1024 * 1024:
            with path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
        else:
            digest.update(str(stat.st_mtime_ns).encode("ascii"))
    return digest.hexdigest()


def _task_fingerprint(run_fingerprint: str, task: dict[str, Any]) -> str:
    task_contract = {key: value for key, value in task.items() if key != "source"}
    return hashlib.sha256(
        (run_fingerprint + json.dumps(task_contract, sort_keys=True, default=str)).encode("utf-8")
    ).hexdigest()


def validate_vlm_payload(
    payload: dict[str, Any],
    window_duration: float,
    allowed_techniques: set[str],
    schema: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate the semantic VLM contract, not merely JSON syntax."""
    repair_vlm_payload(payload, schema)
    events = payload.get("events")
    if not isinstance(events, list):
        raise ValueError("events must be an array")
    contains_action = payload.get("contains_action")
    if not isinstance(contains_action, bool):
        raise ValueError("contains_action must be true or false")
    if contains_action != bool(events):
        raise ValueError("contains_action must be true exactly when events is non-empty")
    if not str(payload.get("window_summary", "")).strip():
        raise ValueError("window_summary must be a non-empty observable summary")
    no_action_confidence = _finite_number(payload.get("no_action_confidence", 0.0), "no_action_confidence")
    if not 0.0 <= no_action_confidence <= 1.0:
        raise ValueError("no_action_confidence must be between 0 and 1")
    if not events and not str(payload.get("no_action_reason", "")).strip():
        raise ValueError("no_action_reason is required when events is empty")
    for index, event in enumerate(events):
        if not isinstance(event, dict):
            raise ValueError(f"events[{index}] must be an object")
        start = _finite_number(event.get("start_offset_sec"), f"events[{index}].start_offset_sec")
        peak = _finite_number(event.get("peak_offset_sec"), f"events[{index}].peak_offset_sec")
        end = _finite_number(event.get("end_offset_sec"), f"events[{index}].end_offset_sec")
        if not (0.0 <= start <= peak <= end <= window_duration + 1e-6):
            raise ValueError(f"events[{index}] boundaries must satisfy 0 <= start <= peak <= end <= window duration")
        if end - start < 0.03:
            raise ValueError(f"events[{index}] is shorter than 0.03 seconds")
        confidence = _finite_number(event.get("confidence"), f"events[{index}].confidence")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(f"events[{index}].confidence must be between 0 and 1")
        technique = _normalize_technique(event.get("technique"))
        if technique not in allowed_techniques:
            raise ValueError(f"events[{index}].technique is not in the allowed taxonomy: {technique}")
        candidates = event.get("technique_candidates")
        if not isinstance(candidates, list) or not candidates:
            raise ValueError(f"events[{index}].technique_candidates must be a non-empty array")
        for candidate_index, candidate in enumerate(candidates[:3]):
            if not isinstance(candidate, dict):
                raise ValueError(f"events[{index}].technique_candidates[{candidate_index}] must be an object")
            candidate_label = _normalize_technique(candidate.get("technique"))
            if candidate_label not in allowed_techniques:
                raise ValueError(f"events[{index}] has an invalid technique candidate: {candidate_label}")
            candidate_confidence = _finite_number(
                candidate.get("confidence"), f"events[{index}].technique_candidates[{candidate_index}].confidence"
            )
            if not 0.0 <= candidate_confidence <= 1.0:
                raise ValueError(f"events[{index}] technique candidate confidence must be between 0 and 1")
        if schema:
            categorical = {
                "anatomical_side": "anatomical_sides",
                "effector_limb": "effector_limbs",
                "stance_at_start": "stance_classes",
                "stance_role": "stance_roles",
                "target_zone": "target_zones",
                "outcome": "outcomes",
                "contact_surface": "contact_surfaces",
                "visibility": "visibility_levels",
            }
            for field, schema_field in categorical.items():
                if event.get(field) not in schema.get(schema_field, []):
                    raise ValueError(f"events[{index}].{field} is missing or outside the schema")
        if not isinstance(event.get("uncertainty_flags"), list):
            raise ValueError(f"events[{index}].uncertainty_flags must be an array")
        if not str(event.get("classification_reason", "")).strip():
            raise ValueError(f"events[{index}].classification_reason is required")
        if not str(event.get("boundary_reason", "")).strip():
            raise ValueError(f"events[{index}].boundary_reason is required")
        evidence = event.get("visual_evidence")
        if not isinstance(evidence, list) or not any(str(item).strip() for item in evidence):
            raise ValueError(f"events[{index}].visual_evidence must contain at least one observation")
    return payload


def _letterbox(frame: np.ndarray, width: int, height: int) -> np.ndarray:
    if frame.size == 0:
        return np.zeros((height, width, 3), dtype=np.uint8)
    scale = min(width / frame.shape[1], height / frame.shape[0])
    resized = cv2.resize(frame, (max(1, round(frame.shape[1] * scale)), max(1, round(frame.shape[0] * scale))))
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    top = (height - resized.shape[0]) // 2
    left = (width - resized.shape[1]) // 2
    canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
    return canvas


def _crop(frame: np.ndarray, box: list[float] | None, context: float = 0.35) -> np.ndarray:
    if box is None:
        return np.zeros((max(1, frame.shape[0] // 2), max(1, frame.shape[1] // 2), 3), dtype=np.uint8)
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = [float(value) for value in box]
    dx, dy = (x2 - x1) * context, (y2 - y1) * context
    left, top = max(0, int(x1 - dx)), max(0, int(y1 - dy))
    right, bottom = min(width, int(x2 + dx)), min(height, int(y2 + dy))
    crop = frame[top:bottom, left:right]
    return crop if crop.size else frame


def _boxes_for_time(
    tracks_by_frame: dict[int, list[dict[str, Any]]],
    fighter_map: dict[str, Any],
    timestamp: float,
    video_fps: float,
) -> dict[int, list[float]]:
    frame_index = int(round(timestamp * video_fps))
    result: dict[int, list[float]] = {}
    # Fill each canonical fighter independently. Previously, finding only the
    # opponent on the exact frame stopped the search and left the actor crop
    # black even when that actor had a nearby detection.
    for radius in range(0, 7):
        candidate_frames = [frame_index] if radius == 0 else [frame_index - radius, frame_index + radius]
        for candidate_frame in candidate_frames:
            candidate_time = max(0.0, candidate_frame / video_fps)
            for detection in tracks_by_frame.get(candidate_frame, []):
                fighter_value = detection.get("fighter_id")
                fighter = int(fighter_value) if fighter_value is not None else canonical_fighter_for_track(
                    fighter_map, int(detection["track_id"]), candidate_time
                )
                if fighter is not None and int(fighter) not in result:
                    result[int(fighter)] = list(detection["bbox_xyxy"])
        if 0 in result and 1 in result:
            break
    return result


def _composite_frames(
    video: Path,
    start: float,
    end: float,
    sample_fps: float,
    actor_id: int,
    video_fps: float,
    tracks_by_frame: dict[int, list[dict[str, Any]]],
    fighter_map: dict[str, Any],
    maximum: int = 24,
    frame_size: int = 448,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise PipelineError(f"Cannot open video: {video}")
    count = min(maximum, max(1, int(np.ceil((end - start) * sample_fps))))
    # Preserve the declared temporal cadence. Linspace including both window
    # endpoints would turn a requested 8 FPS clip into 7.67 FPS over 3 s and
    # shift the model's timestamp grounding.
    timestamps = np.minimum(end, start + np.arange(count, dtype=np.float64) / sample_fps)
    frames: list[np.ndarray] = []
    requested_frames = len(timestamps)
    decoded_frames = 0
    actor_box_frames = 0
    opponent_box_frames = 0
    try:
        for timestamp in timestamps:
            capture.set(cv2.CAP_PROP_POS_MSEC, float(timestamp) * 1000.0)
            ok, frame = capture.read()
            if not ok:
                continue
            decoded_frames += 1
            boxes = _boxes_for_time(tracks_by_frame, fighter_map, float(timestamp), video_fps)
            if actor_id in boxes:
                actor_box_frames += 1
            scene = frame.copy()
            for fighter, box in boxes.items():
                color = (60, 210, 150) if fighter == actor_id else (60, 150, 250)
                x1, y1, x2, y2 = [round(value) for value in box]
                cv2.rectangle(scene, (x1, y1), (x2, y2), color, 2)
                cv2.putText(scene, f"fighter {fighter}", (x1, max(20, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            cv2.putText(scene, f"t={float(timestamp):.3f}s", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            opponent_id = 1 - actor_id if actor_id in (0, 1) else -1
            if opponent_id in boxes:
                opponent_box_frames += 1
            scene_height = round(frame_size * 9 / 16)
            crop_height = frame_size - scene_height
            half_width = frame_size // 2
            composite = np.zeros((frame_size, frame_size, 3), dtype=np.uint8)
            composite[:scene_height] = _letterbox(scene, frame_size, scene_height)
            composite[scene_height:] = np.concatenate([
                # A missing actor remains a black crop at its original
                # timestamp. Dropping the whole frame would compress time and
                # make model offsets disagree with proxy frames. The complete
                # scene above remains usable and the task records a warning.
                _letterbox(_crop(frame, boxes.get(actor_id)), half_width, crop_height),
                _letterbox(_crop(frame, boxes.get(opponent_id)), frame_size - half_width, crop_height),
            ], axis=1)
            label_y = min(frame_size - 8, scene_height + max(24, round(frame_size * 0.054)))
            label_scale = max(0.55, frame_size / 814)
            cv2.putText(composite, f"ACTOR {actor_id}", (8, label_y), cv2.FONT_HERSHEY_SIMPLEX, label_scale, (60, 210, 150), 2)
            cv2.putText(composite, "OPPONENT", (half_width + 8, label_y), cv2.FONT_HERSHEY_SIMPLEX, label_scale, (60, 150, 250), 2)
            frames.append(cv2.cvtColor(composite, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    denominator = max(decoded_frames, 1)
    return frames, {
        "requested_frames": requested_frames,
        "decoded_frames": decoded_frames,
        "composite_frames": len(frames),
        "actor_box_frames": actor_box_frames,
        "opponent_box_frames": opponent_box_frames,
        "actor_crop_coverage": round(actor_box_frames / denominator, 6),
        "opponent_crop_coverage": round(opponent_box_frames / denominator, 6),
        "composite_frame_size": frame_size,
    }


def build_scan_tasks(
    rows: list[dict[str, Any]],
    duration: float,
    expected_fighters: int,
    window_seconds: float,
    hop_seconds: float,
    scan_mode: str,
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    covered: dict[int, list[tuple[float, float]]] = {fighter: [] for fighter in range(expected_fighters)}
    if scan_mode in {"candidates", "hybrid"}:
        candidate_tasks: dict[int, list[dict[str, Any]]] = {fighter: [] for fighter in range(expected_fighters)}
        for row in sorted(rows, key=lambda item: (int(item.get("actor_id", -1)), float(item.get("peak_sec", 0.0)))):
            actor = int(row.get("actor_id", -1))
            if actor not in covered:
                continue
            peak = float(row.get("peak_sec", 0.0))
            margin = min(0.40, window_seconds * 0.15)
            start = max(0.0, min(duration - min(window_seconds, duration), peak - window_seconds / 2))
            end = min(duration, start + window_seconds)
            existing = next(
                (
                    task for task in candidate_tasks[actor]
                    if (
                        abs(float(task["start_sec"]) - start) <= 1e-6
                        and abs(float(task["end_sec"]) - end) <= 1e-6
                    ) or float(task["start_sec"]) + margin <= peak <= float(task["end_sec"]) - margin
                ),
                None,
            )
            if existing is not None:
                existing["source_event_ids"].append(str(row.get("event_id", "")))
                if float(row.get("proposal_confidence", row.get("actionness_score", 0.0))) > float(
                    existing["source"].get("proposal_confidence", existing["source"].get("actionness_score", 0.0))
                ):
                    existing["source"] = row
                continue
            covered[actor].append((start, end))
            task = {
                "task_id": "", "kind": "candidate", "actor_id": actor,
                "start_sec": start, "end_sec": end, "source": row,
                "source_event_ids": [str(row.get("event_id", ""))],
            }
            candidate_tasks[actor].append(task)
            tasks.append(task)
        for index, task in enumerate(tasks, start=1):
            task["task_id"] = f"candidate_{index:06d}"
    if scan_mode in {"dense", "hybrid"}:
        for actor in range(expected_fighters):
            center = min(window_seconds / 2, duration / 2)
            while center < duration + 1e-6:
                start = max(0.0, min(duration - min(window_seconds, duration), center - window_seconds / 2))
                end = min(duration, start + window_seconds)
                midpoint = (start + end) / 2
                if not any(existing_start <= midpoint <= existing_end for existing_start, existing_end in covered[actor]):
                    tasks.append({
                        "task_id": f"dense_{len(tasks) + 1:06d}", "kind": "dense", "actor_id": actor,
                        "start_sec": start, "end_sec": end, "source": None,
                    })
                if end >= duration:
                    break
                center += hop_seconds
    return sorted(tasks, key=lambda item: (float(item["start_sec"]), int(item["actor_id"]), item["kind"]))


def sample_tasks_evenly(tasks: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """Select deterministic timeline-spanning tasks for semantic pilot checks."""
    if count <= 0 or count >= len(tasks):
        return tasks
    indices = np.linspace(0, len(tasks) - 1, num=count, dtype=np.int64)
    return [tasks[int(index)] for index in sorted(set(indices.tolist()))]


def _candidate_list(value: Any, technique: str, confidence: float, allowed: set[str]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    if isinstance(value, list):
        for item in value:
            if isinstance(item, str):
                label, score = item, 0.0
            elif isinstance(item, dict):
                label = str(item.get("technique", item.get("label", "")))
                score = float(item.get("confidence", 0.0))
            else:
                continue
            label = _normalize_technique(label)
            if label in allowed:
                candidates.append({"technique": label, "confidence": round(max(0.0, min(1.0, score)), 6), "source": "qwen_actions"})
    if technique in allowed and not any(item["technique"] == technique for item in candidates):
        candidates.append({"technique": technique, "confidence": round(confidence, 6), "source": "qwen_actions"})
    candidates.sort(key=lambda item: float(item["confidence"]), reverse=True)
    return candidates[:3]


def _normalize_technique(value: Any) -> str:
    label = str(value or "unknown_action").strip().lower().replace("-", "_").replace(" ", "_")
    while "__" in label:
        label = label.replace("__", "_")
    return TECHNIQUE_ALIASES.get(label, label)


def normalize_events(
    payload: dict[str, Any],
    task: dict[str, Any],
    manifest: dict[str, Any],
    schema: dict[str, Any],
) -> list[dict[str, Any]]:
    allowed_techniques = set(schema.get("trainable_event_classes", schema.get("primary_action_classes", [])))
    allowed_sides = set(schema.get("anatomical_sides", []))
    allowed_limbs = set(schema.get("effector_limbs", []))
    window_start, window_end = float(task["start_sec"]), float(task["end_sec"])
    window_duration = window_end - window_start
    source = task.get("source")
    results: list[dict[str, Any]] = []
    for index, prediction in enumerate(payload.get("events", []), start=1):
        if not isinstance(prediction, dict):
            continue
        start_offset = max(0.0, min(window_duration, float(prediction.get("start_offset_sec", 0.0))))
        end_offset = max(start_offset, min(window_duration, float(prediction.get("end_offset_sec", window_duration))))
        peak_offset = max(start_offset, min(end_offset, float(prediction.get("peak_offset_sec", (start_offset + end_offset) / 2))))
        if end_offset - start_offset < 0.03:
            continue
        confidence = max(0.0, min(1.0, float(prediction.get("confidence", 0.0))))
        technique = _normalize_technique(prediction.get("technique", "unknown_action"))
        if technique not in allowed_techniques:
            technique = "unknown_action"
        candidates = _candidate_list(prediction.get("technique_candidates"), technique, confidence, allowed_techniques)
        side = str(prediction.get("anatomical_side", "unknown"))
        if side not in allowed_sides:
            side = "unknown"
        family = technique_family(schema, technique) or str(prediction.get("action_family", "unknown"))
        if family not in {*schema.get("action_families", {}), "balance"}:
            family = "unknown"
        limb = str(prediction.get("effector_limb", DEFAULT_LIMB.get(family, "unknown")))
        if limb not in allowed_limbs:
            limb = DEFAULT_LIMB.get(family, "unknown")
        base = dict(source) if isinstance(source, dict) else {}
        event_id = f"qwen_{task['task_id']}_{index:02d}"
        proxy_fps = float(manifest.get("proxy_video", {}).get("fps", base.get("proxy_fps", 30.0)))
        value = {
            **base,
            "event_id": event_id,
            "source_event_id": source.get("event_id") if isinstance(source, dict) else None,
            "video_id": manifest["video_id"],
            "event_type": "balance" if family == "balance" else "action",
            "actor_id": int(task["actor_id"]),
            "target_id": -1 if family == "balance" else (1 - int(task["actor_id"]) if int(task["actor_id"]) in (0, 1) else -1),
            "start_sec": round(window_start + start_offset, 6),
            "peak_sec": round(window_start + peak_offset, 6),
            "end_sec": round(window_start + end_offset, 6),
            # ``base`` is a pose proposal and therefore already contains its
            # own action/context boundaries.  A VLM event can be a different
            # sub-action inside the same three-second task window, so none of
            # those inherited boundaries are valid for the classified event.
            # Keep every downstream time field aligned with the VLM result.
            "action_start_sec": round(window_start + start_offset, 6),
            "action_end_sec": round(window_start + end_offset, 6),
            "context_start_sec": round(max(0.0, window_start + start_offset - 0.35), 6),
            "context_end_sec": round(window_start + end_offset + 0.45, 6),
            "proxy_fps": proxy_fps,
            "proxy_start_frame": int(round((window_start + start_offset) * proxy_fps)),
            "proxy_peak_frame": int(round((window_start + peak_offset) * proxy_fps)),
            "proxy_end_frame": int(round((window_start + end_offset) * proxy_fps)),
            "technique": technique,
            "label": technique,
            "technique_candidates": candidates,
            "action_family": family,
            "anatomical_side": side,
            "side": side,
            "effector_limb": limb,
            "effector_id": effector_id(side, limb),
            "stance_at_start": prediction.get("stance_at_start", "unknown"),
            "stance_role": prediction.get("stance_role", "unknown"),
            "target_zone": prediction.get("target_zone", "unknown"),
            "outcome": prediction.get("outcome", "uncertain"),
            "contact_surface": prediction.get("contact_surface", DEFAULT_SURFACE.get(family, "unknown")),
            "visibility": prediction.get("visibility", "unknown"),
            "occluded": prediction.get("visibility") in {"partially_occluded", "heavily_occluded"},
            "uncertainty_flags": sorted(set(prediction.get("uncertainty_flags", []))),
            "review_status": "proposed",
            "annotator": "automatic_qwen3_vl",
            "source": "proposal",
            "proposal_branch": "qwen_actions",
            "proposal_confidence": round(confidence, 6),
            "attribute_confidence": round(confidence, 6),
            "classification_reason": str(prediction.get("classification_reason", "")).strip(),
            "boundary_reason": str(prediction.get("boundary_reason", "")).strip(),
            "visual_evidence": [
                str(item).strip() for item in prediction.get("visual_evidence", [])
                if str(item).strip()
            ],
            "window_summary": str(payload.get("window_summary", "")).strip(),
            "annotation_revision": 1,
            "provenance": {
                "source": "qwen_actions", "task_id": task["task_id"], "scan_kind": task["kind"],
                "window_start_sec": window_start, "window_end_sec": window_end,
                "source_pose_event_id": source.get("event_id") if isinstance(source, dict) else None,
                "source_pose_event_ids": list(task.get("source_event_ids", [])),
            },
        }
        results.append(value)
    return results


def load_resumable_task(
    raw_path: Path,
    task_fingerprint: str,
    task: dict[str, Any],
    manifest: dict[str, Any],
    schema: dict[str, Any],
    allowed_techniques: set[str],
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]] | None:
    """Load only a fingerprint-matched, semantically valid Qwen assessment."""
    if not raw_path.is_file():
        return None
    try:
        cached = read_json(raw_path)
        payload = cached.get("parsed")
        if cached.get("task_fingerprint") != task_fingerprint or not isinstance(payload, dict):
            return None
        validate_vlm_payload(
            payload,
            float(task["end_sec"]) - float(task["start_sec"]),
            allowed_techniques,
            schema,
        )
        return cached, payload, normalize_events(payload, task, manifest, schema)
    except (KeyError, OSError, TypeError, ValueError, PipelineError):
        return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True, help="Existing local Qwen3-VL model directory")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--scan-mode", choices=("candidates", "hybrid", "dense"), default="hybrid")
    parser.add_argument("--window-seconds", type=float, default=3.0)
    parser.add_argument("--hop-seconds", type=float, default=1.5)
    parser.add_argument("--fps", type=float, default=8.0)
    parser.add_argument("--frame-size", type=int, default=672, help="Square composite resolution; must be divisible by 16")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--sample-tasks", type=int, default=0, help="Evenly sample tasks across the timeline for a pilot")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--backend", choices=("transformers", "vllm-api"), default="transformers")
    parser.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--served-model", default="qwen3-vl-30b")
    parser.add_argument("--api-timeout", type=float, default=3600.0)
    parser.add_argument("--include-pose-hint", action="store_true")
    parser.add_argument("--verification-pass", action="store_true")
    parser.add_argument("--actor-gate", action="store_true")
    parser.add_argument("--vision-mode", choices=("video", "frames"), default="video")
    parser.add_argument("--minimum-actor-crop-coverage", type=float, default=0.60)
    parser.add_argument("--debug-previews", type=int, default=12)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--no-resume", action="store_true", help="Recompute successful per-window Qwen results")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def _vllm_video_url(images: list[np.ndarray]) -> str:
    """Encode ordered RGB frames using vLLM's pre-extracted-video contract."""
    encoded: list[str] = []
    for image in images:
        ok, jpeg = cv2.imencode(
            ".jpg",
            cv2.cvtColor(image, cv2.COLOR_RGB2BGR),
            [int(cv2.IMWRITE_JPEG_QUALITY), 92],
        )
        if not ok:
            raise PipelineError("failed to JPEG-encode a Qwen composite frame")
        encoded.append(base64.b64encode(jpeg.tobytes()).decode("ascii"))
    return "data:video/jpeg;base64," + ",".join(encoded)


def _actor_focus_frames(images: list[np.ndarray], frame_size: int) -> list[np.ndarray]:
    """Extract and enlarge the timestamp-preserving ACTOR pane from composite frames."""
    scene_height = round(frame_size * 9 / 16)
    half_width = frame_size // 2
    focused: list[np.ndarray] = []
    for image in images:
        pane = image[scene_height:, :half_width]
        if pane.size:
            focused.append(_letterbox(pane, frame_size, frame_size))
    return focused


def _vllm_generate(
    client: Any,
    served_model: str,
    images: list[np.ndarray],
    prompt: str,
    sample_fps: float,
    max_new_tokens: int,
    schema: dict[str, Any],
) -> str:
    """Classify one ordered frame sequence through a local vLLM server."""
    duration = len(images) / sample_fps
    techniques = list(schema.get("trainable_event_classes", schema["primary_action_classes"]))
    candidate_schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["technique", "confidence"],
        "properties": {
            "technique": {"type": "string", "enum": techniques},
            "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
        },
    }
    event_schema = {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "start_offset_sec", "peak_offset_sec", "end_offset_sec", "technique",
            "technique_candidates", "anatomical_side", "effector_limb", "stance_at_start",
            "stance_role", "target_zone", "outcome", "contact_surface", "visibility",
            "confidence", "uncertainty_flags", "classification_reason", "boundary_reason",
            "visual_evidence",
        ],
        "properties": {
            "start_offset_sec": {"type": "number", "minimum": 0.0, "maximum": duration},
            "peak_offset_sec": {"type": "number", "minimum": 0.0, "maximum": duration},
            "end_offset_sec": {"type": "number", "minimum": 0.0, "maximum": duration},
            "technique": {"type": "string", "enum": techniques},
            "technique_candidates": {
                "type": "array", "minItems": 1, "maxItems": 3, "items": candidate_schema,
            },
            "anatomical_side": {"type": "string", "enum": schema["anatomical_sides"]},
            "effector_limb": {"type": "string", "enum": schema["effector_limbs"]},
            "stance_at_start": {"type": "string", "enum": schema["stance_classes"]},
            "stance_role": {"type": "string", "enum": schema["stance_roles"]},
            "target_zone": {"type": "string", "enum": schema["target_zones"]},
            "outcome": {"type": "string", "enum": schema["outcomes"]},
            "contact_surface": {"type": "string", "enum": schema["contact_surfaces"]},
            "visibility": {"type": "string", "enum": schema["visibility_levels"]},
            "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "uncertainty_flags": {"type": "array", "items": {"type": "string"}, "maxItems": 6},
            "classification_reason": {"type": "string"},
            "boundary_reason": {"type": "string"},
            "visual_evidence": {"type": "array", "items": {"type": "string"}, "maxItems": 6},
        },
    }
    response_schema = {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "contains_action", "window_summary", "events", "no_action_confidence", "no_action_reason",
        ],
        "properties": {
            "contains_action": {"type": "boolean"},
            "window_summary": {"type": "string"},
            "events": {"type": "array", "maxItems": 4, "items": event_schema},
            "no_action_confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "no_action_reason": {"type": "string"},
        },
    }
    response = client.chat.completions.create(
        model=served_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "video_url", "video_url": {"url": _vllm_video_url(images)}},
                    {"type": "text", "text": prompt},
                ],
            },
        ],
        max_tokens=max_new_tokens,
        temperature=0.0,
        top_p=1.0,
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "muay_thai_window", "strict": True, "schema": response_schema},
        },
        extra_body={
            "repetition_penalty": 1.05,
            "media_io_kwargs": {
                "video": {
                    "fps": sample_fps,
                    "frames_indices": list(range(len(images))),
                    "total_num_frames": len(images),
                    "duration": duration,
                    "do_sample_frames": False,
                }
            },
        },
    )
    return str(response.choices[0].message.content or "")


def _vllm_actor_gate(
    client: Any,
    served_model: str,
    images: list[np.ndarray],
    actor_id: int,
    sample_fps: float,
    duration: float,
) -> dict[str, Any]:
    gate_schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["actor_action_visible", "opponent_only", "activity", "confidence", "reason", "evidence"],
        "properties": {
            "actor_action_visible": {"type": "boolean"},
            "opponent_only": {"type": "boolean"},
            "activity": {
                "type": "string",
                "enum": ["no_action", "attack", "defense", "clinch", "balance", "multiple"],
            },
            "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
            "reason": {"type": "string"},
            "evidence": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
        },
    }
    prompt = ACTOR_GATE_PROMPT.format(actor_id=actor_id, duration=duration)
    response = client.chat.completions.create(
        model=served_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "video_url", "video_url": {"url": _vllm_video_url(images)}},
                    {"type": "text", "text": prompt},
                ],
            },
        ],
        max_tokens=384,
        temperature=0.0,
        top_p=1.0,
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "actor_action_gate", "strict": True, "schema": gate_schema},
        },
        extra_body={
            "repetition_penalty": 1.05,
            "media_io_kwargs": {
                "video": {
                    "fps": sample_fps,
                    "frames_indices": list(range(len(images))),
                    "total_num_frames": len(images),
                    "duration": duration,
                    "do_sample_frames": False,
                }
            },
        },
    )
    payload = _json_object(str(response.choices[0].message.content or ""))
    visible = payload.get("actor_action_visible")
    opponent_only = payload.get("opponent_only")
    if not isinstance(visible, bool) or not isinstance(opponent_only, bool):
        raise ValueError("actor gate must return boolean actor_action_visible and opponent_only")
    if opponent_only and visible:
        raise ValueError("actor gate cannot mark opponent_only and actor_action_visible together")
    return payload


def _model_inputs(processor: Any, images: list[np.ndarray], prompt: str, vision_mode: str, sample_fps: float) -> tuple[Any, str]:
    """Prepare temporally ordered Qwen input, with an explicit frame fallback."""
    if vision_mode == "video":
        from PIL import Image
        from qwen_vl_utils import process_vision_info

        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [
            {"type": "video", "video": [Image.fromarray(image) for image in images], "sample_fps": sample_fps},
            {"type": "text", "text": prompt},
            ]},
        ]
        text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs, video_kwargs = process_vision_info(
            messages,
            image_patch_size=16,
            return_video_kwargs=True,
            return_video_metadata=True,
        )
        video_metadata = None
        if video_inputs:
            video_inputs, video_metadata = zip(*video_inputs)
            video_inputs, video_metadata = list(video_inputs), list(video_metadata)
        inputs = processor(
            text=[text_prompt],
            images=image_inputs,
            videos=video_inputs,
            video_metadata=video_metadata,
            do_resize=False,
            padding=True,
            return_tensors="pt",
            **video_kwargs,
        )
        return inputs, "video"

    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [
            *[{"type": "image", "image": image} for image in images],
            {"type": "text", "text": prompt},
        ]},
    ]
    text_prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return processor(text=[text_prompt], images=images, padding=True, return_tensors="pt"), "frames"


def main() -> int:
    args = parse_args()
    try:
        torch = None
        AutoModelForImageTextToText = None
        AutoProcessor = None
        OpenAI = None
        if args.backend == "transformers":
            import torch as torch_module
            from transformers import AutoModelForImageTextToText as model_class
            from transformers import AutoProcessor as processor_class

            torch = torch_module
            AutoModelForImageTextToText = model_class
            AutoProcessor = processor_class
        else:
            from openai import OpenAI as openai_class

            OpenAI = openai_class

        project = args.project.expanduser().resolve()
        model_path = args.model.expanduser().resolve()
        if not model_path.is_dir():
            raise PipelineError(f"Local Qwen model directory not found: {model_path}")
        if (
            args.window_seconds <= 0
            or args.hop_seconds <= 0
            or args.fps <= 0
            or args.max_new_tokens <= 0
            or args.api_timeout <= 0
        ):
            raise PipelineError("window, hop, FPS and max-new-tokens must be positive")
        if args.frame_size < 448 or args.frame_size % 16:
            raise PipelineError("--frame-size must be at least 448 and divisible by 16")
        if args.actor_gate and args.backend != "vllm-api":
            raise PipelineError("--actor-gate currently requires --backend vllm-api")
        if not 0.0 <= args.minimum_actor_crop_coverage <= 1.0:
            raise PipelineError("--minimum-actor-crop-coverage must be between 0 and 1")
        source_path = args.input.expanduser().resolve() if args.input else project / "proposals" / "branches" / "pose_attributes.jsonl"
        output = project / "proposals" / "branches" / "qwen_actions.jsonl"
        if output.exists() and output.stat().st_size and not args.overwrite:
            raise PipelineError(f"Output exists: {output}; use --overwrite")
        manifest = load_manifest(project)
        schema = read_json(project / "annotations" / "classes.json")
        video = Path(manifest["paths"]["proxy_video"])
        video_fps = float(manifest["proxy_video"]["fps"])
        tracks_by_frame = {int(row["frame_index"]): list(row.get("detections", [])) for row in read_jsonl(project / "tracks" / "tracks.jsonl")}
        fighter_map = load_fighter_map(project)
        rows = read_jsonl(source_path) if source_path.is_file() and source_path.stat().st_size else []
        tasks = build_scan_tasks(
            rows, float(manifest["proxy_video"]["duration_sec"]), int(manifest.get("expected_fighters", 2)),
            args.window_seconds, args.hop_seconds, args.scan_mode,
        )
        if args.sample_tasks:
            tasks = sample_tasks_evenly(tasks, args.sample_tasks)
        if args.limit:
            tasks = tasks[: args.limit]

        model_contracts = sorted({
            path
            for pattern in ("*.json", "*.jinja", "*.txt", "*.model", "*.safetensors", "*.bin")
            for path in model_path.glob(pattern)
            if path.is_file()
        })
        run_fingerprint = _content_fingerprint(
            [
                video,
                project / "tracks" / "tracks.jsonl",
                project / "tracks" / "fighter_map.json",
                source_path,
                project / "annotations" / "classes.json",
                *model_contracts,
            ],
            {
                "adapter": "qwen3_vl_actions_v3",
                "prompt": PROMPT,
                "system_prompt": SYSTEM_PROMPT,
                "model": str(model_path),
                "backend": args.backend,
                "api_base": args.api_base if args.backend == "vllm-api" else None,
                "served_model": args.served_model if args.backend == "vllm-api" else None,
                "include_pose_hint": args.include_pose_hint,
                "verification_pass": args.verification_pass,
                "actor_gate": args.actor_gate,
                "fps": args.fps,
                "frame_size": args.frame_size,
                "minimum_actor_crop_coverage": args.minimum_actor_crop_coverage,
                "vision_mode": args.vision_mode,
                "max_new_tokens": args.max_new_tokens,
                "sample_tasks": args.sample_tasks,
            },
        )

        processor = None
        model = None
        client = None
        if args.backend == "transformers":
            assert AutoProcessor is not None and AutoModelForImageTextToText is not None and torch is not None
            processor = AutoProcessor.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
            if hasattr(processor, "image_processor"):
                processor.image_processor.max_pixels = args.frame_size * args.frame_size
            model = AutoModelForImageTextToText.from_pretrained(
                model_path,
                local_files_only=True,
                trust_remote_code=True,
                dtype="auto" if args.device.startswith("cuda") else torch.float32,
                device_map="auto" if args.device.startswith("cuda") else None,
                attn_implementation="sdpa",
            ).eval()
            if not args.device.startswith("cuda"):
                model = model.to(args.device)
        else:
            assert OpenAI is not None
            client = OpenAI(api_key="EMPTY", base_url=args.api_base, timeout=args.api_timeout)
            available = {item.id for item in client.models.list().data}
            if args.served_model not in available:
                raise PipelineError(
                    f"vLLM served model {args.served_model!r} is unavailable at {args.api_base}; "
                    f"available={sorted(available)}"
                )

        allowed_techniques = set(schema.get("trainable_event_classes", schema["primary_action_classes"]))
        techniques = ", ".join(schema.get("trainable_event_classes", schema["primary_action_classes"]))
        raw_dir = project / "proposals" / "raw" / "qwen"
        raw_dir.mkdir(parents=True, exist_ok=True)
        preview_dir = raw_dir / "previews"
        preview_dir.mkdir(parents=True, exist_ok=True)
        outputs: list[dict[str, Any]] = []
        assessments: list[dict[str, Any]] = []
        failures = 0
        parse_failures = 0
        crop_failures = 0
        crop_fallbacks = 0
        valid_zero_event_tasks = 0
        gate_rejected_tasks = 0
        model_calls = 0
        resumed_tasks = 0
        used_modes: dict[str, int] = {"video": 0, "frames": 0}
        previews_written = 0
        for task_index, task in enumerate(tasks, start=1):
            task_fingerprint = _task_fingerprint(run_fingerprint, task)
            raw_path = raw_dir / f"{task['task_id']}.json"
            assessment = {
                "task_id": task["task_id"],
                "scan_kind": task["kind"],
                "actor_id": int(task["actor_id"]),
                "start_sec": float(task["start_sec"]),
                "end_sec": float(task["end_sec"]),
                "source_event_ids": list(task.get("source_event_ids", [])),
                "raw_record": f"proposals/raw/qwen/{task['task_id']}.json",
            }
            if raw_path.is_file() and not args.no_resume:
                cached_result = load_resumable_task(
                    raw_path, task_fingerprint, task, manifest, schema, allowed_techniques
                )
                if cached_result is not None:
                    cached, cached_payload, cached_events = cached_result
                    cached_stats = dict(cached.get("crop_stats", {}))
                    assessment.update({
                        "crop_stats": cached_stats,
                        "status": "action" if cached_events else "no_action",
                        "contains_action": bool(cached_events),
                        "window_summary": str(cached_payload.get("window_summary", "")).strip(),
                        "no_action_confidence": float(cached_payload.get("no_action_confidence", 0.0)),
                        "no_action_reason": str(cached_payload.get("no_action_reason", "")).strip(),
                        "normalized_event_ids": [event["event_id"] for event in cached_events],
                        "vision_mode": str(cached.get("vision_mode", args.vision_mode)),
                        "resumed": True,
                    })
                    outputs.extend(cached_events)
                    assessments.append(assessment)
                    resumed_tasks += 1
                    if not cached_events:
                        valid_zero_event_tasks += 1
                    cached_mode = str(cached.get("vision_mode", args.vision_mode))
                    used_modes[cached_mode] = used_modes.get(cached_mode, 0) + 1
                    continue
                # Failed, stale, or legacy records are recomputed. Valid
                # action and explicit no-action records are the only cache
                # entries trusted across interrupted runs.
            images, crop_stats = _composite_frames(
                video, float(task["start_sec"]), float(task["end_sec"]), args.fps,
                int(task["actor_id"]), video_fps, tracks_by_frame, fighter_map,
                frame_size=args.frame_size,
            )
            record: dict[str, Any] = {
                "task": {key: value for key, value in task.items() if key != "source"},
                "run_fingerprint": run_fingerprint,
                "task_fingerprint": task_fingerprint,
                "source_event_id": task.get("source", {}).get("event_id") if isinstance(task.get("source"), dict) else None,
                "frame_count": len(images),
                "crop_stats": crop_stats,
            }
            assessment["crop_stats"] = crop_stats
            if not images:
                record["error"] = "no actor-targeted frames decoded"
                assessment.update({"status": "failed", "error": record["error"], "contains_action": None})
                assessments.append(assessment)
                failures += 1
                crop_failures += 1
                write_json(raw_path, record)
                continue
            if float(crop_stats["actor_crop_coverage"]) < args.minimum_actor_crop_coverage:
                crop_fallbacks += 1
                record["crop_fallback"] = "full_scene_with_partial_actor_crop"
                assessment["crop_fallback"] = record["crop_fallback"]
            classification_images = _actor_focus_frames(images, args.frame_size) if args.actor_gate else images
            if args.actor_gate and not classification_images:
                record["error"] = "actor focus frames could not be extracted"
                assessment.update({"status": "failed", "error": record["error"], "contains_action": None})
                assessments.append(assessment)
                failures += 1
                crop_failures += 1
                write_json(raw_path, record)
                continue
            record["actor_focus_input"] = bool(args.actor_gate)
            if previews_written < max(0, args.debug_previews):
                preview_count = min(8, len(images))
                indices = np.linspace(0, len(images) - 1, preview_count).round().astype(int)
                tiles = [cv2.cvtColor(images[index], cv2.COLOR_RGB2BGR) for index in indices]
                while len(tiles) % 4:
                    tiles.append(np.zeros_like(tiles[0]))
                preview_rows = [np.concatenate(tiles[index:index + 4], axis=1) for index in range(0, len(tiles), 4)]
                preview = np.concatenate(preview_rows, axis=0)
                cv2.imwrite(str(preview_dir / f"{task['task_id']}.jpg"), preview)
                previews_written += 1
            base_prompt = PROMPT.format(
                window_start=float(task["start_sec"]), window_end=float(task["end_sec"]),
                fps=args.fps, actor_id=int(task["actor_id"]), techniques=techniques,
                frame_layout=(
                    f"Each frame is an enlarged actor-only crop of fighter {int(task['actor_id'])}."
                    if args.actor_gate
                    else (
                        f"Each frame shows the full scene above, acting fighter {int(task['actor_id'])} "
                        "below-left, and the opponent below-right."
                    )
                ),
                anatomical_sides=", ".join(schema["anatomical_sides"]),
                effector_limbs=", ".join(schema["effector_limbs"]),
                stance_classes=", ".join(schema["stance_classes"]),
                stance_roles=", ".join(schema["stance_roles"]),
                target_zones=", ".join(schema["target_zones"]),
                outcomes=", ".join(schema["outcomes"]),
                contact_surfaces=", ".join(schema["contact_surfaces"]),
                visibility_levels=", ".join(schema["visibility_levels"]),
            )
            source = task.get("source")
            if args.include_pose_hint and isinstance(source, dict):
                base_prompt += (
                    "\nPose evidence (a hint, not truth): "
                    f"peak={source.get('peak_sec')}s; effector={source.get('pose_effector_id', source.get('effector_id'))}; "
                    f"family_candidates={source.get('family_candidates', [])}."
                )
            raw = ""
            payload: dict[str, Any] | None = None
            parse_error = ""
            input_errors: list[str] = []
            if record.get("crop_fallback"):
                input_errors.append(
                    "actor crop coverage was below threshold; classified from the timestamp-preserving full scene "
                    "and available actor crops"
                )
            prompt_history: list[str] = []
            schema_repairs: list[str] = []
            verification_raw = ""
            verification_error = ""
            verification_repairs: list[str] = []
            gate_payload: dict[str, Any] | None = None
            gate_error = ""
            gate_rejected = False
            mode_used = args.vision_mode
            if args.actor_gate:
                assert client is not None
                model_calls += 1
                try:
                    gate_payload = _vllm_actor_gate(
                        client,
                        args.served_model,
                        classification_images,
                        int(task["actor_id"]),
                        args.fps,
                        float(task["end_sec"]) - float(task["start_sec"]),
                    )
                    gate_rejected = (
                        not bool(gate_payload["actor_action_visible"])
                        or bool(gate_payload["opponent_only"])
                    )
                    if gate_rejected:
                        gate_rejected_tasks += 1
                        confidence = float(gate_payload.get("confidence", 0.0))
                        reason = str(gate_payload.get("reason", "No actor-initiated committed action.")).strip()
                        payload = {
                            "contains_action": False,
                            "window_summary": reason or "No actor-initiated committed action is visible.",
                            "events": [],
                            "no_action_confidence": confidence,
                            "no_action_reason": reason or "The visible motion belongs to the opponent or normal movement.",
                        }
                        raw = json.dumps(payload, ensure_ascii=False)
                except (ValueError, json.JSONDecodeError, OSError) as exc:
                    gate_error = str(exc)
                    parse_error = f"actor gate failed: {gate_error}"
            for attempt in range(2) if payload is None and not gate_error else ():
                prompt = base_prompt if attempt == 0 else (
                    base_prompt + f"\nYour previous response could not be parsed ({parse_error}). "
                    "Return only one corrected JSON object beginning with { and ending with }."
                )
                prompt_history.append(prompt)
                model_calls += 1
                if args.backend == "vllm-api":
                    assert client is not None
                    mode_used = "video"
                    raw = _vllm_generate(
                        client,
                        args.served_model,
                        classification_images,
                        prompt,
                        args.fps,
                        args.max_new_tokens,
                        schema,
                    )
                else:
                    assert processor is not None and model is not None and torch is not None
                    try:
                        inputs, mode_used = _model_inputs(processor, images, prompt, args.vision_mode, args.fps)
                    except Exception as exc:
                        if args.vision_mode != "video":
                            raise
                        input_errors.append(f"video input failed: {type(exc).__name__}: {exc}")
                        inputs, mode_used = _model_inputs(processor, images, prompt, "frames", args.fps)
                    inputs = {
                        key: value.to(model.device) if hasattr(value, "to") else value
                        for key, value in inputs.items()
                    }
                    with torch.inference_mode():
                        generated = model.generate(
                            **inputs,
                            max_new_tokens=args.max_new_tokens,
                            do_sample=False,
                            repetition_penalty=1.05,
                        )
                    trimmed = generated[:, inputs["input_ids"].shape[1]:]
                    raw = processor.batch_decode(trimmed, skip_special_tokens=True)[0]
                try:
                    payload = _json_object(raw)
                    schema_repairs = repair_vlm_payload(payload, schema)
                    schema_repairs.extend(repair_event_boundaries(payload, task))
                    validate_vlm_payload(
                        payload,
                        float(task["end_sec"]) - float(task["start_sec"]),
                        allowed_techniques,
                        schema,
                    )
                    parse_error = ""
                    break
                except (ValueError, json.JSONDecodeError) as exc:
                    parse_error = str(exc)
                    payload = None
            if payload is not None and payload.get("events") and args.verification_pass:
                verification_prompt = base_prompt + "\n\n" + VERIFICATION_PROMPT.format(
                    actor_id=int(task["actor_id"]),
                    duration=float(task["end_sec"]) - float(task["start_sec"]),
                    provisional=json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                )
                prompt_history.append(verification_prompt)
                model_calls += 1
                try:
                    if args.backend == "vllm-api":
                        assert client is not None
                        verification_raw = _vllm_generate(
                            client,
                            args.served_model,
                            images,
                            verification_prompt,
                            args.fps,
                            args.max_new_tokens,
                            schema,
                        )
                    else:
                        assert processor is not None and model is not None and torch is not None
                        verify_inputs, _ = _model_inputs(
                            processor, images, verification_prompt, args.vision_mode, args.fps
                        )
                        verify_inputs = {
                            key: value.to(model.device) if hasattr(value, "to") else value
                            for key, value in verify_inputs.items()
                        }
                        with torch.inference_mode():
                            verify_generated = model.generate(
                                **verify_inputs,
                                max_new_tokens=args.max_new_tokens,
                                do_sample=False,
                                repetition_penalty=1.05,
                            )
                        verify_trimmed = verify_generated[:, verify_inputs["input_ids"].shape[1]:]
                        verification_raw = processor.batch_decode(verify_trimmed, skip_special_tokens=True)[0]
                    verified_payload = _json_object(verification_raw)
                    verification_repairs = repair_vlm_payload(verified_payload, schema)
                    verification_repairs.extend(repair_event_boundaries(verified_payload, task))
                    validate_vlm_payload(
                        verified_payload,
                        float(task["end_sec"]) - float(task["start_sec"]),
                        allowed_techniques,
                        schema,
                    )
                    payload = verified_payload
                except (ValueError, json.JSONDecodeError, OSError) as exc:
                    verification_error = str(exc)
                    payload = None
                    parse_error = f"verification failed: {verification_error}"
            used_modes[mode_used] = used_modes.get(mode_used, 0) + 1
            record.update({
                "raw_output": raw,
                "prompt_history": prompt_history,
                "parse_error": parse_error,
                "schema_repairs": schema_repairs,
                "verification_raw_output": verification_raw,
                "verification_error": verification_error,
                "verification_repairs": verification_repairs,
                "actor_gate": gate_payload,
                "actor_gate_error": gate_error,
                "actor_gate_rejected": gate_rejected,
                "input_warnings": input_errors,
                "vision_mode": mode_used,
                "parsed": payload,
            })
            if payload is None:
                failures += 1
                parse_failures += 1
                assessment.update({
                    "status": "failed", "error": parse_error or "invalid model output",
                    "contains_action": None, "vision_mode": mode_used,
                })
            else:
                events = normalize_events(payload, task, manifest, schema)
                if not events:
                    valid_zero_event_tasks += 1
                record["normalized_event_ids"] = [event["event_id"] for event in events]
                assessment.update({
                    "status": "action" if events else "no_action",
                    "contains_action": bool(events),
                    "window_summary": str(payload.get("window_summary", "")).strip(),
                    "no_action_confidence": float(payload.get("no_action_confidence", 0.0)),
                    "no_action_reason": str(payload.get("no_action_reason", "")).strip(),
                    "normalized_event_ids": [event["event_id"] for event in events],
                    "vision_mode": mode_used,
                })
                outputs.extend(events)
            assessments.append(assessment)
            write_json(raw_path, record)
            if task_index % 10 == 0:
                print(f"Qwen action scan {task_index}/{len(tasks)}; events={len(outputs)} failures={failures}", flush=True)

        outputs.sort(key=lambda row: (float(row["start_sec"]), int(row["actor_id"]), float(row["peak_sec"])))
        write_jsonl(output, outputs)
        assessments_output = project / "proposals" / "branches" / "qwen_window_assessments.jsonl"
        write_jsonl(assessments_output, assessments)
        summary = {
            "tasks": len(tasks),
            "events": len(outputs),
            "failures": failures,
            "parse_failures": parse_failures,
            "insufficient_actor_crop_tasks": crop_failures,
            "low_actor_crop_fallback_tasks": crop_fallbacks,
            "valid_zero_event_tasks": valid_zero_event_tasks,
            "actor_gate_rejected_tasks": gate_rejected_tasks,
            "action_windows": sum(item.get("status") == "action" for item in assessments),
            "no_action_windows": sum(item.get("status") == "no_action" for item in assessments),
            "failed_windows": sum(item.get("status") == "failed" for item in assessments),
            "model_calls": model_calls,
            "resumed_tasks": resumed_tasks,
            "new_tasks_processed": len(tasks) - resumed_tasks,
            "vision_modes": used_modes,
            "debug_previews": previews_written,
            "scan_mode": args.scan_mode,
            "model": str(model_path),
            "backend": args.backend,
            "api_base": args.api_base if args.backend == "vllm-api" else None,
            "served_model": args.served_model if args.backend == "vllm-api" else None,
            "include_pose_hint": args.include_pose_hint,
            "verification_pass": args.verification_pass,
            "actor_gate": args.actor_gate,
            "run_fingerprint": run_fingerprint,
            "local_only": True,
            "max_new_tokens": args.max_new_tokens,
            "frame_size": args.frame_size,
            "window_assessments": str(assessments_output),
        }
        write_json(raw_dir / "summary.json", summary)
        print(json.dumps({**summary, "output": str(output), "raw_dir": str(raw_dir)}, indent=2))
        return 0
    except ImportError as exc:
        print(f"Error: install the action-image dependencies: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, PipelineError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
