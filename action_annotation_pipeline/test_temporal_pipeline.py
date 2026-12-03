from __future__ import annotations

import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np


PIPELINE_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PIPELINE_ROOT))

from common import raw_track_for_fighter, read_jsonl, write_json, write_jsonl  # noqa: E402
from action_signals import build_fighter_timelines  # noqa: E402
from action_diagnostics import build_report  # noqa: E402
from export_posec3d import make_annotation  # noqa: E402
from extract_tracks import SimpleFighterTracker  # noqa: E402
from export_posec3d import main as export_posec3d_main  # noqa: E402
from export_tridet import main as export_tridet_main  # noqa: E402
from propose_actions import main as propose_actions_main  # noqa: E402
from propose_actions import generate_proposals  # noqa: E402
from validate_events import validate  # noqa: E402
from fuse_proposals import fuse  # noqa: E402
from vlm_qwen import (  # noqa: E402
    _boxes_for_time,
    build_scan_tasks,
    normalize_events,
    repair_event_boundaries,
    sample_tasks_evenly,
    validate_vlm_payload,
)
from review import _select_proposal_path  # noqa: E402
from certify import certify  # noqa: E402
from evaluate import evaluate as evaluate_project  # noqa: E402


class TemporalPipelineTests(unittest.TestCase):
    def make_motion_data(self, global_translation: bool = False):
        base = np.zeros((17, 2), dtype=np.float32)
        base[:] = [100, 100]
        base[0] = [100, 45]
        base[5], base[6] = [80, 105], [120, 105]
        base[7], base[8] = [70, 145], [130, 145]
        base[9], base[10] = [60, 180], [140, 180]
        base[11], base[12] = [85, 205], [115, 205]
        base[13], base[14] = [85, 280], [115, 280]
        base[15], base[16] = [85, 365], [115, 365]
        rows = []
        for frame in range(60):
            for fighter, track_id in ((0, 10), (1, 11)):
                points = base.copy()
                points[:, 0] += fighter * 300
                if global_translation:
                    points[:, 0] += frame * 3
                else:
                    if fighter == 0 and frame in {19, 27}:
                        points[10, 0] += 90
                    if fighter == 1 and frame == 23:
                        points[15, 1] -= 90
                rows.append((frame, frame / 30.0, track_id, points))
        data = {
            "frame_indices": np.asarray([row[0] for row in rows], dtype=np.int32),
            "timestamps": np.asarray([row[1] for row in rows], dtype=np.float64),
            "track_ids": np.asarray([row[2] for row in rows], dtype=np.int32),
            "bboxes_xyxy": np.asarray([[40 + (row[2] - 10) * 300, 20, 180 + (row[2] - 10) * 300, 400] for row in rows], dtype=np.float32),
            "bbox_scores": np.ones(len(rows), dtype=np.float32),
            "keypoints": np.asarray([row[3] for row in rows], dtype=np.float32),
            "keypoint_scores": np.ones((len(rows), 17), dtype=np.float32),
        }
        manifest = {"video_id": "motion", "expected_fighters": 2, "proxy_video": {"fps": 30.0, "duration_sec": 2.0}}
        mapping = {"fighters": [
            {"fighter_id": 0, "track_segments": [{"track_id": 10, "start_sec": 0, "end_sec": 2}]},
            {"fighter_id": 1, "track_segments": [{"track_id": 11, "start_sec": 0, "end_sec": 2}]},
        ]}
        return data, manifest, mapping

    def make_synthetic_project(self, project: Path) -> None:
        for relative in ("annotations", "tracks", "poses", "proposals", "exports/posec3d", "exports/tridet", "qa"):
            (project / relative).mkdir(parents=True, exist_ok=True)
        write_json(project / "manifest.json", {
            "video_id": "test", "subset": "training", "expected_fighters": 2,
            "proxy_video": {"duration_sec": 2.0, "fps": 10.0, "width": 640, "height": 480},
            "paths": {},
        })
        write_json(project / "annotations" / "classes.json", json.loads((PIPELINE_ROOT / "classes.json").read_text(encoding="utf-8")))
        write_json(project / "tracks" / "fighter_map.json", {
            "fighters": [
                {"fighter_id": 0, "track_segments": [{"track_id": 10, "start_sec": 0, "end_sec": 2}]},
                {"fighter_id": 1, "track_segments": [{"track_id": 11, "start_sec": 0, "end_sec": 2}]},
            ]
        })
        rows = []
        for frame in range(20):
            for track_id in (10, 11):
                points = np.zeros((17, 2), dtype=np.float32)
                points[:, 0] = 100 + (track_id - 10) * 300
                points[:, 1] = np.arange(17) * 5 + 100
                if track_id == 10:
                    points[9, 0] += frame * 8
                rows.append((frame, frame / 10, track_id, points))
        np.savez_compressed(
            project / "poses" / "poses.npz",
            frame_indices=np.asarray([row[0] for row in rows], dtype=np.int32),
            timestamps=np.asarray([row[1] for row in rows], dtype=np.float64),
            track_ids=np.asarray([row[2] for row in rows], dtype=np.int32),
            bboxes_xyxy=np.asarray([[50, 50, 250, 450] if row[2] == 10 else [350, 50, 550, 450] for row in rows], dtype=np.float32),
            bbox_scores=np.ones(len(rows), dtype=np.float32),
            keypoints=np.asarray([row[3] for row in rows], dtype=np.float32),
            keypoint_scores=np.ones((len(rows), 17), dtype=np.float32),
        )
    def test_simple_tracker_keeps_two_ids(self) -> None:
        tracker = SimpleFighterTracker(1280, 720)
        first = tracker.update(
            np.asarray([[100, 100, 300, 600], [800, 100, 1000, 600]], dtype=np.float32),
            np.asarray([0.9, 0.8], dtype=np.float32),
        )
        second = tracker.update(
            np.asarray([[110, 100, 310, 600], [790, 100, 990, 600]], dtype=np.float32),
            np.asarray([0.9, 0.8], dtype=np.float32),
        )
        self.assertEqual({item[0] for item in first}, {0, 1})
        self.assertEqual({item[0] for item in second}, {0, 1})

    def test_actionness_finds_both_fighters_and_nearby_hand_actions(self) -> None:
        data, manifest, mapping = self.make_motion_data()
        proposals, _ = generate_proposals(data, manifest, mapping, high_threshold=1.5)
        self.assertEqual({row["actor_id"] for row in proposals}, {0, 1})
        actor_zero_hands = [row for row in proposals if row["actor_id"] == 0 and row["pose_effector_id"] == "right_hand"]
        self.assertGreaterEqual(len(actor_zero_hands), 2)

    def test_global_translation_is_not_an_action(self) -> None:
        data, manifest, mapping = self.make_motion_data(global_translation=True)
        proposals, _ = generate_proposals(data, manifest, mapping)
        self.assertEqual(proposals, [])

    def test_qwen_box_lookup_fills_each_fighter_from_nearby_frames(self) -> None:
        tracks = {
            10: [{"track_id": 11, "fighter_id": 1, "bbox_xyxy": [300, 20, 500, 400]}],
            11: [{"track_id": 10, "fighter_id": 0, "bbox_xyxy": [40, 20, 240, 400]}],
        }
        boxes = _boxes_for_time(tracks, {"fighters": []}, 1.0, 10.0)
        self.assertEqual(set(boxes), {0, 1})

    def test_qwen_collapses_identical_boundary_windows_and_samples_timeline(self) -> None:
        rows = [
            {"event_id": f"edge_{index}", "actor_id": 0, "peak_sec": peak, "proposal_confidence": 0.8}
            for index, peak in enumerate((0.05, 0.20, 0.35))
        ]
        tasks = build_scan_tasks(rows, 10.0, 2, 3.0, 1.5, "candidates")
        self.assertEqual(len(tasks), 1)
        sampled = sample_tasks_evenly([{"index": index} for index in range(20)], 5)
        self.assertEqual([item["index"] for item in sampled], [0, 4, 9, 14, 19])

    def test_qwen_duplicate_ignores_source_pose_effector_and_visual_target_wins(self) -> None:
        schema = json.loads((PIPELINE_ROOT / "classes.json").read_text(encoding="utf-8"))
        qwen = [{
            "event_id": f"qwen_{index}", "event_type": "action", "actor_id": 0, "target_id": 1,
            "start_sec": 1.0, "peak_sec": 1.3, "end_sec": 1.6, "technique": "jab",
            "anatomical_side": "left", "effector_limb": "hand", "effector_id": "left_hand",
            "pose_effector_id": pose_effector, "stance_at_start": "orthodox", "stance_role": "lead",
            "target_zone": "head", "outcome": "attempted", "contact_surface": "fist",
            "visibility": "visible", "proposal_confidence": 0.8, "attribute_confidence": 0.8,
            "proposal_branch": "qwen_actions", "provenance": {"task_id": f"task_{index}"},
        } for index, pose_effector in enumerate(("left_hand", "right_leg"))]
        pose = {
            **qwen[0], "event_id": "pose", "technique": "unknown_action",
            "proposal_branch": "pose_attributes", "target_zone": "general_leg",
            "proposal_confidence": 0.99, "provenance": {"task_id": ""},
        }
        fused = fuse([*qwen, pose], schema)
        classified = [row for row in fused if row["technique"] == "jab"]
        self.assertEqual(len(classified), 1)
        self.assertEqual(classified[0]["target_zone"], "head")

    def test_qwen_repairs_safe_schema_aliases_and_missing_categories(self) -> None:
        schema = json.loads((PIPELINE_ROOT / "classes.json").read_text(encoding="utf-8"))
        payload = {
            "contains_action": True,
            "window_summary": "The actor lands a visible straight punch to the face.",
            "events": {
                "start_offset_sec": 0.2, "peak_offset_sec": 0.4, "end_offset_sec": 0.7,
                "technique": "cross", "confidence": 0.8,
                "anatomical_side": "R", "effector_limb": "arm",
                "target_zone": "face", "outcome": "hit", "contact_surface": "knuckles",
                "visibility": "clear", "uncertainty_flags": [],
                "classification_reason": "The right arm extends straight toward the face.",
                "boundary_reason": "Extension onset through retraction.",
                "visual_evidence": ["right arm extends"],
            },
            "no_action_confidence": 0.0, "no_action_reason": "",
        }
        validate_vlm_payload(payload, 2.0, set(schema["trainable_event_classes"]), schema)
        event = payload["events"][0]
        self.assertEqual(event["anatomical_side"], "right")
        self.assertEqual(event["effector_limb"], "hand")
        self.assertEqual(event["target_zone"], "head")
        self.assertEqual(event["outcome"], "clean_contact")
        self.assertEqual(event["stance_at_start"], "unknown")
        self.assertEqual(event["technique_candidates"][0]["technique"], "cross")

    def test_qwen_repairs_only_unmistakable_absolute_window_times(self) -> None:
        payload = {"events": [{
            "start_offset_sec": 18.4, "peak_offset_sec": 18.7, "end_offset_sec": 19.0,
        }]}
        repairs = repair_event_boundaries(payload, {"start_sec": 18.2, "end_sec": 21.2})
        self.assertEqual(repairs, ["events[0].boundaries:absolute_to_relative"])
        self.assertAlmostEqual(payload["events"][0]["start_offset_sec"], 0.2)
        relative = {"events": [{
            "start_offset_sec": 0.2, "peak_offset_sec": 0.5, "end_offset_sec": 0.8,
        }]}
        self.assertEqual(
            repair_event_boundaries(relative, {"start_sec": 18.2, "end_sec": 21.2}),
            [],
        )

    def test_review_prefers_named_actions_and_keeps_unresolved_separate(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            (project / "proposals").mkdir()
            write_jsonl(project / "proposals" / "fused_proposals.jsonl", [{"technique": "unknown_action"}])
            write_jsonl(project / "proposals" / "classified_actions.jsonl", [{"technique": "jab"}])
            self.assertEqual(_select_proposal_path(project).name, "classified_actions.jsonl")

    def test_short_pose_gap_is_interpolated(self) -> None:
        data, _, mapping = self.make_motion_data()
        keep = ~((data["track_ids"] == 10) & np.isin(data["frame_indices"], [10, 11, 12]))
        sparse = {key: value[keep] for key, value in data.items()}
        timelines, report = build_fighter_timelines(sparse, mapping, 2, 30.0, max_gap_frames=6, smoothing_window=5)
        self.assertGreaterEqual(report["interpolated_frames_by_fighter"][0], 3)
        self.assertTrue(np.all(np.max(timelines[0]["scores"][10:13], axis=1) > 0))

    def test_fighter_map_segments(self) -> None:
        mapping = {
            "fighters": [
                {"fighter_id": 0, "track_segments": [
                    {"track_id": 2, "start_sec": 0, "end_sec": 4.9},
                    {"track_id": 7, "start_sec": 5.0, "end_sec": 10.0},
                ]}
            ]
        }
        self.assertEqual(raw_track_for_fighter(mapping, 0, 1.0), 2)
        self.assertEqual(raw_track_for_fighter(mapping, 0, 8.0), 7)

    def test_validator_accepts_reviewed_action(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            (project / "annotations").mkdir()
            write_json(project / "manifest.json", {
                "proxy_video": {"duration_sec": 10.0}, "paths": {}, "video_id": "test"
            })
            write_json(project / "annotations" / "classes.json", json.loads((PIPELINE_ROOT / "classes.json").read_text(encoding="utf-8")))
            write_jsonl(project / "annotations" / "events.jsonl", [
                {
                    "event_id": "review", "event_type": "review_range", "actor_id": -1,
                    "target_id": -1, "start_sec": 0.0, "peak_sec": 5.0, "end_sec": 10.0,
                    "label": "reviewed", "review_status": "verified",
                },
                {
                    "event_id": "action", "event_type": "action", "actor_id": 0,
                    "target_id": 1, "start_sec": 2.0, "peak_sec": 2.3, "end_sec": 2.7,
                    "label": "jab", "side": "left", "target_zone": "head",
                    "outcome": "blocked", "review_status": "verified",
                },
            ])
            errors, _, report = validate(project, project / "annotations" / "events.jsonl", True, False)
            self.assertEqual(errors, [])
            self.assertEqual(report["verified_actions"], 1)

    def test_validator_accepts_rejected_unknown_motion_without_training_label(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            (project / "annotations").mkdir()
            (project / "qa").mkdir()
            write_json(project / "manifest.json", {"proxy_video": {"duration_sec": 2.0}, "paths": {}, "video_id": "test"})
            write_json(project / "annotations" / "classes.json", json.loads((PIPELINE_ROOT / "classes.json").read_text(encoding="utf-8")))
            write_jsonl(project / "annotations" / "events.jsonl", [
                {"event_id": "review", "event_type": "review_range", "start_sec": 0.0, "peak_sec": 1.0, "end_sec": 2.0, "label": "reviewed", "review_status": "verified"},
                {"event_id": "noise", "event_type": "action", "actor_id": 0, "target_id": 1, "start_sec": 0.5, "peak_sec": 0.6, "end_sec": 0.8, "label": "unknown_action", "review_status": "rejected"},
            ])
            errors, _, report = validate(project, project / "annotations" / "events.jsonl", True, False)
            self.assertEqual(errors, [])
            self.assertEqual(report["verified_actions"], 0)

    def test_posec3d_actor_is_person_zero(self) -> None:
        pose_data = {
            "keypoints": np.stack([
                np.full((17, 2), 1.0, dtype=np.float32),
                np.full((17, 2), 2.0, dtype=np.float32),
            ]),
            "keypoint_scores": np.ones((2, 17), dtype=np.float32),
        }
        mapping = {"fighters": [
            {"fighter_id": 0, "track_segments": [{"track_id": 10, "start_sec": 0, "end_sec": 1}]},
            {"fighter_id": 1, "track_segments": [{"track_id": 11, "start_sec": 0, "end_sec": 1}]},
        ]}
        annotation = make_annotation(
            "sample", 0.0, 0.0, 1, 0, 4, 30.0, 1280, 720,
            {(0, 10): 0, (0, 11): 1}, pose_data, mapping,
        )
        self.assertTrue(np.all(annotation["keypoint"][0, 0] == 2.0))
        self.assertTrue(np.all(annotation["keypoint"][1, 0] == 1.0))

    def test_proposal_and_export_scripts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            self.make_synthetic_project(project)
            with patch.object(sys, "argv", ["propose_actions.py", "--project", str(project)]):
                self.assertEqual(propose_actions_main(), 0)
            self.assertTrue((project / "proposals" / "action_proposals.jsonl").is_file())
            self.assertGreater(len(read_jsonl(project / "proposals" / "action_proposals.jsonl")), 0)
            write_jsonl(project / "annotations" / "events.jsonl", [
                {
                    "event_id": "review", "event_type": "review_range", "actor_id": -1,
                    "target_id": -1, "start_sec": 0.0, "peak_sec": 1.0, "end_sec": 2.0,
                    "label": "reviewed", "review_status": "verified",
                },
                {
                    "event_id": "jab", "event_type": "action", "actor_id": 0,
                    "target_id": 1, "start_sec": 0.5, "peak_sec": 0.8, "end_sec": 1.1,
                    "label": "jab", "side": "left", "target_zone": "head",
                    "outcome": "blocked", "review_status": "verified",
                },
            ])
            with patch.object(sys, "argv", ["export_posec3d.py", "--project", str(project)]):
                self.assertEqual(export_posec3d_main(), 0)
            with patch.object(sys, "argv", ["export_tridet.py", "--project", str(project)]):
                self.assertEqual(export_tridet_main(), 0)
            self.assertTrue((project / "exports" / "posec3d" / "posec3d_annotations.pkl").is_file())
            self.assertTrue((project / "exports" / "tridet" / "annotations.json").is_file())
            tridet = json.loads((project / "exports" / "tridet" / "annotations.json").read_text(encoding="utf-8"))
            annotation = tridet["database"]["test__fighter0"]["annotations"][0]
            self.assertEqual(annotation["label_id"], tridet["label_to_id"]["jab"])
            self.assertEqual(tridet["database"]["test__fighter0"]["fps"], 10.0)
            self.assertTrue((project / "qa" / "posec3d_contract_report.json").is_file())
            self.assertTrue((project / "qa" / "tridet_contract_report.json").is_file())

    def test_pose_diagnostics_ignore_stale_empty_qwen_run(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            self.make_synthetic_project(project)
            (project / "proposals" / "raw" / "qwen").mkdir(parents=True)
            write_json(project / "proposals" / "raw" / "qwen" / "summary.json", {
                "tasks": 10, "events": 0, "failures": 0,
            })
            write_jsonl(project / "proposals" / "fused_proposals.jsonl", [{
                "event_id": "motion", "actor_id": 0, "target_id": 1,
                "start_sec": 1.6, "peak_sec": 1.8, "end_sec": 1.9,
                "technique": "unknown_action", "branch_evidence": [],
            }])
            pose_report = build_report(project, "pose")
            self.assertTrue(pose_report["ok"])
            self.assertTrue(pose_report["qwen"]["ignored_stale_summary_in_pose_mode"])
            hybrid_report = build_report(project, "hybrid")
            self.assertFalse(hybrid_report["ok"])
            self.assertIn("Qwen processed windows but produced zero normalized action events", hybrid_report["critical_failures"])

    def test_tridet_splits_streams_around_ignored_time(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            self.make_synthetic_project(project)
            write_jsonl(project / "annotations" / "events.jsonl", [
                {"event_id": "review", "event_type": "review_range", "start_sec": 0.0, "peak_sec": 1.0, "end_sec": 2.0, "label": "reviewed", "review_status": "verified"},
                {"event_id": "cut", "event_type": "ignore", "start_sec": 0.2, "peak_sec": 0.3, "end_sec": 0.4, "label": "camera_cut", "review_status": "verified"},
                {"event_id": "jab", "event_type": "action", "actor_id": 0, "target_id": 1, "start_sec": 0.5, "peak_sec": 0.7, "end_sec": 0.9, "label": "jab", "side": "left", "target_zone": "head", "outcome": "blocked", "review_status": "verified"},
            ])
            with patch.object(sys, "argv", ["export_posec3d.py", "--project", str(project)]):
                self.assertEqual(export_posec3d_main(), 0)
            with patch.object(sys, "argv", ["export_tridet.py", "--project", str(project)]):
                self.assertEqual(export_tridet_main(), 0)
            metadata = read_jsonl(project / "exports" / "posec3d" / "sample_metadata.jsonl")
            self.assertEqual(metadata[0]["clip_start_sec"], 0.4)
            payload = json.loads((project / "exports" / "tridet" / "annotations.json").read_text(encoding="utf-8"))
            self.assertEqual(len(payload["database"]), 4)
            stream = payload["database"]["test__fighter0__part001"]
            self.assertEqual(stream["source_start_sec"], 0.4)
            self.assertEqual(stream["annotations"][0]["source_segment"], [0.5, 0.9])
            self.assertAlmostEqual(stream["annotations"][0]["segment"][0], 0.1)
            self.assertEqual(payload["metadata"]["ignored_ranges"], [[0.2, 0.4]])

    def test_structured_vlm_to_human_review_to_both_training_exports(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            self.make_synthetic_project(project)
            schema = json.loads((PIPELINE_ROOT / "classes.json").read_text(encoding="utf-8"))
            payload = {
                "contains_action": True,
                "window_summary": "Fighter 0 extends the left lead hand toward the head.",
                "events": [{
                    "start_offset_sec": 0.5, "peak_offset_sec": 0.7, "end_offset_sec": 0.9,
                    "technique": "jab", "technique_candidates": [{"technique": "jab", "confidence": 0.92}],
                    "anatomical_side": "left", "effector_limb": "hand", "stance_at_start": "orthodox",
                    "stance_role": "lead", "target_zone": "head", "outcome": "attempted",
                    "contact_surface": "fist", "visibility": "visible", "confidence": 0.92,
                    "uncertainty_flags": [], "classification_reason": "Lead wrist travels straight toward the head.",
                    "boundary_reason": "Extension onset to completed retraction.",
                    "visual_evidence": ["left wrist advances", "left elbow extends"],
                }],
                "no_action_confidence": 0.0, "no_action_reason": "",
            }
            validate_vlm_payload(payload, 2.0, set(schema["primary_action_classes"]), schema)
            task = {"task_id": "replay_1", "kind": "candidate", "actor_id": 0, "start_sec": 0.0, "end_sec": 2.0, "source": None}
            qwen_events = normalize_events(payload, task, {"video_id": "test", "proxy_video": {"fps": 10.0}}, schema)
            fused = fuse(qwen_events, schema)
            self.assertEqual(fused[0]["technique"], "jab")
            self.assertEqual(fused[0]["branch_evidence"][0]["classification_reason"], payload["events"][0]["classification_reason"])
            reviewed = dict(fused[0], event_id="reviewed_jab", review_status="verified", annotator="unit_test")
            write_jsonl(project / "annotations" / "events.jsonl", [
                {"event_id": "review", "event_type": "review_range", "start_sec": 0.0, "peak_sec": 1.0, "end_sec": 2.0, "label": "reviewed", "review_status": "verified"},
                reviewed,
            ])
            with patch.object(sys, "argv", ["export_posec3d.py", "--project", str(project)]):
                self.assertEqual(export_posec3d_main(), 0)
            with patch.object(sys, "argv", ["export_tridet.py", "--project", str(project)]):
                self.assertEqual(export_tridet_main(), 0)
            with (project / "exports" / "posec3d" / "posec3d_annotations.pkl").open("rb") as handle:
                import pickle
                pose_payload = pickle.load(handle)
            self.assertEqual(pose_payload["annotations"][0]["event_start_frame"], 5)
            tridet = json.loads((project / "exports" / "tridet" / "annotations.json").read_text(encoding="utf-8"))
            tri_event = tridet["database"]["test__fighter0"]["annotations"][0]
            self.assertEqual(tri_event["segment_frames"], [5, 9])
            self.assertEqual(tri_event["label_id"], tridet["label_to_id"]["jab"])

    def test_action_certification_reopens_structured_qwen_audit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            self.make_synthetic_project(project)
            (project / "proposals" / "branches").mkdir(parents=True, exist_ok=True)
            (project / "proposals" / "raw" / "qwen").mkdir(parents=True, exist_ok=True)
            action_payload = {
                "contains_action": True,
                "window_summary": "Fighter 0 throws one lead jab.",
                "events": [{
                    "start_offset_sec": 0.5, "peak_offset_sec": 0.7, "end_offset_sec": 0.9,
                    "technique": "jab", "technique_candidates": [{"technique": "jab", "confidence": 0.9}],
                    "anatomical_side": "left", "effector_limb": "hand", "stance_at_start": "orthodox",
                    "stance_role": "lead", "target_zone": "head", "outcome": "attempted",
                    "contact_surface": "fist", "visibility": "visible", "confidence": 0.9,
                    "uncertainty_flags": [], "classification_reason": "The left wrist extends toward the head.",
                    "boundary_reason": "Extension onset through retraction.", "visual_evidence": ["left elbow extends"],
                }],
                "no_action_confidence": 0.0, "no_action_reason": "",
            }
            no_action_payload = {
                "contains_action": False, "window_summary": "Fighter 1 holds guard.", "events": [],
                "no_action_confidence": 0.9, "no_action_reason": "No committed action is visible.",
            }
            assessments = [
                {"task_id": "actor0", "actor_id": 0, "start_sec": 0.0, "end_sec": 2.0, "status": "action", "raw_record": "proposals/raw/qwen/actor0.json"},
                {"task_id": "actor1", "actor_id": 1, "start_sec": 0.0, "end_sec": 2.0, "status": "no_action", "raw_record": "proposals/raw/qwen/actor1.json"},
            ]
            write_jsonl(project / "proposals" / "branches" / "qwen_window_assessments.jsonl", assessments)
            write_json(project / "proposals" / "raw" / "qwen" / "actor0.json", {"parsed": action_payload})
            write_json(project / "proposals" / "raw" / "qwen" / "actor1.json", {"parsed": no_action_payload})
            write_json(project / "proposals" / "raw" / "qwen" / "summary.json", {
                "tasks": 2, "events": 1, "failures": 0, "failed_windows": 0,
                "action_windows": 1, "no_action_windows": 1, "scan_mode": "hybrid",
                "window_assessments": str(project / "proposals" / "branches" / "qwen_window_assessments.jsonl"),
            })
            classified = {
                "event_id": "fused_1", "event_type": "action", "actor_id": 0, "target_id": 1,
                "start_sec": 0.5, "peak_sec": 0.7, "end_sec": 0.9, "technique": "jab",
                "anatomical_side": "left", "effector_limb": "hand", "stance_at_start": "orthodox",
                "stance_role": "lead", "target_zone": "head", "outcome": "attempted",
                "contact_surface": "fist", "visibility": "visible", "review_status": "proposed",
                "proposal_confidence": 0.9, "branch_evidence": [{"branch": "qwen_actions", "technique": "jab"}],
            }
            write_jsonl(project / "proposals" / "fused_proposals.jsonl", [classified])
            write_jsonl(project / "proposals" / "classified_actions.jsonl", [classified])
            report = certify(project, "actions")
            self.assertTrue(report["passed"], report["failed_gates"])
            write_json(project / "proposals" / "raw" / "qwen" / "actor1.json", {"parsed": {"contains_action": False, "events": []}})
            failed = certify(project, "actions")
            self.assertFalse(failed["passed"])
            self.assertIn("qwen_structured_outputs_valid", failed["failed_gates"])

    def test_pilot_metrics_require_temporal_match_and_use_proxy_fps(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary)
            self.make_synthetic_project(project)
            truth = {
                "event_id": "jab", "event_type": "action", "actor_id": 0, "target_id": 1,
                "start_sec": 0.5, "peak_sec": 0.7, "end_sec": 0.9, "label": "jab",
                "anatomical_side": "left", "effector_limb": "hand", "stance_at_start": "orthodox",
                "stance_role": "lead", "target_zone": "head", "outcome": "attempted",
                "contact_surface": "fist", "visibility": "visible", "review_status": "verified",
            }
            write_jsonl(project / "annotations" / "events.jsonl", [
                {"event_id": "review", "event_type": "review_range", "start_sec": 0.0, "peak_sec": 1.0, "end_sec": 2.0, "label": "reviewed", "review_status": "verified"},
                truth,
            ])
            wrong_time = {**truth, "event_id": "proposal", "start_sec": 1.5, "peak_sec": 1.7, "end_sec": 1.9, "review_status": "proposed"}
            write_jsonl(project / "proposals" / "fused_proposals.jsonl", [wrong_time])
            missed = evaluate_project(project)
            self.assertEqual(missed["metrics"]["proposal_recall_tiou_0.3"], 0.0)
            self.assertEqual(missed["metrics"]["top3_technique_recall"], 0.0)
            matched = {**truth, "event_id": "proposal", "peak_sec": 0.8, "review_status": "proposed"}
            write_jsonl(project / "proposals" / "fused_proposals.jsonl", [matched])
            report = evaluate_project(project)
            self.assertAlmostEqual(report["metrics"]["median_peak_error_frames"], 1.0)
            self.assertEqual(report["metrics"]["proxy_fps"], 10.0)


if __name__ == "__main__":
    unittest.main()
