import sys
import unittest
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from camera import InspectionCamera
from inference import InspectionDetector
from meter_inspection import HP_TO_MCB, InspectionConfig, inspect_panel
from ocr import (
    OCREngine,
    estimate_sticker_angle_deg,
    parse_mcb_rating,
    parse_sticker_ratings,
)


def _make_det(cls_name, box, conf=0.90):
    return {
        "class_id": 0,
        "class_name": cls_name,
        "confidence": conf,
        "box": box,
    }


def _valid_upright_detections():
    return [
        _make_det("meter", (170, 140, 365, 370), 0.94),
        _make_det("mcb", (395, 175, 475, 335), 0.90),
        _make_det("sticker", (470, 330, 750, 480), 0.92),
        _make_det("green_switch", (535, 495, 635, 600), 0.91),
        _make_det("red_switch", (655, 490, 760, 595), 0.90),
        _make_det("screw", (745, 15, 770, 40), 0.88),    # top-right
        _make_det("screw", (810, 605, 835, 630), 0.85),  # bottom-right
    ]


class FakeDetector:
    def __init__(self, detections):
        self._detections = detections

    def detect(self, frame, conf_threshold=0.25):
        filtered = [d for d in self._detections if d["confidence"] >= conf_threshold]
        return {
            "detections": filtered,
            "counts": {},
            "inference_ms": 10.0,
            "total_ms": 12.0,
        }


class FakeOCR:
    def __init__(self, sticker_res, mcb_res):
        self._sticker_res = sticker_res
        self._mcb_res = mcb_res

    def read_sticker(self, frame, box, **kwargs):
        return dict(self._sticker_res)

    def read_mcb(self, frame, box, **kwargs):
        return dict(self._mcb_res)


def _ok_sticker(hp=2.0, kw=1.5, conf=0.95, match_type="EXACT", correction=None):
    return {
        "status": "ok",
        "match_type": match_type,
        "hp": hp,
        "raw_hp": str(hp),
        "kw": kw,
        "raw_kw": str(kw),
        "correction": correction,
        "confidence": conf,
        "raw_text": [f"HP / KW : {hp} / {kw}"],
        "raw_lines": [(f"HP / KW : {hp} / {kw}", conf)],
        "reason": None,
        "latency_ms": 50.0,
        "crop": np.zeros((20, 40, 3), dtype=np.uint8),
        "processed_crop": np.zeros((40, 80, 3), dtype=np.uint8),
    }


def _ok_mcb(rating="C25", conf=0.98, match_type="EXACT", correction=None):
    return {
        "status": "ok",
        "match_type": match_type,
        "rating": rating,
        "raw_rating": rating,
        "correction": correction,
        "confidence": conf,
        "raw_text": [rating],
        "raw_lines": [(rating, conf)],
        "reason": None,
        "latency_ms": 30.0,
        "crop": np.zeros((40, 20, 3), dtype=np.uint8),
        "processed_crop": np.zeros((80, 40, 3), dtype=np.uint8),
    }


class TestDomainOCR(unittest.TestCase):
    def test_sticker_regression_cases(self):
        cases = [
            ("HP/KW:2011.5", 2.0, "CORRECTED"),
            ("HP/KW:20115", 2.0, "CORRECTED"),
            ("HP/KW:2.011.5", 2.0, "CORRECTED"),
            ("HP/KW:20/15", 2.0, "CORRECTED"),
            ("HP/KW:075", 0.75, "CORRECTED"),
            ("HP/KW:05", 0.5, "CORRECTED"),
            ("HP/KW:15", 1.5, "CORRECTED"),
            ("HP/KW:30", 3.0, "CORRECTED"),
        ]
        for text, expected_hp, expected_type in cases:
            res = parse_sticker_ratings([(text, 0.94)])
            self.assertEqual(res["status"], "ok", msg=text)
            self.assertEqual(res["hp"], expected_hp, msg=text)
            self.assertEqual(res["match_type"], expected_type, msg=text)

    def test_sticker_unsupported_numbers_not_coerced_by_first_digit(self):
        for text in ("HP/KW:2.4", "HP/KW:25", "HP/KW:200", "HP/KW:5.0"):
            res = parse_sticker_ratings([(text, 0.95)])
            self.assertEqual(res["status"], "unknown", msg=text)
            self.assertEqual(res["match_type"], "UNKNOWN", msg=text)

    def test_sticker_exact_and_missing_decimal_normalizations(self):
        for text, expected_hp, expected_type in [
            ("HP / KW : 0.5 / 0.37", 0.5, "EXACT"),
            ("hp/kw: 05 / 0.37", 0.5, "CORRECTED"),
            ("HP / KW : 0,75 / 0,55", 0.75, "CORRECTED"),
            ("HP / KW : 075 / 055", 0.75, "CORRECTED"),
            ("HP / KW : 15 / 11", 1.5, "CORRECTED"),
            ("HPIKW:20/15", 2.0, "CORRECTED"),
            ("HP / KW : 3 / 2.2", 3.0, "CORRECTED"),
            ("HP / KW : 30 / 22", 3.0, "CORRECTED"),
        ]:
            res = parse_sticker_ratings([(text, 0.94)])
            self.assertEqual(res["status"], "ok", msg=text)
            self.assertEqual(res["hp"], expected_hp, msg=text)
            self.assertEqual(res["match_type"], expected_type, msg=text)

    def test_sticker_misplaced_decimal_20_0_with_kw_context(self):
        res_with_kw = parse_sticker_ratings([("HP / KW : 20.0 / 1.5", 0.95)])
        self.assertEqual(res_with_kw["status"], "ok")
        self.assertEqual(res_with_kw["hp"], 2.0)
        self.assertEqual(res_with_kw["match_type"], "CORRECTED")

        # Without supporting kW evidence, 20.0 must NOT be guessed as 2.0
        res_without_kw = parse_sticker_ratings([("HP : 20.0", 0.95)])
        self.assertNotEqual(res_without_kw["status"], "ok")
        self.assertEqual(res_without_kw["match_type"], "UNCERTAIN")

    def test_sticker_does_not_round_arbitrary_numbers_or_use_voltage(self):
        res_unknown = parse_sticker_ratings([("HP / KW : 2.4 / 1.8", 0.95)])
        self.assertEqual(res_unknown["status"], "unknown")
        self.assertEqual(res_unknown["match_type"], "UNKNOWN")

        res_voltage_only = parse_sticker_ratings([("Control Panel-100mm (4\")", 0.95), ("Voltage: 220V", 0.96), ("KW : 1.5", 0.95)])
        self.assertEqual(res_voltage_only["status"], "unreadable")
        self.assertIsNone(res_voltage_only["hp"])

    def test_sticker_split_tokens_across_lines(self):
        res = parse_sticker_ratings([("HP / KW :", 0.92), ("0.75 / 0.55", 0.91)])
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["hp"], 0.75)
        self.assertEqual(res["kw"], 0.55)

    def test_mcb_char_substitutions_and_spacing(self):
        for raw, expected_rating, expected_type in [
            ("C25", "C25", "EXACT"),
            ("C 25", "C25", "CORRECTED"),
            ("C2S", "C25", "CORRECTED"),
            ("C1O", "C10", "CORRECTED"),
            ("C 16", "C16", "CORRECTED"),
            ("C 6", "C6", "CORRECTED"),
        ]:
            res = parse_mcb_rating([("N85PC25", 0.70), (raw, 0.95)])
            self.assertEqual(res["status"], "ok", msg=raw)
            self.assertEqual(res["rating"], expected_rating, msg=raw)
            self.assertEqual(res["match_type"], expected_type, msg=raw)

    def test_mcb_ambiguous_candidates_return_uncertain(self):
        res = parse_mcb_rating([("C16", 0.90), ("C25", 0.88)])
        self.assertEqual(res["status"], "uncertain")
        self.assertEqual(res["match_type"], "UNCERTAIN")
        self.assertIsNone(res["rating"])

    def test_mcb_unsupported_rating_returns_unknown(self):
        res = parse_mcb_rating([("C32", 0.96)])
        self.assertEqual(res["status"], "unknown")
        self.assertEqual(res["match_type"], "UNKNOWN")


class TestInspectionLogic(unittest.TestCase):
    def setUp(self):
        self.blank_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    def test_correct_assembly_and_corrected_ocr_passes(self):
        res = inspect_panel(
            self.blank_frame,
            FakeDetector(_valid_upright_detections()),
            FakeOCR(
                _ok_sticker(2.0, 1.5, match_type="CORRECTED", correction="20 -> 2.0"),
                _ok_mcb("C25", match_type="CORRECTED", correction="C2S -> C25"),
            ),
        )
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["sticker_match_type"], "CORRECTED")
        self.assertEqual(res["mcb_match_type"], "CORRECTED")
        self.assertEqual(res["sticker_correction"], "20 -> 2.0")
        self.assertEqual(res["mcb_correction"], "C2S -> C25")

    def test_rotated_90_ccw_assembly_passes(self):
        dets = [
            _make_det("meter", (558, 0, 780, 185), 0.92),
            _make_det("mcb", (591, 217, 735, 293), 0.89),
            _make_det("sticker", (445, 285, 594, 538), 0.87),
            _make_det("green_switch", (341, 336, 435, 432), 0.91),
            _make_det("red_switch", (348, 450, 446, 552), 0.92),
            _make_det("screw", (849, 537, 876, 566), 0.83),
            _make_det("screw", (302, 584, 328, 610), 0.60),
        ]
        res = inspect_panel(
            self.blank_frame,
            FakeDetector(dets),
            FakeOCR(_ok_sticker(2.0, 1.5), _ok_mcb("C25")),
        )
        self.assertEqual(res["status"], "PASS")

    def test_overlapping_screw_and_hole_both_plausible_returns_review(self):
        dets = _valid_upright_detections()
        # Add an overlapping hole at the same bottom-right screw location with comparable confidence
        dets.append(_make_det("hole", (809, 604, 836, 631), 0.72))
        res = inspect_panel(
            self.blank_frame,
            FakeDetector(dets),
            FakeOCR(_ok_sticker(2.0, 1.5), _ok_mcb("C25")),
        )
        self.assertEqual(res["status"], "REVIEW")
        self.assertEqual(res["component_counts"]["hole"], 0)
        self.assertEqual(res["component_counts"]["screw"], 1)
        self.assertEqual(len(res["screw_hole_conflicts"]["ambiguous_locations"]), 1)
        self.assertTrue(any("Ambiguous screw/hole" in r for r in res["review_reasons"]))

    def test_overlapping_screw_and_hole_dominant_hole_fails(self):
        dets = [d for d in _valid_upright_detections() if d["box"] != (810, 605, 835, 630)]
        # Strong hole + weak false-positive screw at bottom-right -> confirmed FAIL
        dets.append(_make_det("hole", (809, 604, 836, 631), 0.86))
        dets.append(_make_det("screw", (810, 605, 835, 630), 0.28))
        res = inspect_panel(
            self.blank_frame,
            FakeDetector(dets),
            FakeOCR(_ok_sticker(2.0, 1.5), _ok_mcb("C25")),
        )
        self.assertEqual(res["status"], "FAIL")
        self.assertEqual(res["component_counts"]["hole"], 1)
        self.assertEqual(res["component_counts"]["screw"], 1)

    def test_overlapping_screw_and_hole_dominant_screw_087_vs_047_passes(self):
        dets = _valid_upright_detections()
        # screw=0.87 vs overlapping hole=0.47 -> winner >= 0.65 and margin=0.40 >= 0.25 -> resolves to screw
        dets = [d for d in dets if d["box"] != (810, 605, 835, 630)]
        dets.append(_make_det("screw", (810, 605, 835, 630), 0.87))
        dets.append(_make_det("hole", (809, 604, 836, 631), 0.47))
        res = inspect_panel(
            self.blank_frame,
            FakeDetector(dets),
            FakeOCR(_ok_sticker(2.0, 1.5), _ok_mcb("C25")),
        )
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["component_counts"]["screw"], 2)
        self.assertEqual(res["component_counts"]["hole"], 0)

    def test_overlapping_screw_and_hole_below_winner_threshold_returns_review(self):
        dets = [d for d in _valid_upright_detections() if d["box"] != (810, 605, 835, 630)]
        # Margin >= 0.25 (0.30) but winner_conf=0.60 < 0.65 -> retain REVIEW
        dets.append(_make_det("screw", (810, 605, 835, 630), 0.60))
        dets.append(_make_det("hole", (809, 604, 836, 631), 0.30))
        res = inspect_panel(
            self.blank_frame,
            FakeDetector(dets),
            FakeOCR(_ok_sticker(2.0, 1.5), _ok_mcb("C25")),
        )
        self.assertEqual(res["status"], "REVIEW")
        self.assertEqual(len(res["screw_hole_conflicts"]["ambiguous_locations"]), 1)

    def test_missing_screw_and_empty_hole_fails(self):
        dets = [d for d in _valid_upright_detections() if d["class_name"] != "screw"]
        dets.append(_make_det("screw", (745, 15, 770, 40), 0.88))
        dets.append(_make_det("hole", (810, 605, 835, 630), 0.85))
        res = inspect_panel(
            self.blank_frame,
            FakeDetector(dets),
            FakeOCR(_ok_sticker(2.0, 1.5), _ok_mcb("C25")),
        )
        self.assertEqual(res["status"], "FAIL")
        self.assertTrue(any("Missing screw" in r for r in res["failure_reasons"]))
        self.assertTrue(any("Empty screw hole" in r for r in res["failure_reasons"]))

    def test_wrong_screw_positions_with_count_2_fails(self):
        dets = [d for d in _valid_upright_detections() if d["class_name"] != "screw"]
        dets.append(_make_det("screw", (745, 15, 770, 40), 0.88))
        dets.append(_make_det("screw", (780, 25, 805, 50), 0.86))
        res = inspect_panel(
            self.blank_frame,
            FakeDetector(dets),
            FakeOCR(_ok_sticker(2.0, 1.5), _ok_mcb("C25")),
        )
        self.assertEqual(res["status"], "FAIL")
        self.assertFalse(res["screw_position_check"]["passed"])

    def test_swapped_switches_fails(self):
        dets = [
            d for d in _valid_upright_detections()
            if d["class_name"] not in ("green_switch", "red_switch")
        ]
        dets.append(_make_det("red_switch", (535, 495, 635, 600), 0.91))
        dets.append(_make_det("green_switch", (655, 490, 760, 595), 0.90))
        res = inspect_panel(
            self.blank_frame,
            FakeDetector(dets),
            FakeOCR(_ok_sticker(2.0, 1.5), _ok_mcb("C25")),
        )
        self.assertEqual(res["status"], "FAIL")
        self.assertTrue(any("Swapped switch orientation" in r for r in res["failure_reasons"]))

    def test_wrong_mcb_rating_fails(self):
        res = inspect_panel(
            self.blank_frame,
            FakeDetector(_valid_upright_detections()),
            FakeOCR(_ok_sticker(2.0, 1.5), _ok_mcb("C16")),
        )
        self.assertEqual(res["status"], "FAIL")
        self.assertEqual(res["expected_mcb"], "C25")
        self.assertEqual(res["actual_mcb"], "C16")
        self.assertTrue(any("Incorrect MCB rating" in r for r in res["failure_reasons"]))

    def test_unreadable_ocr_returns_review(self):
        unreadable_sticker = {
            "status": "unreadable",
            "match_type": "UNCERTAIN",
            "hp": None,
            "raw_hp": None,
            "kw": None,
            "raw_kw": None,
            "correction": None,
            "confidence": 0.2,
            "raw_text": ["garbled"],
            "raw_lines": [("garbled", 0.2)],
            "reason": "HP rating not found on sticker.",
            "latency_ms": 40.0,
            "crop": np.zeros((20, 40, 3), dtype=np.uint8),
            "processed_crop": np.zeros((40, 80, 3), dtype=np.uint8),
        }
        res = inspect_panel(
            self.blank_frame,
            FakeDetector(_valid_upright_detections()),
            FakeOCR(unreadable_sticker, _ok_mcb("C25")),
        )
        self.assertEqual(res["status"], "REVIEW")
        self.assertTrue(any("Sticker OCR" in r for r in res["review_reasons"]))

    def test_unknown_hp_returns_review(self):
        unknown_sticker = {
            "status": "unknown",
            "match_type": "UNKNOWN",
            "hp": 5.0,
            "raw_hp": "5.0",
            "kw": 3.7,
            "raw_kw": "3.7",
            "correction": None,
            "confidence": 0.95,
            "raw_text": ["HP / KW : 5.0 / 3.7"],
            "raw_lines": [("HP / KW : 5.0 / 3.7", 0.95)],
            "reason": "Unsupported sticker HP rating '5.0'.",
            "latency_ms": 40.0,
            "crop": np.zeros((20, 40, 3), dtype=np.uint8),
            "processed_crop": np.zeros((40, 80, 3), dtype=np.uint8),
        }
        res = inspect_panel(
            self.blank_frame,
            FakeDetector(_valid_upright_detections()),
            FakeOCR(unknown_sticker, _ok_mcb("C25")),
        )
        self.assertEqual(res["status"], "REVIEW")
        self.assertTrue(any("UNKNOWN" in r for r in res["review_reasons"]))

    def test_background_panel_detections_are_ignored(self):
        dets = _valid_upright_detections()
        dets.append(_make_det("screw", (20, 680, 35, 695), 0.75))
        dets.append(_make_det("hole", (1230, 680, 1250, 700), 0.72))
        res = inspect_panel(
            self.blank_frame,
            FakeDetector(dets),
            FakeOCR(_ok_sticker(2.0, 1.5), _ok_mcb("C25")),
        )
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["ignored_background_count"], 2)


class TestRealModelsAndLiveHardware(unittest.TestCase):
    def test_real_image_end_to_end(self):
        base_dir = Path(__file__).resolve().parent
        img_dir = base_dir.parent / "dataset" / "panel_inspection" / "test" / "images"
        candidates = sorted(img_dir.glob("*.jpg")) if img_dir.exists() else []
        if not candidates:
            self.skipTest("Sample image not present in dataset/panel_inspection/test/images")

        preferred = [p for p in candidates if "1454" in p.name]
        img_path = preferred[0] if preferred else candidates[0]

        detector = InspectionDetector(base_dir / "models" / "inspection_v2_fp32.onnx", num_threads=2)
        ocr_engine = OCREngine(num_threads=2)
        frame = cv2.imread(str(img_path))
        res = inspect_panel(frame, detector, ocr_engine, conf_threshold=0.25)

        self.assertIn(res["status"], ("PASS", "FAIL", "REVIEW"))
        self.assertGreaterEqual(len(res["target_detections"]), 1)

    def test_live_webcam_capture_inspection(self):
        try:
            cam = InspectionCamera(source=0, width=1280, height=720, fps=15)
        except RuntimeError:
            self.skipTest("No webcam attached")

        try:
            frame = cam.read()
        finally:
            cam.release()

        self.assertIsNotNone(frame)

        detector = InspectionDetector(Path(__file__).resolve().parent / "models" / "inspection_v2_fp32.onnx", num_threads=2)
        ocr_engine = OCREngine(num_threads=2)
        res = inspect_panel(frame, detector, ocr_engine, conf_threshold=0.25)
        self.assertIn(res["status"], ("PASS", "FAIL", "REVIEW"))

    def test_tilted_20deg_sticker_and_mcb_deskew_ocr(self):
        # Build a high-res synthetic panel with bordered sticker and MCB, then rotate by 20 degrees
        canvas = np.full((720, 1280, 3), 210, dtype=np.uint8)
        # Sticker with dark rectangular border
        cv2.rectangle(canvas, (450, 260), (770, 420), (255, 255, 255), -1)
        cv2.rectangle(canvas, (450, 260), (770, 420), (120, 40, 20), 4)
        cv2.putText(canvas, "C.R.I. PUMPS", (475, 305), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2)
        cv2.putText(canvas, "HP / KW : 2.0 / 1.5", (475, 355), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2)
        cv2.putText(canvas, "Voltage : 220V", (475, 395), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2)

        # MCB face
        cv2.rectangle(canvas, (300, 150), (410, 310), (245, 245, 245), -1)
        cv2.rectangle(canvas, (300, 150), (410, 310), (80, 80, 80), 2)
        cv2.putText(canvas, "C25", (325, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2)

        rot_mat = cv2.getRotationMatrix2D((640, 360), -20.0, 1.0)
        tilted = cv2.warpAffine(canvas, rot_mat, (1280, 720), borderValue=(210, 210, 210))

        def _rot_box(x1, y1, x2, y2):
            pts = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
            tpts = cv2.transform(pts.reshape(-1, 1, 2), rot_mat).reshape(-1, 2)
            return (
                int(np.floor(np.min(tpts[:, 0]))),
                int(np.floor(np.min(tpts[:, 1]))),
                int(np.ceil(np.max(tpts[:, 0]))),
                int(np.ceil(np.max(tpts[:, 1]))),
            )

        sticker_box = _rot_box(450, 260, 770, 420)
        mcb_box = _rot_box(300, 150, 410, 310)

        ocr_engine = OCREngine(num_threads=2)
        sticker_res = ocr_engine.read_sticker(tilted, sticker_box, pad_px=8)
        self.assertGreater(abs(sticker_res["deskew_angle"]), 10.0)
        self.assertEqual(sticker_res["status"], "ok")
        self.assertEqual(sticker_res["hp"], 2.0)
        self.assertIsNotNone(sticker_res.get("deskewed_crop"))

        mcb_res = ocr_engine.read_mcb(
            tilted, mcb_box, pad_px=8, deskew_angle=sticker_res["deskew_angle"]
        )
        self.assertEqual(mcb_res["status"], "ok")
        self.assertEqual(mcb_res["rating"], "C25")
        self.assertIsNotNone(mcb_res.get("deskewed_crop"))


class MockModbus:
    def __init__(self, trigger_sequence, fail_on_float_reg=None):
        self.connected = True
        self.byteorder = 3
        self._triggers = list(trigger_sequence)
        self._idx = 0
        self.fail_on_float_reg = fail_on_float_reg
        self.registers = {}
        self.floats = {}
        self.write_log = []

    def read_register(self, register_address, slave_id=None, **kwargs):
        if self._idx < len(self._triggers):
            val = self._triggers[self._idx]
            self._idx += 1
            return val
        return self._triggers[-1] if self._triggers else None

    def send_register(self, register_address, value, slave_id=1, **kwargs):
        self.registers[(slave_id, register_address)] = value
        self.write_log.append(("reg", slave_id, register_address, value))
        return True

    def send_float(self, register_address, value, slave_id=1, **kwargs):
        if self.fail_on_float_reg is not None and register_address == self.fail_on_float_reg:
            return False
        self.floats[(slave_id, register_address)] = float(value)
        self.write_log.append(("float", slave_id, register_address, float(value)))
        return True


class TestPLCIntegration(unittest.TestCase):
    def setUp(self):
        import main as pi_main
        self.pi_main = pi_main
        self.blank_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    def test_startup_and_toggle_transitions_with_clear_to_pending(self):
        # Sequence: startup=0, unchanged=0, toggle 0->1, unchanged=1, invalid=99, toggle 1->0
        modbus = MockModbus([0, 0, 1, 1, 99, 0])
        # Seed previous PASS values to confirm they are cleared to PENDING on toggle
        for reg in (112, 114, 116, 118):
            modbus.floats[(3, reg)] = self.pi_main.FLAG_PASS

        det = FakeDetector(_valid_upright_detections())
        ocr = FakeOCR(_ok_sticker(2.0, 1.5), _ok_mcb("C25"))
        ctrl = self.pi_main.PLCInspectionController(
            modbus=modbus,
            detector=det,
            ocr_engine=ocr,
            config=self.pi_main.build_inspection_config(),
        )

        # 1. Startup does not trigger inspection
        ctrl.initialize_baseline()
        self.assertEqual(ctrl.last_trigger, 0)
        self.assertEqual(modbus.registers[(3, 120)], self.pi_main.STATUS_IDLE)
        self.assertEqual(modbus.floats[(3, 112)], self.pi_main.FLAG_PASS)

        # 2. Unchanged 0 -> no trigger
        self.assertIsNone(ctrl.poll_once(lambda: self.blank_frame))

        # 3. 0 -> 1 triggers exactly one inspection
        out1 = ctrl.poll_once(lambda: self.blank_frame)
        self.assertIsNotNone(out1)
        res1, _, _ = out1
        self.assertEqual(res1["status"], "PASS")
        self.assertEqual(modbus.registers[(3, 120)], self.pi_main.STATUS_DONE)
        for reg in (112, 114, 116, 118):
            self.assertEqual(modbus.floats[(3, reg)], self.pi_main.FLAG_PASS)

        # Verify PENDING was written before final PASS results
        pending_idx = next(
            i for i, w in enumerate(modbus.write_log)
            if w == ("float", 3, 112, self.pi_main.FLAG_PENDING)
        )
        busy_idx = next(
            i for i, w in enumerate(modbus.write_log)
            if w == ("reg", 3, 120, self.pi_main.STATUS_BUSY)
        )
        done_idx = next(
            i for i, w in enumerate(modbus.write_log)
            if w == ("reg", 3, 120, self.pi_main.STATUS_DONE)
        )
        self.assertLess(busy_idx, pending_idx)
        self.assertLess(pending_idx, done_idx)

        # 4. Unchanged 1 & invalid 99 -> no trigger
        self.assertIsNone(ctrl.poll_once(lambda: self.blank_frame))
        self.assertIsNone(ctrl.poll_once(lambda: self.blank_frame))

        # 5. 1 -> 0 triggers second inspection
        out2 = ctrl.poll_once(lambda: self.blank_frame)
        self.assertIsNotNone(out2)

    def test_four_independent_test_results_on_partial_failure(self):
        # Missing 1 screw -> screw=FAIL, but pushbutton/sticker/mcb remain PASS
        dets = [d for d in _valid_upright_detections() if d["box"] != (810, 605, 835, 630)]
        modbus = MockModbus([0, 1])
        ctrl = self.pi_main.PLCInspectionController(
            modbus=modbus,
            detector=FakeDetector(dets),
            ocr_engine=FakeOCR(_ok_sticker(2.0, 1.5), _ok_mcb("C25")),
            config=self.pi_main.build_inspection_config(),
        )
        ctrl.initialize_baseline()
        res, _, _ = ctrl.poll_once(lambda: self.blank_frame)
        self.assertEqual(res["test_results"]["screw"], "FAIL")
        self.assertEqual(res["test_results"]["pushbutton"], "PASS")
        self.assertEqual(res["test_results"]["sticker"], "PASS")
        self.assertEqual(res["test_results"]["mcb"], "PASS")
        self.assertEqual(modbus.floats[(3, 112)], self.pi_main.FLAG_FAIL)
        self.assertEqual(modbus.floats[(3, 114)], self.pi_main.FLAG_PASS)
        self.assertEqual(modbus.floats[(3, 116)], self.pi_main.FLAG_PASS)
        self.assertEqual(modbus.floats[(3, 118)], self.pi_main.FLAG_PASS)

    def test_camera_and_modbus_errors_set_status_error_and_never_pass(self):
        # Case A: camera returns None -> clears previous PASS to PENDING, sets STATUS_ERROR
        modbus = MockModbus([0, 1])
        modbus.floats[(3, 112)] = self.pi_main.FLAG_PASS
        ctrl = self.pi_main.PLCInspectionController(
            modbus=modbus,
            detector=FakeDetector(_valid_upright_detections()),
            ocr_engine=FakeOCR(_ok_sticker(2.0, 1.5), _ok_mcb("C25")),
            config=self.pi_main.build_inspection_config(),
        )
        ctrl.initialize_baseline()
        res, _, _ = ctrl.poll_once(lambda: None)
        self.assertIsNone(res)
        self.assertEqual(modbus.registers[(3, 120)], self.pi_main.STATUS_ERROR)
        self.assertEqual(modbus.floats[(3, 112)], self.pi_main.FLAG_PENDING)

        # Case B: Modbus write failure on reg 118 -> STATUS_ERROR instead of STATUS_DONE
        modbus_fail = MockModbus([0, 1], fail_on_float_reg=118)
        ctrl_fail = self.pi_main.PLCInspectionController(
            modbus=modbus_fail,
            detector=FakeDetector(_valid_upright_detections()),
            ocr_engine=FakeOCR(_ok_sticker(2.0, 1.5), _ok_mcb("C25")),
            config=self.pi_main.build_inspection_config(),
        )
        ctrl_fail.initialize_baseline()
        ctrl_fail.poll_once(lambda: self.blank_frame)
        self.assertEqual(modbus_fail.registers[(3, 120)], self.pi_main.STATUS_ERROR)

    def test_manual_mode_skips_modbus_and_inspects_on_space(self):
        from unittest import mock

        frames = [self.blank_frame.copy(), self.blank_frame.copy(), self.blank_frame.copy(), self.blank_frame.copy()]

        class StubCam:
            def __init__(self, **kwargs):
                self.released = False

            def read(self):
                return frames.pop(0) if frames else self.blank_frame_fallback()

            def blank_frame_fallback(self):
                return np.zeros((720, 1280, 3), dtype=np.uint8)

            def release(self):
                self.released = True

        # WaitKey sequence: first frame -> SPACE (32), second frame -> 'q' (113)
        with (
            mock.patch.object(self.pi_main, "ModbusMeter", side_effect=AssertionError("Modbus must not initialize in --manual mode")),
            mock.patch.object(self.pi_main, "InspectionCamera", StubCam),
            mock.patch.object(self.pi_main, "InspectionDetector", return_value=FakeDetector(_valid_upright_detections())),
            mock.patch.object(self.pi_main, "OCREngine", return_value=FakeOCR(_ok_sticker(2.0, 1.5), _ok_mcb("C25"))),
            mock.patch.object(self.pi_main.cv2, "imshow"),
            mock.patch.object(self.pi_main.cv2, "destroyAllWindows"),
            mock.patch.object(self.pi_main.cv2, "waitKey", side_effect=[ord(" "), ord("q")]),
            mock.patch.object(sys, "argv", ["main.py", "--manual"]),
        ):
            self.pi_main.main()

    def test_shared_rs485_byteorder_matches_meter_testing(self):
        from shared.rs485 import ModbusMeter
        import serial

        # Instantiate without hardware port (connect fails gracefully), verify config defaults
        m = ModbusMeter(port="COM_NONEXISTENT_TEST", slave_id=6)
        self.assertFalse(m.connected)
        self.assertEqual(m.byteorder, 3)
        self.assertEqual(self.pi_main.MODBUS_BYTEORDER, m.byteorder)
        self.assertEqual(self.pi_main.MODBUS_PARITY, serial.PARITY_EVEN)
        self.assertEqual(self.pi_main.MODBUS_BAUDRATE, 9600)


if __name__ == "__main__":
    unittest.main()
