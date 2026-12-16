import math
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# Default HP -> MCB rating lookup table (unchanged domain mapping)
HP_TO_MCB: Dict[float, str] = {
    0.5: "C6",
    0.75: "C10",
    1.5: "C16",
    2.0: "C25",
    3.0: "C25",
}

EXPECTED_COUNTS: Dict[str, int] = {
    "screw": 2,
    "hole": 0,
    "green_switch": 1,
    "red_switch": 1,
    "mcb": 1,
    "sticker": 1,
    "meter": 1,
}


@dataclass
class InspectionConfig:
    hp_to_mcb: Dict[float, str] = field(default_factory=lambda: dict(HP_TO_MCB))
    expected_counts: Dict[str, int] = field(default_factory=lambda: dict(EXPECTED_COUNTS))
    review_confidence_threshold: float = 0.45
    min_ocr_confidence: float = 0.50
    crop_pad_px: int = 8
    sticker_upscale: float = 2.0
    mcb_upscale: float = 2.5

    # Cross-class screw/hole conflict thresholds
    screw_hole_iou_threshold: float = 0.15
    screw_hole_center_ratio: float = 0.85
    screw_hole_min_winner_conf: float = 0.65
    screw_hole_conflict_margin: float = 0.25

    # Expected switch region in sticker-centered, sticker-scaled (right, down) panel coordinates
    switch_band_right: Tuple[float, float] = (-0.80, 1.00)
    switch_band_down: Tuple[float, float] = (0.15, 1.30)
    min_switch_separation: float = 0.15


def _box_center(box) -> Tuple[float, float]:
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def _box_area(box) -> float:
    x1, y1, x2, y2 = box
    return max(0.0, float(x2 - x1)) * max(0.0, float(y2 - y1))


def _box_iou(box_a, box_b) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, float(ix2 - ix1)) * max(0.0, float(iy2 - iy1))
    if inter <= 0.0:
        return 0.0
    union = _box_area(box_a) + _box_area(box_b) - inter
    return inter / max(1e-6, union)


def _normalize(vx: float, vy: float) -> Tuple[float, float]:
    norm = math.hypot(vx, vy)
    if norm < 1e-6:
        return (1.0, 0.0)
    return (vx / norm, vy / norm)


def _rotate_cw_90(vx: float, vy: float) -> Tuple[float, float]:
    return (-vy, vx)


def _in_bounds(val: float, bounds: Tuple[float, float]) -> bool:
    return bounds[0] <= val <= bounds[1]


def isolate_target_panel(detections: List[dict], frame_shape: Tuple[int, ...]) -> dict:
    """
    Isolates the primary foreground panel so background panels/parts do not affect checks.
    """
    frame_h, frame_w = frame_shape[:2]
    frame_cx, frame_cy = frame_w / 2.0, frame_h / 2.0
    diag = max(1.0, math.hypot(frame_w, frame_h))

    stickers = [d for d in detections if d["class_name"] == "sticker"]
    meters = [d for d in detections if d["class_name"] == "meter"]
    mcbs = [d for d in detections if d["class_name"] == "mcb"]

    anchors = stickers or meters or mcbs
    if not anchors:
        return {
            "isolated": False,
            "ambiguous": False,
            "reason": "Target panel could not be isolated (no sticker, meter, or MCB detected).",
            "target_detections": detections,
            "ignored_detections": [],
            "anchor": None,
            "scale": max(frame_w, frame_h) * 0.25,
        }

    scored = []
    for a in anchors:
        cx, cy = _box_center(a["box"])
        dist_norm = math.hypot(cx - frame_cx, cy - frame_cy) / diag
        area = max(1.0, _box_area(a["box"]))
        score = (area * a["confidence"]) / (1.0 + 2.0 * dist_norm)
        scored.append((score, a))
    scored.sort(key=lambda item: item[0], reverse=True)

    best_score, best_anchor = scored[0]
    best_cx, best_cy = _box_center(best_anchor["box"])
    bw = best_anchor["box"][2] - best_anchor["box"][0]
    bh = best_anchor["box"][3] - best_anchor["box"][1]
    base_size = max(float(bw), float(bh), 40.0)

    if best_anchor["class_name"] == "sticker":
        panel_scale = base_size
    elif best_anchor["class_name"] == "meter":
        panel_scale = base_size * 1.40
    else:
        panel_scale = base_size * 1.75

    for other_score, other_anchor in scored[1:]:
        ocx, ocy = _box_center(other_anchor["box"])
        separation = math.hypot(ocx - best_cx, ocy - best_cy)
        if separation > 1.8 * panel_scale and other_score >= 0.72 * best_score:
            return {
                "isolated": False,
                "ambiguous": True,
                "reason": "Multiple prominent panels detected; manual verification required.",
                "target_detections": detections,
                "ignored_detections": [],
                "anchor": best_anchor,
                "scale": panel_scale,
            }

    max_radius = (
        1.90 * panel_scale
        if best_anchor["class_name"] == "sticker"
        else 2.45 * panel_scale
    )
    target_dets, ignored_dets = [], []
    for d in detections:
        dcx, dcy = _box_center(d["box"])
        if math.hypot(dcx - best_cx, dcy - best_cy) <= max_radius:
            target_dets.append(d)
        else:
            ignored_dets.append(d)

    return {
        "isolated": True,
        "ambiguous": False,
        "reason": None,
        "target_detections": target_dets,
        "ignored_detections": ignored_dets,
        "anchor": best_anchor,
        "scale": panel_scale,
    }


def estimate_panel_frame(target_detections: List[dict], anchor: Optional[dict], scale: float) -> dict:
    """
    Estimates a rotation-compensated local panel frame (origin, u_right, u_down, scale).
    Uses Meter->MCB first so switch swaps/duplications cannot corrupt orientation.
    """
    stickers = [d for d in target_detections if d["class_name"] == "sticker"]
    meters = [d for d in target_detections if d["class_name"] == "meter"]
    mcbs = [d for d in target_detections if d["class_name"] == "mcb"]
    greens = [d for d in target_detections if d["class_name"] == "green_switch"]
    reds = [d for d in target_detections if d["class_name"] == "red_switch"]

    if stickers:
        origin = _box_center(stickers[0]["box"])
        sw = stickers[0]["box"][2] - stickers[0]["box"][0]
        sh = stickers[0]["box"][3] - stickers[0]["box"][1]
        ref_scale = max(float(sw), float(sh), 40.0)
    elif anchor is not None:
        origin = _box_center(anchor["box"])
        ref_scale = scale
    else:
        origin = (0.0, 0.0)
        ref_scale = scale

    if len(meters) == 1 and len(mcbs) == 1:
        mx, my = _box_center(meters[0]["box"])
        bx, by = _box_center(mcbs[0]["box"])
        u_right = _normalize(bx - mx, by - my)
        u_down = _rotate_cw_90(*u_right)
    elif stickers and (greens or reds):
        switches = greens + reds
        sx_mid = sum(_box_center(s["box"])[0] for s in switches) / len(switches)
        sy_mid = sum(_box_center(s["box"])[1] for s in switches) / len(switches)
        u_down = _normalize(sx_mid - origin[0], sy_mid - origin[1])
        u_right = (u_down[1], -u_down[0])
    else:
        u_right = (1.0, 0.0)
        u_down = (0.0, 1.0)

    return {
        "origin": origin,
        "u_right": u_right,
        "u_down": u_down,
        "scale": ref_scale,
    }


def _to_panel_coords(box, panel_frame: dict) -> Tuple[float, float]:
    cx, cy = _box_center(box)
    ox, oy = panel_frame["origin"]
    dx, dy = cx - ox, cy - oy
    urx, ury = panel_frame["u_right"]
    udx, udy = panel_frame["u_down"]
    s = max(1e-6, panel_frame["scale"])
    right = (dx * urx + dy * ury) / s
    down = (dx * udx + dy * udy) / s
    return (right, down)


def estimate_screw_frame(target_detections: List[dict]) -> Optional[dict]:
    """Use the meter-to-MCB axis, independent of sticker presence and image scale."""
    meters = [d for d in target_detections if d["class_name"] == "meter"]
    mcbs = [d for d in target_detections if d["class_name"] == "mcb"]
    if len(meters) != 1 or len(mcbs) != 1:
        return None
    mx, my = _box_center(meters[0]["box"])
    bx, by = _box_center(mcbs[0]["box"])
    distance = math.hypot(bx - mx, by - my)
    if distance < 1e-6:
        return None
    right = _normalize(bx - mx, by - my)
    down = _rotate_cw_90(*right)
    # Use the observed meter height along the local down axis as a scale reference.
    x1, y1, x2, y2 = meters[0]["box"]
    meter_height = abs(down[0]) * (x2 - x1) + abs(down[1]) * (y2 - y1)
    return {
        "origin": (bx, by), "u_right": right, "u_down": down,
        "scale": distance, "meter_height": meter_height / distance,
    }


def _classify_screw_slot(coord: Tuple[float, float]) -> str:
    r, d = coord
    if r > 0 and d < 0:
        return "top_right"
    if r > 0 and d > 0:
        return "bottom_right"
    return "out_of_zone"


def resolve_screw_hole_conflicts(
    target_detections: List[dict],
    panel_frame: Optional[dict],
    config: InspectionConfig,
) -> dict:
    """
    Resolves overlapping screw and hole detections at the same physical location.
    Never counts one physical location as both a screw and a hole, and never
    blindly prefers screw over hole when both remain plausible.
    """
    screw_indices = [i for i, d in enumerate(target_detections) if d["class_name"] == "screw"]
    hole_indices = [i for i, d in enumerate(target_detections) if d["class_name"] == "hole"]

    pairs = []
    for si in screw_indices:
        s_det = target_detections[si]
        scx, scy = _box_center(s_det["box"])
        s_size = max(s_det["box"][2] - s_det["box"][0], s_det["box"][3] - s_det["box"][1], 1)
        for hi in hole_indices:
            h_det = target_detections[hi]
            hcx, hcy = _box_center(h_det["box"])
            h_size = max(h_det["box"][2] - h_det["box"][0], h_det["box"][3] - h_det["box"][1], 1)
            iou = _box_iou(s_det["box"], h_det["box"])
            dist = math.hypot(scx - hcx, scy - hcy)
            if iou >= config.screw_hole_iou_threshold or dist <= config.screw_hole_center_ratio * max(s_size, h_size):
                pairs.append((iou, -dist, si, hi))

    pairs.sort(reverse=True)
    matched_screws = set()
    matched_holes = set()
    dropped_indices = set()
    ambiguous_locations = []
    resolved_notes = []

    for iou, _, si, hi in pairs:
        if si in matched_screws or hi in matched_holes:
            continue
        matched_screws.add(si)
        matched_holes.add(hi)

        s_det = target_detections[si]
        h_det = target_detections[hi]
        s_conf = float(s_det["confidence"])
        h_conf = float(h_det["confidence"])
        coord = _to_panel_coords(s_det["box"], panel_frame) if panel_frame else (0.0, 0.0)
        slot = _classify_screw_slot(coord) if panel_frame else "unknown"

        winner_conf = max(s_conf, h_conf)
        conf_margin = abs(s_conf - h_conf)
        can_resolve = (
            winner_conf >= config.screw_hole_min_winner_conf
            and conf_margin >= config.screw_hole_conflict_margin
        )

        if not can_resolve:
            dropped_indices.add(si)
            dropped_indices.add(hi)
            ambiguous_locations.append(
                {
                    "slot": slot,
                    "panel_coord": (round(coord[0], 2), round(coord[1], 2)),
                    "screw_conf": round(s_conf, 3),
                    "hole_conf": round(h_conf, 3),
                    "iou": round(iou, 3),
                    "screw_box": s_det["box"],
                    "hole_box": h_det["box"],
                }
            )
        elif h_conf > s_conf:
            dropped_indices.add(si)
            resolved_notes.append(
                f"Resolved screw/hole overlap at {slot} as HOLE (hole={h_conf:.2f} vs screw={s_conf:.2f})."
            )
        else:
            dropped_indices.add(hi)
            resolved_notes.append(
                f"Resolved screw/hole overlap at {slot} as SCREW (screw={s_conf:.2f} vs hole={h_conf:.2f})."
            )

    cleaned_detections = [d for idx, d in enumerate(target_detections) if idx not in dropped_indices]
    return {
        "cleaned_detections": cleaned_detections,
        "ambiguous_locations": ambiguous_locations,
        "resolved_notes": resolved_notes,
    }


def check_screw_positions(screw_dets: List[dict], panel_frame: Optional[dict], config: InspectionConfig) -> dict:
    """Check relative right-side placement and vertical separation without sticker zones."""
    result = {"passed": False, "review": False, "top_right_count": 0,
              "bottom_right_count": 0, "out_of_zone": [], "coords": [], "reason": None}
    if panel_frame is None:
        result.update(review=True, reason="Screw positions cannot be verified: meter/MCB reference unavailable.")
        return result

    coords = [_to_panel_coords(s["box"], panel_frame) for s in screw_dets]
    result["coords"] = [(round(r, 2), round(d, 2)) for r, d in coords]
    for idx, coord in enumerate(coords):
        slot = _classify_screw_slot(coord)
        if slot == "out_of_zone":
            result["out_of_zone"].append((idx, result["coords"][idx]))
        else:
            result[slot + "_count"] += 1

    reasons = []
    if len(screw_dets) != config.expected_counts["screw"]:
        reasons.append(f"Expected {config.expected_counts['screw']} verified screws, found {len(screw_dets)}.")
    if result["out_of_zone"]:
        reasons.append("Screw(s) not on the right side of the meter/MCB reference.")
    if len(screw_dets) == 2:
        if result["top_right_count"] != 1 or result["bottom_right_count"] != 1:
            reasons.append("Expected one upper-right and one lower-right screw.")
        elif abs(coords[0][1] - coords[1][1]) < panel_frame["meter_height"]:
            reasons.append("Screws are too close vertically relative to the detected meter height.")
    result["passed"] = not reasons
    result["reason"] = "; ".join(reasons) if reasons else None
    return result


def check_switch_orientation(
    green_dets: List[dict],
    red_dets: List[dict],
    panel_frame: dict,
    config: InspectionConfig,
) -> dict:
    """Validates one GREEN on the left and one RED on the right in panel coordinates."""
    reasons = []
    if len(green_dets) == 0:
        reasons.append("Missing green switch.")
    elif len(green_dets) > 1:
        reasons.append(f"Multiple green switches detected ({len(green_dets)}).")

    if len(red_dets) == 0:
        reasons.append("Missing red switch.")
    elif len(red_dets) > 1:
        reasons.append(f"Multiple red switches detected ({len(red_dets)}).")

    green_coord = _to_panel_coords(green_dets[0]["box"], panel_frame) if green_dets else None
    red_coord = _to_panel_coords(red_dets[0]["box"], panel_frame) if red_dets else None

    # Compare relative ordering only; absolute sticker-based zones are
    # unreliable when the sticker is missing or panel dimensions vary.
    if len(green_dets) == 1 and len(red_dets) == 1:
        gr, _ = green_coord
        rr, _ = red_coord
        if rr < gr:
            reasons.append("Swapped switch orientation: RED is on the left and GREEN is on the right.")
        elif rr == gr:
            reasons.append("Switch orientation ambiguous: both centers have the same horizontal position.")

    return {
        "passed": len(reasons) == 0,
        "green_coord": (round(green_coord[0], 2), round(green_coord[1], 2)) if green_coord else None,
        "red_coord": (round(red_coord[0], 2), round(red_coord[1], 2)) if red_coord else None,
        "reason": "; ".join(reasons) if reasons else None,
    }


def inspect_panel(
    frame,
    detector,
    ocr_engine,
    conf_threshold: float = 0.25,
    config: Optional[InspectionConfig] = None,
) -> dict:
    """
    Runs sequential YOLO -> panel isolation -> screw/hole conflict resolution ->
    component & position checks -> OCR -> compatibility check.
    """
    cfg = config or InspectionConfig()
    t_total_start = time.perf_counter()

    yolo_res = detector.detect(frame, conf_threshold=conf_threshold)
    all_detections = yolo_res["detections"]
    inference_ms = yolo_res["inference_ms"]

    isolation = isolate_target_panel(all_detections, frame.shape)
    raw_target_dets = isolation["target_detections"]
    ignored_bg = isolation["ignored_detections"]

    panel_frame = estimate_panel_frame(raw_target_dets, isolation["anchor"], isolation["scale"])

    # Resolve cross-class screw/hole overlaps before counting components
    screw_frame = estimate_screw_frame(raw_target_dets)
    conflict_res = resolve_screw_hole_conflicts(raw_target_dets, screw_frame, cfg)
    target_dets = conflict_res["cleaned_detections"]
    ambiguous_screws = conflict_res["ambiguous_locations"]

    counts = {cls_name: 0 for cls_name in cfg.expected_counts}
    counts.update(Counter(d["class_name"] for d in target_dets))

    failure_reasons: List[str] = []
    review_reasons: List[str] = []

    if not isolation["isolated"]:
        review_reasons.append(isolation["reason"])

    for amb in ambiguous_screws:
        review_reasons.append(
            f"Ambiguous screw/hole at {amb['slot']} (screw={amb['screw_conf']:.2f}, hole={amb['hole_conf']:.2f})."
        )

    # Component count checks (accounting for ambiguous screw/hole spots so they trigger REVIEW rather than false FAIL)
    component_checks: Dict[str, dict] = {}
    for cls_name, expected in cfg.expected_counts.items():
        actual = counts.get(cls_name, 0)
        passed = actual == expected
        msg = None

        if cls_name == "screw" and not passed and ambiguous_screws:
            if actual + len(ambiguous_screws) == expected:
                msg = (
                    f"Only {actual} confirmed screw(s); {len(ambiguous_screws)} ambiguous screw/hole location(s) require review."
                )
            elif actual + len(ambiguous_screws) < expected:
                msg = f"Missing screw: expected {expected}, found {actual} confirmed (+ {len(ambiguous_screws)} ambiguous)."
                failure_reasons.append(msg)
            else:
                msg = f"Duplicate screw: expected {expected}, found {actual}."
                failure_reasons.append(msg)
        elif not passed:
            if cls_name == "hole" and actual > 0:
                msg = f"Empty screw hole detected ({actual})."
            elif actual < expected:
                msg = f"Missing {cls_name}: expected {expected}, found {actual}."
            else:
                msg = f"Duplicate {cls_name}: expected {expected}, found {actual}."
            failure_reasons.append(msg)

        component_checks[cls_name] = {
            "expected": expected,
            "actual": actual,
            "passed": passed,
            "reason": msg,
        }

    # Check low-confidence critical detections -> flag manual review
    low_conf_items = [
        f"{d['class_name']}({d['confidence']:.2f})"
        for d in target_dets
        if d["confidence"] < cfg.review_confidence_threshold
    ]
    if low_conf_items:
        review_reasons.append(
            f"Low detection confidence (< {cfg.review_confidence_threshold:.2f}): {', '.join(low_conf_items)}."
        )

    screw_dets = [d for d in target_dets if d["class_name"] == "screw"]
    green_dets = [d for d in target_dets if d["class_name"] == "green_switch"]
    red_dets = [d for d in target_dets if d["class_name"] == "red_switch"]
    sticker_dets = [d for d in target_dets if d["class_name"] == "sticker"]
    mcb_dets = [d for d in target_dets if d["class_name"] == "mcb"]

    screw_check = check_screw_positions(screw_dets, screw_frame, cfg)
    if screw_check["review"]:
        review_reasons.append(screw_check["reason"])
    elif not screw_check["passed"] and screw_check["reason"]:
        if counts["screw"] == cfg.expected_counts["screw"]:
            failure_reasons.append(screw_check["reason"])
        elif ambiguous_screws and screw_check["out_of_zone"]:
            failure_reasons.append(screw_check["reason"])

    switch_check = check_switch_orientation(green_dets, red_dets, panel_frame, cfg)
    switch_ambiguous = (switch_check["reason"] or "").startswith("Switch orientation ambiguous:")
    if switch_ambiguous:
        review_reasons.append(switch_check["reason"])
    elif not switch_check["passed"]:
        if counts["green_switch"] == 1 and counts["red_switch"] == 1:
            failure_reasons.append(switch_check["reason"])
        elif "Swapped" in (switch_check["reason"] or "") or "outside" in (switch_check["reason"] or ""):
            failure_reasons.append(switch_check["reason"])

    # Sequential OCR on unmodified camera frame crops
    ocr_latency_ms = 0.0
    sticker_ocr = None
    mcb_ocr = None

    if len(sticker_dets) == 1:
        sticker_ocr = ocr_engine.read_sticker(
            frame,
            sticker_dets[0]["box"],
            pad_px=cfg.crop_pad_px,
            upscale=cfg.sticker_upscale,
        )
        ocr_latency_ms += sticker_ocr["latency_ms"]
        if sticker_ocr["status"] != "ok":
            review_reasons.append(
                f"Sticker OCR {sticker_ocr['match_type']}: {sticker_ocr['reason']}"
            )
    elif len(sticker_dets) == 0:
        review_reasons.append("Sticker OCR skipped: sticker not detected.")
    else:
        review_reasons.append("Sticker OCR skipped: multiple stickers detected.")

    if len(mcb_dets) == 1:
        sticker_angle = sticker_ocr.get("deskew_angle") if sticker_ocr else None
        mcb_ocr = ocr_engine.read_mcb(
            frame,
            mcb_dets[0]["box"],
            pad_px=cfg.crop_pad_px,
            upscale=cfg.mcb_upscale,
            deskew_angle=sticker_angle,
        )
        ocr_latency_ms += mcb_ocr["latency_ms"]
        if mcb_ocr["status"] != "ok":
            review_reasons.append(
                f"MCB OCR {mcb_ocr['match_type']}: {mcb_ocr['reason']}"
            )
    elif len(mcb_dets) == 0:
        review_reasons.append("MCB OCR skipped: MCB not detected.")
    else:
        review_reasons.append("MCB OCR skipped: multiple MCBs detected.")

    sticker_hp = sticker_ocr["hp"] if (sticker_ocr and sticker_ocr["status"] == "ok") else None
    sticker_kw = sticker_ocr["kw"] if sticker_ocr else None
    actual_mcb = mcb_ocr["rating"] if (mcb_ocr and mcb_ocr["status"] == "ok") else None
    expected_mcb = None

    if sticker_hp is not None:
        if sticker_hp in cfg.hp_to_mcb:
            expected_mcb = cfg.hp_to_mcb[sticker_hp]
        else:
            review_reasons.append(
                f"Unknown sticker HP rating '{sticker_hp}' (not in HP_TO_MCB lookup table)."
            )

    if expected_mcb is not None and actual_mcb is not None:
        if expected_mcb != actual_mcb:
            failure_reasons.append(
                f"Incorrect MCB rating: sticker HP={sticker_hp} expects {expected_mcb}, but MCB reads {actual_mcb}."
            )

    if failure_reasons:
        status = "FAIL"
    elif review_reasons:
        status = "REVIEW"
    else:
        status = "PASS"

    # Compute the four independent inspection test statuses (for PLC & UI reporting)
    low_conf_by_cls = {d["class_name"] for d in target_dets if d["confidence"] < cfg.review_confidence_threshold}

    # TEST 1: Screw inspection
    screw_failed = (
        counts["screw"] + len(ambiguous_screws) < cfg.expected_counts["screw"]
        or counts["screw"] > cfg.expected_counts["screw"]
        or counts["hole"] > cfg.expected_counts["hole"]
        or (counts["screw"] == cfg.expected_counts["screw"] and not screw_check["passed"] and not screw_check["review"])
        or bool(ambiguous_screws and screw_check["out_of_zone"])
    )
    screw_review = (
        screw_check["review"]
        or not isolation["isolated"]
        or len(ambiguous_screws) > 0
        or "screw" in low_conf_by_cls
        or "hole" in low_conf_by_cls
    )
    screw_test_status = "FAIL" if screw_failed else ("REVIEW" if screw_review else "PASS")

    # TEST 2: Pushbutton inspection
    pb_failed = (
        counts["green_switch"] != cfg.expected_counts["green_switch"]
        or counts["red_switch"] != cfg.expected_counts["red_switch"]
        or (not switch_check["passed"] and not switch_ambiguous)
    )
    pb_review = (
        switch_ambiguous
        or not isolation["isolated"]
        or "green_switch" in low_conf_by_cls
        or "red_switch" in low_conf_by_cls
    )
    pushbutton_test_status = "FAIL" if pb_failed else ("REVIEW" if pb_review else "PASS")

    # TEST 3: Sticker inspection (presence only; independent of OCR readability)
    sticker_failed = counts["sticker"] != cfg.expected_counts["sticker"]
    sticker_review = not isolation["isolated"] or "sticker" in low_conf_by_cls
    sticker_test_status = "FAIL" if sticker_failed else ("REVIEW" if sticker_review else "PASS")

    # TEST 4: MCB rating inspection
    mcb_failed = (
        counts["mcb"] != cfg.expected_counts["mcb"]
        or (expected_mcb is not None and actual_mcb is not None and expected_mcb != actual_mcb)
    )
    mcb_review = (
        not isolation["isolated"]
        or counts["sticker"] != cfg.expected_counts["sticker"]
        or sticker_ocr is None
        or sticker_ocr["status"] != "ok"
        or expected_mcb is None
        or mcb_ocr is None
        or mcb_ocr["status"] != "ok"
        or "mcb" in low_conf_by_cls
    )
    mcb_test_status = "FAIL" if mcb_failed else ("REVIEW" if mcb_review else "PASS")

    test_results = {
        "screw": screw_test_status,
        "pushbutton": pushbutton_test_status,
        "sticker": sticker_test_status,
        "mcb": mcb_test_status,
    }

    total_latency_ms = (time.perf_counter() - t_total_start) * 1000.0

    return {
        "status": status,
        "test_results": test_results,
        "component_counts": counts,
        "component_checks": component_checks,
        "screw_position_check": screw_check,
        "screw_hole_conflicts": {
            "ambiguous_locations": ambiguous_screws,
            "resolved_notes": conflict_res["resolved_notes"],
        },
        "switch_orientation": switch_check,
        "sticker_hp": sticker_hp,
        "sticker_kw": sticker_kw,
        "sticker_match_type": sticker_ocr["match_type"] if sticker_ocr else "UNCERTAIN",
        "sticker_correction": sticker_ocr.get("correction") if sticker_ocr else None,
        "expected_mcb": expected_mcb,
        "actual_mcb": actual_mcb,
        "mcb_match_type": mcb_ocr["match_type"] if mcb_ocr else "UNCERTAIN",
        "mcb_correction": mcb_ocr.get("correction") if mcb_ocr else None,
        "raw_ocr_text": {
            "sticker": sticker_ocr["raw_text"] if sticker_ocr else [],
            "mcb": mcb_ocr["raw_text"] if mcb_ocr else [],
        },
        "ocr_confidence": {
            "sticker": sticker_ocr["confidence"] if sticker_ocr else 0.0,
            "mcb": mcb_ocr["confidence"] if mcb_ocr else 0.0,
        },
        "sticker_ocr": sticker_ocr,
        "mcb_ocr": mcb_ocr,
        "failure_reasons": failure_reasons,
        "review_reasons": review_reasons,
        "target_panel_isolated": isolation["isolated"],
        "ignored_background_count": len(ignored_bg),
        "target_detections": target_dets,
        "ignored_detections": ignored_bg,
        "inference_latency_ms": inference_ms,
        "ocr_latency_ms": ocr_latency_ms,
        "total_latency_ms": total_latency_ms,
    }
