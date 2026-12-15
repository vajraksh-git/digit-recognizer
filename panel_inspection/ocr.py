import math
import re
import time
import cv2
import numpy as np
from rapidocr import RapidOCR

DEFAULT_CPU_THREADS = 2
DEFAULT_MIN_OCR_CONFIDENCE = 0.50

# Constrained industrial domain values
VALID_HP_RATINGS = (0.5, 0.75, 1.5, 2.0, 3.0)
VALID_MCB_RATINGS = ("C6", "C10", "C16", "C25")

# Expected kW string forms paired with each supported HP rating (optional supporting evidence)
_KW_FORMS_BY_HP = {
    0.5: ("0.375", "0.37", "037", "0.4", "04"),
    0.75: ("0.55", "055", "0.56", "056"),
    1.5: ("1.12", "1.1", "11"),
    2.0: ("1.50", "1.5", "15"),
    3.0: ("2.25", "2.2", "22"),
}

# Ordered longest-first for constrained prefix matching after HP/KW label
_HP_PREFIX_PATTERNS = (
    ("0.75", 0.75, "EXACT"),
    ("0,75", 0.75, "CORRECTED"),
    ("075", 0.75, "CORRECTED"),
    ("0.5", 0.5, "EXACT"),
    ("0,5", 0.5, "CORRECTED"),
    ("05", 0.5, "CORRECTED"),
    ("1.5", 1.5, "EXACT"),
    ("1,5", 1.5, "CORRECTED"),
    ("15", 1.5, "CORRECTED"),
    ("2.0", 2.0, "EXACT"),
    ("2,0", 2.0, "CORRECTED"),
    ("20", 2.0, "CORRECTED"),
    ("3.0", 3.0, "EXACT"),
    ("3,0", 3.0, "CORRECTED"),
    ("30", 3.0, "CORRECTED"),
    ("2", 2.0, "CORRECTED"),
    ("3", 3.0, "CORRECTED"),
)

# Misplaced decimal forms requiring supporting kW evidence
_CONTEXT_REQUIRED_HP = {
    "20.0": 2.0,
    "30.0": 3.0,
}

# Captures payload immediately following HP or HP/KW label on the sticker
_HP_LABEL_PAYLOAD_RE = re.compile(
    r"\bHP(?:\s*[/|Il1]?\s*KW)?\s*[:=\-]?\s*([0-9OIlSB.,].*)",
    re.IGNORECASE,
)
_STICKER_KW_ONLY_RE = re.compile(r"\bKW\s*[:=\-]?\s*([0-9OIlSB.,]+)", re.IGNORECASE)

# MCB curve+ampere rating token (standalone boundaries avoid model codes like N85PC25)
_MCB_TOKEN_RE = re.compile(
    r"(?<![A-Z0-9])([BCD])\s*([0-9OIlSbBG]{1,2})(?![A-Z0-9])",
    re.IGNORECASE,
)

_DIGIT_SUBSTITUTIONS = str.maketrans(
    {
        "O": "0",
        "o": "0",
        "I": "1",
        "l": "1",
        "S": "5",
        "s": "5",
        "B": "8",
        "G": "6",
        "b": "6",
    }
)


def extract_crop(frame, box, pad_px=8):
    """Extracts a padded crop directly from the original unmodified camera image."""
    frame_h, frame_w = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    cx1 = max(0, x1 - int(pad_px))
    cy1 = max(0, y1 - int(pad_px))
    cx2 = min(frame_w, x2 + int(pad_px))
    cy2 = min(frame_h, y2 + int(pad_px))
    if cx2 <= cx1 or cy2 <= cy1:
        return np.zeros((0, 0, 3), dtype=np.uint8)
    return frame[cy1:cy2, cx1:cx2].copy()


def estimate_sticker_angle_deg(crop, min_area_ratio=0.25):
    """
    Estimates sticker tilt angle in degrees (in [-45, 45]) from its rectangular border
    using cv2.minAreaRect, so rotating by +angle_deg straightens the sticker.
    Returns 0.0 if no reliable rectangular border contour is found.
    """
    if crop is None or crop.size == 0:
        return 0.0

    ch, cw = crop.shape[:2]
    crop_area = float(ch * cw)
    if crop_area < 100:
        return 0.0

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 140)
    edges = cv2.dilate(edges, np.ones((3, 3), dtype=np.uint8), iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0

    best_rect = None
    best_area = 0.0
    for cnt in contours:
        rect = cv2.minAreaRect(cnt)
        rw, rh = rect[1]
        rect_area = float(rw * rh)
        if rect_area >= min_area_ratio * crop_area and rect_area > best_area:
            best_area = rect_area
            best_rect = rect

    if best_rect is None:
        return 0.0

    pts = cv2.boxPoints(best_rect)
    e1 = pts[1] - pts[0]
    e2 = pts[2] - pts[1]
    long_edge = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
    dx, dy = float(long_edge[0]), float(long_edge[1])

    # Normalize direction toward +x (or +y when near vertical)
    if abs(dx) >= abs(dy):
        if dx < 0:
            dx, dy = -dx, -dy
    else:
        # Near-vertical sticker: snap to nearest 90-deg axis tilt within [-45, 45]
        if dy < 0:
            dx, dy = -dx, -dy
        angle_from_vert = math.degrees(math.atan2(-dx, dy))
        return max(-45.0, min(45.0, angle_from_vert))

    angle_deg = math.degrees(math.atan2(dy, dx))
    if abs(angle_deg) > 45.0:
        return 0.0
    return angle_deg


def _estimate_text_angle_deg(items_with_boxes):
    """Fallback tilt estimation from detected OCR text line polygons."""
    best_len = 0.0
    best_angle = 0.0
    for _, _, box in items_with_boxes:
        if box is None:
            continue
        pts = np.array(box, dtype=np.float32)
        if pts.shape != (4, 2):
            continue
        edge = pts[1] - pts[0]
        length = float(np.linalg.norm(edge))
        if length > best_len:
            dx, dy = float(edge[0]), float(edge[1])
            if dx < 0:
                dx, dy = -dx, -dy
            angle = math.degrees(math.atan2(dy, dx))
            if abs(angle) <= 45.0:
                best_len = length
                best_angle = angle
    return best_angle


def deskew_crop_from_frame(frame, box, angle_deg, pad_px=12):
    """
    Applies affine rotation directly on an expanded region of the original high-res frame
    so rotating by `angle_deg` straightens the ROI without clipping characters.
    """
    if abs(angle_deg) < 2.0:
        return extract_crop(frame, box, pad_px=pad_px)

    frame_h, frame_w = frame.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in box]
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0

    rad = math.radians(abs(angle_deg))
    half_ext_w = int(math.ceil((bw * math.cos(rad) + bh * math.sin(rad)) / 2.0)) + int(pad_px) + 8
    half_ext_h = int(math.ceil((bw * math.sin(rad) + bh * math.cos(rad)) / 2.0)) + int(pad_px) + 8

    rx1 = max(0, int(math.floor(cx - half_ext_w)))
    ry1 = max(0, int(math.floor(cy - half_ext_h)))
    rx2 = min(frame_w, int(math.ceil(cx + half_ext_w)))
    ry2 = min(frame_h, int(math.ceil(cy + half_ext_h)))

    patch = frame[ry1:ry2, rx1:rx2]
    if patch.size == 0:
        return extract_crop(frame, box, pad_px=pad_px)

    local_cx = cx - rx1
    local_cy = cy - ry1
    rot_mat = cv2.getRotationMatrix2D((local_cx, local_cy), angle_deg, 1.0)
    rotated_patch = cv2.warpAffine(
        patch,
        rot_mat,
        (patch.shape[1], patch.shape[0]),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )

    # Tightly extract straightened box + padding from rotated patch
    out_half_w = int(math.ceil(bw / 2.0)) + int(pad_px)
    out_half_h = int(math.ceil(bh / 2.0)) + int(pad_px)
    ox1 = max(0, int(round(local_cx - out_half_w)))
    oy1 = max(0, int(round(local_cy - out_half_h)))
    ox2 = min(rotated_patch.shape[1], int(round(local_cx + out_half_w)))
    oy2 = min(rotated_patch.shape[0], int(round(local_cy + out_half_h)))
    return rotated_patch[oy1:oy2, ox1:ox2].copy()


def preprocess_crop(
    crop,
    upscale=2.0,
    use_grayscale=True,
    use_clahe=True,
    use_sharpen=False,
    use_adaptive_thresh=False,
    border_px=16,
):
    """Generates an OCR preprocessing variant from the original crop without destroying dots."""
    if crop is None or crop.size == 0:
        return crop

    img = crop
    if upscale is not None and upscale > 1.0:
        img = cv2.resize(img, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)

    if use_grayscale and img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if use_clahe:
            gray = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8)).apply(gray)
        if use_sharpen:
            # Mild unsharp mask so decimal points stay intact
            blur = cv2.GaussianBlur(gray, (0, 0), 1.0)
            gray = cv2.addWeighted(gray, 1.25, blur, -0.25, 0)
        if use_adaptive_thresh:
            gray = cv2.adaptiveThreshold(
                gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 21, 7
            )
        img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    if border_px and border_px > 0:
        img = cv2.copyMakeBorder(
            img, border_px, border_px, border_px, border_px, cv2.BORDER_REPLICATE
        )

    return img


def _kw_value_from_form(form):
    if form in ("037",):
        return 0.37
    if form in ("04",):
        return 0.4
    if form in ("055",):
        return 0.55
    if form in ("056",):
        return 0.56
    if form in ("11",):
        return 1.1
    if form in ("15",):
        return 1.5
    if form in ("22",):
        return 2.2
    return float(form)


def _match_kw_tail(rest, hp_val):
    """Checks if remainder after HP prefix is a valid kW tail (with optional '/', '|', '1', or 'I' separator)."""
    if not rest:
        return None
    candidates = [rest]
    if rest[0] in ("/", "|", "1", "I"):
        candidates.append(rest[1:])

    for tail in candidates:
        cleaned = tail.strip().translate(_DIGIT_SUBSTITUTIONS).replace(",", ".")
        if cleaned in _KW_FORMS_BY_HP.get(hp_val, ()):
            return _kw_value_from_form(cleaned)
    return None


def _parse_hp_payload(payload_raw, extra_kw=None):
    """
    Constrained prefix matching on the numeric text immediately following HP/KW.
    Handles separated values (20/15), merged/slash-as-1 values (2011.5, 20115, 2.011.5),
    and context-supported misplaced decimals (20.0), while preserving unsupported numbers as UNKNOWN.
    """
    # Keep only the immediate numeric/separator cluster after HP/KW (stop before e.g. 'Type:' or 'Voltage:')
    m_cluster = re.match(r"([0-9OIlSB.,/|\s]+)", payload_raw.strip())
    if not m_cluster:
        return None, None, None, "UNCERTAIN", f"No numeric HP token after label in '{payload_raw}'"

    cluster = m_cluster.group(1).strip()
    # Split on explicit separator (/, |, or whitespace) if present
    parts = [p for p in re.split(r"[/|\s]+", cluster) if p]
    if not parts:
        return None, None, None, "UNCERTAIN", f"Empty HP payload '{payload_raw}'"

    first_raw = parts[0]
    kw_tok_raw = parts[1] if len(parts) >= 2 else None
    kw_val = extra_kw
    if kw_tok_raw:
        kw_clean = kw_tok_raw.translate(_DIGIT_SUBSTITUTIONS).replace(",", ".")
        for forms in _KW_FORMS_BY_HP.values():
            if kw_clean in forms:
                kw_val = _kw_value_from_form(kw_clean)
                break
        if kw_val is None:
            try:
                kw_val = float(kw_clean)
            except ValueError:
                pass

    first_norm = first_raw.replace(",", ".").translate(_DIGIT_SUBSTITUTIONS)

    # 1. Context-required misplaced decimals (e.g., 20.0 -> 2.0 when kW~1.5 supports it)
    if first_norm in _CONTEXT_REQUIRED_HP:
        cand_hp = _CONTEXT_REQUIRED_HP[first_norm]
        expected_kws = [_kw_value_from_form(f) for f in _KW_FORMS_BY_HP[cand_hp]]
        if kw_val is not None and any(abs(kw_val - ek) <= 0.12 for ek in expected_kws):
            return cand_hp, kw_val, first_raw, "CORRECTED", f"{first_raw} -> {cand_hp} (supported by kW={kw_val})"
        return None, kw_val, first_raw, "UNCERTAIN", f"Malformed HP '{first_raw}' lacks supporting kW evidence"

    # 2. Longest-first constrained prefix matching
    first_compact = first_raw.replace(" ", "")
    for pat, hp_val, base_type in _HP_PREFIX_PATTERNS:
        if first_compact.startswith(pat) or first_norm.startswith(pat):
            used_sub = not first_compact.startswith(pat)
            matched_len = len(pat)
            rest = first_compact[matched_len:] if not used_sub else first_norm[matched_len:]

            if rest == "":
                mtype = "CORRECTED" if used_sub else base_type
                note = None if mtype == "EXACT" else f"{first_raw} -> {hp_val}"
                return hp_val, kw_val, first_raw, mtype, note

            merged_kw = _match_kw_tail(rest, hp_val)
            if merged_kw is not None:
                return hp_val, merged_kw, first_raw, "CORRECTED", f"{first_raw} -> {hp_val} (merged kW={merged_kw})"

    # 3. Not a valid HP prefix or valid merged HP+kW -> check if clean unsupported float (UNKNOWN)
    try:
        num = float(first_norm)
        return num, kw_val, first_raw, "UNKNOWN", f"Unsupported HP rating '{first_raw}'"
    except ValueError:
        return None, kw_val, first_raw, "UNCERTAIN", f"Uncertain HP token '{first_raw}'"


def parse_sticker_ratings(lines_with_scores, min_confidence=DEFAULT_MIN_OCR_CONFIDENCE):
    """
    Domain-aware HP / kW parser for product stickers using constrained prefix matching.
    Classifies result as EXACT, CORRECTED, UNCERTAIN, or UNKNOWN.
    """
    raw_lines = [(str(txt), float(score)) for txt, score in lines_with_scores]
    raw_text = [txt for txt, _ in raw_lines]

    if not raw_lines:
        return {
            "status": "unreadable",
            "match_type": "UNCERTAIN",
            "hp": None,
            "raw_hp": None,
            "kw": None,
            "raw_kw": None,
            "correction": None,
            "confidence": 0.0,
            "raw_text": [],
            "raw_lines": [],
            "reason": "No text detected on sticker.",
        }

    avg_conf = float(sum(score for _, score in raw_lines) / len(raw_lines))

    # Extract optional standalone kW line as supporting evidence
    extra_kw = None
    for txt, _ in raw_lines:
        m_kw = _STICKER_KW_ONLY_RE.search(txt)
        if m_kw and not _HP_LABEL_PAYLOAD_RE.search(txt):
            kw_clean = m_kw.group(1).translate(_DIGIT_SUBSTITUTIONS).replace(",", ".")
            try:
                extra_kw = float(kw_clean)
            except ValueError:
                pass

    # Look for HP / KW label in individual lines first, then joined text for split lines
    candidates = [(txt, score) for txt, score in raw_lines] + [(" ".join(raw_text), avg_conf)]
    payload = None
    matched_conf = avg_conf

    for txt, conf in candidates:
        m_lbl = _HP_LABEL_PAYLOAD_RE.search(txt)
        if m_lbl:
            payload = m_lbl.group(1)
            matched_conf = conf
            break

    if payload is None:
        return {
            "status": "unreadable",
            "match_type": "UNCERTAIN",
            "hp": None,
            "raw_hp": None,
            "kw": extra_kw,
            "raw_kw": None,
            "correction": None,
            "confidence": avg_conf,
            "raw_text": raw_text,
            "raw_lines": raw_lines,
            "reason": "HP rating not found on sticker.",
        }

    hp_val, kw_val, raw_hp_tok, match_type, note = _parse_hp_payload(payload, extra_kw=extra_kw)

    if matched_conf < min_confidence:
        return {
            "status": "uncertain",
            "match_type": "UNCERTAIN",
            "hp": None,
            "raw_hp": raw_hp_tok,
            "kw": kw_val,
            "raw_kw": None,
            "correction": note,
            "confidence": matched_conf,
            "raw_text": raw_text,
            "raw_lines": raw_lines,
            "reason": f"Sticker HP OCR confidence too low ({matched_conf:.2f} < {min_confidence:.2f}).",
        }

    if match_type == "UNKNOWN":
        return {
            "status": "unknown",
            "match_type": "UNKNOWN",
            "hp": hp_val,
            "raw_hp": raw_hp_tok,
            "kw": kw_val,
            "raw_kw": None,
            "correction": None,
            "confidence": matched_conf,
            "raw_text": raw_text,
            "raw_lines": raw_lines,
            "reason": note or f"Unsupported sticker HP rating '{hp_val}'.",
        }

    if match_type == "UNCERTAIN":
        return {
            "status": "uncertain",
            "match_type": "UNCERTAIN",
            "hp": None,
            "raw_hp": raw_hp_tok,
            "kw": kw_val,
            "raw_kw": None,
            "correction": note,
            "confidence": matched_conf,
            "raw_text": raw_text,
            "raw_lines": raw_lines,
            "reason": note or f"Uncertain HP token '{raw_hp_tok}'.",
        }

    return {
        "status": "ok",
        "match_type": match_type,
        "hp": hp_val,
        "raw_hp": raw_hp_tok,
        "kw": kw_val,
        "raw_kw": None,
        "correction": note,
        "confidence": matched_conf,
        "raw_text": raw_text,
        "raw_lines": raw_lines,
        "reason": None,
    }


def _normalize_mcb_token(raw_curve, raw_num, full_match):
    curve = raw_curve.upper()
    cleaned_num = raw_num.strip().translate(_DIGIT_SUBSTITUTIONS)
    if not cleaned_num.isdigit():
        return None, "UNCERTAIN", f"Unparseable MCB digits '{full_match}'"

    normalized = f"{curve}{int(cleaned_num)}"
    if normalized not in VALID_MCB_RATINGS:
        return normalized, "UNKNOWN", f"Unsupported MCB rating '{normalized}'"

    exact_form = f"{curve}{int(cleaned_num)}"
    if full_match.strip() == exact_form:
        return normalized, "EXACT", None
    return normalized, "CORRECTED", f"{full_match.strip()} -> {normalized}"


def parse_mcb_rating(lines_with_scores, min_confidence=DEFAULT_MIN_OCR_CONFIDENCE):
    """
    Domain-aware MCB rating parser constrained to VALID_MCB_RATINGS (C6, C10, C16, C25).
    Marks multiple plausible candidates as UNCERTAIN instead of guessing.
    """
    raw_lines = [(str(txt), float(score)) for txt, score in lines_with_scores]
    raw_text = [txt for txt, _ in raw_lines]

    if not raw_lines:
        return {
            "status": "unreadable",
            "match_type": "UNCERTAIN",
            "rating": None,
            "raw_rating": None,
            "correction": None,
            "confidence": 0.0,
            "raw_text": [],
            "raw_lines": [],
            "reason": "No text detected on MCB.",
        }

    candidates = []
    for txt, conf in raw_lines:
        for match in _MCB_TOKEN_RE.finditer(txt):
            rating, mtype, correction = _normalize_mcb_token(
                match.group(1), match.group(2), match.group(0)
            )
            candidates.append((rating, mtype, correction, match.group(0).strip(), conf))

    if not candidates:
        avg_conf = float(sum(score for _, score in raw_lines) / len(raw_lines))
        return {
            "status": "unreadable",
            "match_type": "UNCERTAIN",
            "rating": None,
            "raw_rating": None,
            "correction": None,
            "confidence": avg_conf,
            "raw_text": raw_text,
            "raw_lines": raw_lines,
            "reason": "MCB rating (C6/C10/C16/C25) not found in OCR text.",
        }

    # Check valid vs unknown candidates
    valid_cands = [c for c in candidates if c[1] in ("EXACT", "CORRECTED")]
    unknown_cands = [c for c in candidates if c[1] == "UNKNOWN"]

    if not valid_cands and unknown_cands:
        rating, _, note, raw_tok, conf = max(unknown_cands, key=lambda c: c[4])
        if conf < min_confidence:
            return {
                "status": "uncertain",
                "match_type": "UNCERTAIN",
                "rating": None,
                "raw_rating": raw_tok,
                "correction": None,
                "confidence": conf,
                "raw_text": raw_text,
                "raw_lines": raw_lines,
                "reason": f"Low-confidence MCB OCR ({conf:.2f} < {min_confidence:.2f}).",
            }
        return {
            "status": "unknown",
            "match_type": "UNKNOWN",
            "rating": rating,
            "raw_rating": raw_tok,
            "correction": None,
            "confidence": conf,
            "raw_text": raw_text,
            "raw_lines": raw_lines,
            "reason": note,
        }

    if not valid_cands:
        avg_conf = float(sum(score for _, score in raw_lines) / len(raw_lines))
        return {
            "status": "uncertain",
            "match_type": "UNCERTAIN",
            "rating": None,
            "raw_rating": candidates[0][3],
            "correction": None,
            "confidence": avg_conf,
            "raw_text": raw_text,
            "raw_lines": raw_lines,
            "reason": candidates[0][2] or "Uncertain MCB rating.",
        }

    distinct_valid = {c[0] for c in valid_cands}
    if len(distinct_valid) > 1:
        best_conf = max(c[4] for c in valid_cands)
        return {
            "status": "uncertain",
            "match_type": "UNCERTAIN",
            "rating": None,
            "raw_rating": ", ".join(c[3] for c in valid_cands),
            "correction": None,
            "confidence": best_conf,
            "raw_text": raw_text,
            "raw_lines": raw_lines,
            "reason": f"Ambiguous MCB candidates detected: {sorted(distinct_valid)}.",
        }

    # Prefer EXACT over CORRECTED when all candidates agree on the same rating
    best = max(valid_cands, key=lambda c: (1 if c[1] == "EXACT" else 0, c[4]))
    rating, mtype, correction, raw_tok, conf = best

    if conf < min_confidence:
        return {
            "status": "uncertain",
            "match_type": "UNCERTAIN",
            "rating": None,
            "raw_rating": raw_tok,
            "correction": correction,
            "confidence": conf,
            "raw_text": raw_text,
            "raw_lines": raw_lines,
            "reason": f"MCB OCR confidence too low ({conf:.2f} < {min_confidence:.2f}).",
        }

    return {
        "status": "ok",
        "match_type": mtype,
        "rating": rating,
        "raw_rating": raw_tok,
        "correction": correction,
        "confidence": conf,
        "raw_text": raw_text,
        "raw_lines": raw_lines,
        "reason": None,
    }


def _combine_variant_results(results, value_key):
    """
    Combines evidence from multiple OCR preprocessing variants.
    Boosts confidence when variants agree; returns UNCERTAIN if valid variants conflict.
    """
    ok_results = [r for r in results if r["status"] == "ok"]
    if not ok_results:
        # Prefer UNKNOWN over UNCERTAIN if a clean unsupported rating was read
        unknowns = [r for r in results if r["status"] == "unknown"]
        if unknowns:
            return max(unknowns, key=lambda r: r["confidence"])
        return max(results, key=lambda r: (len(r["raw_lines"]), r["confidence"]))

    distinct_values = {r[value_key] for r in ok_results}
    if len(distinct_values) > 1:
        best = max(ok_results, key=lambda r: r["confidence"])
        conflicting = sorted(str(v) for v in distinct_values)
        combined = dict(best)
        combined["status"] = "uncertain"
        combined["match_type"] = "UNCERTAIN"
        combined[value_key] = None
        combined["reason"] = f"Conflicting OCR variants for {value_key}: {conflicting}."
        return combined

    # Variants agree on the same value: pick EXACT if available, aggregate confidence
    best = max(ok_results, key=lambda r: (1 if r["match_type"] == "EXACT" else 0, r["confidence"]))
    combined = dict(best)
    if len(ok_results) > 1:
        mean_conf = sum(r["confidence"] for r in ok_results) / len(ok_results)
        combined["confidence"] = min(0.999, max(best["confidence"], (best["confidence"] + mean_conf) / 2.0 + 0.02))
    return combined


class OCREngine:
    """Single-init RapidOCR CPU wrapper with multi-variant preprocessing for sticker & MCB."""

    def __init__(self, num_threads=DEFAULT_CPU_THREADS, min_ocr_confidence=DEFAULT_MIN_OCR_CONFIDENCE):
        self.num_threads = num_threads
        self.min_ocr_confidence = min_ocr_confidence

        self.engine = RapidOCR(
            params={
                "EngineConfig.onnxruntime.intra_op_num_threads": num_threads,
                "EngineConfig.onnxruntime.inter_op_num_threads": 1,
                "Global.log_level": "warning",
                "Det.box_thresh": 0.35,
                "Det.unclip_ratio": 1.8,
            }
        )
        warmup = np.zeros((64, 160, 3), dtype=np.uint8)
        cv2.putText(warmup, "C25", (35, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        self.engine(warmup)

    def _run_raw_with_boxes(self, img):
        """Runs RapidOCR on a BGR image and returns ([(text, score, box), ...], latency_ms)."""
        if img is None or img.size == 0:
            return [], 0.0

        t0 = time.perf_counter()
        result = self.engine(img)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if result is None or not result.txts:
            return [], latency_ms

        scores = result.scores if result.scores is not None else [1.0] * len(result.txts)
        boxes = result.boxes if result.boxes is not None else [None] * len(result.txts)
        return list(zip(result.txts, scores, boxes)), latency_ms

    def run_raw(self, img):
        """Runs RapidOCR on a BGR image and returns ([(text, score), ...], latency_ms)."""
        items, latency_ms = self._run_raw_with_boxes(img)
        return [(txt, score) for txt, score, _ in items], latency_ms

    def _retry_tight_hp_line(self, img, items_with_boxes):
        """If an HP/KW line was localized, crops it tightly and retries OCR."""
        for txt, _, box in items_with_boxes:
            if box is not None and "HP" in txt.upper():
                pts = np.array(box, dtype=np.int32)
                x1, y1 = int(np.min(pts[:, 0])), int(np.min(pts[:, 1]))
                x2, y2 = int(np.max(pts[:, 0])), int(np.max(pts[:, 1]))
                line_crop = extract_crop(img, (x1, y1, x2, y2), pad_px=6)
                if line_crop.size == 0:
                    continue
                tight_img = preprocess_crop(line_crop, upscale=2.0, use_grayscale=False, border_px=16)
                lines, dt = self.run_raw(tight_img)
                parsed = parse_sticker_ratings(lines, min_confidence=self.min_ocr_confidence)
                parsed["variant"] = "tight_hp_line"
                return parsed, dt
        return None, 0.0

    def _build_variants(self, raw_crop, upscale, default_clahe=True, sideways=False):
        """Returns (primary_variant, fallback_variants) as (name, image) pairs."""
        primary = preprocess_crop(
            raw_crop, upscale=upscale, use_grayscale=True, use_clahe=default_clahe
        )
        fallbacks = [
            ("original_color", raw_crop),
            ("upscaled_color", preprocess_crop(raw_crop, upscale=upscale, use_grayscale=False)),
            ("grayscale", preprocess_crop(raw_crop, upscale=upscale, use_grayscale=True, use_clahe=False)),
            ("clahe_sharpen", preprocess_crop(raw_crop, upscale=upscale, use_grayscale=True, use_clahe=True, use_sharpen=True)),
            ("adaptive_thresh", preprocess_crop(raw_crop, upscale=upscale, use_grayscale=True, use_clahe=False, use_adaptive_thresh=True)),
        ]
        if sideways and raw_crop.size > 0:
            fallbacks.append(("rot90_cw", cv2.rotate(primary, cv2.ROTATE_90_CLOCKWISE)))
            fallbacks.append(("rot90_ccw", cv2.rotate(primary, cv2.ROTATE_90_COUNTERCLOCKWISE)))
        return ("primary", primary), fallbacks

    def read_sticker(
        self,
        frame,
        box,
        pad_px=8,
        upscale=2.0,
        use_grayscale=True,
        use_clahe=True,
    ):
        """
        Crops sticker from unmodified high-res frame, automatically deskews via
        rectangular border contour (or text polygon fallback), runs normal OCR first,
        and falls back only when needed.
        """
        raw_crop = extract_crop(frame, box, pad_px=pad_px)
        deskew_angle = estimate_sticker_angle_deg(raw_crop)
        base_crop = (
            deskew_crop_from_frame(frame, box, deskew_angle, pad_px=max(pad_px, 12))
            if abs(deskew_angle) >= 2.0
            else raw_crop
        )
        sideways = base_crop.size > 0 and base_crop.shape[0] > base_crop.shape[1]
        (prim_name, prim_img), fallbacks = self._build_variants(
            base_crop, upscale=upscale, default_clahe=use_clahe, sideways=sideways
        )
        if not use_grayscale:
            prim_img = preprocess_crop(base_crop, upscale=upscale, use_grayscale=False)

        total_latency_ms = 0.0
        attempts = []

        items, dt = self._run_raw_with_boxes(prim_img)
        total_latency_ms += dt
        lines = [(txt, score) for txt, score, _ in items]
        first_res = parse_sticker_ratings(lines, min_confidence=self.min_ocr_confidence)
        first_res["variant"] = prim_name
        attempts.append(first_res)

        # Fallback: if border contour missed tilt but text boxes show 2..45 deg skew, deskew using text angle
        if first_res["status"] != "ok" and abs(deskew_angle) < 2.0 and items:
            text_angle = _estimate_text_angle_deg(items)
            if abs(text_angle) >= 3.0:
                deskew_angle = text_angle
                base_crop = deskew_crop_from_frame(frame, box, deskew_angle, pad_px=max(pad_px, 12))
                prim_img = preprocess_crop(
                    base_crop, upscale=upscale, use_grayscale=use_grayscale, use_clahe=use_clahe
                )
                (_, _), fallbacks = self._build_variants(
                    base_crop, upscale=upscale, default_clahe=use_clahe, sideways=sideways
                )
                items, dt = self._run_raw_with_boxes(prim_img)
                total_latency_ms += dt
                lines = [(txt, score) for txt, score, _ in items]
                deskew_res = parse_sticker_ratings(lines, min_confidence=self.min_ocr_confidence)
                deskew_res["variant"] = "text_deskew"
                attempts.append(deskew_res)
                if deskew_res["match_type"] == "EXACT":
                    first_res = deskew_res

        if first_res["status"] != "ok":
            tight_res, tight_dt = self._retry_tight_hp_line(prim_img, items)
            total_latency_ms += tight_dt
            if tight_res is not None:
                attempts.append(tight_res)

        # Only run additional preprocessing variants if first pass is not a clean EXACT match
        if first_res["match_type"] != "EXACT" and not any(a["match_type"] == "EXACT" for a in attempts):
            for var_name, var_img in fallbacks:
                var_items, dt = self._run_raw_with_boxes(var_img)
                total_latency_ms += dt
                var_lines = [(txt, score) for txt, score, _ in var_items]
                parsed = parse_sticker_ratings(var_lines, min_confidence=self.min_ocr_confidence)
                parsed["variant"] = var_name
                attempts.append(parsed)
                if parsed["match_type"] == "EXACT":
                    break
                if parsed["status"] != "ok":
                    tight_res, tight_dt = self._retry_tight_hp_line(var_img, var_items)
                    total_latency_ms += tight_dt
                    if tight_res is not None:
                        attempts.append(tight_res)
                        if tight_res["match_type"] == "EXACT":
                            break

        combined = _combine_variant_results(attempts, value_key="hp")
        combined["latency_ms"] = total_latency_ms
        combined["attempts_run"] = len(attempts)
        combined["deskew_angle"] = round(deskew_angle, 2)
        combined["crop"] = raw_crop
        combined["deskewed_crop"] = base_crop
        combined["processed_crop"] = base_crop if abs(deskew_angle) >= 2.0 else prim_img
        return combined

    def read_mcb(
        self,
        frame,
        box,
        pad_px=8,
        upscale=2.5,
        use_grayscale=True,
        use_clahe=False,
        deskew_angle=None,
    ):
        """
        Crops MCB from unmodified high-res frame, straightens using panel/text angle
        when tilted, runs normal OCR first, and falls back only when needed.
        """
        raw_crop = extract_crop(frame, box, pad_px=pad_px)
        applied_angle = float(deskew_angle) if deskew_angle is not None else 0.0
        base_crop = (
            deskew_crop_from_frame(frame, box, applied_angle, pad_px=max(pad_px, 12))
            if abs(applied_angle) >= 2.0
            else raw_crop
        )
        sideways = base_crop.size > 0 and base_crop.shape[1] > base_crop.shape[0]
        (_, prim_img), fallbacks = self._build_variants(
            base_crop, upscale=upscale, default_clahe=use_clahe, sideways=sideways
        )

        # Normal MCB pass: deskewed color crop first
        total_latency_ms = 0.0
        attempts = []

        items, dt = self._run_raw_with_boxes(base_crop)
        total_latency_ms += dt
        lines = [(txt, score) for txt, score, _ in items]
        first_res = parse_mcb_rating(lines, min_confidence=self.min_ocr_confidence)
        first_res["variant"] = "deskewed_color" if abs(applied_angle) >= 2.0 else "original_color"
        attempts.append(first_res)

        if first_res["status"] != "ok" and abs(applied_angle) < 2.0 and items:
            text_angle = _estimate_text_angle_deg(items)
            if abs(text_angle) >= 3.0:
                applied_angle = text_angle
                base_crop = deskew_crop_from_frame(frame, box, applied_angle, pad_px=max(pad_px, 12))
                (_, prim_img), fallbacks = self._build_variants(
                    base_crop, upscale=upscale, default_clahe=use_clahe, sideways=sideways
                )
                lines, dt = self.run_raw(base_crop)
                total_latency_ms += dt
                deskew_res = parse_mcb_rating(lines, min_confidence=self.min_ocr_confidence)
                deskew_res["variant"] = "text_deskew"
                attempts.append(deskew_res)
                if deskew_res["match_type"] == "EXACT":
                    first_res = deskew_res

        if first_res["match_type"] != "EXACT" and not any(a["match_type"] == "EXACT" for a in attempts):
            for var_name, var_img in [("primary", prim_img)] + fallbacks:
                if var_name == "original_color":
                    continue
                lines, dt = self.run_raw(var_img)
                total_latency_ms += dt
                parsed = parse_mcb_rating(lines, min_confidence=self.min_ocr_confidence)
                parsed["variant"] = var_name
                attempts.append(parsed)
                if parsed["match_type"] == "EXACT":
                    break

        combined = _combine_variant_results(attempts, value_key="rating")
        combined["latency_ms"] = total_latency_ms
        combined["attempts_run"] = len(attempts)
        combined["deskew_angle"] = round(applied_angle, 2)
        combined["crop"] = raw_crop
        combined["deskewed_crop"] = base_crop
        combined["processed_crop"] = base_crop if abs(applied_angle) >= 2.0 else prim_img
        return combined
