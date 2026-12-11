import streamlit as st
import cv2
import numpy as np
import pandas as pd
import json
import os
import shutil
import hashlib
from datetime import datetime
from itertools import combinations

st.set_page_config(page_title="TNPSC Part-I 200-Q Multi-Test OMR Scanner", layout="wide")
st.title("TNPSC Part-I (200 Questions) — Multi-Test OMR Scanner")

LAYOUT_FILE = "omr_part1_layout.json"
if not os.path.exists(LAYOUT_FILE):
    st.error("omr_part1_layout.json கோப்பு காணப்படவில்லை.")
    st.stop()

with open(LAYOUT_FILE, "r", encoding="utf-8") as f:
    LAYOUT = json.load(f)

# அனைத்து தேர்வுகளையும் தனித்தனி Folder-களில் சேமிக்கும் முதன்மை இடம்
TESTS_ROOT = "saved_tests"
os.makedirs(TESTS_ROOT, exist_ok=True)
TESTS_INDEX_FILE = os.path.join(TESTS_ROOT, "tests_index.json")

WARP_W_MM = LAYOUT["warp_width_mm"]
WARP_H_MM = LAYOUT["warp_height_mm"]
PX_PER_MM = 10  # 1850 x 2760 px
WARP_W = int(round(WARP_W_MM * PX_PER_MM))
WARP_H = int(round(WARP_H_MM * PX_PER_MM))
EXPECTED_ASPECT = WARP_W_MM / WARP_H_MM
OPTIONS = ["A", "B", "C", "D", "E"]


# ==========================================================
# Multi-Test Management Helper Functions
# ==========================================================
def load_tests_index():
    if os.path.exists(TESTS_INDEX_FILE):
        try:
            with open(TESTS_INDEX_FILE, "r", encoding="utf-8") as f:
                tests = json.load(f)
                if tests:
                    return tests
        except Exception:
            pass
    default_test = [{"id": "test_default_1", "name": "Test 1"}]
    save_tests_index(default_test)
    os.makedirs(os.path.join(TESTS_ROOT, "test_default_1"), exist_ok=True)
    return default_test


def save_tests_index(tests):
    with open(TESTS_INDEX_FILE, "w", encoding="utf-8") as f:
        json.dump(tests, f, indent=2, ensure_ascii=False)


def create_new_test(test_name):
    tests = load_tests_index()
    clean_name = test_name.strip()
    if not clean_name:
        return None
    test_id = f"test_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:18]}"
    os.makedirs(os.path.join(TESTS_ROOT, test_id), exist_ok=True)
    tests.append({"id": test_id, "name": clean_name})
    save_tests_index(tests)
    return test_id


def delete_test(test_id):
    tests = load_tests_index()
    remaining = [t for t in tests if t["id"] != test_id]
    test_dir = os.path.join(TESTS_ROOT, test_id)
    if os.path.exists(test_dir):
        shutil.rmtree(test_dir, ignore_errors=True)
    if not remaining:
        remaining = [{"id": "test_default_1", "name": "Test 1"}]
        os.makedirs(os.path.join(TESTS_ROOT, "test_default_1"), exist_ok=True)
    save_tests_index(remaining)
    return remaining[0]["id"]


def get_test_paths(test_id):
    test_dir = os.path.join(TESTS_ROOT, test_id)
    os.makedirs(test_dir, exist_ok=True)
    return (
        test_dir,
        os.path.join(test_dir, "history.json"),
        os.path.join(test_dir, "answer_key.csv"),
    )


def load_history(history_file):
    if os.path.exists(history_file):
        try:
            with open(history_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []


def save_history(history_file, records):
    with open(history_file, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)


def upsert_scan_record(test_dir, history_file, scan_id, label, summary, annotated_img, settings_sig):
    records = load_history(history_file)

    img_filename = f"scan_{scan_id}.jpg"
    audit_filename = f"audit_{scan_id}.csv"
    img_path = os.path.join(test_dir, img_filename)
    audit_path = os.path.join(test_dir, audit_filename)

    h, w = annotated_img.shape[:2]
    if w > 1000:
        scale = 1000.0 / w
        save_img = cv2.resize(annotated_img, (1000, int(h * scale)))
    else:
        save_img = annotated_img
    cv2.imwrite(img_path, save_img, [int(cv2.IMWRITE_JPEG_QUALITY), 82])

    pd.DataFrame(summary["Details"]).to_csv(audit_path, index=False)

    new_record = {
        "id": scan_id,
        "Candidate": label,
        "Scanned Time": datetime.now().strftime("%d-%m-%Y %I:%M %p"),
        "Attendance": summary["Attendance"],
        "Correct": summary["Correct"],
        "Wrong": summary["Wrong"],
        "Double Shaded": summary["Double_Shaded"],
        "Total Incorrect": summary["Total_Incorrect"],
        "Option E": summary["Option_E"],
        "Unanswered": summary["Unanswered"],
        "Total Marks": summary["Marks"],
        "img_file": img_filename,
        "audit_file": audit_filename,
        "settings_sig": settings_sig,
    }

    updated = False
    for idx, rec in enumerate(records):
        if rec["id"] == scan_id:
            if label.startswith("Camera_Scan_"):
                new_record["Candidate"] = rec["Candidate"]
            records[idx] = new_record
            updated = True
            break

    if not updated:
        records.insert(0, new_record)

    save_history(history_file, records)
    return new_record


def delete_scan_record(test_dir, history_file, scan_id):
    records = load_history(history_file)
    remaining = []
    for rec in records:
        if rec["id"] == scan_id:
            for key in ("img_file", "audit_file"):
                fpath = os.path.join(test_dir, rec.get(key, ""))
                if os.path.exists(fpath):
                    os.remove(fpath)
        else:
            remaining.append(rec)
    save_history(history_file, remaining)


def clear_test_history(test_dir, history_file):
    for rec in load_history(history_file):
        for key in ("img_file", "audit_file"):
            fpath = os.path.join(test_dir, rec.get(key, ""))
            if os.path.exists(fpath):
                os.remove(fpath)
    save_history(history_file, [])


# ==========================================================
# OMR Detection & Evaluation Logic (4mm Capsule)
# ==========================================================
def order_quad(pts):
    pts = np.array(pts, dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).flatten()
    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, bl, br], dtype=np.float32)


def find_corner_markers(image):
    orig_h, orig_w = image.shape[:2]
    scale = 1.0
    if max(orig_h, orig_w) > 1600:
        scale = 1600.0 / max(orig_h, orig_w)
        work = cv2.resize(image, (int(orig_w * scale), int(orig_h * scale)))
    else:
        work = image.copy()

    h, w = work.shape[:2]
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    blk = max(31, int(min(h, w) * 0.06) | 1)
    thresh = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, blk, 18
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_area = w * h
    candidates = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if 0.00018 * img_area < area < 0.025 * img_area:
            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = bw / float(bh)
            solidity = area / float(bw * bh)
            if 0.68 <= aspect <= 1.45 and solidity > 0.70:
                M = cv2.moments(cnt)
                if M["m00"] != 0:
                    candidates.append((M["m10"] / M["m00"], M["m01"] / M["m00"], area))

    if len(candidates) < 4:
        return None

    candidates = sorted(candidates, key=lambda c: c[2], reverse=True)[:12]
    best_quad = None
    best_score = -1

    for comb in combinations(candidates, 4):
        quad = order_quad([(c[0], c[1]) for c in comb])
        tl, tr, bl, br = quad

        top_w = np.linalg.norm(tr - tl)
        bot_w = np.linalg.norm(br - bl)
        left_h = np.linalg.norm(bl - tl)
        right_h = np.linalg.norm(br - tr)

        if min(top_w, bot_w, left_h, right_h) < 0.25 * min(w, h):
            continue
        if abs(top_w - bot_w) / max(top_w, bot_w) > 0.18:
            continue
        if abs(left_h - right_h) / max(left_h, right_h) > 0.18:
            continue

        avg_w = (top_w + bot_w) / 2.0
        avg_h = (left_h + right_h) / 2.0
        ratio = avg_w / avg_h

        if 0.48 <= ratio <= 0.88:
            areas = [c[2] for c in comb]
            consistency = min(areas) / max(areas)
            if consistency < 0.42:
                continue
            score = (avg_w * avg_h) * (1.0 - abs(ratio - EXPECTED_ASPECT)) * consistency
            if score > best_score:
                best_score = score
                best_quad = quad

    return None if best_quad is None else best_quad / scale


def check_capsule_fill(thresh, cx, cy, hw_px, hh_px):
    y1, y2 = max(0, cy - hh_px), min(thresh.shape[0], cy + hh_px + 1)
    x1, x2 = max(0, cx - hw_px), min(thresh.shape[1], cx + hw_px + 1)
    roi = thresh[y1:y2, x1:x2]
    if roi.size == 0:
        return 0.0

    mask = np.zeros(roi.shape, dtype=np.uint8)
    lcx, lcy = cx - x1, cy - y1
    r = max(2, hh_px)
    dx = max(0, hw_px - r)

    if dx > 0:
        cv2.rectangle(mask, (lcx - dx, lcy - r), (lcx + dx, lcy + r), 255, -1)
    cv2.circle(mask, (lcx - dx, lcy), r, 255, -1)
    cv2.circle(mask, (lcx + dx, lcy), r, 255, -1)

    total_px = cv2.countNonZero(mask)
    if total_px == 0:
        return 0.0
    filled_px = cv2.countNonZero(cv2.bitwise_and(roi, roi, mask=mask))
    return filled_px / float(total_px)


def draw_capsule(img, center, hw_px, hh_px, color, thickness=3):
    cx, cy = center
    r = max(2, hh_px)
    dx = max(0, hw_px - r)
    if dx > 0:
        cv2.line(img, (cx - dx, cy - r), (cx + dx, cy - r), color, thickness)
        cv2.line(img, (cx - dx, cy + r), (cx + dx, cy + r), color, thickness)
    cv2.ellipse(img, (cx - dx, cy), (r, r), 0, 90, 270, color, thickness)
    cv2.ellipse(img, (cx + dx, cy), (r, r), 0, 270, 450, color, thickness)


def evaluate_omr(image, answer_key, print_mode="color", fill_threshold=0.45, marks_per_q=1.5):
    pts_src = find_corner_markers(image)
    if pts_src is None:
        return None, None

    pts_dst = np.array([
        [0, 0],
        [WARP_W, 0],
        [0, WARP_H],
        [WARP_W, WARP_H]
    ], dtype=np.float32)

    matrix = cv2.getPerspectiveTransform(pts_src, pts_dst)
    warped = cv2.warpPerspective(image, matrix, (WARP_W, WARP_H))
    annotated = warped.copy()

    if print_mode == "color":
        channel = warped[:, :, 2]
        inner_factor = 0.86
        c_val = 18
    else:
        channel = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        inner_factor = 0.72
        c_val = 22

    blurred = cv2.GaussianBlur(channel, (3, 3), 0)
    thresh = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 101, c_val
    )

    q_hw = (LAYOUT.get("bubble_w_mm", 4.00) / 2.0) * PX_PER_MM
    q_hh = (LAYOUT.get("bubble_h_mm", 2.44) / 2.0) * PX_PER_MM
    eval_hw = max(6, int(round(q_hw * inner_factor)))
    eval_hh = max(4, int(round(q_hh * inner_factor)))
    draw_hw = int(round(q_hw)) + 3
    draw_hh = int(round(q_hh)) + 3

    att_hw = max(6, int(round((LAYOUT.get("attendance_w_mm", 4.80) / 2.0) * PX_PER_MM * inner_factor)))
    att_hh = max(5, int(round((LAYOUT.get("attendance_h_mm", 2.85) / 2.0) * PX_PER_MM * inner_factor)))
    att_draw_hw = int(round((LAYOUT.get("attendance_w_mm", 4.80) / 2.0) * PX_PER_MM)) + 3
    att_draw_hh = int(round((LAYOUT.get("attendance_h_mm", 2.85) / 2.0) * PX_PER_MM)) + 3

    att_marks = []
    for label, (mx, my) in LAYOUT.get("attendance", {}).items():
        cx, cy = int(round(mx * PX_PER_MM)), int(round(my * PX_PER_MM))
        if check_capsule_fill(thresh, cx, cy, att_hw, att_hh) >= fill_threshold:
            att_marks.append(label)
            draw_capsule(annotated, (cx, cy), att_draw_hw, att_draw_hh, (0, 200, 0), 3)

    if att_marks == ["P"]:
        attendance = "Present"
    elif att_marks == ["A"]:
        attendance = "Absent"
    elif len(att_marks) == 2:
        attendance = "Both Marked"
    else:
        attendance = "Unmarked"

    correct_cnt = wrong_cnt = double_cnt = opt_e_cnt = unanswered_cnt = 0
    details = []

    for q_num in range(1, 201):
        q_coords = LAYOUT["questions"][str(q_num)]
        shaded = []
        centers = {}

        for opt in OPTIONS:
            mx, my = q_coords[opt]
            cx, cy = int(round(mx * PX_PER_MM)), int(round(my * PX_PER_MM))
            centers[opt] = (cx, cy)
            if check_capsule_fill(thresh, cx, cy, eval_hw, eval_hh) >= fill_threshold:
                shaded.append(opt)

        correct_ans = answer_key.get(q_num, "")

        if len(shaded) == 0:
            unanswered_cnt += 1
            marked, status = "None", "Unanswered"
        elif len(shaded) > 1:
            double_cnt += 1
            marked, status = ",".join(shaded), "Double-Shaded (Wrong)"
            for opt in shaded:
                draw_capsule(annotated, centers[opt], draw_hw, draw_hh, (0, 140, 255), 3)
            if correct_ans in OPTIONS:
                draw_capsule(annotated, centers[correct_ans], draw_hw, draw_hh, (255, 0, 0), 2)
        else:
            marked = shaded[0]
            if marked == "E":
                opt_e_cnt += 1
                status = "Option E"
                draw_capsule(annotated, centers["E"], draw_hw, draw_hh, (120, 120, 120), 3)
                if correct_ans in OPTIONS:
                    draw_capsule(annotated, centers[correct_ans], draw_hw, draw_hh, (255, 0, 0), 2)
            elif marked == correct_ans:
                correct_cnt += 1
                status = "Correct"
                draw_capsule(annotated, centers[marked], draw_hw, draw_hh, (0, 190, 0), 3)
            else:
                wrong_cnt += 1
                status = "Wrong"
                draw_capsule(annotated, centers[marked], draw_hw, draw_hh, (0, 0, 255), 3)
                if correct_ans in OPTIONS:
                    draw_capsule(annotated, centers[correct_ans], draw_hw, draw_hh, (255, 0, 0), 2)

        details.append({
            "Question": q_num,
            "Marked": marked,
            "Answer_Key": correct_ans,
            "Status": status
        })

    total_marks = round(correct_cnt * marks_per_q, 2)
    return {
        "Attendance": attendance,
        "Correct": correct_cnt,
        "Wrong": wrong_cnt,
        "Double_Shaded": double_cnt,
        "Total_Incorrect": wrong_cnt + double_cnt,
        "Option_E": opt_e_cnt,
        "Unanswered": unanswered_cnt,
        "Marks": total_marks,
        "Details": details
    }, annotated


# ==========================================================
# Sidebar: Multi-Test Selector + Per-Test Answer Key
# ==========================================================
tests_list = load_tests_index()
test_ids = [t["id"] for t in tests_list]
id_to_name = {t["id"]: t["name"] for t in tests_list}

if "test_selector" not in st.session_state or st.session_state.test_selector not in test_ids:
    st.session_state.test_selector = test_ids[0]

with st.sidebar:
    st.header("1. Test Manager (Multi-Test)")

    active_test_id = st.selectbox(
        "Active Test தேர்ந்தெடுக்கவும்",
        options=test_ids,
        format_func=lambda tid: id_to_name[tid],
        key="test_selector"
    )
    active_test_name = id_to_name[active_test_id]

    with st.expander("➕ புதிய Test உருவாக்க / நீக்க"):
        new_t_name = st.text_input("புதிய Test பெயர்", placeholder="எ.கா: Mock Test 2 - Dec 12")
        if st.button("Create New Test", type="primary", use_container_width=True):
            if new_t_name.strip():
                created_id = create_new_test(new_t_name)
                st.session_state.test_selector = created_id
                st.rerun()
            else:
                st.warning("Test பெயரை டைப் செய்யவும்.")

        if len(tests_list) > 1:
            st.divider()
            if st.button(f"Delete '{active_test_name}'", use_container_width=True):
                fallback_id = delete_test(active_test_id)
                st.session_state.test_selector = fallback_id
                st.rerun()

    st.divider()
    st.header(f"2. Answer Key ({active_test_name})")

    TEST_DIR, HISTORY_FILE, SAVED_KEY_FILE = get_test_paths(active_test_id)

    # ஒவ்வொரு தேர்வுக்கும் தனி Uploader Key இருப்பதால் Answer Key ஒன்றுடன் ஒன்று கலக்காது
    uploaded_key = st.file_uploader(
        f"Upload CSV Key for '{active_test_name}'",
        type=["csv"],
        key=f"key_uploader_{active_test_id}"
    )
    if uploaded_key is not None:
        with open(SAVED_KEY_FILE, "wb") as kf:
            kf.write(uploaded_key.getvalue())
        st.success(f"'{active_test_name}' Answer Key சேமிக்கப்பட்டது!")

    answer_key = None
    key_hash = "nokey"
    if os.path.exists(SAVED_KEY_FILE):
        try:
            with open(SAVED_KEY_FILE, "rb") as kf:
                key_hash = hashlib.md5(kf.read()).hexdigest()[:8]
            df_key = pd.read_csv(SAVED_KEY_FILE)
            df_key.columns = [c.strip().lower() for c in df_key.columns]
            answer_key = {
                int(row[df_key.columns[0]]): str(row[df_key.columns[1]]).strip().upper()
                for _, row in df_key.iterrows()
            }
            st.info(f"Active Key: {len(answer_key)} கேள்விகள் தயார்")
        except Exception:
            st.error("Answer Key கோப்பைப் படிக்க முடியவில்லை. மீண்டும் Upload செய்யவும்.")
    else:
        st.warning(f"'{active_test_name}'-க்கு இன்னும் Answer Key Upload செய்யவில்லை.")

    st.divider()
    st.header("3. Scanner Settings")
    mode_choice = st.radio(
        "OMR Print Mode",
        ["Color Print (Pink/Magenta OMR)", "Black & White / Photocopy"]
    )
    print_mode = "color" if "Color" in mode_choice else "bw"
    marks_per_q = st.number_input("Marks per Question", min_value=0.5, max_value=5.0, value=1.5, step=0.5)
    sensitivity = st.slider("Shading Sensitivity", 0.25, 0.75, 0.45, 0.05)

settings_sig = f"{active_test_id}_{key_hash}_{print_mode}_{sensitivity}_{marks_per_q}"
saved_records = load_history(HISTORY_FILE)

# எந்தத் தேர்வு இப்போது Active-ல் உள்ளது என்பதைத் தெளிவாகக் காட்டும் Banner
st.info(
    f"**Active Test:** {active_test_name}  |  "
    f"**Answer Key:** {'Ready (' + str(len(answer_key)) + ' Q)' if answer_key else 'Not Uploaded'}  |  "
    f"**Saved Papers:** {len(saved_records)}"
)

# ==========================================================
# 3 Tabs: Camera | Upload | Saved Scans (Per Active Test)
# ==========================================================
tab_cam, tab_upload, tab_saved = st.tabs([
    "Direct Mobile Camera",
    "Upload / HD Camera",
    f"Saved Scans ({len(saved_records)})"
])

# --- Tab 1: Direct Mobile Camera ---
with tab_cam:
    if not answer_key:
        st.warning(f"இடதுபுற Menu (>>) திறந்து '{active_test_name}'-க்கான Answer Key CSV-ஐ Upload செய்யவும்.")
    else:
        cand_name = st.text_input(
            "Candidate Name / Register No",
            placeholder="எ.கா: Vigneshwaran V - 1042",
            key=f"cand_name_{active_test_id}"
        )
        cam_photo = st.camera_input(
            f"OMR தாளைப் போட்டோ எடுக்கவும் ({active_test_name})",
            key=f"cam_input_{active_test_id}"
        )

        if cam_photo is not None:
            raw_bytes = cam_photo.getvalue()
            scan_id = hashlib.md5(raw_bytes).hexdigest()[:12]
            existing = next((r for r in load_history(HISTORY_FILE) if r["id"] == scan_id), None)

            if existing and existing.get("settings_sig") == settings_sig:
                rec = existing
            else:
                file_bytes = np.frombuffer(raw_bytes, dtype=np.uint8)
                img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                summary, annotated_img = evaluate_omr(
                    img, answer_key, print_mode, sensitivity, marks_per_q
                )
                if summary is None:
                    st.error("4 மூலை கருப்பு சதுரங்கள் தெளிவாகத் தெரியவில்லை. நேராகப் போட்டோ எடுக்கவும்.")
                    rec = None
                else:
                    label = cand_name.strip() or f"Camera_Scan_{len(load_history(HISTORY_FILE)) + 1}"
                    rec = upsert_scan_record(
                        TEST_DIR, HISTORY_FILE, scan_id, label, summary, annotated_img, settings_sig
                    )
                    st.toast(f"'{active_test_name}'-ல் சேமிக்கப்பட்டது!")

            if rec:
                st.success(
                    f"[{active_test_name}] {rec['Candidate']} | Correct: {rec['Correct']}/200 | "
                    f"Marks: {rec['Total Marks']} | Attendance: {rec['Attendance']}"
                )
                m1, m2, m3, m4, m5, m6 = st.columns(6)
                m1.metric("Correct", rec["Correct"])
                m2.metric("Wrong", rec["Wrong"])
                m3.metric("Double Shaded", rec["Double Shaded"])
                m4.metric("Option E", rec["Option E"])
                m5.metric("Unanswered", rec["Unanswered"])
                m6.metric("Marks", rec["Total Marks"])

                img_path = os.path.join(TEST_DIR, rec["img_file"])
                if os.path.exists(img_path):
                    st.image(
                        img_path,
                        caption="Green: Correct | Red: Wrong | Orange: Double-Shaded | Blue: Actual Key | Grey: Option E",
                        use_container_width=True
                    )

# --- Tab 2: Upload / HD Camera ---
with tab_upload:
    if not answer_key:
        st.warning(f"இடதுபுற Menu (>>) திறந்து '{active_test_name}'-க்கான Answer Key CSV-ஐ Upload செய்யவும்.")
    else:
        omr_files = st.file_uploader(
            f"Upload OMR Images for '{active_test_name}' (JPG/PNG)",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            key=f"omr_uploader_{active_test_id}"
        )

        if omr_files:
            for file in omr_files:
                raw_bytes = file.getvalue()
                scan_id = hashlib.md5(raw_bytes).hexdigest()[:12]
                existing = next((r for r in load_history(HISTORY_FILE) if r["id"] == scan_id), None)

                if existing and existing.get("settings_sig") == settings_sig:
                    rec = existing
                else:
                    file_bytes = np.frombuffer(raw_bytes, dtype=np.uint8)
                    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                    summary, annotated_img = evaluate_omr(
                        img, answer_key, print_mode, sensitivity, marks_per_q
                    )
                    if summary is None:
                        st.error(f"{file.name}: 4 மூலை கருப்பு சதுரங்கள் தெளிவாகத் தெரியவில்லை.")
                        continue
                    label = os.path.splitext(file.name)[0]
                    rec = upsert_scan_record(
                        TEST_DIR, HISTORY_FILE, scan_id, label, summary, annotated_img, settings_sig
                    )

                with st.expander(
                    f"{rec['Candidate']} — Correct: {rec['Correct']}/200 | Marks: {rec['Total Marks']}",
                    expanded=True
                ):
                    m1, m2, m3, m4, m5, m6 = st.columns(6)
                    m1.metric("Correct", rec["Correct"])
                    m2.metric("Wrong", rec["Wrong"])
                    m3.metric("Double Shaded", rec["Double Shaded"])
                    m4.metric("Option E", rec["Option E"])
                    m5.metric("Unanswered", rec["Unanswered"])
                    m6.metric("Marks", rec["Total Marks"])

                    img_path = os.path.join(TEST_DIR, rec["img_file"])
                    if os.path.exists(img_path):
                        st.image(img_path, use_container_width=True)

# --- Tab 3: Saved Scans (Selected Test Only) ---
with tab_saved:
    records = load_history(HISTORY_FILE)
    if not records:
        st.info(f"'{active_test_name}'-ல் இதுவரை எந்த OMR தாளும் சேமிக்கப்படவில்லை.")
    else:
        st.subheader(f"{active_test_name} — சேமிக்கப்பட்ட தாள்கள் ({len(records)})")

        summary_cols = [
            "Candidate", "Scanned Time", "Attendance", "Correct", "Wrong",
            "Double Shaded", "Total Incorrect", "Option E", "Unanswered", "Total Marks"
        ]
        summary_df = pd.DataFrame(records)[summary_cols]
        st.dataframe(summary_df, use_container_width=True)

        safe_test_fname = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in active_test_name)
        b1, b2 = st.columns(2)
        with b1:
            st.download_button(
                f"Download '{active_test_name}' Results (CSV)",
                summary_df.to_csv(index=False).encode("utf-8"),
                f"{safe_test_fname}_results_{datetime.now().strftime('%Y%m%d')}.csv",
                "text/csv",
                type="primary",
                use_container_width=True
            )
        with b2:
            if st.button(f"Clear '{active_test_name}' Scans", use_container_width=True):
                clear_test_history(TEST_DIR, HISTORY_FILE)
                st.rerun()

        st.divider()
        for rec in records:
            with st.expander(
                f"{rec['Candidate']} — Correct: {rec['Correct']}/200 | Marks: {rec['Total Marks']} ({rec['Scanned Time']})"
            ):
                m1, m2, m3, m4, m5, m6 = st.columns(6)
                m1.metric("Correct", rec["Correct"])
                m2.metric("Wrong", rec["Wrong"])
                m3.metric("Double Shaded", rec["Double Shaded"])
                m4.metric("Option E", rec["Option E"])
                m5.metric("Unanswered", rec["Unanswered"])
                m6.metric("Marks", rec["Total Marks"])

                img_path = os.path.join(TEST_DIR, rec.get("img_file", ""))
                if os.path.exists(img_path):
                    st.image(
                        img_path,
                        caption="Green: Correct | Red: Wrong | Orange: Double-Shaded | Blue: Actual Key | Grey: Option E",
                        use_container_width=True
                    )

                c_dl, c_del = st.columns(2)
                audit_path = os.path.join(TEST_DIR, rec.get("audit_file", ""))
                with c_dl:
                    if os.path.exists(audit_path):
                        with open(audit_path, "rb") as af:
                            st.download_button(
                                "Download 200-Q Audit CSV",
                                af.read(),
                                f"{safe_test_fname}_audit_{rec['Candidate'].replace(' ', '_')}.csv",
                                "text/csv",
                                key=f"hist_dl_{active_test_id}_{rec['id']}",
                                use_container_width=True
                            )
                with c_del:
                    if st.button(
                        "Delete This Scan",
                        key=f"hist_del_{active_test_id}_{rec['id']}",
                        use_container_width=True
                    ):
                        delete_scan_record(TEST_DIR, HISTORY_FILE, rec["id"])
                        st.rerun()
