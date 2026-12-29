#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Локальный сканер изображений и генератор двуязычного (EN/RU) винтажного шрифта на fontTools.

Работает в ОДНОМ стандартном процессе Python (без FontForge и без конфликта MinGW/MSVC на Windows!):
  1. Автоматический сканер папки с исходными изображениями (EasyOCR + OpenCV),
     вырезка текстовых блоков, очистка и центрирование на холст 128×128,
     визуальная сетка проверки (matplotlib).
  2. Поддержка уже подготовленных файлов A.png, C.png, ... и листов с буквами.
  3. Восстановление недостающей латиницы, полной кириллицы, цифр 0–9 и пунктуации
     с органическими клювами-засечками C/F/G и чистыми стыками У/Ж/K/Y.
  4. Финальная упаковка валидного .ttf или .otf через чистый PyPI-пакет fontTools
     (SVGPath + TransformPen + Cu2QuPen + Area/ReverseContour + FontBuilder).

Примеры запуска:
    python font_restore_cli.py ./raw_cards ./out/VintageFont.ttf --blur 1.5 --max-points 140
    python font_restore_cli.py ./raw_cards ./out/VintageFont.otf --roi-start 0.0 --save-dataset ./extracted
    python font_restore_cli.py ./my_letters ./out/VintageFont.ttf --no-ocr --blur 1.2 --max-points 160
"""

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
from collections import deque
from pathlib import Path

CANVAS_SIZE = 128
PADDING = 16
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

def _parse_args():
    p = argparse.ArgumentParser(
        description="Автоматическое сканирование изображений (EasyOCR + OpenCV), восстановление и упаковка двуязычного шрифта через fontTools."
    )
    p.add_argument(
        "input_path",
        help="Путь к папке с изображениями (исходными карточками/страницами или готовыми буквами A.png...) либо к одному изображению.",
    )
    p.add_argument(
        "output_font",
        help="Путь к выходному файлу шрифта (например, ./out/MyFont.ttf или ./out/MyFont.otf).",
    )
    p.add_argument(
        "--blur",
        type=float,
        default=1.5,
        help="Степень размытия (Gaussian blur) букв перед векторизацией (по умолчанию: 1.5; 0 — без размытия).",
    )
    p.add_argument(
        "--max-points",
        type=int,
        default=0,
        help="Максимальное число точек контура для одного символа (0 — без ограничения).",
    )
    p.add_argument(
        "--font-name",
        type=str,
        default="",
        help="Имя семейства шрифта (по умолчанию берётся из имени выходного файла).",
    )
    p.add_argument(
        "--chars",
        type=str,
        default="",
        help="Порядок букв при нарезке одного листа без OCR (напр. ACDEFGHIJLMNOPRSTUVW).",
    )
    p.add_argument(
        "--turdsize",
        type=int,
        default=18,
        help="Порог подавления мелкого шума для Potrace (по умолчанию: 18).",
    )
    p.add_argument(
        "--preview",
        type=str,
        default="",
        help="Необязательный путь для сохранения PNG-образца сгенерированного шрифта.",
    )
    scan_grp = p.add_mutually_exclusive_group()
    scan_grp.add_argument(
        "--scan",
        action="store_true",
        help="Принудительно запустить OCR-сканер (EasyOCR + OpenCV), даже если в папке уже есть A.png, C.png...",
    )
    scan_grp.add_argument(
        "--no-ocr",
        action="store_true",
        help="Отключить OCR-сканер и читать только готовые файлы A.png... или нарезать лист по компонентам.",
    )
    p.add_argument(
        "--roi-start",
        type=float,
        default=None,
        help="Вертикальное начало зоны поиска текста (доля высоты 0.0..0.95; по умолчанию 0.84 с авто-повтором по всему кадру, если текст не найден).",
    )
    p.add_argument(
        "--conf",
        type=float,
        default=0.35,
        help="Минимальная уверенность EasyOCR для текстового блока (по умолчанию: 0.35).",
    )
    p.add_argument(
        "--lang",
        type=str,
        default="en",
        help="Языки EasyOCR через запятую (по умолчанию: en).",
    )
    p.add_argument(
        "--cpu",
        action="store_true",
        help="Принудительно запускать EasyOCR на CPU (без GPU/CUDA).",
    )
    p.add_argument(
        "--save-dataset",
        type=str,
        default="",
        help="Каталог для сохранения вырезанных текстовых блоков (cropped_blocks) и очищенных букв (my_letters).",
    )
    p.add_argument(
        "--dataset-preview",
        type=str,
        default="",
        help="Путь для сохранения PNG-сетки визуальной проверки извлечённых букв (по умолчанию: <output>_dataset.png при OCR-сканировании).",
    )
    p.add_argument(
        "--show-dataset",
        action="store_true",
        help="Открыть интерактивное окно matplotlib с сеткой извлечённых букв после сканирования.",
    )
    return p.parse_args()

args = _parse_args()

if args.blur < 0:
    sys.exit("Ошибка: параметр --blur не может быть отрицательным.")
if args.max_points < 0:
    sys.exit("Ошибка: параметр --max-points не может быть отрицательным.")
if args.roi_start is not None and not (0.0 <= args.roi_start < 0.98):
    sys.exit("Ошибка: параметр --roi-start должен быть в диапазоне [0.0, 0.98).")
if not (0.0 <= args.conf <= 1.0):
    sys.exit("Ошибка: параметр --conf должен быть в диапазоне [0.0, 1.0].")
if not os.path.exists(args.input_path):
    sys.exit(f"Ошибка: входной путь не найден: {args.input_path}")

try:
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter, ImageFont
except ImportError as exc:
    sys.exit(
        f"Не хватает Python-пакета ({exc}). Установите зависимости: pip install -r requirements.txt"
    )

try:
    from fontTools.fontBuilder import FontBuilder
    from fontTools.pens.boundsPen import BoundsPen
    from fontTools.pens.cu2quPen import Cu2QuPen
    from fontTools.pens.recordingPen import RecordingPen
    from fontTools.pens.reverseContourPen import ReverseContourPen
    from fontTools.pens.t2CharStringPen import T2CharStringPen
    from fontTools.pens.transformPen import TransformPen
    from fontTools.pens.ttGlyphPen import TTGlyphPen
    from fontTools.svgLib.path import SVGPath
except ImportError as exc:
    sys.exit(
        f"Не найден пакет fontTools ({exc}). Установите зависимости: pip install -r requirements.txt"
    )

if shutil.which("potrace") is None:
    sys.exit(
        "Не найдена утилита potrace в PATH.\n"
        "  Windows: скачайте potrace.exe и добавьте папку с ним в PATH\n"
        "  Ubuntu/Debian: sudo apt install potrace\n"
        "  macOS (Homebrew): brew install potrace"
    )

CLI_INPUT = os.path.abspath(args.input_path)
out_ttf = os.path.abspath(args.output_font)
IS_OTF = os.path.splitext(out_ttf)[1].lower() == ".otf"
CLI_BLUR = float(args.blur)
CLI_MAX_POINTS = int(args.max_points)
CLI_CHARS = "".join([c for c in args.chars.upper() if "A" <= c <= "Z"])
CLI_TURDSIZE = max(1, int(args.turdsize))
PREVIEW_PATH = os.path.abspath(args.preview) if args.preview else ""
FORCE_SCAN = bool(args.scan)
DISABLE_OCR = bool(args.no_ocr)
CLI_ROI_START = args.roi_start
CLI_CONF = float(args.conf)
CLI_LANGS = [x.strip() for x in args.lang.split(",") if x.strip()] or ["en"]
FORCE_CPU = bool(args.cpu)
SAVE_DATASET_DIR = os.path.abspath(args.save_dataset) if args.save_dataset else ""
DATASET_PREVIEW_PATH = os.path.abspath(args.dataset_preview) if args.dataset_preview else ""
SHOW_DATASET = bool(args.show_dataset)

raw_name = args.font_name.strip() or os.path.splitext(os.path.basename(out_ttf))[0]
font_name = "".join([c for c in raw_name if c.isalnum()]) or "CustomVintageBilingual"
thick_ratio_meta = 0.165

os.makedirs(os.path.dirname(out_ttf) or ".", exist_ok=True)
_TMP_CTX = tempfile.TemporaryDirectory(prefix="font_restore_")
work_dir = _TMP_CTX.name

# ---------------------------------------------------------------------------
# 0. Автоматический сканер изображений: EasyOCR + OpenCV + визуальная проверка
# ---------------------------------------------------------------------------

def _imwrite_unicode(path, img_arr):
    """Безопасное сохранение PNG с поддержкой кириллических путей (включая Windows)."""
    ok, buf = cv2.imencode(".png", img_arr)
    if ok:
        buf.tofile(path)
    return ok

def _imread_unicode(path, flags=None):
    if flags is None:
        flags = cv2.IMREAD_COLOR
    data = np.fromfile(path, dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)

def clean_and_center_glyph(crop_gray, component_mask):
    """Очищает отдельный символ от шума, выравнивает полярность и центрирует на холст 128×128."""
    h, w = crop_gray.shape
    if h == 0 or w == 0:
        return None
    scale = max(1, int(200 / max(h, w)))
    if scale > 1:
        crop_gray = cv2.resize(crop_gray, (w * scale, h * scale), interpolation=cv2.INTER_CUBIC)
        component_mask = cv2.resize(component_mask, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)

    blurred = cv2.GaussianBlur(crop_gray, (3, 3), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    border_pixels = np.concatenate([binary[0, :], binary[-1, :], binary[:, 0], binary[:, -1]])
    if np.mean(border_pixels) < 127:
        binary = cv2.bitwise_not(binary)

    isolated = np.full_like(binary, 255)
    isolated[component_mask > 0] = binary[component_mask > 0]

    coords = cv2.findNonZero(cv2.bitwise_not(isolated))
    if coords is None:
        return None
    x, y, bw, bh = cv2.boundingRect(coords)
    glyph = isolated[y:y+bh, x:x+bw]

    target_size = CANVAS_SIZE - 2 * PADDING
    ratio = target_size / max(bw, bh)
    new_w, new_h = max(1, int(bw * ratio)), max(1, int(bh * ratio))
    resized = cv2.resize(glyph, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.full((CANVAS_SIZE, CANVAS_SIZE), 255, dtype=np.uint8)
    x_offset = (CANVAS_SIZE - new_w) // 2
    y_offset = (CANVAS_SIZE - new_h) // 2
    canvas[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = resized
    return canvas

def _save_dataset_verification_grid(dataset_dir, out_png, show_window=False):
    """Формирует визуальную сетку извлечённых уникальных букв (matplotlib)."""
    unique_files = sorted([
        f for f in os.listdir(dataset_dir)
        if f.lower().endswith(".png") and "_" not in f
    ])
    if not unique_files:
        return
    try:
        import matplotlib
        if not show_window:
            matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("Предупреждение: matplotlib не установлен, сетка проверки датасета пропущена.")
        return

    cols = min(8, len(unique_files))
    rows = (len(unique_files) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(max(4, cols * 1.5), max(2.2, rows * 1.6)))
    flat_axes = np.array(axes).reshape(-1)
    for i, ax in enumerate(flat_axes):
        if i < len(unique_files):
            g_img = _imread_unicode(os.path.join(dataset_dir, unique_files[i]), cv2.IMREAD_GRAYSCALE)
            if g_img is not None:
                ax.imshow(g_img, cmap="gray", vmin=0, vmax=255)
            ax.set_title(Path(unique_files[i]).stem, fontsize=11, fontweight="bold")
        ax.axis("off")
    plt.tight_layout()
    if out_png:
        os.makedirs(os.path.dirname(out_png) or ".", exist_ok=True)
        fig.savefig(out_png, dpi=150)
        print(f"Сетка проверки датасета сохранена: {out_png}")
    if show_window:
        plt.show()
    plt.close(fig)

def scan_images_with_ocr(image_paths):
    """Вырезает текстовые блоки (EasyOCR), чистит буквы (OpenCV) и строит проверочную сетку."""
    global cv2
    try:
        import cv2 as _cv2
        cv2 = _cv2
    except ImportError as exc:
        sys.exit(
            f"Для автоматического OCR-сканирования требуется opencv-python ({exc}).\n"
            "Установите зависимости: pip install -r requirements.txt"
        )
    try:
        import easyocr
    except ImportError as exc:
        sys.exit(
            f"Для автоматического OCR-сканирования требуется easyocr ({exc}).\n"
            "Установите зависимости: pip install -r requirements.txt"
        )

    if SAVE_DATASET_DIR:
        blocks_dir = os.path.join(SAVE_DATASET_DIR, "cropped_blocks")
        dataset_dir = os.path.join(SAVE_DATASET_DIR, "my_letters")
        for folder in (blocks_dir, dataset_dir):
            if os.path.exists(folder):
                shutil.rmtree(folder)
            os.makedirs(folder, exist_ok=True)
    else:
        blocks_dir = os.path.join(work_dir, "cropped_blocks")
        dataset_dir = os.path.join(work_dir, "my_letters")
        os.makedirs(blocks_dir, exist_ok=True)
        os.makedirs(dataset_dir, exist_ok=True)

    use_gpu = not FORCE_CPU
    if use_gpu:
        try:
            reader = easyocr.Reader(CLI_LANGS, gpu=True)
        except Exception:
            print("GPU недоступен — переключение EasyOCR на CPU.")
            reader = easyocr.Reader(CLI_LANGS, gpu=False)
    else:
        reader = easyocr.Reader(CLI_LANGS, gpu=False)

    roi_attempts = [CLI_ROI_START] if CLI_ROI_START is not None else [0.84, 0.0]
    extracted_blocks = []
    saved_chars = {}

    for attempt_idx, roi_start in enumerate(roi_attempts):
        if attempt_idx > 0:
            print(f"В нижней зоне ({roi_attempts[0]:.2f}–1.00) текст не найден — повторное сканирование по всему кадру...")
        extracted_blocks.clear()
        for img_path in image_paths:
            img = _imread_unicode(img_path, cv2.IMREAD_COLOR)
            if img is None:
                continue
            H, W = img.shape[:2]
            y_start = int(H * roi_start)
            roi = img[y_start:H, 0:W]
            if roi.size == 0:
                continue
            results = reader.readtext(roi)
            base_name = Path(img_path).stem

            for idx, (bbox, text, conf) in enumerate(results):
                clean_str = "".join([c for c in text if c.isascii() and c.isalpha()]).upper()
                if conf < CLI_CONF or len(clean_str) < 2:
                    continue
                pts = np.array(bbox, dtype=np.int32)
                x1, y1 = max(0, int(pts[:, 0].min()) - 3), max(0, int(pts[:, 1].min()) - 3)
                x2, y2 = min(roi.shape[1], int(pts[:, 0].max()) + 3), min(roi.shape[0], int(pts[:, 1].max()) + 3)
                text_block = roi[y1:y2, x1:x2]
                if text_block.size > 0:
                    block_path = os.path.join(blocks_dir, f"{base_name}_b{idx}_{clean_str}.png")
                    _imwrite_unicode(block_path, text_block)
                    extracted_blocks.append((block_path, clean_str))

        saved_chars.clear()
        for f_old in os.listdir(dataset_dir):
            if f_old.lower().endswith(".png"):
                try:
                    os.remove(os.path.join(dataset_dir, f_old))
                except OSError:
                    pass

        for block_path, clean_str in extracted_blocks:
            block_img = _imread_unicode(block_path, cv2.IMREAD_GRAYSCALE)
            if block_img is None:
                continue
            _, block_bin = cv2.threshold(
                cv2.GaussianBlur(block_img, (3, 3), 0),
                0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
            )
            num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(block_bin, connectivity=8)

            letter_boxes = []
            block_h, block_w = block_img.shape
            for i in range(1, num_labels):
                lx, ly, lw, lh, area = stats[i]
                aspect_ratio = lw / float(max(1, lh))
                if (block_h * 0.40 <= lh <= block_h * 0.92) and (0.15 <= aspect_ratio <= 1.55) and (area >= 20):
                    if lx > 0 and (lx + lw) < block_w:
                        letter_boxes.append((i, lx, ly, lw, lh))

            letter_boxes.sort(key=lambda b: b[1])
            if len(letter_boxes) != len(clean_str):
                continue

            for char_label, (comp_id, lx, ly, lw, lh) in zip(clean_str, letter_boxes):
                pad = 2
                y1, y2 = max(0, ly - pad), min(block_h, ly + lh + pad)
                x1, x2 = max(0, lx - pad), min(block_w, lx + lw + pad)
                comp_mask = (labels[y1:y2, x1:x2] == comp_id).astype(np.uint8) * 255
                final_glyph = clean_and_center_glyph(block_img[y1:y2, x1:x2], comp_mask)

                if final_glyph is not None:
                    fname = f"{char_label}.png" if char_label not in saved_chars else f"{char_label}_{saved_chars[char_label]}.png"
                    saved_chars[char_label] = saved_chars.get(char_label, 0) + 1
                    _imwrite_unicode(os.path.join(dataset_dir, fname), final_glyph)

        if saved_chars:
            break

    print(f"Собрано уникальных букв (OCR): {len(saved_chars)} -> {sorted(saved_chars.keys())}")
    if SAVE_DATASET_DIR:
        print(f"Вырезанные блоки: {blocks_dir}")
        print(f"Очищенные буквы:  {dataset_dir}")

    grid_out = DATASET_PREVIEW_PATH or f"{os.path.splitext(out_ttf)[0]}_dataset.png"
    if saved_chars:
        _save_dataset_verification_grid(dataset_dir, grid_out, show_window=SHOW_DATASET)

    loaded = {}
    for ch in sorted(saved_chars.keys()):
        m = load_binary_mask(os.path.join(dataset_dir, f"{ch}.png"))
        if m is not None:
            loaded[ch] = m
    return loaded

def _extract_components_from_mask(ink):
    """Резервная сегментация готового листа с буквами (без OCR/cv2)."""
    h, w = ink.shape
    vis = np.zeros((h, w), dtype=bool)
    comps = []
    for y in range(h):
        row = ink[y]
        vrow = vis[y]
        for x in range(w):
            if row[x] and not vrow[x]:
                q = deque([(y, x)])
                vrow[x] = True
                y0 = y1 = y
                x0 = x1 = x
                area = 0
                while q:
                    cy, cx = q.popleft()
                    area += 1
                    if cy < y0: y0 = cy
                    if cy > y1: y1 = cy
                    if cx < x0: x0 = cx
                    if cx > x1: x1 = cx
                    for ny in (cy - 1, cy, cy + 1):
                        if 0 <= ny < h:
                            for nx in (cx - 1, cx, cx + 1):
                                if 0 <= nx < w and ink[ny, nx] and not vis[ny, nx]:
                                    vis[ny, nx] = True
                                    q.append((ny, nx))
                ch_h = y1 - y0 + 1
                ch_w = x1 - x0 + 1
                if area >= 24 and ch_h >= 14 and ch_w >= 5:
                    comps.append((y0, x0, y1 + 1, x1 + 1, area))

    if not comps:
        return []

    max_h = max(c[2] - c[0] for c in comps)
    glyph_comps = [c for c in comps if (c[2] - c[0]) >= max_h * 0.42]
    if not glyph_comps:
        glyph_comps = comps

    glyph_comps.sort(key=lambda c: (c[0] + c[2]) * 0.5)
    med_h = float(np.median([c[2] - c[0] for c in glyph_comps]))
    rows = []
    for c in glyph_comps:
        cy = 0.5 * (c[0] + c[2])
        placed = False
        for r in rows:
            if abs(cy - r["cy"]) <= med_h * 0.65:
                r["items"].append(c)
                r["cy"] = float(np.mean([0.5 * (it[0] + it[2]) for it in r["items"]]))
                placed = True
                break
        if not placed:
            rows.append({"cy": cy, "items": [c]})

    ordered = []
    for r in sorted(rows, key=lambda it: it["cy"]):
        for (y0, x0, y1, x1, _) in sorted(r["items"], key=lambda it: it[1]):
            ordered.append(ink[y0:y1, x0:x1])
    return ordered

def load_masks_from_input(input_path, char_map=""):
    if os.path.isdir(input_path):
        all_images = [
            os.path.join(input_path, f)
            for f in sorted(os.listdir(input_path))
            if Path(f).suffix.lower() in IMAGE_EXTS and not f.startswith("_")
        ]
        if not all_images:
            return {}

        prepared_files = [
            p for p in all_images
            if len(Path(p).stem) == 1 and "A" <= Path(p).stem.upper() <= "Z"
        ]
        if FORCE_SCAN or (not DISABLE_OCR and not prepared_files):
            print(f"Запуск автоматического OCR-сканера для {len(all_images)} изображений...")
            return scan_images_with_ocr(all_images)

        loaded = {}
        for p in prepared_files:
            ch = Path(p).stem.upper()
            m = load_binary_mask(p)
            if m is not None:
                loaded[ch] = m
        return loaded

    if Path(input_path).suffix.lower() not in IMAGE_EXTS:
        return {}

    stem = Path(input_path).stem.upper()
    if FORCE_SCAN:
        return scan_images_with_ocr([input_path])

    if not DISABLE_OCR and not (len(stem) == 1 and "A" <= stem <= "Z"):
        try:
            ocr_masks = scan_images_with_ocr([input_path])
            if ocr_masks:
                return ocr_masks
        except SystemExit:
            print("EasyOCR/OpenCV не найдены — переход к резервной нарезке листа по компонентам.")

    full_mask = load_binary_mask(input_path)
    if full_mask is None:
        return {}

    parts = _extract_components_from_mask(full_mask)
    loaded = {}
    if len(parts) <= 1 and len(stem) == 1 and "A" <= stem <= "Z":
        loaded[stem] = full_mask
        return loaded

    if not parts:
        return {}

    if char_map:
        labels = char_map
    elif len(parts) == 20:
        labels = "ACDEFGHIJLMNOPRSTUVW"
    elif len(parts) == 26:
        labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    else:
        labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    for ch, part in zip(labels, parts):
        ys, xs = np.where(part)
        if len(ys):
            loaded[ch] = part[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    return loaded

# 1. Загрузка бинарных масок и измерение реальных метрик датасета (CV)
# ---------------------------------------------------------------------------

H_TOP = 700.0
H_MID = 350.0
X_HEIGHT = 525.0

CANVAS_W = 1320
CANVAS_H = 1080
ORIGIN_X = 280.0   # font x=0 -> pixel x=280
ORIGIN_Y = 890.0   # font y=0 -> pixel y=890 (y=700 -> py=190, y=-140 -> py=1030)

def compute_otsu_threshold(arr):
    hist, _ = np.histogram(arr, bins=256, range=(0, 256))
    total = arr.size
    sum_total = float(np.dot(np.arange(256), hist))
    sum_bg, w_bg, best_var, thresh = 0.0, 0.0, -1.0, 128
    for t in range(256):
        w_bg += hist[t]
        if w_bg == 0:
            continue
        w_fg = total - w_bg
        if w_fg == 0:
            break
        sum_bg += t * hist[t]
        m_bg = sum_bg / w_bg
        m_fg = (sum_total - sum_bg) / w_fg
        var = w_bg * w_fg * (m_bg - m_fg) ** 2
        if var > best_var:
            best_var = var
            thresh = t
    return int(max(85, min(195, thresh)))

def load_binary_mask(png_path):
    """Загружает PNG с безопасным композитингом альфа-канала на белый фон и Otsu-порогом."""
    im = Image.open(png_path)
    if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        gray = Image.alpha_composite(bg, rgba).convert("L")
    else:
        gray = im.convert("L")

    arr = np.asarray(gray, dtype=np.uint8)
    thresh = compute_otsu_threshold(arr)
    ink = arr < thresh

    ys, xs = np.where(ink)
    if len(ys) == 0:
        return None
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    return ink[y0:y1, x0:x1]

def runs_1d(vec):
    padded = np.concatenate(([False], vec, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    return [(int(s), int(e), int(e - s)) for s, e in zip(starts, ends)]

def measure_dataset_metrics(masks):
    """Точно измеряет насыщенность (толщину стволов/перекладин), засечки и шероховатость датасета."""
    stem_samples = []
    bar_samples = []
    serif_ext_samples = []
    width_samples = []
    rough_samples = []

    for ch in ("H", "E", "F", "L", "P", "R", "D", "T", "I", "O"):
        if ch not in masks:
            continue
        m = masks[ch]
        h, w = m.shape
        if h < 12 or w < 4:
            continue
        scale = H_TOP / float(h)
        y_a, y_b = int(h * 0.34), int(h * 0.66)
        left_edges = []
        for y in range(y_a, y_b):
            rs = runs_1d(m[y, :])
            if not rs:
                continue
            if ch == "I":
                # Берём реальную ширину ствола I (без засечек, средняя полоса)
                for _, _, ln in rs:
                    if 0.10 * h <= ln <= 0.30 * h:
                        stem_samples.append(ln * scale)
            elif ch == "T":
                for _, _, ln in rs:
                    if 0.09 * h <= ln <= 0.28 * h:
                        stem_samples.append(ln * scale)
            elif ch == "O":
                # Боковые стенки O очень точно отражают вес основного штриха
                if len(rs) >= 2:
                    if 0.09 * h <= rs[0][2] <= 0.28 * h:
                        stem_samples.append(rs[0][2] * scale)
                    if 0.09 * h <= rs[-1][2] <= 0.28 * h:
                        stem_samples.append(rs[-1][2] * scale)
            else:
                if 0.08 * h <= rs[0][2] <= 0.30 * h and rs[0][2] <= 0.44 * w:
                    stem_samples.append(rs[0][2] * scale)
                    left_edges.append(rs[0][0])
                if ch == "H" and len(rs) >= 2 and 0.08 * h <= rs[-1][2] <= 0.30 * h:
                    stem_samples.append(rs[-1][2] * scale)

        if len(left_edges) >= 8:
            arr_e = np.array(left_edges, dtype=np.float32)
            t = np.linspace(-1.0, 1.0, len(arr_e))
            coeffs = np.polyfit(t, arr_e, 1)
            resid = np.abs(arr_e - np.polyval(coeffs, t)) * scale
            rough_samples.append(float(np.median(resid)))

        if ch in ("E", "F", "L", "H", "P", "R") and len(left_edges) >= 6:
            mid_left = float(np.median(left_edges))
            top_band = m[:max(2, int(h * 0.12)), :]
            bot_band = m[min(h - 2, int(h * 0.88)):, :]
            top_xs = np.where(top_band)[1]
            bot_xs = np.where(bot_band)[1]
            if len(top_xs):
                ext = (mid_left - float(np.percentile(top_xs, 5))) * scale
                if 12.0 <= ext <= 105.0:
                    serif_ext_samples.append(ext)
            if len(bot_xs):
                ext = (mid_left - float(np.percentile(bot_xs, 5))) * scale
                if 12.0 <= ext <= 105.0:
                    serif_ext_samples.append(ext)

    for ch in ("E", "F", "L", "T", "H", "A", "O"):
        if ch not in masks:
            continue
        m = masks[ch]
        h, w = m.shape
        if h < 12 or w < 10:
            continue
        scale = H_TOP / float(h)
        if ch in ("E", "F", "L", "T"):
            x_a, x_b = int(w * 0.42), int(w * 0.78)
        else:
            x_a, x_b = int(w * 0.36), int(w * 0.64)
        for x in range(x_a, max(x_a + 1, x_b)):
            for _, _, ln in runs_1d(m[:, x]):
                if 0.06 * h <= ln <= 0.24 * h:
                    bar_samples.append(ln * scale)

    for ch in ("H", "E", "D", "P", "R", "N", "A", "L", "F"):
        if ch in masks:
            h, w = masks[ch].shape
            if h > 0:
                width_samples.append(w * (H_TOP / float(h)))

    # Поднимаем прежние заниженные лимиты (118 -> 150, 585 -> 620), чтобы синтез
    # полностью совпадал по насыщенности с жирными винтажными литерами датасета.
    stem_w = float(np.median(stem_samples)) if stem_samples else H_TOP * max(0.14, min(0.20, thick_ratio_meta))
    stem_w = max(72.0, min(148.0, stem_w))

    bar_h = float(np.median(bar_samples)) if bar_samples else stem_w * 0.70
    bar_h = max(52.0, min(min(104.0, stem_w * 0.80), bar_h))

    serif_ext = float(np.median(serif_ext_samples)) if serif_ext_samples else stem_w * 0.42
    serif_ext = max(30.0, min(min(66.0, stem_w * 0.54), serif_ext))

    serif_h = max(34.0, min(60.0, bar_h * 0.66))

    w_std = float(np.median(width_samples)) if width_samples else 540.0
    w_std = max(465.0, min(625.0, w_std))

    rough_amp = float(np.median(rough_samples)) if rough_samples else 3.2
    rough_amp = max(1.8, min(5.0, rough_amp))

    # CV-измерение реальных клювов-засечек (из оригинальных F, C, G, L)
    beak_drop_samples = []
    beak_width_samples = []
    for ch in ("F", "E", "C", "G", "T"):
        if ch not in masks:
            continue
        m = masks[ch]
        h, w = m.shape
        if h < 16 or w < 12:
            continue
        scale = H_TOP / float(h)
        # Правые 22% ширины буквы — зона характерного клюва-засечки
        rx0 = int(w * 0.78)
        top_zone = m[:int(h * 0.42), rx0:]
        ys_z, xs_z = np.where(top_zone)
        if len(ys_z) >= 12:
            drop_val = (float(np.percentile(ys_z, 96)) - float(np.percentile(ys_z, 2))) * scale
            if 95.0 <= drop_val <= 290.0:
                beak_drop_samples.append(drop_val)
            if ch in ("F", "C", "G"):
                # Оцениваем ширину самого свисающего кончика
                row_widths = []
                for rr in range(int(top_zone.shape[0] * 0.35), int(top_zone.shape[0] * 0.85)):
                    rs = runs_1d(top_zone[rr, :])
                    if rs:
                        row_widths.append(rs[-1][2] * scale)
                if row_widths:
                    bw = float(np.median(row_widths))
                    if 42.0 <= bw <= 135.0:
                        beak_width_samples.append(bw)

    beak_total_h = float(np.median(beak_drop_samples)) if beak_drop_samples else (bar_h * 1.95)
    beak_total_h = max(bar_h * 1.55, min(230.0, beak_total_h))
    beak_w = float(np.median(beak_width_samples)) if beak_width_samples else (bar_h * 0.96)
    beak_w = max(56.0, min(115.0, beak_w))

    return {
        "stem_w": round(stem_w, 1),
        "bar_h": round(bar_h, 1),
        "serif_ext": round(serif_ext, 1),
        "serif_h": round(serif_h, 1),
        "w_std": round(w_std, 1),
        "rough_amp": round(rough_amp, 2),
        "beak_total_h": round(beak_total_h, 1),
        "beak_w": round(beak_w, 1),
    }

masks = load_masks_from_input(CLI_INPUT, CLI_CHARS)
if not masks:
    raise RuntimeError(f"Не удалось извлечь ни одной латинской буквы A-Z из: {CLI_INPUT}")

M = measure_dataset_metrics(masks)
STEM_W = M["stem_w"]
BAR_H = M["bar_h"]
SERIF_EXT = M["serif_ext"]
SERIF_H = M["serif_h"]
W_STD = M["w_std"]
ROUGH_AMP = M["rough_amp"]
BEAK_TOTAL_H = M["beak_total_h"]
BEAK_W = M["beak_w"]
DIAG_W = STEM_W * 0.94
DIAG_THIN = max(56.0, STEM_W * 0.74)

print("CV-метрики датасета:", M)

# ---------------------------------------------------------------------------
# 2. Инициализация шрифта FontForge
# ---------------------------------------------------------------------------

EM_SIZE = 1000
ASCENT = 860
DESCENT = -140
GLYPH_STORE = {}
space_w = int(max(240, W_STD * 0.52))
GLYPH_STORE[32] = {"ops": [], "width": space_w, "bbox": (0.0, 0.0, 0.0, 0.0)}
GLYPH_STORE[160] = {"ops": [], "width": space_w, "bbox": (0.0, 0.0, 0.0, 0.0)}

# ---------------------------------------------------------------------------
# 3. Движок булевого растрового объединения (100% исключает белые зоны в пересечениях!)
# ---------------------------------------------------------------------------

def f2p(fx, fy):
    return (ORIGIN_X + float(fx), ORIGIN_Y - float(fy))

def make_canvas():
    """Возвращает булеву матрицу чернил (True = чёрные чернила, False = белый фон)."""
    return np.zeros((CANVAS_H, CANVAS_W), dtype=bool)

def draw_poly_ink(canvas, pts, ink=True):
    """Закрашивает многоугольник в пространстве шрифта. Перекрытие чёрного с чёрным ВСЕГДА чёрное."""
    if len(pts) < 3:
        return
    im = Image.new("1", (CANVAS_W, CANVAS_H), 0)
    dr = ImageDraw.Draw(im)
    dr.polygon([f2p(x, y) for (x, y) in pts], fill=1)
    mask = np.asarray(im, dtype=bool)
    if ink:
        canvas |= mask
    else:
        canvas &= ~mask

def stamp_mask(canvas, mask, fx_left, fy_bot, target_w=None, target_h=None, flip_x=False, flip_y=False):
    """Накладывает реальную бинарную маску литеры датасета через логическое ИЛИ (без белых швов!)."""
    src = mask
    if flip_x:
        src = np.fliplr(src)
    if flip_y:
        src = np.flipud(src)
    sh, sw = src.shape
    if target_h is None and target_w is None:
        th = int(round(H_TOP))
        tw = max(1, int(round(sw * (th / float(sh)))))
    elif target_w is None:
        th = max(1, int(round(target_h)))
        tw = max(1, int(round(sw * (th / float(sh)))))
    elif target_h is None:
        tw = max(1, int(round(target_w)))
        th = max(1, int(round(sh * (tw / float(sw)))))
    else:
        tw = max(1, int(round(target_w)))
        th = max(1, int(round(target_h)))

    im = Image.fromarray(np.where(src, 255, 0).astype(np.uint8), mode="L")
    im = im.resize((tw, th), Image.Resampling.BILINEAR)
    resized = np.asarray(im, dtype=np.uint8) >= 128

    px0 = int(round(ORIGIN_X + fx_left))
    py0 = int(round(ORIGIN_Y - (fy_bot + th)))
    px1 = px0 + tw
    py1 = py0 + th

    cx0 = max(0, px0)
    cy0 = max(0, py0)
    cx1 = min(CANVAS_W, px1)
    cy1 = min(CANVAS_H, py1)
    if cx1 <= cx0 or cy1 <= cy0:
        return (fx_left, fy_bot, fx_left + tw, fy_bot + th)

    canvas[cy0:cy1, cx0:cx1] |= resized[(cy0 - py0):(cy1 - py0), (cx0 - px0):(cx1 - px0)]
    return (fx_left, fy_bot, fx_left + tw, fy_bot + th)

def mask_scaled_width(mask, target_h=H_TOP):
    sh, sw = mask.shape
    return sw * (float(target_h) / float(max(1, sh)))

def organic_poly(pts, step=46.0, amp=None, seed=1):
    """Мягкая детерминированная фактура ручной туши для гармонии со сканами карт."""
    if amp is None:
        amp = ROUGH_AMP * 0.75
    if amp <= 0.05 or len(pts) < 3:
        return pts
    out = []
    n = len(pts)
    for i in range(n):
        p1 = pts[i]
        p2 = pts[(i + 1) % n]
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        dist = math.hypot(dx, dy)
        if dist < 1e-3:
            continue
        nx, ny = -dy / dist, dx / dist
        segs = max(1, int(round(dist / step)))
        out.append((float(p1[0]), float(p1[1])))
        if segs > 1:
            for k in range(1, segs):
                t = k / float(segs)
                env = math.sin(math.pi * t)
                hval = (
                    math.sin((i * 7.31 + k * 2.17 + seed * 1.93) * 1.7) * 0.62
                    + math.cos((i * 3.19 + k * 4.83 + seed * 3.11) * 1.3) * 0.38
                )
                d = hval * amp * env
                out.append((float(p1[0] + dx * t + nx * d), float(p1[1] + dy * t + ny * d)))
    return out

def smooth_woodcut(canvas, blur_radius=CLI_BLUR):
    """Лёгкое сглаживание контуров (эффект растекания типографской краски по бумаге)."""
    if blur_radius <= 0.05:
        return canvas
    im = Image.fromarray(np.where(canvas, 0, 255).astype(np.uint8), mode="L")
    im = im.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    return np.asarray(im, dtype=np.uint8) < 128

def optical_pads(ch):
    if ch in ("I", "Т", "T", "Г", "Й"):
        return (32, 32)
    if ch in ("O", "О", "Q", "C", "С", "Э", "З", "Ф", "Ю", "S"):
        return (30, 30)
    if ch in ("M", "М", "W", "Ш", "Щ", "Ж", "Д"):
        return (34, 34)
    if ch in ("Ц", "Щ"):
        return (34, 24)
    return (36, 36)

def _split_contours(ops):
    contours = []
    cur = []
    for cmd, args in ops:
        if cmd == "moveTo":
            if cur:
                contours.append(cur)
            cur = [(cmd, args)]
        else:
            cur.append((cmd, args))
            if cmd in ("closePath", "endPath"):
                contours.append(cur)
                cur = []
    if cur:
        contours.append(cur)
    return contours

def _contour_polyline(contour_ops, steps=8):
    pts = []
    cur = None
    for cmd, args in contour_ops:
        if cmd == "moveTo":
            cur = args[0]
            pts.append(cur)
        elif cmd == "lineTo":
            cur = args[0]
            pts.append(cur)
        elif cmd == "curveTo":
            p0 = cur or args[0]
            if len(args) == 3:
                p1, p2, p3 = args
                for k in range(1, steps + 1):
                    t = k / float(steps)
                    mt = 1.0 - t
                    pts.append((
                        mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0],
                        mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1],
                    ))
                cur = p3
            else:
                cur = args[-1]
                pts.append(cur)
        elif cmd == "qCurveTo":
            p0 = cur or args[0]
            p_end = args[-1]
            if p_end is not None:
                pts.append(p_end)
                cur = p_end
        elif cmd == "closePath":
            break
    return pts

def _signed_area(poly):
    n = len(poly)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return 0.5 * s

def _point_in_poly(pt, poly):
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if ((y1 > y) != (y2 > y)):
            x_int = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_int:
                inside = not inside
    return inside

def _reverse_contour_ops(contour_ops):
    rec = RecordingPen()
    rev = ReverseContourPen(rec)
    for cmd, args in contour_ops:
        getattr(rev, cmd)(*args)
    return list(rec.value)

def _normalize_winding_ops(ops, outer_cw=True):
    """Автоматически расставляет правильную ориентацию вложенных контуров (аналог correctDirection)."""
    contours = _split_contours(ops)
    if not contours:
        return ops
    polys = [_contour_polyline(c, steps=6) for c in contours]
    areas = [_signed_area(p) for p in polys]
    abs_areas = [abs(a) for a in areas]
    bboxes = []
    for p in polys:
        if p:
            xs = [pt[0] for pt in p]
            ys = [pt[1] for pt in p]
            bboxes.append((min(xs), min(ys), max(xs), max(ys)))
        else:
            bboxes.append((0.0, 0.0, 0.0, 0.0))

    fixed = []
    for i, c in enumerate(contours):
        if len(polys[i]) < 3 or abs_areas[i] < 1e-4:
            continue
        test_pt = polys[i][0]
        depth = 0
        for j in range(len(contours)):
            if i == j or abs_areas[j] <= abs_areas[i]:
                continue
            bx0, by0, bx1, by1 = bboxes[j]
            if not (bx0 <= test_pt[0] <= bx1 and by0 <= test_pt[1] <= by1):
                continue
            if _point_in_poly(test_pt, polys[j]):
                depth += 1
        want_neg = (depth % 2 == 0) if outer_cw else (depth % 2 == 1)
        is_neg = areas[i] < 0.0
        if is_neg != want_neg:
            fixed.extend(_reverse_contour_ops(c))
        else:
            fixed.extend(c)
    return fixed

def _replay_ops_with_transform(ops, tx_mat):
    rec = RecordingPen()
    tp = TransformPen(rec, tx_mat)
    for cmd, args in ops:
        getattr(tp, cmd)(*args)
    return list(rec.value)

def _ops_bounds(ops):
    bp = BoundsPen(None)
    for cmd, args in ops:
        getattr(bp, cmd)(*args)
    if bp.bounds is None:
        return (0.0, 0.0, 0.0, 0.0)
    return tuple(float(v) for v in bp.bounds)

def _ops_to_tt_points_count(ops, max_err=1.0):
    rec = RecordingPen()
    c2q = Cu2QuPen(rec, max_err=max_err, reverse_direction=False)
    for cmd, args in ops:
        getattr(c2q, cmd)(*args)
    cnt = 0
    for cmd, args in rec.value:
        if cmd in ("moveTo", "lineTo"):
            cnt += 1
        elif cmd in ("qCurveTo", "curveTo"):
            cnt += sum(1 for a in args if a is not None)
    return cnt, list(rec.value)

def _decimate_ops_to_limit(tt_ops, max_points):
    """Мягкое прореживание точек, если адаптивного Cu2Qu недостаточно для строгого лимита."""
    contours = _split_contours(tt_ops)
    polys = [_contour_polyline(c, steps=1) for c in contours]
    total_pts = sum(len(p) for p in polys)
    if total_pts <= max_points or total_pts == 0:
        return tt_ops
    out = []
    for p in polys:
        n = len(p)
        if n < 4:
            continue
        target_n = max(4, int(round(n * (max_points / float(total_pts)))))
        step = max(1.0, n / float(target_n))
        picked = []
        pos = 0.0
        while int(pos) < n and len(picked) < target_n:
            picked.append((round(p[int(pos)][0]), round(p[int(pos)][1])))
            pos += step
        if len(picked) >= 3:
            out.append(("moveTo", (picked[0],)))
            for pt in picked[1:]:
                out.append(("lineTo", (pt,)))
            out.append(("closePath", ()))
    return out

def _fit_ops_to_max_points(ops, max_points, is_otf=False):
    if is_otf:
        if not max_points or max_points <= 0:
            return ops
        cnt = sum(len(a) for c, a in ops if c in ("moveTo", "lineTo", "curveTo", "qCurveTo"))
        if cnt <= max_points:
            return ops
        return _decimate_ops_to_limit(ops, max_points)

    if not max_points or max_points <= 0:
        _, tt_ops = _ops_to_tt_points_count(ops, max_err=1.0)
        return tt_ops
    best_ops = None
    for err in (1.0, 1.6, 2.5, 4.0, 6.5, 10.0, 16.0, 24.0, 36.0, 52.0):
        cnt, tt_ops = _ops_to_tt_points_count(ops, max_err=err)
        best_ops = tt_ops
        if cnt <= max_points:
            return tt_ops
    return _decimate_ops_to_limit(best_ops or ops, max_points)

def _trace_svg_ops(bmp_path, svg_path, turdsize, alphamax, opttol):
    subprocess.run(
        [
            "potrace", bmp_path, "-s", "-o", svg_path,
            "--turdsize", str(turdsize),
            "--alphamax", str(alphamax),
            "--opttolerance", str(opttol),
        ],
        check=True,
    )
    rec = RecordingPen()
    SVGPath(svg_path).draw(rec)
    return list(rec.value)

def vectorize_mask_to_glyph(unicode_char, ink_mask, pad_left=36, pad_right=36,
                            min_width=240, exact_y_bot=None, exact_h=None,
                            turdsize=None, alphamax=1.08, opttol=None,
                            blur_radius=None, tag="g"):
    """Векторизует единый склеенный силуэт через Potrace -> fontTools SVGPath без FontForge."""
    if turdsize is None:
        turdsize = CLI_TURDSIZE
    if blur_radius is None:
        blur_radius = CLI_BLUR
    if opttol is None:
        opttol = 0.30 if CLI_MAX_POINTS <= 0 else min(2.4, max(0.45, 95.0 / float(max(24, CLI_MAX_POINTS))))

    if blur_radius > 0.05:
        ink_mask = smooth_woodcut(ink_mask, blur_radius=blur_radius)

    cp = ord(unicode_char)
    ys, xs = np.where(ink_mask)
    if len(ys) == 0:
        GLYPH_STORE[cp] = {"ops": [], "width": max(int(min_width), 260), "bbox": (0.0, 0.0, 0.0, 0.0)}
        return GLYPH_STORE[cp]

    py0, py1 = int(ys.min()), int(ys.max()) + 1
    px0, px1 = int(xs.min()), int(xs.max()) + 1
    crop = ink_mask[py0:py1, px0:px1]

    y_bot = (ORIGIN_Y - py1) if exact_y_bot is None else float(exact_y_bot)
    h_font = float(py1 - py0) if exact_h is None else float(exact_h)

    padded = np.pad(crop, 14, mode="constant", constant_values=False)
    bmp_arr = np.where(padded, 0, 255).astype(np.uint8)
    bmp_path = os.path.join(work_dir, f"_u_{cp}.bmp")
    svg_path = os.path.join(work_dir, f"_u_{cp}.svg")
    Image.fromarray(bmp_arr, mode="L").save(bmp_path)

    try:
        raw_ops = _trace_svg_ops(bmp_path, svg_path, turdsize, alphamax, opttol)
    finally:
        for tmp_f in (bmp_path, svg_path):
            try:
                os.remove(tmp_f)
            except OSError:
                pass

    b = _ops_bounds(raw_ops)
    if b[3] > b[1] and b[2] > b[0]:
        s = h_font / float(b[3] - b[1])
        # translate(-b[0], -b[1]) -> scale(s, s) -> translate(pad_left, y_bot)
        tx = (s, 0.0, 0.0, s, float(pad_left) - b[0] * s, float(y_bot) - b[1] * s)
        ops = _replay_ops_with_transform(raw_ops, tx)
    else:
        ops = raw_ops

    # Для OTF (CFF) внешние контуры идут против часовой стрелки, для TTF (glyf) — по часовой
    ops = _normalize_winding_ops(ops, outer_cw=(not IS_OTF))
    nb = _ops_bounds(ops)
    width = max(int(min_width), int(round(nb[2] + pad_right))) if nb[2] > nb[0] else max(int(min_width), 260)
    GLYPH_STORE[cp] = {"ops": ops, "width": width, "bbox": nb}
    return GLYPH_STORE[cp]

def save_glyph_canvas(ch, canvas):
    pl, pr = optical_pads(ch)
    return vectorize_mask_to_glyph(ch, canvas, pad_left=pl, pad_right=pr, blur_radius=CLI_BLUR)

# ---------------------------------------------------------------------------
# 4. Примитивы рисования прямо на булевой матрице чернил (БЕЗ белых пересечений!)
# ---------------------------------------------------------------------------

def quad_bezier_pts(p0, p1, p2, steps=12):
    pts = []
    for i in range(steps + 1):
        t = i / float(steps)
        mt = 1.0 - t
        pts.append((
            mt * mt * p0[0] + 2.0 * mt * t * p1[0] + t * t * p2[0],
            mt * mt * p0[1] + 2.0 * mt * t * p1[1] + t * t * p2[1],
        ))
    return pts

def draw_organic_beak(canvas, x_tip, y_root, direction="down", side="right",
                      bar_h=None, total_h=None, width=None, inward_lean=0.14, seed=1):
    """Аутентичный клюв-засечка по образцу оригинальных F, E, L и T:
    — плавное скруглённое внешнее плечо (без острого угла 90°),
    — мягкий каплевидный/скруглённый кончик, слегка скошенный к центру буквы,
    — глубокий вогнутый внутренний вырез (bracketed serif fillet) к перекладине."""
    if bar_h is None:
        bar_h = BAR_H
    if width is None:
        width = max(58.0, min(BEAK_W * 0.94, bar_h * 1.18))
    if total_h is None:
        total_h = max(bar_h * 1.68, min(BEAK_TOTAL_H, bar_h * 2.38))

    drop = max(6.0, total_h - bar_h)
    r_shoulder = min(width * 0.56, bar_h * 0.48)
    r_tip = min(width * 0.38, max(8.0, drop * 0.46), 28.0)
    fillet_x = max(width * 0.72, bar_h * 0.92)
    lean = width * inward_lean

    # Рисуем в локальных координатах: x растёт наружу к внешнему краю, y=0 — внешний край перекладины, y<0 — внутрь (вниз для top-beak)
    p_top_in = (-fillet_x * 1.45, 0.0)
    p_shoulder_start = (-r_shoulder, 0.0)
    p_shoulder_ctrl = (width * 0.05, 0.0)
    p_shoulder_end = (width * 0.02, -r_shoulder * 0.95)
    # Внешняя стенка плавно уходит внутрь и заканчивается скруглённым кончиком
    tip_y_out = -(bar_h + max(r_tip * 0.25, drop - r_tip))
    tip_y_bot = -(bar_h + drop + r_tip * 0.22)
    tip_y_in = -(bar_h + max(0.0, drop - r_tip * 0.88))
    p_tip_out = (-lean * 0.52, tip_y_out)
    p_tip_bot_ctrl = (-lean * 0.82, tip_y_bot)
    p_tip_in = (-width * 0.82 - lean * 0.22, tip_y_in)
    # Вогнутый внутренний вырез обратно к нижней грани перекладины
    p_neck_ctrl = (-width * 0.96, -bar_h - min(18.0, drop * 0.22))
    p_bar_under = (-width - fillet_x, -bar_h)

    pts_local = [p_top_in]
    pts_local.extend(quad_bezier_pts(p_shoulder_start, p_shoulder_ctrl, p_shoulder_end, steps=10))
    pts_local.extend(quad_bezier_pts(p_shoulder_end, (width * 0.05, -(bar_h + drop * 0.42)), p_tip_out, steps=8))
    pts_local.extend(quad_bezier_pts(p_tip_out, p_tip_bot_ctrl, p_tip_in, steps=10))
    pts_local.extend(quad_bezier_pts(p_tip_in, p_neck_ctrl, p_bar_under, steps=12))
    pts_local.append((-fillet_x * 1.45, -bar_h))

    sx = 1.0 if side == "right" else -1.0
    sy = 1.0 if direction == "down" else -1.0
    pts_world = [(x_tip + lx * sx, y_root + ly * sy) for (lx, ly) in pts_local]
    draw_poly_ink(canvas, organic_poly(pts_world, step=34.0, amp=ROUGH_AMP * 0.42, seed=seed), ink=True)

def draw_curve_terminal(canvas, x_outer, y_outer, side="left", direction="down",
                        bar_h=None, drop=None, width=None, join_x=None, seed=1):
    """Каллиграфическая дуговая засечка-крючок по образцу оригинальных C и G:
    компактное, мясистое, полностью скруглённое окончание дуги, безшовно входящее в свод."""
    if bar_h is None:
        bar_h = BAR_H
    if width is None:
        width = max(62.0, min(BEAK_W * 1.02, bar_h * 1.24))
    if drop is None:
        drop = max(bar_h * 0.72, min(BEAK_TOTAL_H - bar_h, bar_h * 1.18))
    if join_x is None:
        join_x = max(width * 2.25, bar_h * 2.2)

    # Локальные координаты: x=0 — самый внешний край дуги, x>0 — к центру дуги;
    # y=0 — наружная касательная дуги, y<0 — внутрь буквы.
    h_tot = bar_h + drop
    r_tip = min(width * 0.44, drop * 0.56, 30.0)
    peak_x = min(join_x * 0.65, width * 1.05)

    p_bar_top = (join_x, -bar_h * 0.02)
    p_arch_top = (peak_x, 0.0)
    p_arch_end = (0.0, -h_tot * 0.46)
    p_tip_out = (width * 0.08, -h_tot + r_tip * 0.76)
    p_tip_mid = (width * 0.50, -h_tot - r_tip * 0.12)
    p_tip_in = (width * 0.88, -h_tot + r_tip * 0.92)
    p_inner_under = (join_x, -bar_h * 0.98)

    pts_local = [p_bar_top]
    pts_local.extend(quad_bezier_pts(p_bar_top, (peak_x + (join_x - peak_x) * 0.45, 0.0), p_arch_top, steps=8))
    pts_local.extend(quad_bezier_pts(p_arch_top, (width * 0.02, 0.0), p_arch_end, steps=12))
    pts_local.extend(quad_bezier_pts(p_arch_end, (-width * 0.04, -h_tot * 0.76), p_tip_out, steps=8))
    pts_local.extend(quad_bezier_pts(p_tip_out, (width * 0.16, -h_tot - r_tip * 0.16), p_tip_mid, steps=8))
    pts_local.extend(quad_bezier_pts(p_tip_mid, (width * 0.84, -h_tot - r_tip * 0.10), p_tip_in, steps=8))
    pts_local.extend(quad_bezier_pts(p_tip_in, (width * 0.96, -bar_h * 1.08), p_inner_under, steps=10))
    # Сплошное перекрытие внутренней горловины, исключающее треугольные щели на стыке с дугой
    pts_local.append((join_x, -bar_h * 0.50))

    sx = 1.0 if side == "left" else -1.0
    sy = 1.0 if direction == "down" else -1.0
    pts_world = [(x_outer + lx * sx, y_outer + ly * sy) for (lx, ly) in pts_local]
    draw_poly_ink(canvas, organic_poly(pts_world, step=32.0, amp=ROUGH_AMP * 0.42, seed=seed), ink=True)

def draw_serif_stem(canvas, xc, y_bot, y_top, w=None, serif_l=True, serif_r=True,
                    top_serif=True, bot_serif=True, sl_ext=None, sr_ext=None,
                    sh=None, brk=None, seed=1):
    """Вертикальный ствол с плавными вогнутыми скосами (bracketed serifs) и скруглёнными ушками."""
    if w is None:
        w = STEM_W
    if sl_ext is None:
        sl_ext = SERIF_EXT
    if sr_ext is None:
        sr_ext = SERIF_EXT
    if sh is None:
        sh = SERIF_H
    if brk is None:
        brk = min(sh * 1.05, (y_top - y_bot) * 0.13)

    xl = xc - w * 0.5
    xr = xc + w * 0.5
    ext_tl = sl_ext if (top_serif and serif_l) else 0.0
    ext_tr = sr_ext if (top_serif and serif_r) else 0.0
    ext_bl = sl_ext if (bot_serif and serif_l) else 0.0
    ext_br = sr_ext if (bot_serif and serif_r) else 0.0
    rnd = min(14.0, sh * 0.28)

    pts = []
    # Нижний край
    pts.append((xl - ext_bl + (rnd if ext_bl > 0 else 0.0), y_bot))
    pts.append((xr + ext_br - (rnd if ext_br > 0 else 0.0), y_bot))
    if ext_br > 0:
        pts.extend(quad_bezier_pts((xr + ext_br - rnd, y_bot), (xr + ext_br, y_bot), (xr + ext_br, y_bot + rnd), steps=4))
        pts.append((xr + ext_br, y_bot + sh * 0.46))
        pts.extend(quad_bezier_pts((xr + ext_br, y_bot + sh * 0.58), (xr + ext_br * 0.30, y_bot + sh * 0.90), (xr, y_bot + sh + brk), steps=6))
    # Верхняя правая засечка
    if ext_tr > 0:
        pts.extend(quad_bezier_pts((xr, y_top - sh - brk), (xr + ext_tr * 0.30, y_top - sh * 0.90), (xr + ext_tr, y_top - sh * 0.58), steps=6))
        pts.append((xr + ext_tr, y_top - sh * 0.46))
        pts.extend(quad_bezier_pts((xr + ext_tr, y_top - rnd), (xr + ext_tr, y_top), (xr + ext_tr - rnd, y_top), steps=4))
    else:
        pts.append((xr, y_top))
    # Верхний край
    pts.append((xl - ext_tl + (rnd if ext_tl > 0 else 0.0), y_top))
    if ext_tl > 0:
        pts.extend(quad_bezier_pts((xl - ext_tl + rnd, y_top), (xl - ext_tl, y_top), (xl - ext_tl, y_top - rnd), steps=4))
        pts.append((xl - ext_tl, y_top - sh * 0.46))
        pts.extend(quad_bezier_pts((xl - ext_tl, y_top - sh * 0.58), (xl - ext_tl * 0.30, y_top - sh * 0.90), (xl, y_top - sh - brk), steps=6))
    # Нижняя левая засечка
    if ext_bl > 0:
        pts.extend(quad_bezier_pts((xl, y_bot + sh + brk), (xl - ext_bl * 0.30, y_bot + sh * 0.90), (xl - ext_bl, y_bot + sh * 0.58), steps=6))
        pts.append((xl - ext_bl, y_bot + sh * 0.46))
        pts.extend(quad_bezier_pts((xl - ext_bl, y_bot + rnd), (xl - ext_bl, y_bot), (xl - ext_bl + rnd, y_bot), steps=4))
    else:
        pts.append((xl, y_bot))

    draw_poly_ink(canvas, organic_poly(pts, step=50.0, seed=seed), ink=True)

def draw_bar_beak(canvas, x1, x2, y_bot, y_top, down_l=0.0, down_r=0.0, up_l=0.0, up_r=0.0, beak_w=None, seed=1):
    """Горизонтальная перекладина со скруглёнными каллиграфическими клювами в стиле оригинальных F, E, L и T."""
    bar_h = max(12.0, y_top - y_bot)
    # Слегка скругляем концы самой перекладины, чтобы они не выглядели механическими кирпичами
    draw_poly_ink(canvas, organic_poly([(x1, y_bot), (x2, y_bot), (x2, y_top), (x1, y_top)], step=46.0, seed=seed), ink=True)
    bw = beak_w if beak_w is not None else max(54.0, min(BEAK_W * 0.92, bar_h * 1.12))
    cut = min(bw * 0.56, bar_h * 0.50)
    corner_h = bar_h * 0.48
    # Срезаем только matching-угол (верхний для down_*, нижний для up_*),
    # чтобы двусторонние перекладины (E, Э, 4) сохраняли оба скруглённых плеча!
    if down_r > 0:
        draw_poly_ink(canvas, [(x2 - cut, y_top - corner_h), (x2 + 2.0, y_top - corner_h), (x2 + 2.0, y_top + 2.0), (x2 - cut, y_top + 2.0)], ink=False)
        draw_organic_beak(canvas, x2, y_top, direction="down", side="right",
                          bar_h=bar_h, total_h=bar_h + down_r, width=bw, inward_lean=0.14, seed=seed + 11)
    if down_l > 0:
        draw_poly_ink(canvas, [(x1 - 2.0, y_top - corner_h), (x1 + cut, y_top - corner_h), (x1 + cut, y_top + 2.0), (x1 - 2.0, y_top + 2.0)], ink=False)
        draw_organic_beak(canvas, x1, y_top, direction="down", side="left",
                          bar_h=bar_h, total_h=bar_h + down_l, width=bw, inward_lean=0.14, seed=seed + 13)
    if up_r > 0:
        draw_poly_ink(canvas, [(x2 - cut, y_bot - 2.0), (x2 + 2.0, y_bot - 2.0), (x2 + 2.0, y_bot + corner_h), (x2 - cut, y_bot + corner_h)], ink=False)
        draw_organic_beak(canvas, x2, y_bot, direction="up", side="right",
                          bar_h=bar_h, total_h=bar_h + up_r, width=bw, inward_lean=-0.16, seed=seed + 17)
    if up_l > 0:
        draw_poly_ink(canvas, [(x1 - 2.0, y_bot - 2.0), (x1 + cut, y_bot - 2.0), (x1 + cut, y_bot + corner_h), (x1 - 2.0, y_bot + corner_h)], ink=False)
        draw_organic_beak(canvas, x1, y_bot, direction="up", side="left",
                          bar_h=bar_h, total_h=bar_h + up_l, width=bw, inward_lean=-0.16, seed=seed + 19)

def draw_diag_bar(canvas, x1, y1, x2, y2, w_bot, w_top=None, serif_bot=False, serif_top=False, s_ext=None, seed=1):
    if w_top is None:
        w_top = w_bot
    if s_ext is None:
        s_ext = SERIF_EXT * 0.88
    if y2 < y1:
        x1, y1, x2, y2 = x2, y2, x1, y1
        w_bot, w_top = w_top, w_bot
        serif_bot, serif_top = serif_top, serif_bot

    dy = max(1e-3, y2 - y1)
    dx = x2 - x1
    inv_cos = min(1.38, math.hypot(dx, dy) / dy)
    hb = 0.5 * w_bot * inv_cos
    ht = 0.5 * w_top * inv_cos

    poly = [(x1 - hb, y1), (x1 + hb, y1), (x2 + ht, y2), (x2 - ht, y2)]
    draw_poly_ink(canvas, organic_poly(poly, step=54.0, seed=seed), ink=True)

    if serif_bot:
        draw_bar_beak(canvas, x1 - hb - s_ext, x1 + hb + s_ext, y1, y1 + SERIF_H, seed=seed + 11)
    if serif_top:
        draw_bar_beak(canvas, x2 - ht - s_ext, x2 + ht + s_ext, y2 - SERIF_H, y2, seed=seed + 23)

def superellipse_right_pts(x_start, x_max, y_bot, y_top, p=2.35, steps=32):
    cy = 0.5 * (y_bot + y_top)
    ry = max(1.0, 0.5 * (y_top - y_bot))
    rx = max(1.0, x_max - x_start)
    pts = []
    for i in range(steps + 1):
        ang = -0.5 * math.pi + math.pi * (i / float(steps))
        ca, sa = math.cos(ang), math.sin(ang)
        pts.append((
            x_start + rx * (abs(ca) ** (2.0 / p)),
            cy + ry * math.copysign(abs(sa) ** (2.0 / p), sa),
        ))
    return pts

def draw_d_bowl(canvas, x_join, x_inner_left, y_bot, y_top, bowl_w, side_t=None, h_t=None, p=2.35, seed=1):
    """Рисует полую D-чашу: сначала сплошной внешний контур, потом чистое внутреннее окно."""
    if side_t is None:
        side_t = STEM_W * 0.96
    if h_t is None:
        h_t = BAR_H * 0.96

    x_outer_max = x_inner_left + bowl_w
    x_curve_start = x_inner_left + max(22.0, bowl_w * 0.34)
    outer = [(x_join, y_bot)] + superellipse_right_pts(x_curve_start, x_outer_max, y_bot, y_top, p=p) + [(x_join, y_top)]
    draw_poly_ink(canvas, organic_poly(outer, step=44.0, amp=ROUGH_AMP * 0.55, seed=seed), ink=True)

    hx0 = x_inner_left
    hy0 = y_bot + h_t
    hy1 = y_top - h_t
    hx_max = x_outer_max - side_t
    if hy1 - hy0 > 32.0 and hx_max - hx0 > 32.0:
        hx_curve = hx0 + max(10.0, (hx_max - hx0) * 0.24)
        hole = [(hx0, hy0)] + superellipse_right_pts(hx_curve, hx_max, hy0, hy1, p=2.15, steps=26) + [(hx0, hy1)]
        draw_poly_ink(canvas, organic_poly(hole, step=40.0, amp=ROUGH_AMP * 0.42, seed=seed + 7), ink=False)

def draw_open_arc(canvas, x_left, x_right, y_bot, y_top, side_t=None, h_t=None,
                  open_side="left", ang_start_deg=-138.0, ang_end_deg=138.0,
                  terminal_serif=True, p=2.25, steps=34, seed=1):
    if side_t is None:
        side_t = STEM_W * 0.92
    if h_t is None:
        h_t = BAR_H * 0.92

    cx = 0.5 * (x_left + x_right)
    cy = 0.5 * (y_bot + y_top)
    rx = max(10.0, 0.5 * (x_right - x_left))
    ry = max(10.0, 0.5 * (y_top - y_bot))
    irx = max(8.0, rx - side_t)
    iry = max(8.0, ry - h_t)

    def pt_at(rx_, ry_, deg):
        a = math.radians(deg)
        ca, sa = math.cos(a), math.sin(a)
        x = cx + rx_ * math.copysign(abs(ca) ** (2.0 / p), ca)
        y = cy + ry_ * math.copysign(abs(sa) ** (2.0 / p), sa)
        return (x, y) if open_side == "left" else (2.0 * cx - x, y)

    outer = [pt_at(rx, ry, ang_start_deg + (ang_end_deg - ang_start_deg) * (i / float(steps))) for i in range(steps + 1)]
    inner = [pt_at(irx, iry, ang_end_deg - (ang_end_deg - ang_start_deg) * (i / float(steps))) for i in range(steps + 1)]
    draw_poly_ink(canvas, organic_poly(outer + inner, step=42.0, amp=ROUGH_AMP * 0.45, seed=seed), ink=True)

    if terminal_serif:
        ry_b = SERIF_H * 0.72
        rx_b = SERIF_H * 0.62
        ox0, oy0 = outer[0]
        ox1, oy1 = outer[-1]
        draw_poly_ink(canvas, organic_poly([
            (ox0 - rx_b, oy0 - ry_b * 0.3), (ox0 + rx_b, oy0 - ry_b * 0.3),
            (ox0 + rx_b, oy0 + ry_b * 1.45), (ox0 - rx_b, oy0 + ry_b * 1.45),
        ], step=32.0, amp=ROUGH_AMP * 0.35, seed=seed + 31), ink=True)
        draw_poly_ink(canvas, organic_poly([
            (ox1 - rx_b, oy1 - ry_b * 1.45), (ox1 + rx_b, oy1 - ry_b * 1.45),
            (ox1 + rx_b, oy1 + ry_b * 0.3), (ox1 - rx_b, oy1 + ry_b * 0.3),
        ], step=32.0, amp=ROUGH_AMP * 0.35, seed=seed + 37), ink=True)

def draw_ring_oval(canvas, cx, cy, rx, ry, stroke_x=None, stroke_y=None, p=2.20, steps=40, seed=1):
    if stroke_x is None:
        stroke_x = STEM_W
    if stroke_y is None:
        stroke_y = BAR_H
    outer, inner = [], []
    irx = max(12.0, rx - stroke_x)
    iry = max(12.0, ry - stroke_y)
    for i in range(steps):
        a = 2.0 * math.pi * i / float(steps)
        ca, sa = math.cos(a), math.sin(a)
        outer.append((cx + rx * math.copysign(abs(ca) ** (2.0 / p), ca), cy + ry * math.copysign(abs(sa) ** (2.0 / p), sa)))
        inner.append((cx + irx * math.copysign(abs(ca) ** (2.0 / p), ca), cy + iry * math.copysign(abs(sa) ** (2.0 / p), sa)))
    draw_poly_ink(canvas, organic_poly(outer, step=42.0, amp=ROUGH_AMP * 0.45, seed=seed), ink=True)
    draw_poly_ink(canvas, organic_poly(inner, step=40.0, amp=ROUGH_AMP * 0.35, seed=seed + 5), ink=False)

def draw_breve_arc(canvas, cx, y_bot, w, h, seed=1):
    rx = w * 0.5
    steps = 24
    outer, inner = [], []
    t_mid = max(30.0, h * 0.52)
    for i in range(steps + 1):
        u = -1.0 + 2.0 * (i / float(steps))
        x = cx + rx * u
        yo = y_bot + h * (u * u)
        yi = yo + t_mid * (1.0 - 0.46 * u * u)
        outer.append((x, yo))
        inner.append((x, yi))
    draw_poly_ink(canvas, organic_poly(outer + list(reversed(inner)), step=34.0, amp=ROUGH_AMP * 0.32, seed=seed), ink=True)

def draw_curved_l_leg(canvas, x_top_c, x_bot_l, y_bot, y_top, w=None, foot_ext=None, seed=1):
    if w is None:
        w = STEM_W * 0.90
    if foot_ext is None:
        foot_ext = SERIF_EXT * 0.92
    steps = 24
    left_pts, right_pts = [], []
    x_top_l = x_top_c - w * 0.5
    for i in range(steps + 1):
        t = i / float(steps)
        ease = t ** 1.45
        xl = x_top_l + (x_bot_l - x_top_l) * ease
        y = y_top - (y_top - y_bot) * t
        wt = w * (0.94 + 0.08 * t)
        left_pts.append((xl, y))
        right_pts.append((xl + wt, y))
    draw_poly_ink(canvas, organic_poly(left_pts + list(reversed(right_pts)), step=44.0, amp=ROUGH_AMP * 0.50, seed=seed), ink=True)
    draw_bar_beak(canvas, x_bot_l - foot_ext, x_bot_l + w + foot_ext * 0.65, y_bot, y_bot + SERIF_H, seed=seed + 13)

def draw_descender_tail(canvas, x_right_outer, y_base_top, w=None, drop=114.0, foot_out=None, seed=1):
    if w is None:
        w = max(62.0, STEM_W * 0.72)
    if foot_out is None:
        foot_out = max(36.0, SERIF_EXT * 0.90)
    xr = x_right_outer
    xl = xr - w
    y_bot = -drop
    pts = [
        (xl - foot_out * 0.25, y_bot),
        (xr + foot_out, y_bot),
        (xr + foot_out, y_bot + SERIF_H * 0.68),
        (xr + foot_out * 0.35, y_bot + SERIF_H * 0.92),
        (xr, y_bot + SERIF_H * 1.15),
        (xr, y_base_top),
        (xl, y_base_top),
        (xl, y_bot + SERIF_H * 0.9),
        (xl - foot_out * 0.25, y_bot + SERIF_H * 0.6),
    ]
    draw_poly_ink(canvas, organic_poly(pts, step=38.0, amp=ROUGH_AMP * 0.42, seed=seed), ink=True)

def draw_dot(canvas, cx, cy, rx=None, ry=None, seed=1):
    if rx is None:
        rx = max(38.0, BAR_H * 0.56)
    if ry is None:
        ry = max(42.0, BAR_H * 0.60)
    pts = [(cx + rx * math.cos(2.0 * math.pi * i / 20.0), cy + ry * math.sin(2.0 * math.pi * i / 20.0)) for i in range(20)]
    draw_poly_ink(canvas, organic_poly(pts, step=28.0, amp=ROUGH_AMP * 0.35, seed=seed), ink=True)

def draw_oval_donor(canvas, fx_left, fy_bot, scale_x=1.0, scale_y=1.0):
    if "O" in masks:
        th = H_TOP * scale_y
        tw = mask_scaled_width(masks["O"], H_TOP) * scale_x
        return stamp_mask(canvas, masks["O"], fx_left, fy_bot, target_w=tw, target_h=th)
    if "Q" in masks:
        th = H_TOP * scale_y
        tw = mask_scaled_width(masks["Q"], H_TOP) * scale_x
        return stamp_mask(canvas, masks["Q"], fx_left, fy_bot, target_w=tw, target_h=th)
    rx = max(220.0, W_STD * 0.49) * scale_x
    ry = H_MID * scale_y
    draw_ring_oval(canvas, fx_left + rx, fy_bot + ry, rx, ry, STEM_W * scale_x, BAR_H * scale_y, seed=2)
    return (fx_left, fy_bot, fx_left + 2.0 * rx, fy_bot + 2.0 * ry)

# ---------------------------------------------------------------------------
# 5. Векторизация исходных латинских букв (A-Z) напрямую из чистых бинарных масок
# ---------------------------------------------------------------------------

available_latin = set()
for ch in sorted(masks.keys()):
    pl, pr = optical_pads(ch)
    vectorize_mask_to_glyph(
        ch, masks[ch], pad_left=pl, pad_right=pr,
        exact_y_bot=0.0, exact_h=H_TOP,
        turdsize=22, alphamax=1.15, opttol=0.34,
        blur_radius=0.0, tag=ch,
    )
    available_latin.add(ch)

print("Векторизованы исходные латинские буквы:", sorted(available_latin))

# ---------------------------------------------------------------------------
# 6. Генераторы глифов (булево объединение на едином холсте -> ноль белых зон!)
# ---------------------------------------------------------------------------

def render_B(seed=10):
    c = make_canvas()
    xc = SERIF_EXT + STEM_W * 0.5
    x_sr = xc + STEM_W * 0.5
    w_up = max(240.0, W_STD * 0.58)
    w_low = max(280.0, W_STD * 0.68)
    # Сначала рисуем чаши (outer=1, inner=0), потом ствол поверх (x_sr), гарантируя идеальный стык!
    draw_d_bowl(c, xc, x_sr, H_MID - BAR_H * 0.48, H_TOP, w_up,
                side_t=STEM_W * 0.92, h_t=BAR_H * 0.92, p=2.35, seed=seed + 1)
    draw_d_bowl(c, xc, x_sr, 0.0, H_MID + BAR_H * 0.48, w_low,
                side_t=STEM_W * 0.96, h_t=BAR_H * 0.94, p=2.35, seed=seed + 2)
    draw_serif_stem(c, xc, 0.0, H_TOP, STEM_W, serif_l=True, serif_r=False, seed=seed)
    return c

def render_K(seed=20):
    c = make_canvas()
    xc = SERIF_EXT + STEM_W * 0.5
    x_sr = xc + STEM_W * 0.5
    arm_w = max(275.0, W_STD * 0.64)
    draw_serif_stem(c, xc, 0.0, H_TOP, STEM_W, serif_l=True, serif_r=True, seed=seed)
    # Верхняя ветвь входит в ствол с плавным сужением
    draw_diag_bar(c, xc + STEM_W * 0.02, H_TOP * 0.44, x_sr + arm_w * 0.92, H_TOP,
                  DIAG_THIN * 0.88, DIAG_THIN * 0.96, serif_bot=False, serif_top=True,
                  s_ext=SERIF_EXT * 0.85, seed=seed + 1)
    # Нижняя ножка отходит строго из ствола/узла без выпирающего плеча
    draw_diag_bar(c, xc + STEM_W * 0.04, H_TOP * 0.52, x_sr + arm_w, 0.0,
                  DIAG_W * 0.96, DIAG_THIN * 0.78, serif_bot=True, serif_top=False,
                  s_ext=SERIF_EXT * 0.88, seed=seed + 2)
    return c

def draw_spine_stroke(canvas, spine_pts, widths, seed=1):
    """Рисует непрерывную гладкую ленту вдоль осевой кривой с заданной толщиной —
    математически исключает самопересечения и «отрывы кисти» (используется для хвостика Q и цифр)."""
    n = len(spine_pts)
    if n < 2:
        return
    left_pts = []
    right_pts = []
    for i in range(n):
        if i == 0:
            dx = spine_pts[1][0] - spine_pts[0][0]
            dy = spine_pts[1][1] - spine_pts[0][1]
        elif i == n - 1:
            dx = spine_pts[-1][0] - spine_pts[-2][0]
            dy = spine_pts[-1][1] - spine_pts[-2][1]
        else:
            dx = spine_pts[i + 1][0] - spine_pts[i - 1][0]
            dy = spine_pts[i + 1][1] - spine_pts[i - 1][1]
        ln = max(1e-6, math.hypot(dx, dy))
        nx, ny = -dy / ln, dx / ln
        hw = 0.5 * float(widths[i])
        px, py = spine_pts[i]
        left_pts.append((px + nx * hw, py + ny * hw))
        right_pts.append((px - nx * hw, py - ny * hw))
    poly = left_pts + list(reversed(right_pts))
    draw_poly_ink(canvas, organic_poly(poly, step=38.0, amp=ROUGH_AMP * 0.42, seed=seed), ink=True)

def cubic_bezier_pts(p0, p1, p2, p3, steps=24):
    pts = []
    for i in range(steps + 1):
        t = i / float(steps)
        mt = 1.0 - t
        x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
        y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
        pts.append((x, y))
    return pts

def render_Q(seed=30):
    c = make_canvas()
    bo = draw_oval_donor(c, 0.0, 0.0, 1.0, 1.0)
    w_o = bo[2] - bo[0]
    cx = bo[0] + w_o * 0.52
    # Гладкий сплошной S-образный хвостик по кривой Безье — постоянная полная толщина без перетяжки
    p0 = (cx - w_o * 0.02, H_TOP * 0.21)
    p1 = (cx + w_o * 0.16, H_TOP * 0.18)
    p2 = (cx + w_o * 0.34, -56.0)
    p3 = (cx + w_o * 0.62, -38.0)
    spine = cubic_bezier_pts(p0, p1, p2, p3, steps=28)
    base_w = max(68.0, BAR_H * 0.90)
    widths = [
        base_w * (1.00 - 0.16 * (i / float(len(spine) - 1)))
        for i in range(len(spine))
    ]
    draw_spine_stroke(c, spine, widths, seed=seed)
    # Аккуратное слитное каплевидное окончание точно на конце оси
    draw_dot(c, p3[0], p3[1], rx=base_w * 0.42, ry=base_w * 0.44, seed=seed + 5)
    return c

def render_X(seed=40):
    c = make_canvas()
    w_x = max(435.0, W_STD * 0.84)
    xl, xr = SERIF_EXT, SERIF_EXT + w_x
    draw_diag_bar(c, xl, H_TOP, xr, 0.0, DIAG_W * 1.00, DIAG_W * 0.96,
                  serif_bot=True, serif_top=True, s_ext=SERIF_EXT * 0.80, seed=seed)
    draw_diag_bar(c, xl, 0.0, xr, H_TOP, DIAG_THIN * 1.00, DIAG_THIN * 0.96,
                  serif_bot=True, serif_top=True, s_ext=SERIF_EXT * 0.80, seed=seed + 1)
    return c

def render_Y(seed=50):
    c = make_canvas()
    w_y = max(450.0, W_STD * 0.86)
    cx = SERIF_EXT + w_y * 0.5
    y_fork = H_TOP * 0.40
    # Оба верхних рукава сужаются к развилке и полностью прячутся внутри ширины ствола
    w_join_l = min(DIAG_W * 0.72, STEM_W * 0.62)
    w_join_r = min(DIAG_THIN * 0.76, STEM_W * 0.62)
    draw_serif_stem(c, cx, 0.0, y_fork + 64.0, STEM_W, serif_l=True, serif_r=True,
                    top_serif=False, bot_serif=True, seed=seed)
    draw_diag_bar(c, cx - STEM_W * 0.06, y_fork, SERIF_EXT, H_TOP,
                  w_join_l, DIAG_W * 0.96, serif_bot=False, serif_top=True,
                  s_ext=SERIF_EXT * 0.78, seed=seed + 1)
    draw_diag_bar(c, cx + STEM_W * 0.06, y_fork, SERIF_EXT + w_y, H_TOP,
                  w_join_r, DIAG_THIN * 0.96, serif_bot=False, serif_top=True,
                  s_ext=SERIF_EXT * 0.78, seed=seed + 2)
    return c

def render_Z(seed=60):
    c = make_canvas()
    w_z = max(435.0, W_STD * 0.82)
    beak_drop = max(92.0, H_TOP * 0.14)
    draw_bar_beak(c, 0.0, w_z, H_TOP - BAR_H, H_TOP, down_l=beak_drop, seed=seed)
    draw_bar_beak(c, 0.0, w_z, 0.0, BAR_H, up_r=beak_drop, seed=seed + 1)
    draw_diag_bar(c, BAR_H * 0.55, BAR_H * 0.45, w_z - BAR_H * 0.55, H_TOP - BAR_H * 0.45,
                  DIAG_W * 1.02, DIAG_W * 0.98, seed=seed + 2)
    return c

def render_I(seed=70):
    c = make_canvas()
    draw_serif_stem(c, SERIF_EXT + STEM_W * 0.5, 0.0, H_TOP, STEM_W, seed=seed)
    return c

def render_H(seed=71):
    c = make_canvas()
    gap = max(230.0, W_STD - 2.1 * STEM_W)
    xl = SERIF_EXT + STEM_W * 0.5
    xr = xl + STEM_W + gap
    draw_serif_stem(c, xl, 0.0, H_TOP, STEM_W, seed=seed)
    draw_serif_stem(c, xr, 0.0, H_TOP, STEM_W, seed=seed + 1)
    draw_bar_beak(c, xl, xr, H_MID - BAR_H * 0.5, H_MID + BAR_H * 0.5, seed=seed + 2)
    return c

def render_E(seed=72):
    c = make_canvas()
    xc = SERIF_EXT + STEM_W * 0.5
    x_sr = xc + STEM_W * 0.5
    w_e = max(295.0, W_STD * 0.68)
    draw_serif_stem(c, xc, 0.0, H_TOP, STEM_W, serif_l=True, serif_r=False, seed=seed)
    draw_bar_beak(c, xc - STEM_W * 0.4, x_sr + w_e, H_TOP - BAR_H, H_TOP, down_r=86.0, seed=seed + 1)
    draw_bar_beak(c, xc - STEM_W * 0.3, x_sr + w_e * 0.76, H_MID - BAR_H * 0.48, H_MID + BAR_H * 0.48,
                  down_r=40.0, up_r=40.0, seed=seed + 2)
    draw_bar_beak(c, xc - STEM_W * 0.4, x_sr + w_e, 0.0, BAR_H, up_r=90.0, seed=seed + 3)
    return c

def render_P(seed=73):
    c = make_canvas()
    xc = SERIF_EXT + STEM_W * 0.5
    x_sr = xc + STEM_W * 0.5
    draw_d_bowl(c, xc, x_sr, H_TOP * 0.40, H_TOP, max(260.0, W_STD * 0.64), seed=seed + 1)
    draw_serif_stem(c, xc, 0.0, H_TOP, STEM_W, serif_l=True, serif_r=True, seed=seed)
    return c

def render_T(seed=74):
    c = make_canvas()
    w_t = max(450.0, W_STD * 0.90)
    cx = w_t * 0.5
    beak = max(96.0, H_TOP * 0.14)
    draw_serif_stem(c, cx, 0.0, H_TOP - BAR_H * 0.4, STEM_W, top_serif=False, bot_serif=True, seed=seed)
    draw_bar_beak(c, 0.0, w_t, H_TOP - BAR_H, H_TOP, down_l=beak, down_r=beak, seed=seed + 1)
    return c

def render_A(seed=75):
    c = make_canvas()
    w_a = max(465.0, W_STD * 0.92)
    cx = SERIF_EXT + w_a * 0.5
    draw_diag_bar(c, SERIF_EXT, 0.0, cx, H_TOP, DIAG_THIN * 0.98, DIAG_THIN * 0.92, serif_bot=True, seed=seed)
    draw_diag_bar(c, cx, H_TOP, SERIF_EXT + w_a, 0.0, DIAG_W * 1.00, DIAG_W * 0.94, serif_bot=True, seed=seed + 1)
    draw_bar_beak(c, cx - w_a * 0.30, cx + w_a * 0.30, H_TOP * 0.28, H_TOP * 0.28 + BAR_H * 0.92, seed=seed + 2)
    return c

def render_M(seed=76):
    c = make_canvas()
    w_m = max(565.0, W_STD * 1.12)
    xl = SERIF_EXT + STEM_W * 0.45
    xr = xl + w_m - STEM_W * 0.90
    cx = 0.5 * (xl + xr)
    draw_serif_stem(c, xl, 0.0, H_TOP, STEM_W * 0.90, seed=seed)
    draw_serif_stem(c, xr, 0.0, H_TOP, STEM_W * 0.96, seed=seed + 1)
    draw_diag_bar(c, xl, H_TOP, cx, H_TOP * 0.14, DIAG_W * 0.88, DIAG_W * 0.84, seed=seed + 2)
    draw_diag_bar(c, cx, H_TOP * 0.14, xr, H_TOP, DIAG_THIN * 0.95, DIAG_THIN * 0.92, seed=seed + 3)
    return c

def render_N(seed=77):
    c = make_canvas()
    gap = max(240.0, W_STD - 2.1 * STEM_W)
    xl = SERIF_EXT + STEM_W * 0.46
    xr = xl + STEM_W * 0.92 + gap
    draw_serif_stem(c, xl, 0.0, H_TOP, STEM_W * 0.90, seed=seed)
    draw_serif_stem(c, xr, 0.0, H_TOP, STEM_W * 0.90, seed=seed + 1)
    draw_diag_bar(c, xl, H_TOP, xr, 0.0, DIAG_W * 0.95, DIAG_W * 0.95, seed=seed + 2)
    return c

built_latin = []
for ch, fn in {
    "A": render_A, "B": render_B, "E": render_E, "H": render_H, "I": render_I,
    "K": render_K, "M": render_M, "N": render_N, "P": render_P, "Q": render_Q,
    "T": render_T, "X": render_X, "Y": render_Y, "Z": render_Z,
}.items():
    if ch not in available_latin:
        save_glyph_canvas(ch, fn())
        built_latin.append(ch)

if "O" not in available_latin:
    co = make_canvas()
    draw_oval_donor(co, 0.0, 0.0, 1.0, 1.0)
    save_glyph_canvas("O", co)
    built_latin.append("O")

# ---------------------------------------------------------------------------
# 7. Сборка полной кириллицы (А-Я, Ё) через булево объединение на едином холсте
# ---------------------------------------------------------------------------

def copy_or_build_cyr(cyr_ch, lat_ch, fallback_fn):
    if lat_ch in masks:
        pl, pr = optical_pads(cyr_ch)
        vectorize_mask_to_glyph(
            cyr_ch, masks[lat_ch], pad_left=pl, pad_right=pr,
            exact_y_bot=0.0, exact_h=H_TOP,
            turdsize=22, alphamax=1.15, opttol=0.34,
            blur_radius=0.0, tag=cyr_ch,
        )
    else:
        save_glyph_canvas(cyr_ch, fallback_fn())

copy_or_build_cyr("А", "A", render_A)
copy_or_build_cyr("С", "C", lambda: (lambda cv: (draw_open_arc(cv, 0, W_STD * 0.88, 0, H_TOP, open_side="right", seed=3), cv)[1])(make_canvas()))
copy_or_build_cyr("О", "O", lambda: (lambda cv: (draw_oval_donor(cv, 0, 0), cv)[1])(make_canvas()))
copy_or_build_cyr("Е", "E", render_E)
copy_or_build_cyr("Н", "H", render_H)
copy_or_build_cyr("М", "M", render_M)
copy_or_build_cyr("Р", "P", render_P)
copy_or_build_cyr("Т", "T", render_T)

# Ё: используем ГОТОВЫЙ чистый векторный контур Е (БЕЗ повторного размытия!) + две плавающие точки
def build_Yo_from_E():
    g_e = GLYPH_STORE[ord("Е")]
    be = g_e["bbox"]
    ew = max(120.0, be[2] - be[0])
    ecx = 0.5 * (be[0] + be[2]) - ew * 0.04

    rx = max(36.0, BAR_H * 0.54)
    ry = max(36.0, BAR_H * 0.52)
    dot_y = H_TOP + ry + 36.0
    gap = max(rx * 2.55, ew * 0.34)

    c_dots = make_canvas()
    draw_dot(c_dots, ecx - gap * 0.5, dot_y, rx, ry, seed=101)
    draw_dot(c_dots, ecx + gap * 0.5, dot_y, rx, ry, seed=102)
    g_dots = vectorize_mask_to_glyph(
        "\uE001", c_dots, pad_left=0, pad_right=0,
        exact_y_bot=dot_y - ry, exact_h=ry * 2.0,
        blur_radius=0.8, tag="yo_dots",
    )
    bd = g_dots["bbox"]
    dots_ops = g_dots["ops"]
    if bd[2] > bd[0]:
        dx = ecx - 0.5 * (bd[0] + bd[2])
        dots_ops = _replay_ops_with_transform(dots_ops, (1.0, 0.0, 0.0, 1.0, dx, 0.0))
    GLYPH_STORE.pop(ord("\uE001"), None)

    combined = _normalize_winding_ops(list(g_e["ops"]) + dots_ops, outer_cw=(not IS_OTF))
    GLYPH_STORE[ord("Ё")] = {"ops": combined, "width": g_e["width"], "bbox": _ops_bounds(combined)}

build_Yo_from_E()

# В
save_glyph_canvas("В", render_B(seed=110))

# Б: нижняя полая чаша + сплошной ствол + верхняя перекладина с правым клювом
def render_Cyr_Be(seed=120):
    c = make_canvas()
    xc = SERIF_EXT + STEM_W * 0.5
    x_sr = xc + STEM_W * 0.5
    bowl_w = max(280.0, W_STD * 0.68)
    draw_d_bowl(c, xc, x_sr, 0.0, H_TOP * 0.56, bowl_w,
                side_t=STEM_W * 0.96, h_t=BAR_H * 0.94, p=2.35, seed=seed + 2)
    draw_serif_stem(c, xc, 0.0, H_TOP, STEM_W, serif_l=True, serif_r=False, seed=seed)
    top_ext = max(315.0, bowl_w + STEM_W * 0.16)
    draw_bar_beak(c, xc - STEM_W * 0.5, x_sr + top_ext, H_TOP - BAR_H, H_TOP,
                  down_r=max(106.0, H_TOP * 0.16), seed=seed + 1)
    return c

save_glyph_canvas("Б", render_Cyr_Be())

# Г
def render_Cyr_Ge(seed=130):
    c = make_canvas()
    xc = SERIF_EXT + STEM_W * 0.5
    x_sr = xc + STEM_W * 0.5
    arm_w = max(285.0, W_STD * 0.62)
    draw_serif_stem(c, xc, 0.0, H_TOP, STEM_W, serif_l=True, serif_r=True,
                    top_serif=False, bot_serif=True, seed=seed)
    draw_bar_beak(c, xc - STEM_W * 0.5 - SERIF_EXT, x_sr + arm_w, H_TOP - BAR_H, H_TOP,
                  down_r=max(112.0, H_TOP * 0.17), seed=seed + 1)
    return c

save_glyph_canvas("Г", render_Cyr_Ge())

# П
def render_Cyr_Pe(seed=140):
    c = make_canvas()
    gap = max(224.0, W_STD - 2.1 * STEM_W)
    xl = SERIF_EXT + STEM_W * 0.5
    xr = xl + STEM_W + gap
    draw_serif_stem(c, xl, 0.0, H_TOP, STEM_W, seed=seed)
    draw_serif_stem(c, xr, 0.0, H_TOP, STEM_W, seed=seed + 1)
    draw_bar_beak(c, xl - STEM_W * 0.5, xr + STEM_W * 0.5, H_TOP - BAR_H, H_TOP, seed=seed + 2)
    return c

save_glyph_canvas("П", render_Cyr_Pe())

# Л
def render_Cyr_El(seed=150):
    c = make_canvas()
    w_span = max(355.0, W_STD * 0.74)
    x_bot_l = SERIF_EXT + 12.0
    x_top_l_c = x_bot_l + max(135.0, w_span * 0.35)
    x_r_c = x_top_l_c + max(230.0, w_span * 0.62)
    draw_curved_l_leg(c, x_top_l_c, x_bot_l, 0.0, H_TOP, w=STEM_W * 0.90, seed=seed)
    draw_serif_stem(c, x_r_c, 0.0, H_TOP, STEM_W * 0.98, seed=seed + 1)
    draw_bar_beak(c, x_top_l_c - STEM_W * 0.44, x_r_c + STEM_W * 0.48, H_TOP - BAR_H, H_TOP, seed=seed + 2)
    return c

save_glyph_canvas("Л", render_Cyr_El())

# Д
def render_Cyr_De(seed=160):
    c = make_canvas()
    overhang = max(62.0, STEM_W * 0.58)
    house_w = max(385.0, W_STD * 0.76)
    total_w = house_w + 2.0 * overhang
    base_y_top = BAR_H
    x_top_l = overhang + max(95.0, house_w * 0.25)
    x_r_c = overhang + house_w - STEM_W * 0.48
    draw_curved_l_leg(c, x_top_l, overhang, base_y_top - 6.0, H_TOP, w=STEM_W * 0.86, foot_ext=12.0, seed=seed)
    draw_serif_stem(c, x_r_c, base_y_top - 6.0, H_TOP, STEM_W * 0.94, top_serif=True, bot_serif=False, seed=seed + 1)
    draw_bar_beak(c, x_top_l - STEM_W * 0.42, x_r_c + STEM_W * 0.46, H_TOP - BAR_H, H_TOP, seed=seed + 2)
    draw_bar_beak(c, 0.0, total_w, 0.0, base_y_top, seed=seed + 3)
    foot_w = max(60.0, STEM_W * 0.66)
    drop = 112.0
    draw_serif_stem(c, foot_w * 0.5 + 4.0, -drop, base_y_top * 0.5, foot_w,
                    sl_ext=22.0, sr_ext=20.0, top_serif=False, bot_serif=True, sh=SERIF_H * 0.78, seed=seed + 4)
    draw_serif_stem(c, total_w - foot_w * 0.5 - 4.0, -drop, base_y_top * 0.5, foot_w,
                    sl_ext=20.0, sr_ext=22.0, top_serif=False, bot_serif=True, sh=SERIF_H * 0.78, seed=seed + 5)
    return c

save_glyph_canvas("Д", render_Cyr_De())

# Ж: все 4 крыла сходятся строго внутрь центрального ствола с одинаковой толщиной талии —
# без горизонтальных полок-выступов по бокам узла!
def render_Cyr_Zhe(seed=170):
    c = make_canvas()
    wing_span = max(195.0, W_STD * 0.39)
    cx = wing_span + SERIF_EXT + STEM_W * 0.5
    stem_zhe = STEM_W * 0.96
    xl = cx - STEM_W * 0.5 - wing_span
    xr = cx + STEM_W * 0.5 + wing_span

    # Точки схождения крыльев заглублены в центральный ствол, а толщина у талии выровнена
    x_jl = cx - stem_zhe * 0.24
    x_jr = cx + stem_zhe * 0.24
    w_waist = min(DIAG_THIN * 0.80, stem_zhe * 0.62)
    y_up_bot = H_MID - BAR_H * 0.22
    y_dn_top = H_MID + BAR_H * 0.22

    draw_diag_bar(c, x_jl, y_up_bot, xl, H_TOP, w_waist, DIAG_THIN * 0.94,
                  serif_bot=False, serif_top=True, s_ext=SERIF_EXT * 0.68, seed=seed + 2)
    draw_diag_bar(c, x_jr, y_up_bot, xr, H_TOP, w_waist, DIAG_THIN * 0.94,
                  serif_bot=False, serif_top=True, s_ext=SERIF_EXT * 0.68, seed=seed + 3)
    draw_diag_bar(c, x_jl, y_dn_top, xl, 0.0, DIAG_W * 0.90, w_waist,
                  serif_bot=True, serif_top=False, s_ext=SERIF_EXT * 0.68, seed=seed + 4)
    draw_diag_bar(c, x_jr, y_dn_top, xr, 0.0, DIAG_W * 0.90, w_waist,
                  serif_bot=True, serif_top=False, s_ext=SERIF_EXT * 0.68, seed=seed + 5)
    # Центральный ствол рисуется поверх узла, гарантируя идеально чистую талию
    draw_serif_stem(c, cx, 0.0, H_TOP, stem_zhe, seed=seed)
    return c

save_glyph_canvas("Ж", render_Cyr_Zhe())

# З: переработана под аутентичные скруглённые крючки-засечки в стиле оригинальных C и G
def draw_Ze_shape(c, scale_w=1.0, seed=180):
    w_low = max(440.0, W_STD * 0.80) * scale_w
    w_up = w_low * 0.90
    x_off = w_low - w_up
    side_up = min(STEM_W * 0.86, w_up * 0.31)
    side_low = min(STEM_W * 0.92, w_low * 0.31)
    bar_z = min(BAR_H * 0.90, 80.0)

    # Верхняя и нижняя открытые влево дуги заканчиваются точно в верхней/нижней касательной,
    # чтобы крючок C / G безшовно входил в свод без белых щелей
    draw_open_arc(c, x_off, x_off + w_up, H_MID - bar_z * 0.44, H_TOP,
                  side_t=side_up, h_t=bar_z, open_side="left",
                  ang_start_deg=-94.0, ang_end_deg=92.0, terminal_serif=False, p=2.25, seed=seed)
    draw_open_arc(c, 0.0, w_low, 0.0, H_MID + bar_z * 0.44,
                  side_t=side_low, h_t=bar_z, open_side="left",
                  ang_start_deg=-92.0, ang_end_deg=94.0, terminal_serif=False, p=2.25, seed=seed + 1)

    # Верхняя левая дуговая засечка в стиле C / G (без квадратного гвоздя и без зазоров!)
    draw_curve_terminal(c, x_off + 2.0, H_TOP, side="left", direction="down",
                        bar_h=bar_z, drop=max(64.0, bar_z * 0.92), width=max(74.0, side_up * 0.72),
                        join_x=w_up * 0.56, seed=seed + 10)
    # Нижняя левая дуговая засечка в стиле C / G
    draw_curve_terminal(c, 0.0, 0.0, side="left", direction="up",
                        bar_h=bar_z, drop=max(66.0, bar_z * 0.96), width=max(78.0, side_low * 0.74),
                        join_x=w_low * 0.56, seed=seed + 12)

    # Плавный центральный узел, соединяющий обе дуги в единую линию
    draw_bar_beak(c, w_low * 0.25, w_low * 0.72,
                  H_MID - bar_z * 0.44, H_MID + bar_z * 0.44, seed=seed + 2)

def render_Cyr_Ze(seed=180):
    c = make_canvas()
    draw_Ze_shape(c, scale_w=1.0, seed=seed)
    return c

save_glyph_canvas("З", render_Cyr_Ze())

# И из отзеркаленной реальной N; Й использует готовый чистый контур И без повторного размытия
def render_Cyr_I():
    c = make_canvas()
    if "N" in masks:
        stamp_mask(c, masks["N"], 0.0, 0.0, target_h=H_TOP, flip_x=True)
    else:
        c = np.fliplr(render_N(seed=190))
    return c

pl_i, pr_i = optical_pads("И")
vectorize_mask_to_glyph(
    "И", render_Cyr_I(), pad_left=pl_i, pad_right=pr_i,
    exact_y_bot=0.0, exact_h=H_TOP,
    turdsize=22, alphamax=1.15, opttol=0.34,
    blur_radius=0.0, tag="И",
)

def build_Cyr_ShortI():
    g_i = GLYPH_STORE[ord("И")]
    bi = g_i["bbox"]
    iw = max(120.0, bi[2] - bi[0])
    icx = 0.5 * (bi[0] + bi[2])
    bw = max(185.0, iw * 0.46)
    bh = 68.0
    by = H_TOP + 38.0
    c_br = make_canvas()
    draw_breve_arc(c_br, icx, by, bw, bh, seed=195)
    g_br = vectorize_mask_to_glyph(
        "\uE002", c_br, pad_left=0, pad_right=0,
        exact_y_bot=by, exact_h=bh + max(30.0, bh * 0.52) * 0.54,
        blur_radius=0.8, tag="breve",
    )
    bb = g_br["bbox"]
    br_ops = g_br["ops"]
    if bb[2] > bb[0]:
        dx = icx - 0.5 * (bb[0] + bb[2])
        br_ops = _replay_ops_with_transform(br_ops, (1.0, 0.0, 0.0, 1.0, dx, 0.0))
    GLYPH_STORE.pop(ord("\uE002"), None)

    combined = _normalize_winding_ops(list(g_i["ops"]) + br_ops, outer_cw=(not IS_OTF))
    GLYPH_STORE[ord("Й")] = {"ops": combined, "width": g_i["width"], "bbox": _ops_bounds(combined)}

build_Cyr_ShortI()

# К и Х
save_glyph_canvas("К", render_K(seed=200))
save_glyph_canvas("Х", render_X(seed=205))

# У: левый штрих вычисляется по точному уравнению основной диагонали и полностью
# прячется внутри её контура — внешний правый край остаётся идеально ровным!
def render_Cyr_U(seed=210):
    c = make_canvas()
    w_u = max(425.0, W_STD * 0.82)
    x_l = SERIF_EXT
    x_r = SERIF_EXT + w_u
    x_foot = x_l + w_u * 0.14

    # Сначала строим геометрию основной диагонали (foot -> top-right)
    w_main_bot = DIAG_THIN * 1.00
    w_main_top = DIAG_THIN * 0.96
    inv_cos_main = min(1.38, math.hypot(x_r - x_foot, H_TOP) / H_TOP)

    y_j = H_TOP * 0.34
    t_j = y_j / H_TOP
    x_main_j = x_foot + (x_r - x_foot) * t_j
    w_main_j = w_main_bot + (w_main_top - w_main_bot) * t_j
    h_main_j = 0.5 * w_main_j * inv_cos_main

    # Левый штрих плавно сужается к месту стыка и сдвигается внутрь основной диагонали
    w_arm_top = DIAG_W * 0.98
    w_arm_bot = min(DIAG_W * 0.72, w_main_j * 0.82)
    inv_cos_arm = min(1.38, math.hypot(x_main_j - x_l, H_TOP - y_j) / max(1e-3, H_TOP - y_j))
    h_arm_bot = 0.5 * w_arm_bot * inv_cos_arm
    # Гарантируем: правый нижний угол левого штриха <= правого края основной диагонали - 6.0
    max_x_j = x_main_j + h_main_j - h_arm_bot - 6.0
    x_j = min(x_main_j - 4.0, max_x_j)

    draw_diag_bar(c, x_j, y_j, x_l, H_TOP, w_arm_bot, w_arm_top,
                  serif_bot=False, serif_top=True, s_ext=SERIF_EXT * 0.78, seed=seed)
    draw_diag_bar(c, x_foot, 0.0, x_r, H_TOP, w_main_bot, w_main_top,
                  serif_bot=True, serif_top=True, s_ext=SERIF_EXT * 0.80, seed=seed + 1)
    return c

save_glyph_canvas("У", render_Cyr_U())

# Ф: реальный овал O + монолитный центрированный ствол поверх (БЕЗ белых прорезей!)
def render_Cyr_Ef(seed=220):
    c = make_canvas()
    th = H_TOP * 0.72
    bo = draw_oval_donor(c, 0.0, H_MID - th * 0.5, scale_x=1.02, scale_y=0.72)
    cx = 0.5 * (bo[0] + bo[2])
    draw_serif_stem(c, cx, -26.0, H_TOP + 26.0, STEM_W * 0.96, seed=seed)
    return c

save_glyph_canvas("Ф", render_Cyr_Ef())

# Ш, Щ, Ц
def draw_Sha_base(c, seed=230):
    w_s = max(72.0, STEM_W * 0.78)
    gap = max(128.0, STEM_W * 1.18)
    x1 = SERIF_EXT + w_s * 0.5
    x2 = x1 + w_s + gap
    x3 = x2 + w_s + gap
    draw_serif_stem(c, x1, 0.0, H_TOP, w_s, top_serif=True, bot_serif=False,
                    sl_ext=SERIF_EXT * 0.85, sr_ext=SERIF_EXT * 0.65, seed=seed)
    draw_serif_stem(c, x2, 0.0, H_TOP, w_s, top_serif=True, bot_serif=False,
                    sl_ext=SERIF_EXT * 0.65, sr_ext=SERIF_EXT * 0.65, seed=seed + 1)
    draw_serif_stem(c, x3, 0.0, H_TOP, w_s, top_serif=True, bot_serif=False,
                    sl_ext=SERIF_EXT * 0.65, sr_ext=SERIF_EXT * 0.85, seed=seed + 2)
    base_l = x1 - w_s * 0.5 - SERIF_EXT * 0.25
    base_r = x3 + w_s * 0.5 + SERIF_EXT * 0.25
    draw_bar_beak(c, base_l, base_r, 0.0, BAR_H, seed=seed + 3)
    return base_l, base_r

c_sh = make_canvas()
draw_Sha_base(c_sh)
save_glyph_canvas("Ш", c_sh)

c_shch = make_canvas()
_, sh_br = draw_Sha_base(c_shch)
sh_ext = max(38.0, SERIF_EXT * 0.80)
draw_bar_beak(c_shch, sh_br - 24.0, sh_br + sh_ext, 0.0, BAR_H, seed=236)
draw_descender_tail(c_shch, sh_br + sh_ext, BAR_H * 0.72, w=max(62.0, STEM_W * 0.72), drop=112.0, seed=237)
save_glyph_canvas("Щ", c_shch)

def render_Cyr_Tse(seed=240):
    c = make_canvas()
    gap = max(218.0, W_STD - 2.1 * STEM_W)
    xl = SERIF_EXT + STEM_W * 0.5
    xr = xl + STEM_W + gap
    draw_serif_stem(c, xl, 0.0, H_TOP, STEM_W, top_serif=True, bot_serif=False, seed=seed)
    draw_serif_stem(c, xr, 0.0, H_TOP, STEM_W, top_serif=True, bot_serif=False, seed=seed + 1)
    base_l = xl - STEM_W * 0.5 - SERIF_EXT * 0.25
    base_r = xr + STEM_W * 0.5 + max(42.0, SERIF_EXT * 0.88)
    draw_bar_beak(c, base_l, base_r, 0.0, BAR_H, seed=seed + 2)
    draw_descender_tail(c, base_r, BAR_H * 0.72, w=max(62.0, STEM_W * 0.72), drop=112.0, seed=seed + 3)
    return c

save_glyph_canvas("Ц", render_Cyr_Tse())

# Ч
def render_Cyr_Che(seed=250):
    c = make_canvas()
    w_ch = max(395.0, W_STD * 0.78)
    xr = SERIF_EXT + w_ch - STEM_W * 0.5
    xl = SERIF_EXT + STEM_W * 0.45
    y_bot = H_TOP * 0.36
    x_mid_join = xr
    bowl_outer = [
        (xl - STEM_W * 0.45, H_TOP),
        (xl - STEM_W * 0.45, y_bot + 145.0),
        (xl - STEM_W * 0.15, y_bot + 42.0),
        (xl + 82.0, y_bot),
        (x_mid_join, y_bot),
        (x_mid_join, y_bot + BAR_H),
        (xl + 92.0, y_bot + BAR_H),
        (xl + STEM_W * 0.45, y_bot + BAR_H + 34.0),
        (xl + STEM_W * 0.45, H_TOP),
    ]
    draw_poly_ink(c, organic_poly(bowl_outer, step=42.0, amp=ROUGH_AMP * 0.45, seed=seed + 1), ink=True)
    draw_bar_beak(c, xl - STEM_W * 0.45 - SERIF_EXT * 0.80, xl + STEM_W * 0.45 + SERIF_EXT * 0.80,
                  H_TOP - SERIF_H, H_TOP, seed=seed + 2)
    draw_serif_stem(c, xr, 0.0, H_TOP, STEM_W, seed=seed)
    return c

save_glyph_canvas("Ч", render_Cyr_Che())

# Ь, Ъ, Ы: чаша рисуется ПЕРВОЙ, ствол поверх -> ZERO белых стыков!
def draw_SoftSign(c, seed=260):
    xc = SERIF_EXT + STEM_W * 0.5
    x_sr = xc + STEM_W * 0.5
    bowl_w = max(265.0, W_STD * 0.65)
    draw_d_bowl(c, xc, x_sr, 0.0, H_TOP * 0.56, bowl_w,
                side_t=STEM_W * 0.96, h_t=BAR_H * 0.94, p=2.35, seed=seed + 2)
    draw_serif_stem(c, xc, 0.0, H_TOP, STEM_W, serif_l=True, serif_r=False, seed=seed)
    draw_bar_beak(c, xc, x_sr + SERIF_EXT, H_TOP - SERIF_H, H_TOP, seed=seed + 1)
    return x_sr + bowl_w

c_soft = make_canvas()
draw_SoftSign(c_soft)
save_glyph_canvas("Ь", c_soft)

c_hard = make_canvas()
draw_SoftSign(c_hard)
flag_ext = max(135.0, STEM_W * 1.25)
draw_bar_beak(c_hard, SERIF_EXT - flag_ext, SERIF_EXT + STEM_W, H_TOP - BAR_H, H_TOP,
              down_l=max(86.0, H_TOP * 0.13), seed=265)
save_glyph_canvas("Ъ", c_hard)

c_yery = make_canvas()
soft_rx = draw_SoftSign(c_yery)
yery_gap = max(84.0, STEM_W * 0.78)
draw_serif_stem(c_yery, soft_rx + yery_gap + STEM_W * 0.5, 0.0, H_TOP, STEM_W, seed=270)
save_glyph_canvas("Ы", c_yery)

# Э: отзеркаленная реальная маска C + монолитная перекладина
def render_Cyr_E(seed=275):
    c = make_canvas()
    if "C" in masks:
        bc = stamp_mask(c, masks["C"], 0.0, 0.0, target_h=H_TOP, flip_x=True)
    else:
        draw_open_arc(c, 0.0, W_STD * 0.88, 0.0, H_TOP, open_side="left", seed=seed)
        bc = (0.0, 0.0, W_STD * 0.88, H_TOP)
    cw = bc[2] - bc[0]
    draw_bar_beak(c, bc[0] + cw * 0.24, bc[2] - cw * 0.08,
                  H_MID - BAR_H * 0.45, H_MID + BAR_H * 0.45,
                  down_l=24.0, up_l=24.0, seed=seed + 1)
    return c

save_glyph_canvas("Э", render_Cyr_E())

# Ю: реальный овал O + чистый ствол + монолитная перемычка
def render_Cyr_Yu(seed=280):
    c = make_canvas()
    xc = SERIF_EXT + STEM_W * 0.5
    x_sr = xc + STEM_W * 0.5
    gap = max(78.0, STEM_W * 0.72)
    th = H_TOP * 0.96
    draw_oval_donor(c, x_sr + gap, 0.5 * (H_TOP - th), scale_x=0.78, scale_y=0.96)
    draw_bar_beak(c, xc, x_sr + gap + STEM_W * 0.55, H_MID - BAR_H * 0.45, H_MID + BAR_H * 0.45, seed=seed + 1)
    draw_serif_stem(c, xc, 0.0, H_TOP, STEM_W, seed=seed)
    return c

save_glyph_canvas("Ю", render_Cyr_Yu())

# Я: отзеркаленная реальная маска R
def render_Cyr_Ya(seed=290):
    c = make_canvas()
    if "R" in masks:
        stamp_mask(c, masks["R"], 0.0, 0.0, target_h=H_TOP, flip_x=True)
        return c
    xc = SERIF_EXT + max(300.0, W_STD * 0.68)
    draw_serif_stem(c, xc, 0.0, H_TOP, STEM_W, serif_l=False, serif_r=True, seed=seed)
    tmp = make_canvas()
    draw_d_bowl(tmp, 0.0, STEM_W * 0.5, H_TOP * 0.42, H_TOP, max(240.0, W_STD * 0.62), seed=seed + 1)
    c |= np.fliplr(tmp)
    draw_diag_bar(c, xc - STEM_W * 0.35, H_TOP * 0.46, SERIF_EXT, 0.0, DIAG_W, DIAG_W, serif_bot=True, seed=seed + 2)
    return c

save_glyph_canvas("Я", render_Cyr_Ya())

# ---------------------------------------------------------------------------
# 8. Строчные слоты (а-я, ё, a-z) не заполняются — остаются пустыми
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# 9. Цифры 0–9 и расширенная пунктуация для текстов и повествования
# ---------------------------------------------------------------------------

def save_digit(ch, canvas, pl=34, pr=34):
    vectorize_mask_to_glyph(ch, canvas, pad_left=pl, pad_right=pr, min_width=320, exact_y_bot=0.0, exact_h=H_TOP, blur_radius=1.4, tag=f"d_{ch}")

def render_digit_0():
    c = make_canvas()
    draw_oval_donor(c, 0.0, 0.0, scale_x=0.82, scale_y=1.0)
    return c

def render_digit_1():
    c = make_canvas()
    xc = SERIF_EXT + STEM_W * 1.15
    draw_serif_stem(c, xc, 0.0, H_TOP, STEM_W * 0.96, serif_l=True, serif_r=True,
                    top_serif=False, bot_serif=True, sl_ext=SERIF_EXT * 1.45, sr_ext=SERIF_EXT * 1.45, seed=401)
    # Выраженный верхний левый флажок единицы
    flag_pts = [
        (xc - STEM_W * 1.15 - SERIF_EXT * 0.45, H_TOP - 175.0),
        (xc - STEM_W * 1.15 - SERIF_EXT * 0.05, H_TOP - 235.0),
        (xc - STEM_W * 0.12, H_TOP - 102.0),
        (xc + STEM_W * 0.48, H_TOP),
        (xc - STEM_W * 0.22, H_TOP),
    ]
    draw_poly_ink(c, organic_poly(flag_pts, step=36.0, amp=ROUGH_AMP * 0.42, seed=402), ink=True)
    return c

def render_digit_2():
    c = make_canvas()
    w_2 = max(415.0, W_STD * 0.76)
    bar_2 = min(BAR_H * 0.92, 82.0)
    # Верхняя дуга с мягким крючком-засечкой C/G слева
    draw_open_arc(c, 8.0, w_2, H_TOP * 0.42, H_TOP,
                  side_t=min(STEM_W * 0.88, w_2 * 0.30), h_t=bar_2, open_side="left",
                  ang_start_deg=-38.0, ang_end_deg=92.0, terminal_serif=False, p=2.15, seed=403)
    draw_curve_terminal(c, 8.0, H_TOP, side="left", direction="down",
                        bar_h=bar_2, drop=max(64.0, bar_2 * 0.95), width=max(74.0, bar_2 * 1.05),
                        join_x=w_2 * 0.56, seed=404)
    # Плавная диагональ вниз-влево
    spine = cubic_bezier_pts(
        (w_2 - STEM_W * 0.44, H_TOP * 0.58),
        (w_2 - STEM_W * 0.30, H_TOP * 0.34),
        (w_2 * 0.24, H_TOP * 0.26),
        (w_2 * 0.11, bar_2 * 0.55),
        steps=22,
    )
    widths = [max(68.0, STEM_W * 0.82 - 14.0 * (i / 22.0)) for i in range(len(spine))]
    draw_spine_stroke(c, spine, widths, seed=405)
    # Основание с плавным правым клювом L/E вверх
    draw_bar_beak(c, 0.0, w_2 + 16.0, 0.0, bar_2, up_r=max(82.0, bar_2 * 1.08), seed=406)
    return c

def render_digit_3():
    c = make_canvas()
    draw_Ze_shape(c, scale_w=0.96, seed=407)
    return c

def render_digit_4():
    c = make_canvas()
    w_4 = max(440.0, W_STD * 0.80)
    xc_r = w_4 - STEM_W * 0.62 - SERIF_EXT * 0.4
    bar_4 = min(BAR_H * 0.90, 80.0)
    y_bar = H_TOP * 0.28
    draw_serif_stem(c, xc_r, 0.0, H_TOP, STEM_W * 0.92, top_serif=False, bot_serif=True, seed=408)
    draw_diag_bar(c, 28.0, y_bar + bar_4 * 0.45, xc_r - STEM_W * 0.10, H_TOP,
                  DIAG_THIN * 0.96, DIAG_THIN * 0.92, seed=409)
    draw_bar_beak(c, 0.0, w_4, y_bar, y_bar + bar_4, up_r=14.0, down_r=14.0, seed=410)
    return c

def render_digit_5():
    c = make_canvas()
    w_5 = max(430.0, W_STD * 0.78)
    bar_5 = min(BAR_H * 0.90, 80.0)
    stem_x = SERIF_EXT * 0.5 + STEM_W * 0.46
    # Верхняя перекладина с мягким клювом F справа
    draw_bar_beak(c, stem_x - STEM_W * 0.45, w_5 * 0.96, H_TOP - bar_5, H_TOP,
                  down_r=max(74.0, bar_5 * 0.96), seed=411)
    draw_serif_stem(c, stem_x, H_TOP * 0.44, H_TOP, STEM_W * 0.88,
                    top_serif=False, bot_serif=False, seed=412)
    # Нижняя открытая дуга с мягким крючком C/G слева вверх
    draw_open_arc(c, 0.0, w_5, 0.0, H_TOP * 0.58,
                  side_t=min(STEM_W * 0.92, w_5 * 0.30), h_t=bar_5, open_side="left",
                  ang_start_deg=-92.0, ang_end_deg=118.0, terminal_serif=False, p=2.20, seed=413)
    draw_curve_terminal(c, 0.0, 0.0, side="left", direction="up",
                        bar_h=bar_5, drop=max(64.0, bar_5 * 0.94), width=max(76.0, bar_5 * 1.05),
                        join_x=w_5 * 0.56, seed=414)
    return c

def render_digit_6():
    c = make_canvas()
    w_6 = max(435.0, W_STD * 0.78)
    bar_6 = min(BAR_H * 0.90, 78.0)
    side_6 = min(STEM_W * 0.88, w_6 * 0.28)
    spine = cubic_bezier_pts(
        (w_6 * 0.68, H_TOP - bar_6 * 0.48),
        (w_6 * 0.30, H_TOP + 10.0),
        (w_6 * 0.04, H_TOP * 0.62),
        (w_6 * 0.12, H_TOP * 0.22),
        steps=26,
    )
    widths = [bar_6 * (0.88 + 0.20 * (i / 26.0)) for i in range(len(spine))]
    draw_spine_stroke(c, spine, widths, seed=415)
    # Верхний правый крючок C/G с безшовным переходом в верхний свод
    draw_curve_terminal(c, w_6 * 0.94, H_TOP, side="right", direction="down",
                        bar_h=bar_6, drop=max(56.0, bar_6 * 0.84), width=max(72.0, bar_6 * 0.98),
                        join_x=w_6 * 0.44, seed=416)
    rx = w_6 * 0.48
    ry = H_TOP * 0.30
    draw_ring_oval(c, w_6 * 0.50, ry, rx, ry, stroke_x=side_6, stroke_y=bar_6 * 0.96, p=2.25, seed=417)
    return c

def render_digit_7():
    c = make_canvas()
    w_7 = max(435.0, W_STD * 0.78)
    bar_7 = min(BAR_H * 0.92, 82.0)
    draw_bar_beak(c, 0.0, w_7, H_TOP - bar_7, H_TOP, down_l=max(106.0, H_TOP * 0.16), seed=418)
    spine = cubic_bezier_pts(
        (w_7 - STEM_W * 0.42, H_TOP - bar_7 * 0.45),
        (w_7 * 0.66, H_TOP * 0.52),
        (w_7 * 0.46, H_TOP * 0.28),
        (w_7 * 0.40, SERIF_H * 0.45),
        steps=22,
    )
    widths = [max(78.0, STEM_W * 0.90) for _ in spine]
    draw_spine_stroke(c, spine, widths, seed=419)
    draw_bar_beak(c, w_7 * 0.40 - STEM_W * 0.48 - SERIF_EXT * 0.75,
                  w_7 * 0.40 + STEM_W * 0.48 + SERIF_EXT * 0.75,
                  0.0, SERIF_H, seed=420)
    return c

def render_digit_8():
    c = make_canvas()
    w_low = max(435.0, W_STD * 0.78)
    w_up = w_low * 0.88
    cx = w_low * 0.5
    bar_8 = min(BAR_H * 0.88, 76.0)
    side_8 = min(STEM_W * 0.86, w_low * 0.27)
    draw_ring_oval(c, cx, H_TOP * 0.73, w_up * 0.5, H_TOP * 0.27, stroke_x=side_8 * 0.92, stroke_y=bar_8 * 0.92, p=2.25, seed=421)
    draw_ring_oval(c, cx, H_TOP * 0.27, w_low * 0.5, H_TOP * 0.27, stroke_x=side_8, stroke_y=bar_8, p=2.25, seed=422)
    return c

def render_digit_9():
    # Гармоничная симметрия с 6: поворот на 180° с выравниванием на базовую линию
    return np.flipud(np.fliplr(render_digit_6()))

for dch, dfn in [
    ("0", render_digit_0), ("1", render_digit_1), ("2", render_digit_2),
    ("3", render_digit_3), ("4", render_digit_4), ("5", render_digit_5),
    ("6", render_digit_6), ("7", render_digit_7), ("8", render_digit_8),
    ("9", render_digit_9),
]:
    save_digit(dch, dfn())

def save_punct(ch, canvas, pl=34, pr=34, min_w=180):
    vectorize_mask_to_glyph(ch, canvas, pad_left=pl, pad_right=pr, min_width=min_w, blur_radius=1.2, tag=f"p_{ord(ch)}")

# Базовые и повествовательные знаки препинания
c = make_canvas(); draw_diag_bar(c, 0.0, -28.0, 280.0, H_TOP + 24.0, DIAG_THIN * 0.85, DIAG_THIN * 0.85, seed=301); save_punct("/", c, 34, 34, 260)
c = make_canvas(); draw_diag_bar(c, 0.0, H_TOP + 24.0, 280.0, -28.0, DIAG_THIN * 0.85, DIAG_THIN * 0.85, seed=318); save_punct("\\", c, 34, 34, 260)
c = make_canvas(); draw_bar_beak(c, 0.0, 235.0, H_MID - BAR_H * 0.42, H_MID + BAR_H * 0.42, seed=302); save_punct("-", c, 34, 34, 260)
c = make_canvas(); draw_bar_beak(c, 0.0, 355.0, H_MID - BAR_H * 0.40, H_MID + BAR_H * 0.40, seed=303); save_punct("–", c, 28, 28, 380)
c = make_canvas(); draw_bar_beak(c, 0.0, 500.0, H_MID - BAR_H * 0.38, H_MID + BAR_H * 0.38, seed=304); save_punct("—", c, 24, 24, 520)

r_pt = max(44.0, BAR_H * 0.68)
c = make_canvas(); draw_dot(c, r_pt, r_pt, r_pt, r_pt, seed=305); save_punct(".", c, 40, 40, 180)
c = make_canvas(); draw_dot(c, r_pt, H_MID, r_pt * 0.86, r_pt * 0.86, seed=306); save_punct("·", c, 42, 42, 180)
c = make_canvas(); draw_dot(c, r_pt, H_MID, r_pt * 1.15, r_pt * 1.15, seed=307); save_punct("•", c, 42, 42, 220)
c = make_canvas(); draw_dot(c, r_pt, r_pt * 1.2, r_pt * 0.9, r_pt * 0.9, seed=308); draw_dot(c, r_pt, H_TOP * 0.56, r_pt * 0.9, r_pt * 0.9, seed=309); save_punct(":", c, 40, 40, 180)

# Многоточие …
c = make_canvas()
dot_step = max(r_pt * 2.9, 145.0)
for idx in range(3):
    draw_dot(c, r_pt + idx * dot_step, r_pt * 0.96, r_pt * 0.92, r_pt * 0.92, seed=320 + idx)
save_punct("…", c, 36, 36, 460)

c = make_canvas(); draw_dot(c, r_pt, r_pt, r_pt * 0.88, r_pt * 0.88, seed=310); draw_diag_bar(c, r_pt * 0.45, -72.0, r_pt * 1.25, r_pt, 34.0, 48.0, seed=311); save_punct(",", c, 38, 38, 180)
c = make_canvas(); draw_dot(c, r_pt, r_pt, r_pt * 0.88, r_pt * 0.88, seed=310); draw_diag_bar(c, r_pt * 0.45, -72.0, r_pt * 1.25, r_pt, 34.0, 48.0, seed=311); draw_dot(c, r_pt * 1.05, H_TOP * 0.56, r_pt * 0.88, r_pt * 0.88, seed=312); save_punct(";", c, 38, 38, 180)
c = make_canvas(); draw_dot(c, STEM_W * 0.5, r_pt * 0.9, r_pt * 0.88, r_pt * 0.88, seed=313); draw_diag_bar(c, STEM_W * 0.5, r_pt * 2.5, STEM_W * 0.5, H_TOP, STEM_W * 0.52, STEM_W * 0.94, seed=314); save_punct("!", c, 42, 42, 190)

# Вопросительный знак ?
def render_question():
    c = make_canvas()
    w_q = max(355.0, W_STD * 0.62)
    bar_q = min(BAR_H * 0.88, 76.0)
    cx = w_q * 0.48
    draw_open_arc(c, 0.0, w_q, H_TOP * 0.42, H_TOP,
                  side_t=min(STEM_W * 0.82, w_q * 0.30), h_t=bar_q, open_side="left",
                  ang_start_deg=-68.0, ang_end_deg=92.0, terminal_serif=False, p=2.15, seed=325)
    # Аутентичный крючок-засечка C/G на левом кончике вопросительного знака
    draw_curve_terminal(c, 0.0, H_TOP, side="left", direction="down",
                        bar_h=bar_q, drop=max(56.0, bar_q * 0.82), width=max(68.0, bar_q * 0.96),
                        join_x=w_q * 0.56, seed=326)
    # Плавная шейка к точке
    spine = cubic_bezier_pts(
        (w_q * 0.72, H_TOP * 0.49),
        (cx + 28.0, H_TOP * 0.42),
        (cx, H_TOP * 0.34),
        (cx, r_pt * 2.65),
        steps=16,
    )
    widths = [max(54.0, STEM_W * 0.66 - 16.0 * (i / 16.0)) for i in range(len(spine))]
    draw_spine_stroke(c, spine, widths, seed=327)
    draw_dot(c, cx, r_pt * 0.94, rx=r_pt * 0.90, ry=r_pt * 0.90, seed=328)
    return c

save_punct("?", render_question(), 36, 36, 300)

# Круглые и квадратные скобки
c_pl = make_canvas(); draw_open_arc(c_pl, 0.0, 190.0, -35.0, H_TOP + 25.0, side_t=BAR_H * 0.94, h_t=BAR_H * 0.72, open_side="right", ang_start_deg=-118.0, ang_end_deg=118.0, terminal_serif=False, p=2.0, seed=315); save_punct("(", c_pl, 32, 24, 220)
save_punct(")", np.fliplr(c_pl), 24, 32, 220)

c_bl = make_canvas()
draw_serif_stem(c_bl, 40.0, -30.0, H_TOP + 25.0, max(54.0, BAR_H * 0.72), serif_l=False, serif_r=False, seed=329)
draw_bar_beak(c_bl, 14.0, 190.0, H_TOP - 34.0, H_TOP + 25.0, seed=330)
draw_bar_beak(c_bl, 14.0, 190.0, -30.0, 28.0, seed=331)
save_punct("[", c_bl, 34, 24, 220)
save_punct("]", np.fliplr(c_bl), 24, 34, 220)

# Кавычки: прямые и типографские (« » „ “ ”)
c = make_canvas(); draw_diag_bar(c, 0.0, H_TOP * 0.72, 24.0, H_TOP, 34.0, 50.0, seed=316); save_punct("'", c, 36, 36, 140)
c = make_canvas(); draw_diag_bar(c, 0.0, H_TOP * 0.72, 24.0, H_TOP, 34.0, 50.0, seed=316); draw_diag_bar(c, 88.0, H_TOP * 0.72, 112.0, H_TOP, 34.0, 50.0, seed=317); save_punct('"', c, 36, 36, 220)

c_gl = make_canvas()
for off in (0.0, 138.0):
    draw_diag_bar(c_gl, off + 115.0, H_TOP * 0.68, off, H_TOP * 0.44, 52.0, 44.0, seed=332)
    draw_diag_bar(c_gl, off, H_TOP * 0.44, off + 115.0, H_TOP * 0.20, 44.0, 52.0, seed=333)
save_punct("«", c_gl, 30, 28, 280)
save_punct("»", np.fliplr(c_gl), 28, 30, 280)

c_qlow = make_canvas()
for off in (0.0, 108.0):
    draw_dot(c_qlow, off + 36.0, r_pt * 1.15, rx=32.0, ry=34.0, seed=334)
    draw_diag_bar(c_qlow, off + 14.0, -68.0, off + 46.0, r_pt * 1.0, 26.0, 38.0, seed=335)
save_punct("„", c_qlow, 32, 32, 240)
c_qhi = np.flipud(np.fliplr(c_qlow))
vectorize_mask_to_glyph("“", c_qhi, pad_left=32, pad_right=32, exact_y_bot=H_TOP - 155.0, exact_h=155.0, blur_radius=1.1, tag="qhi_l")
vectorize_mask_to_glyph("”", c_qlow, pad_left=32, pad_right=32, exact_y_bot=H_TOP - 155.0, exact_h=155.0, blur_radius=1.1, tag="qhi_r")

# Знак номера №
def render_numero():
    c = make_canvas()
    # Левая N
    if "N" in masks:
        bn = stamp_mask(c, masks["N"], 0.0, 0.0, target_h=H_TOP * 0.96)
    else:
        c = render_N(seed=340)
        bn = (0.0, 0.0, W_STD * 0.85, H_TOP)
    x_o = bn[2] + 38.0
    rx = 104.0
    ry = 136.0
    draw_ring_oval(c, x_o + rx, H_TOP - ry - 12.0, rx, ry, stroke_x=48.0, stroke_y=46.0, p=2.1, seed=341)
    draw_bar_beak(c, x_o + 8.0, x_o + rx * 2.0 - 8.0, H_TOP - ry * 2.0 - 98.0, H_TOP - ry * 2.0 - 44.0, seed=342)
    return c

save_punct("№", render_numero(), 30, 32, 540)

# Математические / справочные знаки (+ = * %)
c = make_canvas()
draw_bar_beak(c, 0.0, 360.0, H_MID - BAR_H * 0.44, H_MID + BAR_H * 0.44, seed=343)
draw_bar_beak(c, 180.0 - BAR_H * 0.44, 180.0 + BAR_H * 0.44, H_MID - 180.0, H_MID + 180.0, seed=344)
save_punct("+", c, 34, 34, 360)

c = make_canvas()
draw_bar_beak(c, 0.0, 360.0, H_MID + 58.0, H_MID + 58.0 + BAR_H * 0.84, seed=345)
draw_bar_beak(c, 0.0, 360.0, H_MID - 58.0 - BAR_H * 0.84, H_MID - 58.0, seed=346)
save_punct("=", c, 34, 34, 360)

c = make_canvas()
cx_a, cy_a = 160.0, H_TOP * 0.72
for deg in (0, 60, 120):
    a = math.radians(deg)
    r_a = 128.0
    dx, dy = math.cos(a) * r_a, math.sin(a) * r_a
    draw_spine_stroke(c, [(cx_a - dx, cy_a - dy), (cx_a + dx, cy_a + dy)], [44.0, 44.0], seed=347 + deg)
save_punct("*", c, 32, 32, 280)

c = make_canvas()
draw_diag_bar(c, 28.0, 0.0, 400.0, H_TOP, max(54.0, DIAG_THIN * 0.76), max(54.0, DIAG_THIN * 0.76), seed=350)
draw_ring_oval(c, 108.0, H_TOP - 142.0, 104.0, 134.0, stroke_x=48.0, stroke_y=46.0, p=2.1, seed=351)
draw_ring_oval(c, 326.0, 142.0, 104.0, 134.0, stroke_x=48.0, stroke_y=46.0, p=2.1, seed=352)
save_punct("%", c, 30, 30, 440)

# Амперсанд &
def render_ampersand():
    c = make_canvas()
    # Верхняя петля + нижняя петля + правый вынос
    draw_ring_oval(c, 210.0, H_TOP * 0.75, 138.0, 152.0, stroke_x=66.0, stroke_y=60.0, p=2.1, seed=355)
    draw_open_arc(c, 0.0, 415.0, 0.0, H_TOP * 0.56, side_t=74.0, h_t=68.0, open_side="right",
                  ang_start_deg=-155.0, ang_end_deg=118.0, terminal_serif=False, p=2.15, seed=356)
    draw_diag_bar(c, 125.0, H_TOP * 0.62, 420.0, 0.0, DIAG_W * 0.88, DIAG_W * 0.78,
                  serif_bot=True, s_ext=32.0, seed=357)
    draw_bar_beak(c, 320.0, 470.0, H_TOP * 0.34, H_TOP * 0.34 + 54.0, seed=358)
    return c

save_punct("&", render_ampersand(), 30, 30, 450)

# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# 10. Упаковка готового TTF / OTF через fontTools (без FontForge!)
# ---------------------------------------------------------------------------

def _glyph_name(cp):
    if cp == 32:
        return "space"
    if cp == 160:
        return "nbspace"
    if 65 <= cp <= 90:
        return chr(cp)
    if 97 <= cp <= 122:
        return chr(cp)
    return f"uni{cp:04X}"

def _build_font_with_fonttools(glyph_store, out_path, family_name):
    fb = FontBuilder(EM_SIZE, isTTF=(not IS_OTF))
    ordered_cps = sorted(glyph_store.keys())
    glyph_order = [".notdef"]
    cmap = {}
    metrics = {".notdef": (int(max(240, W_STD * 0.52)), 0)}

    for cp in ordered_cps:
        gn = _glyph_name(cp)
        if gn not in glyph_order:
            glyph_order.append(gn)
        cmap[cp] = gn

    fb.setupGlyphOrder(glyph_order)
    fb.setupCharacterMap(cmap)

    if IS_OTF:
        charstrings = {}
        nd_pen = T2CharStringPen(metrics[".notdef"][0], None)
        charstrings[".notdef"] = nd_pen.getCharString()
        for cp in ordered_cps:
            gn = _glyph_name(cp)
            entry = glyph_store[cp]
            w_adv = int(entry["width"])
            ops = _fit_ops_to_max_points(entry["ops"], CLI_MAX_POINTS, is_otf=True)
            pen = T2CharStringPen(w_adv, None)
            for cmd, args in ops:
                getattr(pen, cmd)(*args)
            charstrings[gn] = pen.getCharString()
            lsb = int(round(entry["bbox"][0])) if ops else 0
            metrics[gn] = (w_adv, lsb)
        fb.setupCFF(
            psName=f"{family_name}-Regular",
            fontInfo={"FullName": f"{family_name} Regular", "FamilyName": family_name},
            charStringsDict=charstrings,
            privateDict={"defaultWidthX": 0, "nominalWidthX": 0},
        )
    else:
        glyf_dict = {}
        nd_pen = TTGlyphPen(None)
        glyf_dict[".notdef"] = nd_pen.glyph()
        for cp in ordered_cps:
            gn = _glyph_name(cp)
            entry = glyph_store[cp]
            w_adv = int(entry["width"])
            tt_ops = _fit_ops_to_max_points(entry["ops"], CLI_MAX_POINTS, is_otf=False)
            tt_pen = TTGlyphPen(None)
            for cmd, args in tt_ops:
                if cmd in ("moveTo", "lineTo"):
                    rounded = ((int(round(args[0][0])), int(round(args[0][1]))),)
                    getattr(tt_pen, cmd)(*rounded)
                elif cmd == "qCurveTo":
                    rounded = tuple(
                        None if a is None else (int(round(a[0])), int(round(a[1])))
                        for a in args
                    )
                    tt_pen.qCurveTo(*rounded)
                elif cmd == "curveTo":
                    rounded = tuple((int(round(a[0])), int(round(a[1]))) for a in args)
                    tt_pen.curveTo(*rounded)
                else:
                    getattr(tt_pen, cmd)(*args)
            glyf_dict[gn] = tt_pen.glyph()
            lsb = int(round(entry["bbox"][0])) if tt_ops else 0
            metrics[gn] = (w_adv, lsb)
        fb.setupGlyf(glyf_dict)

    fb.setupHorizontalMetrics(metrics)
    fb.setupHorizontalHeader(ascent=ASCENT, descent=DESCENT, lineGap=0)
    fb.setupNameTable({
        "familyName": family_name,
        "styleName": "Regular",
        "uniqueFontIdentifier": f"{family_name}-Regular",
        "fullName": f"{family_name} Regular",
        "psName": f"{family_name}-Regular",
        "version": "Version 1.0",
    })
    fb.setupOS2(
        sTypoAscender=ASCENT,
        sTypoDescender=DESCENT,
        sTypoLineGap=0,
        usWinAscent=ASCENT,
        usWinDescent=abs(DESCENT),
        sxHeight=int(X_HEIGHT),
        sCapHeight=int(H_TOP),
    )
    fb.setupPost()
    fb.save(out_path)

try:
    _build_font_with_fonttools(GLYPH_STORE, out_ttf, font_name)
    fmt_label = "OTF (CFF)" if IS_OTF else "TTF (TrueType)"
    print(f"Готово! Шрифт ({fmt_label}, fontTools) сохранён: {out_ttf}")
    print(f"  Имя семейства: {font_name}")
    print(f"  Всего глифов в шрифте: {len(GLYPH_STORE)}")
    print(f"  Распознано латинских букв: {' '.join(sorted(available_latin))}")
    print(f"  Достроено латинских букв:  {' '.join(sorted(built_latin)) or '—'}")
    print(f"  Метрики: STEM_W={M['stem_w']} BAR_H={M['bar_h']} SERIF_EXT={M['serif_ext']} W_STD={M['w_std']}")
    print(f"  Параметры CLI: blur={CLI_BLUR}, max_points={CLI_MAX_POINTS or 'без лимита'}, turdsize={CLI_TURDSIZE}")

    if PREVIEW_PATH:
        def _fit_font(text, max_px, max_width):
            sz = max_px
            tmp_i = Image.new("RGB", (64, 64), "white")
            tmp_d = ImageDraw.Draw(tmp_i)
            while sz >= 20:
                fnt = ImageFont.truetype(out_ttf, sz)
                bb = tmp_d.textbbox((0, 0), text, font=fnt)
                if (bb[2] - bb[0]) <= max_width:
                    return fnt
                sz -= 2
            return ImageFont.truetype(out_ttf, 20)

        os.makedirs(os.path.dirname(PREVIEW_PATH) or ".", exist_ok=True)
        W, H, PAD = 1600, 1180, 50
        canvas = Image.new("RGB", (W, H), "#FAF8F4")
        draw = ImageDraw.Draw(canvas)
        y = 32
        mf = ImageFont.load_default()
        draw.text((PAD, y), f"FONT: {font_name} ({fmt_label})  |  STEM_W={M['stem_w']}  BAR_H={M['bar_h']}  SERIF_EXT={M['serif_ext']}  W_STD={M['w_std']}", fill="#57534E", font=mf)
        y += 22
        draw.text((PAD, y), f"BLUR={CLI_BLUR}  |  MAX_POINTS={CLI_MAX_POINTS or 'auto'}  |  DATASET: {' '.join(sorted(available_latin))}", fill="#57534E", font=mf)
        y += 30
        draw.line([(PAD, y), (W - PAD, y)], fill="#D6CEC2", width=2)
        y += 26
        for text, tsz in [
            ("А Б В Г Д Е Ё Ж З И Й К Л М Н О П", 56),
            ("Р С Т У Ф Х Ц Ч Ш Щ Ъ Ы Ь Э Ю Я", 56),
            ("A B C D E F G H I J K L M N O P Q R S T U V W X Y Z", 48),
            ("---", 20),
            ("0 1 2 3 4 5 6 7 8 9   ·   № 0–21   ·   1909", 50),
            (". , : ; ! ? …  « »  „ “ ”  ( )  [ ]  - – —  / \\  &  + = * %", 42),
            ("---", 20),
            ("ВЕРХОВНАЯ ЖРИЦА   БАШНЯ   ЗВЕЗДА   МИР", 48),
            ("«КТО ТЫ?» — СПРОСИЛА ЖРИЦА…  № 16: БАШНЯ!", 44),
            ("THE HIGH PRIESTESS   THE TOWER   THE WORLD", 46),
            ("TAROT / ТАРО  ·  LOVE & LIGHT  ·  (XXI)", 44),
        ]:
            if text == "---":
                y += 8
                draw.line([(PAD, y), (W - PAD, y)], fill="#E2DBD0", width=2)
                y += 22
                continue
            fnt = _fit_font(text, tsz, W - PAD * 2)
            draw.text((PAD, y), text, fill="#1C1917", font=fnt)
            bb = draw.textbbox((PAD, y), text, font=fnt)
            y = max(y + int(tsz * 1.48), bb[3] + 28)
        canvas.save(PREVIEW_PATH)
        print(f"  Превью сохранено: {PREVIEW_PATH}")
finally:
    _TMP_CTX.cleanup()
