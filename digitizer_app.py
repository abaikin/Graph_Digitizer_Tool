"""
Оцифровщик графиков — GUI на PySide6.

Возможности:
  • Открыть картинку с графиком; калибровка осей по 4 кликам.
  • Справа — список линий: «Добавить линию» / «Удалить линию». Все операции идут
    с выделенной (активной) линией.
  • Клик по линии запоминает её цвет; имя подтягивается из легенды (OCR).
  • «Оцифровать» (или ПРОБЕЛ) строит огибающие + среднюю линию активной линии.
  • «Добавить точки» — докликать пропуски в радиусе; «Ластик» — стереть лишние
    точки в радиусе (клик или протяжка). «Отменить» (Ctrl+Z) откатывает
    добавление/стирание после оцифровки.
  • Слайдер «Сглаживание»; экспорт в Excel — каждая линия на отдельном листе с
    именем линии.
  • Текущий режим показан крупным индикатором; у всех кнопок есть подсказки.

Запуск:  python digitizer_app.py
"""

import io
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("QT_API", "pyside6")

import numpy as np
import pandas as pd
from PIL import Image

from PySide6 import QtWidgets, QtCore, QtGui

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from matplotlib.widgets import RectangleSelector
from matplotlib.colors import rgb_to_hsv
import matplotlib.patches as mpatches


DEFAULT_CALIB = {
    "px_xl": 219.0,  "val_xl": 20.0,
    "px_xr": 1730.0, "val_xr": 70.0,
    "px_yt": 58.0,   "val_yt": 0.50,
    "px_yb": 993.0,  "val_yb": 0.20,
}


def _hsv1(rgb3):
    return rgb_to_hsv(np.asarray(rgb3, np.float32).reshape(1, 1, 3))[0, 0]


_AXNUM = re.compile(r"[-+]?\d+(?:\.\d+)?[eE][-+]?\d+|[-+]?\d+(?:\.\d+)?")


def _parse_number(s):
    """Достать число из OCR-строки (в т.ч. научная запись «1.06E+05»)."""
    m = _AXNUM.search(s.replace(" ", ""))
    if not m:
        return None
    try:
        return float(m.group())
    except ValueError:
        return None


def _clusters(idx, gap):
    """Разбить отсортированный массив индексов на группы по разрывам > gap."""
    if len(idx) == 0:
        return []
    return np.split(idx, np.where(np.diff(idx) > gap)[0] + 1)


def _ransac_fit(px, val, tol_frac=0.04):
    """Линейная подгонка value = m*px + c, устойчивая к выбросам OCR (RANSAC)."""
    px = np.asarray(px, float)
    val = np.asarray(val, float)
    n = len(px)
    if n < 2:
        return None
    best, bestn = None, -1
    for i in range(n):
        for j in range(i + 1, n):
            if px[i] == px[j]:
                continue
            m = (val[j] - val[i]) / (px[j] - px[i])
            c = val[i] - m * px[i]
            tol = tol_frac * abs(m) * (px.max() - px.min()) + 1e-9
            inl = np.abs(val - (m * px + c)) <= tol
            if inl.sum() > bestn:
                bestn, best = int(inl.sum()), inl
    pts = best if (best is not None and bestn >= 2) else np.ones(n, bool)
    m, c = np.polyfit(px[pts], val[pts], 1)
    return float(m), float(c)


class Digitizer:
    """Чистая логика оцифровки — без GUI, чтобы было легко тестировать."""

    def __init__(self):
        self.rgb = None
        self.hsv = None
        self.calib = dict(DEFAULT_CALIB)
        self.exclude_rects = []
        self.auto_legend_rect = None
        self.legend_box_override = None   # ручная рамка легенды (если задана)
        self.use_auto_legend = True
        self.plot_box = None
        self.structure_mask = None
        self.legend_entries = []          # [{'swatch':rgb, 'name':str, 'rows':(y0,y1)}]
        self.x_label = ""                 # подпись оси X из картинки (OCR)
        self.y_label = ""                 # подпись оси Y из картинки (OCR)
        self.x_ticks = []                 # значения делений X (для проверки/сетки)
        self.y_ticks = []                 # значения делений Y
        self.auto_calibrated = False
        self._tess = shutil.which("tesseract")
        self._rapid = None                # ленивый движок RapidOCR
        self._rapid_failed = False

    # ---- загрузка и анализ --------------------------------------------------
    def load_image(self, path):
        img = Image.open(path).convert("RGB")
        self.rgb = np.asarray(img, dtype=np.float32) / 255.0
        self.hsv = rgb_to_hsv(self.rgb)
        h, w, _ = self.rgb.shape
        self.exclude_rects = []
        self.legend_box_override = None
        self.calib = dict(DEFAULT_CALIB)
        self.plot_box = self._calib_box(w, h)
        self.x_label, self.y_label = "", ""
        self.x_ticks, self.y_ticks = [], []
        self.auto_calibrate()             # попытка авто-найти оси и откалибровать
        self._analyze()
        return self.rgb

    def set_legend_box(self, rect):
        """Задать рамку легенды вручную и заново распознать записи внутри неё."""
        x0, x1, y0, y1 = rect
        h, w, _ = self.rgb.shape
        self.legend_box_override = (max(0, min(x0, x1)), min(w, max(x0, x1)),
                                    max(0, min(y0, y1)), min(h, max(y0, y1)))
        self._detect_legend()

    def recalibrated(self):
        h, w, _ = self.rgb.shape
        self.plot_box = self._calib_box(w, h)
        self._analyze()

    def _analyze(self):
        self.structure_mask = self._detect_structure()
        self._detect_legend()

    def _calib_box(self, w, h):
        c = self.calib
        x0 = max(0, min(c["px_xl"], c["px_xr"]))
        x1 = min(w, max(c["px_xl"], c["px_xr"]))
        y0 = max(0, min(c["px_yt"], c["px_yb"]))
        y1 = min(h, max(c["px_yt"], c["px_yb"]))
        return (int(x0), int(x1), int(y0), int(y1))

    # ---- калибровка: пиксель ↔ данные ---------------------------------------
    def px_to_x(self, px):
        c = self.calib
        return c["val_xl"] + (px - c["px_xl"]) * (c["val_xr"] - c["val_xl"]) / (
            c["px_xr"] - c["px_xl"])

    def px_to_y(self, py):
        c = self.calib
        return c["val_yt"] + (py - c["px_yt"]) * (c["val_yb"] - c["val_yt"]) / (
            c["px_yb"] - c["px_yt"])

    def x_to_px(self, xv):
        c = self.calib
        return c["px_xl"] + (xv - c["val_xl"]) * (c["px_xr"] - c["px_xl"]) / (
            c["val_xr"] - c["val_xl"])

    def y_to_px(self, yv):
        c = self.calib
        return c["px_yt"] + (yv - c["val_yt"]) * (c["px_yb"] - c["px_yt"]) / (
            c["val_yb"] - c["val_yt"])

    def extent(self):
        h, w, _ = self.rgb.shape
        return (self.px_to_x(0.0), self.px_to_x(w), self.px_to_y(h), self.px_to_y(0.0))

    # ---- авто-поиск осей и калибровка ---------------------------------------
    def _detect_plot_box(self):
        """Прямоугольник области осей = bbox самых длинных линий (рамка/сетка)."""
        nonwhite = self.rgb.mean(2) < 0.85
        rowf = nonwhite.mean(1)
        colf = nonwhite.mean(0)
        hl = np.where(rowf > 0.5)[0]
        vl = np.where(colf > 0.5)[0]
        if len(hl) < 2 or len(vl) < 2:
            return None
        return (int(vl.min()), int(vl.max()), int(hl.min()), int(hl.max()))

    def _detect_x_axis(self, text, box):
        """Деления и подпись оси X из полосы под рамкой. → ([(px, value)], label)."""
        left, right, top, bottom = box
        h = text.shape[0]
        below = text[bottom + 2:min(h, bottom + 220), :]
        rows_info = []
        for rg in _clusters(np.where(below.sum(1) > 0)[0], 18):
            r0, r1 = bottom + 2 + int(rg.min()), bottom + 2 + int(rg.max())
            xcc = np.where(text[r0:r1 + 1, :].sum(0) > 0)[0]
            if len(xcc) == 0:
                continue
            nums = []
            for cg in _clusters(xcc, 25):
                if len(cg) < 4:
                    continue
                x0, x1 = int(cg.min()), int(cg.max())
                v = _parse_number(self._tess_ocr(self.rgb[max(0, r0 - 4):r1 + 5,
                                                          max(0, x0 - 6):x1 + 7]))
                if v is not None:
                    nums.append(((x0 + x1) / 2, v))
            whole = self._tess_ocr(self.rgb[max(0, r0 - 4):r1 + 5,
                                            max(0, int(xcc.min()) - 8):int(xcc.max()) + 9])
            rows_info.append((r0, r1, nums, whole))
        if not rows_info:
            return [], ""
        numrow = max(rows_info, key=lambda p: len(p[2]))
        xt = numrow[2] if len(numrow[2]) >= 2 else []
        xlabel = ""
        for p in rows_info:
            if p is not numrow and p[0] > numrow[1] and p[3] and _parse_number(p[3]) is None:
                xlabel = p[3]
                break
        return xt, xlabel

    def _detect_y_axis(self, text, box):
        """Деления и подпись оси Y из полосы слева от рамки. → ([(py, value)], label)."""
        left, right, top, bottom = box
        band = text[:, :max(1, left - 6)]
        yt, lefts = [], []
        for rg in _clusters(np.where(band.sum(1) > 0)[0], 18):
            if len(rg) < 8:
                continue
            y0, y1 = int(rg.min()), int(rg.max())
            cc = np.where(text[y0:y1 + 1, :max(1, left - 6)].sum(0) > 0)[0]
            if len(cc) == 0:
                continue
            c0, c1 = int(cc.min()), int(cc.max())
            cy = (y0 + y1) / 2
            v = _parse_number(self._tess_ocr(self.rgb[max(0, y0 - 6):y1 + 7,
                                                      max(0, c0 - 6):c1 + 7]))
            if v is not None and top <= cy <= bottom + 5:
                yt.append((cy, v))
                lefts.append(c0)
        ylabel = ""
        if lefts:
            labels_left = int(np.median(lefts))
            tcols = text[:, :max(1, labels_left - 10)]
            rr = np.where(tcols.sum(1) > 0)[0]
            cx = np.where(tcols.sum(0) > 0)[0]
            if len(rr) > 20 and len(cx):
                crop = self.rgb[max(0, int(rr.min()) - 6):int(rr.max()) + 7,
                                max(0, int(cx.min()) - 6):int(cx.max()) + 7]
                cands = [self._tess_ocr(crop, rot=90), self._tess_ocr(crop, rot=-90)]
                ylabel = max(cands, key=lambda s: len(re.sub(r"[^0-9A-Za-zА-Яа-я]", "", s)))
        return yt, ylabel

    def auto_calibrate(self):
        """Найти оси, деления и подписи; откалибровать (без хардкода).
        Возвращает True при успехе. Иначе калибровка остаётся прежней."""
        self.auto_calibrated = False
        if self.rgb is None:
            return False
        box = self._detect_plot_box()
        if box is None:
            return False
        left, right, top, bottom = box
        if right - left < 50 or bottom - top < 50:
            return False
        bright = self.rgb.mean(2)
        sat = self.rgb.max(2) - self.rgb.min(2)
        text = (bright < 0.55) & (sat < 0.3)
        xt, xlabel = self._detect_x_axis(text, box)
        yt, ylabel = self._detect_y_axis(text, box)
        fitx = _ransac_fit([p for p, _ in xt], [v for _, v in xt]) if len(xt) >= 2 else None
        fity = _ransac_fit([p for p, _ in yt], [v for _, v in yt]) if len(yt) >= 2 else None
        if not fitx or not fity or fitx[0] == 0 or fity[0] == 0:
            return False
        mx, cx = fitx
        my, cy = fity
        self.calib = {
            "px_xl": float(left),   "val_xl": mx * left + cx,
            "px_xr": float(right),  "val_xr": mx * right + cx,
            "px_yt": float(top),    "val_yt": my * top + cy,
            "px_yb": float(bottom), "val_yb": my * bottom + cy,
        }
        self.plot_box = (left, right, top, bottom)
        self.x_label = self._normalize_name(xlabel) if xlabel else ""
        self.y_label = self._normalize_name(ylabel) if ylabel else ""
        # значения делений-инлайеров (для проверочной сетки в тех же координатах)
        tolx = 0.02 * abs(mx) * (right - left) + 1e-9
        toly = 0.02 * abs(my) * (bottom - top) + 1e-9
        self.x_ticks = sorted({round(v, 6) for p, v in xt if abs(v - (mx * p + cx)) <= tolx})
        self.y_ticks = sorted({round(v, 6) for p, v in yt if abs(v - (my * p + cy)) <= toly})
        self.auto_calibrated = True
        return True

    # ---- структура: сетка и оси ---------------------------------------------
    def _detect_structure(self, grid_frac=0.72, axis_frac=0.5):
        h, w, _ = self.rgb.shape
        x0, x1, y0, y1 = self.plot_box
        s, v = self.hsv[..., 1], self.hsv[..., 2]
        gray = (s < 0.12) & (v < 0.93)
        dark = v < 0.30
        struct = np.zeros((h, w), dtype=bool)
        if x1 <= x0 or y1 <= y0:
            return struct
        gsub, dsub = gray[y0:y1, x0:x1], dark[y0:y1, x0:x1]

        def mark(profile, thr, rows):
            for i in np.where(profile >= thr)[0]:
                if rows:
                    struct[y0 + max(0, i - 1):y0 + i + 2, x0:x1] = True
                else:
                    struct[y0:y1, x0 + max(0, i - 1):x0 + i + 2] = True

        mark(gsub.mean(1), grid_frac, True)
        mark(gsub.mean(0), grid_frac, False)
        mark(dsub.mean(1), axis_frac, True)
        mark(dsub.mean(0), axis_frac, False)
        return struct

    # ---- легенда: рамка, образцы цвета и имена (OCR) -------------------------
    def _ensure_rapid(self):
        if self._rapid is not None or self._rapid_failed:
            return
        try:
            from rapidocr_onnxruntime import RapidOCR
            self._rapid = RapidOCR()
        except Exception:  # noqa: BLE001
            self._rapid_failed = True

    def _rapid_ocr(self, crop):
        self._ensure_rapid()
        if self._rapid is None or crop.size == 0:
            return ""
        im = Image.fromarray((np.clip(crop, 0, 1) * 255).astype("uint8")).convert("RGB")
        if im.width < 3 or im.height < 3:
            return ""
        arr = np.asarray(im.resize((im.width * 3, im.height * 3), Image.LANCZOS))
        try:
            res, _ = self._rapid(arr)        # без padding — он ухудшает детекцию
        except Exception:  # noqa: BLE001
            return ""
        if not res:
            return ""
        res = sorted(res, key=lambda r: r[0][0][0])   # боксы слева-направо
        return " ".join(t for _, t, *_ in res)

    def _tess_ocr(self, crop, rot=0):
        """OCR через tesseract (картинка передаётся по stdin, без временных файлов).
        rot — поворот кропа в градусах (для повёрнутой подписи оси Y)."""
        if not self._tess or crop.size == 0:
            return ""
        im = Image.fromarray((np.clip(crop, 0, 1) * 255).astype("uint8")).convert("L")
        if rot:
            im = im.rotate(rot, expand=True)
        if im.width < 3 or im.height < 3:
            return ""
        # без бинаризации (grayscale) и с ×4: так корректнее читается
        # стилизованный шрифт («S1», «F» в «DFM») и сохраняются пробелы/дефисы
        im = im.resize((im.width * 4, im.height * 4), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, format="PNG")
        try:
            out = subprocess.run([self._tess, "-", "stdout", "--psm", "7"],
                                 input=buf.getvalue(), capture_output=True,
                                 timeout=20).stdout
            return out.decode("utf-8", "ignore")
        except Exception:  # noqa: BLE001
            return ""

    @staticmethod
    def _normalize_name(txt):
        txt = re.sub(r"\s+", " ", txt).strip()
        txt = re.sub(r"\s*[-=]\s*", " - ", txt)   # дефис (часто читается как «=»)
        return txt.strip()

    def _ocr(self, crop):
        """OCR строки легенды: сначала tesseract в grayscale (сохраняет пробелы и
        дефисы, верно читает «S1»), затем rapidocr как запас. Нормализация пробелов."""
        txt = self._tess_ocr(crop)
        if not txt:
            txt = self._rapid_ocr(crop)
        return self._normalize_name(txt)

    def _detect_legend(self):
        self.legend_entries = []
        self.auto_legend_rect = None
        # область поиска: ручная рамка (если задана) либо вся область осей
        x0, x1, y0, y1 = self.legend_box_override or self.plot_box
        manual = self.legend_box_override is not None
        if x1 <= x0 or y1 <= y0:
            return
        s = self.hsv[..., 1]
        v = self.hsv[..., 2]
        text = (v < 0.45) & (s < 0.20)
        text[:y0] = False
        text[y1:] = False
        text[:, :x0] = False
        text[:, x1:] = False

        rows = np.where(text.sum(1) > 0.02 * (x1 - x0))[0]
        if rows.size == 0:
            self.auto_legend_rect = (x0, x1, y0, y1) if manual else None
            return
        ry0, ry1 = int(rows.min()), int(rows.max())
        cols = np.where(text[ry0:ry1 + 1].sum(0) > 2)[0]
        if cols.size == 0:
            self.auto_legend_rect = (x0, x1, y0, y1) if manual else None
            return
        tx_min, tx_max = int(cols.min()), int(cols.max())
        legend_left = max(x0, tx_min - 135)
        self.auto_legend_rect = (legend_left, min(x1, tx_max + 12),
                                 max(y0, ry0 - 8), min(y1, ry1 + 12))

        groups = np.split(rows, np.where(np.diff(rows) > 8)[0] + 1)
        # типичная высота записи — по медиане; короткие подписи (напр. «TFM»)
        # дают мало тёмных строк, поэтому восстанавливаем полную высоту по центру
        heights = [int(g.max() - g.min()) for g in groups]
        htyp = int(np.median(heights)) if heights else 0
        for g in groups:
            cen = (int(g.min()) + int(g.max())) // 2
            half = max(htyp // 2, int(g.max() - g.min()) // 2) + 4
            gy0, gy1 = max(y0, cen - half), min(y1, cen + half + 1)
            bh = gy1 - gy0
            colcnt = text[gy0:gy1, x0:x1].sum(0)
            tall = np.where(colcnt >= 0.3 * bh)[0]
            if tall.size == 0:
                continue
            tstart, tend = x0 + int(tall.min()), x0 + int(tall.max())
            swatch = self._swatch_color(gy0, gy1, tstart)
            name = self._ocr(self.rgb[gy0:gy1, max(x0, tstart - 2):tend + 4])
            self.legend_entries.append({"swatch": swatch, "name": name,
                                        "rows": (gy0, gy1)})

        if manual:
            # ручную рамку оставляем как нарисовал пользователь
            self.auto_legend_rect = (x0, x1, y0, y1)
        elif self.legend_entries:
            # авто: рамка по фактическим полосам записей + увеличенный нижний отступ,
            # чтобы низ последней записи (напр. TFM) попадал внутрь целиком
            tops = [e["rows"][0] for e in self.legend_entries]
            bots = [e["rows"][1] for e in self.legend_entries]
            bottom_pad = max(14, htyp // 2)
            self.auto_legend_rect = (legend_left, min(x1, tx_max + 12),
                                     max(y0, min(tops) - 10),
                                     min(y1, max(bots) + bottom_pad))

    def _swatch_color(self, gy0, gy1, tstart):
        x0 = self.plot_box[0]
        sb0, sb1 = max(x0, tstart - 135), max(x0, tstart - 8)
        if sb1 <= sb0:
            return np.zeros(3, np.float32)
        rb = self.rgb[gy0:gy1, sb0:sb1]
        hb = self.hsv[gy0:gy1, sb0:sb1]
        sat, val = hb[..., 1], hb[..., 2]
        colored = sat > 0.18
        if colored.any():
            thr = max(0.18, float(np.quantile(sat[colored], 0.6)))
            sel = sat >= thr
        else:
            sel = val < 0.85
        return np.median(rb[sel], 0) if sel.any() else np.zeros(3, np.float32)

    def name_for_color(self, target):
        """Имя линии из легенды по ближайшему образцу цвета (тон/яркость)."""
        if not self.legend_entries:
            return ""
        th = _hsv1(target)
        best, bd = "", 1e9
        for e in self.legend_entries:
            sh = _hsv1(e["swatch"])
            if th[1] < 0.12 or sh[1] < 0.12:
                d = abs(th[2] - sh[2]) + abs(th[1] - sh[1])
            else:
                dh = abs(th[0] - sh[0])
                d = min(dh, 1.0 - dh)
            if d < bd:
                bd, best = d, e["name"]
        return best

    # ---- маска по цвету -----------------------------------------------------
    def _excludes(self):
        rects = list(self.exclude_rects)
        if self.use_auto_legend and self.auto_legend_rect is not None:
            rects.append(self.auto_legend_rect)
        return rects

    def color_mask(self, target, thr):
        h, w, _ = self.rgb.shape
        th, ts, tv = _hsv1(target)
        H, S, V = self.hsv[..., 0], self.hsv[..., 1], self.hsv[..., 2]
        if ts < 0.12:
            base = (np.abs(V - tv) < thr) & (S < 0.18)
        else:
            dh = np.abs(H - th)
            dh = np.minimum(dh, 1.0 - dh)
            hue_tol = 0.02 + thr * 0.18
            smin = max(0.12, ts * 0.35)
            base = (dh < hue_tol) & (S > smin) & (V > 0.22)
        base &= ~self.structure_mask
        full = np.zeros((h, w), dtype=bool)
        x0, x1, y0, y1 = self.plot_box
        full[y0:y1, x0:x1] = base[y0:y1, x0:x1]
        for (ex0, ex1, ey0, ey1) in self._excludes():
            full[ey0:ey1, ex0:ex1] = False
        return full

    # ---- трекер «с продолжением» от семени -----------------------------------
    def track(self, target, thr, seed_xy, max_gap=3):
        """
        Прослеживает линию столбец за столбцом от точки клика до краёв осей,
        в каждом столбце выбирая кластер пикселей, ближайший к предсказанию.
        Возвращает dict: px(int) -> (py_top, py_bot, py_med).
        """
        mask = self.color_mask(target, thr)
        x0, x1, y0, y1 = self.plot_box
        plot_h = max(1, y1 - y0)
        base_step = max(8.0, 0.02 * plot_h)
        max_step = 0.25 * plot_h

        def clusters(x):
            rows = np.nonzero(mask[:, x])[0]
            if rows.size == 0:
                return []
            return np.split(rows, np.where(np.diff(rows) > max_gap)[0] + 1)

        def center(c):
            return float(np.median(c))

        seed_x = int(np.clip(seed_xy[0], x0, x1 - 1))
        seed_y = float(np.clip(seed_xy[1], y0, y1 - 1))
        start_x, start_cl = None, None
        for dx in range(0, 40):
            for sx in ({seed_x + dx, seed_x - dx} if dx else {seed_x}):
                if not (x0 <= sx < x1):
                    continue
                cs = clusters(sx)
                if not cs:
                    continue
                cl = min(cs, key=lambda c: min(abs(c.min() - seed_y),
                                               abs(c.max() - seed_y),
                                               abs(center(c) - seed_y)))
                d = min(abs(cl.min() - seed_y), abs(cl.max() - seed_y),
                        abs(center(cl) - seed_y))
                if d < 0.12 * plot_h:
                    start_x, start_cl = sx, cl
                    break
            if start_cl is not None:
                break
        if start_cl is None:
            return {}

        accepted = {start_x: (float(start_cl.min()), float(start_cl.max()),
                              center(start_cl))}

        def sweep(direction):
            pred = center(start_cl)
            gap = 0
            x = start_x
            while True:
                x += direction
                if not (x0 <= x < x1):
                    break
                allow = min(max_step, base_step * (1.0 + 0.5 * gap))
                best, bestd = None, None
                for c in clusters(x):
                    if c.min() - 1 <= pred <= c.max() + 1:
                        d = 0.0
                    else:
                        d = min(abs(c.min() - pred), abs(c.max() - pred))
                    if d <= allow and (bestd is None or d < bestd
                                       or (d == bestd and len(c) > len(best))):
                        best, bestd = c, d
                if best is None:
                    gap += 1
                    continue          # не обрываемся на пропуске — идём до края осей
                accepted[x] = (float(best.min()), float(best.max()), center(best))
                pred = center(best)
                gap = 0

        sweep(+1)
        sweep(-1)
        return accepted

    def arrays_from_accepted(self, accepted):
        if not accepted:
            return None
        xs = np.array(sorted(accepted), dtype=float)
        py_top = np.array([accepted[int(x)][0] for x in xs])
        py_bot = np.array([accepted[int(x)][1] for x in xs])
        py_med = np.array([accepted[int(x)][2] for x in xs])
        return {
            "px": xs, "py_top": py_top, "py_bot": py_bot, "py_med": py_med,
            "x": self.px_to_x(xs), "y_top": self.px_to_y(py_top),
            "y_bot": self.px_to_y(py_bot), "y_med": self.px_to_y(py_med),
        }

    def digitize(self, target, thr, seed_xy):
        return self.arrays_from_accepted(self.track(target, thr, seed_xy))


class Line:
    """Одна оцифрованная линия со своим цветом, точками и историей отмен."""

    PALETTE = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
               "#1ec0d0", "#f032e6", "#bfa000", "#000075", "#9A6324"]

    def __init__(self, name, color):
        self.name = name
        self.color = color
        self.target = None        # цвет линии (RGB 0..1)
        self.seed = None          # точка-семя (x, y) в пикселях
        self.accepted = {}        # px -> (top, bot, med)
        self.undo_stack = []      # снимки accepted до операций add/erase
        self.result = None        # кэш массивов arrays_from_accepted
        self.smooth = 0           # своё сглаживание линии (окно; 0 = выкл)
        self.step = 0.0           # шаг дискретизации по X (в единицах данных; 0 = все точки)
        self.visible = True       # показывать ли линию на графике

    def push_undo(self):
        self.undo_stack.append(dict(self.accepted))

    def undo(self):
        if not self.undo_stack:
            return False
        self.accepted = self.undo_stack.pop()
        return True


MODE_STYLE = {
    "pick":    ("РЕЖИМ: ОЦИФРОВКА — кликните по линии, затем «Оцифровать» (Пробел)",
                "#1b7a1b"),
    "add":     ("РЕЖИМ: ДОБАВЛЕНИЕ ТОЧЕК — кликайте у пропусков (в радиусе)", "#b8860b"),
    "erase":   ("РЕЖИМ: ЛАСТИК — кликайте/ведите по лишним точкам (в радиусе)", "#1f6f9a"),
    "exclude": ("РЕЖИМ: ИСКЛЮЧЕНИЕ ОБЛАСТИ — обведите область", "#8a1f8a"),
    "legendbox": ("РЕЖИМ: РАМКА ЛЕГЕНДЫ — обведите легенду заново", "#b5651d"),
    "calib":   ("РЕЖИМ: КАЛИБРОВКА ОСЕЙ — кликайте опорные точки", "#7a1b1b"),
}


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Оцифровщик графиков")
        self.resize(1500, 920)

        self.dig = Digitizer()
        self.image_path = None
        self.lines = []
        self.current_index = -1
        self.mode = "pick"
        self.calib_clicks = []
        self._mask_artist = None
        self._overlay_artists = []
        self._brushing = False
        self._cursor = None

        self._build_ui()
        self._set_mode("pick")

    # ------------------------------------------------------------------ UI ---
    def _build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)

        # --- панель 1: картинка / калибровка / исключения ---
        bar = QtWidgets.QHBoxLayout()
        self.btn_open = QtWidgets.QPushButton("Открыть картинку…")
        self.btn_open.setToolTip("Выбрать файл-изображение с графиком и загрузить его")
        self.btn_open.clicked.connect(self.on_open)
        bar.addWidget(self.btn_open)
        self.btn_calib = QtWidgets.QPushButton("Калибровать оси")
        self.btn_calib.setToolTip("Задать соответствие пиксель→данные по 4 кликам "
                                  "(2 точки на оси X и 2 на оси Y)")
        self.btn_calib.clicked.connect(self.on_calibrate)
        bar.addWidget(self.btn_calib)
        self.chk_legend = QtWidgets.QCheckBox("Авто-исключение легенды")
        self.chk_legend.setToolTip("Автоматически найденная рамка легенды (оранжевая) "
                                   "исключается из оцифровки")
        self.chk_legend.setChecked(True)
        self.chk_legend.stateChanged.connect(self.on_toggle_legend)
        bar.addWidget(self.chk_legend)
        self.btn_exclude = QtWidgets.QPushButton("Исключить область")
        self.btn_exclude.setCheckable(True)
        self.btn_exclude.setToolTip("Обвести мышью прямоугольник, который надо "
                                    "игнорировать при оцифровке")
        self.btn_exclude.clicked.connect(self.on_toggle_exclude)
        bar.addWidget(self.btn_exclude)
        self.btn_clear_excl = QtWidgets.QPushButton("Сбросить ручные")
        self.btn_clear_excl.setToolTip("Удалить все вручную добавленные области-исключения")
        self.btn_clear_excl.clicked.connect(self.on_clear_exclude)
        bar.addWidget(self.btn_clear_excl)
        self.btn_legendbox = QtWidgets.QPushButton("Изменить рамку легенды")
        self.btn_legendbox.setCheckable(True)
        self.btn_legendbox.setToolTip("Обвести легенду вручную (после авто-определения): "
                                      "рамка заменится, имена распознаются заново внутри неё")
        self.btn_legendbox.clicked.connect(self.on_toggle_legendbox)
        bar.addWidget(self.btn_legendbox)
        bar.addStretch(1)
        root.addLayout(bar)

        # --- панель 2: цвет / порог / предпросмотр ---
        bar2 = QtWidgets.QHBoxLayout()
        bar2.addWidget(QtWidgets.QLabel("Цвет линии:"))
        self.swatch = QtWidgets.QLabel()
        self.swatch.setFixedSize(28, 18)
        self.swatch.setToolTip("Цвет, считанный под последним кликом по линии")
        self.swatch.setStyleSheet("background:#cccccc; border:1px solid #555;")
        bar2.addWidget(self.swatch)
        bar2.addSpacing(14)
        lbl_thr = QtWidgets.QLabel("Порог (тон/яркость):")
        bar2.addWidget(lbl_thr)
        self.thr_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.thr_slider.setRange(1, 60)
        self.thr_slider.setValue(11)
        self.thr_slider.setFixedWidth(200)
        self.thr_slider.setToolTip("Допуск при выделении линии по цвету: больше — "
                                   "ловит больше пикселей, но и больше лишнего")
        self.thr_slider.valueChanged.connect(self.on_thr_changed)
        bar2.addWidget(self.thr_slider)
        self.thr_label = QtWidgets.QLabel("0.11")
        bar2.addWidget(self.thr_label)
        bar2.addSpacing(14)
        self.chk_preview = QtWidgets.QCheckBox("Предпросмотр маски")
        self.chk_preview.setToolTip("Подсветить красным пиксели, которые будут "
                                    "захвачены текущим цветом и порогом")
        self.chk_preview.setChecked(True)
        self.chk_preview.stateChanged.connect(self.refresh_preview)
        bar2.addWidget(self.chk_preview)
        bar2.addStretch(1)
        root.addLayout(bar2)

        # --- панель 3: сглаживание / радиус / имя ---
        bar3 = QtWidgets.QHBoxLayout()
        bar3.addWidget(QtWidgets.QLabel("Сглаживание:"))
        self.smooth_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
        self.smooth_slider.setRange(0, 51)
        self.smooth_slider.setValue(0)
        self.smooth_slider.setFixedWidth(200)
        self.smooth_slider.setToolTip("Сглаживание средней линии скользящим средним "
                                      "(0 — без сглаживания)")
        self.smooth_slider.valueChanged.connect(self.on_smooth_changed)
        bar3.addWidget(self.smooth_slider)
        self.smooth_label = QtWidgets.QLabel("выкл")
        bar3.addWidget(self.smooth_label)
        bar3.addSpacing(20)
        bar3.addWidget(QtWidgets.QLabel("Радиус (px):"))
        self.radius_spin = QtWidgets.QSpinBox()
        self.radius_spin.setRange(5, 2000)
        self.radius_spin.setValue(15)
        self.radius_spin.setToolTip("Радиус действия инструментов «Добавить точки» и "
                                    "«Ластик» (в пикселях картинки)")
        bar3.addWidget(self.radius_spin)
        bar3.addSpacing(20)
        bar3.addWidget(QtWidgets.QLabel("Шаг по X:"))
        self.step_spin = QtWidgets.QDoubleSpinBox()
        self.step_spin.setRange(0.0, 1e6)
        self.step_spin.setDecimals(3)
        self.step_spin.setSingleStep(0.1)
        self.step_spin.setValue(0.0)
        self.step_spin.setToolTip("Шаг дискретизации активной линии по оси X (в единицах "
                                  "данных). 0 = все точки. Больше — меньше точек и слабее "
                                  "осцилляции.")
        self.step_spin.valueChanged.connect(self.on_step_changed)
        bar3.addWidget(self.step_spin)
        bar3.addSpacing(20)
        bar3.addWidget(QtWidgets.QLabel("Имя линии:"))
        self.name_edit = QtWidgets.QLineEdit()
        self.name_edit.setToolTip("Имя активной линии (подставляется из легенды, можно "
                                  "исправить). Идёт в название листа Excel.")
        self.name_edit.setPlaceholderText("(из легенды)")
        self.name_edit.textEdited.connect(self.on_name_edited)
        bar3.addWidget(self.name_edit, stretch=1)
        root.addLayout(bar3)

        # --- панель 4: оси (авто-найденные подписи и калибровка) ---
        bar4 = QtWidgets.QHBoxLayout()
        self.btn_autoaxes = QtWidgets.QPushButton("Авто-оси")
        self.btn_autoaxes.setToolTip("Заново автоматически найти оси, деления, подписи "
                                     "и откалибровать по картинке")
        self.btn_autoaxes.clicked.connect(self.on_auto_axes)
        bar4.addWidget(self.btn_autoaxes)
        bar4.addWidget(QtWidgets.QLabel("Ось X:"))
        self.xaxis_edit = QtWidgets.QLineEdit()
        self.xaxis_edit.setToolTip("Подпись оси X (распознана с картинки, можно "
                                   "исправить). Идёт в название столбца Excel.")
        self.xaxis_edit.setPlaceholderText("(с картинки)")
        self.xaxis_edit.textEdited.connect(lambda *_: self._redraw_all())
        bar4.addWidget(self.xaxis_edit, stretch=1)
        bar4.addWidget(QtWidgets.QLabel("Ось Y:"))
        self.yaxis_edit = QtWidgets.QLineEdit()
        self.yaxis_edit.setToolTip("Подпись оси Y (распознана с картинки, можно "
                                   "исправить). Идёт в названия столбцов Excel.")
        self.yaxis_edit.setPlaceholderText("(с картинки)")
        self.yaxis_edit.textEdited.connect(lambda *_: self._redraw_all())
        bar4.addWidget(self.yaxis_edit, stretch=1)
        self.chk_grid = QtWidgets.QCheckBox("Сетка-проверка")
        self.chk_grid.setToolTip("Зелёная сетка matplotlib на найденных делениях — "
                                 "должна лечь на сетку картинки, если калибровка верна")
        self.chk_grid.setChecked(True)
        self.chk_grid.stateChanged.connect(lambda *_: self._redraw_all())
        bar4.addWidget(self.chk_grid)
        root.addLayout(bar4)

        # --- основная зона: слева холст, справа панель линий ---
        content = QtWidgets.QHBoxLayout()
        left = QtWidgets.QVBoxLayout()
        self.fig = Figure(figsize=(11, 7))
        self.ax = self.fig.add_subplot(111)
        self.ax.set_axis_off()
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.toolbar = NavigationToolbar(self.canvas, self)
        left.addWidget(self.toolbar)
        left.addWidget(self.canvas, stretch=1)
        content.addLayout(left, stretch=1)
        content.addWidget(self._build_side_panel())
        root.addLayout(content, stretch=1)

        self.canvas.mpl_connect("button_press_event", self.on_click)
        self.canvas.mpl_connect("motion_notify_event", self.on_motion)
        self.canvas.mpl_connect("button_release_event", self.on_release)
        # Пробел над холстом → «Оцифровать» (надёжнее, чем keyPressEvent окна)
        self.canvas.mpl_connect("key_press_event", self.on_canvas_key)
        self.rect_selector = RectangleSelector(
            self.ax, self.on_rect_select, useblit=True, button=[1],
            minspanx=5, minspany=5, spancoords="pixels", interactive=False)
        self.rect_selector.set_active(False)

        # Ctrl+Z — отмена; кнопки/чекбоксы без фокуса, чтобы Пробел доходил до окна
        QtGui.QShortcut(QtGui.QKeySequence.Undo, self, activated=self.on_undo)
        for cls in (QtWidgets.QPushButton, QtWidgets.QCheckBox):
            for b in self.findChildren(cls):
                b.setFocusPolicy(QtCore.Qt.NoFocus)

        self.status = self.statusBar()
        self.path_label = QtWidgets.QLabel("Файл не выбран")
        self.status.addPermanentWidget(self.path_label)
        self.status.showMessage("Откройте картинку, затем «Добавить линию» справа.")

    def _build_side_panel(self):
        panel = QtWidgets.QWidget()
        panel.setFixedWidth(300)
        lay = QtWidgets.QVBoxLayout(panel)

        self.mode_indicator = QtWidgets.QLabel()
        self.mode_indicator.setWordWrap(True)
        self.mode_indicator.setAlignment(QtCore.Qt.AlignCenter)
        self.mode_indicator.setToolTip("Текущий активный режим работы мыши")
        lay.addWidget(self.mode_indicator)

        lay.addWidget(QtWidgets.QLabel("Линии (активная — выделенная; галочка — показ):"))
        self.line_list = QtWidgets.QListWidget()
        self.line_list.setToolTip("Список линий. Выделите линию — все операции пойдут "
                                  "с ней. Снимите галочку — линия скрыта на графике.")
        self.line_list.currentRowChanged.connect(self.on_line_changed)
        self.line_list.itemChanged.connect(self.on_line_item_changed)
        lay.addWidget(self.line_list, stretch=1)

        row = QtWidgets.QHBoxLayout()
        self.btn_add_line = QtWidgets.QPushButton("Добавить линию")
        self.btn_add_line.setToolTip("Создать новую линию и сделать её активной")
        self.btn_add_line.clicked.connect(self.on_add_line)
        row.addWidget(self.btn_add_line)
        self.btn_del_line = QtWidgets.QPushButton("Удалить линию")
        self.btn_del_line.setToolTip("Удалить выделенную линию вместе с её точками")
        self.btn_del_line.clicked.connect(self.on_del_line)
        row.addWidget(self.btn_del_line)
        lay.addLayout(row)

        line = QtWidgets.QFrame()
        line.setFrameShape(QtWidgets.QFrame.HLine)
        lay.addWidget(line)

        self.btn_digit = QtWidgets.QPushButton("Оцифровать  (Пробел)")
        self.btn_digit.setToolTip("Проследить активную линию от точки клика и построить "
                                  "огибающие + среднюю линию")
        self.btn_digit.clicked.connect(self.on_digitize)
        lay.addWidget(self.btn_digit)
        self.btn_add = QtWidgets.QPushButton("Добавить точки")
        self.btn_add.setCheckable(True)
        self.btn_add.setToolTip("Режим: кликами добавлять/заменять точки активной линии "
                                "в заданном радиусе")
        self.btn_add.clicked.connect(self.on_toggle_add)
        lay.addWidget(self.btn_add)
        self.btn_erase = QtWidgets.QPushButton("Ластик")
        self.btn_erase.setCheckable(True)
        self.btn_erase.setToolTip("Режим: кликом или протяжкой стирать точки активной "
                                  "линии в заданном радиусе")
        self.btn_erase.clicked.connect(self.on_toggle_erase)
        lay.addWidget(self.btn_erase)
        self.btn_undo = QtWidgets.QPushButton("Отменить  (Ctrl+Z)")
        self.btn_undo.setToolTip("Откатить последнюю операцию добавления/стирания "
                                 "у активной линии")
        self.btn_undo.clicked.connect(self.on_undo)
        lay.addWidget(self.btn_undo)

        lay.addSpacing(8)
        self.btn_export = QtWidgets.QPushButton("Экспорт в Excel…")
        self.btn_export.setToolTip("Сохранить все линии в .xlsx: каждая линия — на "
                                   "отдельном листе с её именем")
        self.btn_export.clicked.connect(self.on_export)
        lay.addWidget(self.btn_export)
        return panel

    # --------------------------------------------------------------- helpers -
    @property
    def threshold(self):
        return self.thr_slider.value() / 100.0

    @property
    def radius_px(self):
        return self.radius_spin.value()

    @staticmethod
    def smooth(y, win):
        y = np.asarray(y, float)
        if win <= 1 or y.size < 3:
            return y
        win = int(win) | 1
        pad = win // 2
        yp = np.pad(y, pad, mode="edge")
        return np.convolve(yp, np.ones(win) / win, "valid")

    @staticmethod
    def resample(result, step):
        """Прорядить кривую по оси X с шагом step (в единицах данных): в каждом
        интервале — средний X и средняя midline, а полоса = разброс (макс/мин).
        step<=0 → возвращает исходные массивы без изменений."""
        x = result["x"]
        if step <= 0 or x.size < 2:
            return result
        x0, x1 = float(x.min()), float(x.max())
        if x1 - x0 <= step:
            return result
        bins = np.floor((x - x0) / step).astype(int)
        ox, omed, otop, obot = [], [], [], []
        for b in range(int(bins.max()) + 1):
            m = bins == b
            if not m.any():
                continue
            ox.append(float(x[m].mean()))
            omed.append(float(result["y_med"][m].mean()))
            otop.append(float(result["y_top"][m].max()))
            obot.append(float(result["y_bot"][m].min()))
        return {"x": np.array(ox), "y_med": np.array(omed),
                "y_top": np.array(otop), "y_bot": np.array(obot)}

    def _line_series(self, ln):
        """Итоговые массивы линии для отображения/экспорта: прорежены по шагу X и
        со сглаженной midline (каждое — своё у линии)."""
        res = self.resample(ln.result, ln.step)
        return res["x"], self.smooth(res["y_med"], ln.smooth), res["y_top"], res["y_bot"]

    def current_line(self):
        if 0 <= self.current_index < len(self.lines):
            return self.lines[self.current_index]
        return None

    def _set_mode(self, mode):
        self.mode = mode
        txt, bg = MODE_STYLE.get(mode, MODE_STYLE["pick"])
        self.mode_indicator.setText(txt)
        self.mode_indicator.setStyleSheet(
            f"background:{bg}; color:white; padding:8px; font-weight:bold; "
            f"border-radius:5px;")
        self.rect_selector.set_active(mode in ("exclude", "legendbox"))
        if mode not in ("add", "erase"):
            self._clear_cursor()
        self.btn_add.setChecked(mode == "add")
        self.btn_erase.setChecked(mode == "erase")
        self.btn_exclude.setChecked(mode == "exclude")
        self.btn_legendbox.setChecked(mode == "legendbox")

    # ---- отрисовка ----------------------------------------------------------
    def _draw_rect_px(self, rect, color):
        ex0, ex1, ey0, ey1 = rect
        dx0, dx1 = self.dig.px_to_x(ex0), self.dig.px_to_x(ex1)
        dy0, dy1 = self.dig.px_to_y(ey0), self.dig.px_to_y(ey1)
        self.ax.add_patch(mpatches.Rectangle(
            (min(dx0, dx1), min(dy0, dy1)), abs(dx1 - dx0), abs(dy1 - dy0),
            facecolor=color, alpha=0.18, edgecolor=color, lw=1.2, zorder=3))

    def _redraw_base(self):
        self.ax.clear()
        self._overlay_artists = []
        self._mask_artist = None
        self._cursor = None
        if self.dig.rgb is None:
            self.ax.set_axis_off()
            self.canvas.draw_idle()
            return
        self.ax.set_axis_on()
        ext = self.dig.extent()              # данные для ВСЕЙ картинки
        self.ax.imshow(self.dig.rgb, extent=ext, origin="upper",
                       aspect="auto", zorder=0, interpolation="bilinear")
        # по умолчанию показываем картинку ЦЕЛИКОМ
        self.ax.set_xlim(ext[0], ext[1])
        self.ax.set_ylim(ext[2], ext[3])
        self.ax.set_xlabel(self.xaxis_edit.text().strip() or "X")
        self.ax.set_ylabel(self.yaxis_edit.text().strip() or "Y")
        # деления matplotlib — на значениях, считанных с картинки (для сверки)
        if self.dig.x_ticks:
            self.ax.set_xticks(self.dig.x_ticks)
        if self.dig.y_ticks:
            self.ax.set_yticks(self.dig.y_ticks)
        # рамка области осей (синяя) + проверочная сетка (зелёная) на делениях
        l, r, t, b = self.dig.plot_box
        dxl, dxr = self.dig.px_to_x(l), self.dig.px_to_x(r)
        dyt, dyb = self.dig.px_to_y(t), self.dig.px_to_y(b)
        x0d, x1d = min(dxl, dxr), max(dxl, dxr)
        y0d, y1d = min(dyt, dyb), max(dyt, dyb)
        self.ax.add_patch(mpatches.Rectangle(
            (x0d, y0d), x1d - x0d, y1d - y0d, fill=False, edgecolor="#0066ff",
            lw=1.6, zorder=3))
        if self.chk_grid.isChecked():
            for xv in self.dig.x_ticks:
                self.ax.plot([xv, xv], [y0d, y1d], color="lime", lw=0.8, ls="--",
                             alpha=0.6, zorder=3)
            for yv in self.dig.y_ticks:
                self.ax.plot([x0d, x1d], [yv, yv], color="lime", lw=0.8, ls="--",
                             alpha=0.6, zorder=3)
        status = ("оси найдены авто" if self.dig.auto_calibrated
                  else "авто-оси не найдены — калибруйте вручную")
        self.ax.set_title(f"Картинка целиком · {status} · синяя рамка — область осей")
        if self.dig.use_auto_legend and self.dig.auto_legend_rect is not None:
            self._draw_rect_px(self.dig.auto_legend_rect, "orange")
        for rect in self.dig.exclude_rects:
            self._draw_rect_px(rect, "magenta")
        self.canvas.draw_idle()

    def _draw_overlays(self):
        for a in self._overlay_artists:
            try:
                a.remove()
            except ValueError:
                pass
        self._overlay_artists = []
        if self.dig.rgb is None:
            self.canvas.draw_idle()
            return
        any_label = False
        for i, ln in enumerate(self.lines):
            if ln.result is None or not ln.visible:      # скрытые не рисуем
                continue
            cur = (i == self.current_index)
            x, ymed, ytop, ybot = self._line_series(ln)
            band = self.ax.fill_between(x, ybot, ytop, color=ln.color,
                                        alpha=0.30 if cur else 0.10, zorder=4)
            (line,) = self.ax.plot(x, ymed, color=ln.color,
                                   lw=2.0 if cur else 1.0, zorder=6 if cur else 5,
                                   label=ln.name or f"Линия {i + 1}")
            self._overlay_artists += [band, line]
            any_label = True
        if any_label:
            leg = self.ax.legend(loc="best", fontsize=8)
            if leg is not None:
                self._overlay_artists.append(leg)
        self.canvas.draw_idle()

    def _redraw_all(self):
        self._redraw_base()
        self._draw_overlays()
        self.refresh_preview()

    def _sync_line_widgets(self):
        ln = self.current_line()
        if ln is None:
            self.name_edit.clear()
            self.swatch.setStyleSheet("background:#cccccc; border:1px solid #555;")
            return
        self.name_edit.setText(ln.name)
        # слайдер сглаживания и шаг по X показывают значения активной линии
        self.smooth_slider.blockSignals(True)
        self.smooth_slider.setValue(ln.smooth)
        self.smooth_slider.blockSignals(False)
        self.smooth_label.setText("выкл" if ln.smooth <= 1 else f"окно {int(ln.smooth) | 1}")
        self.step_spin.blockSignals(True)
        self.step_spin.setValue(ln.step)
        self.step_spin.blockSignals(False)
        if ln.target is not None:
            r, g, b = (int(c * 255) for c in ln.target)
            self.swatch.setStyleSheet(f"background:rgb({r},{g},{b}); border:1px solid #555;")
        else:
            self.swatch.setStyleSheet("background:#cccccc; border:1px solid #555;")

    # ----------------------------------------------------------- handlers ----
    def on_canvas_key(self, event):
        """Клавиши над холстом matplotlib. Пробел → «Оцифровать»."""
        if event.key in (" ", "space"):
            self.on_digitize()

    def keyPressEvent(self, event):
        if event.key() == QtCore.Qt.Key_Space:
            fw = QtWidgets.QApplication.focusWidget()
            if not isinstance(fw, (QtWidgets.QLineEdit, QtWidgets.QAbstractSpinBox)):
                self.on_digitize()
                event.accept()
                return
        super().keyPressEvent(event)

    def on_open(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Выберите картинку с графиком", "",
            "Изображения (*.png *.jpg *.jpeg *.bmp *.tif *.tiff)")
        if not path:
            return
        try:
            self.dig.load_image(path)
        except Exception as e:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Ошибка", f"Не удалось открыть файл:\n{e}")
            return
        self.image_path = path
        self.lines = []
        self.current_index = -1
        self.line_list.clear()
        self._brushing = False
        self.name_edit.clear()
        self.swatch.setStyleSheet("background:#cccccc; border:1px solid #555;")
        self.path_label.setText(path)
        self.xaxis_edit.setText(self.dig.x_label)
        self.yaxis_edit.setText(self.dig.y_label)
        self._redraw_base()
        self._set_mode("pick")
        n = len(self.dig.legend_entries)
        leg = f"легенда: {n} зап." if n else "легенда не найдена"
        if self.dig.auto_calibrated:
            cal = (f"оси авто: X[{self.dig.calib['val_xl']:.3g}…{self.dig.calib['val_xr']:.3g}] "
                   f"Y[{self.dig.calib['val_yb']:.3g}…{self.dig.calib['val_yt']:.3g}]")
        else:
            cal = "оси не найдены — нажмите «Калибровать оси»"
        self.status.showMessage(f"Картинка загружена. {cal}; {leg}.")

    def on_thr_changed(self):
        self.thr_label.setText(f"{self.threshold:.2f}")
        if self.chk_preview.isChecked():
            self.refresh_preview()

    def on_smooth_changed(self):
        w = self.smooth_slider.value()
        self.smooth_label.setText("выкл" if w <= 1 else f"окно {int(w) | 1}")
        ln = self.current_line()
        if ln is not None:
            ln.smooth = w               # сглаживание сохраняется в самой линии
        self._draw_overlays()

    def on_toggle_legend(self, state):
        self.dig.use_auto_legend = bool(state)
        if self.dig.rgb is not None:
            self._redraw_all()

    # ---- управление линиями ----
    def on_add_line(self):
        if self.dig.rgb is None:
            QtWidgets.QMessageBox.information(self, "Нет картинки", "Сначала откройте картинку.")
            return
        idx = len(self.lines)
        color = Line.PALETTE[idx % len(Line.PALETTE)]
        ln = Line(f"Линия {idx + 1}", color)
        self.lines.append(ln)
        item = QtWidgets.QListWidgetItem(ln.name)
        item.setForeground(QtGui.QColor(color))
        item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
        item.setCheckState(QtCore.Qt.Checked)       # видима по умолчанию
        self.line_list.addItem(item)
        self.line_list.setCurrentRow(len(self.lines) - 1)
        self._set_mode("pick")
        self.canvas.setFocus()
        self.status.showMessage("Создана новая линия — кликните по ней на картинке.")

    def on_del_line(self):
        i = self.current_index
        if i < 0:
            return
        self.lines.pop(i)
        self.line_list.blockSignals(True)
        self.line_list.takeItem(i)
        self.line_list.blockSignals(False)
        self.current_index = min(i, len(self.lines) - 1)
        if self.current_index >= 0:
            self.line_list.setCurrentRow(self.current_index)
        self._sync_line_widgets()
        self._set_mode("pick")
        self._redraw_all()
        self.status.showMessage("Линия удалена.")

    def on_line_changed(self, row):
        self.current_index = row
        self._sync_line_widgets()
        self._draw_overlays()
        self.refresh_preview()

    def on_name_edited(self, txt):
        ln = self.current_line()
        if ln is None:
            return
        ln.name = txt
        it = self.line_list.item(self.current_index)
        if it is not None:
            self.line_list.blockSignals(True)
            it.setText(txt)
            self.line_list.blockSignals(False)
        self._draw_overlays()

    def on_line_item_changed(self, item):
        row = self.line_list.row(item)
        if 0 <= row < len(self.lines):
            self.lines[row].visible = (item.checkState() == QtCore.Qt.Checked)
            self._draw_overlays()

    def on_step_changed(self, value):
        ln = self.current_line()
        if ln is not None:
            ln.step = float(value)        # шаг по X сохраняется в самой линии
        self._draw_overlays()

    def on_auto_axes(self):
        if self.dig.rgb is None:
            return
        ok = self.dig.auto_calibrate()
        if ok:
            self.dig._analyze()           # пересчёт сетки/осей и легенды под новые оси
            self.xaxis_edit.setText(self.dig.x_label)
            self.yaxis_edit.setText(self.dig.y_label)
            for ln in self.lines:         # пересчёт данных линий под новую калибровку
                ln.result = self.dig.arrays_from_accepted(ln.accepted)
            self._redraw_all()
            self.status.showMessage(
                f"Оси найдены: X[{self.dig.calib['val_xl']:.3g}…{self.dig.calib['val_xr']:.3g}] "
                f"Y[{self.dig.calib['val_yb']:.3g}…{self.dig.calib['val_yt']:.3g}].")
        else:
            self.status.showMessage("Авто-оси не найдены — откалибруйте вручную.")

    # ---- режимы ----
    def on_calibrate(self):
        if self.dig.rgb is None:
            return
        self.calib_clicks = []
        self._set_mode("calib")
        self.status.showMessage(
            "Калибровка 1/4: кликните точку на оси X с известным значением (левее).")

    def on_toggle_exclude(self, checked):
        if self.dig.rgb is None:
            self.btn_exclude.setChecked(False)
            return
        self._set_mode("exclude" if checked else "pick")
        self.status.showMessage(
            "Обведите область, которую нужно игнорировать." if checked
            else "Режим выбора линии.")

    def on_toggle_legendbox(self, checked):
        if self.dig.rgb is None:
            self.btn_legendbox.setChecked(False)
            return
        self._set_mode("legendbox" if checked else "pick")
        self.status.showMessage(
            "Обведите легенду прямоугольником — рамка заменится, имена распознаются "
            "заново." if checked else "Режим выбора линии.")

    def on_toggle_add(self, checked):
        if self.current_line() is None or self.current_line().result is None:
            self.btn_add.setChecked(False)
            QtWidgets.QMessageBox.information(
                self, "Сначала оцифруйте", "Добавление точек работает после «Оцифровать» "
                "для активной линии.")
            return
        self._set_mode("add" if checked else "pick")
        self.status.showMessage(
            f"Кликайте у пропусков — точки в радиусе {self.radius_px}px добавятся/"
            f"заменятся." if checked else "Режим выбора линии.")

    def on_toggle_erase(self, checked):
        if self.current_line() is None or self.current_line().result is None:
            self.btn_erase.setChecked(False)
            QtWidgets.QMessageBox.information(
                self, "Сначала оцифруйте", "Ластик работает после «Оцифровать» для "
                "активной линии.")
            return
        self._set_mode("erase" if checked else "pick")
        self.status.showMessage(
            f"Ластик: кликайте/ведите по лишним точкам (радиус {self.radius_px}px)."
            if checked else "Режим выбора линии.")

    def on_clear_exclude(self):
        self.dig.exclude_rects = []
        if self.dig.rgb is not None:
            self._redraw_all()
        self.status.showMessage("Ручные исключения сброшены.")

    def on_rect_select(self, eclick, erelease):
        if self.dig.rgb is None:
            return
        xs = sorted((self.dig.x_to_px(eclick.xdata), self.dig.x_to_px(erelease.xdata)))
        ys = sorted((self.dig.y_to_px(eclick.ydata), self.dig.y_to_px(erelease.ydata)))
        rect = (int(xs[0]), int(xs[1]), int(ys[0]), int(ys[1]))
        if self.mode == "legendbox":
            self.dig.set_legend_box(rect)
            self.chk_legend.setChecked(True)        # показываем/исключаем новую рамку
            self._set_mode("pick")
            self._redraw_all()
            names = "; ".join(e["name"] for e in self.dig.legend_entries if e["name"])
            self.status.showMessage(
                f"Рамка легенды обновлена: {len(self.dig.legend_entries)} записей. "
                f"{names}")
            return
        self.dig.exclude_rects.append(rect)
        self._redraw_all()
        self.status.showMessage(
            f"Добавлено исключение (ручных: {len(self.dig.exclude_rects)}).")

    def _snap_target(self, px, py):
        rgb = self.dig.rgb
        h, w, _ = rgb.shape
        x0, x1 = max(0, px - 2), min(w, px + 3)
        y0, y1 = max(0, py - 2), min(h, py + 3)
        patch = rgb[y0:y1, x0:x1]
        hsv = rgb_to_hsv(patch)
        s = hsv[..., 1]
        if s.max() > 0.2:
            j, i = np.unravel_index(np.argmax(s), s.shape)
        else:
            j, i = np.unravel_index(np.argmin(hsv[..., 2]), s.shape)
        return (x0 + i, y0 + j)

    def on_click(self, event):
        if self.dig.rgb is None or event.inaxes != self.ax:
            return
        if event.xdata is None or event.ydata is None:
            return
        if self.toolbar.mode or self.mode == "exclude":
            return
        px = int(round(self.dig.x_to_px(event.xdata)))
        py = int(round(self.dig.y_to_px(event.ydata)))
        h, w, _ = self.dig.rgb.shape
        if not (0 <= px < w and 0 <= py < h):
            return
        if self.mode == "calib":
            self._handle_calib_click(px, py)
            return
        if self.mode == "add":
            self._handle_add_click(px, py)
            return
        if self.mode == "erase":
            ln = self.current_line()
            if ln is not None:
                ln.push_undo()
            self._brushing = True
            n = self._erase_at(px, py)
            self.status.showMessage(f"Стёрто {n} точек.")
            return

        # режим выбора линии
        ln = self.current_line()
        if ln is None:
            QtWidgets.QMessageBox.information(
                self, "Нет активной линии", "Нажмите «Добавить линию» справа, затем "
                "кликните по линии.")
            return
        sx, sy = self._snap_target(px, py)
        ln.target = self.dig.rgb[sy, sx].copy()
        ln.seed = (sx, sy)
        r, g, b = (int(c * 255) for c in ln.target)
        self.swatch.setStyleSheet(f"background:rgb({r},{g},{b}); border:1px solid #555;")
        name = self.dig.name_for_color(ln.target)
        if name:
            ln.name = name
            self.name_edit.setText(name)
            it = self.line_list.item(self.current_index)
            if it is not None:
                it.setText(name)
        nm = f"  Линия: «{name}»" if name else ""
        self.status.showMessage(
            f"Цвет RGB=({r},{g},{b}).{nm} Нажмите «Оцифровать» (Пробел).")
        self.refresh_preview()

    def _handle_add_click(self, px, py):
        ln = self.current_line()
        if ln is None or ln.result is None:
            return
        sx, sy = self._snap_target(px, py)
        new = self.dig.track(self.dig.rgb[sy, sx].copy(), self.threshold, (sx, sy))
        r2 = self.radius_px ** 2
        kept = {x: v for x, v in new.items()
                if (x - px) ** 2 + (v[2] - py) ** 2 <= r2}
        if not kept:
            self.status.showMessage(
                "В радиусе линия не найдена — кликните ближе или увеличьте радиус.")
            return
        ln.push_undo()
        ln.accepted.update(kept)
        ln.result = self.dig.arrays_from_accepted(ln.accepted)
        self._draw_overlays()
        self.status.showMessage(
            f"Добавлено/заменено {len(kept)} точек (радиус {self.radius_px}px).")

    def _erase_at(self, px, py):
        ln = self.current_line()
        if ln is None:
            return 0
        r2 = self.radius_px ** 2
        rem = [x for x, v in ln.accepted.items()
               if (x - px) ** 2 + (v[2] - py) ** 2 <= r2]
        for x in rem:
            del ln.accepted[x]
        if rem:
            ln.result = self.dig.arrays_from_accepted(ln.accepted)
            self._draw_overlays()
        return len(rem)

    def on_motion(self, event):
        if (self.dig.rgb is None or self.mode not in ("add", "erase")
                or event.inaxes != self.ax or event.xdata is None):
            return
        self._update_cursor(event.xdata, event.ydata)
        if self.mode == "erase" and self._brushing:
            px = int(round(self.dig.x_to_px(event.xdata)))
            py = int(round(self.dig.y_to_px(event.ydata)))
            self._erase_at(px, py)

    def on_release(self, event):
        self._brushing = False

    def on_undo(self):
        ln = self.current_line()
        if ln is None:
            return
        if ln.undo():
            ln.result = self.dig.arrays_from_accepted(ln.accepted)
            self._draw_overlays()
            self.status.showMessage("Операция отменена.")
        else:
            self.status.showMessage("Отменять нечего (история пуста после оцифровки).")

    def _update_cursor(self, xd, yd):
        r = self.radius_px
        rx = abs(self.dig.px_to_x(r) - self.dig.px_to_x(0))
        ry = abs(self.dig.px_to_y(r) - self.dig.px_to_y(0))
        color = "cyan" if self.mode == "erase" else "lime"
        if self._cursor is None:
            self._cursor = mpatches.Ellipse((xd, yd), 2 * rx, 2 * ry, fill=False,
                                            edgecolor=color, lw=1.3, zorder=8)
            self.ax.add_patch(self._cursor)
        else:
            self._cursor.set_center((xd, yd))
            self._cursor.width = 2 * rx
            self._cursor.height = 2 * ry
            self._cursor.set_edgecolor(color)
        self.canvas.draw_idle()

    def _clear_cursor(self):
        if self._cursor is not None:
            try:
                self._cursor.remove()
            except ValueError:
                pass
            self._cursor = None
            self.canvas.draw_idle()

    def _handle_calib_click(self, x, y):
        prompts = [
            ("X (левая точка)", "Значение по оси X для этой точки:", 20.0),
            ("X (правая точка)", "Значение по оси X для этой точки:", 70.0),
            ("Y (верхняя точка)", "Значение по оси Y для этой точки:", 0.50),
            ("Y (нижняя точка)", "Значение по оси Y для этой точки:", 0.20),
        ]
        title, prompt, default = prompts[len(self.calib_clicks)]
        val, ok = QtWidgets.QInputDialog.getDouble(self, title, prompt, default,
                                                   -1e9, 1e9, 6)
        if not ok:
            self._set_mode("pick")
            self.status.showMessage("Калибровка отменена.")
            return
        self.calib_clicks.append((x, y, val))
        if len(self.calib_clicks) < 4:
            nxt = ["", "Калибровка 2/4: правая точка оси X.",
                   "Калибровка 3/4: верхняя точка оси Y.",
                   "Калибровка 4/4: нижняя точка оси Y."][len(self.calib_clicks)]
            self.status.showMessage(nxt)
            return
        (xl, _, vxl), (xr, _, vxr), (_, yt, vyt), (_, yb, vyb) = self.calib_clicks
        self.dig.calib = {"px_xl": float(xl), "val_xl": vxl, "px_xr": float(xr),
                          "val_xr": vxr, "px_yt": float(yt), "val_yt": vyt,
                          "px_yb": float(yb), "val_yb": vyb}
        self.dig.recalibrated()
        self.dig.auto_calibrated = False            # калибровка теперь ручная
        self.dig.x_ticks = sorted({vxl, vxr})       # проверочная сетка по 2 точкам
        self.dig.y_ticks = sorted({vyt, vyb})
        for ln in self.lines:                       # пересчёт данных по новой калибровке
            ln.result = self.dig.arrays_from_accepted(ln.accepted)
        self._set_mode("pick")
        self._redraw_all()
        self.status.showMessage("Калибровка завершена вручную. Оси обновлены.")

    def refresh_preview(self):
        if self._mask_artist is not None:
            try:
                self._mask_artist.remove()
            except ValueError:
                pass
            self._mask_artist = None
        ln = self.current_line()
        if (self.chk_preview.isChecked() and ln is not None and ln.target is not None
                and self.dig.rgb is not None):
            mask = self.dig.color_mask(ln.target, self.threshold)
            h, w = mask.shape
            overlay = np.zeros((h, w, 4), dtype=np.float32)
            overlay[mask] = (1.0, 0.0, 0.0, 0.85)
            self._mask_artist = self.ax.imshow(
                overlay, extent=self.dig.extent(), origin="upper", aspect="auto",
                zorder=2)
        self.canvas.draw_idle()

    def on_digitize(self):
        if self.dig.rgb is None:
            return
        ln = self.current_line()
        if ln is None:
            QtWidgets.QMessageBox.information(
                self, "Нет активной линии", "Нажмите «Добавить линию» и кликните по ней.")
            return
        if ln.target is None or ln.seed is None:
            QtWidgets.QMessageBox.information(
                self, "Линия не выбрана", "Кликните по линии на картинке, затем «Оцифровать».")
            return
        acc = self.dig.track(ln.target, self.threshold, ln.seed)
        if not acc:
            QtWidgets.QMessageBox.warning(
                self, "Пусто", "Линию не удалось проследить.\nКликните точнее или "
                "измените порог.")
            return
        ln.accepted = acc
        ln.undo_stack = []           # базовый снимок — отмена идёт от него
        ln.result = self.dig.arrays_from_accepted(ln.accepted)
        self._set_mode("pick")
        self._draw_overlays()
        r = ln.result
        self.status.showMessage(
            f"«{ln.name}»: оцифровано {len(r['px'])} столбцов. "
            f"X {r['x'].min():.3f}…{r['x'].max():.3f}. Можно добавить/стереть точки "
            f"или экспортировать.")

    def on_export(self):
        ready = [ln for ln in self.lines if ln.result is not None]
        if not ready:
            QtWidgets.QMessageBox.information(self, "Нет данных", "Сначала оцифруйте линии.")
            return
        stem = Path(self.image_path).stem if self.image_path else "digitized"
        default = str(Path(self.image_path).parent / f"{stem}_digitized.xlsx") \
            if self.image_path else f"{stem}_digitized.xlsx"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Сохранить в Excel", default, "Excel (*.xlsx)")
        if not path:
            return
        if not path.lower().endswith(".xlsx"):
            path += ".xlsx"
        xlab = self.xaxis_edit.text().strip() or "t (s)"
        ylab = self.yaxis_edit.text().strip() or "value"
        used = set()
        try:
            with pd.ExcelWriter(path, engine="openpyxl") as xl:
                for i, ln in enumerate(self.lines):
                    if ln.result is None:
                        continue
                    x, ymed, ytop, ybot = self._line_series(ln)
                    df = pd.DataFrame({
                        xlab: x, f"{ylab} (median)": ymed,
                        f"{ylab} (band top)": ytop, f"{ylab} (band bot)": ybot})
                    df.to_excel(xl, index=False,
                                sheet_name=self._sheet_name(ln.name, i, used))
        except Exception as e:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Ошибка", f"Не удалось сохранить:\n{e}")
            return
        self.status.showMessage(f"Сохранено: {path} (листов: {len(ready)}).")
        QtWidgets.QMessageBox.information(
            self, "Готово", f"Файл сохранён:\n{path}\nЛиний (листов): {len(ready)}")

    @staticmethod
    def _sheet_name(name, idx, used):
        base = re.sub(r"[\[\]:*?/\\]", "_", name).strip() or f"Линия {idx + 1}"
        base = base[:31]
        nm, k = base, 1
        while nm in used:
            suffix = f"_{k}"
            nm = base[:31 - len(suffix)] + suffix
            k += 1
        used.add(nm)
        return nm


def main():
    app = QtWidgets.QApplication(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
