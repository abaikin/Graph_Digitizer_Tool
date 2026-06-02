"""
Подкладывает изображение графика под matplotlib-оси (синхронизуя пиксельные
координаты с осями данных) и рисует поверх кривые из Excel-файла.

Excel может быть многолистовым (как Fig4a.xlsx — по листу на линию из
оцифровщика). Лист для отрисовки можно выбрать:

    python overlay_plot.py                      # спросит лист интерактивно
    python overlay_plot.py Fig4a.xlsx           # интерактивный выбор из этого файла
    python overlay_plot.py Fig4a.xlsx "TFM"     # конкретный лист (по имени)
    python overlay_plot.py Fig4a.xlsx 3         # лист по номеру (с 0)
    python overlay_plot.py Fig4a.xlsx all       # наложить все листы

Пути, калибровку и лист по умолчанию можно задать в блоке CONFIG ниже.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import pandas as pd

# ============================================================================
# CONFIG — поменяйте пути и при необходимости калибровку
# ============================================================================
IMAGE_PATH = "./test/Fig4b_2_raw.png"          # исходная картинка
DATA_PATH  = "./result/Fig4b_2_raw_digitized.xlsx"         # Excel (.xlsx) или .csv
SHEET = None                      # None → спросить; имя/номер листа; "all" → все листы
OUTPUT_PATH = "overlay.png"       # куда сохранить (None = не сохранять)
BAND = True                       # рисовать полосу огибающих, если есть колонки

# Калибровка: какие пиксели картинки соответствуют каким значениям данных.
# Эти числа получены из исходной картинки (1788×1160) по линиям сетки.
# Для другой картинки определите эти 4 числа по ней (по тиковым отметкам).
PX_X_LEFT,  DATA_X_LEFT  = 219,  20.0    # пиксель x=219  ↔ t = 20 с
PX_X_RIGHT, DATA_X_RIGHT = 1730, 70.0    # пиксель x=1730 ↔ t = 70 с
PX_Y_TOP,   DATA_Y_TOP   = 58,   0.50    # пиксель y=58   ↔ α = 0.50
PX_Y_BOT,   DATA_Y_BOT   = 993,  0.20    # пиксель y=993  ↔ α = 0.20

# Пределы осей графика (в координатах данных). None = по картинке.
XLIM = (20, 70)
YLIM = (0.20, 0.50)

# Колонки в файле данных (формат выгрузки оцифровщика)
X_COL = "t (s)"
Y_COL = "alpha (median)"          # центральная (медианная) траектория
TOP_COL = "alpha (band top)"      # верхняя огибающая
BOT_COL = "alpha (band bot)"      # нижняя огибающая
# ============================================================================

PALETTE = ["red", "blue", "green", "darkorange", "purple",
           "teal", "magenta", "brown", "navy", "olive"]


def image_extent(img_shape, px_xl, dx_l, px_xr, dx_r, px_yt, dy_t, px_yb, dy_b):
    """Преобразует калибровочные точки (пиксель ↔ данные) в extent для imshow."""
    H, W = img_shape[:2]
    sx = (dx_r - dx_l) / (px_xr - px_xl)
    sy = (dy_b - dy_t) / (px_yb - px_yt)
    left = dx_l + (0 - px_xl) * sx
    right = dx_l + (W - px_xl) * sx
    top = dy_t + (0 - px_yt) * sy        # верхний край картинки
    bottom = dy_t + (H - px_yt) * sy     # нижний край картинки
    return (left, right, bottom, top)


def excel_sheets(path):
    return pd.ExcelFile(path).sheet_names


def choose_sheets(path, sheet):
    """Вернуть список листов для отрисовки.

    sheet: None → если листов несколько, спросить пользователя; имя/номер листа;
    "all"/"*"/"все" → все листы.
    """
    p = Path(path)
    if p.suffix.lower() == ".csv":
        return [None]                     # у CSV листов нет
    names = excel_sheets(path)
    if not names:
        raise SystemExit(f"В файле {path} нет листов.")

    if sheet is None and len(names) > 1:
        print(f"В файле {path} несколько листов:")
        for i, n in enumerate(names):
            print(f"   [{i}] {n}")
        print("   [all] — наложить все листы")
        try:
            sheet = input("Какой лист построить? (номер/имя/all, Enter = все): ").strip()
        except EOFError:
            sheet = "all"
        if sheet == "":
            sheet = "all"

    if sheet is None:                     # единственный лист
        return [names[0]]

    s = str(sheet).strip()
    if s.lower() in ("all", "*", "все"):
        return list(names)
    if s in names:                        # точное имя
        return [s]
    if s.isdigit() and int(s) < len(names):   # номер
        return [names[int(s)]]
    raise SystemExit(f"Лист {sheet!r} не найден. Доступные листы: {names}")


def load_sheet(path, sheet):
    p = Path(path)
    if p.suffix.lower() == ".csv":
        return pd.read_csv(p)
    if p.suffix.lower() in (".xlsx", ".xls"):
        return pd.read_excel(p, sheet_name=sheet)
    raise ValueError(f"Неподдерживаемый формат: {p.suffix}")


def main():
    data_path = sys.argv[1] if len(sys.argv) > 1 else DATA_PATH
    sheet_arg = sys.argv[2] if len(sys.argv) > 2 else SHEET
    sheets = choose_sheets(data_path, sheet_arg)

    img = mpimg.imread(IMAGE_PATH)
    extent = image_extent(
        img.shape,
        PX_X_LEFT, DATA_X_LEFT, PX_X_RIGHT, DATA_X_RIGHT,
        PX_Y_TOP, DATA_Y_TOP, PX_Y_BOT, DATA_Y_BOT,
    )

    fig, ax = plt.subplots(figsize=(14, 9))
    ax.imshow(img, extent=extent, aspect="auto", zorder=0, interpolation="bilinear")

    drawn = 0
    for i, name in enumerate(sheets):
        df = load_sheet(data_path, name)
        if X_COL not in df.columns or Y_COL not in df.columns:
            print(f"Лист {name!r}: нет колонок {X_COL!r}/{Y_COL!r} — пропущен. "
                  f"Есть: {list(df.columns)}")
            continue
        color = PALETTE[i % len(PALETTE)]
        label = name if name is not None else "Оцифровано"
        if BAND and TOP_COL in df.columns and BOT_COL in df.columns:
            ax.fill_between(df[X_COL], df[BOT_COL], df[TOP_COL],
                            color=color, alpha=0.20, zorder=4)
        ax.plot(df[X_COL], df[Y_COL], color=color, linewidth=1.4, alpha=0.95,
                label=label, zorder=5)
        drawn += 1

    if drawn == 0:
        raise SystemExit("Нечего рисовать: подходящих листов не найдено.")

    if XLIM is not None:
        ax.set_xlim(*XLIM)
    if YLIM is not None:
        ax.set_ylim(*YLIM)
    ax.set_xlabel("t (s)")
    ax.set_ylabel("α")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(False)

    plt.tight_layout()
    if OUTPUT_PATH:
        plt.savefig(OUTPUT_PATH, dpi=150, bbox_inches="tight")
        print(f"Сохранено: {OUTPUT_PATH}  (листов наложено: {drawn})")
    plt.show()


if __name__ == "__main__":
    main()
