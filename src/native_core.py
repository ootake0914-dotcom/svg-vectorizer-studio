import ctypes
import glob
import os
import subprocess
import numpy as np

_SRC_DIR = os.path.dirname(os.path.abspath(__file__))
_C_PATH = os.path.join(_SRC_DIR, "native_core.c")
_DLL_PATH = os.path.join(_SRC_DIR, "native_core_v6.dll")
_LIB = None


def build_native_dll() -> bool:
    """
    Visual Studio BuildTools (MSVC cl.exe) を検出して src/native_core.c を
    AVX2 + OpenMP 最適化付きのネイティブC言語DLL (src/native_core.dll) にコンパイルする。
    """
    vcvars_list = glob.glob(
        r"C:\Program Files*\Microsoft Visual Studio\*\*\VC\Auxiliary\Build\vcvars64.bat"
    )
    if not vcvars_list or not os.path.exists(_C_PATH):
        return False

    vcvars = vcvars_list[0]
    obj_path = os.path.join(_SRC_DIR, "native_core.obj")
    exp_path = os.path.join(_SRC_DIR, "native_core.exp")
    lib_path = os.path.join(_SRC_DIR, "native_core.lib")

    cmd_str = (
        f'call "{vcvars}" >nul && '
        f'cl /nologo /O2 /arch:AVX2 /fp:fast /openmp /LD "{_C_PATH}" '
        f'/Fe:"{_DLL_PATH}" /Fo:"{obj_path}"'
    )
    res = subprocess.run(cmd_str, shell=True, capture_output=True, text=True)
    for tmp in (obj_path, exp_path, lib_path):
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass
    return res.returncode == 0 and os.path.exists(_DLL_PATH)


def get_native_lib():
    """
    src/native_core.dll をロードし、ctypes 関数シグネチャを設定して返す。
    未ビルドの場合は自動的に MSVC でビルドを試みる。
    """
    global _LIB
    if _LIB is not None:
        return _LIB

    if not os.path.exists(_DLL_PATH):
        build_native_dll()

    if not os.path.exists(_DLL_PATH):
        return None

    lib = ctypes.CDLL(_DLL_PATH)

    lib.assign_palette_and_bboxes.argtypes = [
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.assign_palette_and_bboxes.restype = None

    lib.despeckle_labels_omp.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
    ]
    lib.despeckle_labels_omp.restype = None

    lib.build_upscaled_dilated_mask.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.build_upscaled_dilated_mask.restype = None

    lib.contour_to_svg_bezier_c.argtypes = [
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_char_p,
    ]
    lib.contour_to_svg_bezier_c.restype = ctypes.c_int

    lib.contour_int32_to_svg_bezier_c.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int,
        ctypes.c_char_p,
    ]
    lib.contour_int32_to_svg_bezier_c.restype = ctypes.c_int

    lib.contour_int32_to_svg_rel_c.argtypes = lib.contour_int32_to_svg_bezier_c.argtypes
    lib.contour_int32_to_svg_rel_c.restype = ctypes.c_int

    lib.merge_small_regions.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int,
        ctypes.c_int,
    ]
    lib.merge_small_regions.restype = ctypes.c_int

    lib.compute_counts_bboxes.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.compute_counts_bboxes.restype = None

    _LIB = lib
    return _LIB


def assign_palette_and_bboxes_fast(img_rgb: np.ndarray, centers: np.ndarray):
    """
    Cコア (OpenMP + AVX2) を用いて全画素の最近傍パレット割り当て・BGR減色画像生成・
    画素数カウント・各クラスタのバウンディングボックス計算を1パスで高速実行する。
    """
    lib = get_native_lib()
    h, w, _ = img_rgb.shape
    k_colors = len(centers)

    img_rgb_c = np.ascontiguousarray(img_rgb, dtype=np.uint8)
    centers_c = np.ascontiguousarray(centers, dtype=np.uint8)
    labels_2d = np.empty((h, w), dtype=np.int32)
    quant_bgr = np.empty((h, w, 3), dtype=np.uint8)
    counts = np.empty(k_colors, dtype=np.int32)
    bboxes = np.empty((k_colors, 4), dtype=np.int32)

    lib.assign_palette_and_bboxes(
        img_rgb_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        h,
        w,
        centers_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        k_colors,
        labels_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        quant_bgr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        bboxes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    return labels_2d, quant_bgr, counts, bboxes


def despeckle_labels_fast(labels_2d: np.ndarray, centers: np.ndarray, iterations: int = 1):
    """
    Cコア (OpenMP) を用いて孤立した1〜2pxの微小ノイズ画素を周囲の多数派ラベルへ高速統合する。
    高コントラストな細線・文字画素は保護する。
    """
    if iterations <= 0:
        return
    lib = get_native_lib()
    if lib is None:
        return
    h, w = labels_2d.shape
    centers_c = np.ascontiguousarray(centers, dtype=np.uint8)
    lib.despeckle_labels_omp(
        labels_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        h,
        w,
        centers_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(iterations),
    )


def build_upscaled_dilated_mask_fast(
    labels_2d: np.ndarray, target_label: int, x0: int, y0: int, roi_w: int, roi_h: int, scale: int
) -> np.ndarray:
    """
    Cコアを用いてクラスタのバウンディングボックスROI領域だけを拡大＋(0,0)アンカー2x2膨張したマスクを生成する。
    """
    lib = get_native_lib()
    h, w = labels_2d.shape
    mask_out = np.empty((roi_h * scale, roi_w * scale), dtype=np.uint8)
    lib.build_upscaled_dilated_mask(
        labels_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        h,
        w,
        int(target_label),
        int(x0),
        int(y0),
        int(roi_w),
        int(roi_h),
        int(scale),
        mask_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )
    return mask_out


# スレッドローカル/再利用バッファでメモリ確保コストをゼロにする
_STR_BUF_SIZE = 256 * 1024
_STR_BUF = ctypes.create_string_buffer(_STR_BUF_SIZE)


def contour_to_svg_bezier_fast(approx_pts: np.ndarray, clockwise: bool = True) -> str:
    """
    Cコアを用いて近似ポリゴン頂点列 (m, 2) から回転方向正規化済みの2次ベジェ曲線SVGパス文字列を高速生成する。
    """
    global _STR_BUF, _STR_BUF_SIZE
    m = len(approx_pts)
    if m < 3:
        return ""
    needed = m * 36 + 64
    if needed > _STR_BUF_SIZE:
        _STR_BUF_SIZE = needed * 2
        _STR_BUF = ctypes.create_string_buffer(_STR_BUF_SIZE)

    lib = get_native_lib()
    pts_c = np.ascontiguousarray(approx_pts, dtype=np.float32)
    n_bytes = lib.contour_to_svg_bezier_c(
        pts_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        m,
        1 if clockwise else 0,
        _STR_BUF,
    )
    if n_bytes <= 0:
        return ""
    return _STR_BUF.value.decode("ascii")


def contour_int32_to_svg_bezier_fast(
    approx_i32: np.ndarray,
    inv_scale: float,
    offset_x: float,
    offset_y: float,
    clockwise: bool = True,
) -> str:
    """
    OpenCVの approxPolyDP が出力する int32 配列 (m, 1, 2) を直接Cコアへ渡し、
    NumPyメモリ確保ゼロで2次ベジェ曲線SVGパス文字列を高速生成する。
    """
    global _STR_BUF, _STR_BUF_SIZE
    m = len(approx_i32)
    if m < 3:
        return ""
    needed = m * 36 + 64
    if needed > _STR_BUF_SIZE:
        _STR_BUF_SIZE = needed * 2
        _STR_BUF = ctypes.create_string_buffer(_STR_BUF_SIZE)

    lib = get_native_lib()
    n_bytes = lib.contour_int32_to_svg_bezier_c(
        approx_i32.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        m,
        float(inv_scale),
        float(offset_x),
        float(offset_y),
        1 if clockwise else 0,
        _STR_BUF,
    )
    if n_bytes <= 0:
        return ""
    return _STR_BUF.value.decode("ascii")



def merge_small_regions_fast(
    labels_2d: np.ndarray, centers: np.ndarray, min_size: int, iterations: int = 2
) -> int:
    """
    Cコアで同一色の4連結成分を走査し、画素数 min_size 未満の微小領域を
    接している隣接色のうち最も色が近いものへ丸ごと統合する（ラベルマップを直接書き換える）。
    戻り値は統合した領域数。
    """
    lib = get_native_lib()
    if lib is None or min_size <= 1:
        return 0
    h, w = labels_2d.shape
    centers_c = np.ascontiguousarray(centers, dtype=np.uint8)
    return int(
        lib.merge_small_regions(
            labels_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            h,
            w,
            int(len(centers_c)),
            centers_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(min_size),
            int(iterations),
        )
    )


def compute_counts_bboxes_fast(labels_2d: np.ndarray, k_colors: int):
    """Cコアでラベルごとの画素数とバウンディングボックス (x0, y0, x1, y1) を再計算する。"""
    lib = get_native_lib()
    h, w = labels_2d.shape
    counts = np.empty(k_colors, dtype=np.int32)
    bboxes = np.empty((k_colors, 4), dtype=np.int32)
    lib.compute_counts_bboxes(
        labels_2d.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        h,
        w,
        int(k_colors),
        counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        bboxes.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    )
    return counts, bboxes


def contour_int32_to_svg_rel_fast(
    approx_i32: np.ndarray,
    inv_scale: float,
    offset_x: float,
    offset_y: float,
    clockwise: bool = True,
) -> str:
    """
    approxPolyDP の int32 頂点列から、先頭のみ絶対座標 M・以降は相対座標 (q/l/z) の
    SVGサブパス文字列を生成する。0.01px グリッドで差分を取るため累積誤差はゼロ。
    """
    global _STR_BUF, _STR_BUF_SIZE
    m = len(approx_i32)
    if m < 3:
        return ""
    needed = m * 48 + 64
    if needed > _STR_BUF_SIZE:
        _STR_BUF_SIZE = needed * 2
        _STR_BUF = ctypes.create_string_buffer(_STR_BUF_SIZE)

    lib = get_native_lib()
    approx_c = np.ascontiguousarray(approx_i32, dtype=np.int32)
    n_bytes = lib.contour_int32_to_svg_rel_c(
        approx_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        m,
        float(inv_scale),
        float(offset_x),
        float(offset_y),
        1 if clockwise else 0,
        _STR_BUF,
    )
    if n_bytes <= 0:
        return ""
    return _STR_BUF.value.decode("ascii")
