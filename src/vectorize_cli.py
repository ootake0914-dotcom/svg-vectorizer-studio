import argparse
import os
import sys
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ai_upscaler import upscale_anime_realesrgan_x4
from native_core import (
    assign_palette_and_bboxes_fast,
    build_upscaled_dilated_mask_fast,
    compute_counts_bboxes_fast,
    contour_int32_to_svg_rel_fast,
    get_native_lib,
    merge_small_regions_fast,
)


def load_image_unicode(path: str):
    """日本語などのUnicode文字を含むファイルパスからBGR画像を読み込む。"""
    buf = np.fromfile(path, dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def restore_rough_image(img_bgr: np.ndarray, smooth_d: int = 5) -> np.ndarray:
    """
    荒い元画像（JPEGブロックノイズ・モスキートノイズ・ピンボケ）を補正するオプション前処理:
    1. Non-Local Means Denoising でモスキートノイズやブロックノイズを除去
    2. モルフォロジー極値スナップでオーバーシュートを出さずにボケた黒縁を引き締める
    """
    h, w, _ = img_bgr.shape
    is_small = max(h, w) <= 500
    h_luma = 5.0 if is_small else 3.8
    if smooth_d >= 8:
        h_luma += 2.0

    denoised = cv2.fastNlMeansDenoisingColored(
        img_bgr,
        None,
        h=h_luma,
        hColor=h_luma * 1.1,
        templateWindowSize=7,
        searchWindowSize=21,
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    local_max = cv2.dilate(denoised, kernel).astype(np.float32)
    local_min = cv2.erode(denoised, kernel).astype(np.float32)
    local_mid = 0.5 * (local_max + local_min)
    cur = denoised.astype(np.float32)

    snap_target = np.where(cur < local_mid, local_min, local_max)
    contrast_span = np.max(local_max - local_min, axis=2, keepdims=True)
    edge_weight = np.clip((contrast_span - 14.0) / 45.0, 0.0, 1.0) * 0.38

    restored = np.clip(cur * (1.0 - edge_weight) + snap_target * edge_weight, 0.0, 255.0).astype(np.uint8)
    return restored


def _ensure_winding(pts: np.ndarray, clockwise: bool = True) -> np.ndarray:
    """Pythonフォールバック用の頂点順序正規化 (CW/CCW)。"""
    if len(pts) < 3:
        return pts
    x = pts[:, 0]
    y = pts[:, 1]
    signed_area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    is_cw = signed_area > 0.0
    if is_cw != clockwise:
        return pts[::-1].copy()
    return pts


def _contour_to_midpoint_bezier(
    cnt: np.ndarray,
    inv_scale: float,
    eps: float,
    clockwise: bool = True,
    offset_x: float = 0.0,
    offset_y: float = 0.0,
    has_c_core: bool = True,
) -> str:
    """
    輪郭点列を元の画像座標系へ変換し、ネイティブCコア (native_core.dll) を用いて
    鋭角コーナー保持＋中点2次ベジェ曲線の相対座標SVGサブパス文字列へ高速変換する。
    """
    if has_c_core:
        approx_i32 = cv2.approxPolyDP(cnt, epsilon=eps / inv_scale, closed=True)
        if len(approx_i32) < 3:
            return ""
        return contour_int32_to_svg_rel_fast(
            approx_i32, inv_scale=inv_scale, offset_x=offset_x, offset_y=offset_y, clockwise=clockwise
        )

    pts = cnt.reshape(-1, 2).astype(np.float32) * inv_scale
    if offset_x != 0.0 or offset_y != 0.0:
        pts[:, 0] += offset_x
        pts[:, 1] += offset_y

    approx = cv2.approxPolyDP(pts, epsilon=eps, closed=True).reshape(-1, 2)
    m = len(approx)
    if m < 3:
        return ""

    approx = _ensure_winding(approx, clockwise=clockwise)
    if m <= 4:
        cmds = [f"M{approx[0][0]:.2f},{approx[0][1]:.2f}"]
        for p in approx[1:]:
            cmds.append(f"L{p[0]:.2f},{p[1]:.2f}")
        cmds.append("Z")
        return "".join(cmds)

    start_mid = (approx[-1] + approx[0]) * 0.5
    cmds = [f"M{start_mid[0]:.2f},{start_mid[1]:.2f}"]
    for j in range(m):
        p_prev = approx[(j - 1) % m]
        p_curr = approx[j]
        p_next = approx[(j + 1) % m]
        mid = (p_curr + p_next) * 0.5

        v1 = p_curr - p_prev
        v2 = p_next - p_curr
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        is_corner = False
        if n1 > 1e-4 and n2 > 1e-4:
            if float(np.dot(v1, v2)) / (n1 * n2) < 0.35:
                is_corner = True

        if is_corner:
            cmds.append(f"L{p_curr[0]:.2f},{p_curr[1]:.2f}L{mid[0]:.2f},{mid[1]:.2f}")
        else:
            cmds.append(f"Q{p_curr[0]:.2f},{p_curr[1]:.2f} {mid[0]:.2f},{mid[1]:.2f}")

    cmds.append("Z")
    return "".join(cmds)


def vectorize_bgr_to_svg(
    img_bgr: np.ndarray,
    k_colors: int = 96,
    smooth_d: int = 5,
    eps_base: float = 0.35,
    min_area_base: float = 0.8,
    stroke_base: float = 1.00,
    preserve_lines: bool = True,
    restore_rough: bool = False,
    use_ai: bool = False,
    compress_mode: bool = False,
    progress_callback=None,
):
    """
    ネイティブCコア (native_core.dll) ＆ ONNX C++ Real-ESRGAN 対応の高速SVGベクター変換パイプライン:
    1. use_ai=True の場合、ONNX Runtime C++ エンジンで RealESRGAN_x4plus_anime_6B 4倍超解像を実行。
    2. Cコア (OpenMP + AVX2) でパレット最近傍割り当て・減色BGR生成・クラスタ別ROIバウンディングボックスを一括算出。
    3. 各クラスタのROI領域のみに対してCコアで拡大＋(0,0)アンカー2x2膨張マスクを生成し、計算量を劇的に削減。
    4. Cコアの高速ベジェ文字列シリアライザで M/Q/L/Z パスを生成し、黒縁クラスタを最前面レイヤーに保護。
    """
    orig_h, orig_w, _ = img_bgr.shape
    has_c_core = get_native_lib() is not None

    if progress_callback:
        progress_callback(5)

    if restore_rough:
        work_bgr = restore_rough_image(img_bgr, smooth_d=smooth_d)
    else:
        work_bgr = img_bgr

    if use_ai:
        def _ai_prog(done_tiles, total_tiles):
            if progress_callback:
                progress_callback(5 + int(40 * done_tiles / max(1, total_tiles)))

        work_bgr = upscale_anime_realesrgan_x4(work_bgr, progress_callback=_ai_prog)
        ai_scale = 4
    else:
        ai_scale = 1

    if progress_callback:
        progress_callback(48)

    if smooth_d > 0:
        sigma_mult = 3 if use_ai else 4
        smooth_bgr = cv2.bilateralFilter(
            work_bgr, d=smooth_d, sigmaColor=smooth_d * sigma_mult, sigmaSpace=smooth_d * sigma_mult
        )
    else:
        smooth_bgr = work_bgr.copy()

    work_h, work_w, _ = smooth_bgr.shape
    img_rgb = cv2.cvtColor(smooth_bgr, cv2.COLOR_BGR2RGB)

    # K-Meansクラスタ中心の算出（高解像度時はサブサンプルで高速に中心を求め、CコアのOpenMPで全画素を厳密割り当て）
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 18, 0.8)
    stride = max(1, int(round(np.sqrt((work_h * work_w) / 200_000.0))))
    sample_rgb = img_rgb[::stride, ::stride].reshape((-1, 3)).astype(np.float32)
    _, _, centers_f = cv2.kmeans(sample_rgb, k_colors, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
    centers = np.uint8(centers_f)

    # 微小ノイズ足切り面積（元画像ピクセル単位）。圧縮モードでは最低3.5px、高解像度ほど比例して拡大
    res_area_scale = max(1.0, (orig_h * orig_w) / 1_200_000.0) if compress_mode else 1.0
    eff_min_area = max(3.5, float(min_area_base)) if compress_mode else float(min_area_base)
    # 作業解像度（AI時は4倍）での最小連結成分画素数
    min_region_px = int(np.ceil(eff_min_area * (ai_scale ** 2) * res_area_scale))

    if has_c_core:
        labels_2d, quantized_bgr, counts, bboxes = assign_palette_and_bboxes_fast(img_rgb, centers)
        if min_region_px > 1:
            # 連結成分単位で min_region_px 未満の島を隣接色へ統合（穴も同時に消えるため背景透けなし）
            merge_small_regions_fast(labels_2d, centers, min_region_px, iterations=3)
            counts, bboxes = compute_counts_bboxes_fast(labels_2d, k_colors)
            quantized_bgr = cv2.cvtColor(centers[labels_2d], cv2.COLOR_RGB2BGR)
    else:
        from scipy.spatial import cKDTree

        tree = cKDTree(centers.astype(np.float32))
        _, labels_flat = tree.query(img_rgb.reshape((-1, 3)).astype(np.float32), workers=-1)
        labels_2d = labels_flat.astype(np.int32).reshape((work_h, work_w))
        quantized_bgr = cv2.cvtColor(centers[labels_2d], cv2.COLOR_RGB2BGR)
        counts = np.bincount(labels_2d.flatten(), minlength=k_colors).astype(np.int32)
        bboxes = np.tile([0, 0, work_w - 1, work_h - 1], (k_colors, 1)).astype(np.int32)

    if progress_callback:
        progress_callback(60)

    brightness = np.array([0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2] for c in centers])
    bg_idx = int(np.argmax(counts))

    if preserve_lines:
        # 面積が小さい真正の黒線・暗色ディテール（全体の3%未満かつ明度55未満）のみを最前面の主線として保護し、
        # 暗い背景パネルや黒い服などの大面積暗色領域が白文字等を塗り潰すのを防ぐ
        total_px = work_h * work_w
        is_dark = (brightness < 55.0) & (counts < total_px * 0.035) & (np.arange(k_colors) != bg_idx)
        normal_order = [i for i in np.argsort(-counts) if (not is_dark[i] and i != bg_idx)]
        dark_order = [i for i in np.argsort(-counts) if is_dark[i]]
        order = [bg_idx] + normal_order + dark_order
    else:
        is_dark = np.zeros(k_colors, dtype=bool)
        order = list(np.argsort(-counts))

    bg_col = centers[bg_idx]
    bg_hex = f"#{bg_col[0]:02x}{bg_col[1]:02x}{bg_col[2]:02x}"

    svg_lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {orig_w} {orig_h}" width="100%" height="100%" shape-rendering="geometricPrecision">',
        f'<rect width="{orig_w}" height="{orig_h}" fill="{bg_hex}"/>',
        '<g stroke-linejoin="round" fill-rule="evenodd">',
    ]

    if use_ai:
        mask_upscale = 1
        total_scale = float(ai_scale)
        blur_ksize = (3, 3)
        blur_sigma = 0.65
        thresh_val = 85
    elif max(orig_h, orig_w) <= 800:
        mask_upscale = 4
        total_scale = 4.0
        blur_ksize = (5, 5)
        blur_sigma = 1.0
        thresh_val = 115
    elif max(orig_h, orig_w) <= 1600 or not compress_mode:
        mask_upscale = 2
        total_scale = 2.0
        blur_ksize = (3, 3)
        blur_sigma = 0.70
        thresh_val = 110
    else:
        mask_upscale = 1
        total_scale = 1.0
        blur_ksize = (3, 3)
        blur_sigma = 0.60
        thresh_val = 110

    inv_scale = 1.0 / total_scale
    offset_scale = 1.0 / float(ai_scale)
    k2 = np.ones((2, 2), dtype=np.uint8)

    if compress_mode:
        # 軽量化モード（チェックON時）: 連結成分統合済みの上で epsilon 許容誤差を拡大して頂点数を削減
        eff_eps = max(0.65, float(eps_base))
        res_eps_scale = max(1.0, max(orig_h, orig_w) / 1500.0)
        base_eps_val = max(0.15, eff_eps * (0.35 if (use_ai or mask_upscale == 4) else 0.85) * res_eps_scale)
    else:
        # 標準高品位モード（チェックOFF時）: ジャギーを出さず滑らかなベジェ曲線と細部ディテールを完全保持
        base_eps_val = max(0.05, float(eps_base) * (0.22 if use_ai else 0.45))

    # 輪郭面積しきい値（マスク解像度単位）。ラベル段階で統合済みのため、外周・穴とも同じ基準で
    # サブピクセルの破片だけを落とす（穴だけ残って背景が透ける不整合を防止）
    base_min_a_up = 1.0 if min_region_px <= 1 else 0.5 * min_region_px * (mask_upscale ** 2)
    min_px_threshold = max(2, min_region_px)

    # 描画順序ランク (0 .. k_colors-1) の2次元マップを作成（CコアのUnder-Trapping用）
    rank_lut = np.empty(k_colors, dtype=np.int32)
    for r_i, c_idx in enumerate(order):
        rank_lut[c_idx] = r_i
    ranks_2d = np.ascontiguousarray(rank_lut[labels_2d], dtype=np.int32)

    total_paths = 0
    num_clusters = len(order)

    for step_idx, idx in enumerate(order):
        # 最背面の背景色 (step_idx == 0) は既に <rect> で全面塗られているためスキップ
        if step_idx == 0:
            continue
        px_count = int(counts[idx])
        if px_count < min_px_threshold:
            continue

        x0 = max(0, int(bboxes[idx, 0]) - 2)
        y0 = max(0, int(bboxes[idx, 1]) - 2)
        x1 = min(work_w, int(bboxes[idx, 2]) + 3)
        y1 = min(work_h, int(bboxes[idx, 3]) + 3)
        roi_w = x1 - x0
        roi_h = y1 - y0
        if roi_w <= 0 or roi_h <= 0:
            continue

        if has_c_core:
            mask_up = build_upscaled_dilated_mask_fast(
                ranks_2d, step_idx, x0, y0, roi_w, roi_h, mask_upscale
            )
        else:
            mask = np.uint8(ranks_2d[y0:y1, x0:x1] == step_idx) * 255
            if mask_upscale > 1:
                mask_up = cv2.resize(
                    mask, (roi_w * mask_upscale, roi_h * mask_upscale), interpolation=cv2.INTER_NEAREST
                )
            else:
                mask_up = mask
            mask_up = cv2.dilate(mask_up, k2, anchor=(0, 0), iterations=1)

        if blur_ksize is not None:
            mask_up = cv2.GaussianBlur(mask_up, blur_ksize, sigmaX=blur_sigma)
            _, mask_up = cv2.threshold(mask_up, thresh_val, 255, cv2.THRESH_BINARY)

        contours, hierarchy = cv2.findContours(mask_up, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if not contours or hierarchy is None:
            continue

        hier = hierarchy[0]
        color = centers[idx]
        hex_col = f"#{color[0]:02x}{color[1]:02x}{color[2]:02x}"
        d_subpaths = []
        ofs_x = float(x0) * offset_scale
        ofs_y = float(y0) * offset_scale
        min_a_up = base_min_a_up * (0.45 if is_dark[idx] else 1.0)
        eps_val = base_eps_val * (0.70 if is_dark[idx] else 1.0)

        for i, cnt in enumerate(contours):
            if hier[i][3] != -1:
                continue
            if cv2.contourArea(cnt) < min_a_up:
                continue

            outer_d = _contour_to_midpoint_bezier(
                cnt,
                inv_scale=inv_scale,
                eps=eps_val,
                clockwise=True,
                offset_x=ofs_x,
                offset_y=ofs_y,
                has_c_core=has_c_core,
            )
            if not outer_d:
                continue
            d_subpaths.append(outer_d)
            total_paths += 1

            child_idx = hier[i][2]
            while child_idx != -1:
                c_cnt = contours[child_idx]
                if cv2.contourArea(c_cnt) >= min_a_up * 0.5:
                    hole_d = _contour_to_midpoint_bezier(
                        c_cnt,
                        inv_scale=inv_scale,
                        eps=eps_val,
                        clockwise=False,
                        offset_x=ofs_x,
                        offset_y=ofs_y,
                        has_c_core=has_c_core,
                    )
                    if hole_d:
                        d_subpaths.append(hole_d)
                        total_paths += 1
                child_idx = hier[child_idx][0]

        if d_subpaths:
            # 各サブパスは絶対座標 M で始まるため区切り不要で連結できる
            d_str = "".join(d_subpaths)
            if idx == bg_idx or stroke_base <= 0.01:
                sw = 0.0
            elif is_dark[idx]:
                # 最前面の黒縁・文字レイヤーは既に2x2膨張で正確な幅を持つため、過剰な太り(潰れ)を防ぐ
                sw = round(max(0.0, min(0.45, (stroke_base - 0.85) * (0.20 if use_ai else 0.35))), 2)
            else:
                # 隣接色面間のアンチエイリアス隙間のみを埋める極細ストローク
                sw = round(max(0.08, min(0.45, stroke_base * (0.12 if use_ai else 0.28))), 2)

            # stroke-linejoin / fill-rule は親 <g> から継承させて属性の重複を削減
            if sw > 0:
                sw_txt = f"{sw:g}".lstrip("0") if sw < 1 else f"{sw:g}"
                svg_lines.append(f'<path fill="{hex_col}" stroke="{hex_col}" stroke-width="{sw_txt}" d="{d_str}"/>')
            else:
                svg_lines.append(f'<path fill="{hex_col}" d="{d_str}"/>')

        if progress_callback and step_idx % 8 == 0:
            pct = 60 + int(38 * (step_idx + 1) / max(1, num_clusters))
            progress_callback(min(98, pct))

    svg_lines.append("</g>")
    svg_lines.append("</svg>")
    if progress_callback:
        progress_callback(100)

    return "\n".join(svg_lines), quantized_bgr, total_paths


def main():
    parser = argparse.ArgumentParser(
        description="SVG Vectorizer Studio — C-Core Accelerated & Real-ESRGAN AI SVG Vectorization CLI"
    )
    parser.add_argument("input", help="Input image file path")
    parser.add_argument("-o", "--output", default=None, help="Output SVG file path")
    parser.add_argument("-k", "--colors", type=int, default=96, help="Number of color clusters (default: 96)")
    parser.add_argument("--smooth", type=int, default=5, help="Bilateral smoothing strength (default: 5)")
    parser.add_argument("--eps", type=float, default=0.35, help="Bezier curve approximation epsilon (default: 0.35)")
    parser.add_argument("--min-area", type=float, default=0.8, help="Minimum contour area (default: 0.8)")
    parser.add_argument("--stroke", type=float, default=1.00, help="Gap compensation & line art strength (default: 1.00)")
    parser.add_argument("--no-preserve-lines", action="store_true", help="Disable dark line art top-layer protection")
    parser.add_argument("--restore", action="store_true", help="Enable rough image denoising & edge sharpening")
    parser.add_argument("--ai", action="store_true", help="Enable Real-ESRGAN 4x AI super-resolution before vectorization")
    parser.add_argument("--compress", action="store_true", help="Enable lightweight compression mode (prune tiny details)")
    args = parser.parse_args()

    img = load_image_unicode(args.input)
    if img is None:
        print(f"Error: Failed to load image: {args.input}", file=sys.stderr)
        sys.exit(1)

    out_path = args.output or (os.path.splitext(args.input)[0] + ".svg")
    print(
        f"Vectorizing: {args.input} (K={args.colors}, smooth={args.smooth}, stroke={args.stroke}, AI={args.ai}, compress={args.compress})..."
    )
    svg_str, _, total_paths = vectorize_bgr_to_svg(
        img,
        k_colors=args.colors,
        smooth_d=args.smooth,
        eps_base=args.eps,
        min_area_base=args.min_area,
        stroke_base=args.stroke,
        preserve_lines=not args.no_preserve_lines,
        restore_rough=args.restore,
        use_ai=args.ai,
        compress_mode=args.compress,
    )
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(svg_str)
    print(f"Done: {out_path} ({total_paths:,} paths)")


if __name__ == "__main__":
    main()
