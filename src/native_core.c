#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

/*
 * 浮動小数点数を小数点以下2桁 (%.2f) のASCII文字列として高速にバッファへ書き込むインライン関数。
 * 標準の sprintf よりも約10倍高速にSVG座標文字列を生成する。
 */
static inline char* append_f2(char* p, float val) {
    int32_t scaled = (int32_t)floorf(val * 100.0f + 0.5f);
    if (scaled < 0) {
        *p++ = '-';
        scaled = -scaled;
    }
    int32_t int_part = scaled / 100;
    int32_t frac_part = scaled % 100;

    if (int_part == 0) {
        *p++ = '0';
    } else {
        char tmp[16];
        int n = 0;
        while (int_part > 0) {
            tmp[n++] = (char)('0' + (int_part % 10));
            int_part /= 10;
        }
        while (n > 0) {
            *p++ = tmp[--n];
        }
    }
    if (frac_part != 0) {
        *p++ = '.';
        *p++ = (char)('0' + (frac_part / 10));
        int rem = frac_part % 10;
        if (rem != 0) {
            *p++ = (char)('0' + rem);
        }
    }
    return p;
}

/*
 * 1. OpenMP並列パレット最近傍割り当て＆クラスタ別バウンディングボックス計算
 */
EXPORT void assign_palette_and_bboxes(
    const uint8_t* img_rgb,
    int h,
    int w,
    const uint8_t* centers,
    int k_colors,
    int32_t* labels_out,
    uint8_t* quant_bgr_out,
    int32_t* counts_out,
    int32_t* bboxes_out
) {
    for (int k = 0; k < k_colors; ++k) {
        counts_out[k] = 0;
        bboxes_out[k * 4 + 0] = w;
        bboxes_out[k * 4 + 1] = h;
        bboxes_out[k * 4 + 2] = -1;
        bboxes_out[k * 4 + 3] = -1;
    }

    int y;
    #pragma omp parallel for schedule(static)
    for (y = 0; y < h; ++y) {
        const uint8_t* row_in = img_rgb + (size_t)y * w * 3;
        int32_t* row_lbl = labels_out + (size_t)y * w;
        uint8_t* row_bgr = quant_bgr_out + (size_t)y * w * 3;

        for (int x = 0; x < w; ++x) {
            int r = row_in[x * 3 + 0];
            int g = row_in[x * 3 + 1];
            int b = row_in[x * 3 + 2];

            int best_k = 0;
            int best_dist = 0x7fffffff;

            for (int k = 0; k < k_colors; ++k) {
                int dr = r - (int)centers[k * 3 + 0];
                int dg = g - (int)centers[k * 3 + 1];
                int db = b - (int)centers[k * 3 + 2];
                int dist = dr * dr + dg * dg + db * db;
                if (dist < best_dist) {
                    best_dist = dist;
                    best_k = k;
                }
            }

            row_lbl[x] = best_k;
            row_bgr[x * 3 + 0] = centers[best_k * 3 + 2];
            row_bgr[x * 3 + 1] = centers[best_k * 3 + 1];
            row_bgr[x * 3 + 2] = centers[best_k * 3 + 0];
        }
    }

    for (y = 0; y < h; ++y) {
        const int32_t* row_lbl = labels_out + (size_t)y * w;
        for (int x = 0; x < w; ++x) {
            int k = row_lbl[x];
            counts_out[k]++;
            int* bb = bboxes_out + k * 4;
            if (x < bb[0]) bb[0] = x;
            if (y < bb[1]) bb[1] = y;
            if (x > bb[2]) bb[2] = x;
            if (y > bb[3]) bb[3] = y;
        }
    }
}

/*
 * 1b. 孤立した1〜2pxの微小ノイズ画素を周囲の多数派ラベルへ統合するOpenMP並列フィルタ。
 *     細線・眉・口元・文字などの高コントラスト特徴（周囲色との色差が大きい画素）は一切削らず、
 *     色差の小さい孤立スペックルノイズのみを近傍色に吸収する。
 */
EXPORT void despeckle_labels_omp(
    int32_t* labels,
    int h,
    int w,
    const uint8_t* centers,
    int iterations
) {
    int32_t* tmp = (int32_t*)malloc((size_t)h * w * sizeof(int32_t));
    if (!tmp) return;

    for (int iter = 0; iter < iterations; ++iter) {
        memcpy(tmp, labels, (size_t)h * w * sizeof(int32_t));
        int y;
        #pragma omp parallel for schedule(static)
        for (y = 1; y < h - 1; ++y) {
            const int32_t* r0 = tmp + (size_t)(y - 1) * w;
            const int32_t* r1 = tmp + (size_t)y * w;
            const int32_t* r2 = tmp + (size_t)(y + 1) * w;
            int32_t* out_r = labels + (size_t)y * w;

            for (int x = 1; x < w - 1; ++x) {
                int32_t center = r1[x];
                int same_cnt = 0;
                int32_t nb[8] = {
                    r0[x - 1], r0[x], r0[x + 1],
                    r1[x - 1],        r1[x + 1],
                    r2[x - 1], r2[x], r2[x + 1]
                };
                for (int i = 0; i < 8; ++i) {
                    if (nb[i] == center) same_cnt++;
                }
                if (same_cnt <= 1) {
                    int best_lbl = nb[1];
                    int best_c = 0;
                    for (int i = 0; i < 8; ++i) {
                        int v = nb[i];
                        int c = 0;
                        for (int j = 0; j < 8; ++j) {
                            if (nb[j] == v) c++;
                        }
                        if (c > best_c) {
                            best_c = c;
                            best_lbl = v;
                        }
                    }
                    int dr = (int)centers[center * 3 + 0] - (int)centers[best_lbl * 3 + 0];
                    int dg = (int)centers[center * 3 + 1] - (int)centers[best_lbl * 3 + 1];
                    int db = (int)centers[center * 3 + 2] - (int)centers[best_lbl * 3 + 2];
                    if (dr * dr + dg * dg + db * db <= 1600) {
                        out_r[x] = best_lbl;
                    }
                }
            }
        }
    }
    free(tmp);
}

/*
 * 2. ROI領域に対する拡大＋ランクベース下層くぐり込み（Under-Trapping）マスクの一括高速生成
 *    - labels には描画順序ランク (0 .. K-1) が格納されている前提とする。
 *    - lbl == target_label の画素は正確な [x, x+1] グリッド境界 (scale + 1) まで埋める。
 *    - lbl > target_label（後から上に塗られる上位レイヤー）の画素が target_label に隣接している場合、
 *      上位レイヤーの下に1px分くぐり込ませる（Under-Trap）ことで、上位レイヤーとの境界の隙間・背景透けを
 *      線の太り（stroke-width膨張）ゼロで100%完全に消去する。
 */
EXPORT void build_upscaled_dilated_mask(
    const int32_t* labels,
    int h,
    int w,
    int target_label,
    int x0,
    int y0,
    int roi_w,
    int roi_h,
    int scale,
    uint8_t* mask_out
) {
    int out_w = roi_w * scale;
    int out_h = roi_h * scale;
    memset(mask_out, 0, (size_t)out_w * out_h);

    int block = scale + 1;
    for (int ry = 0; ry < roi_h; ++ry) {
        int gy = y0 + ry;
        const int32_t* row_lbl = labels + (size_t)gy * w + x0;
        int oy_start = ry * scale;
        int oy_end = oy_start + block;
        if (oy_end > out_h) oy_end = out_h;

        for (int rx = 0; rx < roi_w; ++rx) {
            int gx = x0 + rx;
            int lbl = row_lbl[rx];
            int fill = 0;

            if (lbl == target_label) {
                fill = 1;
            } else if (lbl > target_label) {
                /* 後から上に塗られるレイヤーの境界1px下にのみくぐり込ませる */
                int ny0 = (gy > 0) ? (gy - 1) : gy;
                int ny1 = (gy + 1 < h) ? (gy + 1) : gy;
                int nx0 = (gx > 0) ? (gx - 1) : gx;
                int nx1 = (gx + 1 < w) ? (gx + 1) : gx;
                for (int ny = ny0; ny <= ny1 && !fill; ++ny) {
                    const int32_t* nrow = labels + (size_t)ny * w;
                    for (int nx = nx0; nx <= nx1; ++nx) {
                        if (nrow[nx] == target_label) {
                            fill = 1;
                            break;
                        }
                    }
                }
            }

            if (fill) {
                int ox_start = rx * scale;
                int ox_end = ox_start + block;
                if (ox_end > out_w) ox_end = out_w;

                for (int oy = oy_start; oy < oy_end; ++oy) {
                    uint8_t* m_row = mask_out + (size_t)oy * out_w + ox_start;
                    for (int ox = ox_start; ox < ox_end; ++ox) {
                        *m_row++ = 255;
                    }
                }
            }
        }
    }
}

/*
 * 3. 近似ポリゴン頂点列 (m, 2) から、回転方向(CW/CCW)正規化＋鋭角コーナー検出＋
 *    中点2次ベジェ曲線SVGコマンド文字列 (M...Q...L...Z) をC言語で直接生成する。
 */
EXPORT int contour_to_svg_bezier_c(
    float* pts,
    int m,
    int clockwise,
    char* out_buf
) {
    if (m < 3) {
        out_buf[0] = '\0';
        return 0;
    }

    double area2 = 0.0;
    for (int i = 0; i < m; ++i) {
        int j = (i + 1 < m) ? (i + 1) : 0;
        area2 += (double)pts[i * 2] * (double)pts[j * 2 + 1] -
                 (double)pts[j * 2] * (double)pts[i * 2 + 1];
    }
    int is_cw = (area2 > 0.0) ? 1 : 0;
    if (is_cw != (clockwise ? 1 : 0)) {
        for (int i = 0; i < m / 2; ++i) {
            int k = m - 1 - i;
            float tx = pts[i * 2 + 0];
            float ty = pts[i * 2 + 1];
            pts[i * 2 + 0] = pts[k * 2 + 0];
            pts[i * 2 + 1] = pts[k * 2 + 1];
            pts[k * 2 + 0] = tx;
            pts[k * 2 + 1] = ty;
        }
    }

    char* p = out_buf;
    if (m <= 4) {
        *p++ = 'M';
        p = append_f2(p, pts[0]);
        *p++ = ',';
        p = append_f2(p, pts[1]);
        for (int i = 1; i < m; ++i) {
            *p++ = 'L';
            p = append_f2(p, pts[i * 2 + 0]);
            *p++ = ',';
            p = append_f2(p, pts[i * 2 + 1]);
        }
        *p++ = 'Z';
        *p = '\0';
        return (int)(p - out_buf);
    }

    float start_mx = 0.5f * (pts[(m - 1) * 2 + 0] + pts[0]);
    float start_my = 0.5f * (pts[(m - 1) * 2 + 1] + pts[1]);
    *p++ = 'M';
    p = append_f2(p, start_mx);
    *p++ = ',';
    p = append_f2(p, start_my);

    for (int j = 0; j < m; ++j) {
        int prev_i = (j == 0) ? (m - 1) : (j - 1);
        int next_i = (j + 1 < m) ? (j + 1) : 0;

        float px = pts[prev_i * 2 + 0];
        float py = pts[prev_i * 2 + 1];
        float cx = pts[j * 2 + 0];
        float cy = pts[j * 2 + 1];
        float nx = pts[next_i * 2 + 0];
        float ny = pts[next_i * 2 + 1];

        float mx = 0.5f * (cx + nx);
        float my = 0.5f * (cy + ny);

        float v1x = cx - px;
        float v1y = cy - py;
        float v2x = nx - cx;
        float v2y = ny - cy;

        float n1_sq = v1x * v1x + v1y * v1y;
        float n2_sq = v2x * v2x + v2y * v2y;
        int is_corner = 0;
        if (n1_sq > 1e-8f && n2_sq > 1e-8f) {
            float dot = v1x * v2x + v1y * v2y;
            float denom = sqrtf(n1_sq * n2_sq);
            if (dot < 0.35f * denom) {
                is_corner = 1;
            }
        }

        if (is_corner) {
            *p++ = 'L';
            p = append_f2(p, cx);
            *p++ = ',';
            p = append_f2(p, cy);
            *p++ = 'L';
            p = append_f2(p, mx);
            *p++ = ',';
            p = append_f2(p, my);
        } else {
            *p++ = 'Q';
            p = append_f2(p, cx);
            *p++ = ',';
            p = append_f2(p, cy);
            *p++ = ' ';
            p = append_f2(p, mx);
            *p++ = ',';
            p = append_f2(p, my);
        }
    }

    *p++ = 'Z';
    *p = '\0';
    return (int)(p - out_buf);
}

/*
 * 4. OpenCVの approxPolyDP が出力する int32 頂点配列 (m, 1, 2) を直接受け取り、
 *    Python/NumPyでの型変換・メモリ確保を一切行わずに座標スケーリング＋オフセット加算＋
 *    回転方向(CW/CCW)正規化＋2次ベジェ曲線SVGコマンド文字列生成をC言語で一括実行する。
 */
EXPORT int contour_int32_to_svg_bezier_c(
    const int32_t* pts_i32,
    int m,
    float inv_scale,
    float offset_x,
    float offset_y,
    int clockwise,
    char* out_buf
) {
    if (m < 3) {
        out_buf[0] = '\0';
        return 0;
    }

    float stack_pts[512];
    float* pts = (m <= 256) ? stack_pts : (float*)malloc((size_t)m * 2 * sizeof(float));
    if (!pts) {
        out_buf[0] = '\0';
        return 0;
    }

    for (int i = 0; i < m; ++i) {
        pts[i * 2 + 0] = (float)pts_i32[i * 2 + 0] * inv_scale + offset_x;
        pts[i * 2 + 1] = (float)pts_i32[i * 2 + 1] * inv_scale + offset_y;
    }

    int len = contour_to_svg_bezier_c(pts, m, clockwise, out_buf);
    if (pts != stack_pts) {
        free(pts);
    }
    return len;
}


/*
 * 5. 連結成分ベースの微小領域統合（真の「微小ノイズ足切り」）。
 *    同一ラベルの4連結成分を走査し、画素数が min_size 未満の成分を
 *    隣接画素で最も多く接しているラベルへ丸ごと統合する。
 *    ラベルマップ自体を書き換えるため、周囲の色面に穴が残らず背景が透けない。
 */
EXPORT int merge_small_regions(
    int32_t* labels,
    int h,
    int w,
    int k_colors,
    const uint8_t* centers,
    int min_size,
    int iterations
) {
    if (min_size <= 1) return 0;
    size_t n_px = (size_t)h * w;
    int32_t* visited = (int32_t*)calloc(n_px, sizeof(int32_t));
    int32_t* stack = (int32_t*)malloc(n_px * sizeof(int32_t));
    int32_t* pix = (int32_t*)malloc((size_t)min_size * sizeof(int32_t));
    int32_t* nb_cnt = (int32_t*)calloc((size_t)k_colors, sizeof(int32_t));
    int32_t* touched = (int32_t*)malloc((size_t)k_colors * sizeof(int32_t));
    if (!visited || !stack || !pix || !nb_cnt || !touched) {
        free(visited); free(stack); free(pix); free(nb_cnt); free(touched);
        return -1;
    }

    int merged_total = 0;
    for (int it = 0; it < iterations; ++it) {
        int stamp = it + 1;
        int merged = 0;
        for (size_t seed = 0; seed < n_px; ++seed) {
            if (visited[seed] == stamp) continue;
            int32_t lbl = labels[seed];
            int sp = 0;
            int n = 0;
            int n_touched = 0;
            stack[sp++] = (int32_t)seed;
            visited[seed] = stamp;

            while (sp > 0) {
                int32_t idx = stack[--sp];
                if (n < min_size) pix[n] = idx;
                n++;
                int y = idx / w;
                int x = idx - y * w;
                int32_t nbs[4];
                int nn = 0;
                if (x > 0) nbs[nn++] = idx - 1;
                if (x + 1 < w) nbs[nn++] = idx + 1;
                if (y > 0) nbs[nn++] = idx - w;
                if (y + 1 < h) nbs[nn++] = idx + w;
                for (int i = 0; i < nn; ++i) {
                    int32_t j = nbs[i];
                    int32_t lj = labels[j];
                    if (lj == lbl) {
                        if (visited[j] != stamp) {
                            visited[j] = stamp;
                            stack[sp++] = j;
                        }
                    } else if (n <= min_size) {
                        if (nb_cnt[lj] == 0) touched[n_touched++] = lj;
                        nb_cnt[lj]++;
                    }
                }
            }

            if (n < min_size && n_touched > 0) {
                /* 接している色のうち「色が最も近い」ものへ統合する。
                   黒縁の欠片は別の暗色へ吸収されるため主線が途切れず、見た目の変化も最小になる。
                   色差が同程度（差64以内）なら接触画素数が多い方を優先する。 */
                int32_t best = -1;
                int best_score = 0x7fffffff;
                const uint8_t* c0 = centers + (size_t)lbl * 3;
                for (int i = 0; i < n_touched; ++i) {
                    int32_t t = touched[i];
                    const uint8_t* c1 = centers + (size_t)t * 3;
                    int dr = (int)c0[0] - c1[0], dg = (int)c0[1] - c1[1], db = (int)c0[2] - c1[2];
                    int score = ((dr * dr + dg * dg + db * db) >> 6) * 64 - nb_cnt[t];
                    if (score < best_score) {
                        best_score = score;
                        best = t;
                    }
                }
                for (int i = 0; i < n; ++i) labels[pix[i]] = best;
                merged++;
            }
            for (int i = 0; i < n_touched; ++i) nb_cnt[touched[i]] = 0;
        }
        merged_total += merged;
        if (merged == 0) break;
    }

    free(visited); free(stack); free(pix); free(nb_cnt); free(touched);
    return merged_total;
}

/* 6. ラベルマップから各ラベルの画素数とバウンディングボックスを再計算する。 */
EXPORT void compute_counts_bboxes(
    const int32_t* labels,
    int h,
    int w,
    int k_colors,
    int32_t* counts_out,
    int32_t* bboxes_out
) {
    for (int k = 0; k < k_colors; ++k) {
        counts_out[k] = 0;
        bboxes_out[k * 4 + 0] = w;
        bboxes_out[k * 4 + 1] = h;
        bboxes_out[k * 4 + 2] = -1;
        bboxes_out[k * 4 + 3] = -1;
    }
    for (int y = 0; y < h; ++y) {
        const int32_t* row = labels + (size_t)y * w;
        for (int x = 0; x < w; ++x) {
            int k = row[x];
            counts_out[k]++;
            int32_t* bb = bboxes_out + k * 4;
            if (x < bb[0]) bb[0] = x;
            if (y < bb[1]) bb[1] = y;
            if (x > bb[2]) bb[2] = x;
            if (y > bb[3]) bb[3] = y;
        }
    }
}

/*
 * 7. 相対座標SVGパス・シリアライザ。
 *    全座標を 0.01px 単位の整数グリッドへ量子化してから差分を取るため、
 *    相対化による累積誤差はゼロ（絶対座標版と完全に同じ形状）。
 *    ・先頭0省略 (0.5 -> .5)、末尾0省略 (1.50 -> 1.5)
 *    ・負号/小数点を区切りとして利用し不要な空白を削除
 *    ・同一コマンドの連続ではコマンド文字を省略（暗黙の繰り返し）
 */
typedef struct {
    char* p;
    char last_cmd;
    int need_sep;
    int prev_dot;
} SvgWriter;

static inline void sw_cmd(SvgWriter* sw, char c) {
    if (sw->last_cmd == c && c != 'z' && c != 'M') return;
    *sw->p++ = c;
    sw->last_cmd = c;
    sw->need_sep = 0;
    sw->prev_dot = 0;
}

static inline void sw_num(SvgWriter* sw, int32_t v) {
    char s[24];
    int len = 0;
    int neg = v < 0;
    uint32_t u = (uint32_t)(neg ? -(int64_t)v : v);
    uint32_t ip = u / 100;
    uint32_t fp = u % 100;
    int has_dot = 0;
    if (neg) s[len++] = '-';
    if (ip > 0 || fp == 0) {
        char tmp[12];
        int n = 0;
        do {
            tmp[n++] = (char)('0' + (ip % 10));
            ip /= 10;
        } while (ip > 0);
        while (n > 0) s[len++] = tmp[--n];
    }
    if (fp) {
        s[len++] = '.';
        s[len++] = (char)('0' + fp / 10);
        if (fp % 10) s[len++] = (char)('0' + fp % 10);
        has_dot = 1;
    }
    if (sw->need_sep) {
        int sep_free = (s[0] == '-') || (s[0] == '.' && sw->prev_dot);
        if (!sep_free) *sw->p++ = ' ';
    }
    for (int i = 0; i < len; ++i) *sw->p++ = s[i];
    sw->need_sep = 1;
    sw->prev_dot = has_dot;
}

static inline int32_t q100(float v) {
    return (int32_t)floorf(v * 100.0f + 0.5f);
}

EXPORT int contour_int32_to_svg_rel_c(
    const int32_t* pts_i32,
    int m,
    float inv_scale,
    float offset_x,
    float offset_y,
    int clockwise,
    char* out_buf
) {
    if (m < 3) {
        out_buf[0] = '\0';
        return 0;
    }
    float stack_pts[512];
    float* pts = (m <= 256) ? stack_pts : (float*)malloc((size_t)m * 2 * sizeof(float));
    if (!pts) {
        out_buf[0] = '\0';
        return 0;
    }
    for (int i = 0; i < m; ++i) {
        pts[i * 2 + 0] = (float)pts_i32[i * 2 + 0] * inv_scale + offset_x;
        pts[i * 2 + 1] = (float)pts_i32[i * 2 + 1] * inv_scale + offset_y;
    }

    double area2 = 0.0;
    for (int i = 0; i < m; ++i) {
        int j = (i + 1 < m) ? (i + 1) : 0;
        area2 += (double)pts[i * 2] * pts[j * 2 + 1] - (double)pts[j * 2] * pts[i * 2 + 1];
    }
    if ((area2 > 0.0 ? 1 : 0) != (clockwise ? 1 : 0)) {
        for (int i = 0; i < m / 2; ++i) {
            int k = m - 1 - i;
            float tx = pts[i * 2], ty = pts[i * 2 + 1];
            pts[i * 2] = pts[k * 2];
            pts[i * 2 + 1] = pts[k * 2 + 1];
            pts[k * 2] = tx;
            pts[k * 2 + 1] = ty;
        }
    }

    SvgWriter sw = { out_buf, 0, 0, 0 };
    int32_t cx, cy;

    if (m <= 4) {
        cx = q100(pts[0]);
        cy = q100(pts[1]);
        sw_cmd(&sw, 'M');
        sw_num(&sw, cx);
        sw_num(&sw, cy);
        for (int i = 1; i < m; ++i) {
            int32_t nx = q100(pts[i * 2]), ny = q100(pts[i * 2 + 1]);
            sw_cmd(&sw, 'l');
            sw_num(&sw, nx - cx);
            sw_num(&sw, ny - cy);
            cx = nx;
            cy = ny;
        }
        sw_cmd(&sw, 'z');
    } else {
        cx = q100(0.5f * (pts[(m - 1) * 2] + pts[0]));
        cy = q100(0.5f * (pts[(m - 1) * 2 + 1] + pts[1]));
        sw_cmd(&sw, 'M');
        sw_num(&sw, cx);
        sw_num(&sw, cy);
        for (int j = 0; j < m; ++j) {
            int pi = (j == 0) ? (m - 1) : (j - 1);
            int ni = (j + 1 < m) ? (j + 1) : 0;
            float px = pts[pi * 2], py = pts[pi * 2 + 1];
            float qx = pts[j * 2], qy = pts[j * 2 + 1];
            float nx = pts[ni * 2], ny = pts[ni * 2 + 1];
            float v1x = qx - px, v1y = qy - py;
            float v2x = nx - qx, v2y = ny - qy;
            float n1 = v1x * v1x + v1y * v1y;
            float n2 = v2x * v2x + v2y * v2y;
            int is_corner = 0;
            if (n1 > 1e-8f && n2 > 1e-8f) {
                if (v1x * v2x + v1y * v2y < 0.35f * sqrtf(n1 * n2)) is_corner = 1;
            }
            int32_t ctl_x = q100(qx), ctl_y = q100(qy);
            int32_t end_x = q100(0.5f * (qx + nx)), end_y = q100(0.5f * (qy + ny));
            if (is_corner) {
                sw_cmd(&sw, 'l');
                sw_num(&sw, ctl_x - cx);
                sw_num(&sw, ctl_y - cy);
                sw_num(&sw, end_x - ctl_x);
                sw_num(&sw, end_y - ctl_y);
            } else {
                sw_cmd(&sw, 'q');
                sw_num(&sw, ctl_x - cx);
                sw_num(&sw, ctl_y - cy);
                sw_num(&sw, end_x - cx);
                sw_num(&sw, end_y - cy);
            }
            cx = end_x;
            cy = end_y;
        }
        sw_cmd(&sw, 'z');
    }
    *sw.p = '\0';
    if (pts != stack_pts) free(pts);
    return (int)(sw.p - out_buf);
}
