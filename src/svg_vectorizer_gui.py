import locale
import os
import sys
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
from PIL import Image, ImageTk

# 同一ディレクトリのモジュールを確実にインポートできるようにパスを追加
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from native_core import get_native_lib
from vectorize_cli import load_image_unicode, vectorize_bgr_to_svg

I18N = {
    "en": {
        "title": "SVG Vectorizer Studio Pro — Real-ESRGAN AI Upscaling & Vectorization",
        "lang_btn": "日本語",
        "sec_load": "1. Load Image",
        "btn_load": "Select Image File (JPG / PNG / WebP)",
        "sec_params": "2. Vectorization & Line Art Parameters",
        "lbl_k": "Color Precision (Clusters)",
        "lbl_smooth": "Denoise & Edge-Preserving Smoothing",
        "lbl_eps": "Bezier Curve Detail (Lower = Finer)",
        "lbl_min_area": "Min Detail Area (Noise Filter)",
        "lbl_stroke": "Line Art / Dark Edge Strength",
        "chk_ai": "✨ AI Super-Resolution (Real-ESRGAN 4x)",
        "chk_preserve": "Protect dark line art as top Bezier layer",
        "chk_compress": "📦 Lightweight compression (prune tiny details)",
        "chk_restore": "Auto-restore rough images (denoise + sharpen)",
        "preset_illust": "Illust / Line",
        "preset_hq": "Ultra Detail",
        "preset_flat": "Flat (32 col)",
        "sec_run": "3. Convert & Export",
        "btn_run": "Run Vectorization",
        "btn_save": "Save SVG File (.svg)",
        "c_on": "⚡ C-Core (AVX2+OpenMP) Active",
        "c_off": "Python Standard Mode",
        "status_ready": "Ready ({c_status}) — Please select an image",
        "status_preset": "Preset applied: Colors={k} / Line={stroke}",
        "status_loaded": "Loaded: {name} ({w}×{h}px)",
        "status_running_ai": "✨ Running Real-ESRGAN 4x upscaling & vectorization...",
        "status_running": "Running K-Means & Bezier layer extraction...",
        "status_done": "Done! Total paths: {paths:,} / Size: {size:,.0f} KB",
        "status_saved": "Saved: {name}",
        "view_default": "Preview",
        "view_original": "Showing: Original Image",
        "view_vector": "Showing: Vectorized Result{ai_tag}",
        "view_loaded": "Original: {name} ({w}×{h}px)",
        "ai_tag": " + AI",
        "btn_reset": "Reset View (Fit)",
        "btn_compare": "Compare Original",
        "dlg_open_title": "Select Image",
        "dlg_img_files": "Image Files",
        "dlg_all_files": "All Files",
        "dlg_save_title": "Save SVG",
        "err_title": "Error",
        "err_load": "Failed to load image.",
        "err_conv_title": "Conversion Error",
        "info_title": "Info",
        "info_no_img": "Please select an image file first.",
    },
    "ja": {
        "title": "SVG Vectorizer Studio Pro — くっきりAI (Real-ESRGAN) ＆高精細ベクター変換",
        "lang_btn": "English",
        "sec_load": "1. 画像の読み込み",
        "btn_load": "画像ファイルを選択 (JPG / PNG / WebP)",
        "sec_params": "2. ベクター化＆黒縁パラメータ",
        "lbl_k": "色数・階層精度 (Color Precision)",
        "lbl_smooth": "ノイズ除去・エッジ保持スムージング",
        "lbl_eps": "ベジェ曲線の細かさ (小さいほど緻密・滑らか)",
        "lbl_min_area": "最小ディテール面積 (微小ノイズ除去)",
        "lbl_stroke": "黒い縁（主線・輪郭線）の保持強度",
        "chk_ai": "✨ くっきりAI超解像 (Real-ESRGAN 4倍高精細化)",
        "chk_preserve": "黒い縁（主線）を最上位ベジェレイヤーとして保護",
        "chk_compress": "📦 大容量の軽量圧縮フィルタ (微小ノイズ足切り＋点数削減)",
        "chk_restore": "荒い画像の自動復元 (ノイズ除去＋黒縁引き締め)",
        "preset_illust": "イラスト/黒縁",
        "preset_hq": "超精密カラー",
        "preset_flat": "フラット(32色)",
        "sec_run": "3. 変換と保存",
        "btn_run": "ベクター変換を実行",
        "btn_save": "SVGファイルを保存 (.svg)",
        "c_on": "⚡ C-Core (AVX2+OpenMP) 有効",
        "c_off": "Python標準モード",
        "status_ready": "準備完了 ({c_status}) — 画像を選択してください",
        "status_preset": "プリセット適用: 色数={k} / 黒縁強度={stroke}",
        "status_loaded": "読み込み完了: {name} ({w}×{h}px)",
        "status_running_ai": "✨ くっきりAI (Real-ESRGAN) 4倍超解像＆高精細ベクター変換を実行中...",
        "status_running": "高精細K-Means＆黒縁ベジェレイヤー抽出を実行中...",
        "status_done": "変換完了！ 総パス数: {paths:,} / サイズ: {size:,.0f} KB",
        "status_saved": "保存完了: {name}",
        "view_default": "プレビュー表示",
        "view_original": "表示中: 元画像 (Original)",
        "view_vector": "表示中: ベクター変換結果 (Vector + 黒縁保護{ai_tag})",
        "view_loaded": "元画像: {name} ({w}×{h}px)",
        "ai_tag": " + くっきりAI",
        "btn_reset": "表示リセット (Fit)",
        "btn_compare": "元画像と切替比較",
        "dlg_open_title": "画像を選択",
        "dlg_img_files": "画像ファイル",
        "dlg_all_files": "すべてのファイル",
        "dlg_save_title": "SVGを保存",
        "err_title": "エラー",
        "err_load": "画像の読み込みに失敗しました。",
        "err_conv_title": "変換エラー",
        "info_title": "お知らせ",
        "info_no_img": "先に画像ファイルを選択してください。",
    },
}


def detect_initial_lang() -> str:
    """OSのロケールから初期表示言語を自動判定する（日本語環境なら 'ja'、それ以外は 'en'）。"""
    try:
        loc = locale.getlocale()[0] or locale.getdefaultlocale()[0] or ""
        if loc.lower().startswith("ja"):
            return "ja"
    except Exception:
        pass
    return "en"


class SVGVectorizerApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.lang = detect_initial_lang()
        self.has_native = get_native_lib() is not None
        self.last_ai_used = False
        self.last_paths = 0
        self.last_size_kb = 0.0

        self.root.geometry("1180x820")
        self.root.configure(bg="#181824")
        ico_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app_icon.ico")
        if os.path.exists(ico_path):
            try:
                self.root.iconbitmap(ico_path)
            except Exception:
                pass

        self.img_bgr = None
        self.vectorized_bgr = None
        self.img_path = None
        self.svg_content = None
        self.preview_photo = None
        self._current_pil = None
        self.is_processing = False
        self.showing_original = False

        # ズーム・パン制御用ステート
        self.zoom_factor = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self._drag_start_x = 0
        self._drag_start_y = 0

        self._build_ui()
        self._apply_language()

    def _t(self, key: str, **kwargs) -> str:
        text = I18N[self.lang][key]
        return text.format(**kwargs) if kwargs else text

    def toggle_language(self):
        self.lang = "en" if self.lang == "ja" else "ja"
        self._apply_language()

    def _build_ui(self):
        font_family = "Meiryo UI" if sys.platform == "win32" else "Sans"
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background="#181824")
        style.configure("Panel.TFrame", background="#222233")
        style.configure("Toolbar.TFrame", background="#1e1e2e")
        style.configure("TLabel", background="#222233", foreground="#ececf4", font=(font_family, 9))
        style.configure("Header.TLabel", background="#222233", foreground="#ffb86c", font=(font_family, 11, "bold"))
        style.configure(
            "TCheckbutton",
            background="#222233",
            foreground="#ececf4",
            font=(font_family, 9, "bold"),
        )
        style.map("TCheckbutton", background=[("active", "#2e344e")])

        # 左側コントロールパネル
        ctrl = ttk.Frame(self.root, style="Panel.TFrame", padding=16, width=360)
        ctrl.pack(side=tk.LEFT, fill=tk.Y, padx=(12, 6), pady=12)
        ctrl.pack_propagate(False)

        # ヘッダー（セクション1 + 言語切替ボタン）
        load_hdr = ttk.Frame(ctrl, style="Panel.TFrame")
        load_hdr.pack(fill=tk.X, pady=(0, 6))
        self.lbl_sec_load = ttk.Label(load_hdr, style="Header.TLabel")
        self.lbl_sec_load.pack(side=tk.LEFT)
        self.btn_lang = tk.Button(
            load_hdr,
            bg="#2e344e",
            fg="#7aa2f7",
            activebackground="#414868",
            activeforeground="#ffffff",
            relief="flat",
            font=(font_family, 8, "bold"),
            padx=8,
            pady=2,
            cursor="hand2",
            command=self.toggle_language,
        )
        self.btn_lang.pack(side=tk.RIGHT)

        self.btn_load = tk.Button(
            ctrl,
            bg="#3b4261",
            fg="#ffffff",
            activebackground="#4e5780",
            activeforeground="#ffffff",
            relief="flat",
            font=(font_family, 10, "bold"),
            pady=8,
            cursor="hand2",
            command=self.load_image,
        )
        self.btn_load.pack(fill=tk.X, pady=(0, 14))

        self.lbl_sec_params = ttk.Label(ctrl, style="Header.TLabel")
        self.lbl_sec_params.pack(anchor="w", pady=(0, 6))

        self.k_var = tk.IntVar(value=96)
        self.k_title_lbl, self.k_lbl = self._add_slider(ctrl, self.k_var, 16, 128, is_int=True)

        self.smooth_var = tk.IntVar(value=5)
        self.smooth_title_lbl, self.smooth_lbl = self._add_slider(ctrl, self.smooth_var, 0, 15, is_int=True)

        self.eps_var = tk.DoubleVar(value=0.35)
        self.eps_title_lbl, self.eps_lbl = self._add_slider(ctrl, self.eps_var, 0.15, 1.50, is_int=False)

        self.min_area_var = tk.DoubleVar(value=0.8)
        self.min_area_title_lbl, self.min_area_lbl = self._add_slider(ctrl, self.min_area_var, 0.2, 12.0, is_int=False)

        self.stroke_var = tk.DoubleVar(value=1.00)
        self.stroke_title_lbl, self.stroke_lbl = self._add_slider(ctrl, self.stroke_var, 0.0, 2.00, is_int=False)

        self.use_ai_var = tk.BooleanVar(value=True)
        self.chk_ai = ttk.Checkbutton(ctrl, variable=self.use_ai_var)
        self.chk_ai.pack(anchor="w", pady=(2, 2))

        self.preserve_lines_var = tk.BooleanVar(value=True)
        self.chk_preserve = ttk.Checkbutton(ctrl, variable=self.preserve_lines_var)
        self.chk_preserve.pack(anchor="w", pady=(0, 2))

        self.compress_mode_var = tk.BooleanVar(value=False)
        self.chk_compress = ttk.Checkbutton(ctrl, variable=self.compress_mode_var)
        self.chk_compress.pack(anchor="w", pady=(0, 2))

        self.restore_rough_var = tk.BooleanVar(value=False)
        self.chk_restore = ttk.Checkbutton(ctrl, variable=self.restore_rough_var)
        self.chk_restore.pack(anchor="w", pady=(0, 5))

        # プリセットボタン群
        preset_frame = ttk.Frame(ctrl, style="Panel.TFrame")
        preset_frame.pack(fill=tk.X, pady=(2, 10))
        self.btn_preset_illust = tk.Button(
            preset_frame,
            bg="#414868",
            fg="#ff9e64",
            relief="flat",
            font=(font_family, 8, "bold"),
            cursor="hand2",
            command=lambda: self.apply_preset(96, 5, 0.35, 0.8, 1.00, True),
        )
        self.btn_preset_illust.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 2), ipady=3)
        self.btn_preset_hq = tk.Button(
            preset_frame,
            bg="#2e344e",
            fg="#d8dee9",
            relief="flat",
            font=(font_family, 8),
            cursor="hand2",
            command=lambda: self.apply_preset(112, 3, 0.25, 0.5, 0.85, True),
        )
        self.btn_preset_hq.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(2, 2), ipady=3)
        self.btn_preset_flat = tk.Button(
            preset_frame,
            bg="#2e344e",
            fg="#d8dee9",
            relief="flat",
            font=(font_family, 8),
            cursor="hand2",
            command=lambda: self.apply_preset(32, 9, 0.75, 2.5, 1.15, True),
        )
        self.btn_preset_flat.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(2, 0), ipady=3)

        self.lbl_sec_run = ttk.Label(ctrl, style="Header.TLabel")
        self.lbl_sec_run.pack(anchor="w", pady=(2, 6))

        self.btn_run = tk.Button(
            ctrl,
            bg="#ff7b29",
            fg="#ffffff",
            activebackground="#ff944d",
            activeforeground="#ffffff",
            relief="flat",
            font=(font_family, 11, "bold"),
            pady=9,
            cursor="hand2",
            command=self.start_vectorize,
        )
        self.btn_run.pack(fill=tk.X, pady=(0, 8))

        self.btn_save = tk.Button(
            ctrl,
            bg="#2ac3de",
            fg="#121521",
            activebackground="#56d4eb",
            activeforeground="#121521",
            relief="flat",
            font=(font_family, 10, "bold"),
            pady=8,
            cursor="hand2",
            state=tk.DISABLED,
            command=self.save_svg,
        )
        self.btn_save.pack(fill=tk.X)

        self.progress = ttk.Progressbar(ctrl, mode="determinate", maximum=100)
        self.progress.pack(fill=tk.X, pady=(14, 6))

        self.status_label = ttk.Label(ctrl, wraplength=320)
        self.status_label.pack(anchor="w")

        # 右側プレビュー領域（ツールバー＋ズーム対応キャンバス）
        right = ttk.Frame(self.root, style="TFrame", padding=(6, 12, 12, 12))
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        toolbar = ttk.Frame(right, style="Toolbar.TFrame", padding=(10, 6))
        toolbar.pack(fill=tk.X, pady=(0, 6))

        self.view_mode_lbl = ttk.Label(
            toolbar, background="#1e1e2e", foreground="#a9b1d6", font=(font_family, 9, "bold")
        )
        self.view_mode_lbl.pack(side=tk.LEFT)

        self.btn_reset = tk.Button(
            toolbar,
            bg="#2e344e",
            fg="#ececf4",
            relief="flat",
            font=(font_family, 8),
            padx=8,
            cursor="hand2",
            command=self.reset_zoom,
        )
        self.btn_reset.pack(side=tk.RIGHT, padx=(6, 0))

        self.btn_compare = tk.Button(
            toolbar,
            bg="#3b4261",
            fg="#ffffff",
            relief="flat",
            font=(font_family, 8, "bold"),
            padx=10,
            cursor="hand2",
            state=tk.DISABLED,
            command=self.toggle_compare,
        )
        self.btn_compare.pack(side=tk.RIGHT, padx=(6, 0))

        self.zoom_lbl = ttk.Label(toolbar, text="Zoom: 100%", background="#1e1e2e", foreground="#7aa2f7")
        self.zoom_lbl.pack(side=tk.RIGHT, padx=(0, 10))

        self.canvas = tk.Canvas(right, bg="#11111a", highlightthickness=1, highlightbackground="#2e344e")
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", lambda e: self._redraw_preview())
        self.canvas.bind("<MouseWheel>", self._on_mousewheel)
        self.canvas.bind("<ButtonPress-1>", self._on_drag_start)
        self.canvas.bind("<B1-Motion>", self._on_drag_move)

    def _apply_language(self):
        self.root.title(self._t("title"))
        self.btn_lang.config(text=self._t("lang_btn"))
        self.lbl_sec_load.config(text=self._t("sec_load"))
        self.btn_load.config(text=self._t("btn_load"))
        self.lbl_sec_params.config(text=self._t("sec_params"))
        self.k_title_lbl.config(text=self._t("lbl_k"))
        self.smooth_title_lbl.config(text=self._t("lbl_smooth"))
        self.eps_title_lbl.config(text=self._t("lbl_eps"))
        self.min_area_title_lbl.config(text=self._t("lbl_min_area"))
        self.stroke_title_lbl.config(text=self._t("lbl_stroke"))
        self.chk_ai.config(text=self._t("chk_ai"))
        self.chk_preserve.config(text=self._t("chk_preserve"))
        self.chk_compress.config(text=self._t("chk_compress"))
        self.chk_restore.config(text=self._t("chk_restore"))
        self.btn_preset_illust.config(text=self._t("preset_illust"))
        self.btn_preset_hq.config(text=self._t("preset_hq"))
        self.btn_preset_flat.config(text=self._t("preset_flat"))
        self.lbl_sec_run.config(text=self._t("sec_run"))
        self.btn_run.config(text=self._t("btn_run"))
        self.btn_save.config(text=self._t("btn_save"))
        self.btn_reset.config(text=self._t("btn_reset"))
        self.btn_compare.config(text=self._t("btn_compare"))

        # 状態に応じたステータスとビューラベルを更新
        if self.is_processing:
            key = "status_running_ai" if self.use_ai_var.get() else "status_running"
            self.status_label.config(text=self._t(key))
        elif self.vectorized_bgr is not None:
            self.status_label.config(
                text=self._t("status_done", paths=self.last_paths, size=self.last_size_kb)
            )
            if self.showing_original:
                self.view_mode_lbl.config(text=self._t("view_original"), foreground="#f7768e")
            else:
                ai_tag = self._t("ai_tag") if self.last_ai_used else ""
                self.view_mode_lbl.config(text=self._t("view_vector", ai_tag=ai_tag), foreground="#9ece6a")
        elif self.img_bgr is not None and self.img_path:
            h, w, _ = self.img_bgr.shape
            name = os.path.basename(self.img_path)
            self.view_mode_lbl.config(text=self._t("view_loaded", name=name, w=w, h=h), foreground="#a9b1d6")
            self.status_label.config(text=self._t("status_loaded", name=name, w=w, h=h))
        else:
            c_status = self._t("c_on") if self.has_native else self._t("c_off")
            self.view_mode_lbl.config(text=self._t("view_default"), foreground="#a9b1d6")
            self.status_label.config(text=self._t("status_ready", c_status=c_status))

    def _add_slider(self, parent, var, vmin, vmax, is_int=True):
        frame = ttk.Frame(parent, style="Panel.TFrame")
        frame.pack(fill=tk.X, pady=(0, 8))
        top = ttk.Frame(frame, style="Panel.TFrame")
        top.pack(fill=tk.X)
        title_lbl = ttk.Label(top)
        title_lbl.pack(side=tk.LEFT)
        val_lbl = ttk.Label(top, text=str(var.get()))
        val_lbl.pack(side=tk.RIGHT)

        def on_change(val):
            v = int(float(val)) if is_int else round(float(val), 2)
            var.set(v)
            val_lbl.config(text=str(v))

        scale = ttk.Scale(frame, from_=vmin, to=vmax, orient=tk.HORIZONTAL, variable=var, command=on_change)
        scale.pack(fill=tk.X, pady=(3, 0))
        return title_lbl, val_lbl

    def apply_preset(self, k, smooth, eps, min_area, stroke, preserve=True):
        self.k_var.set(k)
        self.k_lbl.config(text=str(k))
        self.smooth_var.set(smooth)
        self.smooth_lbl.config(text=str(smooth))
        self.eps_var.set(eps)
        self.eps_lbl.config(text=str(eps))
        self.min_area_var.set(min_area)
        self.min_area_lbl.config(text=str(min_area))
        self.stroke_var.set(stroke)
        self.stroke_lbl.config(text=str(stroke))
        self.preserve_lines_var.set(preserve)
        self.status_label.config(text=self._t("status_preset", k=k, stroke=stroke))

    def reset_zoom(self):
        self.zoom_factor = 1.0
        self.pan_x = 0.0
        self.pan_y = 0.0
        self.zoom_lbl.config(text="Zoom: 100%")
        self._redraw_preview()

    def _on_mousewheel(self, event):
        if self._current_pil is None:
            return
        factor = 1.15 if event.delta > 0 else (1.0 / 1.15)
        self.zoom_factor = max(0.25, min(8.0, self.zoom_factor * factor))
        self.zoom_lbl.config(text=f"Zoom: {int(round(self.zoom_factor * 100))}%")
        self._redraw_preview()

    def _on_drag_start(self, event):
        self._drag_start_x = event.x
        self._drag_start_y = event.y

    def _on_drag_move(self, event):
        if self._current_pil is None:
            return
        dx = event.x - self._drag_start_x
        dy = event.y - self._drag_start_y
        self._drag_start_x = event.x
        self._drag_start_y = event.y
        self.pan_x += dx
        self.pan_y += dy
        self._redraw_preview()

    def toggle_compare(self):
        if self.img_bgr is None or self.vectorized_bgr is None:
            return
        self.showing_original = not self.showing_original
        if self.showing_original:
            self.view_mode_lbl.config(text=self._t("view_original"), foreground="#f7768e")
            self._update_preview_from_bgr(self.img_bgr)
        else:
            ai_tag = self._t("ai_tag") if self.last_ai_used else ""
            self.view_mode_lbl.config(text=self._t("view_vector", ai_tag=ai_tag), foreground="#9ece6a")
            self._update_preview_from_bgr(self.vectorized_bgr)

    def load_image(self):
        path = filedialog.askopenfilename(
            title=self._t("dlg_open_title"),
            filetypes=[
                (self._t("dlg_img_files"), "*.jpg *.jpeg *.png *.webp *.bmp"),
                (self._t("dlg_all_files"), "*.*"),
            ],
        )
        if not path:
            return
        img = load_image_unicode(path)
        if img is None:
            messagebox.showerror(self._t("err_title"), self._t("err_load"))
            return
        self.img_path = path
        self.img_bgr = img
        self.vectorized_bgr = None
        self.svg_content = None
        self.showing_original = False
        self.btn_save.config(state=tk.DISABLED)
        self.btn_compare.config(state=tk.DISABLED)
        self.reset_zoom()
        h, w, _ = img.shape
        name = os.path.basename(path)
        self.view_mode_lbl.config(text=self._t("view_loaded", name=name, w=w, h=h), foreground="#a9b1d6")
        self.status_label.config(text=self._t("status_loaded", name=name, w=w, h=h))
        self._update_preview_from_bgr(img)

    def _update_preview_from_bgr(self, bgr_img):
        rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        self._current_pil = Image.fromarray(rgb)
        self._redraw_preview()

    def _redraw_preview(self):
        if self._current_pil is None:
            return
        cw = max(100, self.canvas.winfo_width())
        ch = max(100, self.canvas.winfo_height())
        iw, ih = self._current_pil.size
        base_scale = min((cw - 20) / iw, (ch - 20) / ih)
        scale = base_scale * self.zoom_factor
        nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
        resample_mode = Image.Resampling.LANCZOS if scale < 2.0 else Image.Resampling.BILINEAR
        resized = self._current_pil.resize((nw, nh), resample_mode)
        self.preview_photo = ImageTk.PhotoImage(resized)
        self.canvas.delete("all")
        cx = int(cw // 2 + self.pan_x)
        cy = int(ch // 2 + self.pan_y)
        self.canvas.create_image(cx, cy, image=self.preview_photo, anchor=tk.CENTER)

    def start_vectorize(self):
        if self.img_bgr is None:
            messagebox.showinfo(self._t("info_title"), self._t("info_no_img"))
            return
        if self.is_processing:
            return
        self.is_processing = True
        self.btn_run.config(state=tk.DISABLED)
        self.btn_save.config(state=tk.DISABLED)
        self.btn_compare.config(state=tk.DISABLED)
        self.progress["value"] = 5
        key = "status_running_ai" if self.use_ai_var.get() else "status_running"
        self.status_label.config(text=self._t(key))
        threading.Thread(target=self._vectorize_worker, daemon=True).start()

    def _vectorize_worker(self):
        try:
            use_ai_flag = bool(self.use_ai_var.get())
            compress_flag = bool(self.compress_mode_var.get())
            svg_str, preview_bgr, total_paths = vectorize_bgr_to_svg(
                self.img_bgr,
                k_colors=int(self.k_var.get()),
                smooth_d=int(self.smooth_var.get()),
                eps_base=float(self.eps_var.get()),
                min_area_base=float(self.min_area_var.get()),
                stroke_base=float(self.stroke_var.get()),
                preserve_lines=bool(self.preserve_lines_var.get()),
                restore_rough=bool(self.restore_rough_var.get()),
                use_ai=use_ai_flag,
                compress_mode=compress_flag,
                progress_callback=lambda p: self.root.after(0, lambda val=p: self.progress.configure(value=val)),
            )
            self.svg_content = svg_str
            self.vectorized_bgr = preview_bgr
            self.showing_original = False
            self.last_ai_used = use_ai_flag
            self.last_paths = total_paths
            self.last_size_kb = len(self.svg_content.encode("utf-8")) / 1024

            def on_done():
                self.progress["value"] = 100
                ai_tag = self._t("ai_tag") if use_ai_flag else ""
                self.view_mode_lbl.config(
                    text=self._t("view_vector", ai_tag=ai_tag), foreground="#9ece6a"
                )
                self._update_preview_from_bgr(preview_bgr)
                self.btn_run.config(state=tk.NORMAL)
                self.btn_save.config(state=tk.NORMAL)
                self.btn_compare.config(state=tk.NORMAL)
                self.is_processing = False
                self.status_label.config(
                    text=self._t("status_done", paths=total_paths, size=self.last_size_kb)
                )

            self.root.after(0, on_done)

        except Exception as e:
            err_msg = str(e)

            def on_err():
                self.btn_run.config(state=tk.NORMAL)
                self.is_processing = False
                messagebox.showerror(self._t("err_conv_title"), err_msg)

            self.root.after(0, on_err)

    def save_svg(self):
        if not self.svg_content:
            return
        default_name = "vectorized.svg"
        if self.img_path:
            base = os.path.splitext(os.path.basename(self.img_path))[0]
            default_name = f"{base}_vector.svg"
        out_path = filedialog.asksaveasfilename(
            title=self._t("dlg_save_title"),
            initialfile=default_name,
            defaultextension=".svg",
            filetypes=[("SVG Vector Graphic", "*.svg")],
        )
        if out_path:
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(self.svg_content)
            self.status_label.config(text=self._t("status_saved", name=os.path.basename(out_path)))


if __name__ == "__main__":
    root = tk.Tk()
    app = SVGVectorizerApp(root)
    root.mainloop()
