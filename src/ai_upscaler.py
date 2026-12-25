import math
import os
import urllib.request
import cv2
import numpy as np
import onnxruntime as ort

MODEL_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth"
_BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PTH_PATH = os.path.join(_BASE_DIR, "models", "RealESRGAN_x4plus_anime_6B.pth")
DEFAULT_ONNX_PATH = os.path.join(_BASE_DIR, "models", "RealESRGAN_x4plus_anime_6B.onnx")

_ORT_SESSION = None
_LAST_IMG_KEY = None
_LAST_UPSCALED_BGR = None


def _export_pth_to_onnx(pth_path: str, onnx_path: str):
    """
    初回のみ PyTorch を遅延インポートして RealESRGAN_x4plus_anime_6B.pth を
    ONNX Runtime C++ エンジン用の .onnx グラフへエクスポートする。
    """
    import torch
    from torch import nn
    from torch.nn import functional as F

    class ResidualDenseBlock(nn.Module):
        def __init__(self, num_feat: int = 64, num_grow_ch: int = 32):
            super().__init__()
            self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
            self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
            self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
            self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
            self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x1 = self.lrelu(self.conv1(x))
            x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
            x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
            x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
            x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
            return x5 * 0.2 + x

    class RRDB(nn.Module):
        def __init__(self, num_feat: int = 64, num_grow_ch: int = 32):
            super().__init__()
            self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
            self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
            self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.rdb1(x)
            out = self.rdb2(out)
            out = self.rdb3(out)
            return out * 0.2 + x

    class RRDBNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv_first = nn.Conv2d(3, 64, 3, 1, 1)
            self.body = nn.ModuleList([RRDB(64, 32) for _ in range(6)])
            self.conv_body = nn.Conv2d(64, 64, 3, 1, 1)
            self.conv_up1 = nn.Conv2d(64, 64, 3, 1, 1)
            self.conv_up2 = nn.Conv2d(64, 64, 3, 1, 1)
            self.conv_hr = nn.Conv2d(64, 64, 3, 1, 1)
            self.conv_last = nn.Conv2d(64, 3, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            feat = self.conv_first(x)
            body_feat = feat
            for block in self.body:
                body_feat = block(body_feat)
            feat = feat + self.conv_body(body_feat)
            feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
            feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
            return self.conv_last(self.lrelu(self.conv_hr(feat)))

    os.makedirs(os.path.dirname(pth_path), exist_ok=True)
    if not os.path.exists(pth_path):
        urllib.request.urlretrieve(MODEL_URL, pth_path)

    model = RRDBNet()
    state_dict = torch.load(pth_path, map_location="cpu", weights_only=True)
    params = state_dict.get("params_ema", state_dict.get("params", state_dict))
    model.load_state_dict(params, strict=True)
    model.eval()

    dummy = torch.zeros(1, 3, 64, 64)
    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {2: "h", 3: "w"}, "output": {2: "oh", 3: "ow"}},
        opset_version=17,
        dynamo=False,
    )


def get_ort_session(onnx_path: str = DEFAULT_ONNX_PATH) -> ort.InferenceSession:
    """
    ONNX Runtime C++ 推論セッション（全グラフ最適化＋マルチスレッドAVX2有効）を取得・キャッシュする。
    """
    global _ORT_SESSION
    if _ORT_SESSION is not None:
        return _ORT_SESSION

    if not os.path.exists(onnx_path):
        _export_pth_to_onnx(DEFAULT_PTH_PATH, onnx_path)

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = os.cpu_count() or 4
    opts.enable_mem_pattern = False
    opts.enable_cpu_mem_arena = False

    available = ort.get_available_providers()
    providers = []
    for p in ("CUDAExecutionProvider", "DmlExecutionProvider", "CPUExecutionProvider"):
        if p in available:
            providers.append(p)

    _ORT_SESSION = ort.InferenceSession(onnx_path, sess_options=opts, providers=providers)
    return _ORT_SESSION


def upscale_anime_realesrgan_x4(
    img_bgr: np.ndarray,
    tile_size: int = 200,
    tile_pad: int = 10,
    progress_callback=None,
) -> np.ndarray:
    """
    ONNX Runtime C++ エンジンを用いて RealESRGAN_x4plus_anime_6B の4倍超解像・ノイズ除去を高速実行する。
    同一画像に対する再実行時はメモリキャッシュから 0秒 で返す。
    """
    global _LAST_IMG_KEY, _LAST_UPSCALED_BGR
    img_key = (
        img_bgr.shape,
        int(img_bgr.sum()),
        bytes(img_bgr[:: max(1, img_bgr.shape[0] // 8), :: max(1, img_bgr.shape[1] // 8)].data),
    )
    if _LAST_IMG_KEY == img_key and _LAST_UPSCALED_BGR is not None:
        if progress_callback:
            progress_callback(1, 1)
        return _LAST_UPSCALED_BGR.copy()

    sess = get_ort_session()
    scale = 4
    h, w, _ = img_bgr.shape

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    chw = np.ascontiguousarray(np.transpose(img_rgb, (2, 0, 1))[None, ...], dtype=np.float32)

    tiles_x = math.ceil(w / tile_size)
    tiles_y = math.ceil(h / tile_size)
    total_tiles = tiles_x * tiles_y

    output = np.empty((3, h * scale, w * scale), dtype=np.float32)
    tile_idx = 0

    for y in range(tiles_y):
        for x in range(tiles_x):
            ofs_x = x * tile_size
            ofs_y = y * tile_size
            in_start_x = ofs_x
            in_end_x = min(ofs_x + tile_size, w)
            in_start_y = ofs_y
            in_end_y = min(ofs_y + tile_size, h)

            pad_start_x = max(in_start_x - tile_pad, 0)
            pad_end_x = min(in_end_x + tile_pad, w)
            pad_start_y = max(in_start_y - tile_pad, 0)
            pad_end_y = min(in_end_y + tile_pad, h)

            in_tile = np.ascontiguousarray(chw[:, :, pad_start_y:pad_end_y, pad_start_x:pad_end_x])
            out_tile = sess.run(["output"], {"input": in_tile})[0][0]

            out_start_x = in_start_x * scale
            out_end_x = in_end_x * scale
            out_start_y = in_start_y * scale
            out_end_y = in_end_y * scale

            crop_start_x = (in_start_x - pad_start_x) * scale
            crop_end_x = crop_start_x + (in_end_x - in_start_x) * scale
            crop_start_y = (in_start_y - pad_start_y) * scale
            crop_end_y = crop_start_y + (in_end_y - in_start_y) * scale

            output[:, out_start_y:out_end_y, out_start_x:out_end_x] = out_tile[
                :, crop_start_y:crop_end_y, crop_start_x:crop_end_x
            ]

            tile_idx += 1
            if progress_callback:
                progress_callback(tile_idx, total_tiles)

    out_rgb = np.clip(np.transpose(output, (1, 2, 0)) * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
    res_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
    _LAST_IMG_KEY = img_key
    _LAST_UPSCALED_BGR = res_bgr
    return res_bgr.copy()
