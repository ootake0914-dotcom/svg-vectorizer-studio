# SVG Vectorizer Studio

[English](README.md) | **日本語**

高精細なラスター画像（写真・イラスト）を、色ごとの階層ベクターパス（`.svg`）へ変換するツールセットです。
**Real-ESRGAN 4倍 AI超解像**、**AVX2 + OpenMP 対応のネイティブC高速化コア**、エッジ保持バイラテラルフィルタ、K-Means減色クラスタリング、およびOpenCV輪郭抽出＋ベジェ曲線フィッティングを組み合わせ、境界の隙間や黒縁の潰れを抑えた緻密なSVGを生成します。

## 特徴

- **くっきりAI超解像（Real-ESRGAN 4倍 / ONNX Runtime）**: ぼやけた画像や低解像度イラストをベクター化前に4倍高精細化。初回実行時にモデル（`RealESRGAN_x4plus_anime_6B.pth`）を自動取得しONNXへ変換します。
- **ネイティブCコア高速化（`src/native_core.c`）**: Windows環境で AVX2 + OpenMP 最適化DLLを使用し、パレット割当・ノイズ除去・マスク膨張・ベジェパス生成を高速処理します（DLLがない環境ではPython標準モードに自動フォールバック）。
- **黒い縁（主線）の保護レイヤー**: 主線・暗色の輪郭線を最上位のベジェレイヤーとして保護しつつ、隣接する色領域の隙間を自動補正します。
- **日英バイリンガル デスクトップGUI（`src/svg_vectorizer_gui.py`）**: パラメータ調整・プリセット・ズーム/パン・元画像との切替比較に対応。右上のボタンで **日本語 / English** をリアルタイムに切り替えられます（初回はOS言語から自動判定）。
- **軽量圧縮・荒い画像の自動復元フィルタ**: 微小ノイズを足切りしてSVGサイズを削減するモードや、ノイズ除去＋エッジ引き締め前処理も搭載。
- **CLIツール（`src/vectorize_cli.py`）**: コマンドラインからの変換・自動化に対応。

## ベンチマーク比較（実写写真: 2000×1500px）

滑らかな空のグラデーション・雲・細かい波しぶきを含む実写写真で、`vtracer`（デフォルトのカラー・スプライン設定: `layer_difference=16`, `hierarchical=stacked`, `filter_speckle=4`）と比較した結果です。

| ツール | 処理時間 | パス数 | SVGサイズ | PSNR（高いほど忠実） | MAE（低いほど誤差小） |
| --- | ---: | ---: | ---: | ---: | ---: |
| `vtracer` (color spline) | 7.24秒 | 9,298 | 5,418 KB | 17.30 dB | 26.49 |
| **SVG Vectorizer Studio（標準）** | 5.52秒 | 75,378 | 19,242 KB | **34.39 dB** | **3.35** |
| **SVG Vectorizer Studio（軽量圧縮）** | **3.31秒** | 19,708 | **2,969 KB** | **33.17 dB (+15.87 dB)** | **3.44** |

### 全体比較
![全体比較](docs/images/benchmark_photo_full.png)

### 拡大比較（水平線・雲・波しぶき）
![拡大比較](docs/images/benchmark_photo_crop.png)

## クイックスタート

### 1. 依存パッケージのインストール

```bash
pip install -r requirements.txt
```

### 2. デスクトップGUIの起動

```bash
python src/svg_vectorizer_gui.py
```

Windowsでは `SVG_Vectorizer_Studio.bat`（コンソール非表示で起動する場合は `SVG_Vectorizer_Studio.vbs`）からも起動できます。

### 3. コマンドライン（CLI）での変換

```bash
# 基本変換
python src/vectorize_cli.py input.jpg -o output.svg -k 96

# Real-ESRGAN 4倍AI超解像＋軽量圧縮モード
python src/vectorize_cli.py input.png -o output.svg --ai --compress
```

## 注意事項

- 学習済みモデル（`models/*.pth`, `models/*.onnx`）は容量が大きいためリポジトリには含めていません。AI機能を使う初回実行時に自動でダウンロード・変換されます。
- WindowsでネイティブCコア（`native_core_v6.dll`）を再ビルドする場合は Visual Studio Build Tools（MSVC `cl.exe`）が必要です。

## ライセンス

[MIT License](LICENSE)

### サードパーティ・クレジット

- **Real-ESRGAN**（`RealESRGAN_x4plus_anime_6B`、初回実行時に自動取得）: Copyright (c) 2021, Xintao Wang — [BSD 3-Clause License](https://github.com/xinntao/Real-ESRGAN/blob/master/LICENSE)
