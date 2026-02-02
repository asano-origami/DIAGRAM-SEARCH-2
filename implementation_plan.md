# 図面形状検索システム MVP 開発計画 (Revised)

## プロジェクト概要
建築図面の形状検索システム（MVP）を開発します。ユーザーができるだけ早くプロトタイプを確認できるよう、また実行環境（Windows）の制約（Node.js未インストールの可能性）を考慮し、**Streamlit** を採用したAll-in-One構成で構築します。

## 技術スタック選定
*   **App Framework:** Streamlit
    *   理由: Node.jsが不要で、Frontend/BackendをPython単一言語で完結できるため。ユーザー推奨のMVP構成。
*   **AI/ML:**
    *   Feature Extractor: OpenAI CLIP (または ResNet)
    *   Vector Search: FAISS
*   **Data Processing:**
    *   `pymupdf` (Fitz): PDFから画像への変換（Windows互換性重視）
    *   Custom Tiling Logic: グリッド分割処理

## ディレクトリ構成
```
/
├── app.py             # Streamlit Entry Point
├── src/               # Core Logic
│   ├── __init__.py
│   ├── processor.py   # PDF -> Images, Tiling
│   ├── model.py       # CLIP Model Wrapper
│   └── search.py      # FAISS Index Handler
├── data/              # Storage
│   ├── uploads/       # Uploaded PDFs
│   ├── images/        # Extracted Tiles
│   └── index/         # FAISS Index file
├── requirements.txt
└── implementation_plan.md
```

## 開発ステップ

### Phase 1: 環境再構築
1.  Streamlitのインストール。
2.  ディレクトリ構成の変更（Frontend/Backend分離の廃止）。

### Phase 2: コアロジック実装
1.  **PDF Processor**: アップロードされたPDFをページごとの画像に変換し、さらにタイル状に切り出す。
2.  **Model**: CLIPモデルをロードし、画像からEmbeddingを生成する。
3.  **Indexing**: タイル画像のEmbeddingをFAISSに追加し、メタデータ（ファイル名、ページ、位置）を保存する。

### Phase 3: UI実装 (Streamlit)
1.  **Sidebar**: 設定（モデル選択など）、インデックス再構築ボタン。
2.  **Main Area**:
    *   File Uploader (Target PDF & Query Image)
    *   Search Interface (Drag & Drop)
    *   Results Grid (類似画像の表示)

### Phase 4: 動作確認
1.  サンプル図面で検索精度を確認。
