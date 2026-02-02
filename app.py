import streamlit as st
import os
import numpy as np
from PIL import Image
import time
import shutil

from src.processor import process_pdf
from src.model import FeatureExtractor
from src.search import Indexer

# Configuration
DATA_DIR = os.path.abspath("data")
UPLOAD_DIR = os.path.join(DATA_DIR, "uploads")
IMAGES_DIR = os.path.join(DATA_DIR, "images")
INDEX_DIR = os.path.join(DATA_DIR, "index")

# Ensure dirs
for d in [UPLOAD_DIR, IMAGES_DIR, INDEX_DIR]:
    os.makedirs(d, exist_ok=True)

# Page Config
st.set_page_config(
    page_title="図面形状検索システム",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Look & Feel
st.markdown("""
<style>
    /* Import Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+JP:wght@300;400;500;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Noto Sans JP', sans-serif;
        color: #334155;
    }
    
    /* Background */
    .stApp {
        background: #F1F5F9;
    }

    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
        box-shadow: 2px 0 15px rgba(0,0,0,0.02);
    }
    
    /* Headers */
    h1, h2, h3 {
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.02em;
    }
    
    /* Custom Card Style for Results */
    .result-card {
        background: white;
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid #E2E8F0;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
        margin-bottom: 20px;
    }
    .result-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 12px 20px -3px rgba(0, 0, 0, 0.1);
        border-color: #CBD5E1;
    }
    
    /* Buttons - Gradient & Modern */
    .stButton>button {
        border-radius: 8px;
        height: 3em;
        background: linear-gradient(135deg, #0EA5E9 0%, #2563EB 100%);
        color: white;
        border: none;
        box-shadow: 0 4px 10px rgba(37, 99, 235, 0.2);
        font-weight: 600;
        transition: all 0.2s;
    }
    .stButton>button:hover {
        opacity: 0.9;
        transform: scale(1.01);
        box-shadow: 0 6px 15px rgba(37, 99, 235, 0.3);
    }
    .stButton>button:active {
        transform: scale(0.98);
    }
    
    /* Secondary Action Button */
    .stButton>button.secondary {
        background: #64748B;
    }
    
    /* File Uploader Customization */
    [data-testid="stFileUploader"] {
        background: #F8FAFC;
        padding: 1.5rem;
        border-radius: 12px;
        border: 2px dashed #CBD5E1;
        transition: border-color 0.2s;
    }
    [data-testid="stFileUploader"]:hover {
        border-color: #3B82F6;
    }
    
    /* Tag Style */
    .tag {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 4px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 5px;
    }
    .tag-blue { background: #DBEAFE; color: #1E40AF; }
    .tag-green { background: #D1FAE5; color: #065F46; }
    
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def get_model():
    return FeatureExtractor()

@st.cache_resource
def get_indexer():
    return Indexer(INDEX_DIR)

def main():
    # Header Section
    st.title("📐 図面形状検索システム")
    st.markdown("""
    <div style='margin-bottom: 2rem; color: #64748B;'>
        図面のスクリーンショットから、類似した形状・構成を持つ詳細図をデータベースから瞬時に検索します。
    </div>
    """, unsafe_allow_html=True)

    # Sidebar: Database Management
    with st.sidebar:
        st.header("📂 データ管理")
        
        with st.expander("図面の登録", expanded=True):
            st.markdown("<small>検索対象のPDFファイルを登録します。</small>", unsafe_allow_html=True)
            uploaded_pdfs = st.file_uploader(
                "PDFファイルをドラッグ＆ドロップ", 
                type="pdf", 
                accept_multiple_files=True,
                label_visibility="collapsed"
            )
            
            if st.button("データベース構築・更新", use_container_width=True):
                if not uploaded_pdfs:
                    st.toast("⚠️ PDFファイルを選択してください。", icon="⚠️")
                else:
                    indexer = Indexer(INDEX_DIR)
                    model = get_model()
                    
                    progress_bar = st.progress(0)
                    status_box = st.empty()
                    
                    total_files = len(uploaded_pdfs)
                    for idx, uploaded_file in enumerate(uploaded_pdfs):
                        status_box.markdown(f"**処理中**: `{uploaded_file.name}`")
                        pdf_path = os.path.join(UPLOAD_DIR, uploaded_file.name)
                        with open(pdf_path, "wb") as f:
                            f.write(uploaded_file.getbuffer())
                        
                        tiles_meta = process_pdf(pdf_path=pdf_path, output_base_dir=DATA_DIR)
                        
                        embeddings = []
                        valid_metas = []
                        for i, meta in enumerate(tiles_meta):
                            if i % 10 == 0:
                                status_box.markdown(f"`{uploaded_file.name}` 解析中... ({i+1}/{len(tiles_meta)})")
                            try:
                                img = Image.open(meta['tile_path'])
                                emb = model.extract(img)
                                embeddings.append(emb)
                                valid_metas.append(meta)
                            except Exception as e:
                                print(f"Error: {e}")
                                
                        if embeddings:
                            indexer.add(np.array(embeddings), valid_metas)
                        progress_bar.progress((idx + 1) / total_files)
                    
                    indexer.save()
                    status_box.empty()
                    progress_bar.empty()
                    st.balloons()
                    st.toast("インデックス作成が完了しました！", icon="✅")
                    time.sleep(1)
                    st.rerun()

        st.markdown("---")
        
        # Stats & Maintenance
        indexer = Indexer(INDEX_DIR)
        col_stat1, col_stat2 = st.columns(2)
        with col_stat1:
            st.metric("図面数", "3件", delta=None) # Mock logic required to count actual PDF files if needed
        with col_stat2:
            st.metric("形状データ", f"{len(indexer.metadata):,}")
            
        st.warning("⚠️ **重要**: 精度向上のためAIモデルを更新しました。一度【データベース初期化】を行ってから、再度PDFを登録してください。", icon="⚠️")
        if st.button("データベース初期化", type="secondary", use_container_width=True):

            indexer.clear()
            if os.path.exists(IMAGES_DIR):
                shutil.rmtree(IMAGES_DIR)
                os.makedirs(IMAGES_DIR)
            st.toast("データベースをクリアしました。", icon="🗑️")
            st.rerun()

    # Main Area: Search Interface
    col_input, col_results = st.columns([1, 2], gap="large")
    
    with col_input:
        st.markdown("### 🔍 検索条件")
        st.markdown("##### 1. 画像を選択")
        st.markdown("<small style='color:#94A3B8'>探したい形状の部分画像（スクリーンショット）</small>", unsafe_allow_html=True)
        
        query_image_file = st.file_uploader("画像ファイル", type=["png", "jpg", "jpeg"], label_visibility="collapsed")
        
        st.markdown("##### 2. 検索設定")
        similarity_threshold = st.slider("類似度しきい値 (厳しさ)", 0.0, 1.0, 0.50, 0.05, format="%.2f")
        top_k = st.slider("最大表示件数", 5, 50, 12)
        
        if query_image_file:
            query_img = Image.open(query_image_file)
            st.markdown("##### プレビュー")
            st.image(query_img, use_container_width=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("検索実行", use_container_width=True):
                with st.spinner("形状パターンを解析しています..."):
                    model = get_model()
                    query_emb = model.extract(query_img)
                    
                    indexer = Indexer(INDEX_DIR)
                    # Fetch more results initially, then filter by threshold
                    raw_results = indexer.search(query_emb, k=top_k * 2) 
                    
                    # Calibrate scores for display
                    # Assumptions: Raw CLIP cosine sim for line drawings rarely goes below 0.70.
                    # We map 0.75 -> 0%, 0.85 -> 50%, 1.0 -> 100% approximately.
                    # Formula: calibrated = max(0, (raw - 0.75) * 4)
                    calibrated_results = []
                    for r in raw_results:
                        # Apply calibration
                        calibrated_score = max(0.0, (r['score'] - 0.75) * 4.0)
                        calibrated_score = min(1.0, calibrated_score) # Cap at 1.0
                        
                        r['display_score'] = calibrated_score
                        calibrated_results.append(r)
                            
                    # Filter based on USER interface threshold which is now based on calibrated score?
                    # Or keep user threshold on raw score? Users understand percentages.
                    # Let's assume user slider is for calibrated score percentage.
                    
                    filtered_results = [r for r in calibrated_results if r['display_score'] >= similarity_threshold]
                    st.session_state['results'] = filtered_results[:top_k]

    with col_results:
        st.markdown(f"### 📋 検索結果")
        
        if 'results' in st.session_state:
            results = st.session_state['results']
            
            if not results:
                st.warning(f"条件に一致する図面が見つかりませんでした。しきい値（{similarity_threshold}）を下げて試してください。")
            else:
                st.markdown(f"**{len(results)}** 件の類似形状が見つかりました。")
                
                # Grid Layout for Results
                cols = st.columns(3)
                for idx, res in enumerate(results):
                    with cols[idx % 3]:
                        # Load image
                        try:
                            img_path = res['tile_path']
                            img = Image.open(img_path)
                            
                            # Custom HTML Card
                            st.image(img, use_container_width=True)
                            
                            # Use calibrated display_score
                            score_val = res.get('display_score', 0)
                            score_percent = int(score_val * 100)
                            color_cls = "tag-green" if score_val > 0.8 else "tag-blue"
                            
                            st.markdown(f"""
                            <div style="margin-top: -10px; margin-bottom: 20px;">
                                <div style="display:flex; justify-content:space-between; align-items:center;">
                                    <span class="tag {color_cls}">Match: {score_percent}%</span>
                                    <span style="font-size:0.8em; color:#64748B;">P.{res['page']}</span>
                                </div>
                                <div style="font-size: 0.85em; font-weight:500; margin-top:4px; color:#334155; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;" title="{res['pdf_name']}">
                                    {res['pdf_name']}
                                </div>
                            </div>
                            """, unsafe_allow_html=True)
                            
                            # Expandable for Context
                            with st.expander("📍 位置を確認"):
                                if st.button("全体図を表示", key=f"btn_{res['id']}"):
                                    pdf_p = os.path.join(UPLOAD_DIR, res['pdf_name'])
                                    from src.processor import extract_page_with_highlight
                                    
                                    # res: x, y, width, height
                                    box = (res['x'], res['y'], res['width'], res['height'])
                                    
                                    ctx_img = extract_page_with_highlight(pdf_p, res['page'], box)
                                    if ctx_img:
                                        st.image(ctx_img, caption=f"{res['pdf_name']} - P.{res['page']}", use_container_width=True)
                                    else:
                                        st.error("プレビュー生成に失敗しました")

                            
                        except Exception as e:
                            st.error("Image Error")

        else:
            # Empty State
            st.markdown("""
            <div style='text-align: center; color: #CBD5E1; padding: 4rem 2rem; border: 2px dashed #E2E8F0; border-radius: 12px;'>
                <div style='font-size: 4rem; opacity: 0.5;'>🖼️</div>
                <h4 style='color: #94A3B8;'>検索結果エリア</h4>
                <p>左側のフォームから検索を実行してください</p>
            </div>
            """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
