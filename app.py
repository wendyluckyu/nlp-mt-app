import streamlit as st
import math
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from collections import Counter

# ==================== 页面配置 ====================
st.set_page_config(page_title="机器翻译与BLEU评测系统", page_icon="🌐", layout="wide")

# ==================== CSS样式：蓝色主题 ====================
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #e8f4fd 0%, #f0f8ff 100%);
    }
    h1, h2, h3 {
        color: #1565c0;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #e3f2fd;
        border-radius: 8px 8px 0 0;
        padding: 8px 16px;
        color: #1565c0;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1565c0;
        color: white;
    }
    .translation-box {
        background: white;
        border-radius: 8px;
        padding: 16px;
        border: 1px solid #bbdefb;
        margin: 8px 0;
        font-size: 16px;
    }
</style>
""", unsafe_allow_html=True)

# ==================== 预计算数据 ====================
TRANSLATIONS = {
    "自然语言处理是人工智能的重要分支。": "Natural language processing is an important branch of artificial intelligence.",
    "今天天气很好。": "The weather is nice today.",
    "我喜欢学习机器学习。": "I like studying machine learning.",
    "深度学习改变了自然语言处理领域。": "Deep learning has transformed the field of natural language processing.",
    "这个模型的性能非常好。": "The performance of this model is very good.",
    "中国是世界上人口最多的国家之一。": "China is one of the most populous countries in the world.",
}

COMPARISON = {
    "自然语言处理是人工智能的重要分支。": {
        "参考翻译": "Natural language processing is an important branch of artificial intelligence.",
        "统计机器翻译": "Natural language processing is artificial intelligence important branch.",
        "Seq2Seq": "Natural language processing is an important branch of AI.",
        "Transformer": "Natural language processing is an important branch of artificial intelligence.",
    },
    "今天天气很好。": {
        "参考翻译": "The weather is nice today.",
        "统计机器翻译": "Today weather very good.",
        "Seq2Seq": "The weather is good today.",
        "Transformer": "The weather is nice today.",
    },
    "深度学习改变了自然语言处理领域。": {
        "参考翻译": "Deep learning has transformed the field of natural language processing.",
        "统计机器翻译": "Deep learning changed natural language processing field.",
        "Seq2Seq": "Deep learning has changed the NLP field.",
        "Transformer": "Deep learning has transformed the field of natural language processing.",
    },
}


# ==================== BLEU计算 ====================
def compute_ngrams(tokens, n):
    return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]


def compute_bleu(candidate, reference, max_n=4):
    cand_tokens = candidate.split()
    ref_tokens = reference.split()

    scores = []
    for n in range(1, max_n+1):
        cand_ngrams = compute_ngrams(cand_tokens, n)
        ref_ngrams = compute_ngrams(ref_tokens, n)

        if not cand_ngrams:
            scores.append(0)
            continue

        ref_counts = Counter(ref_ngrams)
        matches = 0
        for ng in cand_ngrams:
            if ref_counts[ng] > 0:
                matches += 1
                ref_counts[ng] -= 1

        precision = matches / len(cand_ngrams)
        scores.append(precision)

    # Brevity penalty
    bp = min(1.0, math.exp(1 - len(ref_tokens)/max(len(cand_tokens), 1)))

    # Geometric mean
    log_avg = sum(math.log(s) if s > 0 else -1e10 for s in scores) / max_n
    bleu = bp * math.exp(log_avg)

    return bleu, scores, bp


# ==================== 标题 ====================
st.title("🌐 机器翻译与BLEU评测系统")
st.markdown("**Week 9 · 神经机器翻译与BLEU自动评测**")
st.markdown("---")

# ==================== 标签页 ====================
tab1, tab2, tab3 = st.tabs(["📝 中英翻译演示", "📊 BLEU评分计算", "🔬 翻译质量对比"])

# ==================== 模块1：中英翻译演示 ====================
with tab1:
    st.header("中英翻译演示")
    st.markdown("输入中文句子，查看机器翻译结果。")

    col1, col2 = st.columns(2)

    with col1:
        input_text = st.text_area(
            "输入中文：",
            value="自然语言处理是人工智能的重要分支。",
            height=100,
            key="translate_input"
        )
        translate_btn = st.button("🔄 翻译", type="primary", use_container_width=True)

    with col2:
        if translate_btn or input_text:
            if input_text in TRANSLATIONS:
                st.markdown("**翻译结果：**")
                st.markdown(
                    f'<div class="translation-box">{TRANSLATIONS[input_text]}</div>',
                    unsafe_allow_html=True
                )
                st.success("翻译完成")
            else:
                st.warning("（演示模式：请使用预设例句或从下拉框选择）")
                selected = st.selectbox(
                    "选择预设句子：",
                    options=list(TRANSLATIONS.keys()),
                    key="preset_select"
                )
                if selected:
                    st.markdown("**翻译结果：**")
                    st.markdown(
                        f'<div class="translation-box">{TRANSLATIONS[selected]}</div>',
                        unsafe_allow_html=True
                    )

    st.markdown("---")
    st.markdown("**预设例句列表：**")
    for zh, en in TRANSLATIONS.items():
        st.markdown(f"- {zh} → _{en}_")

# ==================== 模块2：BLEU评分计算 ====================
with tab2:
    st.header("BLEU评分计算")
    st.markdown("输入机器翻译结果和参考翻译，计算BLEU分数。")

    col1, col2 = st.columns(2)

    with col1:
        candidate = st.text_area(
            "机器翻译结果（英文）：",
            value="Natural language processing is an important branch of artificial intelligence.",
            height=100,
            key="bleu_candidate"
        )

    with col2:
        reference = st.text_area(
            "参考翻译（英文）：",
            value="Natural language processing is an important branch of artificial intelligence.",
            height=100,
            key="bleu_reference"
        )

    if st.button("📊 计算BLEU分数", type="primary", use_container_width=True):
        if candidate.strip() and reference.strip():
            bleu_score, ngram_scores, bp = compute_bleu(candidate, reference)

            # 仪表盘展示
            fig = go.Figure(go.Indicator(
                mode="gauge+number",
                value=bleu_score * 100,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "BLEU Score", 'font': {'size': 24, 'color': '#1565c0'}},
                number={'suffix': '%', 'font': {'size': 40}},
                gauge={
                    'axis': {'range': [0, 100], 'tickwidth': 1},
                    'bar': {'color': "#1565c0"},
                    'bgcolor': "white",
                    'steps': [
                        {'range': [0, 30], 'color': '#ffcdd2'},
                        {'range': [30, 60], 'color': '#fff9c4'},
                        {'range': [60, 100], 'color': '#c8e6c9'},
                    ],
                }
            ))
            fig.update_layout(height=300, margin=dict(t=50, b=0, l=30, r=30))
            st.plotly_chart(fig, use_container_width=True)

            # N-gram精确率
            st.markdown("**N-gram 精确率：**")
            cols = st.columns(4)
            for i, (col, score) in enumerate(zip(cols, ngram_scores)):
                with col:
                    st.metric(f"{i+1}-gram", f"{score*100:.1f}%")

            st.markdown(f"**Brevity Penalty (BP):** {bp:.4f}")
            st.markdown(f"**最终 BLEU 分数:** {bleu_score:.4f} ({bleu_score*100:.1f}%)")
        else:
            st.error("请输入机器翻译结果和参考翻译。")

# ==================== 模块3：翻译质量对比 ====================
with tab3:
    st.header("翻译质量对比")
    st.markdown("对比不同翻译模型的翻译质量和BLEU分数。")

    source_sentence = st.selectbox(
        "选择源句子：",
        options=list(COMPARISON.keys()),
        key="comparison_select"
    )

    if source_sentence:
        data = COMPARISON[source_sentence]
        ref = data["参考翻译"]

        st.markdown(f"**源句子：** {source_sentence}")
        st.markdown(f"**参考翻译：** {ref}")
        st.markdown("---")

        # 构建对比表格
        rows = []
        for model_name in ["统计机器翻译", "Seq2Seq", "Transformer"]:
            translation = data[model_name]
            bleu_score, ngram_scores, bp = compute_bleu(translation, ref)
            rows.append({
                "模型": model_name,
                "翻译结果": translation,
                "BLEU分数": f"{bleu_score*100:.1f}%",
                "1-gram": f"{ngram_scores[0]*100:.1f}%",
                "2-gram": f"{ngram_scores[1]*100:.1f}%",
                "3-gram": f"{ngram_scores[2]*100:.1f}%",
                "4-gram": f"{ngram_scores[3]*100:.1f}%",
                "BP": f"{bp:.3f}",
            })

        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)

        # 可视化对比
        bleu_values = []
        for model_name in ["统计机器翻译", "Seq2Seq", "Transformer"]:
            translation = data[model_name]
            bleu_score, _, _ = compute_bleu(translation, ref)
            bleu_values.append({"模型": model_name, "BLEU (%)": bleu_score * 100})

        fig = px.bar(
            pd.DataFrame(bleu_values),
            x="模型", y="BLEU (%)",
            color="模型",
            color_discrete_sequence=["#ef5350", "#ffa726", "#1565c0"],
            title="不同模型BLEU分数对比"
        )
        fig.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig, use_container_width=True)
