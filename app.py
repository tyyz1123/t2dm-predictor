"""
T2DM Risk Prediction Tool — SVM Model
基于职业人群体检队列的2型糖尿病发病风险预测

使用前：先运行 ml_pipeline.py 生成 t2dm_model.pkl 和 t2dm_scaler.pkl

运行方式：
  pip install streamlit joblib shap
  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.family'] = 'SimHei'
matplotlib.rcParams['axes.unicode_minus'] = False
import warnings
warnings.filterwarnings("ignore")
import os
import joblib

# ─────────────────────────────────────────
# 配置
# ─────────────────────────────────────────
st.set_page_config(
    page_title="T2DM Risk Predictor",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE        = "C:/Users/lenovo/Desktop/队列研究/"
MODEL_PATH  = BASE + "t2dm_model.pkl"
SCALER_PATH = BASE + "t2dm_scaler.pkl"

# 与ml_pipeline.py RFE+Bootstrap筛选后的7个特征保持一致
FEATURES = [
    "TyG_BMI", "METS_IR", "AIP",
    "年龄", "甘油三脂(TG)", "ALT", "尿酸(UA)"
]

FEATURE_INFO = {
    "TyG_BMI":      {"label": "TyG-BMI Index",   "unit": "",       "min": 50.0,  "max": 800.0, "default": 200.0, "step": 0.1,  "hint": "复合代谢指数 = Ln(TG×FBG/2)×BMI"},
    "METS_IR":      {"label": "METS-IR Index",    "unit": "",       "min": 10.0,  "max": 100.0, "default": 35.0,  "step": 0.01, "hint": "代谢综合征胰岛素抵抗指数"},
    "AIP":          {"label": "AIP Index",        "unit": "",       "min": -1.0,  "max": 1.0,   "default": 0.1,   "step": 0.01, "hint": "动脉硬化指数 = Log10(TG/HDL)"},
    "年龄":          {"label": "年龄 (Age)",        "unit": "岁",     "min": 20,    "max": 80,    "default": 45,    "step": 1,    "hint": ""},
    "甘油三脂(TG)":  {"label": "甘油三脂 (TG)",     "unit": "mmol/L", "min": 0.1,   "max": 20.0,  "default": 1.5,   "step": 0.01, "hint": "正常 < 1.7 mmol/L"},
    "ALT":          {"label": "谷丙转氨酶 (ALT)",   "unit": "U/L",    "min": 1.0,   "max": 500.0, "default": 25.0,  "step": 0.1,  "hint": "正常 7–40 U/L"},
    "尿酸(UA)":      {"label": "尿酸 (UA)",         "unit": "μmol/L", "min": 100.0, "max": 800.0, "default": 320.0, "step": 1.0,  "hint": "正常 男<420, 女<360 μmol/L"},
}

# ─────────────────────────────────────────
# 加载模型（缓存）
# ─────────────────────────────────────────
@st.cache_resource(show_spinner="正在加载SVM模型...")
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error(f"❌ 未找到模型文件：{MODEL_PATH}\n请先运行 ml_pipeline.py 生成模型。")
        st.stop()
    if not os.path.exists(SCALER_PATH):
        st.error(f"❌ 未找到标准化器：{SCALER_PATH}\n请先运行 ml_pipeline.py 生成模型。")
        st.stop()
    model  = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler

model, scaler = load_model()

# ─────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────
def get_risk_level(prob):
    if prob < 0.10:
        return "低风险",   "#27ae60", "✅"
    elif prob < 0.20:
        return "中等风险", "#f39c12", "⚠️"
    else:
        return "高风险",   "#e74c3c", "🚨"

def gauge_chart(prob):
    fig, ax = plt.subplots(figsize=(5, 3), subplot_kw=dict(aspect="equal"))
    r_out, r_in = 1.0, 0.65
    zones = [(0, 0.10, "#d5f5e3"), (0.10, 0.20, "#fdebd0"), (0.20, 1.0, "#fadbd8")]
    for lo, hi, color in zones:
        t1 = np.pi - lo * np.pi
        t2 = np.pi - hi * np.pi
        ts = np.linspace(t1, t2, 60)
        xs = np.concatenate([r_out*np.cos(ts), r_in*np.cos(ts[::-1])])
        ys = np.concatenate([r_out*np.sin(ts), r_in*np.sin(ts[::-1])])
        ax.fill(xs, ys, color=color, zorder=1)
    angle = np.pi - prob * np.pi
    ax.annotate("", xy=(0.75*np.cos(angle), 0.75*np.sin(angle)),
                xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color="#2c3e50", lw=2.5))
    ax.add_patch(plt.Circle((0, 0), 0.07, color="#2c3e50", zorder=5))
    for val, lbl in [(0,"0%"),(0.5,"50%"),(1.0,"100%")]:
        a = np.pi - val*np.pi
        ax.text(1.15*np.cos(a), 1.15*np.sin(a), lbl,
                ha="center", va="center", fontsize=8, color="#555")
    color_dial = "#e74c3c" if prob>=0.2 else ("#f39c12" if prob>=0.1 else "#27ae60")
    ax.text(0, -0.2, f"{prob*100:.1f}%", ha="center", va="center",
            fontsize=22, fontweight="bold", color=color_dial)
    ax.set_xlim(-1.3,1.3); ax.set_ylim(-0.4,1.2)
    ax.axis("off")
    fig.patch.set_alpha(0)
    plt.tight_layout()
    return fig

def shap_bar(model, scaler, input_vals):
    try:
        import shap
        X_sc = scaler.transform([input_vals])
        model_type = type(model).__name__
        if model_type in ["XGBClassifier","LGBMClassifier",
                          "RandomForestClassifier","DecisionTreeClassifier"]:
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(X_sc)
            if isinstance(sv, list): sv = sv[1]
        else:
            explainer = shap.Explainer(model.predict_proba, X_sc,
                                       algorithm="permutation", max_evals=200)
            sv = explainer(X_sc).values[:, :, 1]

        sv_flat = np.array(sv).flatten()
        pairs   = sorted(zip(FEATURES, sv_flat.tolist()), key=lambda x: abs(x[1]))
        names   = [p[0] for p in pairs]
        vals    = [p[1] for p in pairs]
        colors  = ["#e74c3c" if v > 0 else "#3498db" for v in vals]

        fig, ax = plt.subplots(figsize=(8, 5))
        bars = ax.barh(names, vals, color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("SHAP Value（正值↑风险，负值↓风险）", fontsize=10)
        ax.set_title("各指标对本次预测的贡献", fontsize=12, fontweight="bold")
        for bar, val in zip(bars, vals):
            offset = 0.0002 if val >= 0 else -0.0002
            ax.text(val+offset, bar.get_y()+bar.get_height()/2,
                    f"{val:+.4f}", va="center",
                    ha="left" if val>=0 else "right", fontsize=9)
        plt.tight_layout()
        return fig
    except Exception:
        return None

# ─────────────────────────────────────────
# 页面
# ─────────────────────────────────────────
st.markdown("""
<div style='background:linear-gradient(90deg,#2980b9,#27ae60);
            padding:20px;border-radius:10px;margin-bottom:20px'>
  <h1 style='color:white;margin:0;font-size:26px'>
    🩺 T2DM 发病风险预测工具
  </h1>
  <p style='color:#ecf0f1;margin:6px 0 0 0;font-size:13px'>
    基于职业人群体检队列 · SVM模型（验证集AUC = 0.680） · 7项临床指标
  </p>
</div>
""", unsafe_allow_html=True)

# 侧栏
st.sidebar.header("📋 输入体检指标")
st.sidebar.markdown("---")
input_values = {}
for feat in FEATURES:
    info = FEATURE_INFO[feat]
    val  = st.sidebar.number_input(
        label=f"{info['label']}  {info['unit']}",
        min_value=float(info["min"]),
        max_value=float(info["max"]),
        value=float(info["default"]),
        step=float(info["step"]),
        help=info["hint"] if info["hint"] else None
    )
    input_values[feat] = val

st.sidebar.markdown("---")
predict_btn = st.sidebar.button("🔍 开始预测", use_container_width=True, type="primary")
st.sidebar.markdown(
    "<div style='font-size:11px;color:#aaa;text-align:center'>"
    "⚠️ 仅供科研辅助参考<br>不替代专业医疗诊断</div>",
    unsafe_allow_html=True
)

col1, col2 = st.columns([1, 1])

if predict_btn:
    input_arr = [input_values[f] for f in FEATURES]
    X_sc      = scaler.transform([input_arr])
    prob      = float(model.predict_proba(X_sc)[0][1])
    level, color, icon = get_risk_level(prob)

    with col1:
        st.subheader("📊 预测结果")
        st.markdown(f"""
        <div style='background:{color}22;border-left:5px solid {color};
                    padding:16px;border-radius:8px;margin-bottom:12px'>
          <h2 style='color:{color};margin:0'>{icon} {level}</h2>
          <p style='margin:8px 0 0 0;color:#444;font-size:15px'>
            预测5年内发生T2DM概率：
            <strong style='font-size:24px;color:{color}'>{prob*100:.1f}%</strong>
          </p>
        </div>
        """, unsafe_allow_html=True)

        st.pyplot(gauge_chart(prob), use_container_width=True)

        if prob >= 0.20:
            st.error("**建议：** 尽早进行OGTT检查，制定干预方案，每3–6个月复查血糖。")
        elif prob >= 0.10:
            st.warning("**建议：** 加强饮食和运动管理，每年复查血糖。")
        else:
            st.success("**建议：** 保持健康生活方式，每1–2年常规复查。")

        st.markdown("""
        <div style='background:#f8f9fa;padding:10px;border-radius:6px;font-size:12px;margin-top:10px'>
          🟢 <b>低风险</b> &lt;10%　🟡 <b>中等风险</b> 10–20%　🔴 <b>高风险</b> &gt;20%
        </div>""", unsafe_allow_html=True)

    with col2:
        st.subheader("🔬 特征贡献分析（SHAP）")
        with st.spinner("计算中..."):
            shap_fig = shap_bar(model, scaler, input_arr)
        if shap_fig:
            st.pyplot(shap_fig, use_container_width=True)
            st.caption("🔴 红色：升高风险　🔵 蓝色：降低风险")
        else:
            st.info("请安装 shap 包：`pip install shap`")

        st.subheader("📋 本次输入汇总")
        summary = []
        for feat in FEATURES:
            info = FEATURE_INFO[feat]
            val  = input_values[feat]
            display = f"{val} {info['unit']}"
            summary.append({"指标": info["label"], "输入值": display})
        st.dataframe(pd.DataFrame(summary), hide_index=True, use_container_width=True)

else:
    with col1:
        st.info("👈 请在左侧输入体检指标，然后点击【开始预测】")
        st.markdown("""
        ### 📖 使用说明
        1. 在左侧边栏输入9项体检指标
        2. 点击「🔍 开始预测」按钮
        3. 查看风险等级、预测概率及贡献度
        4. 根据临床建议采取相应措施
        """)
    with col2:
        st.markdown("""
        ### 🧪 模型信息
        | 参数 | 详情 |
        |------|------|
        | 算法 | SVM（Support Vector Machine） |
        | 特征数 | 7（RFE+Bootstrap筛选） |
        | 训练集 | 2411人，发病率9.08% |
        | 验证集AUC | **0.676** |
        | 验证集灵敏度 | 0.66 |
        | 验证集特异度 | 0.586 |
        | 随访时间 | 中位3.7年 |
        """)

st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#aaa;font-size:12px'>"
    "T2DM Risk Prediction Tool · SVM Model · For Research Use Only · Built with Streamlit"
    "</div>", unsafe_allow_html=True
)
