"""Demo sàng lọc nguy cơ tiểu đường.  Chạy:  streamlit run app/app.py"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "final_model.joblib"
TABLE = ROOT / "reports" / "final" / "bang_nguong.csv"
HIGH = 0.30  # mốc "nguy cơ cao": quy ước của nhóm, không phải chuẩn y khoa

# Thiết lập giao diện rộng, giữ các thành phần Streamlit mặc định để dễ sử dụng.
st.set_page_config(page_title="Sàng lọc nguy cơ tiểu đường", page_icon="🩺",
                   layout="wide", initial_sidebar_state="expanded")

# CSS chỉ trang trí khoảng cách, khung và nút; không tham gia tính toán.
st.markdown("""
<style>
    .block-container { max-width: 1100px; padding-top: 2.2rem; padding-bottom: 3rem; }
    [data-testid="stSidebar"] { border-right: 1px solid rgba(100, 116, 139, 0.2); }
    [data-testid="stForm"] { border-radius: 14px; padding: 1.25rem; }
    [data-testid="stMetric"] {
        border: 1px solid rgba(100, 116, 139, 0.25);
        border-top: 3px solid #0d9488;
        border-radius: 12px; padding: 0.9rem 1rem;
    }
    [data-testid="stFormSubmitButton"] button {
        background: #0f766e; color: #fff; border: 1px solid #0f766e;
        font-weight: 600; border-radius: 8px; min-height: 44px;
    }
    [data-testid="stFormSubmitButton"] button:hover {
        background: #115e59; color: #fff; border-color: #115e59;
    }
    @media (max-width: 640px) {
        .block-container { padding: 1.4rem 1rem 2rem; }
        [data-testid="stForm"] { padding: 0.85rem; }
    }
</style>
""", unsafe_allow_html=True)

LABELS = {
    "HighBP": "Được bác sĩ cho biết bị huyết áp cao",
    "HighChol": "Được bác sĩ cho biết có cholesterol cao",
    "CholCheck": "Đã kiểm tra cholesterol trong 5 năm qua",
    "Smoker": "Đã hút ít nhất 100 điếu thuốc trong đời",
    "Stroke": "Từng bị đột quỵ",
    "HeartDiseaseorAttack": "Từng bị bệnh mạch vành hoặc nhồi máu cơ tim",
    "PhysActivity": "Có vận động thể chất trong 30 ngày qua (ngoài công việc)",
    "Fruits": "Ăn trái cây ít nhất 1 lần mỗi ngày",
    "Veggies": "Ăn rau ít nhất 1 lần mỗi ngày",
    "HvyAlcoholConsump": "Uống nhiều rượu bia (nam trên 14, nữ trên 7 đơn vị/tuần)",
    "AnyHealthcare": "Có bảo hiểm hoặc chương trình chăm sóc y tế",
    "NoDocbcCost": "Trong 12 tháng qua từng không đi khám vì chi phí",
    "DiffWalk": "Đi bộ hoặc leo cầu thang rất khó khăn",
}
NAMES = {**LABELS, "BMI": "BMI", "GenHlth": "Sức khỏe tự đánh giá", "Age": "Tuổi",
         "MentHlth": "Số ngày tinh thần không tốt", "PhysHlth": "Số ngày thể chất không tốt",
         "Sex": "Giới tính", "Education": "Học vấn", "Income": "Thu nhập"}
EDUCATION = ["Chưa đi học/mẫu giáo", "Lớp 1–8", "Lớp 9–11", "Tốt nghiệp THPT",
             "Cao đẳng/đại học 1–3 năm", "Đại học 4 năm trở lên"]
INCOME = ["Dưới 10.000", "10.000–15.000", "15.000–20.000", "20.000–25.000",
          "25.000–35.000", "35.000–50.000", "50.000–75.000", "Từ 75.000"]


@st.cache_resource
def load():
    return joblib.load(MODEL)


def screening_page():
    st.header("Bảng hỏi sàng lọc")
    st.caption("Hãy trả lời theo tình trạng hiện tại và tiền sử của bạn. "
               "Các câu chưa đánh dấu được tính là Không.")
    if not MODEL.exists():
        st.info("Chưa có HistGB. Chỉ minh họa luật BMI ≥ 25 và tuổi ≥ 45. "
                "Để tạo mô hình, chạy `python -m src.final_eval --model-only`.")
    # Chia bảng hỏi thành các nhóm để người dùng dễ đọc, dễ điền.
    with st.form("q"):
        st.subheader("Thông tin cá nhân")
        left, right = st.columns(2)
        with left:
            age = st.number_input("Tuổi", 18, 110, 45)
            sex = st.radio("Giới tính", ["Nữ", "Nam"], horizontal=True)
        with right:
            height = st.number_input("Chiều cao (cm)", 100, 220, 160)
            weight = st.number_input("Cân nặng (kg)", 30.0, 250.0, 60.0)
        st.caption("BMI được tự tính sau khi nhấn Đánh giá.")

        st.divider()
        st.subheader("Sức khỏe chung")
        gen = st.select_slider("Sức khỏe chung", ["Tuyệt vời", "Rất tốt", "Tốt", "Tạm được", "Kém"], "Tốt")
        left, right = st.columns(2)
        with left:
            ment = st.slider("Số ngày tinh thần không tốt (30 ngày qua)", 0, 30, 0)
        with right:
            phys = st.slider("Số ngày thể chất không tốt (30 ngày qua)", 0, 30, 0)

        st.divider()
        st.subheader("Tiền sử và thói quen sức khỏe")
        # Giữ nguyên 13 câu nhị phân và mã 0/1 như dữ liệu BRFSS.
        yes = {}
        left, right = st.columns(2)
        with left:
            st.markdown("**Tiền sử và tình trạng sức khỏe**")
            for k in ("HighBP", "HighChol", "CholCheck", "Stroke", "HeartDiseaseorAttack", "DiffWalk"):
                yes[k] = st.checkbox(LABELS[k])
        with right:
            st.markdown("**Lối sống và tiếp cận y tế**")
            for k in ("Smoker", "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump",
                      "AnyHealthcare", "NoDocbcCost"):
                yes[k] = st.checkbox(LABELS[k])

        st.divider()
        st.subheader("Điều kiện xã hội")
        left, right = st.columns(2)
        with left:
            edu = st.selectbox("Học vấn", EDUCATION, 3)
        with right:
            inc = st.selectbox("Thu nhập hộ gia đình (USD/năm, theo khảo sát Hoa Kỳ)", INCOME, 4)
        st.caption("Thu nhập dùng các mức gốc của bộ dữ liệu Hoa Kỳ; không phải mức thu nhập chuẩn tại Việt Nam.")
        if not st.form_submit_button("Đánh giá", use_container_width=True):
            return

    bmi = weight / (height / 100) ** 2
    if not 12 <= round(bmi) <= 98:
        st.error("BMI ngoài khoảng dữ liệu huấn luyện (12–98). Hãy kiểm tra chiều cao và cân nặng.")
        return
    if not MODEL.exists():
        matched = round(bmi) >= 25 and age >= 45
        st.metric("BMI", f"{bmi:.1f}")
        st.write("Thỏa luật tham chiếu." if matched else "Không thỏa luật tham chiếu.")
        st.caption("Luật dùng BMI làm tròn. Kết quả không ước lượng xác suất và không loại trừ bệnh.")
        return
    b = load()
    row = {k: int(v) for k, v in yes.items()}
    row.update(BMI=round(bmi), Sex=int(sex == "Nam"), Age=min(13, max(1, (int(age) - 20) // 5 + 1)),
               GenHlth=["Tuyệt vời", "Rất tốt", "Tốt", "Tạm được", "Kém"].index(gen) + 1,
               MentHlth=ment, PhysHlth=phys, Education=EDUCATION.index(edu) + 1,
               Income=INCOME.index(inc) + 1)
    X = pd.DataFrame([row])[b["columns"]]
    p = b["model"].predict_proba(X)[0, 1]
    level = "THẤP" if p < b["threshold"] else "CAO" if p >= HIGH else "TRUNG BÌNH"

    st.divider()
    st.subheader("Kết quả sàng lọc")
    # Hiển thị cùng lúc xác suất, BMI và nhóm để không nhầm BMI với xác suất.
    probability, body, risk = st.columns(3)
    probability.metric("Xác suất ước tính", f"{p:.1%}")
    body.metric("BMI", f"{bmi:.1f}")
    risk.metric("Nhóm nguy cơ", level)
    st.caption("Xác suất mang nhãn dương trong khảo sát, không phải nguy cơ phát bệnh mới.")
    if p >= b["threshold"]:
        st.warning("Nên được mời xét nghiệm đường huyết.")
    else:
        st.info("Dưới ngưỡng sàng lọc. Kết quả này không loại trừ bệnh, nhất là ở người dưới 45 tuổi.")
    # Hai mốc phân nhóm: mốc dưới chốt trên Validation; mốc trên do nhóm quy ước.
    with st.expander("Mức nguy cơ được phân nhóm như thế nào?"):
        st.write(f"- Thấp: dưới {b['threshold']:.2%}.\n"
                 f"- Trung bình: từ {b['threshold']:.2%} đến dưới {HIGH:.0%}.\n"
                 f"- Cao: từ {HIGH:.0%} trở lên.")
        st.caption("Mốc dưới được chọn trên Validation, mốc cao là quy ước của nhóm, không phải chuẩn chẩn đoán.")

    # SHAP permutation: tính đóng góp của từng biến khi thay lần lượt các biến.
    # Dùng đúng điểm trung vị Train đã lưu làm mốc so sánh, không dùng dữ liệu Test.
    st.subheader("3 yếu tố đóng góp lớn nhất (SHAP)")
    try:
        import shap
        import numpy as np
        from threadpoolctl import threadpool_limits
        background = pd.DataFrame([b["reference"]])[b["columns"]]
        def predict(a):
            return b["model"].predict_proba(pd.DataFrame(a, columns=b["columns"]))[:, 1]
        with st.spinner("Đang tính SHAP…"), threadpool_limits(limits=2):
            explainer = shap.Explainer(predict, background, algorithm="permutation", seed=42)
            sv = explainer(X, max_evals=2 * len(b["columns"]) * 5 + 1, silent=True)
        vals = np.asarray(sv.values)[0]
        # Xếp 3 yếu tố theo độ lớn tuyệt đối; dấu cho biết hướng đóng góp.
        for i in np.argsort(-np.abs(vals))[:3]:
            direction = "Tăng" if vals[i] >= 0 else "Giảm"
            with st.container(border=True):
                name, effect = st.columns([3, 2])
                name.write(f"**{NAMES[b['columns'][i]]}**")
                effect.write(f"{direction} {100 * abs(vals[i]):.2f} điểm phần trăm")
        st.caption("SHAP xấp xỉ trên thang xác suất, so với một hồ sơ tham chiếu tổng hợp từ trung vị Train; "
                   "không phải quan hệ nhân quả và không phải lời khuyên y khoa.")
    except Exception as exc:
        st.error("Chưa tính được SHAP. Cài đúng requirements.txt; điểm dự đoán phía trên không thay đổi.")
        st.caption(str(exc))


def staff_page():
    st.header("Lập kế hoạch sàng lọc")
    st.caption("So sánh số lượt xét nghiệm và số ca bỏ sót khi điều chỉnh ngưỡng dự đoán.")
    if not TABLE.exists():
        st.error("Thiếu reports/final/bang_nguong.csv. Hãy tải lại file này từ GitHub; không cần chạy lại Test.")
        return
    t = pd.read_csv(TABLE)
    st.caption("Dữ liệu Validation BRFSS 2015. Bước 0,01 chỉ dùng mô phỏng năng lực. "
               "Ngưỡng chốt trong bài là 0,1361.")
    thr = st.slider("Ngưỡng xác suất", 0.02, 0.60, 0.14, 0.01)
    r = t.iloc[(t.nguong - thr).abs().idxmin()]
    a, b, c = st.columns(3)
    a.metric("Cần xét nghiệm / 1.000", f"{r.xet_nghiem:.0f}")
    b.metric("Ca tìm được", f"{r.tim_duoc:.0f}")
    c.metric("Ca bỏ sót", f"{r.bo_sot:.0f}")
    st.caption(f"Ngưỡng trong bảng: {r.nguong:.2f}. Các số liệu trên đều tính trên 1.000 người, làm tròn để dễ đọc.")
    if r.tim_duoc > 0:
        st.write(f"Trung bình xét nghiệm {r.xet_nghiem / r.tim_duoc:.1f} người để tìm 1 ca.")
    else:
        st.write("Không phát hiện ca nào ở ngưỡng này.")
    st.subheader("Ảnh hưởng của ngưỡng")
    st.line_chart(t.set_index("nguong").rename(columns={
        "xet_nghiem": "Xét nghiệm", "tim_duoc": "Phát hiện", "bo_sot": "Bỏ sót"}))

    st.divider()
    st.subheader("Lập kế hoạch theo năng lực xét nghiệm")
    budget = st.number_input("Số lượt tối đa trên 1.000 người", 0, 1000, 200)
    feasible = t[t.xet_nghiem <= budget].sort_values("nguong")
    if feasible.empty:
        st.info("Không có ngưỡng nào trong bảng đáp ứng giới hạn này.")
        return
    choice = feasible.iloc[0]
    st.write(f"Ngưỡng thấp nhất trong bảng đáp ứng dự toán là **{choice.nguong:.2f}**. "
             f"Ước tính cần **{choice.xet_nghiem:.1f}** lượt, phát hiện "
             f"**{choice.tim_duoc:.1f}** ca và bỏ sót **{choice.bo_sot:.1f}** ca.")
    exact_path = ROOT / "reports" / "validation" / "budget_200_exact.csv"
    if budget == 200 and exact_path.exists():
        exact = pd.read_csv(exact_path).iloc[0]
        with st.container(border=True):
            st.markdown("**Kịch bản 200 lượt / 1.000 người — ngưỡng chính xác**")
            st.write(f"Ngưỡng: **{exact.threshold:.7f}** · "
                     f"{exact.tested:.3f} lượt xét nghiệm · Phát hiện {exact.found:.2f} ca · "
                     f"Recall {exact.recall:.2%} · Bỏ sót {exact.missed:.2f} ca/1.000.")
    st.caption("Ước tính từ validation, không bảo đảm số lượt thực tế. "
               "Kịch bản này không thay đổi ngưỡng của bảng hỏi.")


# Điều hướng hai trang trong cùng một file, không cần cài thêm thư viện giao diện.
with st.sidebar:
    st.title("🩺 ML01")
    st.caption("Hỗ trợ sàng lọc sức khỏe cộng đồng")
    page = st.radio("Chọn chức năng", ["Người dân", "Cán bộ y tế"])
    st.divider()
    st.markdown("**Thông tin mô hình**")
    st.write("HistGradientBoosting" if MODEL.exists() else "Chưa có mô hình đã lưu")
    st.caption("Nguồn: CDC BRFSS 2015 · Hoa Kỳ. Ngưỡng được chọn trên Validation.")

st.title("Sàng lọc nguy cơ tiểu đường")
st.warning("Công cụ học tập, không thay thế chẩn đoán y khoa. Dữ liệu Hoa Kỳ 2015, chưa kiểm định trên người Việt Nam.")
if page == "Người dân":
    screening_page()
else:
    staff_page()

