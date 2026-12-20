import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import altair as alt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix

st.set_page_config(page_title="창공 AI 스카우터", page_icon="🚀", layout="wide")

# =========================================================
# 1. 로그인 (비밀번호: kmis)
# =========================================================
if "login" not in st.session_state:
    st.session_state.login = False

if st.session_state.login == False:
    st.title("🚀 창공 AI 스카우터")
    st.caption("IBK창공 스타트업 선발 보조 시스템")
    pw = st.text_input("비밀번호를 입력하세요", type="password")
    if st.button("로그인"):
        if pw == "kmis":
            st.session_state.login = True
            st.rerun()
        else:
            st.error("비밀번호가 틀렸습니다.")
    st.stop()

# =========================================================
# 2. 데이터 불러오기 + 전처리
# =========================================================
df = pd.read_csv("startup data.csv")

# 정답: 인수 성공(acquired) = 1, 폐업(closed) = 0
df["성공"] = (df["status"] == "acquired").astype(int)

# 모델에 넣을 변수 (labels, closed_at은 정답이 들어 있어서 사용하지 않음)
변수 = ["age_first_funding_year", "funding_rounds", "funding_total_usd",
       "milestones", "relationships", "avg_participants",
       "has_VC", "has_angel", "has_roundA", "has_roundB",
       "is_software", "is_web", "is_mobile", "is_enterprise", "is_biotech"]

# 화면에 보여줄 한글 이름
한글이름 = {"age_first_funding_year": "첫 투자까지 걸린 기간(년)",
          "funding_rounds": "투자 라운드 수",
          "funding_total_usd": "총 투자금(달러)",
          "milestones": "마일스톤 달성 수",
          "relationships": "핵심 인맥 수",
          "avg_participants": "라운드당 평균 투자자 수",
          "has_VC": "VC 투자 유무", "has_angel": "엔젤 투자 유무",
          "has_roundA": "시리즈A 유무", "has_roundB": "시리즈B 유무",
          "is_software": "업종: 소프트웨어", "is_web": "업종: 웹",
          "is_mobile": "업종: 모바일", "is_enterprise": "업종: 기업용 서비스",
          "is_biotech": "업종: 바이오"}

X = df[변수]
y = df["성공"]

# =========================================================
# 3. 학습용 60% / 검증용 20% / 평가용 20% 로 나누기
# =========================================================
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=1, stratify=y)
X_valid, X_test, y_valid, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=1, stratify=y_temp)

# =========================================================
# 4. 모델 학습
#    (@st.cache_resource: 화면을 바꿀 때마다 다시 학습하지 않도록 한 번만 실행)
# =========================================================
@st.cache_resource
def 모델_만들기():
    # 의사결정나무: max_depth 1~10 중 검증용 정확도가 가장 높은 깊이 선택
    학습점수 = []
    검증점수 = []
    for d in range(1, 11):
        tree = DecisionTreeClassifier(max_depth=d, random_state=1)
        tree.fit(X_train, y_train)
        학습점수.append(tree.score(X_train, y_train))
        검증점수.append(tree.score(X_valid, y_valid))
    최적깊이 = 검증점수.index(max(검증점수)) + 1
    tree = DecisionTreeClassifier(max_depth=최적깊이, random_state=1)
    tree.fit(X_train, y_train)

    # 인공신경망: 숫자 크기를 맞춰준 뒤(표준화) 학습
    scaler = StandardScaler()
    scaler.fit(X_train)
    ann = MLPClassifier(hidden_layer_sizes=(10,), max_iter=2000, random_state=1)
    ann.fit(scaler.transform(X_train), y_train)

    return tree, ann, scaler, 학습점수, 검증점수, 최적깊이

tree, ann, scaler, 학습점수, 검증점수, 최적깊이 = 모델_만들기()


# 성공 확률 계산: 의사결정나무와 인공신경망 확률의 평균
def 성공확률(표):
    확률_나무 = tree.predict_proba(표[변수])[:, 1]
    확률_신경망 = ann.predict_proba(scaler.transform(표[변수]))[:, 1]
    return (확률_나무 + 확률_신경망) / 2


# 등급 매기기
def 등급(확률):
    if 확률 >= 0.65:
        return "A"
    elif 확률 >= 0.5:
        return "B"
    else:
        return "C"

판정 = {"A": "✅ 선발 추천", "B": "🔄 멘토링 후 재심사", "C": "⏸️ 보류"}

# =========================================================
# 5. 화면 구성
# =========================================================
st.title("🚀 창공 AI 스카우터")
st.caption("IBK기업은행 창업육성 플랫폼 'IBK창공' 심사역을 위한 AI 스타트업 선발 보조 시스템")

if st.sidebar.button("로그아웃"):
    st.session_state.login = False
    st.rerun()

탭1, 탭2, 탭3, 탭4, 탭5, 탭6 = st.tabs(
    ["🏠 소개", "🚀 스타트업 진단", "🔧 성장 처방", "📋 일괄 심사", "📊 인사이트", "🤖 모델 성능"])

# ---------------- 탭1: 소개 ----------------
with 탭1:
    st.subheader("왜 필요한가요?")
    st.write("IBK창공은 전국 6개 센터에서 매년 200곳 넘는 혁신창업기업을 선발합니다. "
             "지원 기업이 많아 심사역 한 명이 검토해야 할 서류도 많습니다.")
    st.subheader("무엇을 해주나요?")
    c1, c2, c3 = st.columns(3)
    c1.info("**1차 스크리닝**\n\n투자·성장 지표를 넣으면 성공 가능성과 등급을 바로 보여줍니다.")
    c2.info("**성장 처방**\n\n창공의 어떤 지원이 성공 확률을 가장 많이 올리는지 보여줍니다.")
    c3.info("**일괄 심사**\n\n지원 기업 명단을 올리면 전체 순위표를 만들어 줍니다.")
    st.subheader("사용 방법")
    st.write("1. **스타트업 진단** 탭에서 지원 기업의 지표를 입력합니다.\n"
             "2. **성장 처방** 탭에서 어떤 지원이 가장 효과적인지 확인합니다.\n"
             "3. 여러 기업을 한 번에 보려면 **일괄 심사** 탭을 사용합니다.\n"
             "4. 최종 선발 여부는 심사역이 결정합니다. AI는 판단을 돕는 도구입니다.")
    st.subheader("등급 기준")
    st.table(pd.DataFrame({"등급": ["A", "B", "C"],
                           "성공 확률": ["65% 이상", "50% ~ 65%", "50% 미만"],
                           "판정": [판정["A"], 판정["B"], 판정["C"]]}))
    st.caption(f"학습 데이터: Kaggle 'Startup Success Prediction' (미국 스타트업 {len(df)}개, 성공 = 다른 기업에 인수)")

# ---------------- 탭2: 스타트업 진단 ----------------
with 탭2:
    st.subheader("지원 기업 정보 입력")
    a, b, c = st.columns(3)
    with a:
        기간 = st.number_input("첫 투자까지 걸린 기간(년)", 0.0, 20.0, 1.5, 0.5)
        라운드 = st.number_input("투자 라운드 수", 1, 10, 1)
        투자금 = st.number_input("총 투자금(만 달러)", 0, 50000, 500, 50)
    with b:
        마일스톤 = st.number_input("마일스톤 달성 수", 0, 10, 1)
        인맥 = st.number_input("핵심 인맥 수 (임원·자문·투자자)", 0, 60, 3)
        투자자수 = st.number_input("라운드당 평균 투자자 수", 1.0, 20.0, 2.0, 0.5)
    with c:
        vc = st.checkbox("VC 투자를 받았다")
        엔젤 = st.checkbox("엔젤 투자를 받았다")
        시리즈a = st.checkbox("시리즈A 투자를 받았다")
        시리즈b = st.checkbox("시리즈B 투자를 받았다")
        업종 = st.selectbox("업종", ["소프트웨어", "웹", "모바일", "기업용 서비스", "바이오", "기타"])

    # 입력값을 모델이 읽을 수 있는 표 한 줄로 만들기
    입력 = pd.DataFrame([{
        "age_first_funding_year": 기간,
        "funding_rounds": 라운드,
        "funding_total_usd": 투자금 * 10000,
        "milestones": 마일스톤,
        "relationships": 인맥,
        "avg_participants": 투자자수,
        "has_VC": int(vc), "has_angel": int(엔젤),
        "has_roundA": int(시리즈a), "has_roundB": int(시리즈b),
        "is_software": int(업종 == "소프트웨어"), "is_web": int(업종 == "웹"),
        "is_mobile": int(업종 == "모바일"), "is_enterprise": int(업종 == "기업용 서비스"),
        "is_biotech": int(업종 == "바이오"),
    }])

    확률 = 성공확률(입력)[0]
    확률_나무 = tree.predict_proba(입력[변수])[0][1]
    확률_신경망 = ann.predict_proba(scaler.transform(입력[변수]))[0][1]

    st.divider()
    st.subheader("진단 결과")
    m1, m2, m3 = st.columns(3)
    m1.metric("성공 확률", f"{확률*100:.1f}%")
    m2.metric("등급", 등급(확률))
    m3.metric("추천 판정", 판정[등급(확률)])
    st.progress(float(확률))
    st.caption(f"의사결정나무 {확률_나무*100:.1f}% · 인공신경망 {확률_신경망*100:.1f}% 의 평균입니다. "
               f"데이터 전체의 평균 성공률은 {y.mean()*100:.0f}%입니다.")

    # 판단 근거: 의사결정나무가 중요하게 본 지표 Top 3
    중요도 = pd.Series(tree.feature_importances_, index=변수).sort_values(ascending=False)
    st.write("**AI가 중요하게 본 지표 Top 3**")
    for 이름 in 중요도.index[:3]:
        st.write(f"- {한글이름[이름]} (중요도 {중요도[이름]*100:.0f}%)")

# ---------------- 탭3: 성장 처방 ----------------
with 탭3:
    st.subheader("창공 지원 프로그램별 효과")
    st.write("**스타트업 진단** 탭에 입력한 기업에 창공의 지원 프로그램을 하나씩 적용했을 때, "
             "성공 확률이 얼마나 오르는지 계산합니다.")

    # 지원 프로그램 = 기업 지표를 어떻게 바꾸는지
    프로그램 = {
        "🤝 네트워킹 (멘토·대기업·투자자 연결)": {"relationships": 인맥 + 3},
        "🎯 액셀러레이팅 (마일스톤 달성 지원)": {"milestones": 마일스톤 + 1},
        "💰 투자 연계 (후속 라운드 유치)": {"funding_rounds": 라운드 + 1},
        "🏦 VC 매칭 (IBK 출자 VC 연결)": {"has_VC": 1},
    }

    결과 = []
    for 이름, 변화 in 프로그램.items():
        새입력 = 입력.copy()
        for 열, 값 in 변화.items():
            새입력[열] = 값
        새확률 = 성공확률(새입력)[0]
        결과.append({"지원 프로그램": 이름,
                   "지원 후 성공 확률(%)": round(새확률 * 100, 1),
                   "상승폭(%p)": round((새확률 - 확률) * 100, 1)})
    결과표 = pd.DataFrame(결과).sort_values("상승폭(%p)", ascending=False)

    최고 = 결과표.iloc[0]
    최고확률 = 최고["지원 후 성공 확률(%)"] / 100
    k1, k2, k3 = st.columns(3)
    k1.metric(f"현재 성공 확률 (등급 {등급(확률)})", f"{확률*100:.1f}%")
    k2.metric("가장 효과적인 지원", 최고["지원 프로그램"].split(" (")[0])
    k3.metric(f"지원 후 성공 확률 (등급 {등급(최고확률)})", f"{최고확률*100:.1f}%",
              f"+{최고['상승폭(%p)']}%p")
    st.dataframe(결과표, hide_index=True, width="stretch",
                 column_config={"상승폭(%p)": st.column_config.ProgressColumn(
                     "상승폭(%p)", format="+%.1f%%p", min_value=0, max_value=30)})

    st.divider()
    st.subheader("직접 조정해 보기")
    st.write("여러 지원을 함께 했을 때의 효과를 확인합니다.")
    s1, s2 = st.columns(2)
    with s1:
        추가인맥 = st.slider("핵심 인맥 추가", 0, 15, 0)
        추가마일스톤 = st.slider("마일스톤 추가 달성", 0, 5, 0)
    with s2:
        추가라운드 = st.slider("투자 라운드 추가", 0, 3, 0)
        vc유치 = st.checkbox("VC 투자 유치", value=bool(vc))

    조정 = 입력.copy()
    조정["relationships"] = 인맥 + 추가인맥
    조정["milestones"] = 마일스톤 + 추가마일스톤
    조정["funding_rounds"] = 라운드 + 추가라운드
    조정["has_VC"] = int(vc유치)
    조정확률 = 성공확률(조정)[0]

    n1, n2 = st.columns(2)
    n1.metric("지원 후 성공 확률", f"{조정확률*100:.1f}%", f"{(조정확률-확률)*100:+.1f}%p")
    n2.metric("지원 후 등급", 등급(조정확률), f"현재 {등급(확률)} → {등급(조정확률)}", delta_color="off")

# ---------------- 탭4: 일괄 심사 ----------------
with 탭4:
    st.subheader("지원 기업 명단 한 번에 심사하기")
    st.write("기업 명단(CSV)을 올리면 모든 기업의 성공 확률과 등급을 계산해 순위표로 보여줍니다.")

    # 샘플 파일: 평가용 데이터 중 20개 기업 (정답은 빼고)
    샘플 = df.loc[X_test.index[:20], ["name"] + 변수]
    st.download_button("📥 샘플 명단 받기 (CSV)", 샘플.to_csv(index=False).encode("utf-8-sig"),
                       file_name="sample_applicants.csv", mime="text/csv")

    파일 = st.file_uploader("지원 기업 명단 올리기", type="csv")
    샘플사용 = st.checkbox("파일 없이 샘플 명단으로 바로 해보기")

    명단 = None
    if 파일 is not None:
        명단 = pd.read_csv(파일)
    elif 샘플사용:
        명단 = 샘플.copy()

    if 명단 is not None:
        빠진열 = [열 for 열 in ["name"] + 변수 if 열 not in 명단.columns]
        if len(빠진열) > 0:
            st.error(f"파일에 다음 열이 없습니다: {', '.join(빠진열)}. 샘플 명단과 같은 형식으로 올려주세요.")
        else:
            명단["성공 확률(%)"] = (성공확률(명단) * 100).round(1)
            명단["등급"] = [등급(p / 100) for p in 명단["성공 확률(%)"]]
            명단["판정"] = [판정[g] for g in 명단["등급"]]
            명단 = 명단.sort_values("성공 확률(%)", ascending=False)
            명단.insert(0, "순위", range(1, len(명단) + 1))

            g1, g2, g3, g4 = st.columns(4)
            g1.metric("전체 기업", f"{len(명단)}개")
            g2.metric("A 선발 추천", f"{(명단['등급'] == 'A').sum()}개")
            g3.metric("B 재심사", f"{(명단['등급'] == 'B').sum()}개")
            g4.metric("C 보류", f"{(명단['등급'] == 'C').sum()}개")

            보여줄표 = 명단[["순위", "name", "성공 확률(%)", "등급", "판정",
                         "relationships", "milestones", "funding_rounds"]]
            보여줄표 = 보여줄표.rename(columns={"name": "기업명", "relationships": "핵심 인맥 수",
                                          "milestones": "마일스톤", "funding_rounds": "투자 라운드"})
            st.dataframe(보여줄표, hide_index=True, width="stretch")
            st.download_button("📤 심사 결과 받기 (CSV)", 보여줄표.to_csv(index=False).encode("utf-8-sig"),
                               file_name="screening_result.csv", mime="text/csv")

# ---------------- 탭5: 인사이트 ----------------
with 탭5:
    st.subheader("성공한 스타트업 vs 폐업한 스타트업")
    비교열 = ["relationships", "milestones", "funding_rounds", "age_first_funding_year"]
    비교 = df.groupby("status")[비교열].mean().T
    비교.index = [한글이름[i] for i in 비교.index]
    비교 = 비교.rename(columns={"acquired": "인수 성공", "closed": "폐업"}).round(2)
    st.dataframe(비교, width="stretch")
    st.caption("성공한 기업은 폐업한 기업보다 핵심 인맥이 많고, 마일스톤을 더 많이 달성했습니다.")

    st.subheader("핵심 인맥 수에 따른 실제 성공률")
    df["인맥 구간"] = pd.cut(df["relationships"], [-1, 2, 5, 10, 100],
                         labels=["0~2명", "3~5명", "6~10명", "11명 이상"])
    구간 = df.groupby("인맥 구간", observed=False)["성공"].mean().mul(100).round(1).reset_index()
    구간.columns = ["핵심 인맥 수", "실제 성공률(%)"]
    st.bar_chart(구간, x="핵심 인맥 수", y="실제 성공률(%)", horizontal=True, sort=False)
    st.caption("인맥이 많을수록 성공률이 뚜렷하게 높아집니다. 창공의 네트워킹 지원이 중요한 이유입니다.")

    st.subheader("AI가 중요하게 본 지표 순위")
    중요표 = pd.DataFrame({"지표": [한글이름[i] for i in 중요도.index],
                        "중요도(%)": (중요도.values * 100).round(1)})
    중요표 = 중요표[중요표["중요도(%)"] > 0]
    st.bar_chart(중요표, x="지표", y="중요도(%)", horizontal=True, sort="-중요도(%)")

# ---------------- 탭6: 모델 성능 ----------------
with 탭6:
    st.subheader("① 데이터 나누기")
    d1, d2, d3 = st.columns(3)
    d1.metric("학습용 (60%)", f"{len(X_train)}개")
    d2.metric("검증용 (20%)", f"{len(X_valid)}개")
    d3.metric("평가용 (20%)", f"{len(X_test)}개")
    st.caption("학습용으로 모델을 만들고, 검증용으로 나무 깊이를 고르고, 평가용으로 최종 성능을 확인합니다.")

    st.subheader("② 과적합 확인 (의사결정나무 깊이별 정확도)")
    과적합 = pd.DataFrame({"깊이": range(1, 11), "학습용": 학습점수, "검증용": 검증점수})
    # 그래프용으로 표를 길게 바꾸기 (깊이, 구분, 정확도)
    과적합_긴표 = 과적합.melt(id_vars="깊이", var_name="구분", value_name="정확도")
    그래프 = alt.Chart(과적합_긴표).mark_line(point=True).encode(
        x=alt.X("깊이:O", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("정확도:Q", scale=alt.Scale(domain=[0.7, 0.95])),
        color=alt.Color("구분:N", scale=alt.Scale(domain=["학습용", "검증용"], range=["#9ca3af", "#dc2626"])))
    st.altair_chart(그래프, width="stretch")
    st.caption(f"깊이가 깊어질수록 학습용 정확도는 계속 오르지만 검증용은 어느 순간 멈추거나 떨어집니다(과적합). "
               f"검증용 정확도가 가장 높은 깊이 {최적깊이}를 선택했습니다.")

    st.subheader("③ 두 모델 비교 (평가용 데이터)")
    예측_나무 = tree.predict(X_test)
    예측_신경망 = ann.predict(scaler.transform(X_test))
    성능 = pd.DataFrame({
        "모델": ["의사결정나무", "인공신경망"],
        "정확도": [accuracy_score(y_test, 예측_나무), accuracy_score(y_test, 예측_신경망)],
        "정밀도": [precision_score(y_test, 예측_나무), precision_score(y_test, 예측_신경망)],
        "재현율": [recall_score(y_test, 예측_나무), recall_score(y_test, 예측_신경망)],
    }).round(3)
    st.dataframe(성능, hide_index=True, width="stretch")
    st.caption("정확도: 전체 중 맞힌 비율 · 정밀도: 성공이라고 예측한 기업 중 실제 성공 비율 · "
               "재현율: 실제 성공 기업 중 놓치지 않고 찾아낸 비율")

    st.write("**혼동행렬**")
    h1, h2 = st.columns(2)
    for 칸, 이름, 예측 in [(h1, "의사결정나무", 예측_나무), (h2, "인공신경망", 예측_신경망)]:
        행렬 = pd.DataFrame(confusion_matrix(y_test, 예측),
                          index=["실제 폐업", "실제 성공"], columns=["예측 폐업", "예측 성공"])
        칸.write(이름)
        칸.table(행렬)

    st.subheader("④ 등급 검증 (평가용 데이터)")
    검증표 = pd.DataFrame({"등급": [등급(p) for p in 성공확률(X_test)], "성공": y_test.values})
    검증표 = 검증표.groupby("등급").agg(기업수=("성공", "size"), 실제성공률=("성공", "mean")).reset_index()
    검증표["실제성공률"] = (검증표["실제성공률"] * 100).round(1)
    검증표 = 검증표.rename(columns={"기업수": "기업 수", "실제성공률": "실제 성공률(%)"})
    st.dataframe(검증표, hide_index=True, width="stretch")
    st.caption("모델이 처음 보는 평가용 기업에 등급을 매기고, 실제로 인수에 성공했는지 확인했습니다. "
               "등급이 높을수록 실제 성공률도 높아 등급 기준이 의미 있음을 보여줍니다.")

    st.subheader("⑤ 의사결정나무 구조 (위쪽 3단계)")
    fig, ax = plt.subplots(figsize=(20, 8))
    plot_tree(tree, max_depth=2, feature_names=변수, class_names=["closed", "acquired"],
              filled=True, rounded=True, fontsize=10, ax=ax)
    st.pyplot(fig)
