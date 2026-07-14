from pathlib import Path
import re

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="인구 구조 쌍둥이 지역 찾기",
    page_icon="👥",
    layout="wide",
)

DATA_FILE = "202606_202606_연령별인구현황_월간.csv"


@st.cache_data(show_spinner=False)
def load_data(file_path: str) -> tuple[pd.DataFrame, list[str]]:
    """행정안전부 연령별 인구 CSV를 읽고 분석용 열을 생성한다."""
    encodings = ["cp949", "euc-kr", "utf-8-sig", "utf-8"]
    last_error = None

    for encoding in encodings:
        try:
            raw = pd.read_csv(file_path, encoding=encoding, dtype=str, low_memory=False)
            break
        except (UnicodeDecodeError, LookupError) as error:
            last_error = error
    else:
        raise RuntimeError(f"CSV 인코딩을 확인할 수 없습니다: {last_error}")

    raw.columns = raw.columns.str.strip()
    region_col = "행정구역"
    if region_col not in raw.columns:
        raise ValueError("CSV에서 '행정구역' 열을 찾지 못했습니다.")

    # '계' 기준의 0세~100세 이상 열만 선택한다.
    age_pattern = re.compile(r"^\d{4}년\d{2}월_계_(\d+세|100세 이상)$")
    age_columns = [column for column in raw.columns if age_pattern.match(column)]
    age_columns.sort(key=age_sort_key)

    if not age_columns:
        raise ValueError("연령별 인구 열을 찾지 못했습니다.")

    total_candidates = [
        column for column in raw.columns if re.match(r"^\d{4}년\d{2}월_계_총인구수$", column)
    ]
    if not total_candidates:
        raise ValueError("총인구수 열을 찾지 못했습니다.")
    total_col = total_candidates[0]

    data = raw[[region_col, total_col, *age_columns]].copy()
    data["지역코드"] = data[region_col].str.extract(r"\((\d{10})\)", expand=False)
    data["지역명"] = data[region_col].str.replace(r"\s*\(\d{10}\)\s*$", "", regex=True).str.strip()
    data["행정단계"] = data.apply(
        lambda row: classify_admin_level(row["지역코드"], row["지역명"]), axis=1
    )

    numeric_columns = [total_col, *age_columns]
    for column in numeric_columns:
        data[column] = pd.to_numeric(
            data[column].str.replace(",", "", regex=False).str.strip(),
            errors="coerce",
        ).fillna(0)

    data = data[data[total_col] > 0].reset_index(drop=True)
    data.rename(columns={total_col: "총인구수"}, inplace=True)

    # 연령별 인구 비율: 지역 규모보다 인구 구조의 모양을 비교하기 위한 핵심 값
    proportions = data[age_columns].div(data["총인구수"], axis=0).fillna(0)
    proportion_columns = [f"비율_{column}" for column in age_columns]
    proportions.columns = proportion_columns
    data = pd.concat([data, proportions], axis=1)

    return data, age_columns


def age_sort_key(column: str) -> int:
    match = re.search(r"_(\d+)세", column)
    return int(match.group(1)) if match else 100


def classify_admin_level(code: str, name: str) -> str:
    """행정구역 코드와 명칭을 이용해 비교 단계를 분류한다."""
    if not isinstance(code, str) or len(code) != 10:
        return "기타"

    if code.endswith("00000000"):
        return "시·도"
    if code.endswith("00000"):
        return "시·군·구"

    # 세종특별자치시처럼 시·군·구 단계가 생략된 지역의 읍면동도 포함한다.
    return "읍·면·동"


def build_age_groups(age_columns: list[str], group_size: int) -> dict[str, list[str]]:
    """1세 단위 열을 사용자가 선택한 연령 구간으로 묶는다."""
    groups: dict[str, list[str]] = {}

    if group_size == 1:
        for column in age_columns:
            label = column.split("_계_")[-1]
            groups[label] = [column]
        return groups

    regular_columns = [column for column in age_columns if "100세 이상" not in column]
    for start in range(0, 100, group_size):
        end = min(start + group_size - 1, 99)
        selected = [
            column
            for column in regular_columns
            if start <= age_sort_key(column) <= end
        ]
        if selected:
            groups[f"{start}~{end}세"] = selected

    hundred_plus = [column for column in age_columns if "100세 이상" in column]
    if hundred_plus:
        groups["100세 이상"] = hundred_plus

    return groups


def make_feature_matrix(
    frame: pd.DataFrame,
    age_columns: list[str],
    group_size: int,
    standardize: bool,
) -> tuple[np.ndarray, list[str]]:
    groups = build_age_groups(age_columns, group_size)
    feature_frame = pd.DataFrame(index=frame.index)

    for label, columns in groups.items():
        feature_frame[label] = frame[columns].sum(axis=1).div(frame["총인구수"])

    matrix = feature_frame.to_numpy(dtype=float)
    if standardize:
        matrix = StandardScaler().fit_transform(matrix)

    return matrix, list(groups.keys())


def calculate_twins(
    candidates: pd.DataFrame,
    selected_index: int,
    age_columns: list[str],
    group_size: int,
    standardize: bool,
    population_weight: float,
) -> pd.DataFrame:
    """코사인 유사도에 선택적 인구 규모 유사도를 결합한다."""
    matrix, _ = make_feature_matrix(candidates, age_columns, group_size, standardize)
    selected_position = candidates.index.get_loc(selected_index)

    structure_similarity = cosine_similarity(
        matrix[selected_position].reshape(1, -1), matrix
    )[0]

    selected_population = candidates.loc[selected_index, "총인구수"]
    population_ratio = np.minimum(
        candidates["총인구수"].to_numpy() / selected_population,
        selected_population / candidates["총인구수"].to_numpy(),
    )

    final_similarity = (
        structure_similarity * (1 - population_weight)
        + population_ratio * population_weight
    )

    result = candidates[["지역명", "행정단계", "총인구수"]].copy()
    result["인구구조유사도"] = structure_similarity * 100
    result["인구규모유사도"] = population_ratio * 100
    result["종합유사도"] = final_similarity * 100
    result["총인구차이"] = result["총인구수"] - selected_population
    result = result.drop(index=selected_index)
    result = result.sort_values("종합유사도", ascending=False)
    return result


def profile_long(
    data: pd.DataFrame,
    region_indices: list[int],
    age_columns: list[str],
    group_size: int,
) -> pd.DataFrame:
    groups = build_age_groups(age_columns, group_size)
    records = []

    for index in region_indices:
        row = data.loc[index]
        for label, columns in groups.items():
            count = row[columns].sum()
            records.append(
                {
                    "지역명": row["지역명"],
                    "연령구간": label,
                    "인구수": count,
                    "인구비율": count / row["총인구수"] * 100,
                }
            )

    return pd.DataFrame(records)


st.title("👥 인구 구조 쌍둥이 지역 찾기")
st.caption(
    "선택한 지역과 연령별 인구 비율의 형태가 가장 비슷한 지역을 찾아 비교합니다. "
    "기본 분석은 총인구 규모가 아니라 인구 구조에 초점을 둡니다."
)

file_path = Path(__file__).parent / DATA_FILE
if not file_path.exists():
    st.error(
        f"데이터 파일을 찾지 못했습니다. GitHub에서 main.py와 같은 폴더에 "
        f"'{DATA_FILE}' 파일이 있는지 확인해 주세요."
    )
    st.stop()

try:
    data, age_columns = load_data(str(file_path))
except Exception as error:
    st.exception(error)
    st.stop()

with st.sidebar:
    st.header("분석 설정")

    admin_levels = [level for level in ["시·도", "시·군·구", "읍·면·동"] if level in data["행정단계"].unique()]
    selected_level = st.selectbox("찾을 지역의 행정단계", admin_levels, index=min(1, len(admin_levels) - 1))

    level_data = data[data["행정단계"] == selected_level]
    region_options = level_data.sort_values("지역명")["지역명"].tolist()
    selected_region = st.selectbox(
        "궁금한 지역",
        region_options,
        index=0,
        help="같은 이름이 있을 수 있으므로 전체 행정구역명이 표시됩니다.",
    )

    compare_scope = st.radio(
        "비교 범위",
        ["같은 행정단계만", "모든 행정단계"],
        horizontal=True,
    )

    group_label = st.select_slider(
        "연령 구간",
        options=["1세 단위", "5세 단위", "10세 단위"],
        value="5세 단위",
        help="세분화할수록 작은 연령 차이까지 반영됩니다.",
    )
    group_size = {"1세 단위": 1, "5세 단위": 5, "10세 단위": 10}[group_label]

    min_population = st.number_input(
        "비교 지역 최소 인구",
        min_value=0,
        max_value=int(data["총인구수"].max()),
        value=1000 if selected_level == "읍·면·동" else 10000,
        step=1000,
        help="인구가 지나치게 적어 비율 변동이 큰 지역을 제외할 수 있습니다.",
    )

    population_weight_percent = st.slider(
        "총인구 규모 반영 비율",
        min_value=0,
        max_value=50,
        value=0,
        step=5,
        format="%d%%",
        help="0%이면 연령 구조만 비교합니다. 값을 높이면 인구 규모가 비슷한 지역을 더 우선합니다.",
    )

    standardize = st.toggle(
        "희소 연령대 차이 강조",
        value=False,
        help="켜면 지역 간 차이가 작은 연령대도 상대적으로 더 크게 반영합니다.",
    )

    top_n = st.slider("쌍둥이 후보 수", 3, 20, 10)

selected_index = level_data[level_data["지역명"] == selected_region].index[0]
selected_row = data.loc[selected_index]

if compare_scope == "같은 행정단계만":
    candidates = data[data["행정단계"] == selected_level].copy()
else:
    candidates = data.copy()

candidates = candidates[candidates["총인구수"] >= min_population].copy()
if selected_index not in candidates.index:
    candidates = pd.concat([candidates, data.loc[[selected_index]]]).drop_duplicates()

if len(candidates) < 2:
    st.warning("현재 조건에서 비교 가능한 지역이 부족합니다. 최소 인구 조건을 낮춰 주세요.")
    st.stop()

results = calculate_twins(
    candidates=candidates,
    selected_index=selected_index,
    age_columns=age_columns,
    group_size=group_size,
    standardize=standardize,
    population_weight=population_weight_percent / 100,
)
top_results = results.head(top_n)
best_twin_name = top_results.iloc[0]["지역명"]
best_twin_index = data[data["지역명"] == best_twin_name].index[0]

metric1, metric2, metric3, metric4 = st.columns(4)
metric1.metric("선택 지역", selected_region)
metric2.metric("총인구", f"{int(selected_row['총인구수']):,}명")
metric3.metric("가장 닮은 지역", best_twin_name)
metric4.metric("최고 종합 유사도", f"{top_results.iloc[0]['종합유사도']:.2f}%")

ranking_tab, comparison_tab, detail_tab, method_tab = st.tabs(
    ["🏆 쌍둥이 순위", "📈 인구 구조 비교", "🔎 상세 탐색", "ℹ️ 분석 방법"]
)

with ranking_tab:
    chart_data = top_results.reset_index(drop=True).sort_values("종합유사도")
    fig_rank = px.bar(
        chart_data,
        x="종합유사도",
        y="지역명",
        orientation="h",
        text="종합유사도",
        custom_data=["총인구수", "인구구조유사도", "인구규모유사도", "행정단계"],
        title=f"{selected_region}과 닮은 지역 TOP {top_n}",
        labels={"종합유사도": "종합 유사도(%)", "지역명": "지역"},
    )
    fig_rank.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside",
        hovertemplate=(
            "<b>%{y}</b><br>종합 유사도: %{x:.2f}%<br>"
            "총인구: %{customdata[0]:,.0f}명<br>"
            "인구 구조 유사도: %{customdata[1]:.2f}%<br>"
            "인구 규모 유사도: %{customdata[2]:.2f}%<br>"
            "행정단계: %{customdata[3]}<extra></extra>"
        ),
    )
    fig_rank.update_layout(height=max(450, top_n * 38), xaxis_range=[max(0, chart_data["종합유사도"].min() - 3), 101])
    st.plotly_chart(fig_rank, use_container_width=True)

    display_table = top_results.reset_index(drop=True).copy()
    display_table.index = display_table.index + 1
    display_table.index.name = "순위"
    display_table["총인구수"] = display_table["총인구수"].map(lambda value: f"{int(value):,}명")
    display_table["총인구차이"] = display_table["총인구차이"].map(lambda value: f"{int(value):+,}명")
    for column in ["인구구조유사도", "인구규모유사도", "종합유사도"]:
        display_table[column] = display_table[column].map(lambda value: f"{value:.2f}%")

    st.dataframe(
        display_table[["지역명", "행정단계", "총인구수", "총인구차이", "인구구조유사도", "인구규모유사도", "종합유사도"]],
        use_container_width=True,
    )

    csv_download = top_results.reset_index(drop=True).to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "쌍둥이 지역 결과 CSV 다운로드",
        data=csv_download,
        file_name=f"{selected_region}_쌍둥이지역.csv",
        mime="text/csv",
    )

with comparison_tab:
    compare_names = st.multiselect(
        "함께 비교할 지역",
        options=top_results["지역명"].tolist(),
        default=[best_twin_name],
        max_selections=5,
    )
    comparison_indices = [selected_index] + [data[data["지역명"] == name].index[0] for name in compare_names]
    profile = profile_long(data, comparison_indices, age_columns, group_size)

    fig_line = px.line(
        profile,
        x="연령구간",
        y="인구비율",
        color="지역명",
        markers=True,
        title="연령별 인구 비율 곡선",
        labels={"인구비율": "총인구 대비 비율(%)", "연령구간": "연령"},
        hover_data={"인구수": ":,.0f", "인구비율": ":.2f"},
    )
    fig_line.update_layout(height=560, hovermode="x unified")
    fig_line.update_xaxes(type="category", categoryorder="array", categoryarray=list(profile["연령구간"].drop_duplicates()))
    st.plotly_chart(fig_line, use_container_width=True)

    selected_profile = profile[profile["지역명"] == selected_region][["연령구간", "인구비율"]].rename(
        columns={"인구비율": "선택지역비율"}
    )
    difference_frames = []
    for name in compare_names:
        twin_profile = profile[profile["지역명"] == name][["연령구간", "인구비율"]].rename(
            columns={"인구비율": "비교지역비율"}
        )
        merged = selected_profile.merge(twin_profile, on="연령구간")
        merged["비율차이"] = merged["비교지역비율"] - merged["선택지역비율"]
        merged["지역명"] = name
        difference_frames.append(merged)

    if difference_frames:
        differences = pd.concat(difference_frames, ignore_index=True)
        fig_diff = px.bar(
            differences,
            x="연령구간",
            y="비율차이",
            color="지역명",
            barmode="group",
            title=f"{selected_region} 대비 연령별 비율 차이",
            labels={"비율차이": "비교 지역 - 선택 지역(%p)", "연령구간": "연령"},
        )
        fig_diff.add_hline(y=0, line_dash="dash")
        fig_diff.update_layout(height=500)
        st.plotly_chart(fig_diff, use_container_width=True)

with detail_tab:
    x_axis = st.selectbox(
        "산점도 X축",
        ["총인구수", "유소년 비율", "청년 비율", "고령인구 비율"],
        index=0,
    )

    scatter_data = results.reset_index().rename(columns={"index": "원본인덱스"}).copy()

    def age_share(frame: pd.DataFrame, start: int, end: int) -> pd.Series:
        selected = [column for column in age_columns if start <= age_sort_key(column) <= end]
        return frame[selected].sum(axis=1).div(frame["총인구수"]) * 100

    source_rows = data.loc[scatter_data["원본인덱스"]]
    scatter_data["유소년 비율"] = age_share(source_rows, 0, 14).to_numpy()
    scatter_data["청년 비율"] = age_share(source_rows, 15, 34).to_numpy()
    scatter_data["고령인구 비율"] = age_share(source_rows, 65, 100).to_numpy()

    fig_scatter = px.scatter(
        scatter_data,
        x=x_axis,
        y="인구구조유사도",
        size="총인구수",
        color="행정단계",
        hover_name="지역명",
        hover_data={
            "종합유사도": ":.2f",
            "인구구조유사도": ":.2f",
            "총인구수": ":,.0f",
            "유소년 비율": ":.2f",
            "청년 비율": ":.2f",
            "고령인구 비율": ":.2f",
        },
        title="전체 비교 지역 탐색",
        labels={"인구구조유사도": "인구 구조 유사도(%)"},
        size_max=35,
    )
    if x_axis == "총인구수":
        fig_scatter.update_xaxes(type="log", title="총인구수(로그 축)")
    fig_scatter.update_layout(height=620)
    st.plotly_chart(fig_scatter, use_container_width=True)

    st.markdown("#### 선택 지역과 1위 쌍둥이 지역의 핵심 인구 지표")
    selected_and_twin = data.loc[[selected_index, best_twin_index], ["지역명", "총인구수"]].copy()
    source = data.loc[[selected_index, best_twin_index]]
    selected_and_twin["유소년(0~14세)"] = age_share(source, 0, 14).to_numpy()
    selected_and_twin["청년(15~34세)"] = age_share(source, 15, 34).to_numpy()
    selected_and_twin["생산연령(15~64세)"] = age_share(source, 15, 64).to_numpy()
    selected_and_twin["고령(65세 이상)"] = age_share(source, 65, 100).to_numpy()

    for column in selected_and_twin.columns[2:]:
        selected_and_twin[column] = selected_and_twin[column].map(lambda value: f"{value:.2f}%")
    selected_and_twin["총인구수"] = selected_and_twin["총인구수"].map(lambda value: f"{int(value):,}명")
    st.dataframe(selected_and_twin, hide_index=True, use_container_width=True)

with method_tab:
    st.markdown(
        """
        ### 어떻게 쌍둥이 지역을 찾나요?

        1. 각 지역의 연령별 인구수를 총인구수로 나누어 **연령별 인구 비율**을 계산합니다.
        2. 선택한 연령 구간(1세·5세·10세)에 따라 비율 벡터를 만듭니다.
        3. 선택 지역과 다른 지역 사이의 **코사인 유사도**를 계산합니다.
        4. 총인구 규모 반영 비율이 0%보다 크면 인구 규모 유사도를 함께 반영합니다.

        코사인 유사도는 두 지역의 인구 피라미드가 같은 방향과 형태를 가질수록 100%에 가까워집니다.
        기본값에서는 지역의 절대 인구수가 달라도 연령 구성 비율이 비슷하면 높은 순위를 받을 수 있습니다.

        #### 해석할 때 주의할 점
        - 인구가 매우 적은 지역은 소수 인원의 변화로 비율이 크게 달라질 수 있습니다.
        - 행정단계가 다른 지역을 함께 비교하면 지역 기능과 규모가 크게 다른 결과가 나올 수 있습니다.
        - 유사도가 높다는 것은 연령 구조가 비슷하다는 뜻이며, 산업·소득·주거환경까지 같다는 뜻은 아닙니다.
        """
    )

st.caption("데이터 파일: 행정안전부 주민등록 인구통계 연령별 인구현황 월간 CSV")
