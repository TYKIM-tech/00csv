"""
CSV 데이터 분석 + AI 요약 웹앱
Streamlit을 사용한 데이터 분석 및 리포트 생성 애플리케이션
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
from typing import Dict, Any
import plotly.express as px
import plotly.graph_objects as go

# 로컬 모듈 임포트
from data_analyzer import DataAnalyzer
from ai_summarizer import AISummarizer
from chart_generator import ChartGenerator
from risk_analyzer import RiskAnalyzer

# 페이지 설정
st.set_page_config(
    page_title="CSV 데이터 분석 도구",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS 스타일
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 1.5rem;
        font-weight: bold;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .success-message {
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #c3e6cb;
    }
    .warning-message {
        background-color: #fff3cd;
        color: #856404;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #ffeaa7;
    }
</style>
""", unsafe_allow_html=True)

def main():
    """메인 함수"""
    
    # 헤더
    st.markdown('<h1 class="main-header">📊 CSV 데이터 분석 도구</h1>', unsafe_allow_html=True)
    st.markdown("---")
    
    # 사이드바 설정
    setup_sidebar()
    
    # 메인 컨텐츠
    if 'df' not in st.session_state:
        show_upload_section()
    else:
        show_analysis_section()

def setup_sidebar():
    """사이드바 설정"""
    st.sidebar.title("⚙️ 설정")
    
    # API 설정
    st.sidebar.subheader("AI API 설정")
    api_type = st.sidebar.selectbox(
        "API 선택",
        ["openai", "gemini"],
        help="데이터 요약에 사용할 AI API를 선택하세요"
    )
    
    if api_type == "openai":
        api_key = st.sidebar.text_input(
            "OpenAI API Key",
            type="password",
            help="OpenAI API 키를 입력하세요"
        )
        if api_key:
            os.environ["OPENAI_API_KEY"] = api_key
    else:
        api_key = st.sidebar.text_input(
            "Google API Key",
            type="password",
            help="Google API 키를 입력하세요"
        )
        if api_key:
            os.environ["GOOGLE_API_KEY"] = api_key
    
    # 세션 상태에 저장
    st.session_state.api_type = api_type
    st.session_state.api_key = api_key
    
    # 차트 설정
    st.sidebar.subheader("차트 설정")
    chart_theme = st.sidebar.selectbox(
        "차트 테마",
        ["plotly", "plotly_white", "plotly_dark", "ggplot2", "seaborn", "simple_white"],
        index=0
    )
    st.session_state.chart_theme = chart_theme
    
    # 데이터 초기화 버튼
    if st.sidebar.button("🔄 새 데이터 업로드"):
        clear_session_state()

def show_upload_section():
    """파일 업로드 섹션"""
    st.markdown('<h2 class="section-header">📁 CSV 파일 업로드</h2>', unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "CSV 파일을 선택하거나 드래그하여 업로드하세요",
        type=['csv'],
        help="최대 200MB까지 업로드 가능합니다"
    )
    
    if uploaded_file is not None:
        try:
            # CSV 파일 읽기
            df = pd.read_csv(uploaded_file)
            
            # 세션 상태에 저장
            st.session_state.df = df
            st.session_state.uploaded_file_name = uploaded_file.name
            
            st.success(f"✅ 파일이 성공적으로 업로드되었습니다: {uploaded_file.name}")
            st.info(f"📊 데이터 크기: {df.shape[0]:,}행 × {df.shape[1]}열")
            
            # 데이터 미리보기
            st.subheader("📋 데이터 미리보기")
            st.dataframe(df.head(10), use_container_width=True)
            
        except Exception as e:
            st.error(f"❌ 파일 업로드 중 오류가 발생했습니다: {str(e)}")

def show_analysis_section():
    """데이터 분석 섹션"""
    df = st.session_state.df
    
    # 탭 생성
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 데이터 개요", "📈 차트 분석", "🚨 위험지역 분석", "🤖 AI 요약", "📋 상세 통계"])
    
    with tab1:
        show_data_overview(df)
    
    with tab2:
        show_chart_analysis(df)
    
    with tab3:
        show_risk_analysis(df)
    
    with tab4:
        show_ai_summary(df)
    
    with tab5:
        show_detailed_statistics(df)

def show_data_overview(df):
    """데이터 개요 표시"""
    st.markdown('<h2 class="section-header">📊 데이터 개요</h2>', unsafe_allow_html=True)
    
    # 데이터 분석기 초기화
    analyzer = DataAnalyzer(df)
    
    # 기본 정보
    basic_info = analyzer.get_basic_info()
    quality_report = analyzer.get_data_quality_report()
    
    # 메트릭 카드들
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("총 행 수", f"{basic_info['shape'][0]:,}")
    
    with col2:
        st.metric("총 열 수", basic_info['shape'][1])
    
    with col3:
        st.metric("수치형 변수", f"{quality_report['numeric_columns_count']}개")
    
    with col4:
        st.metric("데이터 완성도", f"{quality_report['completeness_rate']:.1f}%")
    
    # 데이터 품질 정보
    st.subheader("🔍 데이터 품질")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**누락값 현황**")
        missing_data = pd.DataFrame({
            '컬럼': list(basic_info['missing_values'].keys()),
            '누락값 개수': list(basic_info['missing_values'].values())
        })
        missing_data = missing_data[missing_data['누락값 개수'] > 0].sort_values('누락값 개수', ascending=False)
        
        if len(missing_data) > 0:
            st.dataframe(missing_data, use_container_width=True)
        else:
            st.success("✅ 누락값이 없습니다!")
    
    with col2:
        st.markdown("**데이터 타입**")
        dtype_data = pd.DataFrame({
            '컬럼': list(basic_info['dtypes'].keys()),
            '데이터 타입': [str(dtype) for dtype in basic_info['dtypes'].values()]
        })
        st.dataframe(dtype_data, use_container_width=True)
    
    # 이상치 탐지
    st.subheader("🚨 이상치 탐지")
    outliers = analyzer.detect_outliers()
    
    outlier_summary = []
    for col, indices in outliers.items():
        if indices:
            outlier_summary.append({
                '컬럼': col,
                '이상치 개수': len(indices),
                '비율': f"{len(indices)/len(df)*100:.2f}%"
            })
    
    if outlier_summary:
        outlier_df = pd.DataFrame(outlier_summary)
        st.dataframe(outlier_df, use_container_width=True)
    else:
        st.success("✅ 이상치가 발견되지 않았습니다!")

def show_chart_analysis(df):
    """차트 분석 표시"""
    st.markdown('<h2 class="section-header">📈 차트 분석</h2>', unsafe_allow_html=True)
    
    # 차트 생성기 초기화
    chart_gen = ChartGenerator(df)
    
    # 차트 생성
    charts = chart_gen.create_summary_charts()
    
    # 대시보드
    if 'dashboard' in charts:
        st.subheader("📊 데이터 분석 대시보드")
        st.plotly_chart(charts['dashboard'], use_container_width=True)
    
    # 개별 차트들
    col1, col2 = st.columns(2)
    
    with col1:
        if 'distribution' in charts:
            st.subheader("📊 분포 차트")
            st.plotly_chart(charts['distribution'], use_container_width=True)
        
        if 'bar' in charts:
            st.subheader("📊 막대 차트")
            st.plotly_chart(charts['bar'], use_container_width=True)
    
    with col2:
        if 'correlation' in charts:
            st.subheader("🔥 상관관계 히트맵")
            st.plotly_chart(charts['correlation'], use_container_width=True)
        
        if 'pie' in charts:
            st.subheader("🥧 파이 차트")
            st.plotly_chart(charts['pie'], use_container_width=True)
    
    # 산점도 (수치형 변수가 2개 이상인 경우)
    if 'scatter' in charts:
        st.subheader("🔍 산점도")
        st.plotly_chart(charts['scatter'], use_container_width=True)

def show_ai_summary(df):
    """AI 요약 표시"""
    st.markdown('<h2 class="section-header">🤖 AI 요약 리포트</h2>', unsafe_allow_html=True)
    
    # 기본 인사이트 표시 (API 키 없이도)
    st.subheader("💡 주요 인사이트")
    analyzer = DataAnalyzer(df)
    basic_info = analyzer.get_basic_info()
    quality_report = analyzer.get_data_quality_report()
    
    # 분석 결과 수집
    analysis_results = {
        'descriptive_stats': analyzer.get_descriptive_stats(),
        'top_correlations': analyzer.get_top_correlations(),
        'outliers': analyzer.detect_outliers(),
        'categorical_summary': analyzer.get_categorical_summary()
    }
    
    # 데이터 요약 정보
    data_summary = {
        'shape': basic_info['shape'],
        'numeric_columns_count': quality_report['numeric_columns_count'],
        'categorical_columns_count': quality_report['categorical_columns_count'],
        'completeness_rate': quality_report['completeness_rate']
    }
    
    # 기본 인사이트 생성
    summarizer = AISummarizer(api_type="openai", api_key="dummy")  # 더미 키로 인사이트만 생성
    insights = summarizer.generate_insights(data_summary, analysis_results)
    st.markdown(insights)
    
    # 기본 요약 표시
    st.subheader("📋 기본 데이터 요약")
    basic_summary = summarizer.generate_summary(data_summary, analysis_results)
    st.markdown(basic_summary)
    
    # API 키 확인
    if not st.session_state.api_key:
        st.warning("⚠️ 상세한 AI 요약을 사용하려면 사이드바에서 API 키를 입력해주세요.")
        st.info("💡 API 키 없이도 기본 데이터 분석과 차트 생성은 모두 사용 가능합니다.")
        return
    
    # 분석 실행 버튼
    if st.button("🚀 AI 요약 생성", type="primary"):
        with st.spinner("AI가 데이터를 분석하고 요약을 생성하고 있습니다..."):
            try:
                # 데이터 분석
                analyzer = DataAnalyzer(df)
                basic_info = analyzer.get_basic_info()
                quality_report = analyzer.get_data_quality_report()
                
                # 분석 결과 수집
                analysis_results = {
                    'descriptive_stats': analyzer.get_descriptive_stats(),
                    'top_correlations': analyzer.get_top_correlations(),
                    'outliers': analyzer.detect_outliers(),
                    'categorical_summary': analyzer.get_categorical_summary()
                }
                
                # 데이터 요약 정보
                data_summary = {
                    'shape': basic_info['shape'],
                    'numeric_columns_count': quality_report['numeric_columns_count'],
                    'categorical_columns_count': quality_report['categorical_columns_count'],
                    'completeness_rate': quality_report['completeness_rate']
                }
                
                # AI 요약 생성
                summarizer = AISummarizer(
                    api_type=st.session_state.api_type,
                    api_key=st.session_state.api_key
                )
                
                # 상세 요약
                detailed_summary = summarizer.generate_summary(data_summary, analysis_results)
                
                # 인사이트
                insights = summarizer.generate_insights(data_summary, analysis_results)
                
                # 결과 표시
                st.subheader("📝 상세 요약")
                st.markdown(detailed_summary)
                
                st.subheader("💡 주요 인사이트")
                st.markdown(insights)
                
                # 세션 상태에 저장
                st.session_state.ai_summary = detailed_summary
                st.session_state.insights = insights
                
            except Exception as e:
                st.error(f"❌ AI 요약 생성 중 오류가 발생했습니다: {str(e)}")
    
    # 이전에 생성된 요약이 있는 경우 표시
    if 'ai_summary' in st.session_state:
        st.subheader("📝 상세 요약")
        st.markdown(st.session_state.ai_summary)
        
        st.subheader("💡 주요 인사이트")
        st.markdown(st.session_state.insights)

def show_detailed_statistics(df):
    """상세 통계 표시"""
    st.markdown('<h2 class="section-header">📋 상세 통계</h2>', unsafe_allow_html=True)
    
    analyzer = DataAnalyzer(df)
    
    # 기술통계
    st.subheader("📊 기술통계")
    desc_stats = analyzer.get_descriptive_stats()
    if not desc_stats.empty:
        st.dataframe(desc_stats, use_container_width=True)
    else:
        st.info("수치형 변수가 없습니다.")
    
    # 상관관계
    st.subheader("🔗 상관관계")
    corr_matrix = analyzer.get_correlation_matrix()
    if not corr_matrix.empty:
        st.dataframe(corr_matrix, use_container_width=True)
        
        # 상위 상관관계
        top_correlations = analyzer.get_top_correlations(5)
        if top_correlations:
            st.subheader("🔥 상위 상관관계")
            corr_data = []
            for var1, var2, corr in top_correlations:
                corr_data.append({
                    '변수1': var1,
                    '변수2': var2,
                    '상관계수': f"{corr:.3f}",
                    '강도': "강함" if abs(corr) > 0.7 else "보통" if abs(corr) > 0.3 else "약함"
                })
            st.dataframe(pd.DataFrame(corr_data), use_container_width=True)
    else:
        st.info("상관관계를 계산할 수 있는 수치형 변수가 충분하지 않습니다.")
    
    # 범주형 변수 요약
    cat_summary = analyzer.get_categorical_summary()
    if cat_summary:
        st.subheader("📝 범주형 변수 요약")
        for col, info in cat_summary.items():
            with st.expander(f"📋 {col}"):
                st.write(f"**고유값 개수:** {info['unique_count']}")
                st.write(f"**최빈값:** {info['most_frequent']}")
                st.write(f"**누락값 개수:** {info['missing_count']}")
                
                if info['frequency']:
                    st.write("**상위 빈도수:**")
                    freq_df = pd.DataFrame(list(info['frequency'].items()), 
                                         columns=['값', '빈도수'])
                    st.dataframe(freq_df, use_container_width=True)

def show_risk_analysis(df):
    """위험지역 분석 표시"""
    st.markdown('<h2 class="section-header">🚨 위험지역 분석</h2>', unsafe_allow_html=True)
    
    # 위험지역 분석기 초기화
    risk_analyzer = RiskAnalyzer(df)
    
    # 컬럼 선택 섹션
    st.subheader("📋 위험도 지표 설정")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**수치형 컬럼 선택**")
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # 각 지표별 컬럼 선택
        population_col = st.selectbox(
            "인구밀도 컬럼",
            ["선택안함"] + numeric_cols,
            help="인구밀도가 높을수록 위험도가 높아집니다"
        )
        
        crime_col = st.selectbox(
            "범죄율 컬럼",
            ["선택안함"] + numeric_cols,
            help="범죄율이 높을수록 위험도가 높아집니다"
        )
        
        accident_col = st.selectbox(
            "사고율 컬럼",
            ["선택안함"] + numeric_cols,
            help="사고율이 높을수록 위험도가 높아집니다"
        )
    
    with col2:
        st.markdown("**추가 지표 선택**")
        
        fire_col = st.selectbox(
            "화재율 컬럼",
            ["선택안함"] + numeric_cols,
            help="화재 발생률이 높을수록 위험도가 높아집니다"
        )
        
        disaster_col = st.selectbox(
            "재해율 컬럼",
            ["선택안함"] + numeric_cols,
            help="자연재해 위험도가 높을수록 위험도가 높아집니다"
        )
        
        # 가중치 설정
        st.markdown("**지표별 가중치 설정**")
        use_custom_weights = st.checkbox("사용자 정의 가중치 사용")
    
    # 가중치 설정
    custom_weights = None
    if use_custom_weights:
        st.markdown("**가중치 설정 (총합이 1.0이 되도록 설정)**")
        weight_col1, weight_col2 = st.columns(2)
        
        with weight_col1:
            pop_weight = st.slider("인구밀도 가중치", 0.0, 1.0, 0.2, 0.1)
            crime_weight = st.slider("범죄율 가중치", 0.0, 1.0, 0.25, 0.05)
            accident_weight = st.slider("사고율 가중치", 0.0, 1.0, 0.2, 0.05)
        
        with weight_col2:
            fire_weight = st.slider("화재율 가중치", 0.0, 1.0, 0.15, 0.05)
            disaster_weight = st.slider("재해율 가중치", 0.0, 1.0, 0.2, 0.05)
        
        # 가중치 정규화
        total_weight = pop_weight + crime_weight + accident_weight + fire_weight + disaster_weight
        if total_weight > 0:
            custom_weights = {
                'population': pop_weight / total_weight,
                'crime': crime_weight / total_weight,
                'accident': accident_weight / total_weight,
                'fire': fire_weight / total_weight,
                'disaster': disaster_weight / total_weight
            }
    
    # 위험도 계산 버튼
    if st.button("🚨 위험도 분석 실행", type="primary"):
        with st.spinner("위험도를 계산하고 있습니다..."):
            try:
                # 위험도 점수 계산
                risk_df = risk_analyzer.calculate_risk_score(
                    population_col=population_col if population_col != "선택안함" else None,
                    crime_col=crime_col if crime_col != "선택안함" else None,
                    accident_col=accident_col if accident_col != "선택안함" else None,
                    fire_col=fire_col if fire_col != "선택안함" else None,
                    disaster_col=disaster_col if disaster_col != "선택안함" else None,
                    custom_weights=custom_weights
                )
                
                # 세션 상태에 저장
                st.session_state.risk_df = risk_df
                st.session_state.risk_analyzer = risk_analyzer
                
                st.success("✅ 위험도 분석이 완료되었습니다!")
                
            except Exception as e:
                st.error(f"❌ 위험도 분석 중 오류가 발생했습니다: {str(e)}")
    
    # 위험도 분석 결과 표시
    if 'risk_df' in st.session_state:
        risk_df = st.session_state.risk_df
        risk_analyzer = st.session_state.risk_analyzer
        
        # 요약 정보
        st.subheader("📊 위험도 분석 요약")
        summary = risk_analyzer.get_risk_summary()
        
        # 메트릭 카드들
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("총 분석 지역", f"{summary['total_areas']}개")
        
        with col2:
            st.metric("평균 위험도", f"{summary['average_risk_score']:.2f}점")
        
        with col3:
            st.metric("최고 위험도", f"{summary['highest_risk_score']:.2f}점")
        
        with col4:
            st.metric("안전 지역", f"{summary['safety_areas']}개")
        
        # 위험도 분포
        st.subheader("📈 위험도 분포")
        risk_dist = pd.DataFrame(list(summary['risk_distribution'].items()), 
                               columns=['위험도 등급', '지역 수'])
        risk_dist['비율'] = (risk_dist['지역 수'] / summary['total_areas'] * 100).round(1)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.dataframe(risk_dist, use_container_width=True)
        
        with col2:
            # 위험도 분포 파이차트
            fig = px.pie(risk_dist, values='지역 수', names='위험도 등급', 
                        title="위험도 등급별 분포")
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        
        # 위험도 순위표
        st.subheader("🏆 위험도 순위 (내림차순)")
        rankings = risk_analyzer.get_risk_rankings(15)
        
        # 순위표 스타일링
        def highlight_risk_level(row):
            if row['risk_level'] == '매우 위험':
                return ['background-color: #ffebee'] * len(row)
            elif row['risk_level'] == '위험':
                return ['background-color: #fff3e0'] * len(row)
            elif row['risk_level'] == '보통':
                return ['background-color: #f3e5f5'] * len(row)
            elif row['risk_level'] == '안전':
                return ['background-color: #e8f5e8'] * len(row)
            else:
                return ['background-color: #e3f2fd'] * len(row)
        
        styled_rankings = rankings.style.apply(highlight_risk_level, axis=1)
        st.dataframe(styled_rankings, use_container_width=True)
        
        # 상위 위험 지역 상세 분석
        st.subheader("🔴 상위 위험 지역 상세 분석")
        top_risky = risk_df.nlargest(5, 'risk_score')
        
        for idx, (_, area) in enumerate(top_risky.iterrows(), 1):
            with st.expander(f"#{idx} {area.iloc[0]} - 위험도 {area['risk_score']:.2f}점 ({area['risk_level']})"):
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write(f"**위험도 점수**: {area['risk_score']:.2f}점")
                    st.write(f"**위험도 등급**: {area['risk_level']}")
                    st.write(f"**전체 순위**: {area['risk_rank']}위")
                
                with col2:
                    # 개별 지표 점수 표시
                    indicator_scores = []
                    for col in risk_df.columns:
                        if col.endswith('_score'):
                            indicator_scores.append(f"**{col.replace('_score', '')}**: {area[col]:.2f}점")
                    
                    if indicator_scores:
                        st.write("**개별 지표 점수**:")
                        for score in indicator_scores:
                            st.write(score)
        
        # 위험도 리포트
        st.subheader("📋 위험도 분석 리포트")
        report = risk_analyzer.generate_risk_report()
        st.markdown(report)
        
        # CSV 다운로드 버튼
        st.subheader("💾 결과 다운로드")
        csv = risk_df.to_csv(index=False, encoding='utf-8-sig')
        st.download_button(
            label="📥 위험도 분석 결과 CSV 다운로드",
            data=csv,
            file_name="risk_analysis_results.csv",
            mime="text/csv"
        )

def clear_session_state():
    """세션 상태 초기화"""
    keys_to_clear = ['df', 'uploaded_file_name', 'ai_summary', 'insights']
    for key in keys_to_clear:
        if key in st.session_state:
            del st.session_state[key]
    st.rerun()

if __name__ == "__main__":
    main()
