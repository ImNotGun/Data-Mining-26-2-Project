"""Steam recommendation demo, using the frozen Train+Validation 30K snapshot.

Local: python -m streamlit run app.py
App starts without original raw data; model files in models/steam_demo are bundled.
Primary recommendation: Item-CF. CF+CBF 0.3 is an optional comparison.
"""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.config import Config
from src.recommender import (
    SnapshotError, load_snapshot, recommend_known_user,
    recommend_selected_games, recommend_tags,
)

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / 'models' / 'steam_demo'
CFG = Config()

st.set_page_config(page_title='Steam 게임 추천', page_icon='🎮', layout='wide')


@st.cache_resource(show_spinner='학습된 추천 모델을 불러오는 중...')
def cached_model(path: str):
    return load_snapshot(path)


def game_label(game: dict) -> str:
    return f"{game['title']} · {game['app_id']}"


def show_results(model: dict, results: list[tuple[int, float]], method: str):
    if not results:
        st.warning('추천할 게임을 찾지 못했습니다. 다른 게임이나 태그를 선택해 주세요.')
        return
    st.subheader(f'추천 게임 {len(results)}개')
    st.caption(f'추천 방식: {method} · 학습 표본에 포함된 게임만 표시 · 점수는 선호 확률(%)이 아닙니다.')
    for rank, (idx, score) in enumerate(results, 1):
        game = model['games'][idx]
        with st.container(border=True):
            left, right = st.columns([5, 1])
            with left:
                st.markdown(f"**{rank}. {game['title']}**")
                st.caption(' · '.join(game.get('tags', [])[:8]) or '태그 없음')
                st.link_button('Steam 상점', f"https://store.steampowered.com/app/{game['app_id']}/")
            with right:
                st.metric('추천 점수', f'{score * 100:.3f}')


st.title('🎮 Steam 게임 추천 시스템')
st.write('30K 사용자 표본 기반 개인화 추천 · **기본 모델: Item-based Collaborative Filtering**')
st.caption('2026 데이터마이닝 프로젝트 · Test는 모델 선정에 사용하지 않음')

if not (MODEL_DIR / 'model_info.json').exists():
    st.error('저장된 학습 모델이 없습니다. 모델을 먼저 생성해야 합니다.')
    st.code('python scripts/export_streamlit_model.py --data-dir data/raw --max-users 30000 --out-dir models/steam_demo')
    st.stop()

try:
    model = cached_model(str(MODEL_DIR))
except (SnapshotError, OSError, ValueError, KeyError) as exc:
    st.error(f'저장된 모델을 불러올 수 없습니다: {exc}')
    st.stop()

info = model['info']
c1, c2, c3 = st.columns(3)
c1.metric('학습 사용자', f"{info['users']:,}")
c2.metric('추천 대상 게임', f"{info['games']:,}")
c3.metric('CF 이웃 수', f"{info['cf_neighbors']}")

with st.sidebar:
    st.header('추천 설정')
    mode = st.radio('추천 방법', [
        '내가 좋아하는 게임으로 추천',
        '기존 데이터셋 사용자 체험',
        '선호 태그만으로 추천',
    ])
    k = st.select_slider('최종 추천 개수', options=[3, 5, 10, 20], value=CFG.demo_top_k)
    st.divider()
    st.caption('Item-CF는 Validation에서 최종 기본 모델로 선정됐습니다. CF+CBF는 성능 비교용입니다.')

if mode == '기존 데이터셋 사용자 체험':
    st.subheader('기존 사용자 · 학습된 평가 이력 기반')
    uid = int(st.number_input('익명 사용자 인덱스 (0부터 시작)', min_value=0,
                              max_value=int(info['users']) - 1, value=0, step=1))
    history = model['X'][uid].indices
    st.info(f'이 사용자에게 학습된 긍정 게임 이력은 {len(history)}개입니다. 음성 평가 이력은 추천에서 제외됩니다.')
    with st.expander('사용자가 긍정 평가한 게임 보기'):
        for idx in history[:40]:
            st.write('•', model['games'][int(idx)]['title'])
        if len(history) > 40:
            st.caption(f'전체 {len(history)}개 중 처음 40개만 표시')
    method = st.radio('알고리즘', ['Item-CF', 'CF + CBF 0.3'], horizontal=True)
    if st.button('추천 결과 확인', type='primary'):
        show_results(model, recommend_known_user(model, uid, k, method), method)

elif mode == '내가 좋아하는 게임으로 추천':
    st.subheader('좋아하는 게임을 선택해 나만의 추천 받기')
    st.write('Steam 로그인 없이 분석 대상 게임 중 **좋아하는 게임 1~10개**를 고를 수 있습니다.')
    st.caption('선택한 게임을 가상의 긍정 이력으로 만들어 Item-CF 점수를 계산합니다. 신규 사용자 평가 실험으로 검증된 기능은 아닙니다.')
    games = model['games']
    chosen = st.multiselect(
        '좋아하는 게임 검색', options=range(len(games)),
        format_func=lambda idx: game_label(games[idx]),
        max_selections=10, placeholder='게임 이름을 검색해 선택하세요',
    )
    method = st.radio('추천 알고리즘', ['Item-CF', 'CF + CBF 0.3', 'CBF'], horizontal=True)
    if st.button('내 취향 게임 추천', type='primary'):
        if not chosen:
            st.warning('좋아하는 게임을 최소 한 개 선택해 주세요.')
        else:
            show_results(model, recommend_selected_games(model, list(chosen), k, method), method)

else:
    st.subheader('신규 사용자 · 태그 기반 추천')
    st.write('게임 이력이 없는 경우 태그 기반 콘텐츠 추천을 이용합니다.')
    vocab = sorted(set(str(t) for t in info['content_tag_vocab']))
    tags = st.multiselect('선호 태그', vocab, max_selections=8,
                          placeholder='RPG, Open World, Strategy 등')
    st.caption('이 모드는 아직 별도의 Cold Start 정량 평가가 완료되지 않은 데모입니다.')
    if st.button('태그로 추천', type='primary'):
        if not tags:
            st.warning('선호 태그를 하나 이상 선택해 주세요.')
        else:
            show_results(model, recommend_tags(model, tags, k), '태그 기반 CBF')

st.divider()
with st.expander('최종 Test 결과 및 연구상 주의사항'):
    st.markdown('''
    30K 표본의 시간순 Test에서 **Item-CF Recall@10 = 0.07979 / NDCG@10 = 0.05881**,
    비교 모델 **CF+CBF 0.3 Recall@10 = 0.08110 / NDCG@10 = 0.05961**이었습니다.
    CF+CBF는 Test 평균이 더 높았지만, Validation에서 통계적으로 확실한 개선을 입증하지 못했으므로
    기본 모델은 사전에 결정한 Item-CF를 유지합니다.

    앱은 **Train+Validation 학습 스냅샷**만 사용하며 Test 정답은 제공하거나 학습하지 않습니다.
    좋아하는 게임 직접 선택 및 태그 모드는 편의용 데모로, 최종 Test의 성능을 보장하지 않습니다.
    ''')
