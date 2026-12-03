"""Steam personalized game recommender demo (frozen Train+Validation model).

Run: python -m streamlit run app.py
The web app reads only pre-exported sparse matrices; no raw CSV, retraining, or
held-out Test label is needed at runtime.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from scipy import sparse
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / 'models' / 'steam_demo'

st.set_page_config(page_title='Steam Game Recommender', page_icon='🎮', layout='wide')


@st.cache_resource(show_spinner='추천 모델을 읽고 있어요...')
def load_model(model_dir: str):
    p = Path(model_dir)
    with (p / 'games.json').open(encoding='utf-8') as f:
        games = json.load(f)
    with (p / 'model_info.json').open(encoding='utf-8') as f:
        info = json.load(f)
    return {
        'games': games, 'info': info,
        'X': sparse.load_npz(p / 'cf_user_weights.npz').tocsr(),
        'WT': sparse.load_npz(p / 'cf_item_similarity_transposed.npz').tocsr(),
        'seen': sparse.load_npz(p / 'seen_train_val.npz').tocsr(),
        'V': sparse.load_npz(p / 'content_item_vectors.npz').tocsr(),
    }


def top_unseen(scores, blocked: set[int], limit: int):
    arr = np.asarray(scores, dtype=np.float64).copy().ravel()
    if blocked:
        arr[list(blocked)] = -np.inf
    return np.argsort(-arr, kind='stable')[:limit]


def minmax(x):
    x = np.asarray(x, dtype=np.float64)
    return (x - x.min()) / max(float(np.ptp(x)), 1e-12)


def known_user_recommend(model, uid: int, k: int, strategy: str):
    X, WT, seen, V = model['X'], model['WT'], model['seen'], model['V']
    cf = np.asarray((X[uid] @ WT).toarray()).ravel()
    blocked = set(seen[uid].indices.tolist())
    if strategy == 'Item-CF':
        picks = top_unseen(cf, blocked, k)
        return [(int(i), float(cf[i])) for i in picks]
    # Same original hybrid equation with KM=0, AR=0, CBF=0.3, only among
    # top 100 CF candidate games. CF candidate selection uses argpartition.
    masked = cf.astype(np.float32).copy()
    if blocked:
        masked[list(blocked)] = -np.inf
    n = min(100, len(cf) - len(blocked))
    if n <= 0:
        return []
    cand = np.argpartition(-masked, n - 1)[:n]
    cf_norm = minmax(masked[cand])
    profile = X[uid] @ V
    from scipy.sparse.linalg import norm
    pn = float(norm(profile))
    if pn > 0:
        cb_score = np.asarray((profile @ V[cand].T).toarray()).ravel() / pn
    else:
        cb_score = np.zeros(n)
    cold = np.zeros(len(model['games']), dtype=np.float32)
    cold[model['info']['cold_items']] = 1.0
    cb_score *= (1.0 + model['info']['cold_boost'] * cold[cand])
    total = cf_norm + 0.3 * minmax(cb_score)
    order = np.argsort(-total, kind='stable')[:k]
    return [(int(cand[j]), float(total[j])) for j in order]


def new_user_recommend(model, chosen_games: list[int], chosen_tags: list[str], k: int):
    V = model['V']
    blocked = set(chosen_games)
    if chosen_games:
        prof = sparse.csr_matrix(V[chosen_games].sum(axis=0))
        from scipy.sparse.linalg import norm
        pn = float(norm(prof))
        scores = np.asarray((prof @ V.T).toarray()).ravel() / max(pn, 1e-12)
    else:
        vocab = {t: i for i, t in enumerate(model['info']['content_tag_vocab'])}
        cols = [vocab[t] for t in chosen_tags if t in vocab]
        if not cols:
            return []
        scores = np.asarray(V[:, cols].sum(axis=1)).ravel()
    picks = top_unseen(scores, blocked, k)
    return [(int(i), float(scores[i])) for i in picks]


def render_results(model, result):
    if not result:
        st.warning('추천할 수 있는 게임을 찾지 못했습니다. 입력을 변경해 보세요.')
        return
    for rank, (idx, score) in enumerate(result, 1):
        game = model['games'][idx]
        with st.container(border=True):
            a, b = st.columns([5, 1])
            with a:
                st.markdown(f'**{rank}. {game["title"]}**')
                st.caption(' · '.join(game['tags'][:7]) or '태그 정보 없음')
                st.link_button('Steam 상점에서 보기', f'https://store.steampowered.com/app/{game["app_id"]}/')
            with b:
                st.metric('추천 점수', f'{score:.3f}')
    st.caption('점수는 모델 내 상대적인 값으로, 게임을 좋아할 확률(%)은 아닙니다.')


st.title('🎮 Steam Game Recommender')
st.write('Steam 리뷰 기반 개인화 추천 · Item-based CF 및 CF+CBF 경량 Hybrid 데모')
if not (MODEL_DIR / 'model_info.json').exists():
    st.error('학습 모델이 없습니다. 먼저 scripts/export_streamlit_model.py를 실행해 models/steam_demo에 모델을 생성해 주세요.')
    st.code('python scripts/export_streamlit_model.py --data-dir data/raw --out-dir models/steam_demo')
    st.stop()

try:
    model = load_model(str(MODEL_DIR))
except Exception as e:
    st.error(f'저장된 모델을 불러오지 못했습니다: {e}')
    st.stop()

info = model['info']
a, b, c = st.columns(3)
a.metric('학습 사용자', f'{info["users"]:,}')
b.metric('분석 게임', f'{info["games"]:,}')
c.metric('CF 이웃 수', str(info['cf_neighbors']))

with st.sidebar:
    st.header('추천 설정')
    mode = st.radio('추천 대상', ['기존 사용자 (평가 이력)', '신규 사용자 (선호 게임·태그)'])
    k = st.select_slider('추천 게임 수', options=[3, 5, 10, 20], value=5)
    st.caption('기존 사용자 모드는 원본 리뷰에서 선정된 익명 사용자 인덱스로 체험합니다.')

if mode.startswith('기존'):
    st.subheader('기존 사용자 추천')
    index = st.number_input('데모 사용자 번호 (0부터 시작)', min_value=0,
                            max_value=int(info['users'])-1, value=0, step=1)
    index = int(index)
    history = model['X'][index].indices
    st.caption(f'이 사용자의 Train+Validation 긍정 평가 게임: {len(history)}개')
    with st.expander('이 사용자가 좋아했던 게임 보기'):
        for idx in history[:30]:
            st.write('•', model['games'][int(idx)]['title'])
    strategy = st.radio('추천 모델', ['Item-CF', 'CF + CBF 0.3'], horizontal=True)
    if st.button('게임 추천받기', type='primary'):
        result = known_user_recommend(model, index, int(k), strategy)
        render_results(model, result)
else:
    st.subheader('신규 사용자 · 취향 기반 추천')
    st.info('평가 이력이 없는 신규 사용자는 CF가 작동하지 않으므로 콘텐츠 기반 추천을 사용합니다. 이 모드는 별도로 정량 검증되지 않은 데모 기능입니다.')
    labels = [f'{g["title"]}  ·  {g["app_id"]}' for g in model['games']]
    chosen = st.multiselect('좋아하는 게임을 선택해 주세요 (선택 사항)', options=range(len(labels)),
                            format_func=lambda i: labels[i], max_selections=5,
                            placeholder='좋아하는 게임 검색')
    vocab = [t for t in info['content_tag_vocab'] if t]
    tags = st.multiselect('선호 태그를 선택해 주세요 (게임 미선택 시 사용)', vocab, max_selections=6,
                          placeholder='RPG, Open World 등')
    if st.button('맞춤 게임 추천받기', type='primary'):
        if not chosen and not tags:
            st.warning('좋아하는 게임이나 선호 태그를 최소 하나 선택해 주세요.')
        else:
            result = new_user_recommend(model, list(chosen), tags, int(k))
            render_results(model, result)

st.divider()
st.caption('학습: Train+Validation · Test 정답 미사용 · 분석 대상 30K 표본에 포함된 게임만 추천 · 교육/연구 데모')
