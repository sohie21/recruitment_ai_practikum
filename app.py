"""Демо Recruitment AI: кандидат + вакансия -> скор, объяснение, карточка.

Запуск:  streamlit run app.py
"""
import json

import pandas as pd
import streamlit as st

from src.features import load_data, merge_pairs, build_core
from src.card import load_model, score_and_shap, Ctx, labels5, llm_title, check_card, choices5, ART

st.set_page_config(page_title='Recruitment AI', layout='wide')


@st.cache_resource
def resources():
    apps, cand, vac = load_data()
    model, meta = load_model()
    test_ids = set(json.loads((ART / 'test_application_ids.json').read_text(encoding='utf-8')))
    llm_cards_path = ART / 'cards_llm.json'
    llm_cards = json.loads(llm_cards_path.read_text(encoding='utf-8')) if llm_cards_path.exists() else {}
    return apps, cand, vac, model, meta, test_ids, llm_cards


apps, cand, vac, model, meta, test_ids, llm_cards = resources()
threshold = meta['threshold']

st.title('Recruitment AI: помощник для первичного отбора')
st.caption('Скор помогает читать заявки, решение принимает рекрутер. '
           'Пол, возраст и другие чувствительные поля в модель не входят.')

tab1, tab2 = st.tabs(['Кандидат и вакансия', 'Топ кандидатов на вакансию'])

# Кандидаты из тестовой части, чтобы не показывать модели знакомых ей людей
test_apps = apps[apps.application_id.isin(test_ids)]
test_cands = cand[cand.candidate_id.isin(test_apps.candidate_id)]
vac_label = {r.vacancy_id: f'{r.vacancy_id} · {r.title}' for r in vac.itertuples()}

with tab1:
    c1, c2 = st.columns(2)
    vacancy_id = c1.selectbox('Вакансия', vac.vacancy_id, format_func=vac_label.get)
    candidate_id = c2.selectbox('Кандидат (из тестовой выборки)', sorted(test_cands.candidate_id))

    pair = pd.DataFrame({'candidate_id': [candidate_id], 'vacancy_id': [vacancy_id]})
    data = merge_pairs(pair, cand, vac)
    core, have, need = build_core(data)
    scores, shap, base = score_and_shap(model, meta, core)
    ctx = Ctx(0, data, core, have, need, shap, scores[0], threshold)

    # Если такая заявка была в тесте и для неё есть проверенная LLM-карточка из ноутбука
    hit = apps[(apps.candidate_id == candidate_id) & (apps.vacancy_id == vacancy_id)]
    app_id = hit.application_id.iloc[0] if len(hit) else 'NEW'

    m1, m2, m3 = st.columns(3)
    m1.metric('Скор модели', f'{ctx.score:.3f}')
    m2.metric('Порог', f'{threshold:.3f}')
    m3.metric('Итог', 'Порог достигнут' if ctx.pred else 'Ниже порога')

    st.subheader('Что повлияло на скор (SHAP, логиты)')
    contrib = shap.loc[0].rename(index=labels5).sort_values()
    st.bar_chart(contrib, horizontal=True)
    with st.expander('Значения признаков'):
        st.dataframe(core.loc[[0]].rename(columns=labels5).T.rename(columns={0: 'значение'}).astype(str))

    st.subheader('Карточка кандидата (JSON)')
    use_llm = st.toggle('Выбирать заголовок через локальную Qwen (если веса скачаны)', value=False)
    if app_id in llm_cards:
        raw = llm_cards[app_id]
        st.info('Показана карточка из ноутбука, проверенная в разделе 6.5.')
    else:
        title, origin = llm_title(ctx) if use_llm else (next(iter(choices5(ctx.sh))), 'резерв')
        raw = ctx.card(title, origin, app_id).model_dump_json()
    card = json.loads(raw)
    left, right = st.columns([1, 1])
    with left:
        st.markdown(f"**{card['headline']}**")
        st.write(card['summary'])
        st.markdown('**Плюсы**')
        for f in card['positive_factors']:
            st.write(f"+ {f['explanation']} ({f['shap_value']:+.2f})")
        st.markdown('**Минусы**')
        for f in card['negative_factors']:
            st.write(f"- {f['explanation']} ({f['shap_value']:+.2f})")
        st.markdown('**Вопросы для интервью**')
        for q in card['questions_for_recruiter']:
            st.write('• ' + q)
        if app_id == 'NEW':
            st.markdown('**Проверка карточки**')
            st.table(pd.Series(check_card(ctx, raw), name='пройдено'))
    with right:
        st.json(card)
        st.download_button('Скачать JSON', json.dumps(card, ensure_ascii=False, indent=2),
                           file_name=f'card_{candidate_id}_{vacancy_id}.json')

with tab2:
    vacancy_top = st.selectbox('Вакансия ', vac.vacancy_id, format_func=vac_label.get, key='top')
    n = st.slider('Сколько кандидатов показать', 5, 30, 10)
    pairs = pd.DataFrame({'candidate_id': test_cands.candidate_id.values, 'vacancy_id': vacancy_top})
    d = merge_pairs(pairs, cand, vac)
    c, _, _ = build_core(d)
    s, sh, _ = score_and_shap(model, meta, c)
    top = pd.DataFrame({'candidate_id': d.candidate_id, 'должность': d.current_position,
                        'грейд': d.grade_self_reported, 'стаж, мес.': d.experience_months,
                        'скор': s.round(3),
                        'главный плюс': sh.idxmax(axis=1).map(labels5),
                        'главный минус': sh.idxmin(axis=1).map(labels5)})
    st.dataframe(top.sort_values('скор', ascending=False).head(n), hide_index=True)
    st.caption(f'Выше порога {threshold:.3f}: {(s >= threshold).sum()} из {len(s)} кандидатов тестовой выборки.')
