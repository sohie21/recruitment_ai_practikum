"""Скор, SHAP и JSON-карточка кандидата.

Логика повторяет разделы 6.3-6.5 ноутбука. Числа считает CatBoost,
LLM (Qwen) только выбирает заголовок из разрешённых вариантов.
Если LLM недоступна, берётся первый вариант (generation = 'резерв').
"""
import json
import re
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from pydantic import BaseModel, ConfigDict, Field

from src.features import ROOT

ART = ROOT / 'artifacts'

labels5 = dict(profile='Профиль', role='Специализация вакансии', grade='Заявленный грейд',
               target_grade='Грейд вакансии', grade_match='Совпадение грейдов', experience='Стаж, мес.',
               minimum='Требуемый стаж, мес.', surplus='Запас стажа, мес.', coverage='Покрытие навыков',
               format='Желаемый формат', work='Формат вакансии', format_match='Совместимость форматов',
               english='Английский в анкете', required_en='Английский в вакансии')
topics = {'profile': 'профиль', 'role': 'специализация', 'grade': 'грейд', 'target_grade': 'уровень вакансии',
          'grade_match': 'сопоставление грейдов', 'experience': 'стаж', 'minimum': 'минимум стажа',
          'surplus': 'разница в стаже', 'coverage': 'покрытие навыков', 'format': 'желаемый формат',
          'work': 'формат вакансии', 'format_match': 'сочетание форматов', 'english': 'английский',
          'required_en': 'требование к языку'}


# ---------- Схема JSON (как в разделе 6.4) ----------
class StrictJSON(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True, allow_inf_nan=False)


class Assessment(StrictJSON):
    score: float = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1)
    predicted_class: Literal[0, 1]
    status: Literal['Порог достигнут', 'Ниже порога']


class Profile(StrictJSON):
    position: str | None
    grade: str | None
    experience_months: float | None
    english_level: str | None


class SkillEvidence(StrictJSON):
    matched_skills: list[str] | None
    unconfirmed_skills: list[str] | None
    required_skills_coverage: float | None = Field(ge=0, le=1)


class Factor(StrictJSON):
    feature: str
    value: str | float | None
    shap_value: float
    explanation: str


class CandidateCard(StrictJSON):
    application_id: str
    candidate_id: str
    vacancy_id: str
    vacancy_title: str | None
    model_assessment: Assessment
    candidate_profile: Profile
    skills_analysis: SkillEvidence
    headline: str
    focus_feature: str
    positive_factors: list[Factor]
    negative_factors: list[Factor]
    summary: str
    questions_for_recruiter: list[str] = Field(min_length=1, max_length=2)
    generation: Literal['Qwen', 'повтор Qwen', 'резерв']
    requires_human_review: Literal[True]


# ---------- Модель ----------
def load_model():
    meta = json.loads((ART / 'meta.json').read_text(encoding='utf-8'))
    model = CatBoostClassifier()
    model.load_model(str(ART / 'model.cbm'))
    return model, meta


def score_and_shap(model, meta, core):
    X = core[meta['feature_names']]
    pool = Pool(X, cat_features=meta['cat_features'])
    scores = pd.Series(model.predict_proba(pool)[:, 1], index=X.index)
    arr = model.get_feature_importance(pool, type='ShapValues')
    shap = pd.DataFrame(arr[:, :-1], columns=X.columns, index=X.index)
    base = pd.Series(arr[:, -1], index=X.index)
    return scores, shap, base


# ---------- Тексты карточки (раздел 6.4) ----------
def optional5(x):
    if x is None or (not isinstance(x, str) and pd.isna(x)) or x == 'нет данных':
        return None
    return x if isinstance(x, str) else float(x)


def choices5(row):
    order = [k for k in row.abs().sort_values(ascending=False).index if abs(row[k]) >= .005]
    keys = order[:2]
    other = next((k for k in order[2:] if row[k] * row[keys[0]] < 0), None) if keys else None
    if len(keys) == 2 and row[keys[0]] * row[keys[1]] > 0 and other:
        keys.append(other)
    elif len(order) > 2:
        keys.append(order[2])
    if not keys:
        raise ValueError('Нет значимых вкладов для заголовка')
    return {('Скор повышает ' if row[k] > 0 else 'Скор снижает ') + topics[k]: k for k in keys}


class Ctx:
    """Всё, что нужно для текста одной заявки."""

    def __init__(self, i, data, core, have, need, shap, score, threshold):
        self.i, self.r, self.c = i, data.loc[i], core.loc[i]
        self.have, self.need = have[i], need[i]
        self.sh, self.score, self.t = shap.loc[i], float(score), float(threshold)
        self.pred = int(self.score >= self.t)

    def value(self, k):
        return optional5(self.c[k])

    def fact(self, k):
        v, c = self.value(k), self.c
        if v is None:
            return f'Для признака «{labels5[k]}» нет значения.'
        if k == 'grade_match':
            return (f'Нормализованные грейды совпадают ({c["grade"]}).' if v else
                    f'В анкете указан уровень {c["grade"]}, в вакансии: {c["target_grade"]}.')
        if k == 'format_match':
            return f'Предпочтение в анкете: {c["format"]}, формат вакансии: {c["work"]}.'
        if k == 'coverage':
            return f'В списке навыков анкеты найдено {len(self.have & self.need)} из {len(self.need)} требований.'
        if k == 'surplus':
            return f'Заявлено {c["experience"]:g} мес. опыта при минимуме {c["minimum"]:g} мес.'
        if k == 'experience': return f'Заявленный стаж составляет {v:g} мес.'
        if k == 'minimum': return f'Вакансия требует не менее {v:g} мес. опыта.'
        if k == 'profile': return f'По должности «{self.r["current_position"]}» определён профиль «{v}».'
        if k == 'role': return f'Специализация вакансии: «{v}».'
        if k == 'grade': return f'Грейд в анкете после нормализации: {v}.'
        if k == 'target_grade': return f'Уровень вакансии: {v}.'
        if k == 'english': return f'В поле об английском языке указано «{v}».'
        if k == 'required_en': return f'В требованиях к английскому указано «{v}».'
        if k == 'work': return f'Формат в описании вакансии: «{v}».'
        if k == 'format': return f'Желаемый формат работы: «{v}».'
        raise KeyError(k)

    def describe(self, k):
        effect = 'повышает' if self.sh[k] > 0 else 'снижает'
        return f'{self.fact(k)} Признак «{labels5[k]}» {effect} скор.'

    def questions(self, k):
        if k in ['surplus', 'experience', 'minimum']:
            q = 'Какая часть указанного стажа относится к задачам этой вакансии?'
        elif k in ['grade', 'target_grade', 'grade_match']:
            q = 'Какие задачи и уровень ответственности соответствуют грейду вакансии?'
        elif k in ['work', 'format_match', 'format']:
            q = 'Подходит ли кандидату формат работы по вакансии?'
        elif k in ['english', 'required_en']:
            q = 'Какой опыт использования английского есть в рабочих задачах?'
        elif k == 'coverage':
            q = 'В каких проектах применялись технологии из требований вакансии?'
        else:
            q = 'Какие проекты ближе всего к задачам этой вакансии?'
        qs = [q]
        if not self.need:
            qs.append('Какие навыки заказчик считает обязательными?')
        elif not self.have:
            qs.append('Какие навыки следует добавить в анкету?')
        elif self.need - self.have:
            qs.append('Есть ли опыт работы со следующими технологиями или практиками: ' +
                      ', '.join(sorted(self.need - self.have)[:3]) + '?')
        return qs

    def summary(self, title, k):
        status = 'достиг порога' if self.pred else 'ниже порога'
        note = f'Скор {self.score:.6f} {status} ({self.t:.6f}). {title}. {self.fact(k)}'
        if self.value(k) is None:
            note += ' Здесь модель учла пропуск. Значение нужно уточнить.'
        aligned = (1 if self.pred else -1) * self.sh
        if aligned[k] < 0:
            lead = aligned.idxmax()
            if aligned[lead] > 1e-8:
                note += ' ' + self.describe(lead)
            else:
                note += ' При сравнении с порогом учитываются также базовое значение и остальные вклады.'
        return note

    def card(self, title, origin, application_id='NEW'):
        k = choices5(self.sh)[title]

        def factors(sign):
            s = self.sh * sign
            keep = s[s > 1e-8].nlargest(3).index.tolist()
            if k in keep: keep.remove(k)
            if s[k] > 0: keep.insert(0, k)
            return [Factor(feature=f, value=self.value(f), shap_value=float(self.sh[f]),
                           explanation=self.describe(f)) for f in keep[:3]]

        r = self.r
        known = bool(self.need and self.have)
        return CandidateCard(
            application_id=str(application_id), candidate_id=str(r.candidate_id),
            vacancy_id=str(r.vacancy_id), vacancy_title=optional5(r.v_title),
            model_assessment=Assessment(score=self.score, threshold=self.t, predicted_class=self.pred,
                                        status='Порог достигнут' if self.pred else 'Ниже порога'),
            candidate_profile=Profile(position=optional5(r.current_position), grade=optional5(r.grade_self_reported),
                                      experience_months=optional5(r.experience_months),
                                      english_level=optional5(r.english_level)),
            skills_analysis=SkillEvidence(
                matched_skills=sorted(self.have & self.need) if known else None,
                unconfirmed_skills=sorted(self.need - self.have) if known else None,
                required_skills_coverage=optional5(self.c['coverage'])),
            headline=title, focus_feature=k, positive_factors=factors(1), negative_factors=factors(-1),
            summary=self.summary(title, k), questions_for_recruiter=self.questions(k),
            generation=origin, requires_human_review=True)


# ---------- Проверка карточки на выдуманные факты (упрощённая версия 6.5) ----------
SENSITIVE = re.compile(r'\b(?:gender|birth_date|candidate_age|пол|возраст|национальност\w*|'
                       r'мужчин\w*|женщин\w*|дата рождения)\b', re.I)


def check_card(ctx, raw):
    card = CandidateCard.model_validate_json(raw)
    sh = ctx.sh
    fields = [f.feature for f in card.positive_factors + card.negative_factors]
    return {
        'JSON и схема': True,
        'Скор совпадает с моделью': abs(card.model_assessment.score - ctx.score) < 1e-10,
        'Факторы и знаки SHAP верны': all(abs(f.shap_value - sh[f.feature]) < 1e-10 for f in
                                          card.positive_factors + card.negative_factors)
                                      and all(f.shap_value > 0 for f in card.positive_factors)
                                      and all(f.shap_value < 0 for f in card.negative_factors),
        'Заголовок из разрешённых': choices5(sh).get(card.headline) == card.focus_feature
                                     and card.focus_feature in fields,
        'Навыки из анкеты': card.skills_analysis.matched_skills in (None, sorted(ctx.have & ctx.need)),
        'Нет чувствительных полей': not SENSITIVE.search(raw),
    }


# ---------- Необязательная Qwen ----------
_llm = None


def get_llm():
    """Возвращает Llama или None, если нет весов или llama-cpp-python."""
    global _llm
    if _llm is not None:
        return _llm
    path = ROOT / 'models' / 'Qwen3.5-4B-Q4_K_M.gguf'
    try:
        from llama_cpp import Llama
    except ImportError:
        return None
    if not path.exists():
        return None
    _llm = Llama(model_path=str(path), n_ctx=2048, n_threads=2, seed=42, n_gpu_layers=0, verbose=False)
    return _llm


def llm_title(ctx):
    """Qwen выбирает заголовок по грамматике GBNF. Иначе резервный вариант."""
    options = choices5(ctx.sh)
    llm = get_llm()
    if llm is None:
        return next(iter(options)), 'резерв'
    from llama_cpp import LlamaGrammar
    lit = lambda s: json.dumps(s, ensure_ascii=False)
    grammar = 'root ::= ' + lit('[') + ' (' + ' | '.join(lit(lit(t)) for t in options) + ') ' + lit(']')
    line = str(round(ctx.score * 100)) + ' ' + ' '.join(
        f'{topics[k]}{ctx.sh[k] * 100:+.0f}' for k in options.values())
    prompt = ('<|im_start|>user\nПо каждой строке напиши заголовок для рекрутера. '
              'Вход: скор и факторы с SHAP, числа умножены на 100. '
              f'Если скор от {ctx.t * 100:.2f}, выдели сильный плюс, иначе сильный минус. '
              'Верни массив JSON в том же порядке.\n' + line +
              '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
    out = llm(prompt, temperature=0, max_tokens=48, grammar=LlamaGrammar.from_string(grammar, verbose=False))
    try:
        title = json.loads(out['choices'][0]['text'])[0]
        if title in options:
            return title, 'Qwen'
    except (ValueError, IndexError, TypeError):
        pass
    return next(iter(options)), 'резерв'
