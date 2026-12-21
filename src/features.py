"""Загрузка данных и признаки финальной модели «Профиль».

Код повторяет ячейку раздела 5.1 ноутбука. Пол, возраст, дата рождения,
год выпуска, вуз, идентификаторы и поля после решения рекрутера в признаки не входят.
"""
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

aliases = {'python3': 'python', 'pyhton': 'python', 'джава': 'java', 'postgres': 'postgresql',
           'k8s': 'kubernetes', 'js': 'javascript', 'машинное обучение': 'machine learning',
           'панды': 'pandas', 'scikit learn': 'scikit-learn', 'ручное тестирование': 'manual testing',
           'техники тест-дизайна': 'test design', 'rest': 'rest api'}

grade_map = dict(zip(['джуниор', 'младший разработчик', 'стажер/junior', 'мидл', 'middle-', 'middle+',
                      'сеньор', 'старший', 'ведущий', 'тимлид', 'tech lead', 'team lead', 'руководитель группы'],
                     ['junior'] * 3 + ['middle'] * 3 + ['senior'] * 3 + ['lead'] * 4))

FORBIDDEN = {'gender', 'candidate_age', 'birth_date', 'graduation_year', 'passed_screening',
             'recruiter_comment', 'tech_interview_date', 'candidate_id', 'vacancy_id'}


def load_table(name):
    """Ищет CSV в dataset/, в корне репозитория или в dataset.zip."""
    for folder in [ROOT / 'dataset', ROOT, Path('dataset'), Path('.')]:
        path = folder / (name + '.csv')
        if path.is_file():
            return pd.read_csv(path)
    for z_path in [ROOT / 'dataset.zip', Path('dataset.zip')]:
        if z_path.is_file():
            with zipfile.ZipFile(z_path) as z:
                member, = [s for s in z.namelist() if Path(s).name == name + '.csv']
                with z.open(member) as f:
                    return pd.read_csv(f)
    raise FileNotFoundError(f'Не найден {name}.csv. Положите данные в папку dataset/')


def load_data():
    apps = load_table('applications')
    cand = load_table('candidates')
    vac = load_table('vacancies')
    return apps, cand, vac


def merge_pairs(pairs, cand, vac):
    """pairs: таблица с колонками candidate_id и vacancy_id (и любыми другими)."""
    data = (pairs.merge(cand, how='left', on='candidate_id', validate='m:1')
                 .merge(vac.add_prefix('v_'), how='left', left_on='vacancy_id',
                        right_on='v_vacancy_id', validate='m:1'))
    data.index = pairs.index
    return data


def norm(s):
    return s.fillna('нет данных').astype(str).str.strip().str.lower().str.replace('ё', 'е', regex=False)


def skillset(value):
    if pd.isna(value):
        return frozenset()
    parts = [t.strip().lower() for t in re.split(r'[,;|\n]|\s+/\s+', str(value))]
    return frozenset(aliases.get(t, t) for t in parts if t)


def match(a, b):
    return a.eq(b).astype(float).mask(a.eq('нет данных') | b.eq('нет данных'))


def profession(txt):
    patterns = {'python_backend': 'python', 'java': r'\bjava\b', 'qa': 'qa|тестир',
                'frontend': 'frontend|react|веб-раз', 'devops': 'devops|sre|системный инженер',
                'android': 'android', 'ios': 'ios|swift', 'golang': r'golang|\bgo\b',
                'dotnet': r'\.net|c#', 'data_science': 'machine learning|ml-|data scientist',
                'analyst': 'аналитик'}
    return next((k for k, v in patterns.items() if re.search(v, txt)), 'прочее')


def build_core(data):
    """Возвращает (core, have, need): признаки модели и множества навыков."""
    have = data.skills.map(skillset)
    need = data.v_required_skills.map(skillset)
    tab = pd.DataFrame(index=data.index)
    tab['profile'] = norm(data.current_position).map(profession)
    tab['role'] = norm(data.v_specialization)
    tab['grade'] = norm(data.grade_self_reported).replace(grade_map)
    tab['target_grade'] = norm(data.v_grade)
    tab['grade_match'] = match(tab.grade, tab.target_grade)
    tab['experience'] = data.experience_months.where(data.experience_months.ge(0))
    tab['minimum'] = data.v_min_experience_years * 12
    tab['surplus'] = tab.experience - tab.minimum
    tab['coverage'] = [len(h & r) / len(r) if h and r else np.nan for h, r in zip(have, need)]
    tab['format'] = norm(data.desired_format)
    tab['work'] = norm(data.v_work_format)
    tab['format_match'] = match(tab.format, tab.work).mask(tab.format.eq('любой'), 1.)
    tab['english'] = norm(data.english_level)
    tab['required_en'] = norm(data.v_english_required)
    assert not set(tab).intersection(FORBIDDEN)
    return tab, have, need
