"""
Подход 4: GMM кластеризация + Self-Training (итеративное псевдоразмечание).

Идея: 
  1. GMM(2 компоненты) кластеризует тест, выравниваем метки через train-модель.
  2. Уверенные псевдоразметки добавляем в обучение и переобучаем.
  3. Повторяем — модель становится всё лучше на новом распределении.

Это самообучающийся (self-training) подход — классика domain adaptation.
"""

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


def align_gmm_labels(clusters: np.ndarray,
                     model_preds: np.ndarray,
                     n_clusters: int = 2) -> np.ndarray:
    """Выравниваем метки кластеров с предсказаниями обученной модели."""
    mapping = {}
    used_labels = set()
    for cid in range(n_clusters):
        mask  = clusters == cid
        votes = model_preds[mask]
        # Сортируем по частоте, берём ещё не занятую метку
        for label in [int(np.bincount(votes - 1).argmax()) + 1,
                      3 - (int(np.bincount(votes - 1).argmax()) + 1)]:
            if label not in used_labels:
                mapping[cid] = label
                used_labels.add(label)
                break
    return np.array([mapping[c] for c in clusters])


def main():
    train_df = pd.read_csv('train_with_target.csv')
    test_df   = pd.read_csv('test_without_target.csv')

    X_train = train_df[['feature_1', 'feature_2']].values
    y_train = train_df['target'].values
    X_test  = test_df[['feature_1', 'feature_2']].values

    # ── Шаг 1: Первичная модель на тренировочных данных ──────────────────────
    model = CatBoostClassifier(iterations=300, verbose=False, random_state=31)
    model.fit(X_train, y_train)

    # ── Шаг 2: GMM кластеризация тестовых данных ─────────────────────────────
    scaler = StandardScaler()
    X_test_scaled = scaler.fit_transform(X_test)

    gmm = GaussianMixture(n_components=2, random_state=31, n_init=10,
                          covariance_type='full')
    gmm.fit(X_test_scaled)
    clusters   = gmm.predict(X_test_scaled)
    proba_gmm  = gmm.predict_proba(X_test_scaled)
    confidence = proba_gmm.max(axis=1)   # уверенность GMM

    # Выравниваем метки
    model_votes  = model.predict(X_test)
    pseudo_labels = align_gmm_labels(clusters, model_votes)

    unique, counts = np.unique(pseudo_labels, return_counts=True)
    print("GMM кластеры (первичные):", dict(zip(unique, counts)))

    # ── Шаг 3: Self-Training — берём только уверенные псевдоразметки ─────────
    N_ITERS       = 4
    CONFIDENCE_THR = 0.80

    X_combined = X_train.copy()
    y_combined = y_train.copy()

    for iteration in range(N_ITERS):
        confident_mask = confidence >= CONFIDENCE_THR
        n_confident    = confident_mask.sum()

        if n_confident > 0:
            X_pseudo = X_test[confident_mask]
            y_pseudo = pseudo_labels[confident_mask]
            X_combined = np.vstack([X_train, X_pseudo])
            y_combined = np.concatenate([y_train, y_pseudo])

        # Переобучаем
        model = CatBoostClassifier(iterations=300, verbose=False, random_state=31)
        model.fit(X_combined, y_combined)

        # Обновляем псевдоразметки
        new_preds = model.predict(X_test)
        new_proba = model.predict_proba(X_test)
        new_confidence = new_proba.max(axis=1)

        # Пересчитываем GMM метки через голосование новой модели
        pseudo_labels = align_gmm_labels(clusters, new_preds)
        confidence    = np.maximum(confidence, new_confidence)  # объединяем уверенность

        unique2, counts2 = np.unique(new_preds, return_counts=True)
        print(f"Итерация {iteration+1}: уверенных={n_confident}, "
              f"предсказания={dict(zip(unique2, counts2))}")

    # ── Финальные предсказания ─────────────────────────────────────────────────
    final_preds = model.predict(X_test)
    unique3, counts3 = np.unique(final_preds, return_counts=True)
    print("Финал:", dict(zip(unique3, counts3)))

    pd.Series(final_preds.astype(int), name='target').to_csv(
        'test_target_only.csv', index=False)
    print("Записано в test_target_only.csv")


if __name__ == '__main__':
    main()
