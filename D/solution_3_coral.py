"""
Подход 3: CORAL (Correlation Alignment) — выравнивание пространства признаков.

Идея: преобразуем тестовые данные так, чтобы их статистика
(среднее и ковариация) совпала со статистикой тренировочных данных.
После этого старая модель должна работать намного лучше.

CORAL формула: X_test_aligned = (X_test - μ_test) @ Σ_test^{-0.5} @ Σ_train^{0.5} + μ_train

Это метод без обучения — только линейное преобразование пространства.
"""

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


def coral_align(X_source: np.ndarray, X_target: np.ndarray) -> np.ndarray:
    """
    Преобразует X_target в пространство X_source.
    Возвращает X_target_aligned.
    """
    mu_s = X_source.mean(axis=0)
    mu_t = X_target.mean(axis=0)

    cov_s = np.cov(X_source, rowvar=False) + 1e-6 * np.eye(X_source.shape[1])
    cov_t = np.cov(X_target, rowvar=False) + 1e-6 * np.eye(X_target.shape[1])

    # Eigendecomposition для матричного квадратного корня
    def mat_sqrt(M):
        vals, vecs = np.linalg.eigh(M)
        vals = np.maximum(vals, 0)
        return vecs @ np.diag(np.sqrt(vals)) @ vecs.T

    def mat_sqrt_inv(M):
        vals, vecs = np.linalg.eigh(M)
        vals = np.maximum(vals, 1e-10)
        return vecs @ np.diag(1.0 / np.sqrt(vals)) @ vecs.T

    A = mat_sqrt_inv(cov_t)
    B = mat_sqrt(cov_s)

    X_aligned = (X_target - mu_t) @ A @ B + mu_s
    return X_aligned


def main():
    train_df = pd.read_csv('train_with_target.csv')
    test_df   = pd.read_csv('test_without_target.csv')

    X_train = train_df[['feature_1', 'feature_2']].values
    y_train = train_df['target'].values
    X_test  = test_df[['feature_1', 'feature_2']].values

    # ── Выравниваем распределение тестовых данных под тренировочное ───────────
    X_test_aligned = coral_align(X_train, X_test)

    print("До CORAL:  test mean =", X_test.mean(axis=0).round(3),
          "| train mean =", X_train.mean(axis=0).round(3))
    print("После CORAL: test mean =", X_test_aligned.mean(axis=0).round(3))

    # ── Обучаем модель на тренировочных данных ────────────────────────────────
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=31)

    model = CatBoostClassifier(iterations=300, verbose=False, random_state=31)
    model.fit(X_tr, y_tr, eval_set=(X_val, y_val))

    val_acc = accuracy_score(y_val, model.predict(X_val))
    print(f"Val accuracy (исходные данные): {val_acc:.4f}")

    # ── Применяем к выровненным тестовым данным ───────────────────────────────
    preds = model.predict(X_test_aligned)

    unique, counts = np.unique(preds, return_counts=True)
    print("Распределение предсказаний:", dict(zip(unique, counts)))

    pd.Series(preds.astype(int), name='target').to_csv('test_target_only.csv', index=False)
    print("Записано в test_target_only.csv")


if __name__ == '__main__':
    main()
