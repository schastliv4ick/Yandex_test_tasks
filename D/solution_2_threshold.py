"""
Подход 2: Калибровка порога — форсируем 50/50 split на тесте.

Идея: обученная модель знает ОТНОСИТЕЛЬНЫЙ порядок игроков по скиллу
даже после дрейфа распределения (признаки всё ещё коррелируют с опытом).
Но абсолютный порог (0.5) сдвинулся.
Решение: вместо порога 0.5 берём медиану вероятностей на тесте —
так получим ровно 50% каждого класса.
"""

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


def main():
    train_df = pd.read_csv('train_with_target.csv')
    test_df   = pd.read_csv('test_without_target.csv')

    X_train = train_df[['feature_1', 'feature_2']].values
    y_train = train_df['target'].values
    X_test  = test_df[['feature_1', 'feature_2']].values

    # ── Обучаем модель ────────────────────────────────────────────────────────
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=31)

    model = CatBoostClassifier(iterations=300, verbose=False, random_state=31)
    model.fit(X_tr, y_tr, eval_set=(X_val, y_val))

    val_acc = accuracy_score(y_val, model.predict(X_val))
    print(f"Val accuracy: {val_acc:.4f}")

    # ── Получаем вероятности на тесте ────────────────────────────────────────
    # predict_proba возвращает [P(class1), P(class2)]
    classes = model.classes_          # [1, 2] или [2, 1]?
    proba   = model.predict_proba(X_test)

    # Берём P(class = classes[0]) и используем как score
    scores = proba[:, 0]

    print(f"Классы модели: {classes}")
    print(f"Score stats: min={scores.min():.3f}, max={scores.max():.3f}, "
          f"mean={scores.mean():.3f}")

    # ── Калибровка: медиана как новый порог ───────────────────────────────────
    threshold = np.median(scores)
    print(f"Медианный порог: {threshold:.4f}")

    preds = np.where(scores >= threshold, int(classes[0]), int(classes[1]))

    unique, counts = np.unique(preds, return_counts=True)
    print("Итоговое распределение:", dict(zip(unique, counts)))

    pd.Series(preds, name='target').to_csv('test_target_only.csv', index=False)
    print("Записано в test_target_only.csv")


if __name__ == '__main__':
    main()
