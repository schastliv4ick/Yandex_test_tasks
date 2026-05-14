"""
Подход 1: K-Means кластеризация на тестовых данных + выравнивание меток.

Идея: у нас нет разметки для теста, но мы знаем, что там 2 класса ~50/50.
Кластеризуем тестовые данные напрямую (они и отражают реальное распределение).
Затем выравниваем метки кластеров с метками обучения через голосование
обученной на train модели.

Почему это работает:
- K-Means найдёт естественные группы в новом распределении.
- Обученная модель даст "подсказку" о соответствии кластеров исходным классам.
"""

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


def main():
    train_df = pd.read_csv('train_with_target.csv')
    test_df   = pd.read_csv('test_without_target.csv')

    X_train = train_df[['feature_1', 'feature_2']].values
    y_train = train_df['target'].values
    X_test  = test_df[['feature_1', 'feature_2']].values

    # ── Шаг 1: Обучаем модель на тренировочных данных ────────────────────────
    model = CatBoostClassifier(iterations=300, verbose=False, random_state=31)
    model.fit(X_train, y_train)

    # Проверяем дисбаланс предсказаний на тесте (должен быть виден)
    raw_preds = model.predict(X_test)
    unique, counts = np.unique(raw_preds, return_counts=True)
    print("Предсказания базовой модели на тесте (без адаптации):", dict(zip(unique, counts)))

    # ── Шаг 2: K-Means на тестовых данных ────────────────────────────────────
    scaler  = StandardScaler()
    X_test_scaled = scaler.fit_transform(X_test)

    kmeans = KMeans(n_clusters=2, random_state=31, n_init=20)
    clusters = kmeans.fit_predict(X_test_scaled)  # 0 или 1

    # ── Шаг 3: Выравниваем метки кластера с метками обучения ─────────────────
    # Используем обученную модель: для каждого кластера смотрим,
    # какой класс (1 или 2) модель предсказывает чаще — это и есть метка кластера.
    model_votes = model.predict(X_test)

    mapping = {}
    for cluster_id in [0, 1]:
        mask = clusters == cluster_id
        votes_in_cluster = model_votes[mask]
        # Большинство голосов определяет метку
        label = int(np.bincount(votes_in_cluster - 1).argmax()) + 1
        mapping[cluster_id] = label

    print(f"Соответствие кластеров меткам: {mapping}")

    # Если оба кластера отображаются на один класс — инвертируем
    if mapping[0] == mapping[1]:
        print("Конфликт меток — инвертируем кластер 1")
        mapping[1] = 3 - mapping[0]  # 1→2 или 2→1

    final_preds = np.array([mapping[c] for c in clusters])

    unique2, counts2 = np.unique(final_preds, return_counts=True)
    print("Итоговые предсказания (после адаптации):", dict(zip(unique2, counts2)))

    pd.Series(final_preds, name='target').to_csv('test_target_only.csv', index=False)
    print("Записано в test_target_only.csv")


if __name__ == '__main__':
    main()
