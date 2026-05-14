
import numpy as np
import pandas as pd

def signed_dist(X: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
    """Расстояние от точек X до прямой ax + by + c = 0."""
    return np.abs(a * X[:, 0] + b * X[:, 1] + c) / np.sqrt(a**2 + b**2)

def main():
    train_df = pd.read_csv('train_with_target.csv')
    test_df  = pd.read_csv('test_without_target.csv')

    X_train = train_df[['feature_1', 'feature_2']].values
    y_train = train_df['target'].values
    X_test  = test_df[['feature_1', 'feature_2']].values

    # ── Прямые в координатах ax + by + c = 0 ─────────────────────────────────
    # Train:
    #   Прямая A: f2 = f1       → -f1 + f2 = 0      → a=-1, b=1, c=0
    #   Прямая B: f2 = -f1 + 25 → f1 + f2 - 25 = 0  → a=1,  b=1, c=-25
    train_line_A = (-1,  1,   0)   # f2 = f1
    train_line_B = ( 1,  1, -25)   # f2 = -f1 + 25

    # Test:
    #   Прямая C: f2 = 43 - f1/3 → f1/3 + f2 - 43 = 0 → f1 + 3f2 - 129 = 0
    #   Прямая D: f2 = -f1 + 60  → f1 + f2 - 60 = 0
    test_line_C  = ( 1,  3, -129)  # f2 = 43 - f1/3
    test_line_D  = ( 1,  1,  -60)  # f2 = -f1 + 60

    # ── Шаг 1: Определяем соответствие меток на обучающих данных ─────────────
    dA_train = signed_dist(X_train, *train_line_A)
    dB_train = signed_dist(X_train, *train_line_B)

    # Каждая точка train относится к ближайшей прямой
    train_cluster = np.where(dA_train < dB_train, 'A', 'B')

    # Смотрим, какая прямая преобладает для каждого класса
    for label in [1, 2]:
        mask = y_train == label
        cnt_A = (train_cluster[mask] == 'A').sum()
        cnt_B = (train_cluster[mask] == 'B').sum()
        dominant = 'A' if cnt_A > cnt_B else 'B'
        print(f"  Класс {label}: A={cnt_A}, B={cnt_B}  → доминирует прямая {dominant}")

    # Автоматически строим маппинг: прямая → метка
    label_of = {}
    for label in [1, 2]:
        mask = y_train == label
        cnt_A = (train_cluster[mask] == 'A').sum()
        dominant_train_line = 'A' if cnt_A > (mask.sum() - cnt_A) else 'B'
        label_of[dominant_train_line] = label

    # Противоположная прямая → другой класс
    label_of['B' if 'B' not in label_of else 'A'] = \
        3 - label_of['A' if 'A' in label_of else 'B']

    print(f"\n  Маппинг train-прямых: A → класс {label_of.get('A','?')}, "
          f"B → класс {label_of.get('B','?')}")

    # Точность метода на обучающих данных (должна быть ~1.0)
    train_preds = np.where(dA_train < dB_train,
                           label_of['A'], label_of['B'])
    train_acc = (train_preds == y_train).mean()
    print(f"  Точность на обучающих данных: {train_acc:.4f}")

    # ── Шаг 2: Классифицируем тест по расстоянию до тестовых прямых ──────────
    dC_test = signed_dist(X_test, *test_line_C)
    dD_test = signed_dist(X_test, *test_line_D)

    # Определяем соответствие тестовых прямых классам.
    # Используем обученное соответствие из train:
    #   Train прямая A (slope +1) → train класс ?
    #   Train прямая B (slope -1) → train класс ?
    #   Test  прямая C (slope -1/3) → тот же класс, что A? Или что B?
    #   Test  прямая D (slope -1) → slope совпадает с B! → тот же класс
    #
    # Подтверждаем через голосование: обученная на train модель голосует за
    # центроиды каждого тестового кластера.
    from catboost import CatBoostClassifier
    ref_model = CatBoostClassifier(iterations=300, verbose=False, random_state=31)
    ref_model.fit(X_train, y_train)

    # Центроиды тестовых кластеров
    test_cluster_raw = np.where(dC_test < dD_test, 'C', 'D')
    mapping_test = {}
    for tc in ['C', 'D']:
        mask = test_cluster_raw == tc
        centroid = X_test[mask].mean(axis=0, keepdims=True)
        vote = int(ref_model.predict(centroid)[0])
        mapping_test[tc] = vote
        print(f"  Тестовая прямая {tc}: центроид={centroid.round(2)}, "
              f"голос train-модели → класс {vote}")

    # Если оба кластера получили одну метку — принудительно разбиваем
    if mapping_test['C'] == mapping_test['D']:
        print("  Конфликт: инвертируем прямую D")
        mapping_test['D'] = 3 - mapping_test['C']

    # ── Финальные предсказания ────────────────────────────────────────────────
    final_preds = np.where(dC_test < dD_test,
                           mapping_test['C'],
                           mapping_test['D'])

    unique, counts = np.unique(final_preds, return_counts=True)
    print(f"\nИтоговое распределение: { dict(zip(unique, counts)) }")

    pd.Series(final_preds.astype(int), name='target').to_csv(
        'test_target_only.csv', index=False)
    print("Записано в test_target_only.csv")

if __name__ == '__main__':
    main()
