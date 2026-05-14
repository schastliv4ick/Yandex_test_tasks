import json
import random
from sacrebleu import corpus_bleu

def build_mapping(pairs):
    mapping = {}
    separators = set(" ,.!?;:\"'()…«»—-")
    for src, tgt in pairs:
        src_letters = [c for c in src if c not in separators]
        tgt_letters = [c for c in tgt if c not in separators]
        if len(src_letters) != len(tgt_letters):
            continue
        for s, t in zip(src_letters, tgt_letters):
            mapping[s] = t
    return mapping

def translate(text, mapping):
    return ''.join(mapping.get(ch, ch) for ch in text)

def main():
    random.seed(42)
    with open('train_data.json', 'r', encoding='utf-8') as f:
        train_data = json.load(f)
    with open('test_data.json', 'r', encoding='utf-8') as f:
        test_data = json.load(f)

    # Перемешиваем данные и делим на train/val (90/10)
    shuffled = train_data[:]
    random.shuffle(shuffled)
    split = int(0.9 * len(shuffled))
    train_pairs = [(item['source'], item['target']) for item in shuffled[:split]]
    val_pairs = [(item['source'], item['target']) for item in shuffled[split:]]

    # Строим словарь по тренировочной части
    mapping = build_mapping(train_pairs)

    # Вычисляем BLEU на валидационной части
    references = [[item['target']] for item in shuffled[split:]]
    hypotheses = [translate(item['source'], mapping) for item in shuffled[split:]]
    bleu = corpus_bleu(hypotheses, references)
    print(f"BLEU score on validation set: {bleu.score:.2f}")

    # Обрабатываем тестовые данные
    submissions = []
    for item in test_data:
        src = item['source']
        submissions.append({
            "source": src,
            "translation": translate(src, mapping)
        })

    with open('submission.json', 'w', encoding='utf-8') as f:
        json.dump(submissions, f, ensure_ascii=False, indent=2)

if __name__ == '__main__':
    main()