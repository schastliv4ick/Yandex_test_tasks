import torch
import re
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "HuggingFaceTB/SmolLM2-360M-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype="auto", device_map="auto")

def extract_password(text: str) -> str:
    # оставляем только латинские буквы и цифры
    clean = re.sub(r'[^a-zA-Z0-9]', '', text)
    return clean[:16]  # берём первые 16 символов

with open("input.txt", "r", encoding="utf-8") as f:
    phrases = [line.strip() for line in f if line.strip()]

passwords = []
for phrase in phrases:
    # просто подаём фразу, без шаблона чата
    inputs = tokenizer(phrase, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=20,        # генерируем с запасом
            do_sample=False,          # детерминированно
            pad_token_id=tokenizer.eos_token_id,
        )
    
    generated_ids = outputs[0][inputs['input_ids'].shape[1]:]
    raw = tokenizer.decode(generated_ids, skip_special_tokens=True)
    password = extract_password(raw)
    
    # если пароль короче 16, можно повторить с большим числом токенов, но по условию такого не должно быть
    passwords.append(password)

with open("output.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(passwords))

print("Готово! Пароли сохранены в output.txt")