def solve():
    s = input().strip()
    n = len(s)
    digits = [int(c) for c in s]

    # Удалить все не-нули → остаётся 0 (делится на 75)
    best = n - digits.count(0)

    # Префиксные суммы и счётчики по mod 3
    psum = [0] * (n + 1)
    cnt = [[0, 0, 0] for _ in range(n + 1)]
    for i in range(n):
        psum[i + 1] = psum[i] + digits[i]
        cnt[i + 1] = cnt[i][:]
        cnt[i + 1][digits[i] % 3] += 1

    # 75 = 25 × 3 → последние две цифры ∈ {00,25,50,75} + сумма цифр % 3 == 0
    for d1, d2 in [(0,0), (2,5), (5,0), (7,5)]:
        j = -1
        for p in range(n - 1, -1, -1):
            if digits[p] == d2:
                j = p
                break
        if j < 0:
            continue

        for p in range(j - 1, -1, -1):
            if digits[p] != d1:
                continue
            base = n - p - 2
            if base >= best:
                break
            r = (psum[p] + d1 + d2) % 3
            if r == 0:
                removed = 0
            elif r == 1:
                removed = 1 if cnt[p][1] > 0 else (2 if cnt[p][2] >= 2 else n)
            else:
                removed = 1 if cnt[p][2] > 0 else (2 if cnt[p][1] >= 2 else n)
            best = min(best, base + removed)
            if removed == 0:
                break

    print(best)

solve()