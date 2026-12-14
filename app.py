# 79 thuật toán dự đoán chẵn/lẻ — port từ index.js gốc (giữ nguyên logic)
import math
import random

NAN = float('nan')
INF = float('inf')


def jdiv(a, b):
    try:
        return a / b
    except ZeroDivisionError:
        if a != a or a == 0:
            return NAN
        return INF if a > 0 else -INF


def jmax(*a):
    return NAN if any(x != x for x in a) else max(a)


def jmin(*a):
    return NAN if any(x != x for x in a) else min(a)


def jexp(x):
    try:
        return math.exp(x)
    except OverflowError:
        return INF


def jlog(x):
    if x != x or x < 0:
        return NAN
    if x == 0:
        return -INF
    return math.log(x)


def jpow(a, b):
    try:
        return math.pow(a, b)
    except OverflowError:
        return INF
    except ValueError:
        return NAN


def sig(z):
    return 1 / (1 + jexp(-z))


def c1(x):  # chan -> 1, le -> 0
    return 1 if x == 'chan' else 0


def s1(x):  # chan -> 1, le -> -1
    return 1 if x == 'chan' else -1


def cnt(arr):
    return sum(1 for x in arr if x == 'chan')


def opp(x):
    return 'le' if x == 'chan' else 'chan'


def P(pred, conf):
    return (pred, conf)


# === NHÓM 1: THỐNG KÊ ===
def _ma(r, n, th, base, mul):
    k = cnt(r[:n])
    return P('chan' if k >= th else 'le', base + k * mul)

def ma3(r): return _ma(r, 3, 2, 60, 10)
def ma5(r): return _ma(r, 5, 3, 60, 8)
def ma7(r): return _ma(r, 7, 4, 60, 6)
def ma10(r): return _ma(r, 10, 5, 60, 5)

def ema(r):
    e = c1(r[0]); a = 0.3
    for i in range(1, min(20, len(r))):
        e = a * c1(r[i]) + (1 - a) * e
    return P('chan' if e > 0.5 else 'le', abs(e - 0.5) * 200)

def wma(r):
    ws = wt = 0
    for i in range(min(10, len(r))):
        w = 10 - i
        ws += c1(r[i]) * w
        wt += w
    v = ws / wt
    return P('chan' if v > 0.5 else 'le', abs(v - 0.5) * 200)

def holt_winters(r):
    l = c1(r[0]); t = 0
    for i in range(1, min(20, len(r))):
        v = c1(r[i])
        nl = 0.2 * v + 0.8 * (l + t)
        t = 0.1 * (nl - l) + 0.9 * t
        l = nl
    return P('chan' if l + t > 0.5 else 'le', abs(l + t - 0.5) * 200)

def arima(r):
    diff = [c1(r[i - 1]) - c1(r[i]) for i in range(1, len(r))]
    ma = sum(diff[:2]) / 2
    ar = sum(diff[:2]) / 2
    f = c1(r[0]) + (ar + ma) / 2
    return P('chan' if f > 0.5 else 'le', abs(f - 0.5) * 200)

def sarima(r):
    seasonal = [1 if r[i] == r[i + 1] else 0 for i in range(min(12, len(r) - 1))]
    s = sum(seasonal) / len(seasonal)
    trend = cnt(r[:5]) / 5
    f = (trend + s) / 2
    return P('chan' if f > 0.5 else 'le', abs(f - 0.5) * 200)

def garch(r):
    variance = 0.5
    for i in range(1, min(20, len(r))):
        d = c1(r[i]) - c1(r[i - 1])
        variance = 0.1 * d * d + 0.9 * variance
    return P(opp(r[0]), min(90, 50 + variance * 50))


# === NHÓM 2: MACHINE LEARNING ===
def _knn(r, w, kmax):
    d = []
    for i in range(1, min(30, len(r))):
        dist = 0
        for j in range(w):
            if i + j < len(r) and r[j] != r[i + j]:
                dist += 1
        d.append((dist, r[i - 1]))
    d.sort(key=lambda x: x[0])
    k = min(kmax, len(d))
    c = cnt([x[1] for x in d[:k]])
    return P('chan' if c > k / 2 else 'le', (c / k) * 100)

def knn3(r): return _knn(r, 3, 5)
def knn5(r): return _knn(r, 5, 7)

def naive_bayes(r):
    n = len(r)
    p_chan = cnt(r) / n
    p_le = 1 - p_chan
    cond = {'chan': {}, 'le': {}}
    for i in range(1, min(20, n)):
        prev, curr = r[i - 1], r[i]
        cond[curr][prev] = cond[curr].get(prev, 0) + 1
    last = r[0]
    post_chan = p_chan * ((cond['chan'].get(last, 0) or 1) / n)
    post_le = p_le * ((cond['le'].get(last, 0) or 1) / n)
    return P('chan' if post_chan > post_le else 'le', jdiv(jmax(post_chan, post_le), post_chan + post_le) * 100)

def _entropy(arr):
    if len(arr) == 0:
        return 0
    c = cnt(arr) / len(arr)
    l = 1 - c
    return -(c * math.log2(c or 1) + l * math.log2(l or 1))

def decision_tree(r):
    n = len(r)
    best_gain = 0; best_feat = 0
    for f in range(4):
        left = []; right = []
        for i in range(4, min(40, n)):
            val = r[i - 4 + f]
            (left if val == 'chan' else right).append(r[i])
        gain = _entropy(r[4:40]) - (len(left) / 40) * _entropy(left) - (len(right) / 40) * _entropy(right)
        if gain > best_gain:
            best_gain = gain; best_feat = f
    test = r[best_feat]
    c = l = 0
    for i in range(4, min(40, n)):
        val = r[i - 4 + best_feat]
        if val == test:
            if r[i] == 'chan': c += 1
            else: l += 1
    return P('chan' if c > l else 'le', (max(c, l) / (c + l + 1)) * 100)

def random_forest(r):
    cv = lv = 0
    for _ in range(20):
        sample = [r[random.randrange(len(r))] for _ in range(30)]
        if cnt(sample) > 15: cv += 1
        else: lv += 1
    return P('chan' if cv > lv else 'le', (max(cv, lv) / 20) * 100)

def gradient_boost(r):
    pred = 0.5
    for _ in range(30):
        residual = c1(r[0]) - pred
        pred += 0.1 * (0.1 if residual > 0 else -0.1)
    return P('chan' if pred > 0.5 else 'le', abs(pred - 0.5) * 200)

def xgboost(r):
    score = 0
    for _ in range(20):
        th = random.random(); w = random.random()
        if c1(r[0]) > th: score += w
        else: score -= w
    return P('chan' if score > 0 else 'le', min(95, abs(score) * 10))

def lightgbm(r):
    bins = 10
    hist = [0] * bins
    for i in range(min(30, len(r))):
        b = (i * bins) // 30
        hist[b] += 1 if r[i] == 'chan' else -1
    grad = sum(hist)
    return P('chan' if grad > 0 else 'le', min(95, abs(grad) * 5))

def catboost(r):
    cats = [c1(x) for x in r[:10]]
    pred = 0
    for i in range(len(cats)):
        pred += cats[i] * math.exp(-i / 3)
    pred = 1 / (1 + math.exp(-pred / 5))
    return P('chan' if pred > 0.5 else 'le', abs(pred - 0.5) * 200)

def logistic_regression(r):
    w = b = 0.0
    for i in range(1, min(30, len(r))):
        x = s1(r[i - 1]); y = c1(r[i])
        pred = sig(w * x + b)
        err = y - pred
        w += 0.01 * err * x
        b += 0.01 * err
    last = s1(r[0])
    final = sig(w * last + b)
    return P('chan' if final > 0.5 else 'le', abs(final - 0.5) * 200)

def svm_linear(r):
    w = b = 0.0
    for i in range(1, min(30, len(r))):
        x = s1(r[i - 1]); y = s1(r[i])
        if y * (w * x + b) <= 1:
            w += 0.01 * y * x
            b += 0.01 * y
    pred = w * s1(r[0]) + b
    return P('chan' if pred > 0 else 'le', min(95, abs(pred) * 50))

def svm_rbf(r):
    gamma = 0.5
    alpha = [0.0] * 30
    m = min(30, len(r))
    for _ in range(20):
        for i in range(1, m):
            x = s1(r[i - 1]); y = s1(r[i])
            pred = 0.0
            for j in range(1, m):
                xj = s1(r[j - 1])
                pred += alpha[j] * math.exp(-gamma * (x - xj) ** 2)
            if y * pred <= 1:
                alpha[i] += 0.01
    last = s1(r[0]); final = 0.0
    for j in range(1, m):
        xj = s1(r[j - 1])
        final += alpha[j] * math.exp(-gamma * (last - xj) ** 2)
    return P('chan' if final > 0 else 'le', min(95, abs(final) * 50))

def perceptron(r):
    w = b = 0.0
    for _ in range(10):
        for i in range(1, min(30, len(r))):
            x = c1(r[i - 1]); y = c1(r[i])
            pred = 1 if w * x + b > 0 else 0
            if pred != y:
                w += 0.1 * (y - pred) * x
                b += 0.1 * (y - pred)
    final = w * c1(r[0]) + b
    return P('chan' if final > 0 else 'le', min(90, abs(final) * 50))

def mlp(r):
    w1 = [random.random() for _ in range(3)]
    w2 = [random.random() for _ in range(3)]
    b1 = random.random(); b2 = random.random()
    for _ in range(20):
        for i in range(3, min(30, len(r))):
            x = [c1(r[i - 3]), c1(r[i - 2]), c1(r[i - 1])]
            y = c1(r[i])
            h = sum(x[j] * w1[j] for j in range(3))
            h = sig(h + b1)
            out = sum(h * w2[j] for j in range(3))
            out = sig(out + b2)
            err = y - out
            for j in range(3): w2[j] += 0.1 * err * h
            for j in range(3): w1[j] += 0.1 * err * w2[j] * h * (1 - h) * x[j]
    x = [c1(r[0]), c1(r[1]), c1(r[2])]
    h = sum(x[j] * w1[j] for j in range(3))
    h = sig(h + b1)
    out = sum(h * w2[j] for j in range(3))
    out = sig(out + b2)
    return P('chan' if out > 0.5 else 'le', abs(out - 0.5) * 200)


# === NHÓM 3: DEEP LEARNING ===
def rnn(r):
    h = 0.0
    for i in range(min(20, len(r))):
        h = math.tanh(0.5 * h + 0.5 * s1(r[i]))
    return P('chan' if h > 0 else 'le', abs(h) * 100)

def lstm(r):
    c = h = 0.0
    for i in range(min(20, len(r))):
        x = s1(r[i])
        f, ig, o = 0.9, 0.1, 0.5
        c = f * c + ig * x
        h = o * math.tanh(c)
    return P('chan' if h > 0 else 'le', abs(h) * 100)

def gru(r):
    h = 0.0
    for i in range(min(20, len(r))):
        x = s1(r[i])
        z = sig(0.7 * h + x)
        rr = sig(0.3 * h + x)
        ht = math.tanh(x + rr * h)
        h = (1 - z) * h + z * ht
    return P('chan' if h > 0 else 'le', abs(h) * 100)

def bilstm(r):
    fwd = bwd = 0.0
    m = min(15, len(r))
    for i in range(m):
        fwd = math.tanh(0.5 * fwd + 0.5 * s1(r[i]))
    for i in range(m - 1, -1, -1):
        bwd = math.tanh(0.5 * bwd + 0.5 * s1(r[i]))
    h = (fwd + bwd) / 2
    return P('chan' if h > 0 else 'le', abs(h) * 100)

def autoencoder(r):
    enc = []
    for i in range(0, min(15, len(r)), 3):
        enc.append(cnt(r[i:i + 3]) / 3)
    avg = sum(enc) / len(enc)
    return P('chan' if avg > 0.5 else 'le', abs(avg - 0.5) * 200)

def cnn1d(r):
    feats = []
    for fs in (2, 3, 4):
        mx = 0
        for i in range(0, len(r) - fs + 1):
            mx = max(mx, cnt(r[i:i + fs]) / fs)
        feats.append(mx)
    avg = sum(feats) / len(feats)
    return P('chan' if avg > 0.5 else 'le', abs(avg - 0.5) * 200)

def transformer(r):
    att_sum = wt_sum = 0.0
    q = c1(r[0])
    for i in range(1, min(15, len(r))):
        k = c1(r[i]); v = c1(r[i - 1])
        att = math.exp(-abs(q - k) / 2)
        att_sum += att * v
        wt_sum += att
    out = att_sum / wt_sum
    return P('chan' if out > 0.5 else 'le', abs(out - 0.5) * 200)

def attention(r):
    weights = []
    for i in range(min(10, len(r))):
        w = math.exp(-i / 3)
        if i > 0 and r[i] == r[0]:
            w *= 1.5
        weights.append(w)
    total = sum(weights)
    cs = ls = 0.0
    for i in range(len(weights)):
        w = weights[i] / total
        if r[i] == 'chan': cs += w
        else: ls += w
    return P('chan' if cs > ls else 'le', abs(cs - ls) * 100)

def resnet(r):
    x = float(s1(r[0])); residual = x
    for i in range(1, min(10, len(r))):
        x = math.tanh(0.5 * x + 0.5 * s1(r[i]))
    x = (x + residual) / 2
    return P('chan' if x > 0 else 'le', abs(x) * 100)

def dqn(r):
    q = {}
    n = len(r)
    state = ','.join(r[:3])
    for i in range(3, min(30, n)):
        action = r[i]
        reward = 1 if (i + 1 < n and r[i + 1] == action) else -0.5
        nxt = ','.join(r[i - 2:i + 1])
        if state not in q: q[state] = {'chan': 0.0, 'le': 0.0}
        if nxt not in q: q[nxt] = {'chan': 0.0, 'le': 0.0}
        q[state][action] += 0.1 * (reward + 0.9 * max(q[nxt]['chan'], q[nxt]['le']) - q[state][action])
        state = nxt
    last = ','.join(r[:3])
    if last not in q:
        return P(opp(r[0]), 60)
    a, b = q[last]['chan'], q[last]['le']
    return P('chan' if a > b else 'le', abs(a - b) / max(a + b, 1) * 100)


# === NHÓM 4: TỐI ƯU HÓA ===
def _acc(pos, r):
    n = len(r)
    correct = 0
    for i in range(min(20, n - 1)):
        pred = 'chan' if pos * s1(r[i]) > 0 else 'le'
        if pred == r[i + 1]:
            correct += 1
    return correct / min(19, n - 1)

def _pred_pos(pos, r):
    return 'chan' if pos * s1(r[0]) > 0 else 'le'

def genetic(r):
    n = len(r)
    pop = [{'genes': [random.random() for _ in range(5)], 'fit': 0} for _ in range(20)]
    for _ in range(30):
        for ind in pop:
            correct = 0
            for i in range(min(20, n - 1)):
                score = 0
                for j in range(5):
                    if i + j < n:
                        score += ind['genes'][j] * s1(r[i + j])
                pred = 'chan' if score > 0 else 'le'
                if pred == r[i + 1]:
                    correct += 1
            ind['fit'] = correct / min(19, n - 1)
        pop.sort(key=lambda x: -x['fit'])
        pop = pop[:10]
        while len(pop) < 20:
            p1 = pop[int(random.random() * 10)]
            p2 = pop[int(random.random() * 10)]
            child = {'genes': [(g + p2['genes'][i]) / 2 for i, g in enumerate(p1['genes'])], 'fit': 0}
            if random.random() < 0.1:
                child['genes'][int(random.random() * 5)] += (random.random() - 0.5) * 0.2
            pop.append(child)
    score = sum(pop[0]['genes'][j] * s1(r[j]) for j in range(min(5, n)))
    return P('chan' if score > 0 else 'le', min(95, pop[0]['fit'] * 100 + 10))

def pso(r):
    parts = [{'pos': random.random() * 2 - 1, 'vel': (random.random() - 0.5) * 0.5, 'bp': 0.0, 'bf': -INF} for _ in range(15)]
    g = {'pos': 0.0, 'fit': -INF}
    for _ in range(20):
        for p in parts:
            fit = _acc(p['pos'], r)
            if fit > p['bf']: p['bf'] = fit; p['bp'] = p['pos']
            if fit > g['fit']: g['fit'] = fit; g['pos'] = p['pos']
        for p in parts:
            p['vel'] = 0.7 * p['vel'] + 0.5 * random.random() * (p['bp'] - p['pos']) + 0.5 * random.random() * (g['pos'] - p['pos'])
            p['pos'] += p['vel']
            p['pos'] = max(-1, min(1, p['pos']))
    return P(_pred_pos(g['pos'], r), min(95, g['fit'] * 100 + 10))

def simulated_annealing(r):
    curr = random.random() * 2 - 1
    best = curr; best_fit = -INF; temp = 1.0
    for _ in range(50):
        fit = _acc(curr, r)
        if fit > best_fit: best_fit = fit; best = curr
        neighbor = curr + (random.random() - 0.5) * temp
        n_fit = _acc(neighbor, r)
        if n_fit > fit or math.exp((n_fit - fit) / temp) > random.random():
            curr = neighbor
        temp *= 0.95
    return P(_pred_pos(best, r), min(95, best_fit * 100 + 10))

def ant_colony(r):
    ph = [1.0, 1.0]
    best_sol = None; best_fit = -INF
    n = len(r)
    for _ in range(20):
        for _a in range(10):
            tot = sum(ph)
            prob = [p / tot for p in ph]
            choice = 0 if random.random() < prob[0] else 1
            pred = 'chan' if choice == 0 else 'le'
            correct = sum(1 for i in range(min(20, n)) if r[i] == pred)
            fit = correct / min(20, n)
            if fit > best_fit: best_fit = fit; best_sol = pred
            ph[choice] += fit * 0.1
        ph = [p * 0.9 for p in ph]
    return P(best_sol, min(95, best_fit * 100 + 10))

def bee_colony(r):
    bees = [{'pos': random.random() * 2 - 1, 'fit': 0} for _ in range(12)]
    for _ in range(25):
        for b in bees: b['fit'] = _acc(b['pos'], r)
        bees.sort(key=lambda x: -x['fit'])
        for i in range(6, 12): bees[i]['pos'] = random.random() * 2 - 1
        for i in range(6):
            bees[i]['pos'] = max(-1, min(1, bees[i]['pos'] + (random.random() - 0.5) * 0.3))
    best = bees[0]
    return P(_pred_pos(best['pos'], r), min(95, best['fit'] * 100 + 10))

def firefly(r):
    ff = [{'pos': random.random() * 2 - 1, 'inten': 0} for _ in range(15)]
    for _ in range(30):
        for f in ff: f['inten'] = _acc(f['pos'], r)
        for i in range(len(ff)):
            for j in range(len(ff)):
                if ff[j]['inten'] > ff[i]['inten']:
                    beta = 0.5 * math.exp(-(ff[i]['pos'] - ff[j]['pos']) ** 2)
                    ff[i]['pos'] += beta * (ff[j]['pos'] - ff[i]['pos']) + (random.random() - 0.5) * 0.1
    best = ff[0]
    for b in ff[1:]:
        best = best if best['inten'] > b['inten'] else b
    return P(_pred_pos(best['pos'], r), min(95, best['inten'] * 100 + 10))

def cuckoo_search(r):
    nests = [{'pos': random.random() * 2 - 1, 'fit': 0} for _ in range(15)]
    def pick():
        b = nests[0]
        for x in nests[1:]:
            b = b if b['fit'] > x['fit'] else x
        return b
    for _ in range(30):
        for nst in nests: nst['fit'] = _acc(nst['pos'], r)
        best = pick()
        new_pos = best['pos'] + random.random() * 0.2
        new_fit = _acc(new_pos, r)
        if new_fit > best['fit']: best['pos'] = new_pos
        nests[int(random.random() * len(nests))]['pos'] = random.random() * 2 - 1
    best = pick()
    return P(_pred_pos(best['pos'], r), min(95, best['fit'] * 100 + 10))

def bat_algorithm(r):
    bats = [{'pos': random.random() * 2 - 1, 'vel': 0.0, 'freq': random.random(), 'loud': 0.5} for _ in range(15)]
    best = {'pos': 0.0, 'fit': -INF}
    for _ in range(30):
        for b in bats:
            b['freq'] = random.random()
            b['vel'] += (b['pos'] - best['pos']) * b['freq']
            b['pos'] += b['vel']
            fit = _acc(b['pos'], r)
            if fit > best['fit']: best['fit'] = fit; best['pos'] = b['pos']
            if random.random() < b['loud']:
                new_pos = best['pos'] + (random.random() - 0.5) * 0.1
                new_fit = _acc(new_pos, r)
                if new_fit > fit:
                    b['pos'] = new_pos
                    b['loud'] *= 0.9
    return P(_pred_pos(best['pos'], r), min(95, best['fit'] * 100 + 10))

def grey_wolf(r):
    wolves = [{'pos': random.random() * 2 - 1, 'fit': 0} for _ in range(10)]
    alpha = None
    for _ in range(30):
        for w in wolves: w['fit'] = _acc(w['pos'], r)
        wolves.sort(key=lambda x: -x['fit'])
        alpha, beta, delta = wolves[0], wolves[1], wolves[2]
        for w in wolves:
            r1, r2 = random.random(), random.random()
            A1 = 2 * 0.5 * r1 - 0.5; C1 = 2 * r2
            X1 = alpha['pos'] - A1 * abs(C1 * alpha['pos'] - w['pos'])
            r3, r4 = random.random(), random.random()
            A2 = 2 * 0.5 * r3 - 0.5; C2 = 2 * r4
            X2 = beta['pos'] - A2 * abs(C2 * beta['pos'] - w['pos'])
            r5, r6 = random.random(), random.random()
            A3 = 2 * 0.5 * r5 - 0.5; C3 = 2 * r6
            X3 = delta['pos'] - A3 * abs(C3 * delta['pos'] - w['pos'])
            w['pos'] = (X1 + X2 + X3) / 3
    return P(_pred_pos(alpha['pos'], r), min(95, alpha['fit'] * 100 + 10))


# === NHÓM 5: CHUYÊN BIỆT ===
def markov1(r):
    t = {'chan': {'chan': 0, 'le': 0}, 'le': {'chan': 0, 'le': 0}}
    for i in range(1, len(r)): t[r[i - 1]][r[i]] += 1
    last = r[0]
    total = t[last]['chan'] + t[last]['le']
    if total == 0: return P(opp(r[0]), 60)
    p = t[last]['chan'] / total
    return P('chan' if p > 0.5 else 'le', max(p, 1 - p) * 100)

def _markov_n(r, n, fallback):
    t = {}
    for i in range(n, len(r)):
        st = tuple(r[i - n:i])
        t.setdefault(st, {'chan': 0, 'le': 0})[r[i]] += 1
    st = tuple(r[:n])
    if st not in t: return fallback(r)
    total = t[st]['chan'] + t[st]['le']
    p = t[st]['chan'] / total
    return P('chan' if p > 0.5 else 'le', max(p, 1 - p) * 100)

def markov2(r): return _markov_n(r, 2, markov1)
def markov3(r): return _markov_n(r, 3, markov2)

def hidden_markov(r):
    K = ('chan', 'le')
    trans = {'chan': {'chan': 0.5, 'le': 0.5}, 'le': {'chan': 0.5, 'le': 0.5}}
    emit = {'chan': {'chan': 0.6, 'le': 0.4}, 'le': {'chan': 0.4, 'le': 0.6}}
    gamma = []
    for _ in range(5):
        gamma = []
        for i in range(len(r)):
            if i == 0:
                fc = emit['chan'][r[i]] * 0.5
                fl = emit['le'][r[i]] * 0.5
            else:
                g = gamma[i - 1]
                fc = emit['chan'][r[i]] * (g['chan'] * trans['chan']['chan'] + g['le'] * trans['le']['chan'])
                fl = emit['le'][r[i]] * (g['chan'] * trans['chan']['le'] + g['le'] * trans['le']['le'])
            norm = fc + fl
            gamma.append({'chan': jdiv(fc, norm), 'le': jdiv(fl, norm)})
        # (bản gốc JS nhân vào chính ma trận đang reset về 0 nên ra toàn 0/NaN -> đã sửa dùng ma trận cũ)
        old_t = trans
        trans = {'chan': {'chan': 0.0, 'le': 0.0}, 'le': {'chan': 0.0, 'le': 0.0}}
        for i in range(1, len(r)):
            for s_1 in K:
                for s_2 in K:
                    trans[s_1][s_2] += gamma[i - 1][s_1] * old_t[s_1][s_2] * emit[s_2][r[i]]
        for s_1 in K:
            total = trans[s_1]['chan'] + trans[s_1]['le']
            if total > 0:
                trans[s_1]['chan'] /= total
                trans[s_1]['le'] /= total
    last = gamma[0]
    p = last['chan'] * trans['chan']['chan'] + last['le'] * trans['le']['chan']
    return P('chan' if p > 0.5 else 'le', abs(p - 0.5) * 200)

def monte_carlo(r):
    cw = 0
    for _ in range(100):
        sim = [r[0]]
        for i in range(1, 5):
            m = min(10, i)
            rate = cnt(r[:m]) / m
            sim.append('chan' if random.random() < rate else 'le')
        if sim[-1] == 'chan': cw += 1
    return P('chan' if cw > 50 else 'le', (max(cw, 100 - cw) / 100) * 100)

def kalman(r):
    x = float(c1(r[0])); p = 1.0
    for i in range(1, min(15, len(r))):
        z = c1(r[i])
        p = p + 0.1
        k = p / (p + 0.1)
        x = x + k * (z - x)
        p = (1 - k) * p
    return P('chan' if x > 0.5 else 'le', abs(x - 0.5) * 200)

def particle_filter(r):
    ps = [{'st': 'chan' if random.random() > 0.5 else 'le', 'w': 1.0} for _ in range(100)]
    for i in range(1, min(15, len(r))):
        total = 0.0
        for p in ps:
            if random.random() < 0.3: p['st'] = opp(p['st'])
            p['w'] *= 0.7 if p['st'] == r[i] else 0.3
            total += p['w']
        for p in ps: p['w'] /= total
    cw = sum(p['w'] for p in ps if p['st'] == 'chan')
    return P('chan' if cw > 0.5 else 'le', abs(cw - 0.5) * 200)

def fourier(r):
    n = min(32, len(r))
    seq = [s1(x) for x in r[:n]]
    freqs = []
    k = 0
    while k < n / 2:
        re = im = 0.0
        for t in range(n):
            ang = 2 * math.pi * k * t / n
            re += seq[t] * math.cos(ang)
            im -= seq[t] * math.sin(ang)
        freqs.append(math.sqrt(re * re + im * im))
        k += 1
    max_f = 0; max_idx = 0
    for i in range(1, len(freqs)):
        if freqs[i] > max_f: max_f = freqs[i]; max_idx = i
    phase = math.atan2(seq[0] * math.sin(0.0), seq[0] * math.cos(0.0))
    nxt = math.cos(2 * math.pi * max_idx * 1 / n + phase)
    return P('chan' if nxt > 0 else 'le', jmin(90, jdiv(max_f, freqs[0]) * 50))

def wavelet(r):
    app = [float(s1(x)) for x in r[:16]]
    det = []
    sq = math.sqrt(2)
    while len(app) > 2:
        na = []; nd = []
        for i in range(0, len(app) - 1, 2):
            na.append((app[i] + app[i + 1]) / sq)
            nd.append((app[i] - app[i + 1]) / sq)
        det.append(nd)
        app = na
    recon = list(app)
    for i in range(len(det) - 1, -1, -1):
        nr = []
        for j in range(len(recon)):
            d = det[i][j] if j < len(det[i]) else 0
            nr.append((recon[j] + d) / sq)
            nr.append((recon[j] - d) / sq)
        recon = nr
    energy = sum(abs(x) for x in app) / len(app)
    return P('chan' if recon[0] > 0 else 'le', min(90, energy * 50))

def copula(r):
    seq = [c1(x) for x in r]
    mean = sum(seq) / len(seq)
    var = sum((x - mean) ** 2 for x in seq) / len(seq)
    cop = jdiv(jexp(jdiv(-((mean - 0.5) ** 2), 2 * var)), jpow(2 * math.pi * var, 0.5))
    return P('chan' if cop > 0.5 else 'le', jmin(90, cop * 100))

def bayesian_network(r):
    par = {}
    for i in range(1, min(20, len(r))):
        par.setdefault(r[i - 1], {'chan': 0, 'le': 0})[r[i]] += 1
    last = r[0]
    if last not in par: return P(opp(r[0]), 60)
    total = par[last]['chan'] + par[last]['le']
    p = par[last]['chan'] / total
    return P('chan' if p > 0.5 else 'le', max(p, 1 - p) * 100)

def causal_inference(r):
    m = min(30, len(r))
    causes = {}
    for lag in range(1, 6):
        corr = sum(1 for i in range(lag, m) if r[i - lag] == r[i])
        causes[lag] = corr / (m - lag)
    best_lag = 1; best_corr = 0
    for lag in range(1, 6):
        if causes[lag] > best_corr: best_corr = causes[lag]; best_lag = lag
    return P(r[best_lag - 1], best_corr * 100)

def granger_causality(r):
    m = min(30, len(r))
    fs = []
    for lag in range(1, 5):
        r1 = r2 = 0
        for i in range(lag, m):
            if r[i - lag] != r[i]: r1 += 1
            p2 = 'chan' if random.random() > 0.5 else 'le'
            if p2 != r[i]: r2 += 1
        fs.append(jdiv(r2 - r1, r2))
    best_f = jmax(*fs)
    best_lag = 0
    if best_f == best_f:
        best_lag = fs.index(best_f) + 1
    pred = r[best_lag - 1] if best_lag >= 1 else None
    return P(pred, jmin(90, best_f * 100))


# === NHÓM 6: ENSEMBLE ===
def _votes(preds):
    c = l = 0
    for p in preds.values():
        if p[0] == 'chan': c += 1
        else: l += 1
    return c, l

def _sum_conf(preds, f=lambda x: x):
    cw = lw = 0.0
    for p in preds.values():
        if p[0] == 'chan': cw += f(p[1])
        else: lw += f(p[1])
    return cw, lw

def voting(preds):
    c, l = _votes(preds)
    return P('chan' if c > l else 'le', (max(c, l) / (c + l)) * 100)

def weighted_voting(preds):
    cw, lw = _sum_conf(preds)
    return P('chan' if cw > lw else 'le', jdiv(jmax(cw, lw), cw + lw) * 100)

def stacking(preds):
    cw, lw = _sum_conf(preds, lambda x: x / 100)
    return P('chan' if cw > lw else 'le', jdiv(jmax(cw, lw), cw + lw) * 100)

def bayesian_averaging(preds):
    pc = pl = 0.5
    for p in preds.values():
        like = p[1] / 100
        if p[0] == 'chan': pc *= like; pl *= (1 - like)
        else: pc *= (1 - like); pl *= like
    tot = pc + pl
    pc = jdiv(pc, tot); pl = jdiv(pl, tot)
    return P('chan' if pc > pl else 'le', jmax(pc, pl) * 100)

def gb_ensemble(preds):
    pred = 0.5
    for p in preds.values():
        residual = c1(p[0]) - pred
        pred += 0.05 * residual * (p[1] / 100)
    return P('chan' if pred > 0.5 else 'le', abs(pred - 0.5) * 200)

def adaboost(preds):
    names = list(preds.keys())
    w = {n: 1 / len(names) for n in names}
    for _ in range(5):
        tot_err = 0.0
        for n, p in preds.items():
            err = 1 - (p[1] / 100)
            tot_err += err * w[n]
            w[n] *= jexp(err)
        alpha = 0.5 * jlog(jdiv(1 - tot_err, max(tot_err, 0.001)))
        for n in w: w[n] *= jexp(alpha * (preds[n][1] / 100))
    cw = lw = 0.0
    for n, p in preds.items():
        if p[0] == 'chan': cw += w[n]
        else: lw += w[n]
    return P('chan' if cw > lw else 'le', jdiv(jmax(cw, lw), cw + lw) * 100)

def random_subspace(preds):
    vals = list(preds.values())
    cv = lv = 0
    for _ in range(20):
        sub = [vals[int(random.random() * len(vals))] for _ in range(10)]
        if sum(1 for p in sub if p[0] == 'chan') > 5: cv += 1
        else: lv += 1
    return P('chan' if cv > lv else 'le', (max(cv, lv) / 20) * 100)

def bagging(preds):
    vals = list(preds.values())
    cv = lv = 0
    for _ in range(30):
        sample = [vals[int(random.random() * len(vals))] for _ in range(20)]
        if sum(1 for p in sample if p[0] == 'chan') > 10: cv += 1
        else: lv += 1
    return P('chan' if cv > lv else 'le', (max(cv, lv) / 30) * 100)

def boosting(preds):
    pred = 0.5
    alphas = [random.random() for _ in range(10)]
    vals = list(preds.values())
    for i in range(len(alphas)):
        p = vals[i % len(vals)]
        pred += alphas[i] * (c1(p[0]) - pred)
    return P('chan' if pred > 0.5 else 'le', abs(pred - 0.5) * 200)

def max_voting(preds):
    c, l = _votes(preds)
    return P('chan' if c > l else 'le', (max(c, l) / (c + l)) * 100)

def min_voting(preds):
    c, l = _votes(preds)
    return P('chan' if c > l else 'le', 100 - (abs(c - l) / (c + l)) * 100)

def median_voting(preds):
    votes = sorted(c1(p[0]) for p in preds.values())
    med = votes[len(votes) // 2]
    c = sum(votes)
    return P('chan' if med == 1 else 'le', (c / len(votes)) * 100)

def mode_voting(preds): return max_voting(preds)

def geometric_mean(preds):
    cp = lp = 1.0
    for p in preds.values():
        if p[0] == 'chan': cp *= p[1]
        else: lp *= p[1]
    k = 1 / len(preds)
    cm = jpow(cp, k); lm = jpow(lp, k)
    return P('chan' if cm > lm else 'le', jdiv(jmax(cm, lm), cm + lm) * 100)

def harmonic_mean(preds):
    cs = ls = 0.0
    for p in preds.values():
        if p[0] == 'chan': cs += jdiv(1, p[1])
        else: ls += jdiv(1, p[1])
    cm = jdiv(len(preds), cs); lm = jdiv(len(preds), ls)
    return P('chan' if cm > lm else 'le', jdiv(jmax(cm, lm), cm + lm) * 100)

def quadratic_mean(preds):
    cs = ls = 0.0
    for p in preds.values():
        if p[0] == 'chan': cs += p[1] ** 2
        else: ls += p[1] ** 2
    cm = math.sqrt(cs / len(preds)); lm = math.sqrt(ls / len(preds))
    return P('chan' if cm > lm else 'le', jdiv(jmax(cm, lm), cm + lm) * 100)

def weighted_median(preds):
    pairs = sorted(((c1(p[0]), p[1]) for p in preds.values()), key=lambda x: x[0])
    total = sum(w for _, w in pairs)
    cum = 0.0
    for v, w in pairs:
        cum += w
        if cum >= total / 2:
            return P('chan' if v == 1 else 'le', (cum / total) * 100)
    return P('chan', 50)

def soft_voting(preds):
    cp, lp = _sum_conf(preds, lambda x: x / 100)
    return P('chan' if cp > lp else 'le', jdiv(jmax(cp, lp), cp + lp) * 100)

def hard_voting(preds):
    c, l = _votes(preds)
    return P('chan' if c > l else 'le', min(99, (max(c, l) / (c + l)) * 100 + 5))

def super_ensemble(preds):
    metas = [voting(preds), weighted_voting(preds), stacking(preds), bayesian_averaging(preds),
             gb_ensemble(preds), adaboost(preds), random_subspace(preds), bagging(preds),
             boosting(preds), max_voting(preds), min_voting(preds), median_voting(preds),
             mode_voting(preds), geometric_mean(preds), harmonic_mean(preds), quadratic_mean(preds),
             weighted_median(preds), soft_voting(preds), hard_voting(preds)]
    c = sum(1 for m in metas if m[0] == 'chan')
    l = len(metas) - c
    avg = sum(m[1] for m in metas) / len(metas)
    return P('chan' if c > l else 'le', jmin(98, avg * 1.05))


# ========== TỔNG HỢP 79 THUẬT TOÁN ==========
def ultimate_prediction(sessions):
    r = [s['resultTruyenThong'] for s in sessions]
    if len(r) < 20:
        return {'prediction': 'chan' if cnt(r[:5]) >= 3 else 'le', 'confidence': 65}

    all_preds = {
        'ma3': ma3(r), 'ma5': ma5(r), 'ma7': ma7(r), 'ma10': ma10(r),
        'ema': ema(r), 'wma': wma(r), 'holt': holt_winters(r),
        'arima': arima(r), 'sarima': sarima(r), 'garch': garch(r),

        'knn3': knn3(r), 'knn5': knn5(r), 'bayes': naive_bayes(r),
        'tree': decision_tree(r), 'rf': random_forest(r), 'gb': gradient_boost(r),
        'xgb': xgboost(r), 'lgbm': lightgbm(r), 'cat': catboost(r),
        'lr': logistic_regression(r), 'svmL': svm_linear(r), 'svmR': svm_rbf(r),
        'perc': perceptron(r), 'mlp': mlp(r),

        'rnn': rnn(r), 'lstm': lstm(r), 'gru': gru(r), 'bilstm': bilstm(r),
        'auto': autoencoder(r), 'cnn': cnn1d(r), 'trans': transformer(r),
        'att': attention(r), 'res': resnet(r), 'dqn': dqn(r),

        'genetic': genetic(r), 'pso': pso(r), 'sa': simulated_annealing(r),
        'aco': ant_colony(r), 'bee': bee_colony(r), 'firefly': firefly(r),
        'cuckoo': cuckoo_search(r), 'bat': bat_algorithm(r), 'greywolf': grey_wolf(r),

        'm1': markov1(r), 'm2': markov2(r), 'm3': markov3(r),
        'hmm': hidden_markov(r), 'mc': monte_carlo(r), 'kalman': kalman(r),
        'pf': particle_filter(r), 'fourier': fourier(r), 'wavelet': wavelet(r),
        'copula': copula(r), 'bayesNet': bayesian_network(r),
        'causal': causal_inference(r), 'granger': granger_causality(r),
    }
    meta = super_ensemble(all_preds)
    conf = meta[1]
    changes = sum(1 for i in range(1, min(20, len(r))) if r[i] != r[i - 1])
    stability = 1 - changes / 19
    conf = conf * (0.7 + stability * 0.3)
    conf = jmin(98, jmax(65, conf))
    return {'prediction': meta[0], 'confidence': conf}


# ============================================================
#  SERVER — by Bhoazz1  (chỉ dùng thư viện có sẵn, 1 file duy nhất)
#  Mở link là hiện luôn: phiên tiếp theo + dự đoán + thống kê + lịch sử
# ============================================================
import json
import os
import threading
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

AUTHOR = 'Bhoazz1'
UPSTREAM = 'https://wcl.tele68.com/v1/chanlefull/lite-sessions'
PARAMS = {'cp': 'R', 'cl': 'R', 'pf': 'web', 'at': 'bc1qgk07vhn53ws7khy3840gjjvlw7qgzftfjgweq2'}
POLL_SECONDS = 2
MAX_HIST = 50

lock = threading.Lock()
state = {'sessions': [], 'preds': {}, 'updates': 0, 'last_update': None}


def label(x):
    return 'CHẴN' if x == 'chan' else 'LẺ'


def refresh():
    """Lấy dữ liệu mới; có phiên mới thì dự đoán luôn phiên kế tiếp (mỗi phiên chỉ dự đoán 1 lần)."""
    try:
        req = urllib.request.Request(UPSTREAM + '?' + urllib.parse.urlencode(PARAMS),
                                     headers={'User-Agent': 'Mozilla/5.0', 'Accept': 'application/json'})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode('utf-8')).get('list') or []
    except Exception as e:
        print('[loi]', e, flush=True)
        return
    if not data:
        return
    with lock:
        if not state['sessions'] or state['sessions'][0].get('id') != data[0].get('id'):
            state['updates'] += 1
            state['last_update'] = datetime.now(timezone.utc).isoformat()
        state['sessions'] = data
    nxt = data[0]['id'] + 1
    if nxt not in state['preds']:
        try:
            p = ultimate_prediction(data)['prediction']
        except Exception as e:
            print('[loi thuat toan]', e, flush=True)
            p = 'chan'
        with lock:
            state['preds'][nxt] = p
            for old in sorted(state['preds'])[:-MAX_HIST]:
                del state['preds'][old]
        print('[cap nhat] phien', nxt, '->', label(p), flush=True)


def loop():
    while True:
        refresh()
        time.sleep(POLL_SECONDS)


def build():
    with lock:
        sessions = list(state['sessions'])
        preds = dict(state['preds'])
    if not sessions:
        return {'phiên': '?', 'dự_đoán': 'ĐANG TẢI...', 'api_by': AUTHOR}
    nxt = sessions[0]['id'] + 1
    lich_su, dung, sai = [], 0, 0
    for s in sessions[:30]:
        p = preds.get(s['id'])
        if not p:
            continue
        ok = p == s['resultTruyenThong']
        dung, sai = (dung + 1, sai) if ok else (dung, sai + 1)
        lich_su.append({'phiên': s['id'], 'dự_đoán': label(p),
                        'kết_quả': label(s['resultTruyenThong']), 'đúng': ok})
    return {
        'phiên': nxt,
        'dự_đoán': label(preds[nxt]) if nxt in preds else 'ĐANG TẢI...',
        'thống_kê': {'đúng': dung, 'sai': sai},
        'lịch_sử': lich_su,
        'api_by': AUTHOR,
    }


class Handler(BaseHTTPRequestHandler):
    def _send(self, with_body=True):
        if not state['sessions']:
            refresh()
        body = json.dumps(build(), ensure_ascii=False, indent=2).encode('utf-8')
        self.send_response(200)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        if with_body:
            self.wfile.write(body)

    def do_GET(self):
        self._send(True)

    def do_HEAD(self):
        self._send(False)

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', '*')
        self.end_headers()

    def log_message(self, *a):
        pass


if __name__ == '__main__':
    threading.Thread(target=loop, daemon=True).start()
    port = int(os.environ.get('PORT', 10000))
    print('API by Bhoazz1 chạy ở cổng', port, flush=True)
    ThreadingHTTPServer(('0.0.0.0', port), Handler).serve_forever()
