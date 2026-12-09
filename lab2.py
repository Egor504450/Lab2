import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class Ev:
    def __init__(self, f, N=None):
        self.f = f
        self.N = N
        self.Nf = 0
        self.cache = {}

    def known(self, x):
        return float(x) in self.cache

    def __call__(self, x):
        x = float(x)
        if x in self.cache:
            return self.cache[x]
        if self.N is not None and self.Nf >= self.N:
            raise RuntimeError("budget")
        y = float(self.f(x))
        self.cache[x] = y
        self.Nf += 1
        return y


def f0(x):
    return 1.0


def f1(x):
    return x


def f2(x):
    return -x


def f3(x):
    return (x - 0.37) ** 2


def f4(x):
    return abs(x - 0.37)


def f5(x):
    return (x - 0.37) ** 4


def f6(x):
    return (max(abs(x - 0.37) - 0.4, 0.0)) ** 2


def fb(x):
    return (x - 2.0) ** 2


def g(x):
    return min((x - 1.2) ** 2, (x + 0.8) ** 2 + 0.15)


FUNCS = {
    "f0": f0,
    "f1": f1,
    "f2": f2,
    "f3": f3,
    "f4": f4,
    "f5": f5,
    "f6": f6,
    "fb": fb,
    "g": g,
    "g2": g,
}


def info(name):
    if name == "f0":
        return 1.0, (-2.0, 2.0)
    if name == "f1":
        return -2.0, [-2.0]
    if name == "f2":
        return -2.0, [2.0]
    if name == "f3":
        return 0.0, [0.37]
    if name == "f4":
        return 0.0, [0.37]
    if name == "f5":
        return 0.0, [0.37]
    if name == "f6":
        return 0.0, (-0.03, 0.77)
    if name == "fb":
        return 0.0, [2.0]
    if name == "g":
        return 0.0, [1.2]
    if name == "g2":
        return 0.0, [1.2]
    raise KeyError(name)


def Ex(x, X):
    if isinstance(X, tuple):
        lo, hi = X
        if lo <= x <= hi:
            return 0.0
        return min(abs(x - lo), abs(x - hi))
    return min(abs(x - z) for z in X)


def make_result(method, name, res, eps=None, N=None):
    f = FUNCS[name]
    fs, X = info(name)
    return {
        "method": method,
        "function": name,
        "eps": eps,
        "budget": N,
        "Nf": res["Nf"],
        "L": res["L"],
        "x": res["x"],
        "Ex": Ex(res["x"], X),
        "Ef": f(res["x"]) - fs,
        "reason": res["reason"],
    }


def grid_search(f, a, b, eps=None, N=None):
    ev = Ev(f, N)
    ev(a)
    ev(b)
    L0 = b - a
    if eps is not None:
        n = math.ceil(L0 / eps) + 1
        if n > 100000:
            return {"x": 0.5 * (a + b), "L": L0, "Nf": ev.Nf, "reason": "limit", "history": []}
    else:
        n = max(2, min(N - 1, 100000))
    xs = np.linspace(a, b, n)
    vals = []
    for x in xs:
        vals.append(ev(float(x)))
    i = int(np.argmin(vals))
    if n == 1:
        left, right = a, b
    elif i == 0:
        left, right = a, float(xs[1])
    elif i == n - 1:
        left, right = float(xs[-2]), b
    else:
        left, right = float(xs[i - 1]), float(xs[i + 1])
    xh = 0.5 * (left + right)
    if not ev.known(xh) and (N is None or ev.Nf < N):
        ev(xh)
    if eps is not None and right - left <= 2 * eps:
        reason = "eps"
    elif N is not None:
        reason = "budget"
    else:
        reason = "limit"
    return {"x": xh, "L": right - left, "Nf": ev.Nf, "reason": reason, "history": []}


def dichotomy(f, a, b, eps=None, N=None, delta=None):
    ev = Ev(f, N)
    ev(a)
    ev(b)
    if delta is None:
        delta = eps if eps is not None else 1e-6
    hist = []
    reason = ""
    while True:
        L = b - a
        if eps is not None and L <= 2 * eps:
            reason = "eps"
            break
        mid = 0.5 * (a + b)
        c = mid - delta / 2.0
        d = mid + delta / 2.0
        if c <= a or d >= b or c >= d:
            reason = "round"
            break
        if N is not None:
            new = 0
            for z in (c, d):
                if not ev.known(z):
                    new += 1
            if ev.Nf + new > N - 1:
                reason = "budget"
                break
        aa, bb, cc, dd = a, b, c, d
        fc = ev(c)
        fd = ev(d)
        if fc <= fd:
            b = d
        else:
            a = c
        hist.append((aa, bb, cc, dd, a, b))
    xh = 0.5 * (a + b)
    if not ev.known(xh) and (N is None or ev.Nf < N):
        ev(xh)
    return {"x": xh, "L": b - a, "Nf": ev.Nf, "reason": reason, "history": hist}


def golden(f, a, b, eps=None, N=None):
    ev = Ev(f, N)
    ev(a)
    ev(b)
    r = (math.sqrt(5.0) - 1.0) / 2.0
    c = b - r * (b - a)
    d = a + r * (b - a)
    hist = []
    reason = ""
    while True:
        L = b - a
        if eps is not None and L <= 2 * eps:
            reason = "eps"
            break
        if N is not None:
            new = 0
            for z in (c, d):
                if not ev.known(z):
                    new += 1
            if ev.Nf + new > N - 1:
                reason = "budget"
                break
        aa, bb, cc, dd = a, b, c, d
        fc = ev(c)
        fd = ev(d)
        if fc <= fd:
            b = d
            d = c
            c = b - r * (b - a)
        else:
            a = c
            c = d
            d = a + r * (b - a)
        hist.append((aa, bb, cc, dd, a, b))
    xh = 0.5 * (a + b)
    if not ev.known(xh) and (N is None or ev.Nf < N):
        ev(xh)
    return {"x": xh, "L": b - a, "Nf": ev.Nf, "reason": reason, "history": hist}


def fib_search(f, a, b, eps=None, N=None):
    ev = Ev(f, N)
    ev(a)
    ev(b)
    L0 = b - a
    if eps is not None:
        target = L0 / (2.0 * eps)
        F = [0, 1, 1]
        while F[-1] < target:
            F.append(F[-1] + F[-2])
        n = len(F) - 1
        if n < 3:
            F = [0, 1, 1, 2]
            n = 3
    else:
        n = max(3, N - 2) if N is not None else 10
        F = [0, 1, 1]
        while len(F) <= n:
            F.append(F[-1] + F[-2])
    c = a + F[n - 2] / F[n] * (b - a)
    d = a + F[n - 1] / F[n] * (b - a)
    hist = []
    reason = ""
    k = n
    while k >= 3:
        if eps is not None and b - a <= 2 * eps:
            reason = "eps"
            break
        if N is not None:
            new = 0
            for z in (c, d):
                if not ev.known(z):
                    new += 1
            if ev.Nf + new > N - 1:
                reason = "budget"
                break
        aa, bb, cc, dd = a, b, c, d
        fc = ev(c)
        fd = ev(d)
        if fc <= fd:
            b = d
            d = c
            c = a + F[k - 3] / F[k - 1] * (b - a)
        else:
            a = c
            c = d
            d = a + F[k - 2] / F[k - 1] * (b - a)
        hist.append((aa, bb, cc, dd, a, b, k))
        k -= 1
    if reason == "":
        reason = "eps" if eps is not None else "budget"
    xh = 0.5 * (a + b)
    if not ev.known(xh) and (N is None or ev.Nf < N):
        ev(xh)
    return {"x": xh, "L": b - a, "Nf": ev.Nf, "reason": reason, "history": hist}


def brent(f, a, b, eps=None, N=None):
    ev = Ev(f, N)
    ev(a)
    ev(b)
    gr = (math.sqrt(5.0) - 1.0) / 2.0
    x = w = v = a + gr * (b - a)
    fx = fw = fv = ev(x)
    d = 0.0
    e = 0.0
    hist = []
    reason = ""
    while True:
        if eps is not None and b - a <= 2 * eps:
            reason = "eps"
            break
        m = 0.5 * (a + b)
        tol = eps if eps is not None else 1e-12
        if eps is not None and abs(x - m) <= tol - 0.5 * (b - a):
            reason = "eps"
            break
        if N is not None and ev.Nf >= N - 1:
            reason = "budget"
            break
        if abs(e) > tol:
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * r
            q = 2.0 * (q - r)
            if q > 0.0:
                p = -p
            q = abs(q)
            r = e
            e = d
            if q == 0.0:
                e = 0.0
            elif abs(p) < abs(0.5 * q * r) and p > q * (a - x) and p < q * (b - x):
                d = p / q
                u = x + d
                if u - a < 2.0 * tol or b - u < 2.0 * tol:
                    d = tol if m >= x else -tol
            else:
                e = (b - x) if x < m else (a - x)
                d = gr * e
        else:
            e = (b - x) if x < m else (a - x)
            d = gr * e
        if abs(d) < tol:
            d = tol if d > 0 else -tol
        u = x + d
        if u <= a or u >= b:
            e = (b - x) if x < m else (a - x)
            d = gr * e
            u = x + d
            if u <= a or u >= b:
                reason = "round"
                break
        if not ev.known(u) and N is not None and ev.Nf >= N - 1:
            reason = "budget"
            break
        aa, bb, xx, uu = a, b, x, u
        fu = ev(u)
        if fu <= fx:
            if u >= x:
                a = x
            else:
                b = x
            v, fv = w, fw
            w, fw = x, fx
            x, fx = u, fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw or w == x:
                v, fv = w, fw
                w, fw = u, fu
            elif fu <= fv or v == x or v == w:
                v, fv = u, fu
        hist.append((aa, bb, xx, uu, a, b))
    xh = 0.5 * (a + b)
    if not ev.known(xh) and (N is None or ev.Nf < N):
        ev(xh)
    return {"x": xh, "L": b - a, "Nf": ev.Nf, "reason": reason, "history": hist}


def run_one(method, name, a, b, eps=None, N=None):
    f = FUNCS[name]
    if method == "grid":
        res = grid_search(f, a, b, eps, N)
    elif method == "dich":
        res = dichotomy(f, a, b, eps, N, eps if eps is not None else 1e-6)
    elif method == "gold":
        res = golden(f, a, b, eps, N)
    elif method == "fib":
        res = fib_search(f, a, b, eps, N)
    elif method == "brent":
        res = brent(f, a, b, eps, N)
    else:
        raise ValueError(method)
    return make_result(method, name, res, eps, N)


def lengths(res):
    if not res["history"]:
        return [res["L"]]
    ls = []
    for h in res["history"]:
        ls.append(h[1] - h[0])
    ls.append(res["L"])
    return ls


rows = []
for name in ["f1", "f2", "f3", "f4", "f5", "f6"]:
    for eps in [1e-2, 1e-4, 1e-6]:
        for method in ["grid", "dich", "gold", "fib"]:
            rows.append(run_one(method, name, -2, 2, eps=eps))
df_acc = pd.DataFrame(rows)
df_acc.to_csv("task4_accuracy.csv", index=False)
print(df_acc.to_string(index=False))

rows = []
for name in ["f3", "f6"]:
    for N in [10, 20, 40]:
        for method in ["grid", "dich", "gold", "fib"]:
            rows.append(run_one(method, name, -2, 2, eps=None, N=N))
df_bud = pd.DataFrame(rows)
df_bud.to_csv("task4_budget.csv", index=False)
print(df_bud.to_string(index=False))

plt.figure()
for method in ["dich", "gold", "fib"]:
    f = FUNCS["f3"]
    if method == "dich":
        raw = dichotomy(f, -2, 2, eps=1e-4, delta=1e-4)
    elif method == "gold":
        raw = golden(f, -2, 2, eps=1e-4)
    else:
        raw = fib_search(f, -2, 2, eps=1e-4)
    ls = lengths(raw)
    plt.semilogy(range(len(ls)), ls, label=method)
plt.xlabel("k")
plt.ylabel("L_k")
plt.legend()
plt.grid(True)
plt.savefig("task3_L.png", dpi=150)
plt.close()

plt.figure()
for method in ["dich", "gold", "fib"]:
    f = FUNCS["f3"]
    if method == "dich":
        raw = dichotomy(f, -2, 2, eps=1e-4, delta=1e-4)
    elif method == "gold":
        raw = golden(f, -2, 2, eps=1e-4)
    else:
        raw = fib_search(f, -2, 2, eps=1e-4)
    ls = lengths(raw)
    rs = [ls[i + 1] / ls[i] for i in range(len(ls) - 1)]
    plt.plot(range(len(rs)), rs, label=method)
plt.xlabel("k")
plt.ylabel("L_{k+1}/L_k")
plt.legend()
plt.grid(True)
plt.savefig("task3_r.png", dpi=150)
plt.close()

rows = []
for name, aa, bb in [("g", -2, 2), ("g2", 0.5, 2)]:
    for method in ["grid", "dich", "gold", "fib"]:
        r = run_one(method, name, aa, bb, eps=1e-4)
        rows.append(r)
df_g = pd.DataFrame(rows)
df_g.to_csv("task5.csv", index=False)
print(df_g.to_string(index=False))

for name, aa, bb in [("g", -2, 2), ("g2", 0.5, 2)]:
    xg = 1.2
    for method in ["dich", "gold", "fib"]:
        f = FUNCS[name]
        if method == "dich":
            raw = dichotomy(f, aa, bb, eps=1e-4, delta=1e-4)
        elif method == "gold":
            raw = golden(f, aa, bb, eps=1e-4)
        else:
            raw = fib_search(f, aa, bb, eps=1e-4)
        first = None
        for i, h in enumerate(raw["history"]):
            if not (h[4] <= xg <= h[5]):
                first = (i, h)
                break
        print(name, method, first)

rows = []
for name in ["f3", "f5"]:
    for A in [1e-12, 1.0, 1e12]:
        for B in [0.0, 1e16]:
            fun = lambda x, A=A, B=B, name=name: A * FUNCS[name](x) + B
            raw = golden(fun, -2, 2, eps=1e-6)
            r = make_result("gold", name, raw, 1e-6, None)
            r["A"] = A
            r["B"] = B
            rows.append(r)
df_scale = pd.DataFrame(rows)
df_scale.to_csv("task6.csv", index=False)
print(df_scale.to_string(index=False))

rows = []
for name in ["f3", "f4", "f5"]:
    for eps in [1e-4, 1e-6]:
        for method in ["gold", "brent"]:
            rows.append(run_one(method, name, -2, 2, eps=eps))
df_brent = pd.DataFrame(rows)
df_brent.to_csv("task7.csv", index=False)
print(df_brent.to_string(index=False))

plt.figure()
for method in ["gold", "brent"]:
    for name in ["f3", "f4", "f5"]:
        r = run_one(method, name, -2, 2, eps=1e-6)
        plt.scatter(r["Nf"], max(r["Ex"], 1e-16), label=method + " " + name)
plt.yscale("log")
plt.xlabel("N_f")
plt.ylabel("E_x")
plt.legend()
plt.grid(True)
plt.savefig("task7_compare.png", dpi=150)
plt.close()
