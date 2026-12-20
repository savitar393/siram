# Label dari Claude Sonnet 5.5 (sesi ini) untuk 57 unit sampel phase5a (dev). Dilabeli BUTA terhadap skor.
# L: 1=didukung, 0=tidak didukung, p=sebagian/atribusi ambigu, a=kalimat abstain (benar menyatakan tidak ada info)
from collections import Counter

R = """
Q019|U01 1 .852 .0534 .9977 .0017
Q019|U02 1 .9958 .0022 .9971 .002
Q019|U03 p .0368 .0242 .9716 .0069
Q019|U04 p .1285 .4702 .4282 .1138
Q066|U01 1 .9393 .0328 .9616 .0095
Q066|U02 1 .9952 .0029 .9945 .0029
Q066|U03 1 .5516 .2815 .9807 .0067
Q066|U04 1 .9961 .002 .9948 .0027
Q090|U01 a .0882 .79 .2045 .4057
Q050|U01 1 .591 .0576 .9874 .0024
Q050|U02 1 .5689 .0801 .8936 .0031
Q050|U03 1 .6487 .068 .9903 .0023
Q050|U04 0 .4339 .0414 .0022 .8256
Q050|U05 0 .4169 .0204 .0068 .0006
Q061|U01 1 .8115 .0111 .9891 .0036
Q061|U02 1 .9843 .0126 .9867 .009
Q061|U03 1 .8366 .0131 .9985 .0009
Q061|U04 1 .3907 .1139 .9834 .0141
Q061|U05 1 .9205 .0167 .9971 .0017
Q029|U01 0 .6965 .0127 .996 .0028
Q029|U02 0 .2529 .091 .9524 .0038
Q029|U03 0 .036 .0011 .9944 .0033
Q029|U04 0 .7441 .0024 .9878 .0039
Q075|U01 0 .7723 .1258 .0513 .0405
Q075|U02 p .9963 .0024 .9907 .0072
Q075|U03 0 .7849 .0115 .9729 .015
Q075|U04 p .0991 .045 .9835 .0094
Q075|U05 0 .5118 .3964 .3978 .0526
Q075|U06 p .779 .0538 .9995 .0003
Q056|U01 0 .0277 .259 .3777 .1427
Q056|U02 1 .9896 .0085 .9854 .0089
Q056|U03 0 .025 .3326 .6637 .237
Q056|U04 1 .993 .0054 .988 .0076
Q007|U01 1 .8184 .0482 .9979 .0014
Q007|U02 1 .9919 .0067 .9965 .0024
Q007|U03 0 .54 .0898 .5351 .0487
Q007|U04 0 .2509 .1017 .5656 .057
Q006|U01 1 .9338 .0017 .9984 .0009
Q006|U02 p .9877 .0004 .9992 .0004
Q006|U03 p .0969 .042 .01 .0016
Q006|U04 1 .9332 .0031 .9881 .0067
Q006|U05 p .9245 .0025 .9991 .0005
Q006|U06 p .2285 .0177 .7877 .0081
Q006|U07 p .775 .0734 .9945 .0033
Q006|U08 0 .9911 .0008 .9964 .0027
Q048|U01 p .8901 .0032 .9862 .0025
Q048|U02 0 .9771 .0042 .9875 .0039
Q048|U03 p .8596 .0016 .9919 .0024
Q048|U04 0 .8679 .0111 .9532 .0061
Q048|U05 p .9859 .0014 .3686 .3852
Q048|U06 0 .0967 .0034 .3697 .5564
Q011|U01 1 .9952 .0031 .9986 .0008
Q011|U02 1 .9984 .0006 .9993 .0005
Q011|U03 1 .1579 .0513 .1809 .0089
Q011|U04 1 .9478 .0239 .9969 .0026
Q011|U05 1 .9796 .0062 .9977 .0013
Q011|U06 1 .0373 .0371 .1201 .0106
"""
rows = []
for line in R.strip().splitlines():
    k, L, ve, vc, je, jc = line.split()
    rows.append((k, L, float(ve), float(vc), float(je), float(jc)))
assert len(rows) == 57

print("labels", Counter(r[1] for r in rows))


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def auc(pos, neg):
    s = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return s / (len(pos) * len(neg))


sets = {
    "ketat (p=0, a dibuang)": lambda L: {"1": 1, "0": 0, "p": 0}.get(L),
    "longgar (p=1, a dibuang)": lambda L: {"1": 1, "0": 0, "p": 1}.get(L),
    "inti (p,a dibuang)": lambda L: {"1": 1, "0": 0}.get(L),
}
for name, f in sets.items():
    sub = [(r, f(r[1])) for r in rows if f(r[1]) is not None]
    y = [t for _, t in sub]
    print(f"\n== {name}: n={len(y)} positif={sum(y)} negatif={len(y)-sum(y)}")
    for role, ei, ci in (("verifier", 2, 3), ("judge", 4, 5)):
        e = [r[ei] for r, _ in sub]
        a = auc([x for x, t in zip(e, y) if t], [x for x, t in zip(e, y) if not t])
        print(f" {role}: AUC={a:.3f}")
        for tau in (0.3, 0.5, 0.7):
            pred = [1 if (r[ei] >= tau and r[ei] >= r[ci]) else 0 for r, _ in sub]
            tp = sum(p and t for p, t in zip(pred, y))
            fp = sum(p and not t for p, t in zip(pred, y))
            fn = sum((not p) and t for p, t in zip(pred, y))
            tn = sum((not p) and (not t) for p, t in zip(pred, y))
            acc = (tp + tn) / len(y)
            k = kappa(pred, y)
            print(
                f"   tau={tau}: acc={acc:.2f} kappa={k:.2f} | TP={tp} FP(lolos padahal salah)={fp} FN(dibuang padahal benar)={fn} TN={tn}"
            )
# kasus campur entitas (Q029,Q075,Q048 Biologi, Q006)
print(
    "\nUnit label 0 yang LOLOS verifier tau0.5:",
    [(r[0], r[2]) for r in rows if r[1] == "0" and r[2] >= 0.5 and r[2] >= r[3]],
)
print(
    "Unit label 0 yang LOLOS judge tau0.5:",
    [r[0] for r in rows if r[1] == "0" and r[4] >= 0.5 and r[4] >= r[5]],
)
print(
    "Unit label 1 yang DIBUANG verifier tau0.5:",
    [(r[0], r[2]) for r in rows if r[1] == "1" and not (r[2] >= 0.5 and r[2] >= r[3])],
)
print(
    "Unit label 1 yang DIBUANG judge tau0.5:",
    [r[0] for r in rows if r[1] == "1" and not (r[4] >= 0.5 and r[4] >= r[5])],
)
