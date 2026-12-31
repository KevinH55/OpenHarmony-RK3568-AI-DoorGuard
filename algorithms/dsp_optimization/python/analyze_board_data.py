import os
import numpy as np
import csv

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
dst = os.path.join(BASE_DIR, 'data')

pos, neg = [], []
with open(dst + '/lfw_scores_int8.csv') as f:
    for r in csv.DictReader(f):
        (pos if int(r['label']) == 1 else neg).append(float(r['sim']))
pos, neg = np.array(pos), np.array(neg)

neg_sorted = np.sort(neg)[::-1]
print('=== EXP1: REAL RK3568 LFW 1000 PAIRS ===')
print('Top 10 imposter scores:', np.round(neg_sorted[:10], 4))
for k_fa in [0, 1, 2, 5, 10]:
    eta = neg_sorted[0] + 1e-4 if k_fa == 0 else (neg_sorted[k_fa-1] + neg_sorted[k_fa]) / 2
    far = (neg >= eta).mean() * 100
    pd = (pos >= eta).mean() * 100
    print(f'  k_fa={k_fa:2d} (FAR={far:.2f}%): eta={eta:.4f}, PD={pd:.2f}%, FRR={100-pd:.2f}%, Acc={0.5*(pd+100-far):.2f}%')

# Also check exact optimal Bayes/MinError threshold on REAL 1000 pairs
etas = np.linspace(0.20, 0.60, 401)
best_acc, best_eta = 0, 0
for e in etas:
    acc = 0.5 * ((pos >= e).mean() + (neg < e).mean())
    if acc > best_acc:
        best_acc, best_eta = acc, e
print(f'  Best Acc on 1000 LFW pairs: eta={best_eta:.3f}, FAR={(neg>=best_eta).mean()*100:.2f}%, PD={(pos>=best_eta).mean()*100:.2f}%, Acc={best_acc*100:.2f}%')

# Bootstrap Multi-Capture Fusion from REAL RK3568 NPU LFW Scores (20,000 trials)
rng = np.random.default_rng(42)
print('\n=== MULTI-CAPTURE FUSION ON REAL RK3568 LFW SCORES ===')
for N in [1, 2, 3, 5]:
    sp = pos[rng.integers(0, len(pos), size=(20000, N))].mean(axis=1)
    sn = neg[rng.integers(0, len(neg), size=(20000, N))].mean(axis=1)
    eta_02 = np.quantile(sn, 0.998)
    eta_01 = np.quantile(sn, 0.999)
    print(f'  N={N}: H0={sn.mean():.3f}+-{sn.std():.3f}, H1={sp.mean():.3f}+-{sp.std():.3f} | '
          f'@FAR=0.2% (eta={eta_02:.3f}) PD={(sp>=eta_02).mean()*100:.2f}%, FRR={(sp<eta_02).mean()*100:.2f}% | '
          f'@FAR=0.1% (eta={eta_01:.3f}) PD={(sp>=eta_01).mean()*100:.2f}%, FRR={(sp<eta_01).mean()*100:.2f}%')

print('\n=== EXP2: KALMAN TRACK AROUND BLUR FRAMES ===')
rows = list(csv.DictReader(open(dst + '/kalman_board_track.csv')))
for idx in [0, 1, 2, 10, 21, 22, 23, 24, 42, 43, 44, 59]:
    r = rows[idx]
    re = np.hypot(float(r['raw_cx']) - float(r['true_cx']), float(r['raw_cy']) - float(r['true_cy']))
    ke = np.hypot(float(r['kf_cx']) - float(r['true_cx']), float(r['kf_cy']) - float(r['true_cy']))
    print(f"  f={int(r['frame']):2d}: true=({float(r['true_cx']):5.1f},{float(r['true_cy']):5.1f},{float(r['true_w']):4.1f}) "
          f"raw=({float(r['raw_cx']):5.1f},{float(r['raw_cy']):5.1f},{float(r['raw_w']):4.1f}) "
          f"kf=({float(r['kf_cx']):5.1f},{float(r['kf_cy']):5.1f},{float(r['kf_w']):4.1f}) | "
          f"err raw={re:4.1f} kf={ke:4.1f} | sim raw={float(r['sim_raw']):.3f} kf={float(r['sim_kf']):.3f}")
