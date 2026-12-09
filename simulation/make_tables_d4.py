"""Build LaTeX tables for designs D4 (NPMLE) and D5 (overdispersion, case-mix)."""
import json, sys


def f(x, d=1):
    s = f"{x:.{d}f}".replace('.', ',')
    return s.replace('-', '$-$')


out = sys.argv[1] if len(sys.argv) > 1 else '.'

# ---------------- D4: NPMLE ----------------
d = json.load(open('d4_npmle.json'))
rows = []
for dist, lab in (('unif', 'Đều'), ('exp', 'Mũ')):
    for med in (25, 100, 400):
        k = f'{dist}_{med}'
        if k not in d:
            continue
        for m in ('3', '10'):
            v = d[k][m]
            cells = []
            for est in ('naive', 'aug3', 'aug4', 'npmle'):
                cells += [f(100 * v[est]['bias'], 2), f(100 * v[est]['rmse'], 2)]
            rows.append(f"{lab} & {med} & {m} & " + ' & '.join(cells) +
                        f" & {f(v['aug3']['cov'], 2)} & {f(v['aug4']['cov'], 2)} \\\\")
    rows.append('\\midrule')
rows = rows[:-1]
R = 150
tex = r"""\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{2.6pt}
\caption{Thiết kế D4: so sánh SIMEX với NPMLE (hợp lý Poisson) cộng thay thế. Thiết kế D1, $n=2.000$, """ + str(R) + r""" lần lặp. Độ lệch và căn sai số bình phương trung bình (RMSE) nhân 100. NPMLE không có sai số chuẩn được thiết lập nên không báo cáo độ phủ.}\label{tab:npmle}
\begin{tabular}{lcc*{8}{c}cc}
\toprule
& & & \multicolumn{2}{c}{Không HC} & \multicolumn{2}{c}{SIMEX ba hàm} & \multicolumn{2}{c}{SIMEX bốn hàm} & \multicolumn{2}{c}{NPMLE} & \multicolumn{2}{c}{Độ phủ SIMEX}\\
\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}\cmidrule(lr){10-11}\cmidrule(lr){12-13}
$U$ & $\bar\mu$ & $m$ & lệch & RMSE & lệch & RMSE & lệch & RMSE & lệch & RMSE & ba hàm & bốn hàm\\
\midrule
""" + '\n'.join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open(f'{out}/tab_npmle.tex', 'w').write(tex)

# ---------------- D5: overdispersion + case-mix ----------------
od = json.load(open('d4_od.json'))
cm = json.load(open('d4_cm.json'))
ra = []
for phi in ('0.0', '0.0025', '0.01'):
    k = f'phi_{phi}'
    if k not in od:
        continue
    for m in ('3', '5'):
        v = od[k][m]
        ra.append(f"{f(float(phi), 4) if m == '3' else ''} & {f(od[k]['phihat_mean'], 4) if m == '3' else ''} & {m} & "
                  f"{f(100 * v['naive']['bias'], 2)} & {f(100 * v['simex_ign']['bias'], 2)} & {f(v['simex_ign']['cov'], 2)} & "
                  f"{f(100 * v['simex_od']['bias'], 2)} & {f(v['simex_od']['cov'], 2)} & "
                  f"{f(100 * v['simex_pool']['bias'], 2)} & {f(v['simex_pool']['cov'], 2)} & "
                  f"{f(100 * v['npmle_ign']['bias'], 2)} / {f(100 * v['npmle_od']['bias'], 2)} \\\\")
rb = []
for dl in ('0.0', '0.02', '0.05'):
    k = f'delta_{dl}'
    if k not in cm:
        continue
    for m in ('3', '5'):
        v = cm[k][m]
        rb.append(f"{f(float(dl), 2) if m == '3' else ''} & {m} & {f(100 * v['shift']['bias'], 2)} & "
                  f"{f(100 * v['naive']['bias'], 2)} & {f(100 * v['aug3']['bias'], 2)} & {f(v['aug3']['cov'], 2)} & "
                  f"{f(v['cov_robust3'], 2)} & {f(100 * v['npmle']['bias'], 2)} \\\\")
tex2 = r"""\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{2.8pt}
\caption{Thiết kế D5: quá phân tán và case-mix không quan sát được. $n=2.000$, $U$ đều, trung vị 100 ca tử vong kỳ vọng. Độ lệch nhân 100. A: cú sốc log-chuẩn cấp bệnh viện--năm với phương sai $\phi$, hai năm dữ liệu, 100 lần lặp; SIMEX dùng cơ sở bốn hàm. B: log-SMR của 20\% bệnh viện tốt nhất lệch xuống $\delta$ do case-mix không quan sát được, 150 lần lặp; ``dịch chuyển'' là thay đổi của chuẩn order-m do lệch này gây ra; khoảng bền vững theo~\eqref{eq:sens}.}\label{tab:odcm}
\begin{tabular}{ccccccccccc}
\multicolumn{11}{l}{\textbf{A. Quá phân tán}}\\
\toprule
& & & Không HC & \multicolumn{2}{c}{SIMEX bỏ qua $\phi$} & \multicolumn{2}{c}{SIMEX với $\hat\phi$} & \multicolumn{2}{c}{SIMEX gộp hai năm} & NPMLE\\
\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(lr){9-10}
$\phi$ & $\bar{\hat\phi}$ & $m$ & lệch & lệch & phủ & lệch & phủ & lệch & phủ & lệch (bỏ qua / với $\hat\phi$)\\
\midrule
""" + '\n'.join(ra) + r"""
\bottomrule
\end{tabular}

\medskip
\begin{tabular}{cccccccc}
\multicolumn{8}{l}{\textbf{B. Case-mix không quan sát được}}\\
\toprule
$\delta$ & $m$ & Dịch chuyển & Không HC & SIMEX ba hàm & Phủ & Phủ bền vững & NPMLE\\
& & của chuẩn & lệch & lệch & & & lệch\\
\midrule
""" + '\n'.join(rb) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open(f'{out}/tab_odcm.tex', 'w').write(tex2)
print(tex)
print(tex2)
