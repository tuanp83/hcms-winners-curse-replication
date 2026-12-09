"""Dung du lieu luot nhap vien cho K3M Muc 7 theo KE_HOACH_PHAN_TICH.md.
Dau ra: work/adm_{p}.parquet (p = A: 2018-2019, B: 2022-2023), work/out_t1_{p}.parquet,
work/build_log_{p}.json.
Dung: python build.py A|B
"""
import sys, os, glob, json, tempfile
import numpy as np, pandas as pd, pyreaddbc
from dbfread import DBF

BASE = os.environ.get('K3M_DATA', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = sys.argv[1]
YEARS = {'A': (2018, 2019), 'B': (2022, 2023)}[P]
YYS = {'A': ['18', '19', '2001', '2002', '2003'], 'B': ['22', '23', '2401', '2402', '2403']}[P]
STREF = {'A': '1912', 'B': '2312'}[P]
os.makedirs(os.path.join(BASE, 'work'), exist_ok=True)
log = {}


def read_dbc(f, cols=None):
    with tempfile.TemporaryDirectory() as td:
        d = os.path.join(td, 'x.dbf'); pyreaddbc.dbc2dbf(f, d)
        t = DBF(d, encoding='latin1', load=False)
        keep = cols or t.field_names
        df = pd.DataFrame(({c: r[c] for c in keep} for r in t), columns=keep)
    return df


# ---------- CNES ST: benh vien da khoa cong / phi loi nhuan ----------
st = []
for f in sorted(glob.glob(os.path.join(BASE, 'cnes', f'ST??{STREF}.dbc'))):
    st.append(read_dbc(f, ['CNES', 'TP_UNID', 'NAT_JUR', 'CODUFMUN']))
st = pd.concat(st).drop_duplicates('CNES')
st['CNES'] = st['CNES'].astype(str).str.zfill(7)
log['n_st_states'] = len(glob.glob(os.path.join(BASE, 'cnes', f'ST??{STREF}.dbc')))
elig_h = set(st.loc[(st['TP_UNID'].astype(str) == '05') & st['NAT_JUR'].astype(str).str[0].isin(['1', '3']), 'CNES'])
log['n_st_general_public_nonprofit'] = len(elig_h)

# ---------- RD ----------
files = sorted(f for f in glob.glob(os.path.join(BASE, 'pq', 'RD*.parquet'))
               if any(os.path.basename(f)[4:8].startswith(y) for y in YYS))
log['n_files'] = len(files)
cols = ['ANO_CMPT', 'MES_CMPT', 'ESPEC', 'N_AIH', 'SEXO', 'COD_IDADE', 'IDADE', 'DIAG_PRINC', 'DIAG_SECUN',
        'DIAGSEC1', 'DIAGSEC2', 'DIAGSEC3', 'DIAGSEC4', 'DIAGSEC5', 'DIAGSEC6', 'DIAGSEC7', 'DIAGSEC8', 'DIAGSEC9',
        'PROC_REA', 'CAR_INT', 'UTI_MES_TO', 'MARCA_UTI', 'DT_SAIDA', 'DIAS_PERM', 'MORTE', 'COBRANCA', 'CNES', 'VAL_TOT']
parts = []
t1sum = []
keep_espec = {'01', '03', '07'}
nraw = 0
for f in files:
    d = pd.read_parquet(f)
    for c in cols:
        if c not in d: d[c] = ''
    d = d[cols]
    d['yr'] = pd.to_numeric(d['DT_SAIDA'].astype(str).str[:4], errors='coerce')
    d = d[d['yr'].isin(YEARS)]
    nraw += len(d)
    d['CNES'] = d['CNES'].astype(str).str.zfill(7)
    v = pd.to_numeric(d['VAL_TOT'], errors='coerce')
    t1sum.append(pd.DataFrame({'yr': d['yr'].values, 'CNES': d['CNES'].values, 'proc': d['PROC_REA'].astype(str).values, 'val': v.values}))
    d = d[d['ESPEC'].astype(str).str.zfill(2).isin(keep_espec) & ~d['DIAG_PRINC'].astype(str).str.startswith('O') & d['CNES'].isin(elig_h)]
    d['cmpt'] = d['ANO_CMPT'].astype(str) + d['MES_CMPT'].astype(str).str.zfill(2)
    nsec = (~d['DIAG_SECUN'].astype(str).isin(['', '0000', '0', 'nan'])).astype(np.int8)
    for k in range(1, 10):
        nsec += (~d[f'DIAGSEC{k}'].astype(str).isin(['', '0000', '0', 'nan', 'None'])).astype(np.int8)
    d['nsec'] = nsec
    d = d.drop(columns=['DIAG_SECUN'] + [f'DIAGSEC{k}' for k in range(1, 10)] + ['ANO_CMPT', 'MES_CMPT', 'DT_SAIDA', 'VAL_TOT', 'ESPEC'])
    for c in d.columns:
        if d[c].dtype == object: d[c] = d[c].astype('category')
    parts.append(d)
rd = pd.concat(parts, ignore_index=True); del parts
for c in rd.columns:
    if rd[c].dtype == object: rd[c] = rd[c].astype('category')
log['rows_raw_ident1_years'] = nraw
log['rows_eligible_before_dedup'] = len(rd)
rd = rd.sort_values('cmpt').drop_duplicates('N_AIH', keep='last')
log['rows_dedup'] = len(rd)

# tuoi (nam)
cod = pd.to_numeric(rd['COD_IDADE'], errors='coerce'); ida = pd.to_numeric(rd['IDADE'], errors='coerce')
age = np.select([cod == 4, cod == 5, cod == 3, cod == 2, cod <= 1], [ida, ida + 100, ida / 12, ida / 365.25, 0.0], np.nan)
rd['age'] = age.astype(np.float32)
rd['sex'] = rd['SEXO'].astype(str).map({'1': 1, '3': 0, '2': 0}).fillna(-1).astype(np.int8)
rd['D'] = pd.to_numeric(rd['MORTE'], errors='coerce').fillna(0).astype(np.int8)
rd['los'] = pd.to_numeric(rd['DIAS_PERM'], errors='coerce').astype(np.float32)
rd['cob'] = rd['COBRANCA'].astype(str)
rd['icu'] = ((pd.to_numeric(rd['UTI_MES_TO'], errors='coerce').fillna(0) > 0) |
             (~rd['MARCA_UTI'].astype(str).isin(['00', '0', '', 'nan']))).astype(np.int8)
rd['dx'] = rd['DIAG_PRINC'].astype(str).str[:3]
rd['proc'] = rd['PROC_REA'].astype(str)
rd['car'] = rd['CAR_INT'].astype(str)
log['morte_vs_cob4x'] = pd.crosstab(rd['D'], rd['cob'].str[0] == '4').to_dict()

# trong so SIGTAP (moi luot, nam sau cua giai doan) cho dau ra T1
y2 = YEARS[1]
tt = pd.concat(t1sum, ignore_index=True); del t1sum
tt = tt[tt['yr'] == y2]
w = tt.groupby('proc')['val'].mean() / tt['val'].mean()
t1 = tt.assign(wt=tt['proc'].map(w)).groupby('CNES').agg(y_sigtap=('wt', 'sum'), n_all=('wt', 'size')); del tt

# ---------- mau luot nhap vien ----------
m = np.ones(len(rd), dtype=bool)
log['rows_after_espec_dx_hosp'] = int(m.sum())
a = rd.loc[m, ['CNES', 'yr', 'age', 'sex', 'car', 'dx', 'proc', 'nsec', 'icu', 'D', 'los', 'cob']].copy()
cnt = a.groupby(['CNES', 'yr']).size().unstack(fill_value=0)
ok = cnt[(cnt[YEARS[0]] >= 100) & (cnt[YEARS[1]] >= 100)].index
a = a[a['CNES'].isin(ok)]
log['n_hosp'] = int(len(ok)); log['n_adm'] = int(len(a)); log['n_adm_by_year'] = a['yr'].value_counts().to_dict()
log['crude_mort'] = float(a['D'].mean())
for c in ['car', 'dx', 'proc', 'cob', 'CNES']:
    a[c] = a[c].astype('category')
a.to_parquet(os.path.join(BASE, 'work', f'adm_{P}.parquet'), index=False)
t1.loc[t1.index.isin(ok)].to_parquet(os.path.join(BASE, 'work', f'out_t1_{P}.parquet'))
json.dump(log, open(os.path.join(BASE, 'work', f'build_log_{P}.json'), 'w'), indent=1, default=str)
print(json.dumps(log, indent=1, default=str))
