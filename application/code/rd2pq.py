"""Chuyen RD .dbc -> parquet (chi cot can dung, IDENT=1). Bo qua tep da chuyen."""
import sys, os, glob, tempfile
from multiprocessing import Pool
import pandas as pd, pyreaddbc
from dbfread import DBF
BASE = os.environ.get('K3M_DATA', os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
COLS = ['ANO_CMPT','MES_CMPT','ESPEC','N_AIH','IDENT','SEXO','COD_IDADE','IDADE','DIAG_PRINC','DIAG_SECUN',
        'DIAGSEC1','DIAGSEC2','DIAGSEC3','DIAGSEC4','DIAGSEC5','DIAGSEC6','DIAGSEC7','DIAGSEC8','DIAGSEC9',
        'PROC_REA','CAR_INT','UTI_MES_TO','MARCA_UTI','DT_INTER','DT_SAIDA','DIAS_PERM','MORTE','COBRANCA',
        'CNES','VAL_TOT','NAT_JUR']
def conv(f):
    out = os.path.join(BASE, 'pq', os.path.basename(f).replace('.dbc', '.parquet'))
    if os.path.exists(out): return
    with tempfile.TemporaryDirectory() as td:
        dbf = os.path.join(td, 'x.dbf'); pyreaddbc.dbc2dbf(f, dbf)
        t = DBF(dbf, encoding='latin1', load=False)
        keep = [c for c in COLS if c in t.field_names]
        rows = ({c: r[c] for c in keep} for r in t)
        df = pd.DataFrame(rows, columns=keep)
    for c in keep:
        if df[c].dtype == object: df[c] = df[c].astype(str).str.strip()
    df = df[df['IDENT'].astype(str) == '1']
    df.to_parquet(out + '.tmp', index=False); os.replace(out + '.tmp', out)
if __name__ == '__main__':
    files = sorted(glob.glob(os.path.join(BASE, 'raw', 'RD*.dbc')))
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 8) as p:
        for i, _ in enumerate(p.imap_unordered(conv, files)): pass
    print('converted', len(glob.glob(os.path.join(BASE, 'pq', '*.parquet'))))
