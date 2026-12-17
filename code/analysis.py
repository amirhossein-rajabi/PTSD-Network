# Analysis code for the war-related PTSD gene network (cells in the order they were run).
# Exploratory history, not a cleaned pipeline: later cells reuse variables from earlier ones and some correct earlier results.
# Expected layout under WORKDIR: .cache/ (downloads, intermediate pickles), results/ (outputs), papers/ (full texts), gephi_exports/ (Module.png, Type.png).
# The GTEx, Human Protein Atlas and Open Targets queries were made through their public APIs and saved to .cache/omics_R.pkl; the cells that read it are kept.
import os
WORKDIR = os.environ.get('WORKDIR', os.getcwd())


# ---- step 0 ----
import importlib, subprocess, urllib.request, time
for m in ['numpy','pandas','scipy','networkx','openpyxl','requests','matplotlib','igraph','leidenalg','community','gprofiler','statsmodels']:
    try:
        importlib.import_module(m); print(m,'ok')
    except Exception as e: print(m,'MISSING')
import requests
tests = {
 'hgnc_complete':'https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt',
 'hgnc_rest':'https://rest.genenames.org/fetch/symbol/BDNF',
 'string_ver':'https://string-db.org/api/json/version',
 'string_dl':'https://stringdb-downloads.org/download/protein.links.full.v12.0/9606.protein.links.full.v12.0.txt.gz',
 'gprof':'https://biit.cs.ut.ee/gprofiler/api/util/data_versions',
 'mygene':'https://mygene.info/v3/query?q=symbol:BDNF&species=human',
}
for k,u in tests.items():
    try:
        r = requests.head(u, timeout=20, allow_redirects=True, headers={'Accept':'application/json'})
        print(k, r.status_code, r.headers.get('Content-Length'))
    except Exception as e:
        print(k,'ERR',str(e)[:120])


# ---- step 1 ----
import os, requests, json, time
wd = WORKDIR; cache = os.path.join(wd,'.cache'); os.makedirs(cache, exist_ok=True)
print(wd)
print(requests.get('https://string-db.org/api/json/version',timeout=30).json())
def dl(u, fn):
    p=os.path.join(cache,fn)
    if os.path.exists(p) and os.path.getsize(p)>1e6: return p
    with requests.get(u, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(p,'wb') as f:
            for ch in r.iter_content(1<<20): f.write(ch)
    return p
t=time.time()
p1=dl('https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt','hgnc_complete_set.txt')
p2=dl('https://stringdb-downloads.org/download/protein.links.full.v12.0/9606.protein.links.full.v12.0.txt.gz','9606.protein.links.full.v12.0.txt.gz')
p3=dl('https://stringdb-downloads.org/download/protein.info.v12.0/9606.protein.info.v12.0.txt.gz','9606.protein.info.v12.0.txt.gz')
print([ (p,os.path.getsize(p)) for p in (p1,p2,p3)], time.time()-t)


# ---- step 2 ----
import requests
for v in ['v12.5','v12.1','v12.2']:
    for u in [f'https://stringdb-downloads.org/download/protein.links.full.{v}/9606.protein.links.full.{v}.txt.gz',
              f'https://stringdb-downloads.org/download/protein.info.{v}/9606.protein.info.{v}.txt.gz']:
        try:
            r=requests.head(u,timeout=20,allow_redirects=True); print(u.split('/')[-1], r.status_code, r.headers.get('Content-Length'))
        except Exception as e: print(u,'ERR',str(e)[:80])


# ---- step 3 ----
import os, requests, gzip, pandas as pd, numpy as np
wd=WORKDIR; cache=os.path.join(wd,'.cache')
def dl(u, fn):
    p=os.path.join(cache,fn)
    if os.path.exists(p) and os.path.getsize(p)>1e6: return p
    with requests.get(u, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(p,'wb') as f:
            for ch in r.iter_content(1<<20): f.write(ch)
    return p
pl=dl('https://stringdb-downloads.org/download/protein.links.full.v12.5/9606.protein.links.full.v12.5.txt.gz','9606.links.full.v12.5.txt.gz')
pi=dl('https://stringdb-downloads.org/download/protein.info.v12.5/9606.protein.info.v12.5.txt.gz','9606.info.v12.5.txt.gz')
links=pd.read_csv(pl,sep=' ')
print(links.shape); print(links.columns.tolist()); print(links.head(3).to_string())
info=pd.read_csv(pi,sep='\t'); print(info.shape, info.columns.tolist()); print(info.head(2).to_string())
# validate recomputation of the combined score from channel scores
P=0.041
ch=['neighborhood','fusion','cooccurence','coexpression','experiments','database','textmining']
def comb(df, cols):
    tot=np.ones(len(df))
    for c in cols:
        s=df[c].values/1000.0
        s=np.clip((s-P)/(1-P),0,None)
        tot*= (1-s)
    S=1-tot
    return (S+P*(1-S))*1000
# NB: neighborhood/coexpression/textmining/database/experiments: full file has *_transferred too; the channel scores in full file already include transfers
sub=links.sample(200000,random_state=1)
rec=comb(sub,ch)
print('max abs diff all-channel recompute:', np.abs(rec-sub['combined_score']).max(), 'mean', np.abs(rec-sub['combined_score']).mean())


# ---- step 4 ----
import numpy as np, pandas as pd, os
wd=WORKDIR; cache=os.path.join(wd,'.cache')
links=pd.read_csv(os.path.join(cache,'9606.links.full.v12.5.txt.gz'),sep=' ')
P=0.041
def noisy_or(arrs):
    tot=np.ones(len(arrs[0]))
    for a in arrs:
        s=np.clip((a/1000.0-P)/(1-P),0,None); tot*=(1-s)
    return 1-tot   # prior-removed combined prob
def add_prior(S): return S+P*(1-S)
def channels(df):
    out={}
    for name,cols in {'nei':['neighborhood','neighborhood_transferred'],'fus':['fusion'],'coo':['cooccurence'],
                      'cox':['coexpression','coexpression_transferred'],'exp':['experiments','experiments_transferred'],
                      'db':['database','database_transferred'],'txt':['textmining','textmining_transferred']}.items():
        S=noisy_or([df[c].values.astype(float) for c in cols])   # prior-removed channel prob
        out[name]=S
    return out
sub=links.sample(300000,random_state=2).reset_index(drop=True)
ch=channels(sub)
def total(names):
    tot=np.ones(len(sub))
    for n in names: tot*=(1-ch[n])
    return add_prior(1-tot)*1000
allc=total(list(ch)); d=np.abs(allc-sub['combined_score'].values)
print('all channels: max',d.max(),'mean',d.mean(),' frac within 1:',(d<=1).mean())
notxt=total([n for n in ch if n!='txt']); 
print('share of edges with combined>=400:',(sub.combined_score>=400).mean(),' without txt >=400:',(notxt>=400).mean())


# ---- step 5 ----
import pandas as pd, numpy as np, os, re
wd=WORKDIR; cache=os.path.join(wd,'.cache')
# ---- curated records from Table 1 (PMC12036506; Genes column + Key Findings) ----
# (study, table_ref, layer, direction, [symbols], note)
E,T='Epigenomic (methylation)','Transcriptomic (expression)'
R=[]
def add(study,ref,layer,direction,syms,note=''):
    for s in syms: R.append(dict(Study=study,TableRef=ref,Layer=layer,Direction=direction,RawSymbol=s,Note=note))
add('Crombach 2024',22,E,'Hypermethylated',['PLA2G4A','PLA2G4B','JMJD7','PLA2G1B']); add('Crombach 2024',22,E,'Hypomethylated',['ALOX15'])
add('Wani 2024',41,E,'Hypomethylated',['DYNC1H1','RAMP3','AP2B1','DAZAP2']); add('Wani 2024',41,E,'Hypermethylated',['CREBZF'])
n='Table labels Up/Down but Key Findings state methylation (saliva EWAS); layer set to methylation'
add('Montalvo-Ortiz 2022',30,E,'Hypomethylated',['DYNC1H1','RAMP3','AP2B1','DAZAP2','GTF2IRD1','SENP7'],n)
add('Montalvo-Ortiz 2022',30,E,'Hypomethylated',['CD55'],n+'; Discussion describes CD55 as hypermethylated (direction conflict)')
add('Montalvo-Ortiz 2022',30,E,'Hypermethylated',['CREBZF'],n)
add('Montalvo-Ortiz 2022',30,T,'Downregulated',['SENP7'],'postmortem orbitofrontal cortex')
n='Table label Upregulated but Key Findings state decreased methylation; layer set to methylation'
add('Young 2021',42,E,'Hypomethylated',['AIM2'],n); add('Miller 2018',29,E,'Hypomethylated',['AIM2'],n)
n='DNAm-based surrogate marker (GrimAge component), not a gene-specific CpG'
add('Yang 2021',6,E,'Hypermethylated',['CST3','SERPINE1','TIMP1'],n+' [Table: PAI-1 = SERPINE1]')
add('van der Wal 2020',35,E,'Methylation altered (direction not stated)',['P2RX6','IMPA1','EP300'],'Table labels: P2RX6, EP300 Up; IMPA1 Down; DMRs/pseudogene/miRNA excluded')
add('Wolf 2020',43,E,'Hypermethylated',['KL'])
add('Kang 2019',27,E,'Hypermethylated',['FKBP5'])
add('Voisey 2019',37,E,'Hypermethylated',['BDNF'])
add('Rusch 2019',31,T,'Upregulated',['C5orf24','RBAK','CREBZF','CD69','PMAIP1','AGL','ZNF644','ANKRD13C','ESCO1','ZCCHC10'])
add('Mehta 2018',44,T,'Downregulated',['MS4A15','MLPH','GUCA2A','ARMC6','TMEM217','C22orf30','USP24','CHRAC1'])
add('Mehta 2018',44,T,'Upregulated',['PCDHB9'])
add('Mehta 2018',44,E,'Hypermethylated',['C8orf37','EEF1A1','FAM40B','RPL14','RUNDC2C','SPTLC1','TMEM217','USP49','VPS41'])
add('Boscarino 2018',20,T,'Upregulated',['LRP8','GOLM1']); add('Boscarino 2018',20,T,'Downregulated',['CYP2C8'])
n='Table labels Up/Down; study is a genome-wide methylation study (Key Findings: 84.5% CpG islands hypermethylated); Up→hypomethylated, Down→hypermethylated inferred (explicit in Results text for DMRTA2, ELK1, AKT1, BDNF, CNR1, CREB1)'
add('Hammamieh 2017',25,E,'Hypomethylated',['DMRTA2','ELK1','GATA3','NFATC4','PTTG1IP'],n)
add('Hammamieh 2017',25,E,'Hypermethylated',['AKT1','BDNF','CNR1','CREB1','EFS','ETS2','HES4','LHX1','MET','NR2E1','PAX5','PDGFB','PSD','TRERF1'],n)
add('Bam 2017',17,T,'Upregulated',['JAK2','STAT1','IL23A','TGFB1','TGFB2','TGFB3','TBX21'],'Table: T-BET = TBX21')
add('Bam 2017',17,T,'Downregulated',['AGO2','DCR1'],'DCR1 resolved via HGNC alias')
add('Bam 2016',45,T,'Upregulated',['GZMB','CXCL3','STAT4']); add('Bam 2016',45,T,'Downregulated',['MTRNR2L1','MMP25','CXCL8','G0S2']); add('Bam 2016',45,E,'Hypermethylated',['CSRNP1'])
add('Boks 2016',19,E,'Hypomethylated',['SKA2'],'Table label Downregulated; Key Findings: decreased SKA2 methylation post-deployment')
add('Sadeh 2015',33,E,'Hypermethylated',['SKA2'],'Table label Downregulated; Key Findings: increased SKA2 methylation')
add('Logue 2015',46,T,'Upregulated',['TBC1D15']); add('Logue 2015',46,T,'Downregulated',['DSCAM','ATP6AP1L','NR3C1','BDNF','TXNRD1'])
add('Guardado 2015',24,T,'Upregulated',['CCL4','IL1B','TNF','IL6','DNMT3B','HDAC6'],'Non-specific entries (TLRs, NF-kB, MAPK) excluded')
add('Guardado 2015',24,T,'Downregulated',['GFI1','IGF1R','PER1','MGAT4A','TARP','CDC14A','ZNF831','IL13','ITCH','HSPD1','SYNE2'],'Ambiguous entry GH excluded')
add('Guardado 2015',24,E,'Hypomethylated',['DNMT3B'])
add('Yehuda 2015',40,E,'Hypomethylated',['NR3C1'],'Table: NR3C1-1F, label Upregulated; Key Findings: lower promoter methylation')
add('Daniel 2015',34,T,'Downregulated',['GSTM1','GSTM2','C1orf50','F2R','TBC1D4','RPL10A','AHNAK','PINK1','MAGEA1','OLFML2A','NBPF3','EIF4B','RP9','PSPH'])
n='Methylation study (Key Findings); Table lists Up/Down; direction stated only for IL18 (increased methylation)'
add('Rusiecki 2013',32,E,'Hypermethylated',['IL18'],n); add('Rusiecki 2013',32,E,'Methylation altered (direction not stated)',['IGF2','IL16','IL8'],n+'; Table: IL8 = CXCL8')
add('Hollifield 2013',26,T,'Upregulated',['TNFRSF10B','IL10RB','IL16','IL4R'])
add('Matic 2013',47,T,'Downregulated',['FKBP5','STAT5B'])
add('Glatt 2013',23,T,'Downregulated',['SUV420H1','TMEM191A','RPL39','AGPHD1','RPL10A','CA13','PARD6B'])
add('van Zuiden 2011',36,T,'Downregulated',['FKBP5']); add('van Zuiden 2011',36,T,'Upregulated',['GILZ','SGK1','GR'],'Table: GILZ = TSC22D3, GR = NR3C1')
raw=pd.DataFrame(R)
# excluded entries for the record
excluded=pd.DataFrame([
 ('Montalvo-Ortiz 2022 / van der Wal 2020','DMR1, DMR2, DMR6, DMR7, miRNA 1281, TUBA3FP','differentially methylated regions, miRNA and pseudogene: not protein-coding genes'),
 ('Mehta 2018','LOC100131989, LOC100128998, LOC642344, LOC402509, LOC643402','uncharacterised LOC loci: not protein-coding'),
 ('Boscarino 2018','LINC00943, LOC100132215','non-coding loci'),
 ('Rusiecki 2013 / Bam / Rusch','H19 (lncRNA); miRNAs (unspecified)','non-coding'),
 ('Guardado 2015','TLRs, NF-kB, MAPK, GH','family/complex names not resolvable to one gene (NF-kB would map to NFKB1/RELA...)'),
 ('Brkljacic 2010','BA (ACTB), GAPDH, B2M, POLR2A','reference (housekeeping) genes, not altered genes'),
 ('Bam 2016','"12 genes had decreased DNA methylation"','genes not named in the Table'),
 ('Key Findings only','FADS1, GYTL1B (Wani), CRP (Young/Miller), STAT3 (Bam 2017), NF-kB (Rusch)','named in Key Findings but not in the Genes column; offered as sensitivity set'),
],columns=['Source','Entries','Reason'])
# ---- HGNC resolution ----
h=pd.read_csv(os.path.join(cache,'hgnc_complete_set.txt'),sep='\t',dtype=str,low_memory=False)
print(h.columns.tolist()[:20]); print(h['locus_group'].value_counts().to_dict()); print(h.loc[h.symbol.isin(['MTRNR2L1','TARP','TMEM191A','RUNDC2C','AGPHD1','DCR1','C5orf24','RP9']),['symbol','name','locus_group','locus_type','status']].to_string())


# ---- step 6 ----
import pandas as pd, numpy as np, os, re, json
wd=WORKDIR; cache=os.path.join(wd,'.cache')
h=pd.read_csv(os.path.join(cache,'hgnc_complete_set.txt'),sep='\t',dtype=str,low_memory=False)
h=h[h.status=='Approved']
sym=set(h.symbol)
prev={};alias={}
for _,r in h.iterrows():
    for col,d in (('prev_symbol',prev),('alias_symbol',alias)):
        if isinstance(r[col],str):
            for a in r[col].split('|'): d.setdefault(a,[]).append(r.symbol)
def resolve(s):
    if s in sym: return s,'approved'
    if s in prev and len(prev[s])==1: return prev[s][0],'previous symbol'
    if s in alias and len(alias[s])==1: return alias[s][0],'alias'
    c=prev.get(s,[])+alias.get(s,[])
    return (None,'ambiguous:'+','.join(c)) if c else (None,'not found')
raw=pd.read_pickle(os.path.join(cache,'raw.pkl')) if os.path.exists(os.path.join(cache,'raw.pkl')) else None
print(raw is None)


# ---- step 7 ----
print('raw' in globals(), 'excluded' in globals())
res=raw['RawSymbol'].map(lambda s: resolve(s))
raw['HGNC']=[r[0] for r in res]; raw['Resolved_via']=[r[1] for r in res]
loc=h.set_index('symbol')[['locus_group','locus_type','name','entrez_id','ensembl_gene_id','location']]
raw['locus_group']=raw.HGNC.map(loc.locus_group); raw['locus_type']=raw.HGNC.map(loc.locus_type)
print(raw[raw.Resolved_via!='approved'][['RawSymbol','HGNC','Resolved_via','locus_group']].drop_duplicates().to_string())
print(raw[(raw.locus_group!='protein-coding gene')][['RawSymbol','HGNC','locus_group','locus_type']].drop_duplicates().to_string())
print(len(raw), raw.RawSymbol.nunique())


# ---- step 8 ----
raw=pd.DataFrame(R)
res=[resolve(s) for s in raw.RawSymbol]
raw['HGNC']=[r[0] for r in res]; raw['Resolved_via']=[r[1] for r in res]
loc=h.set_index('symbol')[['locus_group','locus_type','name','entrez_id','ensembl_gene_id','location']]
raw['locus_group']=raw.HGNC.map(loc.locus_group); raw['locus_type']=raw.HGNC.map(loc.locus_type)
print(raw[raw.Resolved_via!='approved'][['RawSymbol','HGNC','Resolved_via','locus_group']].drop_duplicates().to_string())
print(raw[(raw.locus_group!='protein-coding gene')][['RawSymbol','HGNC','locus_group','locus_type']].drop_duplicates().to_string())
print(len(raw), raw.RawSymbol.nunique())
raw.to_pickle(os.path.join(cache,'raw.pkl')); excluded.to_pickle(os.path.join(cache,'excluded.pkl'))


# ---- step 9 ----
hh=pd.read_csv(os.path.join(cache,'hgnc_complete_set.txt'),sep='\t',dtype=str,low_memory=False)
m=hh[hh.apply(lambda r: any(isinstance(r[c],str) and ('TARP' in r[c].split('|') or 'DCR1' in r[c].split('|') or r[c] in ('TARP','DCR1')) for c in ['symbol','alias_symbol','prev_symbol']),axis=1)]
print(m[['symbol','name','locus_group','locus_type','status','alias_symbol','prev_symbol']].to_string())
print(hh[hh.symbol.isin(['DICER1','TNFRSF10C'])][['symbol','name','alias_symbol']].to_string())


# ---- step 10 ----
raw['Included']=raw.locus_group.eq('protein-coding gene')
raw['Exclusion_reason']=np.where(raw.Included,'',np.where(raw.HGNC.isna(),'not an approved HGNC symbol (unresolvable)','HGNC locus group: '+raw.locus_group.fillna('')+' ('+raw.locus_type.fillna('')+')'))
inc=raw[raw.Included].copy()
def dirs(g):
    return '; '.join(sorted(set(g.Layer.str.split(' ').str[0]+':'+g.Direction)))
genes=inc.groupby('HGNC').apply(lambda g: pd.Series({
    'Layer': 'Both' if g.Layer.nunique()==2 else ('Epigenomic' if g.Layer.iloc[0].startswith('Epi') else 'Transcriptomic'),
    'Changes': '; '.join(sorted(set(np.where(g.Layer.str.startswith('Epi'),'Meth:','Expr:')+g.Direction))),
    'Studies': '; '.join(sorted(set(g.Study))), 'n_studies': g.Study.nunique(),
    'Flagged': any(g.Note.str.contains('label|Table|Discussion|inferred|surrogate|not stated',case=False))
})).reset_index()
genes=genes.merge(loc.reset_index().rename(columns={'symbol':'HGNC'}),on='HGNC',how='left')
print(len(raw), 'records;', raw.Included.sum(),'protein-coding records;', len(genes),'unique protein-coding genes')
print(genes.Layer.value_counts().to_dict())
print(raw[~raw.Included][['RawSymbol','HGNC','Study','Exclusion_reason']].to_string())
print(genes[genes.n_studies>1][['HGNC','Layer','n_studies','Studies']].to_string())
genes.to_pickle(os.path.join(cache,'genes.pkl')); raw.to_pickle(os.path.join(cache,'raw.pkl'))


# ---- step 11 ----
import scipy.sparse as sp, networkx as nx, time
t0=time.time()
cols=['protein1','protein2','neighborhood','neighborhood_transferred','fusion','cooccurence','coexpression','coexpression_transferred','experiments','experiments_transferred','database','database_transferred','textmining','textmining_transferred','combined_score']
dt={c:'int16' for c in cols[2:]}; dt.update({'protein1':'str','protein2':'str'})
L=pd.read_csv(os.path.join(cache,'9606.links.full.v12.5.txt.gz'),sep=' ',usecols=cols,dtype=dt)
P=0.041
def nor(arrs):
    tot=np.ones(len(arrs[0]),dtype=np.float64)
    for a in arrs:
        s=np.clip((a.astype(np.float64)/1000-P)/(1-P),0,None); tot*=(1-s)
    return 1-tot
chs=[['neighborhood','neighborhood_transferred'],['fusion'],['cooccurence'],['coexpression','coexpression_transferred'],['experiments','experiments_transferred'],['database','database_transferred']]
tot=np.ones(len(L))
for c in chs: tot*= (1-nor([L[x].values for x in c]))
L['score_notext']=((1-tot)+P*tot)*1000      # S+P(1-S), with S=1-tot
L=L[['protein1','protein2','score_notext','combined_score']]
info=pd.read_csv(os.path.join(cache,'9606.info.v12.5.txt.gz'),sep='\t'); info.columns=['pid','name','size','ann']
pc=set(h[h.locus_group=='protein-coding gene'].symbol)
info['pc']=info.name.isin(pc)
print('STRING proteins',len(info),' of which HGNC protein-coding symbols:',info.pc.sum(),' HGNC pc genes:',len(pc), ' pc not in STRING:',len(pc-set(info.name)))
uni=info[info.pc].drop_duplicates('name').reset_index(drop=True)   # universe
idx={p:i for i,p in enumerate(uni.pid)}
Lu=L[L.protein1.isin(idx)&L.protein2.isin(idx)&(L.score_notext>=400)]
Lu=Lu[Lu.protein1<Lu.protein2]
print('universe edges (>=0.400, no text mining):',len(Lu),'; with text mining edges>=400 would be',((L.combined_score>=400)&L.protein1.isin(idx)&L.protein2.isin(idx)&(L.protein1<L.protein2)).sum())
A=sp.coo_matrix((np.ones(len(Lu)),([idx[p] for p in Lu.protein1],[idx[p] for p in Lu.protein2])),shape=(len(uni),len(uni))).tocsr()
A=((A+A.T)>0).astype(np.float32).tocsr()
deg_uni=np.asarray(A.sum(1)).ravel()
mine=genes.HGNC.tolist(); miss=[g for g in mine if g not in set(uni.name)]
print('input genes',len(mine),'not in STRING:',miss, time.time()-t0)
Lu.to_pickle(os.path.join(cache,'Lu.pkl')); uni.to_pickle(os.path.join(cache,'uni.pkl')); sp.save_npz(os.path.join(cache,'A.npz'),A)


# ---- step 12 ----
nonpc=info[~info.pc].name
fix={}
for nm in nonpc:
    r,how=resolve(nm)
    if r and r in pc and r not in set(info.name): fix[nm]=r
print(len(fix), list(fix.items())[:8], 'C8orf37' in set(info.name))
info['hgnc']=info.name.map(lambda x: fix.get(x,x))
info['pc']=info.hgnc.isin(pc)
uni=info[info.pc].drop_duplicates('hgnc').reset_index(drop=True)
idx={p:i for i,p in enumerate(uni.pid)}
Lu=L[L.protein1.isin(idx)&L.protein2.isin(idx)&(L.score_notext>=400)]; Lu=Lu[Lu.protein1<Lu.protein2].copy()
A=sp.coo_matrix((np.ones(len(Lu)),([idx[p] for p in Lu.protein1],[idx[p] for p in Lu.protein2])),shape=(len(uni),len(uni))).tocsr()
A=((A+A.T)>0).astype(np.float32).tocsr(); deg_uni=np.asarray(A.sum(1)).ravel()
name2i={n:i for i,n in enumerate(uni.hgnc)}
print('universe',len(uni),'edges',len(Lu),'input genes missing:',[g for g in mine if g not in name2i])
# observed network among input genes
gi=[name2i[g] for g in mine if g in name2i]; sub=A[gi][:,gi]
print('observed: genes',len(gi),'edges',int(sub.sum()/2),'connected nodes',int((np.asarray(sub.sum(1)).ravel()>0).sum()))
# same network WITH text mining for the record
Lt=L[L.protein1.isin(idx)&L.protein2.isin(idx)&(L.combined_score>=400)&(L.protein1<L.protein2)]
At=sp.coo_matrix((np.ones(len(Lt)),([idx[p] for p in Lt.protein1],[idx[p] for p in Lt.protein2])),shape=(len(uni),len(uni))).tocsr(); At=((At+At.T)>0).astype(np.float32)
st=At[gi][:,gi]; print('with text mining: edges',int(st.sum()/2),'connected',int((np.asarray(st.sum(1)).ravel()>0).sum()))
Lu.to_pickle(os.path.join(cache,'Lu.pkl')); uni.to_pickle(os.path.join(cache,'uni.pkl')); sp.save_npz(os.path.join(cache,'A.npz'),A)


# ---- step 13 ----
import math, random, itertools, json
from scipy.sparse.csgraph import connected_components
t0=time.time()
# ---- observed graph ----
gene_list=[g for g in mine]
pid_of={g:uni.pid[name2i[g]] for g in gene_list}
Lg=Lu[Lu.protein1.isin(pid_of.values())&Lu.protein2.isin(pid_of.values())].copy()
inv={v:k for k,v in pid_of.items()}
Lg['a']=Lg.protein1.map(inv); Lg['b']=Lg.protein2.map(inv)
G=nx.Graph(); 
for _,r in Lg.iterrows(): G.add_edge(r.a,r.b,weight=round(r.score_notext/1000,3))
print('edges',G.number_of_edges(),'connected nodes',G.number_of_nodes())
comps=sorted(nx.connected_components(G),key=len,reverse=True); LCC=G.subgraph(comps[0]).copy()
print('components',[len(c) for c in comps], 'LCC diameter', nx.diameter(LCC))
# ---- centralities (Gephi-style: hop-distance, betweenness normalised) ----
deg=dict(G.degree()); wdeg=dict(G.degree(weight='weight'))
btw=nx.betweenness_centrality(G,normalized=True)
clo_lcc=nx.closeness_centrality(LCC)          # within largest component, as in the sample manuscript
harm=nx.harmonic_centrality(G); 
try: eig=nx.eigenvector_centrality(G,max_iter=2000)
except Exception as e: eig=nx.eigenvector_centrality_numpy(G)
clu=nx.clustering(G)
nd=pd.DataFrame({'Gene':list(G.nodes())}); 
nd['Degree']=nd.Gene.map(deg); nd['WeightedDegree']=nd.Gene.map(wdeg).round(3); nd['Betweenness']=nd.Gene.map(btw); nd['Closeness_LCC']=nd.Gene.map(clo_lcc)
nd['HarmonicCloseness']=nd.Gene.map(harm); nd['Eigenvector']=nd.Gene.map(eig); nd['Clustering']=nd.Gene.map(clu)
k=math.ceil(0.10*len(nd)); print('connected nodes',len(nd),'top 10% =',k)
for c in ['Degree','Betweenness','Closeness_LCC']:
    nd['rank_'+c]=nd[c].rank(ascending=False,method='min')
nd['Hub']=(nd.rank_Degree<=k)&(nd.rank_Betweenness<=k)&(nd.rank_Closeness_LCC<=k)
print(nd.sort_values('rank_Degree').head(14)[['Gene','Degree','Betweenness','Closeness_LCC','rank_Degree','rank_Betweenness','rank_Closeness_LCC','Hub']].to_string())
print('hubs:',nd[nd.Hub].Gene.tolist())
print(time.time()-t0)


# ---- step 14 ----
from networkx.algorithms.community import louvain_communities, modularity
t0=time.time()
def best_louvain(G, nseeds=500, res=1.0):
    best=None; qs=[]; parts=[]
    for s in range(nseeds):
        c=louvain_communities(G,weight='weight',resolution=res,seed=s)
        q=modularity(G,c,weight='weight',resolution=res); qs.append(q); parts.append(c)
        if best is None or q>best[0]+1e-12: best=(q,c,s)
    return best,np.array(qs),parts
(bq,bc,bs),qs,parts=best_louvain(G)
print('best Q',round(bq,4),'seed',bs,'n modules',len(bc),'| Q over 500 seeds: min %.4f median %.4f max %.4f'%(qs.min(),np.median(qs),qs.max()))
print('n modules across seeds:',pd.Series([len(p) for p in parts]).value_counts().to_dict())
# partition stability: adjusted Rand vs best partition
def labels(c,nodes):
    m={}; 
    for i,s in enumerate(c):
        for g in s: m[g]=i
    return [m[g] for g in nodes]
from itertools import combinations
def ari(a,b):
    a=np.array(a); b=np.array(b); n=len(a)
    ct=pd.crosstab(a,b).values; comb2=lambda x:x*(x-1)/2
    s=comb2(ct).sum(); sa=comb2(ct.sum(1)).sum(); sb=comb2(ct.sum(0)).sum(); e=sa*sb/comb2(n)
    return (s-e)/((sa+sb)/2-e)
nodes=list(G.nodes()); lb=labels(bc,nodes)
aris=[ari(lb,labels(p,nodes)) for p in parts]
print('ARI vs best partition: median %.3f, min %.3f, share with ARI>=0.9: %.2f'%(np.median(aris),np.min(aris),np.mean(np.array(aris)>=0.9)))
mods=sorted([sorted(s) for s in bc],key=lambda s:(-len(s),s[0]))
mod_of={}
for i,s in enumerate(mods,1):
    for g in s: mod_of[g]=f'M{i}'
nd['Module']=nd.Gene.map(mod_of); nd['ModuleSize']=nd.Module.map(pd.Series([len(s) for s in mods],index=[f'M{i}' for i in range(1,len(mods)+1)]))
for i,s in enumerate(mods,1): print(f'M{i} ({len(s)}):',', '.join(s))
print(time.time()-t0)


# ---- step 15 ----
from networkx.algorithms.community import louvain_communities, modularity
t0=time.time()
def best_louvain(G, nseeds=500, res=1.0):
    best=None; qs=[]; parts=[]
    for s in range(nseeds):
        c=louvain_communities(G,weight='weight',resolution=res,seed=s)
        q=modularity(G,c,weight='weight',resolution=res); qs.append(q); parts.append(c)
        if best is None or q>best[0]+1e-12: best=(q,c,s)
    return best,np.array(qs),parts
(bq,bc,bs),qs,parts=best_louvain(G)
print('best Q',round(bq,4),'seed',bs,'n modules',len(bc),'| Q over 500 seeds: min %.4f median %.4f max %.4f'%(qs.min(),np.median(qs),qs.max()))
print('n modules across seeds:',pd.Series([len(p) for p in parts]).value_counts().to_dict())
def labels(c,nodes):
    m={}
    for i,s in enumerate(c):
        for g in s: m[g]=i
    return [m[g] for g in nodes]
def ari(a,b):
    a=np.array(a); b=np.array(b); n=len(a)
    ct=pd.crosstab(a,b).values; comb2=lambda x:x*(x-1)/2
    s=comb2(ct).sum(); sa=comb2(ct.sum(1)).sum(); sb=comb2(ct.sum(0)).sum(); e=sa*sb/comb2(n)
    return (s-e)/((sa+sb)/2-e)
nodes=list(G.nodes()); lb=labels(bc,nodes)
aris=[ari(lb,labels(p,nodes)) for p in parts]
print('ARI vs best partition: median %.3f, min %.3f, share with ARI>=0.9: %.2f'%(np.median(aris),np.min(aris),np.mean(np.array(aris)>=0.9)))
mods=sorted([sorted(s) for s in bc],key=lambda s:(-len(s),s[0]))
mod_of={}
for i,s in enumerate(mods,1):
    for g in s: mod_of[g]=f'M{i}'
nd['Module']=nd.Gene.map(mod_of); sizes={f'M{i}':len(s) for i,s in enumerate(mods,1)}; nd['ModuleSize']=nd.Module.map(sizes)
for i,s in enumerate(mods,1): print(f'M{i} ({len(s)}):',', '.join(s))
print(time.time()-t0)


# ---- step 16 ----
t0=time.time()
rng=np.random.default_rng(20261213)
obs_idx=np.array([name2i[g] for g in mine]); N=len(obs_idx); NPERM=10000
obs_edges=int(A[obs_idx][:,obs_idx].sum()/2)
def stats(ix):
    S=A[ix][:,ix]; e=int(S.sum()/2); d=np.asarray(S.sum(1)).ravel(); con=int((d>0).sum())
    nc,lab=connected_components(S,directed=False); lcc=int(np.bincount(lab[d>0]).max()) if con else 0
    return e,con,lcc
obs=stats(obs_idx); print('observed edges, connected, LCC:',obs)
U=len(uni)
uni_res=np.zeros((NPERM,3),int)
for i in range(NPERM): uni_res[i]=stats(rng.choice(U,N,replace=False))
# degree-matched: 20 quantile bins on STRING degree in the universe network
bins=pd.qcut(pd.Series(deg_uni).rank(method='first'),20,labels=False).values
obs_bins=bins[obs_idx]; members={b:np.where(bins==b)[0] for b in np.unique(bins)}
cnt=pd.Series(obs_bins).value_counts().to_dict()
dm_res=np.zeros((NPERM,3),int)
for i in range(NPERM):
    ix=np.concatenate([rng.choice(members[b],c,replace=False) for b,c in cnt.items()])
    dm_res[i]=stats(ix)
def pval(null,o): return (np.sum(null>=o)+1)/(len(null)+1)
rows=[]
for nm,res in (('uniform',uni_res),('degree-matched',dm_res)):
    for j,lab in enumerate(['edges','connected_nodes','LCC_size']):
        rows.append(dict(null=nm,metric=lab,observed=obs[j],null_mean=res[:,j].mean(),null_sd=res[:,j].std(),null_max=res[:,j].max(),p=pval(res[:,j],obs[j])))
perm_tab=pd.DataFrame(rows); print(perm_tab.round(4).to_string()); print(time.time()-t0)


# ---- step 17 ----
t0=time.time()
rs=random.Random(7)
w_obs=[d['weight'] for _,_,d in G.edges(data=True)]
Qnull=[]; nmods=[]
for it in range(1000):
    H=nx.Graph(); H.add_nodes_from(G.nodes()); H.add_edges_from(G.edges())
    nx.double_edge_swap(H,nswap=10*H.number_of_edges(),max_tries=10**6,seed=rs.randint(0,10**9))
    ws=w_obs[:]; rs.shuffle(ws)
    for (a,b),w in zip(H.edges(),ws): H[a][b]['weight']=w
    best=-1
    for s in range(20):
        c=louvain_communities(H,weight='weight',resolution=1.0,seed=s); q=modularity(H,c,weight='weight'); best=max(best,q)
    Qnull.append(best)
Qnull=np.array(Qnull)
print('Observed Q %.4f; null Q mean %.4f sd %.4f max %.4f; P=%.4f'%(bq,Qnull.mean(),Qnull.std(),Qnull.max(),(np.sum(Qnull>=bq)+1)/(len(Qnull)+1)))
print('z=',(bq-Qnull.mean())/Qnull.std(), time.time()-t0)


# ---- step 18 ----
import requests, json
t0=time.time()
bg=sorted(pc)    # all HGNC protein-coding genes (19,300)
SRC=['GO:MF','GO:CC','GO:BP','KEGG','REAC','WP']
def gost(q, name):
    body={"organism":"hsapiens","query":q,"sources":SRC,"user_threshold":0.05,"significance_threshold_method":"g_SCS",
          "domain_scope":"custom_annotated","background":bg,"no_evidences":False,"no_iea":False,"ordered":False,"all_results":False,"combined":False,"numeric_ns":"ENTREZGENE_ACC"}
    r=requests.post('https://biit.cs.ut.ee/gprofiler/api/gost/profile/',json=body,timeout=180); r.raise_for_status(); j=r.json()
    res=pd.DataFrame(j['result']); 
    if len(res):
        res['query_name']=name; res['n_query']=len(q)
    return res,j.get('meta',{})
conn=nd.Gene.tolist()
queries={'Network_connected_84':conn,'All_input_132':mine}
for m in range(1,8): queries[f'M{m}']=[g for g in conn if mod_of[g]==f'M{m}']
out={}; metas={}
for k,v in queries.items():
    out[k],metas[k]=gost(v,k); print(k,len(v),'-> raw significant',len(out[k]))
print(json.dumps({k:{kk:vv for kk,vv in m.items() if kk in ('query_metadata',)} for k,m in list(metas.items())[:1]},indent=0)[:1500])
print(time.time()-t0)


# ---- step 19 ----
frames=[]
for k,res in out.items():
    if not len(res): continue
    qgenes=metas[k]['query_metadata']['queries']['query_1']
    r=res.copy()
    r['genes']=r.intersections.map(lambda L: ', '.join(g for g,e in zip(qgenes,L) if e))
    frames.append(r)
ora=pd.concat(frames,ignore_index=True)
ora=ora[(ora.term_size>=10)&(ora.term_size<=500)].copy()
ora['p_adj']=ora.p_value
cols=['query_name','n_query','source','native','name','p_adj','term_size','effective_domain_size','intersection_size','precision','recall','genes']
ora=ora[cols].sort_values(['query_name','p_adj']).reset_index(drop=True)
print(ora.groupby('query_name').size().to_dict())
pd.set_option('display.width',250); pd.set_option('display.max_colwidth',90)
for k in ['Network_connected_84','All_input_132']+[f'M{m}' for m in range(1,8)]:
    d=ora[ora.query_name==k].head(8)
    print('\n==',k,'n=',queries[k].__len__(), 'significant (10-500):',(ora.query_name==k).sum())
    print(d[['source','name','p_adj','term_size','intersection_size','genes']].assign(p_adj=lambda x:x.p_adj.map('{:.2e}'.format)).to_string(index=False))
ora.to_pickle(os.path.join(cache,'ora.pkl'))


# ---- step 20 ----
m=metas['Network_connected_84']; print(m.keys())
gm=m.get('genes_metadata',{}); print(gm.keys())
q=gm['query']['query_1']; print(q.keys()); print(list(q['mapping'].items())[:5]); print(len(q['ensgs']), q.get('failed'), q.get('number of genes'))
print(q['ensgs'][:5])
res=out['Network_connected_84']; print(res.iloc[0][['name','intersection_size']].tolist(), len(res.iloc[0].intersections))


# ---- step 21 ----
print({k:(metas[k]['genes_metadata']['failed'],metas[k]['genes_metadata']['ambiguous']) for k in ['Network_connected_84','All_input_132']})
frames=[]
for k,res in out.items():
    if not len(res): continue
    gmq=metas[k]['genes_metadata']['query']['query_1']; ens=gmq['ensgs']
    e2s={}
    for s,L_ in gmq['mapping'].items():
        for e in L_: e2s[e]=s
    r=res.copy()
    r['genes']=r.intersections.map(lambda L_: ', '.join(e2s[e] for e,ev in zip(ens,L_) if ev))
    r['n_genes_mapped']=len(ens)
    frames.append(r)
ora=pd.concat(frames,ignore_index=True)
ora['n_check']=ora.genes.str.split(', ').map(len); assert (ora.n_check==ora.intersection_size).all()
ora=ora[(ora.term_size>=10)&(ora.term_size<=500)].copy(); ora['p_adj']=ora.p_value
ora=ora[['query_name','n_query','n_genes_mapped','source','native','name','p_adj','term_size','effective_domain_size','intersection_size','precision','recall','genes']].sort_values(['query_name','p_adj']).reset_index(drop=True)
print(ora.groupby('query_name').size().to_dict())
for k in ['Network_connected_84','All_input_132','M1','M3','M4','M5','M6','M7']:
    d=ora[ora.query_name==k].head(7)
    print('\n==',k,'| terms(10-500):',(ora.query_name==k).sum(),'| eff.domain sizes:',ora[ora.query_name==k].groupby('source').effective_domain_size.first().to_dict())
    print(d[['source','name','p_adj','term_size','intersection_size','genes']].assign(p_adj=lambda x:x.p_adj.map('{:.1e}'.format), name=lambda x:x.name.str[:70]).to_string(index=False))
ora.to_pickle(os.path.join(cache,'ora.pkl'))


# ---- step 22 ----
t0=time.time()
e_of=h.set_index('symbol').ensembl_gene_id; s_of={v:k for k,v in e_of.items() if isinstance(v,str)}
bg_e=sorted(set(e_of[list(pc)].dropna())); print('background ENSG',len(bg_e),'of',len(pc))
def gost2(symbols,name):
    ids=[e_of[g] for g in symbols]; assert all(isinstance(i,str) for i in ids)
    body={"organism":"hsapiens","query":ids,"sources":SRC,"user_threshold":0.05,"significance_threshold_method":"g_SCS",
          "domain_scope":"custom_annotated","background":bg_e,"no_evidences":False,"no_iea":False,"ordered":False,"all_results":False,"combined":False,"numeric_ns":"ENTREZGENE_ACC"}
    r=requests.post('https://biit.cs.ut.ee/gprofiler/api/gost/profile/',json=body,timeout=180); r.raise_for_status(); j=r.json()
    res=pd.DataFrame(j['result']); gmq=j['meta']['genes_metadata']['query']['query_1']; ens=gmq['ensgs']
    if len(res):
        res['genes']=res.intersections.map(lambda L_: ', '.join(s_of[e] for e,ev in zip(ens,L_) if ev))
        res['query_name']=name; res['n_query']=len(symbols); res['n_genes_mapped']=len(ens)
    return res,j['meta']
out2={};meta2={}
for k,v in queries.items(): out2[k],meta2[k]=gost2(v,k)
print({k:(len(v),meta2[k]['genes_metadata']['failed'],meta2[k]['genes_metadata']['ambiguous'],len(meta2[k]['genes_metadata']['query']['query_1']['ensgs'])) for k,v in out2.items()})
ora=pd.concat([r for r in out2.values() if len(r)],ignore_index=True)
assert (ora.genes.str.split(', ').map(len)==ora.intersection_size).all()
ora=ora[(ora.term_size>=10)&(ora.term_size<=500)].copy(); ora['p_adj']=ora.p_value
ora=ora[['query_name','n_query','n_genes_mapped','source','native','name','p_adj','term_size','effective_domain_size','intersection_size','precision','recall','genes']].sort_values(['query_name','p_adj']).reset_index(drop=True)
print(ora.groupby('query_name').size().to_dict(), time.time()-t0)
print(meta2['M1']['result_metadata'] if 'result_metadata' in meta2['M1'] else '')
ora.to_pickle(os.path.join(cache,'ora.pkl')); print(ora[ora.query_name=='Network_connected_84'].source.value_counts().to_dict())
for k in ['M1','M2']:
    print(k, ora[ora.query_name==k][['source','name','p_adj','intersection_size','genes']].head(4).to_string(index=False))


# ---- step 23 ----
print(os.getcwd())
lay=genes.set_index('HGNC').Layer; chg=genes.set_index('HGNC').Changes; stu=genes.set_index('HGNC').Studies; nst=genes.set_index('HGNC').n_studies; flg=genes.set_index('HGNC').Flagged
nd['Type']=nd.Gene.map(lay); nd['Changes']=nd.Gene.map(chg); nd['Studies']=nd.Gene.map(stu)
nd['Module_group']=np.where(nd.ModuleSize>=4,nd.Module,'Other (<4 genes)')
nd['Hub']=np.where(nd.Hub,'Yes','No')
# stats
print('connected by layer',nd.Type.value_counts().to_dict(),'| all 132 by layer',genes.Layer.value_counts().to_dict())
E=pd.DataFrame([(a,b,d['weight']) for a,b,d in G.edges(data=True)],columns=['Source','Target','Weight'])
E['Src_layer']=E.Source.map(lay); E['Tgt_layer']=E.Target.map(lay)
def kind(r):
    s={r.Src_layer,r.Tgt_layer}
    return 'cross-layer (Epi–Trans)' if s=={'Epigenomic','Transcriptomic'} else ('within Epigenomic' if s=={'Epigenomic'} else ('within Transcriptomic' if s=={'Transcriptomic'} else 'involves Both-layer gene'))
E['EdgeKind']=E.apply(kind,axis=1); print(E.EdgeKind.value_counts().to_dict())
print('mean degree',round(nd.Degree.mean(),2),'LCC',len(LCC),LCC.number_of_edges(),'small comp:',[sorted(c) for c in comps[1:]])
print('isolated genes',len(mine)-len(nd))
print(pd.crosstab(nd.Module,nd.Type))
print(nd[nd.Hub=='Yes'][['Gene','Type','Module','Degree','Betweenness','Closeness_LCC']].round(3).to_string(index=False))
# edges with per-channel scores
Lfull=pd.read_csv(os.path.join(cache,'9606.links.full.v12.5.txt.gz'),sep=' ',usecols=cols,dtype=dt)
Lfull=Lfull[Lfull.protein1.isin(pid_of.values())&Lfull.protein2.isin(pid_of.values())&(Lfull.protein1<Lfull.protein2)].copy()
Lfull['Source']=Lfull.protein1.map(inv); Lfull['Target']=Lfull.protein2.map(inv)
def chan(df,c):
    return (np.clip(0,0,0)+ (nor([df[x].values for x in c])+P*(1-nor([df[x].values for x in c])))*1000).round(0)
for nm,c in {'Neighbourhood':chs[0],'Fusion':chs[1],'Cooccurrence':chs[2],'Coexpression':chs[3],'Experiments':chs[4],'Databases':chs[5]}.items(): Lfull[nm]=chan(Lfull,c)
Lfull['Combined_noTextMining']=(Lfull.protein1.map(lambda x:0)).astype(float)
tot=np.ones(len(Lfull))
for c in chs: tot*=(1-nor([Lfull[x].values for x in c]))
Lfull['Combined_noTextMining']=(((1-tot)+P*tot)*1000).round(0)
Lfull=Lfull[Lfull.Combined_noTextMining>=400]
ed=E.merge(Lfull[['Source','Target','Neighbourhood','Fusion','Cooccurrence','Coexpression','Experiments','Databases','Combined_noTextMining','combined_score']].rename(columns={'combined_score':'Combined_withTextMining_reference'}),on=['Source','Target'],how='left')
print(len(E),len(ed),ed.Combined_noTextMining.isna().sum()); print(ed.head(3).to_string())


# ---- step 24 ----
scols=['protein1','protein2','neighborhood','neighborhood_transferred','fusion','cooccurence','coexpression','coexpression_transferred','experiments','experiments_transferred','database','database_transferred','textmining','textmining_transferred','combined_score']
sdt={c:'int16' for c in scols[2:]}; sdt.update({'protein1':'str','protein2':'str'})
Lfull=pd.read_csv(os.path.join(cache,'9606.links.full.v12.5.txt.gz'),sep=' ',usecols=scols,dtype=sdt)
pidset=set(pid_of.values())
Lfull=Lfull[Lfull.protein1.isin(pidset)&Lfull.protein2.isin(pidset)&(Lfull.protein1<Lfull.protein2)].copy()
Lfull['Source']=Lfull.protein1.map(inv); Lfull['Target']=Lfull.protein2.map(inv)
def chan(df,c):
    S=nor([df[x].values for x in c]); return ((S+P*(1-S))*1000).round(0)
for nm,c in {'Neighbourhood':chs[0],'Fusion':chs[1],'Cooccurrence':chs[2],'Coexpression':chs[3],'Experiments':chs[4],'Databases':chs[5]}.items(): Lfull[nm]=chan(Lfull,c)
tot=np.ones(len(Lfull))
for c in chs: tot*=(1-nor([Lfull[x].values for x in c]))
Lfull['Combined_noTextMining']=(((1-tot)+P*tot)*1000).round(0)
Lfull=Lfull[Lfull.Combined_noTextMining>=400]
def keypair(a,b): return tuple(sorted((a,b)))
Lfull['k']=[keypair(a,b) for a,b in zip(Lfull.Source,Lfull.Target)]; E['k']=[keypair(a,b) for a,b in zip(E.Source,E.Target)]
ed=E.merge(Lfull[['k','Neighbourhood','Fusion','Cooccurrence','Coexpression','Experiments','Databases','Combined_noTextMining','combined_score']].rename(columns={'combined_score':'Combined_withTextMining_reference'}),on='k',how='left').drop(columns='k')
print(len(E),len(ed),ed.Combined_noTextMining.isna().sum()); print(ed.head(3).to_string())
print('edge weight check: max |weight*1000 - combined| =',(ed.Weight*1000-ed.Combined_noTextMining).abs().max())


# ---- step 25 ----
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
# fix zero-evidence channels (STRING reports 0, not the prior)
rawsum={'Neighbourhood':chs[0],'Fusion':chs[1],'Cooccurrence':chs[2],'Coexpression':chs[3],'Experiments':chs[4],'Databases':chs[5]}
Lfx=Lfull.copy()
for nm,c in rawsum.items(): Lfx.loc[(Lfx[c].sum(axis=1)==0).values,nm]=0
Lfx['k']=[keypair(a,b) for a,b in zip(Lfx.Source,Lfx.Target)]
E2=E.copy(); E2['k']=[keypair(a,b) for a,b in zip(E2.Source,E2.Target)]
ed=E2.merge(Lfx[['k']+list(rawsum)+['Combined_noTextMining','combined_score']].rename(columns={'combined_score':'Combined_withTextMining_reference'}),on='k',how='left').drop(columns='k')
ed['Module_Source']=ed.Source.map(mod_of); ed['Module_Target']=ed.Target.map(mod_of)
# --- Gephi files ---
gn=nd.assign(Id=nd.Gene,Label=nd.Gene)[['Id','Label','Type','Module','Module_group','Hub','Degree','WeightedDegree','Betweenness','Closeness_LCC','Eigenvector','Changes','Studies']].sort_values(['Module','Id']).reset_index(drop=True)
for c in ['Betweenness','Closeness_LCC','Eigenvector']: gn[c]=gn[c].round(4)
ge=pd.DataFrame({'Source':ed.Source,'Target':ed.Target,'Type':'Undirected','Weight':ed.Weight,'Edge_kind':ed.EdgeKind})
os.makedirs('gephi',exist_ok=True)
def fmt(path,widths=None):
    wb=load_workbook(path)
    for ws in wb.worksheets:
        ws.freeze_panes='A2'
        for c in ws[1]: c.font=Font(bold=True,color='FFFFFF'); c.fill=PatternFill('solid',fgColor='305496'); c.alignment=Alignment(wrap_text=True,vertical='center')
        for i,col in enumerate(ws.columns,1):
            mx=max(len(str(c.value)) if c.value is not None else 0 for c in list(col)[:300]); ws.column_dimensions[get_column_letter(i)].width=min(max(10,mx+2),60)
    wb.save(path)
gn.to_excel('gephi/PTSD_Gephi_Nodes.xlsx',index=False,sheet_name='Nodes'); ge.to_excel('gephi/PTSD_Gephi_Edges.xlsx',index=False,sheet_name='Edges')
gn.to_csv('gephi/PTSD_Gephi_Nodes.csv',index=False); ge.to_csv('gephi/PTSD_Gephi_Edges.csv',index=False)
fmt('gephi/PTSD_Gephi_Nodes.xlsx'); fmt('gephi/PTSD_Gephi_Edges.xlsx')
# --- supplementary workbook ---
S1=genes.drop(columns=['n_studies']).rename(columns={'HGNC':'Gene','Changes':'Changes (layer:direction)','name':'HGNC name','entrez_id':'Entrez ID','ensembl_gene_id':'Ensembl ID','location':'Cytoband','Flagged':'Classification flagged'}).merge(nd[['Gene','Module','Hub']],on='Gene',how='left')
S1['In network']=np.where(S1.Module.notna(),'Yes','No'); S1=S1[['Gene','HGNC name','Layer','Changes (layer:direction)','Studies','Classification flagged','In network','Module','Hub','Cytoband','Entrez ID','Ensembl ID']]
S2=raw[['Study','TableRef','Layer','Direction','RawSymbol','HGNC','Resolved_via','locus_group','Included','Exclusion_reason','Note']].rename(columns={'TableRef':'Ref in Table 1','RawSymbol':'Symbol in Table 1','HGNC':'Current HGNC symbol','Resolved_via':'Symbol resolution','locus_group':'HGNC locus group'})
S3=excluded.rename(columns={'Source':'Study','Entries':'Entries','Reason':'Reason'})
S4=ed.drop(columns=['Src_layer','Tgt_layer']).rename(columns={'Weight':'Score_noTextMining (0-1)'})
S5=nd.sort_values('Degree',ascending=False)[['Gene','Type','Module','ModuleSize','Hub','Degree','WeightedDegree','Betweenness','Closeness_LCC','HarmonicCloseness','Eigenvector','Clustering','rank_Degree','rank_Betweenness','rank_Closeness_LCC']]
mm=pd.DataFrame([(f'M{i}',len(s),', '.join(s),'Yes' if len(s)>=4 else 'No (<4 genes)') for i,s in enumerate(mods,1)],columns=['Module','Genes (n)','Members','Analysed by ORA'])
perm=perm_tab.copy(); perm.insert(0,'Test','PPI edge-count permutation (10,000 random gene sets)')
perm=pd.concat([perm,pd.DataFrame([dict(Test='Modularity permutation (1,000 degree-preserving rewired networks)',null='configuration model',metric='Louvain modularity Q',observed=round(bq,4),null_mean=Qnull.mean(),null_sd=Qnull.std(),null_max=Qnull.max(),p=(np.sum(Qnull>=bq)+1)/(len(Qnull)+1))])],ignore_index=True)
O=ora.copy(); 
with pd.ExcelWriter('PTSD_Supplementary_Tables.xlsx') as w:
    S1.to_excel(w,'S1_genes_132',index=False); S2.to_excel(w,'S2_extraction_records',index=False); S3.to_excel(w,'S3_excluded_entries',index=False)
    S4.to_excel(w,'S4_STRING_edges',index=False); S5.to_excel(w,'S5_node_metrics',index=False); mm.to_excel(w,'S6_modules',index=False); perm.to_excel(w,'S7_permutation',index=False)
    O[O.query_name=='Network_connected_84'].to_excel(w,'S8_ORA_network84',index=False); O[O.query_name=='All_input_132'].to_excel(w,'S9_ORA_all132',index=False)
    O[O.query_name.str.startswith('M')].to_excel(w,'S10_ORA_modules',index=False)
fmt('PTSD_Supplementary_Tables.xlsx')
print(os.listdir('.'),os.listdir('gephi'))
print(mm[['Module','Genes (n)','Analysed by ORA']].to_string(index=False))
print(perm[['Test','null','metric','observed','null_mean','p']].round(4).to_string(index=False))


# ---- step 26 ----
pd.set_option('display.width',250); pd.set_option('display.max_colwidth',200)
def show(q,srcs=None,n=6):
    d=ora[ora.query_name==q]
    for s in (srcs or ['KEGG','REAC','WP','GO:BP','GO:CC','GO:MF']):
        x=d[d.source==s].head(n)
        if len(x): print(f'-- {q} {s} (n sig = {(d.source==s).sum()})'); print(x[['name','p_adj','term_size','intersection_size','genes']].assign(p_adj=lambda t:t.p_adj.map('{:.1e}'.format)).to_string(index=False,header=False))
show('Network_connected_84',n=5)
print(ora[ora.query_name=='Network_connected_84'].effective_domain_size.groupby(ora.source).first().to_dict())
print(ora.query_name.value_counts().to_dict())


# ---- step 27 ----
for q in ['M1','M3','M4','M5','M6','M7']:
    d=ora[ora.query_name==q]; print('\n==',q,'n terms',len(d),'by source',d.source.value_counts().to_dict())
    print(d.head(5)[['source','name','p_adj','term_size','intersection_size']].assign(p_adj=lambda t:t.p_adj.map('{:.1e}'.format)).to_string(index=False,header=False))
    for s in ['KEGG','REAC']:
        x=d[d.source==s].head(2)
        if len(x): print(s,'|',' ; '.join(f"{r['name']} (P={r.p_adj:.1e}, {r.intersection_size}/{r.term_size})" for _,r in x.iterrows()))
d=ora[ora.query_name=='All_input_132']; print('\nAll132',len(d),d.source.value_counts().to_dict()); print(d.head(5)[['source','name','p_adj','intersection_size','term_size']].assign(p_adj=lambda t:t.p_adj.map('{:.1e}'.format)).to_string(index=False,header=False))
print('M2 raw (any size) n=',len(out2['M2']))
print(nd.groupby('Module').apply(lambda g: ', '.join(g.sort_values('Degree',ascending=False).Gene.head(3)+'('+g.sort_values('Degree',ascending=False).Degree.head(3).astype(str)+')')).to_string())
print(pd.crosstab(nd.Module,nd.Type).to_string())


# ---- step 28 ----
import sys, platform, scipy
print(sys.version.split()[0], 'networkx',nx.__version__,'pandas',pd.__version__,'numpy',np.__version__,'scipy',scipy.__version__)
print('studies in extraction:',raw.Study.nunique(),'| studies contributing >=1 protein-coding gene:',raw[raw.Included].Study.nunique())
print('records',len(raw),'pc records',raw.Included.sum(),'genes',len(genes))
rc=raw[raw.Included]; print('records by layer',rc.Layer.value_counts().to_dict())
print('genes flagged', genes.Flagged.sum())
print('universe size for permutations',len(uni))
print(nd.Closeness_LCC.max(), nd.sort_values('Betweenness',ascending=False).head(10)[['Gene','Betweenness','rank_Betweenness']].to_string(index=False))
print(ed.EdgeKind.value_counts().to_dict())
print(ed.assign(both=(ed.Experiments>0)).Experiments.gt(0).mean(), (ed.Databases>0).mean(), (ed.Coexpression>0).mean())
print(nd[nd.Gene.isin(['AGO2','EP300'])][['Gene','Type','Changes','Studies']].to_string(index=False))


# ---- step 29 ----
pat='Key Findings|inferred|surrogate|conflict'
inc=raw[raw.Included].copy()
inc['flag']=inc.Note.str.contains(pat,case=False)|inc.Direction.str.contains('not stated')
fl=inc.groupby('HGNC').flag.any(); genes['Flagged']=genes.HGNC.map(fl)
print('genes flagged',genes.Flagged.sum(), 'records flagged',inc.flag.sum())
S1=genes.drop(columns=['n_studies']).rename(columns={'HGNC':'Gene','Changes':'Changes (layer:direction)','name':'HGNC name','entrez_id':'Entrez ID','ensembl_gene_id':'Ensembl ID','location':'Cytoband','Flagged':'Layer/direction needs verification'}).merge(nd[['Gene','Module','Hub']],on='Gene',how='left')
S1['In network']=np.where(S1.Module.notna(),'Yes','No'); S1=S1[['Gene','HGNC name','Layer','Changes (layer:direction)','Studies','Layer/direction needs verification','In network','Module','Hub','Cytoband','Entrez ID','Ensembl ID']]
S11=inc[inc.flag][['Study','TableRef','RawSymbol','HGNC','Layer','Direction','Note']].rename(columns={'TableRef':'Ref in Table 1','RawSymbol':'Symbol in Table 1','HGNC':'HGNC','Layer':'Layer used','Direction':'Direction used','Note':'Why it needs verification'})
S12=pd.DataFrame([('PTSD_Supplementary_Tables','STRING','v12.5, full network, text mining excluded, score >= 0.400, no added interactors'),
 ('','HGNC','complete set accessed 13 Dec 2026; protein-coding gene locus group only'),
 ('','g:Profiler','e114_eg62_p19_9dc92ac8; g:SCS P<0.05; custom annotated background of 19,257 HGNC protein-coding genes; terms 10-500 genes'),
 ('','Software','Python 3.13, networkx 3.7 (Louvain, centralities), pandas 3.0.5, numpy 2.5.3, scipy 1.18.1'),
 ('','Gephi equivalence','centralities use hop distance (Gephi default); closeness ranked inside the largest component; Louvain resolution 1.0 with edge weights, best of 500 seeds')],columns=['Workbook','Item','Setting'])
with pd.ExcelWriter('PTSD_Supplementary_Tables.xlsx') as w:
    S12.to_excel(w,'README',index=False); S1.to_excel(w,'S1_genes_132',index=False); S2.to_excel(w,'S2_extraction_records',index=False); S3.to_excel(w,'S3_excluded_entries',index=False)
    S11.to_excel(w,'S4_to_verify',index=False); S4.to_excel(w,'S5_STRING_edges',index=False); S5.to_excel(w,'S6_node_metrics',index=False); mm.to_excel(w,'S7_modules',index=False); perm.to_excel(w,'S8_permutation',index=False)
    ora[ora.query_name=='Network_connected_84'].to_excel(w,'S9_ORA_network84',index=False); ora[ora.query_name=='All_input_132'].to_excel(w,'S10_ORA_all132',index=False)
    ora[ora.query_name.str.startswith('M')].to_excel(w,'S11_ORA_modules',index=False)
fmt('PTSD_Supplementary_Tables.xlsx')
print(S11.groupby('Study').size().to_dict())


# ---- step 30 ----
import os, pandas as pd
print(os.getcwd())
print('raw' in globals(), 'G' in globals())
print(os.listdir('..'))
print(os.listdir('../.cache'))
print(os.listdir('.'))


# ---- step 31 ----
import os,glob
wd=WORKDIR; print(wd)
for p in [wd+'/.cache' if wd else None]:
    if p and os.path.exists(p):
        for f in sorted(os.listdir(p)): print(f, os.path.getsize(os.path.join(p,f)))
print(os.listdir(wd) if wd else None)
print(glob.glob(wd+'/results/*') if wd else None)


# ---- step 32 ----
raw['Included']=raw.locus_group.eq('protein-coding gene')
raw['Exclusion_reason']=np.where(raw.Included,'',np.where(raw.HGNC.isna(),'not an approved HGNC symbol (unresolvable)','HGNC locus group: '+raw.locus_group.fillna('')+' ('+raw.locus_type.fillna('')+')'))
inc=raw[raw.Included].copy()
genes=inc.groupby('HGNC').apply(lambda g: pd.Series({
    'Layer': 'Both' if g.Layer.nunique()==2 else ('Epigenomic' if g.Layer.iloc[0].startswith('Epi') else 'Transcriptomic'),
    'Changes': '; '.join(sorted(set(np.where(g.Layer.str.startswith('Epi'),'Meth:','Expr:')+g.Direction))),
    'Studies': '; '.join(sorted(set(g.Study))), 'n_studies': g.Study.nunique()}),include_groups=False).reset_index()
genes=genes.merge(loc.reset_index().rename(columns={'symbol':'HGNC'}),on='HGNC',how='left')
print(len(raw),'records;',int(raw.Included.sum()),'protein-coding records;',len(genes),'unique genes')
print(genes.Layer.value_counts().to_dict())
allstud=['Crombach 2024','Wani 2024','Montalvo-Ortiz 2022','Young 2021','Yang 2021','van der Wal 2020','Wolf 2020','Kang 2019','Voisey 2019','Rusch 2019','Mehta 2018','Miller 2018','Boscarino 2018','Hammamieh 2017','Bam 2017','Bam 2016','Boks 2016','Logue 2015','Sadeh 2015','Guardado 2015','Yehuda 2015','Daniel 2015','Rusiecki 2013','Hollifield 2013','Matic 2013','Glatt 2013','van Zuiden 2011','Brkljacic 2010']
contrib=set(inc.Study); print(len(allstud),'studies; contributing:',len(contrib),'; non-contributing:',[s for s in allstud if s not in contrib])
print(genes[genes.n_studies>1][['HGNC','Layer','Changes','Studies']].to_string())
print(raw[~raw.Included][['RawSymbol','Study','Exclusion_reason']].to_string())
excluded=pd.DataFrame([
 ('Crombach 2024','JMJD7-PLA2G4B','read-through transcript between two neighbouring genes (HGNC locus type: readthrough); not a distinct gene'),
 ('van der Wal 2020','DMR1, DMR2, DMR6, DMR7, miRNA 1281, TUBA3FP','differentially methylated regions, a miRNA and a pseudogene; not protein-coding genes (the protein-coding genes P2RX6, EP300 and IMPA1 are included)'),
 ('Mehta 2018','LOC100131989, LOC100128998, LOC642344, LOC402509, LOC643402','uncharacterised LOC loci; not protein-coding'),
 ('Boscarino 2018','LINC00943, LOC100132215','non-coding loci'),
 ('Rusiecki 2013','H19','long non-coding RNA'),
 ('Rusiecki 2013','IGF2, IL16, IL8 (methylation)','measured, but no significant case–control difference in methylation change was reported (IL16 and IL8 enter via expression studies)'),
 ('Guardado 2015','TLRs, NF-kB, MAPK, GH','gene families, complexes or ambiguous names that do not resolve to a single gene; GH not specified'),
 ('Wani 2024','FADS1, GYLTL1B','CpGs (cg25448062, cg16335858) cited from an earlier diagnostic-marker study; the paper reports risk-score modelling, not per-gene methylation changes'),
 ('Yang 2021','CST3, SERPINE1 (PAI-1), TIMP1','DNA-methylation-based surrogate estimators of plasma proteins (epigenetic-clock components), not gene-specific methylation changes'),
 ('Bam 2016','12 genes with decreased DNA methylation','the 12 genes were not named in Table 1'),
 ('Brkljacic 2010','GAPDH, B2M, ACTB (BA), POLR2A','reference (housekeeping) genes evaluated as endogenous controls; not PTSD-altered genes'),
],columns=['Study','Entries','Reason'])
excluded.to_pickle(os.path.join(cache,'excluded.pkl')); raw.to_pickle(os.path.join(cache,'raw.pkl')); genes.to_pickle(os.path.join(cache,'genes.pkl'))


# ---- step 33 ----
import os
print(os.getcwd())
for n in ['raw','genes','G','nd','mods','bq','Qnull','mine','conn','cells','uni','name2i']:
    print(n, n in globals())
print(os.listdir('.'), os.listdir('.cache')[:30])


# ---- step 34 ----
import os
W=WORKDIR; print(W)
print(os.listdir(W)); print(os.listdir(W+'/.cache')[:40])
print(os.listdir('.'))
print(genes.columns.tolist()); print(genes.shape); print(raw.columns.tolist()); print(raw.shape)
print(raw[raw.Gene.str.contains('TXNRD1',na=False)] if 'Gene' in raw.columns else '')


# ---- step 35 ----
raw.loc[(raw.HGNC=='TXNRD1')&(raw.Study=='Logue 2015'),'Direction']='Upregulated'
genes.loc[genes.HGNC=='TXNRD1','Changes']='Expr:Upregulated'
raw.to_pickle('../.cache/raw.pkl'); genes.to_pickle('../.cache/genes.pkl')
for n in ['h','pc','SRC','cache','queries','requests','time','pd','nx']:
    print(n, n in globals())
print(type(mods), (list(mods.items())[:2] if isinstance(mods,dict) else mods[:2]))
print(type(nd), nd.columns.tolist() if hasattr(nd,'columns') else '')
print(type(G), G.number_of_nodes(), G.number_of_edges())


# ---- step 36 ----
for i,c in enumerate(cells):
    if 'SRC' in c and ('SRC=' in c or 'SRC =' in c): print(i); print(c[:1800]); print('-----')
print([len(m) for m in mods]); print(nd.Module.value_counts().to_dict())


# ---- step 37 ----
pd.set_option('display.width',250); pd.set_option('display.max_colwidth',120)
o=ora
for q in ['Network_connected','All_input']:
    s=o[o.query_name==q]; print(q,len(s),s.source.value_counts().to_dict())
    for src in ['KEGG','REAC','WP','GO:MF','GO:CC','GO:BP']:
        print(s[s.source==src].head(5)[['name','intersection_size','term_size','p_adj']].to_string(index=False))
for q in ['M1','M3','M4','M5']:
    s=o[o.query_name==q]; print(q,len(s),s.source.value_counts().to_dict())
    print(s.head(8)[['source','name','intersection_size','term_size','p_adj','genes']].to_string(index=False))
print(sorted(set(o.effective_domain_size)))
print(o.groupby('source').effective_domain_size.first())
print([k for k in globals().keys() if k.lower().startswith(('q','ari','seed','part','best','res'))])


# ---- step 38 ----
for i,c in enumerate(cells):
    if 'textmining' in c.lower() or 'text mining' in c.lower() or 'with_tm' in c: print(i, c[:1500]); print('=====')
print(ari.__class__, len(qs), min(qs), max(qs))
import numpy as np
print(np.median(aris), np.min(aris), np.mean(np.array(aris)>=0.9))
from collections import Counter
print(Counter([len(set(p)) if not hasattr(p,'keys') else len(set(p.values())) for p in parts]))


# ---- step 39 ----
for n in ['E','LCC','comps','perm_tab','chs','pid_of','inv','Lfull','excluded','mm','keypair','nor','P','Lfx','mods','uni','L']:
    v=globals().get(n); print(n, type(v).__name__, getattr(v,'shape',None) if v is not None else None)
print(perm_tab.to_string())
print(excluded.to_string()[:6000])


# ---- step 40 ----
import numpy as np, scipy.sparse as sp, time
t0=time.time()
P=0.041
chs=[['neighborhood','neighborhood_transferred'],['fusion'],['cooccurence'],['coexpression','coexpression_transferred'],['experiments','experiments_transferred'],['database','database_transferred']]
tx=['textmining','textmining_transferred']
scols=['protein1','protein2']+[c for g in chs+[tx] for c in g]+['combined_score']
sdt={c:'int16' for c in scols[2:]}; sdt.update({'protein1':'str','protein2':'str'})
Lall=pd.read_csv(os.path.join(cache,'9606.links.full.v12.5.txt.gz'),sep=' ',usecols=scols,dtype=sdt)
print('read',time.time()-t0)
pid_of=dict(zip(uni.hgnc,uni.pid)); inv={v:k for k,v in pid_of.items()}
mine=genes.HGNC.tolist(); pids=set(pid_of[g] for g in mine)
Lf=Lall[Lall.protein1.isin(pids)&Lall.protein2.isin(pids)&(Lall.protein1<Lall.protein2)].copy(); del Lall
Lf['Source']=Lf.protein1.map(inv); Lf['Target']=Lf.protein2.map(inv)
def nor(arrs):
    tot=np.ones(len(arrs[0]))
    for a in arrs:
        s=np.clip((a.astype(float)/1000-P)/(1-P),0,None); tot*=(1-s)
    return 1-tot
names=['Neighbourhood','Fusion','Cooccurrence','Coexpression','Experiments','Databases']
tot=np.ones(len(Lf))
for nm,c in zip(names,chs):
    S=nor([Lf[x].values for x in c]); Lf[nm]=((S+P*(1-S))*1000).round(0); Lf.loc[(Lf[c].sum(axis=1)==0).values,nm]=0
    tot*=(1-S)
Lf['Combined_noTextMining']=(((1-tot)+P*tot)*1000).round(0)
# with text mining reference network for the Methods
Lt=Lf[Lf.combined_score>=400]; ctn=set(Lt.Source)|set(Lt.Target)
print('WITH text mining: edges',len(Lt),'connected genes',len(ctn))
Ln=Lf[Lf.Combined_noTextMining>=400]; print('no text mining: edges',len(Ln),'connected',len(set(Ln.Source)|set(Ln.Target)))
# edges of G
E=pd.DataFrame([(a,b,d['weight']) for a,b,d in G.edges(data=True)],columns=['Source','Target','Weight'])
print(E.Weight.describe()[['min','max']].tolist(), len(E))
lay=genes.set_index('HGNC').Layer
E['Src_layer']=E.Source.map(lay); E['Tgt_layer']=E.Target.map(lay)
def kind(r):
    s={r.Src_layer,r.Tgt_layer}
    return 'Epigenomic–Transcriptomic' if s=={'Epigenomic','Transcriptomic'} else ('Epigenomic–Epigenomic' if s=={'Epigenomic'} else ('Transcriptomic–Transcriptomic' if s=={'Transcriptomic'} else 'Involves a gene of both layers'))
E['EdgeKind']=E.apply(kind,axis=1); print(E.EdgeKind.value_counts().to_dict())
kp=lambda a,b: tuple(sorted((a,b)))
Lf['k']=[kp(a,b) for a,b in zip(Lf.Source,Lf.Target)]; E['k']=[kp(a,b) for a,b in zip(E.Source,E.Target)]
ed=E.merge(Lf[['k']+names+['Combined_noTextMining','combined_score']].rename(columns={'combined_score':'Combined_withTextMining_reference'}),on='k',how='left').drop(columns='k')
print(ed.Combined_noTextMining.isna().sum(), (ed.Weight*1000-ed.Combined_noTextMining).abs().max())
print(nd.Hub.dtype, nd.Hub.sum() if nd.Hub.dtype==bool else nd.Hub.unique())
print(ed.EdgeKind.value_counts().to_dict(), round(nd.Degree.mean(),2), time.time()-t0)


# ---- step 41 ----
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter
TNR='Times New Roman'
def fmt(path):
    wb=load_workbook(path)
    for ws in wb.worksheets:
        ws.freeze_panes='A2'
        for row in ws.iter_rows():
            for c in row:
                c.font=Font(name=TNR,size=11,bold=(c.row==1),color=('FFFFFF' if c.row==1 else '000000'))
                c.alignment=Alignment(wrap_text=(c.row==1),vertical='top' if c.row>1 else 'center')
        for c in ws[1]: c.fill=PatternFill('solid',fgColor='305496')
        for i,col in enumerate(ws.columns,1):
            mx=max(len(str(c.value)) if c.value is not None else 0 for c in list(col)[:300]); ws.column_dimensions[get_column_letter(i)].width=min(max(10,mx+2),70)
    wb.save(path)
nd=nd.copy()
if nd.Hub.dtype==bool: nd['Hub']=np.where(nd.Hub,'Yes','No')
nd['Type']=nd.Gene.map(lay); nd['Changes']=nd.Gene.map(genes.set_index('HGNC').Changes); nd['Studies']=nd.Gene.map(genes.set_index('HGNC').Studies)
nd['Module_group']=np.where(nd.ModuleSize>=4,nd.Module,'Other (<4 genes)')
mod_of=dict(zip(nd.Gene,nd.Module))
gn=nd.assign(Id=nd.Gene,Label=nd.Gene)[['Id','Label','Type','Module','Module_group','Hub','Degree','WeightedDegree','Betweenness','Closeness_LCC','Eigenvector','Changes','Studies']].sort_values(['Module','Id']).reset_index(drop=True)
for c in ['Betweenness','Closeness_LCC','Eigenvector']: gn[c]=gn[c].round(4)
ge=pd.DataFrame({'Source':ed.Source,'Target':ed.Target,'Type':'Undirected','Weight':ed.Weight,'Edge_kind':ed.EdgeKind})
os.makedirs('gephi',exist_ok=True)
gn.to_excel('gephi/PTSD_Gephi_Nodes.xlsx',index=False,sheet_name='Nodes'); ge.to_excel('gephi/PTSD_Gephi_Edges.xlsx',index=False,sheet_name='Edges')
gn.to_csv('gephi/PTSD_Gephi_Nodes.csv',index=False); ge.to_csv('gephi/PTSD_Gephi_Edges.csv',index=False)
fmt('gephi/PTSD_Gephi_Nodes.xlsx'); fmt('gephi/PTSD_Gephi_Edges.xlsx')
# tables
doi_map=dois.copy(); doi_map['Matic 2013']='Not located'; doi_map['Brkljacic 2010']=dois['Brkljačić 2010']
full={'Montalvo-Ortiz 2022','Hammamieh 2017','Rusiecki 2013','van der Wal 2020','Bam 2017','Bam 2016','Crombach 2024','Boscarino 2018','Miller 2018','Logue 2015','Sadeh 2015'}
def acc(s): return 'Full text' if s in full else ('Not located' if s=='Matic 2013' else 'Abstract')
S1=genes.drop(columns=['n_studies']).rename(columns={'HGNC':'Gene','Changes':'Changes (layer:direction)','name':'HGNC name','entrez_id':'Entrez ID','ensembl_gene_id':'Ensembl ID','location':'Cytoband'}).merge(nd[['Gene','Module','Hub']],on='Gene',how='left')
S1['In network']=np.where(S1.Module.notna(),'Yes','No'); S1=S1[['Gene','HGNC name','Layer','Changes (layer:direction)','Studies','In network','Module','Hub','Cytoband','Entrez ID','Ensembl ID']]
S2=raw.copy(); S2['Primary study DOI']=S2.Study.map(doi_map); S2['Primary source read']=S2.Study.map(acc)
S2=S2[['Study','Primary study DOI','Primary source read','TableRef','Layer','Direction','RawSymbol','HGNC','Resolved_via','locus_group','Included','Exclusion_reason','Note']].rename(columns={'TableRef':'Ref in Table 1','RawSymbol':'Symbol in Table 1','HGNC':'Current HGNC symbol','Resolved_via':'Symbol resolution','locus_group':'HGNC locus group','Exclusion_reason':'Exclusion reason'})
auto=raw[~raw.Included]
auto_rows=pd.DataFrame({'Study':auto.Study,'Entries':auto.RawSymbol,'Reason':auto.Exclusion_reason})
ex2=excluded[~excluded.Entries.str.contains('JMJD7')].rename(columns={'Source':'Study'}) if 'Source' in excluded.columns else excluded
print(auto_rows.to_string())
S3=pd.concat([excluded.rename(columns={'Source':'Study'}),auto_rows[~auto_rows.Entries.str.contains('JMJD7')]],ignore_index=True)
S3['Primary study DOI']=S3.Study.map(lambda s: doi_map.get(s, doi_map.get(s.replace('ć','c'),'')))
S4=ed.drop(columns=['Src_layer','Tgt_layer']).rename(columns={'Weight':'Score_noTextMining (0-1)','EdgeKind':'Edge kind','Combined_noTextMining':'Combined score no text mining (0-1000)','Combined_withTextMining_reference':'Combined score with text mining (reference, 0-1000)'})
S5=nd.sort_values('Degree',ascending=False)[['Gene','Type','Module','ModuleSize','Hub','Degree','WeightedDegree','Betweenness','Closeness_LCC','HarmonicCloseness','Eigenvector','Clustering','rank_Degree','rank_Betweenness','rank_Closeness_LCC']]
def lay_counts(s):
    t=nd[nd.Gene.isin(s)].Type.value_counts(); return f"{t.get('Transcriptomic',0)} / {t.get('Epigenomic',0)} / {t.get('Both',0)}"
print(nd.Type.value_counts().to_dict())
mm=pd.DataFrame([(f'M{i}',len(s),', '.join(s),lay_counts(s),', '.join(f'{g} ({int(nd.set_index("Gene").Degree[g])})' for g in nd[nd.Gene.isin(s)].sort_values('Degree',ascending=False).Gene[:3]),'Yes' if len(s)>=4 else 'No (<4 genes)') for i,s in enumerate(mods,1)],columns=['Module','Genes (n)','Members','Transcriptomic / Epigenomic / Both','Highest-degree genes','Analysed by ORA'])
print(mm[['Module','Genes (n)','Transcriptomic / Epigenomic / Both','Highest-degree genes']].to_string())
# check module ids consistent with nd.Module
print([ (m, len(nd[nd.Module==m])) for m in sorted(nd.Module.unique())])
perm=perm_tab.copy(); perm.insert(0,'Test','PPI permutation (10,000 random gene sets)')
perm=pd.concat([perm,pd.DataFrame([dict(Test='Modularity permutation (1,000 degree-preserving rewired networks)',null='configuration model',metric='Louvain modularity Q',observed=round(bq,4),null_mean=Qnull.mean(),null_sd=Qnull.std(),null_max=Qnull.max(),p=(np.sum(Qnull>=bq)+1)/(len(Qnull)+1))])],ignore_index=True)
README=pd.DataFrame([('STRING','v12.5, Homo sapiens, full network; channels: experiments, databases, co-expression, neighbourhood, fusion, co-occurrence (text mining excluded); combined score >= 0.400; no added interactors'),
 ('HGNC','complete set accessed 13 December 2026; locus group "protein-coding gene" only'),
 ('g:Profiler','e114_eg62_p19_9dc92ac8; Ensembl identifiers; g:SCS adjusted P < 0.05; custom annotated background of 19,257 HGNC protein-coding genes; terms of 10 to 500 genes; GO:MF, GO:CC, GO:BP, KEGG, Reactome, WikiPathways'),
 ('Software','Python 3.13, networkx 3.7, pandas 3.0.5, numpy 2.5.3, scipy 1.18.1'),
 ('Centralities and modules','hop distance as in Gephi; closeness ranked within the largest component; Louvain resolution 1.0 with edge weights, best modularity of 500 seeds'),
 ('Scope','Genes listed in the Genes column of Table 1 of the systematic review (Bulletin of Emergency and Trauma 2025; PMC12036506); layers and directions were assigned from the primary studies (S2 gives the DOI of each study and whether the full text or only the abstract was read)'),
 ('Sheets','S1 genes; S2 extraction records; S3 excluded entries; S4 STRING edges; S5 node metrics; S6 modules; S7 permutation tests; S8 ORA of the connected network; S9 ORA of all input genes; S10 ORA of modules')],columns=['Item','Setting'])
O=ora
with pd.ExcelWriter('PTSD_Supplementary_Tables.xlsx') as w:
    README.to_excel(w,sheet_name='README',index=False); S1.to_excel(w,sheet_name='S1_genes',index=False); S2.to_excel(w,sheet_name='S2_extraction_records',index=False); S3.to_excel(w,sheet_name='S3_excluded_entries',index=False)
    S4.to_excel(w,sheet_name='S4_STRING_edges',index=False); S5.to_excel(w,sheet_name='S5_node_metrics',index=False); mm.to_excel(w,sheet_name='S6_modules',index=False); perm.to_excel(w,sheet_name='S7_permutation',index=False)
    O[O.query_name=='Network_connected'].to_excel(w,sheet_name='S8_ORA_network',index=False); O[O.query_name=='All_input'].to_excel(w,sheet_name='S9_ORA_all_input',index=False); O[O.query_name.str.startswith('M')].to_excel(w,sheet_name='S10_ORA_modules',index=False)
fmt('PTSD_Supplementary_Tables.xlsx')
print(os.listdir('.'),os.listdir('gephi'))
print(perm[['Test','null','metric','observed','null_mean','null_sd','null_max','p']].round(4).to_string(index=False))
print(S3.to_string()[:3000])


# ---- step 42 ----
print(genes[genes.Layer=='Both'][['HGNC','Changes','Studies']].to_string(index=False))
print(genes.Layer.value_counts().to_dict(), genes.n_studies.gt(1).sum())
print(genes[genes.n_studies>1][['HGNC','Layer','Changes','Studies']].to_string(index=False))
print(nd[nd.Hub=='Yes'][['Gene','Type','Changes','Module','Degree','Betweenness','Closeness_LCC']].round(3).to_string(index=False))
print(nd.sort_values('Degree',ascending=False).head(12)[['Gene','Degree','rank_Degree','rank_Betweenness','rank_Closeness_LCC','Changes']].to_string(index=False))
print(len(LCC),LCC.number_of_edges(), nx.diameter(LCC), [sorted(c) for c in comps[1:]])
print(nd.shape, (nd.Degree==1).sum())
r=raw[raw.Included]; print(len(r), r.Layer.value_counts().to_dict())
s=ora[ora.query_name=='All_input']; print(len(s), s.source.value_counts().to_dict())
for src in ['KEGG','REAC','WP','GO:MF','GO:CC','GO:BP']:
    print(src, s[s.source==src].head(3)[['name','intersection_size','p_adj']].to_string(index=False,header=False))
s=ora[ora.query_name=='Network_connected']
for src in ['GO:BP']:
    print(s[s.source==src].head(3)[['name','intersection_size','p_adj']].to_string(index=False,header=False))
print(ora[ora.query_name=='M5'].groupby('source').head(2)[['source','name','intersection_size','p_adj','genes']].to_string(index=False))
print(ora[ora.query_name=='M4'][['source','name','intersection_size','p_adj']].head(18).to_string(index=False))
print(ora[ora.query_name=='M3'][['source','name','intersection_size','p_adj']].head(6).to_string(index=False))
print(ora.groupby('query_name').p_adj.min())
print(raw[raw.Included].groupby('Study').size().sort_values(ascending=False).head(3))
print(nd.Betweenness.rank(ascending=False,method='min')[nd.Gene=='IL6'].values, nd[nd.Gene.isin(['IL6','STAT1','NR3C1','JAK2','TNF'])][['Gene','Degree','rank_Degree','rank_Betweenness','rank_Closeness_LCC']])
print(nd.rank_Degree.nsmallest(12).tolist(), np.ceil(0.1*83))


# ---- step 43 ----
from openpyxl import load_workbook
for p in ['PTSD_Supplementary_Tables.xlsx','gephi/PTSD_Gephi_Nodes.xlsx','gephi/PTSD_Gephi_Edges.xlsx']:
    wb=load_workbook(p); fonts={c.font.name for ws in wb.worksheets for row in ws.iter_rows() for c in row if c.value is not None}
    print(p, wb.sheetnames if 'Supp' in p else '', fonts)
wb=load_workbook('PTSD_Supplementary_Tables.xlsx'); print([ (ws.title,ws.max_row) for ws in wb.worksheets])
import re
bad=[ws.title for ws in wb.worksheets for row in ws.iter_rows() for c in row if isinstance(c.value,str) and re.search('verif|sensitivity',c.value,re.I)]
print(bad[:5])


# ---- step 44 ----
import os, glob, pickle, re
up=WORKDIR+'/papers'
fs=sorted(glob.glob(up+'/*'))
for f in fs:
    n=os.path.basename(f)
    if any(k in n for k in ['nihms631905','nihms-1578017','pnpbp','Article_966','glatt','guardado','mehta']):
        t=open(f,errors='ignore').read()
        print('=====',n,len(t))
        print(re.sub(r'\s+',' ',t[:700]))
wd=WORKDIR
raw=pickle.load(open(wd+'/.cache/raw.pkl','rb'))
print(type(raw), getattr(raw,'shape',None))
try:
    print(raw.columns.tolist()); print(raw.head(3).to_string())
except Exception as e: print(e)


# ---- step 45 ----
import pickle, os, pandas as pd
wd=WORKDIR
raw=pickle.load(open(wd+'/.cache/raw.pkl','rb'))
print(raw.Study.value_counts().to_string())
keys=['Yehuda','Boks','Daniel','Tylee','Wolf','Mati','Yang','Glatt','Guardado','Hollifield','Kang','Mehta','Rusch']
for k in keys:
    d=raw[raw.Study.str.contains(k)]
    print('\n##',k,len(d), d.Study.unique())
    for _,r in d.iterrows():
        print(' ',r.RawSymbol,'|',r.HGNC,'|',r.Layer[:5],'|',r.Direction,'|',r.Included,'|',(r.Note or '')[:60])


# ---- step 46 ----
import glob, os, pickle, re
wd=WORKDIR
print(os.listdir(wd+'/.cache'))
ex=pickle.load(open(wd+'/.cache/excluded.pkl','rb'))
print(type(ex), getattr(ex,'shape',None))
try: print(ex.columns.tolist()); print(ex.to_string()[:3500])
except Exception as e: print(ex if not hasattr(ex,'__len__') else list(ex)[:30])
# look for stored Table 1 text mentioning Yang
for f in glob.glob(wd+'/**/*',recursive=True):
    if os.path.isfile(f) and os.path.getsize(f)<3_000_000 and f.endswith(('.csv','.txt','.md','.json','.html','.xml')):
        try:
            t=open(f,errors='ignore').read()
        except: continue
        if 'Yang' in t and ('Wani' in t or 'Brklja' in t):
            print('FILE',f); 
            for m in re.finditer(r'.{200}Yang.{300}',t,flags=re.S):
                print(re.sub(r'\s+',' ',m.group(0))); break


# ---- step 47 ----
import re, glob, os
up=WORKDIR+'/papers/'
def load(k):
    f=[x for x in glob.glob(up+'*') if k in x][0]
    return re.sub(r'\s+',' ',open(f,errors='ignore').read())
def ctx(t,sym,n=2,w=170):
    out=[]
    for m in re.finditer(r'(?<![A-Za-z0-9])'+re.escape(sym)+r'(?![A-Za-z0-9])',t):
        out.append(t[max(0,m.start()-w):m.end()+w])
        if len(out)>=n: break
    return len(re.findall(r'(?<![A-Za-z0-9])'+re.escape(sym)+r'(?![A-Za-z0-9])',t)),out
# Yang
t=load('Article_966')
for s in ['CST3','SERPINE1','TIMP1','PAI-1','cystatin','TIMP-1']:
    c,o=ctx(t,s,2,200); print('YANG',s,c); [print('   ',x) for x in o]
# Matic
t=load('pnpbp')
for s in ['FKBP5','STAT5B','STAT5','FKBP51','Hsp90','GR']:
    c,o=ctx(t,s,2,200); print('MATIC',s,c); [print('   ',x) for x in o[:2]]


# ---- step 48 ----
import re, glob
up=WORKDIR+'/papers/'
def load(k):
    f=[x for x in glob.glob(up+'*') if k in x][0]
    return re.sub(r'\s+',' ',open(f,errors='ignore').read())
t=load('pnpbp')
i=t.find('Objective:'); print(t[i:i+1900]); print()
for m in re.finditer(r'(mRNA|gene expression|immunoblot)',t):
    pass
j=t.find('3.3'); 
for m in re.finditer(r'GR (mRNA|gene expression)[^.]{0,250}\.',t): print('>>',m.group(0)[:300])
t=load('nihms-1578017')
i=t.find('Abstract'); print('\nWOLF',t[i:i+1800])


# ---- step 49 ----
import re, glob
up=WORKDIR+'/papers/'
def load(k):
    f=[x for x in glob.glob(up+'*') if k in x][0]
    return re.sub(r'\s+',' ',open(f,errors='ignore').read())
t=load('Article_966')
for pat in [r'TIMP',r'PAI',r'CST3|CST-3|cystatin',r'GrimAge|Grim',r'hypermethyl',r'surrogate',r'DNAm']:
    ms=list(re.finditer(pat,t))
    print(pat,len(ms))
    for m in ms[:2]: print('   ',t[max(0,m.start()-150):m.end()+200])
i=t.find('Abstract'); print('\nABSTRACT:',t[i:i+2200] if i>=0 else t[600:2800])


# ---- step 50 ----
import re, glob, pickle, os
up=WORKDIR+'/papers/'
def load(k):
    f=[x for x in glob.glob(up+'*') if k in x][0]
    return re.sub(r'\s+',' ',open(f,errors='ignore').read())
def cnt(t,s): return len(re.findall(r'(?<![A-Za-z0-9])'+re.escape(s)+r'(?![A-Za-z0-9])',t))
def ctx(t,s,w=140,n=1):
    o=[]
    for m in re.finditer(r'(?<![A-Za-z0-9])'+re.escape(s)+r'(?![A-Za-z0-9])',t):
        o.append(t[max(0,m.start()-w):m.end()+w]); 
        if len(o)>=n: break
    return o
checks={
 'nihms631905':['GSTM1','GSTM2','C1orf50','F2R','TBC1D4','RPL10A','AHNAK','PINK1','MAGEA1','OLFML2A','NBPF3','EIF4B','RP9','PSPH'],
 'glatt':['SUV420H1','TMEM191A','RPL39','AGPHD1','RPL10A','CA13','PARD6B'],
 'mehta':['MS4A15','MLPH','GUCA2A','ARMC6','TMEM217','C22orf30','USP24','CHRAC1','PCDHB9','C8orf37','EEF1A1','FAM40B','RPL14','RUNDC2C','SPTLC1','USP49','VPS41'],
 'guardado':['CCL4','IL1B','TNF','IL6','DNMT3B','HDAC6','GFI1','IGF1R','PER1','MGAT4A','TARP','CDC14A','ZNF831','IL13','ITCH','HSPD1','SYNE2'],
}
for k,gl in checks.items():
    t=load(k); print('\n=====',k)
    print({g:cnt(t,g) for g in gl})


# ---- step 51 ----
for k,gl,w in [('nihms631905',['C1orf50','F2R','TBC1D4','AHNAK','PINK1','MAGEA1','OLFML2A','NBPF3','EIF4B','RP9','PSPH','RPL10A'],110),
               ('glatt',['SUV420H1','TMEM191A','RPL39','AGPHD1','RPL10A','CA13','PARD6B'],110)]:
    t=load(k); print('\n=====',k)
    for g in gl:
        for x in ctx(t,g,w,1): print(g,'>>',x)
t=load('nihms631905')
i=t.find('Abstract'); print('\nTYLEE ABS',t[i:i+1700])


# ---- step 52 ----
t=load('glatt')
for m in re.finditer(r'Fold-?[Cc]hange',t):
    print('G@',m.start(), t[max(0,m.start()-420):m.start()+120]); print('--')
i=t.find('ABSTRACT'); 
print('\nABS',t[i:i+1500] if i>=0 else '')
for m in list(re.finditer(r'Table (IV|V|III)\b',t))[:6]:
    print('REF',t[max(0,m.start()-250):m.start()+250]); print('..')


# ---- step 53 ----
i=t.find('TABLE II. Genes Significantly')
seg=t[i:i+3300]
print(seg)
print('....')
# all fold values in Table II with gene symbols
rows=re.findall(r'\|(\d{7})\|([A-Za-z0-9\-\.]+)\|[^|]*\|(−|-)?(\d\.\d+)\|',t[i:i+20000])
print(len(rows)); print([(r[1],('-' if r[2] else '+')+r[3]) for r in rows][:80])


# ---- step 54 ----
t=load('mehta')
for g in ['MS4A15','MLPH','GUCA2A','ARMC6','TMEM217','C22orf30','USP24','CHRAC1','PCDHB9','C8orf37','EEF1A1','FAM40B','RPL14','RUNDC2C','SPTLC1','USP49','VPS41']:
    for x in ctx(t,g,95,2): print(g,'>>',x)
i=t.find('Abstract'); print('\nABS',t[i:i+1900])


# ---- step 55 ----
t=load('guardado')
for g in ['CCL4','IL1B','TNF','IL6','DNMT3B','HDAC6','GFI1','IGF1R','PER1','MGAT4A','TARP','CDC14A','ZNF831','IL13','ITCH','HSPD1','SYNE2']:
    for x in ctx(t,g,120,1): print(g,'>>',x)
i=t.find('Abstract'); print('\nABS',t[i:i+1900])


# ---- step 56 ----
for m in re.finditer(r'(?<![A-Za-z0-9])TNF(?![A-Za-z0-9])',t):
    print(t[max(0,m.start()-110):m.end()+130]); print('--')


# ---- step 57 ----
import pandas as pd
pd.set_option('display.width',250); pd.set_option('display.max_colwidth',60)
def top(q,n=3):
    d=ora[ora.query_name==q]
    for s,g in d.groupby('source'):
        g=g.sort_values('p_adj').head(n)
        for _,r in g.iterrows(): print(q,s,r['name'],r['intersection_size'],r['term_size'],'%.2e'%r['p_adj'])
for q in ['Network_connected','All_input']:
    print(q,len(ora[ora.query_name==q]), ora[ora.query_name==q].source.value_counts().to_dict()); top(q)
for q in ['M1','M3','M4','M5']:
    print(q); top(q,2)
# M3/M4/M5 specific terms
for q,pat in [('M3','interleukin-20|Interleukin-20'),('M4','Arachidonic|arachidonic'),('M5','Cytokine-cytokine|cytokine-cytokine')]:
    d=ora[(ora.query_name==q)&ora.name.str.contains(pat)]
    print(d[['source','name','intersection_size','term_size','p_adj']].to_string())
# graph stats
import networkx as nx
print(G.number_of_nodes(),G.number_of_edges())
cc=sorted(nx.connected_components(G),key=len,reverse=True)
print([ (len(c), G.subgraph(c).number_of_edges()) for c in cc], 'diam',nx.diameter(G.subgraph(cc[0])))
nd2=nd.set_index('Gene')
print(nd2.loc[['AGO2','EP300','TNF','AKT1','CREB1','IL6','STAT1','NR3C1','JAK2','IL13'],['Degree','Betweenness','Closeness_LCC','rank_Degree','rank_Betweenness','rank_Closeness_LCC']])
print(nd.sort_values('Degree',ascending=False).head(12)[['Gene','Degree','rank_Degree','rank_Betweenness','rank_Closeness_LCC']])
print(pd.Series(qs).describe() if 'qs' in globals() else '')
print(perm_tab.round(4).to_string() if 'perm_tab' in globals() else '')


# ---- step 58 ----
from PIL import Image
import matplotlib.font_manager as fm
M=Image.open(''+WORKDIR+'/gephi_exports/Module.png').convert('RGB'); T=Image.open(''+WORKDIR+'/gephi_exports/Type.png').convert('RGB')
print(M.size,T.size)
pts={'EP300':(430,520),'AGO2':(500,400),'NR3C1':(372,325),'JAK2':(300,510),'CYP2C8':(790,745),'IL6':(640,630),'TGFB1':(350,790),'PSPH':(720,795),'CREB1':(385,425),'TNF':(690,495)}
for k,(x,y) in pts.items(): print(k,'mod',M.getpixel((x,y)),'type',T.getpixel((x,y)))
print(sorted({f.name for f in fm.fontManager.ttflist if any(s in f.name for s in ('Times','Liberation Serif','Nimbus Roman','TeX Gyre Termes','STIX'))}))


# ---- step 59 ----
M=Image.open(''+WORKDIR+'/gephi_exports/Module.png').convert('RGB'); T=Image.open(''+WORKDIR+'/gephi_exports/Type.png').convert('RGB')
for k,(x,y) in {'STAT1':(380,590),'TGFB1':(352,812),'SPTLC1':(830,383),'PSPH':(720,780),'BDNF':(222,320),'SENP7':(855,414),'EP300m':(440,540),'EP300t':(440,540)}.items(): print(k,M.getpixel((x,y)),T.getpixel((x,y)))


# ---- step 60 ----
import numpy as np, collections
for name,im in (('mod',M),('type',T)):
    a=np.array(im).reshape(-1,3); c=collections.Counter(map(tuple,a))
    print(name,[ (k,v) for k,v in c.most_common(14) if k!=(255,255,255)])


# ---- step 61 ----
import numpy as np, collections, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
reg=np.array(M)[355:395,815:850].reshape(-1,3); c=collections.Counter(map(tuple,reg)); print(c.most_common(3))
teal=[k for k,v in c.most_common(6) if k!=(255,255,255) and k!=(0,0,0)][0]; print(teal)
plt.rcParams['font.family']='Liberation Serif'
plt.rcParams['pdf.fonttype']=42
col=lambda t:tuple(int(x)/255 for x in t)
fig=plt.figure(figsize=(7.2,4.35))
ax=[fig.add_axes([0.005,0.115,0.49,0.86]),fig.add_axes([0.505,0.115,0.49,0.86])]
for a,im,l in zip(ax,(T,M),('A','B')):
    a.imshow(im); a.axis('off'); a.text(0.0,1.0,l,transform=a.transAxes,fontsize=14,fontweight='bold',va='top',ha='left')
def leg(x,items,ncol):
    h=[Line2D([],[],marker='o',ls='',markersize=7,markerfacecolor=col(c),markeredgecolor='none',label=n) for n,c in items]
    fig.legend(handles=h,loc='lower center',bbox_to_anchor=(x,0.0),ncol=ncol,frameon=False,fontsize=8,handletextpad=0.2,columnspacing=0.9)
leg(0.25,[('Transcriptomic',(154,150,229)),('Epigenomic',(249,119,67)),('Both layers',(40,179,106))],3)
leg(0.755,[('M1',(226,139,255)),('M2',(105,196,4)),('M3',(0,199,255)),('M4',(128,107,104)),('M5',(250,146,0)),('M6',(255,93,133)),('M7',teal)],7)
fig.savefig('Figure_2.png',dpi=400)
print(fig.get_size_inches())


# ---- step 62 ----
q='''query($id:String!,$d:[String!]){ target(ensemblId:$id){ approvedSymbol
 tractability{label modality value}
 associatedDiseases(Bs:$d){count rows{score disease{id name}}}
 drugAndClinicalCandidates{count rows{maxClinicalStage drug{id name drugType}}} } }'''
r=dr['open_targets_graphql'](q,{'id':'ENSG00000100393','d':['MONDO_0005146']}); print(str(r)[:900])
q2=lk['query_genes'](['EP300'],fields='symbol,uniprot.Swiss-Prot,ensembl.gene'); print(str(q2)[:400])



# ---- step 63 ----
import pickle,os
R=pickle.load(open(WORKDIR+'/.cache/omics_R.pkl','rb'))
print(list(R.keys()))
print(len(R['gtex_long']), len(R['hpa']), sum('error' not in v for v in R['hpa'].values()), len(R['ot']), sum('error' not in v for v in R['ot'].values()))


# ---- step 65 ----
import pickle, pandas as pd, numpy as np, json
R=pickle.load(open(WORKDIR+'/.cache/omics_R.pkl','rb'))
H=R['hpa']; O=R['ot']; gt=R['gtex_long']
k=next(g for g in H if 'error' not in H[g])
print(json.dumps({s:(list(v.keys())[:12] if isinstance(v,dict) else str(v)[:80]) for s,v in H[k].items()},ensure_ascii=False)[:1500])
print(json.dumps(O[k],default=str)[:700])
print(gt.columns.tolist(), gt.head(2).to_dict('records'))


# ---- step 66 ----
import pickle, pandas as pd, numpy as np, openpyxl
from openpyxl.styles import Font
R=pickle.load(open(WORKDIR+'/.cache/omics_R.pkl','rb'))
H=R['hpa']; O=R['ot']; gt=R['gtex_long']
S1=pd.read_excel(WORKDIR+'/results/PTSD_Supplementary_Tables.xlsx',sheet_name='S1_genes')
def g(d,s,k):
    try:
        v=d[s][k]; return '; '.join(map(str,v)) if isinstance(v,list) else v
    except Exception: return None
# S11 tissue / cell / blood / brain / location
rows=[]
piv=gt.pivot_table(index='geneSymbol',columns='tissueSiteDetailId',values='median')
for _,r in S1.iterrows():
    G=r.Gene; d=H.get(G,{})
    row={'Gene':G,'Module':r['Module'],'Layer':r['Layer'],
     'HPA RNA tissue specificity':g(d,'tissue_expression','RNA tissue specificity'),
     'HPA tissue enriched in':g(d,'tissue_expression','RNA tissue specific nTPM'),
     'HPA single-cell type specificity':g(d,'single_cell_expression','RNA single cell type specificity'),
     'HPA single-cell enriched types':g(d,'single_cell_expression','RNA single cell type specific nCPM'),
     'HPA blood cell specificity':g(d,'blood_expression','RNA blood cell specificity'),
     'HPA blood cell enriched in':g(d,'blood_expression','RNA blood cell specific nTPM'),
     'HPA brain regional specificity':g(d,'brain_expression','RNA brain regional specificity'),
     'HPA brain enriched regions':g(d,'brain_expression','RNA brain regional specific nTPM'),
     'HPA subcellular location':g(d,'subcellular','Subcellular location')}
    if G in piv.index:
        s=piv.loc[G]; row['GTEx whole blood TPM']=s.get('Whole_Blood'); row['GTEx brain cortex TPM']=s.get('Brain_Cortex')
        row['GTEx top tissue']=s.idxmax(); row['GTEx top TPM']=s.max()
        row['GTEx tissues TPM>=1']=int((s>=1).sum())
        row['GTEx blood-to-max ratio']=s.get('Whole_Blood')/s.max() if s.max()>0 else None
    rows.append(row)
S11=pd.DataFrame(rows)
# S12 gene-disease/drug (Open Targets)
rows=[]
for G in S1.Gene:
    t=(O.get(G,{}).get('data') or {}).get('target')
    if not t: rows.append({'Gene':G,'Open Targets':'not retrieved'}); continue
    ad=t['associatedDiseases']; dr=t['drugAndClinicalCandidates']
    sc=ad['rows'][0]['score'] if ad['rows'] else None
    tr=[f"{x['modality']}:{x['label']}" for x in t['tractability'] if x['value']]
    dd=sorted({f"{x['drug']['name']} (stage {x['maxClinicalStage']})" for x in dr['rows']})
    rows.append({'Gene':G,'PTSD association score (MONDO_0005146)':sc,'Associated with PTSD':bool(ad['rows']),
      'Tractability (true buckets)':'; '.join(tr),'Drug/clinical candidates (n)':dr['count'],'Drugs (max stage)':'; '.join(dd[:15])})
S12=pd.DataFrame(rows)
# S13 module summary
m=S11.groupby('Module').agg(n=('Gene','count'),blood_median_TPM=('GTEx whole blood TPM','median'),brain_median_TPM=('GTEx brain cortex TPM','median')).reset_index()
m['PTSD-associated genes (OT)']=m['Module'].map(S1.merge(S12,on='Gene').groupby('Module')['Associated with PTSD'].sum())
m['genes with drug candidates']=m['Module'].map(S1.merge(S12,on='Gene').assign(x=lambda d:d['Drug/clinical candidates (n)']>0).groupby('Module')['x'].sum())
S13=m
print(S12['Associated with PTSD'].sum(),(S12['Drug/clinical candidates (n)']>0).sum(),S12['PTSD association score (MONDO_0005146)'].describe().round(3).to_dict())
print(S11['HPA blood cell specificity'].value_counts().head(5).to_dict()); print(S13)
fn=WORKDIR+'/results/PTSD_Supplementary_Tables.xlsx'
with pd.ExcelWriter(fn,engine='openpyxl',mode='a',if_sheet_exists='replace') as w:
    S11.to_excel(w,'S11_expression',index=False); S12.to_excel(w,'S12_disease_drug',index=False); S13.to_excel(w,'S13_module_summary',index=False)
wb=openpyxl.load_workbook(fn)
for ws in wb:
    for row in ws.iter_rows():
        for c in row: c.font=Font(name='Times New Roman',size=11,bold=c.row==1)
wb.save(fn)
print(wb.sheetnames)
