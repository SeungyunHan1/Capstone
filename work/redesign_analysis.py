from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import hashlib,json,argparse
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

ap=argparse.ArgumentParser();ap.add_argument('--data-root',type=Path,default=Path(__file__).resolve().parent.parent);args=ap.parse_args()
BASE=args.data_root;OUT=Path(__file__).resolve().parent
D={};frames=[];flows=[];hashes={}
for w in [5,6,7,8]:
 path=BASE/'upload'/f'KEEPⅡ_무료({w}차).zip';hashes[path.name]=hashlib.sha256(path.read_bytes()).hexdigest()
 with ZipFile(path) as z:d=pd.read_stata(BytesIO(z.read(next(n for n in z.namelist() if n.endswith('.dta')))),convert_categoricals=False).set_index('ID',verify_integrity=True)
 D[w]=d;y=w+16
 get=lambda suf:pd.to_numeric(d[f'Y{y}{suf}'],errors='coerce')
 major=d[f'Y{y}SB02004C_1'].astype(str);stem=major.str.match('^[UC]0[45]');grad=get('SY01001').between(3,6 if w<=5 else 7);emp=get('SH01001').eq(1)&get('SH01003').eq(1)
 eligible=stem&grad&emp;valid=get('SH02047').between(1,5)&get('SH02049').between(1,5)
 mask=eligible&valid
 a=pd.DataFrame(index=d.index[mask]);a['id']=a.index;a['wave']=w;a['year']=2000+y;a['major_group']=major[mask].str[1:3];a['female']=d.GENDER.eq(2)[mask].astype(int);a['uc']=major[mask].str.startswith('U').astype(int)
 a['h']=get('SH02047')[mask].map({1:'D',2:'D',3:'N',4:'P',5:'P'});a['v']=get('SH02049')[mask].map({1:'U',2:'U',3:'M',4:'O',5:'O'});a['s']=get('SH02048')[mask].map({1:'U',2:'U',3:'M',4:'O',5:'O'})
 a['state']=a.h+a.v;a['hours']=get('SH02031')[mask]
 pay39=get('SH02039');pay35=get('SH02035');a['income']=pay39.where(pay39.gt(0)).fillna(pay35.where(get('SH02033').eq(2)&pay35.gt(0)))[mask];a['fallback']=(~pay39.gt(0))[mask].astype(int)
 a['permanent']=get('SH02012')[mask].eq(1).astype(int);industry=get('SH02009C')[mask];a['manuf']=industry.floordiv(10).between(10,34).astype(float).where(industry.gt(0))
 a['weight']=d[next(c for c in d if c.lower()==f'y{y}_weight')][mask]
 a['gender_valid']=d.GENDER[mask].isin([1,2]);frames.append(a.reset_index(drop=True))
 flows.append({'wave':w,'respondents':len(d),'stem_major':int(stem.sum()),'stem_degree':int((stem&grad).sum()),'employees':int(eligible.sum()),'valid':len(a),'income_positive':int(a.income.gt(0).sum()),'reg_valid':int((a.income.gt(0)&a.hours.gt(0)&a.gender_valid).sum())})
P=pd.concat(frames,ignore_index=True);states=['PM','DM','NM','PO','DO','NO','PU','DU','NU'];result={'source_sha256':hashes,'protocol_sha256':hashlib.sha256((OUT/'redesign_protocol.md').read_bytes()).hexdigest(),'flow':flows,'panel':{'observations':len(P),'people':P.id.nunique(),'repeat_people':int(P.groupby('id').size().ge(2).sum()),'h_changers':int(P.groupby('id').h.nunique().gt(1).sum()),'v_changers':int(P.groupby('id').v.nunique().gt(1).sum())}}
result['state_counts']={str(w):a.state.value_counts().reindex(states,fill_value=0).to_dict() for w,a in P.groupby('wave')}
result['state_weighted8']={s:float(np.average(P.loc[P.wave.eq(8),'state'].eq(s),weights=P.loc[P.wave.eq(8),'weight'])) for s in states}
R=P.loc[P.income.gt(0)&P.hours.gt(0)&P.gender_valid].copy();R['lnhours']=np.log(R.hours);R['lnincome']=np.log(R.income)
result['income_descriptive']={s:{'n':len(a),'mean':a.income.mean(),'median':a.income.median(),'hours':a.hours.mean()} for s,a in R.groupby('state')}

def design(a,statecol='state',extra=False):
 lev=[s for s in sorted(a[statecol].unique()) if s!='PM']
 X=pd.DataFrame({s:a[statecol].eq(s).astype(float) for s in lev},index=a.index)
 X['lnhours']=a.lnhours
 for w in sorted(a.wave.unique())[1:]:X[f'wave{w}']=a.wave.eq(w).astype(float)
 if extra:
  for x in ['permanent','manuf','fallback']:X[x]=a[x].astype(float)
 return X

def model(a,fe=True,statecol='state',extra=False):
 a=a.copy()
 if extra:a=a.dropna(subset=['permanent','manuf','fallback'])
 if fe:a=a.loc[a.id.map(a.groupby('id').size()).ge(2)]
 X=design(a,statecol,extra);Y=a.lnincome
 if fe:
  X=X-X.groupby(a.id).transform('mean');Y=Y-Y.groupby(a.id).transform('mean')
  keep=X.abs().sum().gt(1e-10);X=X.loc[:,keep]
 else:
  X=sm.add_constant(X);X['female']=a.female;X['uc']=a.uc;X['natural']=a.major_group.eq('05').astype(float)
 n=len(a);g=a.id.nunique();k=np.linalg.matrix_rank(X)
 m=sm.OLS(Y,X).fit();scores=X.to_numpy()*m.resid.to_numpy()[:,None];sums=pd.DataFrame(scores).groupby(a.id.to_numpy()).sum().to_numpy()
 bread=np.linalg.pinv(X.to_numpy().T@X.to_numpy());cov0=bread@sums.T@sums@bread
 df=n-g-k if fe else n-k  # 잔차 자유도(정보용)
 assert df>0 and k==X.shape[1]
 # 정정(주 결과): 개인효과가 군집 안에 중첩되므로 흡수된 효과를 세지 않음. Cameron & Miller(2015) III.B, Stata xtreg·fixest 기본값과 같음
 cov=cov0*g/(g-1)*(n-1)/(n-k)
 # 원안(내부 규칙 원문): 흡수된 개인효과 자유도까지 차감. 결과 확인 후 정정했으므로 함께 보고
 cov_p=cov0*g/(g-1)*(n-1)/df
 def contrast(co,C=None):
  C=cov if C is None else C
  l=np.array([co.get(c,0) for c in X]);b=float(l@m.params);se=float(np.sqrt(l@C@l));p=float(2*stats.t.sf(abs(b/se),g-1));ci=[b-stats.t.ppf(.975,g-1)*se,b+stats.t.ppf(.975,g-1)*se]
  return {'coef':b,'se':se,'ci':ci,'p':p}
 CON={'DO_PM':{'DO':1},'DO_DM':{'DO':1,'DM':-1},'DO_PO':{'DO':1,'PO':-1},'excess_additive':{'DO':1,'DM':-1,'PO':-1}}
 terms={c:contrast({c:1}) for c in X}
 contrasts={name:contrast(co) for name,co in CON.items()}
 out_extra={}
 if fe:
  out_extra['protocol']={'terms':{c:contrast({c:1},cov_p) for c in X},'contrasts':{name:contrast(co,cov_p) for name,co in CON.items()}}
  out_extra['cov_correction']={'primary':'G/(G-1)*(N-1)/(N-k)','protocol':'G/(G-1)*(N-1)/(N-G-k)','primary_den':n-k,'protocol_den':df,'se_ratio_primary_to_protocol':float(np.sqrt(df/(n-k)))}
 return {**out_extra,'n':n,'people':g,'rank':k,'absorbed_df':g if fe else 0,'residual_df':df,'terms':terms,'contrasts':contrasts,'r2_within' if fe else 'r2':m.rsquared,'state_counts':a[statecol].value_counts().to_dict(),'state_changers':int(a.groupby('id')[statecol].nunique().gt(1).sum()),'do_switchers':int(a.assign(do=a[statecol].eq('DO')).groupby('id').do.nunique().gt(1).sum())}

main=model(R);result['fe']=main;result['pooled_all']=model(R,False)
repeat=R.id.map(R.groupby('id').size()).ge(2);result['pooled_repeat']=model(R.loc[repeat],False)
result['sensitivity']={};c=R.copy();c['state']=c.h.replace({'N':'D'})+c.v;result['sensitivity']['neutral_as_negative']=model(c)
c=R.loc[R.s.notna()].copy();c['state']=c.h+c.s;result['sensitivity']['skill_instead_education']=model(c)
result['sensitivity']['job_and_source_controls']=model(R,extra=True)
c=R.copy();c['income']=c.groupby('wave').income.transform(lambda s:s.clip(s.quantile(.01),s.quantile(.99)));c['lnincome']=np.log(c.income);result['sensitivity']['winsor']=model(c)

# Next-wave outcome keeps every eligible origin, irrespective of next-wave degree or employment.
T=[]
for w in [5,6,7]:
 a=P.loc[P.wave.eq(w)].copy();d=D[w+1].reindex(a.id);y=w+17
 state=np.repeat('unknown',len(a)).astype(object);present=a.id.isin(D[w+1].index).to_numpy();job=d[f'Y{y}SH01001'].to_numpy();emp=d[f'Y{y}SH01003'].to_numpy()
 state[~present]='nonresponse';state[present&(job==2)]='no_job';state[present&(job==1)&np.isin(emp,[2,3,4,5])]='other_work'
 e=present&(job==1)&(emp==1);state[e]='mismatch_missing'
 h=pd.Series(d[f'Y{y}SH02047'].to_numpy()).map({1:'D',2:'D',3:'N',4:'P',5:'P'});v=pd.Series(d[f'Y{y}SH02049'].to_numpy()).map({1:'U',2:'U',3:'M',4:'O',5:'O'})
 good=e&h.notna().to_numpy()&v.notna().to_numpy();state[good]=(h+v)[good]
 a['next_state']=state;a['no_job']=(state=='no_job').astype(int);a['known']=~np.isin(state,['nonresponse','unknown']);T.append(a)
T=pd.concat(T,ignore_index=True);result['transitions']={'n':len(T),'people':T.id.nunique(),'by_origin':pd.crosstab(T.state,T.next_state).to_dict(orient='index'),'by_wave':pd.crosstab(T.wave,T.next_state).to_dict(orient='index')}
c=T.loc[T.known&T.hours.gt(0)&T.gender_valid].copy();c['lnhours']=np.log(c.hours);X=sm.add_constant(design(c));X['female']=c.female;X['uc']=c.uc
m=sm.OLS(c.no_job,X).fit(cov_type='cluster',cov_kwds={'groups':c.id,'use_correction':True},use_t=True)
result['next_nojob_lpm']={'n':len(c),'people':c.id.nunique(),'events':int(c.no_job.sum()),'terms':{k:{'coef':float(m.params[k]),'se':float(m.bse[k]),'ci':m.conf_int().loc[k].tolist(),'p':float(m.pvalues[k])} for k in X},'pred_outside01':int(((m.fittedvalues<0)|(m.fittedvalues>1)).sum())}
result['missing_bounds']={}
for s,a in T.groupby('state'):
 n=len(a);ev=a.no_job.sum();mis=(~a.known).sum();result['missing_bounds'][s]={'n':n,'no_job':int(ev),'unknown':int(mis),'lower':ev/n,'upper':(ev+mis)/n,'respondent_rate':ev/a.known.sum()}
ps=[main['contrasts'][s]['p'] for s in ['DO_PM','DO_DM','DO_PO']]+[result['next_nojob_lpm']['terms']['DO']['p']]
result['primary_holm']=dict(zip(['H1_DO_PM','H2a_DO_DM','H2b_DO_PO','H3_nojob'],[{'p':p,'holm':q} for p,q in zip(ps,multipletests(ps,method='holm')[1])]))
ps0=[main['protocol']['contrasts'][s]['p'] for s in ['DO_PM','DO_DM','DO_PO']]+[result['next_nojob_lpm']['terms']['DO']['p']]
result['primary_holm_protocol']=dict(zip(['H1_DO_PM','H2a_DO_DM','H2b_DO_PO','H3_nojob'],[{'p':p,'holm':q} for p,q in zip(ps0,multipletests(ps0,method='holm')[1])]))

def clean(x):
 if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
 if isinstance(x,list):return [clean(v) for v in x]
 if isinstance(x,np.generic):return x.item()
 return x
(OUT/'redesign_results.json').write_text(json.dumps(clean(result),ensure_ascii=False,indent=2))
print(json.dumps(clean({k:result[k] for k in ['flow','panel','primary_holm','missing_bounds']}),ensure_ascii=False,indent=2))
print('FE contrasts',json.dumps(clean(main['contrasts']),indent=2));print('FE n',main['n'],main['people'],'DO switchers',main['do_switchers'])
