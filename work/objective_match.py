"""객관적 전공-직업 일치도(실현된 일치, realized matches) 보강 분석.
자료: 한국고용정보원 워크넷 KNOW '교육훈련 및 학력·전공분포'(2023-08-18 공개, 공공데이터포털) — 직업(KNOW 코드, 앞 4자리 = KECO 2018 세분류)별 종사자 전공 중계열 분포.
공개 자료의 전공 정보는 7개 대계열(인문·사회·교육·공학·자연·의학·예체능) 수준이다(중계열 머리글이 있으나 값은 대계열 첫 열에만 있음을 확인).
근로자의 전공 대계열(공학 04 / 자연 05)이 자신의 직업(KEEP 직업코드 KECO 4자리) 종사자 가운데 차지하는 비중을 '객관적 일치도 점수'로 정의하고,
50% 이상(과반)이면 일치(30%·70%는 민감도), 전체 평균 대비 특화비(비중 ÷ 전체 비중) ≥ 1도 대안 기준으로 둔다. 주관적 일치도와 비교하고, 객관적 기준으로 상태를 재구성해 H1을 재추정한다."""
import sys, json, argparse, zipfile, io, unicodedata, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
from zipfile import ZipFile
from io import BytesIO
here = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); ap.add_argument("--data-root", type=Path, default=here.parent); args = ap.parse_args()
src = (here / "redesign_analysis.py").read_text(encoding="utf-8"); cut = src.index("result['missing_bounds']={}")
sys.argv = ["x", "--data-root", str(args.data_root)]; g = {"__file__": str(here / "redesign_analysis.py"), "__name__": "x"}
exec(compile(src[:cut], "redesign_analysis", "exec"), g)
R, res = g["R"].copy(), g["result"]
ST = ["PM", "DM", "NM", "PO", "DO", "NO", "PU", "DU", "NU"]
# ── 근로자별 직업 코드(KECO4)·전공 중계열 ──
BASE = args.data_root; rows = []
for w in [5, 6, 7, 8]:
    y = w + 16
    with ZipFile(BASE / "upload" / f"KEEPⅡ_무료({w}차).zip") as z:
        d = pd.read_stata(BytesIO(z.read(next(n for n in z.namelist() if n.endswith(".dta")))), convert_categoricals=False, columns=["ID", f"Y{y}SH02010C", f"Y{y}SB02004C_1"]).set_index("ID")
    rows.append(pd.DataFrame({"id": d.index, "wave": w, "occ4": d[f"Y{y}SH02010C"].astype(str).str.strip().str.zfill(4), "mid": d[f"Y{y}SB02004C_1"].astype(str).str[1:3]}))
OC = pd.concat(rows); R = R.merge(OC, on=["id", "wave"], how="left")
# ── KNOW 전공 분포 → KECO4별 전공 비중 ──
z = zipfile.ZipFile(here.parent / "objective" / "KNOW_전공분포_20230818.zip")
tgt = [n for n in z.namelist() if "전공" in unicodedata.normalize("NFC", n.encode("cp437").decode("cp949", "ignore") if any(ord(c) > 127 for c in n) else n)][0]
K = pd.read_csv(io.BytesIO(z.read(tgt)), encoding="cp949"); K["keco4"] = K["KNOW직업코드"].astype(str).str.zfill(6).str[:4]
MAP = {"04": "공학-건축", "05": "자연-생물_화학"}   # 대계열 블록의 첫 열에 값이 들어 있음(공학·자연)
majcols = [c for c in K.columns if "-" in c and not c.startswith("학력")]
agg = K.groupby("keco4")[majcols].sum(); tot = agg.sum(axis=1); share = agg.div(tot, axis=0)
overall = agg.sum(axis=0) / agg.values.sum()
spec = share.div(overall, axis=1)
share.to_csv(here.parent / "objective" / "keco4_major_share.csv", encoding="utf-8-sig")
def lookup(occ, mid, tab):
    col = MAP.get(mid)
    if occ in tab.index and col in tab.columns: return float(tab.loc[occ, col])
    return np.nan
R["obj_share"] = [lookup(o, m, share) for o, m in zip(R.occ4, R.mid)]
R["obj_spec"] = [lookup(o, m, spec) for o, m in zip(R.occ4, R.mid)]
R["n_resp"] = R.occ4.map(tot)
out = {"source": "한국고용정보원 워크넷 KNOW 교육훈련 및 학력·전공분포(2023-08-18)", "keco4_covered": int(share.shape[0]), "mid_unmapped": sorted(set(R.mid) - set(MAP))}
cov = R.obj_share.notna(); out["coverage"] = {"analysis_obs": int(len(R)), "with_objective": int(cov.sum()), "share": float(cov.mean()),
                                               "reason_occ_not_in_know": int((~R.occ4.isin(share.index)).sum()), "reason_mid_unmapped": int((~R.mid.isin(MAP)).sum())}
out["obj_share_dist"] = R.obj_share.describe(percentiles=[.1, .25, .5, .75, .9]).round(4).to_dict()
# ── 주관적 일치도와의 비교 ──
Rc = R.loc[cov].copy()
for t in (0.30, 0.50, 0.70): Rc[f"m{int(t*100):02d}"] = (Rc.obj_share >= t).astype(int)
Rc["mspec"] = (Rc.obj_spec >= 1).astype(int)
ct = pd.crosstab(Rc.h, Rc.m50, normalize="index").round(3); out["crosstab_h_by_match50"] = {k: {str(c): float(v) for c, v in r.items()} for k, r in ct.iterrows()}
out["crosstab_counts"] = {k: {str(c): int(v) for c, v in r.items()} for k, r in pd.crosstab(Rc.h, Rc.m50).iterrows()}
out["mean_share_by_h"] = Rc.groupby("h").obj_share.mean().round(4).to_dict()
out["match_rate_by_threshold"] = {k: float(Rc[k].mean()) for k in ("m30", "m50", "m70", "mspec")}
def fe(df, statecol, states, ref):
    a = df.loc[df.id.map(df.groupby("id").size()).ge(2)].copy()
    X = pd.DataFrame({f"st_{s}": a[statecol].eq(s).astype(float) for s in states if s != ref}, index=a.index); X["lnhours"] = a.lnhours
    for w in sorted(a.wave.unique())[1:]: X[f"w{w}"] = a.wave.eq(w).astype(float)
    X = X.loc[:, X.std() > 0]; Xd = X - X.groupby(a.id).transform("mean"); yd = a.lnincome - a.lnincome.groupby(a.id).transform("mean")
    Xa = Xd.to_numpy(); n, G, k = len(a), a.id.nunique(), Xa.shape[1]
    B = np.linalg.pinv(Xa.T @ Xa); b = B @ Xa.T @ yd.to_numpy(); e = yd.to_numpy() - Xa @ b
    S = pd.DataFrame(Xa * e[:, None]).groupby(a.id.to_numpy()).sum().to_numpy(); V = B @ S.T @ S @ B * G / (G - 1) * (n - 1) / (n - k)
    cols = list(X.columns); o = {}
    for s in states:
        if s == ref or f"st_{s}" not in cols: continue
        i = cols.index(f"st_{s}"); se = float(np.sqrt(V[i, i])); c = float(b[i]); o[s] = {"coef": c, "se": se, "p": float(2 * stats.t.sf(abs(c / se), G - 1))}
    o["_n"] = int(n); o["_people"] = int(G); o["_changers"] = int(a.groupby("id")[statecol].nunique().gt(1).sum()); return o
S6 = ["XM", "XO", "XU", "YM", "YO", "YU"]   # X=객관적 일치, Y=객관적 불일치 × 교육수준 M/O/U
out["fe_objective"] = {}
for k, lab in (("m50", "비중 50% 이상"), ("m30", "비중 30% 이상"), ("m70", "비중 70% 이상"), ("mspec", "특화비 1 이상")):
    Rc["ost"] = np.where(Rc[k].eq(1), "X", "Y") + Rc.v
    r = fe(Rc, "ost", S6, "XM"); out["fe_objective"][k] = {"label": lab, "match_rate": float(Rc[k].mean()), "YO_vs_XM": r.get("YO"), "YM_vs_XM": r.get("YM"), "XO_vs_XM": r.get("XO"), "n": r["_n"], "people": r["_people"], "changers": r["_changers"]}
# 주관적 기준 H1을 객관적 일치도가 있는 동일 표본에서 재추정(비교 기준)
Rc["sst"] = Rc.h + Rc.v; r = fe(Rc, "sst", ST, "PM"); out["fe_subjective_same_sample"] = {"DO_vs_PM": r["DO"], "n": r["_n"], "people": r["_people"]}
# 두 기준 결합: 주관적 부정 & 객관적 불일치
Rc["both"] = np.where(Rc.h.eq("D") & Rc.m50.eq(0), "B", np.where(Rc.h.eq("P") & Rc.m50.eq(1), "A", "C")) + Rc.v
r = fe(Rc, "both", ["AM", "AO", "AU", "BM", "BO", "BU", "CM", "CO", "CU"], "AM"); out["fe_both"] = {"BO_vs_AM": r.get("BO"), "BM_vs_AM": r.get("BM"), "n": r["_n"], "people": r["_people"]}
(here / "objective_match.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print(json.dumps({k: out[k] for k in ("coverage", "mid_unmapped", "obj_share_dist", "mean_share_by_h", "match_rate_by_threshold", "crosstab_h_by_match50", "fe_subjective_same_sample")}, ensure_ascii=False, indent=1, default=float))
for k, v in out["fe_objective"].items(): print(k, v["label"], "YO−XM:", {a: round(b, 4) for a, b in v["YO_vs_XM"].items()} if v["YO_vs_XM"] else None, "| 변경자", v["changers"], "| n", v["n"])
print("both BO−AM:", {a: round(b, 4) for a, b in out["fe_both"]["BO_vs_AM"].items()} if out["fe_both"]["BO_vs_AM"] else None)

# ═══ 2부: 학과별 관련 직업(전국대학별학과정보표준데이터, 한국대학교육협의회)에 의한 객관적 일치도 ═══
import re, collections, xlrd
from openpyxl import load_workbook
OBJ = here.parent / "objective"
normj = lambda s: re.sub(r"[\s·ㆍ,/()\[\]\-&∙]|및", "", unicodedata.normalize("NFC", str(s)))
def core(s): return re.sub(r"(기술자및연구원|기술자|연구원|개발자|전문가|관리자|사무원|운영자|설계사|분석가|시험원|프로그래머)+$", "", normj(s))
# 사전: KECO 2018 세분류명(코드북) + KNOW 세세분류 직업명 → KECO4
cbz = zipfile.ZipFile(next((BASE / "upload").parent.glob("**/KEEP*코드북*.zip"), OBJ / "keep2_codebook.zip")) if False else None
keco = {}
cb = OBJ / "keco2018_names.csv"
if cb.exists():
    for _, r in pd.read_csv(cb, dtype=str).iterrows(): keco[r["code"]] = r["name"]
dic = collections.defaultdict(set)
for c, nm in keco.items(): dic[core(nm)].add(c)
kcls = [n for n in z.namelist() if "세세분류" in unicodedata.normalize("NFC", n.encode("cp437").decode("cp949", "ignore") if any(ord(ch) > 127 for ch in n) else n)][0]
KC = pd.read_csv(io.BytesIO(z.read(kcls)), encoding="cp949")
KC["keco4"] = (KC.KNOW직업대분류.astype(str) + KC.KNOW직업중분류.astype(str) + KC.KNOW직업소분류.astype(str) + KC.KNOW직업세분류.astype(str)).str.zfill(4)
for _, r in KC.iterrows(): dic[core(r.KNOW직업명)].add(r.keco4)
dic = {k: v for k, v in dic.items() if len(k) >= 2}
GENERIC = {"공무원", "연구원", "교수", "공학교수", "기업체연구원기술직", "교사", "창업", "대학원진학", "기술직", "사무원", "연구개발", "교육자", "기업체연구원", "대학교수", "이공학계열교수", "정부기관국영기업체", "기업체"}
# 수동 동의어: 관련직업명의 핵심어 → KECO 세분류명(이름으로 지정; 코드는 이름 사전에서 찾음)
SYN = {"시스템엔지니어": ["컴퓨터시스템 전문가", "네트워크 시스템 개발자"], "반도체장비": ["전자공학 기술자 및 연구원", "전기·전자공학 시험원"], "컴퓨터공학": ["컴퓨터 하드웨어 기술자 및 연구원", "컴퓨터시스템 전문가"],
       "웹프로그래머": ["웹 개발자"], "웹디자인": ["웹 개발자"], "식품": ["식품공학 기술자 및 연구원"], "정보보호": ["정보보안 전문가"], "정보보안": ["정보보안 전문가"], "앱개발": ["응용 소프트웨어 개발자"], "모바일": ["응용 소프트웨어 개발자"],
       "게임": ["응용 소프트웨어 개발자"], "임베디드": ["시스템 소프트웨어 개발자"], "전자제품": ["전자공학 기술자 및 연구원"], "건축설계": ["건축가", "건축공학 기술자"], "자동화시스템": ["로봇공학 기술자 및 연구원", "기계공학 기술자 및 연구원"],
       "바이오": ["생명과학 연구원"], "생명공학": ["생명과학 연구원"], "생물": ["생명과학 연구원"], "의약품": ["생명과학 연구원"], "메카트로닉스": ["로봇공학 기술자 및 연구원", "기계공학 기술자 및 연구원"], "로봇": ["로봇공학 기술자 및 연구원"],
       "데이터베이스": ["데이터 전문가"], "빅데이터": ["데이터 전문가"], "데이터": ["데이터 전문가"], "인공지능": ["데이터 전문가", "시스템 소프트웨어 개발자"], "네트워크": ["네트워크 시스템 개발자"], "정보시스템": ["정보시스템 운영자"],
       "품질관리": ["생산·품질 사무원", "제조·생산 관리자"], "생산관리": ["제조·생산 관리자"], "전기기사": ["전기공학 기술자 및 연구원"], "전자기사": ["전자공학 기술자 및 연구원"], "안전": ["산업 안전원 및 위험 관리원"],
       "조리사": ["한식 조리사", "양식 조리사", "중식 조리사", "일식 조리사", "기타 조리사"], "자동차정비": ["자동차 정비원"], "환경": ["환경공학 기술자 및 연구원"], "에너지": ["가스·에너지공학 기술자 및 연구원"], "신소재": ["금속·재료공학 기술자 및 연구원"],
       "재료": ["금속·재료공학 기술자 및 연구원"], "화학": ["화학공학 기술자 및 연구원"], "통신": ["통신공학 기술자 및 연구원"], "토목": ["토목공학 기술자 및 연구원", "토목공학 기술자"], "건축": ["건축공학 기술자"], "측량": ["측량·지리정보 전문가"], "도시": ["도시·교통 전문가"],
       "항공": ["항공기 정비원"], "선박": ["선박 정비원"], "조선": ["선박 정비원"], "기계설계": ["기계공학 기술자 및 연구원"], "제도": ["제도사"], "섬유": ["섬유공학 기술자 및 연구원"], "원예": ["농림·어업 관련 종사자"], "농업": ["농림·어업 관련 종사자"], "반도체": ["전자공학 기술자 및 연구원"], "시스템운영": ["정보시스템 운영자"], "웹마스터": ["웹 운영자"], "나노": ["금속·재료공학 기술자 및 연구원"], "조리연구": ["주방장 및 요리 연구가"], "앱": ["응용 소프트웨어 개발자"], "소프트웨어": ["응용 소프트웨어 개발자", "시스템 소프트웨어 개발자"], "프로그래머": ["응용 소프트웨어 개발자", "시스템 소프트웨어 개발자"]}
name2code = collections.defaultdict(set)
for c, nm in keco.items(): name2code[normj(nm)].add(c)
def syn_codes(key): return set().union(*[name2code.get(normj(x), set()) for x in SYN[key]])
GEN_PAT = re.compile(r"공무원|교수|회사|기업체|연구소|진학|공기업|공공기관")
# 수작업 검증에서 확인된 오대응의 수정 규칙(이름 → KECO 세분류명)
OVERRIDE = {"네트워크프로그래머": ["네트워크 시스템 개발자"]}
def lookup(name):
    n = normj(name); c = core(name)
    if name.strip() in OVERRIDE: return set().union(*[name2code.get(normj(x), set()) for x in OVERRIDE[name.strip()]]), "override"
    if not c or n in GENERIC or c in GENERIC or GEN_PAT.search(n): return set(), "generic"
    if c in dic: return set(dic[c]), "exact"
    hits = set()
    for key in sorted(SYN, key=len, reverse=True):
        if normj(key) in n: hits |= syn_codes(key)
    if hits: return hits, "synonym"
    cands = [(len(k), k) for k in dic if len(k) >= 3 and (k in c or (c in k and len(c) >= 3))]
    if not cands: return set(), "none"
    L = max(l for l, _ in cands); return set().union(*[dic[k] for l, k in cands if l == L]), "contain"
E = pd.read_csv(OBJ / "dept_related_jobs_eng_nat.csv", dtype=str).fillna("")
jobs = collections.Counter(j.strip() for s in E.관련직업명 for j in s.split("+") if j.strip())
jm, how = {}, collections.Counter()
for nm, cnt in jobs.items():
    codes, h = lookup(nm); jm[nm] = sorted(codes); how[h] += cnt
tot = sum(how.values()); out["dept_jobs"] = {"unique_job_names": len(jobs), "mapping_share_weighted": {k: float(v / tot) for k, v in how.items()},
                                           "unmatched_top": [(nm, c) for nm, c in jobs.most_common() if not jm[nm] and normj(nm) not in GENERIC][:15],
                                           "examples": {nm: jm[nm][:4] for nm, _ in jobs.most_common(12)}}
json.dump({"map": jm, "generic": sorted(GENERIC)}, open(OBJ / "related_job_to_keco4.json", "w", encoding="utf-8"), ensure_ascii=False)
# 학과코드 → KECO4 집합(정확 학과; 없으면 소계열 합집합)
dept, subf = collections.defaultdict(set), collections.defaultdict(set)
for _, r in E.iterrows():
    cs = set().union(*[set(jm[j.strip()]) for j in r.관련직업명.split("+") if j.strip() and jm.get(j.strip())]) if r.관련직업명 else set()
    dept[r.code] |= cs; subf[r.code[:7]] |= cs
rows = []
for w in [5, 6, 7, 8]:
    y = w + 16
    with ZipFile(BASE / "upload" / f"KEEPⅡ_무료({w}차).zip") as zz:
        d = pd.read_stata(BytesIO(zz.read(next(n for n in zz.namelist() if n.endswith(".dta")))), convert_categoricals=False, columns=["ID", f"Y{y}SB02004C_1"]).set_index("ID")
    rows.append(pd.DataFrame({"id": d.index, "wave": w, "major_code": d[f"Y{y}SB02004C_1"].astype(str).str.strip()}))
R2 = R.merge(pd.concat(rows), on=["id", "wave"], how="left")
R2["in_dept"] = R2.major_code.isin(dept.keys())
R2["jobset"] = [dept[m] if m in dept and dept[m] else subf.get(m[:7], set()) for m in R2.major_code]
R2["jobset3"] = [{c[:3] for c in s} for s in R2.jobset]
R2["has_set"] = R2.jobset.map(len).gt(0)
R2["obj2_match4"] = [int(o in s) for o, s in zip(R2.occ4, R2.jobset)]
R2["obj2_match3"] = [int(o[:3] in s) for o, s in zip(R2.occ4, R2.jobset3)]
# 직업 코드가 세분류까지 부여되지 않은 관측(상위 분류 코드에 0을 채운 값, 미분류 9999, 무응답)은 판정할 수 없으므로 결측으로 둔다.
# 소분류 판정: 앞 세 자리가 한국고용직업분류 2018의 소분류일 때만. 세분류 판정: 네 자리가 세분류 목록에 있을 때만.
_K4 = set(pd.read_csv(OBJ / "keco2018_names.csv", dtype=str).iloc[:, 0].str.zfill(4)); _K3 = {c[:3] for c in _K4}
R2["occ_ok3"] = R2.occ4.str[:3].isin(_K3); R2["occ_ok4"] = R2.occ4.isin(_K4)
cov2 = R2.has_set & R2.occ_ok3
R2.loc[~cov2, "obj2_match3"] = np.nan; R2.loc[~(R2.has_set & R2.occ_ok4), "obj2_match4"] = np.nan
out["occ_level"] = {"analysis_obs": int(len(R2)), "valid_detail": int(R2.occ_ok4.sum()), "minor_only": int((R2.occ_ok3 & ~R2.occ_ok4).sum()), "undetermined": int((~R2.occ_ok3).sum()),
                    "judged_minor": int(cov2.sum()), "judged_detail": int((R2.has_set & R2.occ_ok4).sum())}
out["coverage2"] = {"analysis_obs": int(len(R2)), "major_in_dept_exact": float(R2.in_dept.mean()), "with_jobset": int(cov2.sum()), "share": float(cov2.mean()),
                     "mean_setsize4": float(R2.loc[cov2].jobset.map(len).mean())}
Q = R2.loc[cov2].copy(); Q["obj2_match3"] = Q.obj2_match3.astype(int)
Q4 = Q.loc[Q.obj2_match4.notna()].copy(); Q4["obj2_match4"] = Q4.obj2_match4.astype(int)   # 세분류 판정이 가능한 관측
out["match_rate2"] = {"세분류(4자리)": float(Q4.obj2_match4.mean()), "소분류(3자리)": float(Q.obj2_match3.mean())}
out["crosstab2_h_by_match3"] = {k: {str(c): float(v) for c, v in r.items()} for k, r in pd.crosstab(Q.h, Q.obj2_match3, normalize="index").round(3).iterrows()}
out["crosstab2_counts3"] = {k: {str(c): int(v) for c, v in r.items()} for k, r in pd.crosstab(Q.h, Q.obj2_match3).iterrows()}
out["crosstab2_h_by_match4"] = {k: {str(c): float(v) for c, v in r.items()} for k, r in pd.crosstab(Q4.h, Q4.obj2_match4, normalize="index").round(3).iterrows()}
out["fe_objective2"] = {}
for k, lab, D_ in (("obj2_match3", "관련 직업 소분류(3자리) 일치", Q), ("obj2_match4", "관련 직업 세분류(4자리) 일치", Q4)):
    D_["ost"] = np.where(D_[k].eq(1), "X", "Y") + D_.v
    r = fe(D_, "ost", S6, "XM"); out["fe_objective2"][k] = {"label": lab, "match_rate": float(D_[k].mean()), "YO_vs_XM": r.get("YO"), "YM_vs_XM": r.get("YM"), "XO_vs_XM": r.get("XO"), "n": r["_n"], "people": r["_people"], "changers": r["_changers"]}
Q["sst"] = Q.h + Q.v; r = fe(Q, "sst", ST, "PM"); out["fe_subjective_same_sample2"] = {"DO_vs_PM": r["DO"], "n": r["_n"], "people": r["_people"]}
# 두 객관 지표의 일치
both = R2.loc[cov2 & R2.obj_share.notna()]
out["agreement_obj1_obj2"] = {"n": int(len(both)), "share_agree": float(((both.obj_share >= 0.5).astype(int) == both.obj2_match3).mean())}
R2[["id", "wave", "obj_share", "obj2_match3", "obj2_match4"]].to_csv(here / "objective_flags.csv", index=False)   # 관측별 플래그(개인 단위 파생자료, 패키지 배포 제외)
(here / "objective_match.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print("\n[2부] 직업명 대응(빈도가중):", {k: round(v, 3) for k, v in out["dept_jobs"]["mapping_share_weighted"].items()})
print("미대응 상위:", out["dept_jobs"]["unmatched_top"][:10]); print("대응 예:", out["dept_jobs"]["examples"])
print("coverage2:", out["coverage2"]); print("일치율:", out["match_rate2"]); print("교차(주관 h × 소분류 일치):", out["crosstab2_h_by_match3"])
for k, v in out["fe_objective2"].items(): print(v["label"], "YO−XM", {a: round(b, 4) for a, b in v["YO_vs_XM"].items()}, "XO−XM", round(v["XO_vs_XM"]["coef"], 3), "YM−XM", round(v["YM_vs_XM"]["coef"], 3), "| 변경자", v["changers"], "n", v["n"])
print("같은 표본 주관 H1:", {a: round(b, 4) for a, b in out["fe_subjective_same_sample2"]["DO_vs_PM"].items()}, "| 두 객관 지표 일치율:", round(out["agreement_obj1_obj2"]["share_agree"], 3))

# ═══ 3부: 재심사 반영 — 직접 대비, κ, 연결 방식별 비교, 대응 규칙 검증, 매칭 집단 비교, 직업 이동 ═══
def fe_full(df, statecol, states, ref, extra_dummies=None):
    """상태 계수와 공분산을 반환(직접 대비용). extra_dummies: 시간가변 통제 더미 열 이름 목록"""
    a = df.loc[df.id.map(df.groupby("id").size()).ge(2)].copy()
    X = pd.DataFrame({f"st_{s}": a[statecol].eq(s).astype(float) for s in states if s != ref}, index=a.index); X["lnhours"] = a.lnhours
    for w in sorted(a.wave.unique())[1:]: X[f"w{w}"] = a.wave.eq(w).astype(float)
    if extra_dummies is not None:
        for col in extra_dummies: X[col] = a[col].astype(float)
    X = X.loc[:, X.std() > 0]; Xd = X - X.groupby(a.id).transform("mean"); yd = a.lnincome - a.lnincome.groupby(a.id).transform("mean")
    Xa = Xd.to_numpy(); n, G, k = len(a), a.id.nunique(), Xa.shape[1]
    B = np.linalg.pinv(Xa.T @ Xa); b = B @ Xa.T @ yd.to_numpy(); e = yd.to_numpy() - Xa @ b
    S = pd.DataFrame(Xa * e[:, None]).groupby(a.id.to_numpy()).sum().to_numpy(); V = B @ S.T @ S @ B * G / (G - 1) * (n - 1) / (n - k)
    cols = list(X.columns)
    def con(w):
        l = np.array([w.get(c, 0.0) for c in cols]); c_ = float(l @ b); se = float(np.sqrt(l @ V @ l)); t = c_ / se
        return {"coef": c_, "se": se, "ci": [c_ - stats.t.ppf(.975, G - 1) * se, c_ + stats.t.ppf(.975, G - 1) * se], "p": float(2 * stats.t.sf(abs(t), G - 1))}
    return con, {"n": int(n), "people": int(G), "changers": int(a.groupby("id")[statecol].nunique().gt(1).sum())}
out["direct_contrasts"] = {}
for key, dfq, col, lab in (("m50", Rc, "m50", "지표① 비중 50%"), ("obj2_match3", Q, "obj2_match3", "지표② 소분류"), ("obj2_match4", Q4, "obj2_match4", "지표② 세분류")):
    dfq["ost"] = np.where(dfq[col].eq(1), "X", "Y") + dfq.v
    con, info = fe_full(dfq, "ost", S6, "XM")
    out["direct_contrasts"][key] = {"label": lab, "YO_vs_XM": con({"st_YO": 1}), "YO_minus_XO": con({"st_YO": 1, "st_XO": -1}), "YO_minus_YM": con({"st_YO": 1, "st_YM": -1}), **info}
# 주관 기준 H2a·H2b(참고, 같은 표본)
Q["sst"] = Q.h + Q.v; con, info = fe_full(Q, "sst", ST, "PM")
out["direct_contrasts"]["subjective"] = {"label": "주관 기준(참고)", "DO_vs_PM": con({"st_DO": 1}), "DO_minus_DM": con({"st_DO": 1, "st_DM": -1}), "DO_minus_PO": con({"st_DO": 1, "st_PO": -1}), **info}
# 두 객관 지표의 2×2와 κ(공통 표본)
B2 = R2.loc[cov2 & R2.obj_share.notna()].copy(); B2["o1"] = (B2.obj_share >= 0.5).astype(int); B2["obj2_match3"] = B2.obj2_match3.astype(int)
ct = pd.crosstab(B2.o1, B2.obj2_match3); po = float((B2.o1 == B2.obj2_match3).mean()); p1, p2 = float(B2.o1.mean()), float(B2.obj2_match3.mean()); pe = p1 * p2 + (1 - p1) * (1 - p2)
out["kappa"] = {"n": int(len(B2)), "table": {f"지표①={i}": {f"지표②={j}": int(ct.loc[i, j]) for j in ct.columns} for i in ct.index}, "agree": po, "expected": float(pe), "kappa": float((po - pe) / (1 - pe))}
# 학과 정확 연결 vs 소계열 보완
out["link_groups"] = {}
for g_, lab in ((True, "학과코드 정확 연결"), (False, "소계열 합집합 보완")):
    sub = Q.loc[Q.in_dept.eq(g_)].copy(); sub["ost"] = np.where(sub.obj2_match3.eq(1), "X", "Y") + sub.v
    con, info = fe_full(sub, "ost", S6, "XM")
    out["link_groups"][lab] = {"obs": int(len(sub)), "match_rate3": float(sub.obj2_match3.mean()), "mean_setsize": float(sub.jobset.map(len).mean()), "YO_vs_XM": con({"st_YO": 1}), **info}
# 대응 규칙별 사례
rule_ex = collections.defaultdict(list)
for nm, cnt in jobs.most_common():
    codes, h = lookup(nm)
    if len(rule_ex[h]) < 6: rule_ex[h].append({"name": nm, "freq": cnt, "codes": sorted(codes)[:3], "keco": [keco.get(c, "") for c in sorted(codes)[:3]]})
out["rule_examples"] = rule_ex
# 수작업 검증 표본: 대응된 이름 중 빈도 상위 30건(연구자 판정은 별도 JSON)
mapped_top = [(nm, cnt, lookup(nm)[1], jm[nm][:3], [keco.get(c, "") for c in jm[nm][:3]]) for nm, cnt in jobs.most_common(60) if jm[nm]][:30]
out["manual_check_sample"] = [{"name": a, "freq": b, "rule": c, "codes": d, "keco": e} for a, b, c, d, e in mapped_top]
# 지표① 매칭 성공/실패 집단 비교
Rm = R.assign(matched=R.obj_share.notna())
out["match_group_compare"] = {str(k): {"obs": int(len(g)), "mean_income": float(g.income.mean()), "do_share": float(g.state.eq("DO").mean()), "manuf_share": float(g.manuf.mean()), "female_share": float(g.female.mean()), "top_occ": g.occ4.value_counts().head(3).to_dict()} for k, g in Rm.groupby("matched")}
# 상태 변화와 직업 이동의 동반 관계(고정효과 표본, 연속 차수)
A2 = R2.loc[R2.id.map(R2.groupby("id").size()).ge(2)].sort_values(["id", "wave"]).copy()
A2["prev_state"] = A2.groupby("id").state.shift(1); A2["prev_occ"] = A2.groupby("id").occ4.shift(1); A2["prev_wave"] = A2.groupby("id").wave.shift(1); A2["prev_o2"] = A2.groupby("id").obj2_match3.shift(1)
pairs = A2.loc[A2.prev_wave.eq(A2.wave - 1)].copy(); pairs["occ_change3"] = pairs.occ4.str[:3] != pairs.prev_occ.str[:3]
do_pairs = pairs.loc[(pairs.state.eq("DO")) != (pairs.prev_state.eq("DO"))]
_o2ok = pairs.obj2_match3.notna() & pairs.prev_o2.notna()   # 지표② 판정이 두 시점 모두 있는 쌍
out["occ_mobility"] = {"pairs": int(len(pairs)), "occ_change_share_all": float(pairs.occ_change3.mean()), "do_change_pairs": int(len(do_pairs)), "occ_change_share_do_change": float(do_pairs.occ_change3.mean()),
                       "state_change_pairs": int((pairs.state != pairs.prev_state).sum()), "occ_change_share_state_change": float(pairs.loc[pairs.state != pairs.prev_state].occ_change3.mean()),
                       "obj2_change_pairs": int((_o2ok & (pairs.obj2_match3 != pairs.prev_o2)).sum()), "occ_change_share_obj2_change": float(pairs.loc[_o2ok & (pairs.obj2_match3 != pairs.prev_o2)].occ_change3.mean())}
# 직업 대분류 더미 통제 민감도
for name_, dfq, col, states_, ref_, keyc in (("subjective", R2, None, ST, "PM", "DO"), ("obj2_match3", Q, "obj2_match3", S6, "XM", "YO")):
    dq = dfq.copy(); dq["occ1"] = dq.occ4.str[0]
    if col: dq["ost"] = np.where(dq[col].eq(1), "X", "Y") + dq.v
    dums = [f"occ_{d}" for d in sorted(dq.occ1.unique())]
    for d in sorted(dq.occ1.unique()): dq[f"occ_{d}"] = dq.occ1.eq(d).astype(float)
    con, info = fe_full(dq, "state" if not col else "ost", states_, ref_, extra_dummies=dums[1:])
    out.setdefault("occ_control", {})[name_] = {"contrast": con({f"st_{keyc}": 1}), **info}
# 고신뢰 대응(정확 일치·동의어만, 포함 관계 제외)으로 지표②를 다시 만든 추정
jm_hi = {nm: (jm[nm] if lookup(nm)[1] in ("exact", "synonym") else []) for nm in jm}
dept_hi, subf_hi = collections.defaultdict(set), collections.defaultdict(set)
for _, r in E.iterrows():
    cs = set().union(*[set(jm_hi[j.strip()]) for j in r.관련직업명.split("+") if j.strip() and jm_hi.get(j.strip())]) if r.관련직업명 else set()
    dept_hi[r.code] |= cs; subf_hi[r.code[:7]] |= cs
Qh = R2.copy(); Qh["jobset"] = [dept_hi[m] if m in dept_hi and dept_hi[m] else subf_hi.get(m[:7], set()) for m in Qh.major_code]
Qh = Qh.loc[Qh.jobset.map(len).gt(0) & Qh.occ_ok3].copy(); Qh["m3"] = [int(o[:3] in {c[:3] for c in s_}) for o, s_ in zip(Qh.occ4, Qh.jobset)]
Qh["ost"] = np.where(Qh.m3.eq(1), "X", "Y") + Qh.v; con, info = fe_full(Qh, "ost", S6, "XM")
out["high_confidence_mapping"] = {"obs_with_set": int(len(Qh)), "match_rate3": float(Qh.m3.mean()), "YO_vs_XM": con({"st_YO": 1}), "YO_minus_XO": con({"st_YO": 1, "st_XO": -1}), **info}
(here / "objective_match.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
print("고신뢰 대응:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out["high_confidence_mapping"].items() if k not in ("YO_vs_XM", "YO_minus_XO")}, {k: round(out["high_confidence_mapping"][k]["coef"], 4) for k in ("YO_vs_XM", "YO_minus_XO")}, "p", round(out["high_confidence_mapping"]["YO_vs_XM"]["p"], 4))
print("\n[3부] 직접 대비:"); [print(" ", v["label"], {k2: (round(v[k2]["coef"], 3), round(v[k2]["p"], 3)) for k2 in ("YO_minus_XO", "YO_minus_YM")}) for k, v in out["direct_contrasts"].items() if k != "subjective"]
print("  주관(참고):", {k2: (round(out["direct_contrasts"]["subjective"][k2]["coef"], 3), round(out["direct_contrasts"]["subjective"][k2]["p"], 3)) for k2 in ("DO_minus_DM", "DO_minus_PO")})
print("κ:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out["kappa"].items()})
print("연결 집단:", {k: (v["obs"], round(v["match_rate3"], 3), round(v["mean_setsize"], 1), round(v["YO_vs_XM"]["coef"], 3), round(v["YO_vs_XM"]["p"], 3)) for k, v in out["link_groups"].items()})
print("매칭 집단 비교:", out["match_group_compare"]); print("직업 이동:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out["occ_mobility"].items()})
print("직업 대분류 통제:", {k: (round(v["contrast"]["coef"], 3), round(v["contrast"]["p"], 3)) for k, v in out["occ_control"].items()})
print("수작업 검증 표본:"); [print("  ", d["name"], d["rule"], d["codes"], [x[:12] for x in d["keco"]]) for d in out["manual_check_sample"]]
