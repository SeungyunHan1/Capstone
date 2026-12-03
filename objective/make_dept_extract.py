# -*- coding: utf-8 -*-
"""전국대학별학과정보표준데이터(한국대학교육협의회, 공공데이터포털) 원본 CSV에서 지표②의 입력 파일을 만든다.
규칙: 학과코드(열 '학과코드명(7대계열)')의 첫 글자가 U(대학) 또는 C(전문대학)이고, 둘째·셋째 글자(대계열)가 04(공학) 또는 05(자연)인 행만
      남기고, 열 네 개(code, 학과명, 학위과정명, 관련직업명)를 원본 행 순서대로 적는다. 관련직업명은 자르지 않는다.
사용: python objective/make_dept_extract.py <원본 CSV 경로> [출력 CSV 경로]
      출력 경로를 생략하면 objective/dept_related_jobs_eng_nat.csv에 쓴다. --check를 붙이면 쓰지 않고 기존 파일과 같은지만 본다.
본 연구가 쓴 원본: 연도 2025, 데이터기준일자 2026-03-18, 50,000행(화면 내려받기 한도) × 25열, CP949."""
import sys, csv, hashlib
from pathlib import Path
args = [a for a in sys.argv[1:] if not a.startswith("--")]; check = "--check" in sys.argv
if not args: raise SystemExit(__doc__)
src = Path(args[0]); out = Path(args[1]) if len(args) > 1 else Path(__file__).resolve().parent / "dept_related_jobs_eng_nat.csv"
raw = src.read_bytes()
for enc in ("utf-8-sig", "cp949"):
    try: text = raw.decode(enc); break
    except UnicodeDecodeError: continue
else: raise SystemExit("원본 CSV의 글자 인코딩을 읽지 못했습니다(UTF-8, CP949가 아님).")
rows = list(csv.reader(text.splitlines(keepends=True))); head = rows[0]
need = {"code": "학과코드명(7대계열)", "학과명": "학과명", "학위과정명": "학위과정명", "관련직업명": "관련직업명"}
idx = {k: head.index(v) for k, v in need.items()}
keep = [[r[idx[k]] for k in need] for r in rows[1:] if len(r) == len(head) and r[idx["code"]][:1] in ("U", "C") and r[idx["code"]][1:3] in ("04", "05")]
lines = [",".join(need.keys())] + [",".join('"' + v.replace('"', '""') + '"' if any(c in v for c in ',"\n\r') else v for v in r) for r in keep]
data = ("﻿" + "\n".join(lines) + "\n").encode("utf-8")
print(f"원본 {len(rows) - 1:,}행 × {len(head)}열 → 추출 {len(keep):,}행, 학과코드 {len({r[0] for r in keep}):,}개, sha256 {hashlib.sha256(data).hexdigest()[:16]}")
if check:
    same = out.exists() and out.read_bytes() == data
    print("기존 파일과", "같음" if same else "다름:", out); sys.exit(0 if same else 1)
out.write_bytes(data); print("저장:", out)
