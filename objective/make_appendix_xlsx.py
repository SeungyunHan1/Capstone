# -*- coding: utf-8 -*-
"""부록파일_학과-직업_대응표.xlsx를 다시 만든다(보고서 부록 머리말이 말하는 '학과–직업 대응표 전체').
입력: objective/related_job_to_keco4.json(work/objective_match.py가 만듦), keco2018_names.csv, manual_check_judgments.json,
      KNOW_전공분포_20230818.zip, 그리고 work/objective_match.py의 대응 규칙 부분(수작업 규칙과 규칙 적용 함수를 코드에서 그대로 읽는다. 원자료는 필요 없다)
사용: python objective/make_appendix_xlsx.py   (objective_match.py를 실행한 뒤)"""
import json, csv, zipfile, io, unicodedata, collections
from pathlib import Path
import numpy as np, pandas as pd
import openpyxl
from openpyxl.styles import Font, Alignment
H = Path(__file__).resolve().parent; WORK = H.parent / "work"
J = json.load(open(H / "related_job_to_keco4.json", encoding="utf-8")); MJ = json.load(open(H / "manual_check_judgments.json", encoding="utf-8"))
K = {r[0].zfill(4): r[1] for r in list(csv.reader(open(H / "keco2018_names.csv", encoding="utf-8-sig")))[1:]}
mp = J["map"]; mapped = sorted(n for n, c in mp.items() if c); unmapped = sorted(n for n, c in mp.items() if not c)

# 대응 규칙을 분석 코드에서 그대로 가져온다(규칙을 두 곳에 적지 않기 위해). 가져온 규칙으로 다시 대응시킨 결과가 JSON과 같은지 확인한다.
src = (WORK / "objective_match.py").read_text(encoding="utf-8")
a, b = src.index("# ═══ 2부"), src.index('E = pd.read_csv(OBJ / "dept_related_jobs_eng_nat.csv"')
g = {"here": WORK, "BASE": H.parent, "z": zipfile.ZipFile(H / "KNOW_전공분포_20230818.zip"), "unicodedata": unicodedata, "zipfile": zipfile, "io": io, "pd": pd, "np": np, "__name__": "appendix"}
exec(compile(src[a:b], "objective_match.py(대응 규칙)", "exec"), g)
lookup, SYN, OVERRIDE, GENERIC, GEN_PAT, normj = g["lookup"], g["SYN"], g["OVERRIDE"], g["GENERIC"], g["GEN_PAT"], g["normj"]
rule = {}
for n, codes in mp.items():
    c, h = lookup(n); assert sorted(c) == codes, f"대응 결과가 JSON과 다름: {n}"; rule[n] = h
assert sorted(GENERIC) == J["generic"]
LAB = {"exact": "정확 일치", "synonym": "수작업 동의어·핵심어 규칙", "contain": "포함 관계", "override": "수작업 수정 규칙", "generic": "제외(직업이 특정되지 않는 이름)", "none": "미대응"}
cnt = collections.Counter(rule.values())
codes_of = lambda names: sorted(set().union(*[g["name2code"].get(normj(x), set()) for x in names]))
inert = [k for k, v in SYN.items() if not codes_of(v)]   # 가리키는 세분류명이 직업분류에 없어 코드가 붙지 않는 규칙

wb = openpyxl.Workbook(); ws = wb.active; ws.title = "설명"
rows = [("항목", "내용"),
        ("자료", "한국대학교육협의회 전국대학별학과정보표준데이터(데이터 기준일 2026. 3. 18.)의 공학·자연계열 학과별 관련 직업명을 한국고용직업분류(KECO) 2018 세분류(4자리) 코드에 대응시킨 표"),
        ("대응 규칙", "정확 일치, 수작업 동의어·핵심어 규칙, 포함 관계, 수작업 수정 규칙의 네 가지로 대응. 직업이 특정되지 않는 이름(공무원, 연구원 등)은 제외"),
        ("규칙의 적용 순서", "① 수작업 수정 규칙에 있는 이름은 그 규칙대로 대응 ② 직업이 특정되지 않는 이름은 제외 ③ 이름을 정규화(공백·기호 제거, 끝의 ‘기술자’·‘연구원’ 같은 말 제거)한 뒤 직업분류의 직업명과 정확히 일치하면 그 코드 "
                             "④ 이름에 수작업 동의어·핵심어 규칙의 말이 들어 있으면 그 규칙의 세분류(여러 규칙에 걸리면 합집합) ⑤ 직업분류의 직업명과 서로 포함 관계이면 가장 긴 이름의 코드. 어느 것에도 해당하지 않으면 미대응"),
        ("대응 결과", f"직업명 {len(mp):,}개 가운데 {len(mapped):,}개 대응, {len(unmapped):,}개 미대응"),
        ("규칙별 직업명 수", " / ".join(f"{LAB[k]} {cnt[k]:,}" for k in ("exact", "synonym", "contain", "override", "generic", "none")) + ". 직업명 종류의 수이며, 학과에 나오는 빈도로 가중한 비중은 보고서 부표 15에 있다"),
        ("수작업 규칙", f"‘수작업_대응_규칙’ 시트에 동의어·핵심어 규칙 {len(SYN)}개와 수정 규칙 {len(OVERRIDE)}개 전부. 규칙의 원본은 work/objective_match.py의 SYN과 OVERRIDE이고 이 파일은 거기서 읽어 만든다"
                        + (f". 이 가운데 {len(inert)}개({', '.join(inert)})는 가리키는 세분류명이 한국고용직업분류 2018의 세분류명 목록에 없어 코드가 붙지 않는다(효과 없는 규칙). 분석 결과를 바꾸지 않으려고 규칙은 그대로 두었다" if inert else "")),
        ("제외 규칙", f"‘제외한_일반명’ 시트의 이름 {len(GENERIC)}개와 정확히 같거나, 이름에 다음 말이 들어 있으면 제외: " + GEN_PAT.pattern.replace("|", ", ")),
        ("수작업 검토", f"빈도 상위 30개를 포함한 {len(MJ)}개 직업명을 KECO 세분류명과 대조(무작위 표본이 아니며 전체 정확도의 추정치가 아님)"),
        ("이용상 주의", "학과정보는 2025년 기준이고 분석 대상은 2021~2024년 조사이므로 측정 시점 차이에 따른 분류 오차 가능성이 있다. 보고서 3.4.6절과 부표 15 참조")]
for r in rows: ws.append(r)
ws.column_dimensions["A"].width = 18; ws.column_dimensions["B"].width = 110
w2 = wb.create_sheet("직업명_코드_대응표"); w2.append(("관련 직업명(학과정보 원문)", "대응 여부", "KECO 2018 세분류 코드", "세분류명", "적용 규칙"))
for n in mapped: w2.append((n, "대응", ", ".join(mp[n]), " / ".join(K.get(c, "") for c in mp[n]), LAB[rule[n]]))
for n in unmapped: w2.append((n, "미대응(제외)", None, None, LAB[rule[n]]))
for col, wd in zip("ABCDE", (34, 16, 26, 60, 30)): w2.column_dimensions[col].width = wd
w5 = wb.create_sheet("수작업_대응_규칙"); w5.append(("구분", "관련 직업명에 들어 있는 말", "대응시킨 KECO 세분류명", "세분류 코드", "이 규칙이 적용된 직업명 수", "비고"))
for key, names in SYN.items():
    cs = codes_of(names); used = sum(1 for n in mp if rule[n] == "synonym" and normj(key) in normj(n)) if cs else 0
    note = ("세분류명 목록에 같은 이름이 없어 코드가 붙지 않음(효과 없음)" if not cs else "앞선 규칙(정확 일치)에서 먼저 대응되었거나 해당하는 직업명이 없음" if used == 0 else None)
    w5.append(("동의어·핵심어 규칙", key, " / ".join(names), ", ".join(cs) or None, used, note))
for key, names in OVERRIDE.items():
    w5.append(("수정 규칙(이름 전체가 같을 때)", key, " / ".join(names), ", ".join(codes_of(names)), sum(1 for n in mp if rule[n] == "override" and n.strip() == key), "수작업 검토에서 확인된 오대응을 바로잡음"))
for col, wd in zip("ABCDEF", (28, 28, 70, 22, 24, 56)): w5.column_dimensions[col].width = wd
w3 = wb.create_sheet("제외한_일반명"); w3.append(("직업이 특정되지 않아 제외한 이름",)); [w3.append((x,)) for x in J["generic"]]; w3.column_dimensions["A"].width = 40
w4 = wb.create_sheet("수작업_검토"); w4.append(("관련 직업명", "수작업 검토 판정")); [w4.append((k, v)) for k, v in MJ.items()]; w4.column_dimensions["A"].width = 34; w4.column_dimensions["B"].width = 50
for s in wb.worksheets:
    for c in s[1]: c.font = Font(bold=True)
    s.freeze_panes = "A2"
    for row in s.iter_rows():
        for c in row: c.alignment = Alignment(vertical="top", wrap_text=True)
wb.save(H / "부록파일_학과-직업_대응표.xlsx")
print(f"부록파일_학과-직업_대응표.xlsx: 직업명 {len(mp):,}(대응 {len(mapped):,}, 미대응 {len(unmapped):,}), 제외한 일반명 {len(J['generic'])}, 수작업 규칙 {len(SYN)}+{len(OVERRIDE)}, 수작업 검토 {len(MJ)}")
