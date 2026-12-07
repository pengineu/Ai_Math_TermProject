#!/usr/bin/env bash
# 실험 단계 전체 실행 (데이터 준비 01–04가 끝난 뒤). 프로젝트 폴더에서 실행.
set -e
python3 scripts/00_small_example.py
python3 scripts/05_extract_mfcc.py 100000
python3 scripts/06_experiments.py
python3 scripts/07_p3_diagnostics.py
python3 scripts/08_fig_p2.py
python3 scripts/09_fig_p3.py
python3 scripts/10_labelfree_groups.py
python3 scripts/11_labelfree_more.py
python3 scripts/12_coral_check.py
python3 scripts/13_report_figures.py
