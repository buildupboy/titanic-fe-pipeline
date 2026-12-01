"""전체 파이프라인 한 번에 실행: EDA → 비교 실험 → 튜닝/설명가능성/AutoML.

    python run_all.py              # 캐시된 실험 결과가 있으면 재사용
    FORCE_RERUN=1 python run_all.py  # 모든 실험 재계산 (2코어 기준 약 30분)
"""
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent / "src"))

import eda          # noqa: E402
import experiments  # noqa: E402
import explain      # noqa: E402

if __name__ == "__main__":
    t = time.time()
    print("=" * 60, "\nSTEP 01-02  데이터 준비 & EDA\n" + "=" * 60)
    eda.run()
    print("=" * 60, "\nSTEP 03-05  특성 공학 비교 실험 & 변수 선택 & 모델 평가\n" + "=" * 60)
    experiments.run()
    print("=" * 60, "\n가산점  GridSearchCV / SHAP / Feature Importance / AutoML\n" + "=" * 60)
    explain.run()
    print(f"완료 ({(time.time() - t) / 60:.1f}분). 결과: outputs/figures, outputs/tables")
