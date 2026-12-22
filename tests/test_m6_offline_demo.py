"""M6 单元测试：离线样本库存在性与全链路 demo 产出校验。"""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_offline_sample_db_and_demo_artifacts():
    sample_db = ROOT / "data" / "sample" / "risk_sample.db"
    if not sample_db.exists():
        pytest.skip("离线样本库尚未构建")
    assert sample_db.stat().st_size > 100_000

    demo_rep = ROOT / "outputs" / "demo" / "m6_report"
    if not demo_rep.exists():
        pytest.skip("demo 输出尚未运行")

    assert (demo_rep / "risk_report.md").exists()
    html_path = demo_rep / "dashboard.html"
    assert html_path.exists()
    html_text = html_path.read_text(encoding="utf-8")
    # 离线零外部 CDN 依赖检查
    assert "http://" not in html_text and "https://" not in html_text
    assert "data:image/png;base64," in html_text

    charts = list((demo_rep / "charts").glob("*.png"))
    assert len(charts) == 6
