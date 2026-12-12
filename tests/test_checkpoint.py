"""analyze 断点续跑: 单元结果序列化 + checkpoint 文件。"""
from __future__ import annotations

import json
import os

from semantic_vault import pipeline
from semantic_vault.config import Config
from semantic_vault.models import (
    MediaUnit, TagHit, UnitFeatures, UnitResult, UnitTags,
)


def _unit(idx: int = 3, start: float = 1.5, end: float = 4.25) -> MediaUnit:
    return MediaUnit(index=idx, start_time=start, end_time=end)


def _result() -> UnitResult:
    return UnitResult(
        unit=_unit(),
        tags=UnitTags(shot_type="static", content="b_roll", audio="speech"),
        features=UnitFeatures(brightness=42.5, motion=0.12, extra={"shots": 2}),
        hits=[TagHit(name="中景", source="vlm", category="景别", score=0.9)],
        description="场景：谷仓\n人物：无\n动作：推门\n叙事：劳作前的停顿",
        description_source="vlm",
        description_model="m",
    )


def test_result_json_roundtrip():
    r = _result()
    back = pipeline._result_from_json(pipeline._result_to_json(r), _unit())
    assert back.tags == r.tags
    assert back.features == r.features
    assert back.hits[0].name == "中景"
    assert back.hits[0].category == "景别"
    assert back.description == r.description
    assert back.description_source == "vlm"


def test_checkpoint_file_and_load(tmp_path):
    cfg = Config()
    cfg.output.dir = str(tmp_path)
    path = pipeline._checkpoint_file(cfg, "/movies/a.mp4")
    assert path.endswith(".jsonl") and ".analyze_state" in path

    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(pipeline._result_to_json(_result()), ensure_ascii=False) + "\n")
    done = pipeline._load_checkpoint(path)
    assert list(done) == ["3:1.50:4.25"]
    # 单元范围以本次检测为准, 不从 checkpoint 里取
    assert pipeline._result_from_json(done["3:1.50:4.25"], _unit(end=4.3)).unit.end_time == 4.3


def test_checkpoint_signature_changes_with_config(tmp_path):
    cfg = Config()
    cfg.output.dir = str(tmp_path)
    a = pipeline._checkpoint_file(cfg, "/movies/a.mp4")
    cfg.caption.prompt = "换一套引导语"
    b = pipeline._checkpoint_file(cfg, "/movies/a.mp4")
    assert a != b          # 口径变了不该拿旧 checkpoint 续跑


def test_load_checkpoint_ignores_broken_lines(tmp_path):
    p = tmp_path / "broken.jsonl"
    p.write_text('{"idx": 1, "start": 0, "end": 2}\nnot json\n', encoding="utf-8")
    assert pipeline._load_checkpoint(str(p)) == {}
    assert pipeline._load_checkpoint(str(tmp_path / "missing.jsonl")) == {}
