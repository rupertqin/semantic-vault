"""web/ 后台的同义词表必须与 Python 侧一致。

后台（Astro）用 Node 直连 SQLite 做检索，分词/同义词是 ``search.py`` 的镜像实现。
词表放在 ``web/src/lib/synonyms.ts``（单一数据源），这里用 node 导入它并逐组比对，
避免两套实现悄悄漂移（漂移会让网页搜到的结果与 CLI ``search`` 不一致）。
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from semantic_video import search

ROOT = Path(__file__).resolve().parents[1]
SYNONYMS_TS = ROOT / "web" / "src" / "lib" / "synonyms.ts"

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None or not SYNONYMS_TS.exists(),
    reason="需要 node 与 web/src/lib/synonyms.ts",
)


def _web_groups() -> list[list[str]]:
    script = (
        "const file = process.argv[1];"
        "import('file://' + file).then((m) => {"
        "  process.stdout.write(JSON.stringify(m.SYNONYM_GROUPS));"
        "});"
    )
    result = subprocess.run(
        ["node", "--input-type=module", "-e", script, str(SYNONYMS_TS)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if result.returncode != 0:
        pytest.fail(f"读取 {SYNONYMS_TS.name} 失败：\n{result.stderr.strip()}")
    return [list(group) for group in json.loads(result.stdout)]


def test_web_synonyms_match_python():
    web = _web_groups()
    python_groups = [list(group) for group in search.SYNONYM_GROUPS]

    assert len(web) == len(python_groups), (
        f"同义词组数量不一致：web={len(web)} python={len(python_groups)}"
    )
    for index, (web_group, python_group) in enumerate(zip(web, python_groups)):
        assert web_group == python_group, (
            f"第 {index + 1} 组不一致：web={web_group} python={python_group}"
        )


def test_web_tokenizer_cases_documented():
    """分词口径的最小回归：双字切分与英文词（Python 侧同名规则）。"""
    assert search.tokenize("夜晚森林") == ["夜晚", "晚森", "森林"]
    assert search.tokenize("雾") == ["雾"]
