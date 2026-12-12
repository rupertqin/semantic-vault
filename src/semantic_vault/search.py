"""中文词汇检索: 重叠双字切词 + 同义词扩展 + FTS5 查询串构造。

不引入 jieba。FTS5 的 unicode61 分词器会把一段连续汉字当成**单个** token,
所以入库前要把中文切成「重叠双字」(``夜晚森林`` -> ``夜晚 晚森 森林``),
每个双字才是一个独立可检索 token; 英文/数字按分隔符切词。

单字查询(如「雾」)切不出双字, 由 :mod:`semantic_vault.db` 走 ``LIKE`` 兜底。

注意: 这是**词汇检索**, 不是语义检索; 语义(向量)检索见 :mod:`semantic_vault.clap`。
"""
from __future__ import annotations

import re
from typing import Iterable, Optional

# 汉字范围(基本区 + 扩展A + 兼容区); 连续汉字串单独切双字
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")
# 英文/数字词(允许中间出现 - _ + # . 等常见连接符)
_WORD_RE = re.compile(r"[a-z0-9][a-z0-9_+#.\-]*")

# 内置同义词组(每个组内互为同义); 可用 config.search.synonyms 追加
SYNONYM_GROUPS: list[tuple[str, ...]] = [
    ("孤独", "独自", "一个人", "孤单", "寂寞"),
    ("夜晚", "深夜", "夜里", "夜间", "夜"),
    ("黄昏", "傍晚", "日落", "夕阳"),
    ("森林", "树林", "林子", "丛林"),
    ("大海", "海洋", "海边", "海"),
    ("城市", "都市", "街头", "街道"),
    ("雪景", "下雪", "积雪", "雪"),
    ("天空", "天上", "云端", "云"),
    ("美食", "食物", "饭菜", "吃"),
    ("车辆", "汽车", "车", "卡车"),
    ("建筑", "房子", "房屋", "楼"),
    ("人物", "人", "男人", "女人", "孩子", "人群"),
    ("温馨", "温暖", "暖心", "治愈"),
    ("紧张", "紧绷", "压迫", "危急"),
    ("欢快", "开心", "快乐", "愉快"),
    ("悲伤", "难过", "伤心", "悲痛"),
    ("宁静", "安静", "平静", "静谧"),
    ("热闹", "喧闹", "繁华", "拥挤"),
    ("打斗", "搏斗", "打架", "冲突"),
    ("运动", "奔跑", "跑动", "晃动"),
    ("暖调", "暖色", "偏暖"),
    ("冷调", "冷色", "偏冷"),
    ("有字幕", "字幕"),
    ("无字幕", "没有字幕"),
]


def build_synonyms(extra: Optional[dict[str, Iterable[str]]] = None) -> dict[str, list[str]]:
    """把同义词组展开成双向查表(同组内任意词都能互相扩展), 再叠加用户配置。"""
    table: dict[str, list[str]] = {}
    for group in SYNONYM_GROUPS:
        words = list(dict.fromkeys(w for w in group if w))
        for w in words:
            table.setdefault(w, [])
            for other in words:
                if other != w and other not in table[w]:
                    table[w].append(other)
    for word, alts in (extra or {}).items():
        if not word:
            continue
        bucket = table.setdefault(str(word), [])
        for alt in alts or []:
            alt = str(alt).strip()
            if alt and alt != word and alt not in bucket:
                bucket.append(alt)
    return table


SYNONYMS = build_synonyms()


def tokenize(text: str) -> list[str]:
    """把文本切成「重叠双字 + 英文/数字词」, 保持出现顺序且去重。"""
    if not text:
        return []
    out: list[str] = []
    lowered = text.lower()
    for run in _CJK_RE.findall(lowered):
        if len(run) == 1:
            out.append(run)
        else:
            out.extend(run[i:i + 2] for i in range(len(run) - 1))
    for word in _WORD_RE.findall(lowered):
        word = word.strip(".-_#+")
        if word:
            out.append(word)
    return list(dict.fromkeys(out))


def tokens_text(text: str) -> str:
    """入库用的 token 串(空格分隔), 供 FTS5 与 LIKE 复用。"""
    return " ".join(tokenize(text))


def tag_tokens_text(names: Iterable[str]) -> str:
    """标签名 + 其双字, 让「字幕」能查到「有字幕」。"""
    out: list[str] = []
    for name in names:
        if not name:
            continue
        out.append(name)
        out.extend(tokenize(name))
    return " ".join(dict.fromkeys(out))


def _usable(token: str) -> bool:
    """索引里存在的最小单位是双字/英文词, 单汉字 token 不会命中。"""
    return len(token) >= 2


def expand(term: str, synonyms: Optional[dict[str, list[str]]] = None) -> list[str]:
    """查询词 -> 同义词扩展后的候选词(含自身)。"""
    table = SYNONYMS if synonyms is None else synonyms
    alts = [term]
    for alt in table.get(term, []):
        if alt not in alts:
            alts.append(alt)
    return alts


def split_query(
    query: str, synonyms: Optional[dict[str, list[str]]] = None
) -> tuple[list[str], list[str]]:
    """把查询串拆成 ``(可走 FTS 的词, 只能用 LIKE 兜底的词)``。"""
    fts_terms: list[str] = []
    like_terms: list[str] = []
    for term in (query or "").split():
        term = term.strip()
        if not term:
            continue
        toks: list[str] = []
        for alt in expand(term, synonyms):
            toks.extend(tokenize(alt))
        if any(_usable(t) for t in toks):
            fts_terms.append(term)
        else:
            like_terms.append(term)
    return fts_terms, like_terms


def _quote(token: str) -> str:
    return '"' + token.replace('"', '""') + '"'


def term_expr(term: str, synonyms: Optional[dict[str, list[str]]] = None) -> str:
    """单个查询词 -> FTS5 子表达式: 自身与同义词的双字全部 OR 起来。"""
    toks: list[str] = []
    for alt in expand(term, synonyms):
        toks.extend(tokenize(alt))
    toks = [t for t in dict.fromkeys(toks) if _usable(t)]
    if not toks:
        return ""
    if len(toks) == 1:
        return _quote(toks[0])
    return "(" + " OR ".join(_quote(t) for t in toks) + ")"


def match_expr(
    terms: Iterable[str], op: str = "AND", synonyms: Optional[dict[str, list[str]]] = None
) -> str:
    """多词查询 -> FTS5 MATCH 表达式(词间 AND/OR)。"""
    parts = [e for e in (term_expr(t, synonyms) for t in terms) if e]
    return f" {op} ".join(parts)
