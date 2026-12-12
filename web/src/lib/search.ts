/**
 * 词汇检索（与 Python 侧 src/semantic_vault/search.py 同口径）。
 *
 * 入库时 Python 已把中文切成「重叠双字」写进 units_fts，所以查询侧只需要
 * 用同样的切法构造 MATCH 表达式；单字切不出双字，交给 LIKE 兜底。
 */
import { SYNONYM_GROUPS } from './synonyms.ts';

const CJK_RE = /[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+/g;
const WORD_RE = /[a-z0-9][a-z0-9_+#.\-]*/g;

/** 同义词双向查表（同组内任意词可互相扩展）。 */
export const SYNONYMS: ReadonlyMap<string, readonly string[]> = (() => {
  const table = new Map<string, string[]>();
  for (const group of SYNONYM_GROUPS) {
    const words = [...new Set(group.filter(Boolean))];
    for (const word of words) {
      const bucket = table.get(word) ?? [];
      table.set(word, bucket);
      for (const other of words) {
        if (other !== word && !bucket.includes(other)) bucket.push(other);
      }
    }
  }
  return table;
})();

/** 文本 -> 重叠双字 + 英文/数字词（保持出现顺序并去重）。 */
export function tokenize(text: string): string[] {
  if (!text) return [];
  const lowered = text.toLowerCase();
  const out: string[] = [];
  for (const run of lowered.match(CJK_RE) ?? []) {
    if (run.length === 1) {
      out.push(run);
    } else {
      for (let i = 0; i < run.length - 1; i += 1) out.push(run.slice(i, i + 2));
    }
  }
  for (const raw of lowered.match(WORD_RE) ?? []) {
    const word = raw.replace(/^[.\-_#+]+|[.\-_#+]+$/g, '');
    if (word) out.push(word);
  }
  return [...new Set(out)];
}

/** 入库用的 token 串（与 Python tokens_text 一致）。 */
export function tokensText(text: string): string {
  return tokenize(text).join(' ');
}

/** 标签名 + 其双字：让「字幕」能命中「有字幕」标签。 */
export function tagTokensText(names: readonly string[]): string {
  const out: string[] = [];
  for (const name of names) {
    if (!name) continue;
    out.push(name);
    out.push(...tokenize(name));
  }
  return [...new Set(out)].join(' ');
}

/** 索引里存在的最小单位是双字/英文词，单汉字不会命中。 */
function usable(token: string): boolean {
  return token.length >= 2;
}

export function expand(term: string): string[] {
  const alts = [term];
  for (const alt of SYNONYMS.get(term) ?? []) {
    if (!alts.includes(alt)) alts.push(alt);
  }
  return alts;
}

/** 查询串 -> (可走 FTS 的词, 只能 LIKE 兜底的词)。 */
export function splitQuery(query: string): { ftsTerms: string[]; likeTerms: string[] } {
  const ftsTerms: string[] = [];
  const likeTerms: string[] = [];
  for (const raw of (query || '').split(/\s+/)) {
    const term = raw.trim();
    if (!term) continue;
    const toks: string[] = [];
    for (const alt of expand(term)) toks.push(...tokenize(alt));
    if (toks.some(usable)) ftsTerms.push(term);
    else likeTerms.push(term);
  }
  return { ftsTerms, likeTerms };
}

function quote(token: string): string {
  return `"${token.replace(/"/g, '""')}"`;
}

/** 单个查询词 -> FTS5 子表达式：自身与同义词的双字全部 OR。 */
export function termExpr(term: string): string {
  const toks: string[] = [];
  for (const alt of expand(term)) toks.push(...tokenize(alt));
  const unique = [...new Set(toks)].filter(usable);
  if (!unique.length) return '';
  if (unique.length === 1) return quote(unique[0]);
  return `(${unique.map(quote).join(' OR ')})`;
}

/** 多词查询 -> FTS5 MATCH 表达式（词间 AND / OR）。 */
export function matchExpr(terms: readonly string[], op: 'AND' | 'OR' = 'AND'): string {
  return terms.map(termExpr).filter(Boolean).join(` ${op} `);
}
