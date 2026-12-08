/**
 * 标签统计口径（纯函数，无 DB 依赖，可直接单测）。
 *
 * 库里的单元分布极端：13 部长片占 99.4% 的视频单元，47 个短素材各只有 1-4 个单元。
 * 因此「全库求和」（长片加权）和「资产裸平均」（单个单元 = 100%）都会失真，
 * 这里同时给出两套口径，谁都不覆盖谁：
 *
 * - unitPrevalence：该标签单元数 / 该 scope 的总单元数 —— 真实出现频率，长片说了算。
 * - assetMeanPrevalence：各资产内部占比的**裸**平均值 —— 小素材会刷到 100%。
 * - shrunkPrevalence：Beta-Binomial（经验贝叶斯）收缩后的资产平均占比。
 *
 *   p̂_i = (k_i + α·p0) / (n_i + α)
 *
 *   n_i 小（只有 1 个单元）时结果被拉向全局基准 p0，不会因为「这一个单元是紧张」
 *   就认为整部素材 100% 紧张；n_i 大（长片）时几乎不收缩，保留真实比例。
 *   α 是先验强度（相当于「假设每个资产先看过 α 个虚拟单元，其中 α·p0 个带该标签」）。
 */

export interface AssetTagCount {
  /** 该资产内带此标签的单元数 */
  k: number;
  /** 该资产的总单元数 */
  n: number;
}

export interface Prevalence {
  unitCount: number;
  assetCount: number;
  unitPrevalence: number;
  assetMeanPrevalence: number;
  shrunkPrevalence: number;
}

/** 先验强度默认 5：短素材（n=1~4）明显被收缩，长片（n>100）几乎不受影响。 */
export const DEFAULT_PRIOR = 5;

export function summarizePrevalence(
  rows: readonly AssetTagCount[],
  scopeUnits: number,
  alpha: number = DEFAULT_PRIOR,
): Prevalence {
  const unitCount = rows.reduce((sum, row) => sum + row.k, 0);
  const assetCount = rows.length;
  const unitPrevalence = scopeUnits > 0 ? unitCount / scopeUnits : 0;

  // 分母为 0 说明这个 scope 根本没有单元（数据不一致），三个占比都按 0 处理。
  if (scopeUnits <= 0 || !assetCount) {
    return {
      unitCount,
      assetCount,
      unitPrevalence,
      assetMeanPrevalence: 0,
      shrunkPrevalence: 0,
    };
  }

  const prior = Math.max(0, alpha);
  let raw = 0;
  let shrunk = 0;
  for (const row of rows) {
    const n = Math.max(0, row.n);
    raw += n > 0 ? row.k / n : 0;
    const denom = n + prior;
    shrunk += denom > 0 ? (row.k + prior * unitPrevalence) / denom : unitPrevalence;
  }
  return {
    unitCount,
    assetCount,
    unitPrevalence,
    assetMeanPrevalence: raw / assetCount,
    shrunkPrevalence: shrunk / assetCount,
  };
}
