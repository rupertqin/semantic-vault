import type { APIRoute } from 'astro';
import { spawn, spawnSync } from 'node:child_process';
import { pythonCliBin, repoRoot } from '../../../../lib/env.ts';
import { getAsset } from '../../../../lib/queries.ts';

export const prerender = false;

function json(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' },
  });
}

const running = new Set<number>();

/**
 * 按需补缩略图。
 *
 * 缩略图生成属于 Python 侧（OpenCV 取帧 / 波形绘制），这里调
 * `semantic-vault thumbs <id>`（命令行，不是 HTTP 服务）。
 * 4K 长片可能有几千个单元、耗时几分钟，所以**放到后台跑并立刻返回 202**，
 * 避免同步执行把整个 Node 事件循环堵死。
 */
export const POST: APIRoute = ({ params }) => {
  const assetId = Number(params.id);
  if (!Number.isFinite(assetId) || assetId <= 0) return json({ error: '非法资产 id' }, 400);

  try {
    if (!getAsset(assetId)) return json({ error: '资产不存在' }, 404);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    return json({ error: '读取资产失败', hint: message }, 500);
  }

  if (running.has(assetId)) {
    return json({ started: false, running: true, message: '该资产正在生成缩略图' }, 202);
  }

  const bin = pythonCliBin();
  // 先确认命令存在（ENOENT 在 detached spawn 里只能异步暴露，这里同步探测一次）
  const probe = spawnSync(bin, ['--version'], {
    cwd: repoRoot(),
    timeout: 15000,
    encoding: 'utf8',
    env: process.env,
  });
  if (probe.error) {
    const code = (probe.error as NodeJS.ErrnoException).code;
    return json(
      {
        error: code === 'ENOENT' ? '找不到 semantic-vault 命令' : '无法执行 semantic-vault',
        hint:
          code === 'ENOENT'
            ? '用 SEMANTIC_VAULT_BIN 指向 conda 环境里的可执行文件，或手动运行 semantic-vault thumbs。'
            : probe.error.message,
      },
      501,
    );
  }

  running.add(assetId);
  const child = spawn(bin, ['thumbs', String(assetId)], {
    cwd: repoRoot(),
    detached: true,
    stdio: 'ignore',
    env: process.env,
  });
  child.on('error', () => running.delete(assetId));
  child.on('exit', () => running.delete(assetId));
  child.unref();

  return json({ started: true, message: '已开始生成缩略图，完成后刷新页面即可看到' }, 202);
};
