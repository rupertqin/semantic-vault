/**
 * 测试夹具：按 Python 侧 schema 的最小子集建库并写入可控数据。
 * 分词/标签 token 用 lib/search.ts 计算（与 Python 入库口径一致）。
 */
import { DatabaseSync } from 'node:sqlite';
import { tagTokensText, tokensText } from '../src/lib/search.ts';

export function makeTestDb(file) {
  const db = new DatabaseSync(file);
  db.exec(`
    CREATE TABLE assets (
      id INTEGER PRIMARY KEY, path TEXT NOT NULL UNIQUE, name TEXT NOT NULL, kind TEXT NOT NULL,
      mime TEXT, size_bytes INTEGER DEFAULT 0, width INTEGER DEFAULT 0, height INTEGER DEFAULT 0,
      fps REAL DEFAULT 0, total_frames INTEGER DEFAULT 0, duration REAL, has_audio INTEGER DEFAULT 0,
      bitrate INTEGER, sample_rate INTEGER, channels INTEGER, meta_json TEXT,
      created_at TEXT, analyzed_at TEXT
    );
    CREATE TABLE units (
      id INTEGER PRIMARY KEY, asset_id INTEGER NOT NULL, idx INTEGER NOT NULL,
      start_time REAL, end_time REAL, duration REAL,
      frame_start INTEGER DEFAULT 0, frame_end INTEGER DEFAULT 0,
      shot_type TEXT, content TEXT, audio TEXT, pace TEXT, suggested_use TEXT,
      clip_path TEXT, description TEXT, description_tokens TEXT,
      description_source TEXT, description_model TEXT, description_at TEXT,
      ocr_text TEXT, ocr_tokens TEXT, text_lines INTEGER, subtitle_band REAL, ocr_frames TEXT,
      features_json TEXT, thumbnail_path TEXT, is_bw INTEGER DEFAULT 0,
      audio_role TEXT, role_score REAL, role_margin REAL, role_second TEXT, role_scores TEXT,
      role_source TEXT, UNIQUE(asset_id, idx)
    );
    CREATE TABLE tags (
      id INTEGER PRIMARY KEY, name TEXT NOT NULL, category TEXT,
      dimension_key TEXT NOT NULL DEFAULT '',
      UNIQUE(dimension_key, name)
    );
    CREATE TABLE unit_tags (
      unit_id INTEGER NOT NULL, tag_id INTEGER NOT NULL, source TEXT, score REAL,
      confidence REAL, model_name TEXT, model_version TEXT, status TEXT,
      support_count INTEGER, frame_count INTEGER,
      PRIMARY KEY (unit_id, tag_id)
    );
    CREATE VIRTUAL TABLE units_fts USING fts5(
      unit_id UNINDEXED, description_tokens, tags_text, ocr_tokens, tokenize = 'unicode61'
    );
    CREATE TABLE events (
      id INTEGER PRIMARY KEY, asset_id INTEGER NOT NULL, kind TEXT NOT NULL,
      start REAL NOT NULL, end REAL NOT NULL, subtype TEXT, status TEXT,
      status_source TEXT, confidence REAL, score REAL, keywords TEXT,
      detector TEXT, model TEXT, model_version TEXT, note TEXT,
      created_at TEXT, updated_at TEXT
    );
    CREATE TABLE event_units (
      event_id INTEGER NOT NULL, unit_id INTEGER NOT NULL, overlap REAL,
      PRIMARY KEY (event_id, unit_id)
    );
  `);

  const insertAsset = db.prepare(
    `INSERT INTO assets(id, path, name, kind, mime, size_bytes, width, height, fps, duration, has_audio, sample_rate, channels)
     VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)`,
  );
  insertAsset.run(1, '/tmp/a.mp4', 'a.mp4', 'video', 'video/mp4', 2048, 1920, 1080, 24, 600, 1, null, null);
  insertAsset.run(2, '/tmp/b.avif', 'b.avif', 'image', 'image/avif', 512, 800, 600, 0, null, 0, null, null);
  insertAsset.run(3, '/tmp/c.wav', 'c.wav', 'audio', 'audio/wav', 4096, 0, 0, 0, 12, 1, 44100, 2);

  // dimension_key 必须与所挂单元的素材类型同 scope（ADR 0008）：视频/图片/音频各一组。
  const tags = [
    ['夜晚', '光线', 'video.lighting'],
    ['孤独', '情绪', 'video.emotion'],
    ['人物', '内容', 'video.content'],
    ['森林', '内容', 'video.content'],
    ['文字', '内容', 'image.content'],
    ['背景音乐', '用途', 'audio.role'],
  ];
  const insertTag = db.prepare(
    'INSERT INTO tags(id, name, category, dimension_key) VALUES (?,?,?,?)',
  );
  tags.forEach(([name, category, dimension], index) =>
    insertTag.run(index + 1, name, category, dimension),
  );

  const unitTag = db.prepare(
    'INSERT INTO unit_tags(unit_id, tag_id, source, status) VALUES (?,?,?,?)',
  );
  unitTag.run(1, 1, 'vlm', 'detected');
  unitTag.run(1, 2, 'vlm', 'detected');
  unitTag.run(1, 3, 'cv', 'detected');
  unitTag.run(3, 4, 'user', 'detected');
  unitTag.run(4, 5, 'vlm', 'detected');
  // 多帧证据只挂在情绪标签上(vote_scope=mood): 3 帧里 2 帧支持, 其余仍为 NULL
  db.prepare(
    'UPDATE unit_tags SET support_count = 2, frame_count = 3 WHERE unit_id = 1 AND tag_id = 1',
  ).run();
  unitTag.run(5, 6, 'clap', 'detected');

  const units = [
    // id, asset, idx, start, end, description, ocr, thumbnail
    [1, 1, 0, 0, 10, '夜晚的街道，一个人独自走过', 'SHANGHAI 夜', 'output/thumbs/000001.jpg'],
    [2, 1, 1, 12, 14, '白天的集市，人群拥挤', '', null],
    [3, 1, 2, 20, 30, '森林清晨，安静得能听见鸟鸣', '', 'output/thumbs/000003.jpg'],
    [4, 2, 0, null, null, '海报：雨夜霓虹', 'I LOVE NY', null],
    [5, 3, 0, 0, 12, '钢琴铺底，缓慢推进', '', null],
  ];
  const insertUnit = db.prepare(
    `INSERT INTO units(id, asset_id, idx, start_time, end_time, duration, description,
                       description_source, ocr_text, thumbnail_path, features_json)
     VALUES (?,?,?,?,?,?,?,?,?,?,?)`,
  );
  for (const [id, assetId, idx, start, end, description, ocr, thumb] of units) {
    const duration = start === null || end === null ? null : end - start;
    insertUnit.run(
      id,
      assetId,
      idx,
      start,
      end,
      duration,
      description,
      'vlm',
      ocr || null,
      thumb,
      JSON.stringify({ brightness: 42.5, bpm: 96 }),
    );
  }

  // FTS：按 Python 的规则（描述双字 / 标签名+双字 / OCR 双字）
  const unitNames = new Map();
  for (const item of db.prepare('SELECT unit_id, tag_id FROM unit_tags').all()) {
    const name = db.prepare('SELECT name FROM tags WHERE id = ?').get(item.tag_id).name;
    const list = unitNames.get(item.unit_id) ?? [];
    list.push(name);
    unitNames.set(item.unit_id, list);
  }
  const insertFts = db.prepare(
    'INSERT INTO units_fts(unit_id, description_tokens, tags_text, ocr_tokens) VALUES (?,?,?,?)',
  );
  for (const row of db.prepare('SELECT id, description, ocr_text FROM units').all()) {
    const descTokens = tokensText(row.description ?? '');
    const ocrTokens = tokensText(row.ocr_text ?? '');
    insertFts.run(
      row.id,
      descTokens,
      tagTokensText(unitNames.get(row.id) ?? []),
      ocrTokens,
    );
    db.prepare('UPDATE units SET description_tokens = ?, ocr_tokens = ? WHERE id = ?').run(
      descTokens,
      ocrTokens,
      row.id,
    );
  }

  // 单元 2 落在一条未驳回的广告事件里
  db.prepare(
    "INSERT INTO events(id, asset_id, kind, start, end, status) VALUES (1, 1, 'advertisement', 11, 15, 'detected')",
  ).run();
  db.prepare('INSERT INTO event_units(event_id, unit_id, overlap) VALUES (1, 2, 2)').run();

  db.close();
  return file;
}
