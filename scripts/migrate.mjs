// One-time migration: questions.js + index.html(topicIntros + category buttons)
//   ->  /content/topics/<slug>.json  +  /content/categories.json
//
// Faithful 1:1 move. Preserves existing question ids (so localStorage 错题本
// keeps working). Flags anomalies instead of silently "fixing" them.
//
// Run:  node scripts/migrate.mjs
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';

const ROOT = process.cwd();
const OUT_TOPICS = path.join(ROOT, 'content', 'topics');

// ---- 1. load questionsData from questions.js ----
const ctx = {};
vm.createContext(ctx);
vm.runInContext(fs.readFileSync('questions.js', 'utf8') + '\nglobalThis.__q = questionsData;', ctx);
const questions = ctx.__q;

// ---- 2. extract topicIntros object literal from index.html and eval it ----
const html = fs.readFileSync('index.html', 'utf8');
const startMarker = 'const topicIntros = {';
const startIdx = html.indexOf(startMarker);
if (startIdx === -1) throw new Error('topicIntros not found in index.html');
// brace-match from the opening {
let i = startIdx + startMarker.length - 1; // at the '{'
let depth = 0, end = -1, inBacktick = false, inStr = null;
for (; i < html.length; i++) {
  const c = html[i], p = html[i - 1];
  if (inStr) { if (c === inStr && p !== '\\') inStr = null; continue; }
  if (inBacktick) { if (c === '`' && p !== '\\') inBacktick = false; continue; }
  if (c === '`') { inBacktick = true; continue; }
  if (c === '"' || c === "'") { inStr = c; continue; }
  if (c === '{') depth++;
  else if (c === '}') { depth--; if (depth === 0) { end = i; break; } }
}
if (end === -1) throw new Error('could not brace-match topicIntros');
const objText = html.slice(startIdx + startMarker.length - 1, end + 1);
const topicIntros = vm.runInNewContext('(' + objText + ')');

// ---- 3. category + slug config (mirrors current hardcoded shelf) ----
const CATEGORIES = [
  { name: 'NLP', topics: ['Transformer入门', 'Transformer进阶', '手撕Transformer', 'BERT', 'LLaMA', 'GPT', 'DeepSeek'] },
  { name: '多模态', topics: ['ViT', 'CLIP', 'BLIP', 'BLIP2', 'LLaVA'] },
  { name: '前置理论', topics: ['经典机器学习', '深度学习基础'] },
  { name: '强化学习', topics: ['Bandits', 'PG', 'Q-Learning', '策略优化', '人类对齐'] },
  { name: '推理部署', topics: ['大模型推理与部署'] },
];
const SLUG = {
  'Transformer入门': 'transformer-intro', 'Transformer进阶': 'transformer-advanced',
  '手撕Transformer': 'transformer-from-scratch', 'BERT': 'bert',
  'ViT': 'vit', 'CLIP': 'clip', 'BLIP': 'blip', 'BLIP2': 'blip2', 'LLaVA': 'llava',
  '经典机器学习': 'classic-ml', '深度学习基础': 'deep-learning-basics',
  'Bandits': 'bandits', 'PG': 'policy-gradient', 'Q-Learning': 'q-learning',
  '策略优化': 'policy-optimization', '人类对齐': 'human-alignment',
  '大模型推理与部署': 'llm-inference-deploy',
};

// De-orphan: "PG(策略梯度)" is a single 简介 card whose topic name never matched
// the "PG" shelf button, so it's currently invisible. Fold it into the PG deck.
const TOPIC_REMAP = { 'PG(策略梯度)': 'PG' };

// category + order lookup
const catOf = {}, orderOf = {};
for (const cat of CATEGORIES) cat.topics.forEach((t, idx) => { catOf[t] = cat.name; orderOf[t] = (idx + 1) * 100; });

// ---- 4. group questions by topic (drop junk, apply remap) ----
const byTopic = {};
const dropped = [];
questions.forEach((q, idx) => {
  if (!q || !q.id || !q.type || !q.topic) { dropped.push({ idx, obj: JSON.stringify(q) }); return; }
  const topic = TOPIC_REMAP[q.topic] || q.topic;
  (byTopic[topic] ||= []).push(q);
});

const report = { written: [], emptyButtons: [], uncategorized: [], noIntro: [], dropped };

fs.mkdirSync(OUT_TOPICS, { recursive: true });

const allTopics = new Set([...Object.keys(byTopic), ...CATEGORIES.flatMap(c => c.topics)]);
for (const topic of allTopics) {
  const qs = byTopic[topic] || [];
  if (qs.length === 0) { report.emptyButtons.push(topic); continue; } // skip 0-question buttons (LLaMA/GPT/DeepSeek)

  const slug = SLUG[topic] || topic.replace(/[^\w一-龥]+/g, '-').toLowerCase();
  const category = catOf[topic] || '未分类';
  if (!catOf[topic]) report.uncategorized.push(topic);

  const intro = topicIntros[topic]
    ? { title: topicIntros[topic].title, subtitle: topicIntros[topic].subtitle,
        description: topicIntros[topic].description,
        ...(topicIntros[topic].image ? { image: topicIntros[topic].image } : {}) }
    : undefined;
  if (!intro) report.noIntro.push(topic);

  // strip per-question `topic` (injected from file on load); keep everything else incl. id
  const cleaned = qs.map(({ topic: _t, ...rest }) => rest);

  const obj = {
    slug, label: topic, category, order: orderOf[topic] ?? 900,
    ...(intro ? { intro } : {}),
    questions: cleaned,
  };
  fs.writeFileSync(path.join(OUT_TOPICS, slug + '.json'), JSON.stringify(obj, null, 2) + '\n');
  report.written.push({ topic, slug, category, n: cleaned.length });
}

// ---- 5. categories.json (ordered category names) ----
fs.writeFileSync(path.join(ROOT, 'content', 'categories.json'),
  JSON.stringify(CATEGORIES.map(c => c.name), null, 2) + '\n');

// ---- 6. report ----
const totalOut = report.written.reduce((s, w) => s + w.n, 0);
const expected = questions.length - report.dropped.length;
console.log('=== migration report ===');
console.log('source rows:', questions.length, '| junk dropped:', report.dropped.length, '| valid:', expected);
console.log('written:', totalOut, totalOut === expected ? '✅ match' : '❌ MISMATCH');
console.log('topic files:', report.written.length);
console.table(report.written);
console.log('junk dropped:', report.dropped);
console.log('empty buttons skipped (0 questions):', report.emptyButtons);
console.log('uncategorized (no shelf category):', report.uncategorized);
console.log('topics without 导读 intro:', report.noIntro);
