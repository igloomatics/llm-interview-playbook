// Generate content/manifest.json from the per-deck files.
// The manifest is a BUILD ARTIFACT — never hand-edit it. Contributors only
// touch content/topics/<slug>.json; this regenerates the shelf index.
//
// The frontend fetches manifest.json once to render categories + buttons,
// then lazy-fetches content/topics/<slug>.json when a deck is opened.
//
// Run:  node scripts/build-manifest.mjs
import fs from 'node:fs';
import path from 'node:path';

const ROOT = process.cwd();
const TOPICS_DIR = path.join(ROOT, 'content', 'topics');

const categories = JSON.parse(fs.readFileSync(path.join(ROOT, 'content', 'categories.json'), 'utf8'));
const catOrder = new Map(categories.map((c, i) => [c, i]));

const decks = fs.readdirSync(TOPICS_DIR).filter(f => f.endsWith('.json')).map(f => {
  const d = JSON.parse(fs.readFileSync(path.join(TOPICS_DIR, f), 'utf8'));
  return {
    slug: d.slug,
    label: d.label,
    category: d.category,
    order: d.order ?? 900,
    count: Array.isArray(d.questions) ? d.questions.length : 0,
    hasIntro: !!d.intro,
    subtitle: d.intro?.subtitle,
  };
});

// sort by category order, then by deck order, then label
decks.sort((a, b) =>
  (catOrder.get(a.category) ?? 99) - (catOrder.get(b.category) ?? 99) ||
  a.order - b.order ||
  String(a.label).localeCompare(String(b.label)));

// group into the shape the shelf consumes
const grouped = categories.map(name => ({
  category: name,
  decks: decks.filter(d => d.category === name),
})).filter(g => g.decks.length > 0);

const manifest = {
  generatedFrom: 'content/topics/*.json',
  totalDecks: decks.length,
  totalQuestions: decks.reduce((s, d) => s + d.count, 0),
  categories: grouped,
};

fs.writeFileSync(path.join(ROOT, 'content', 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n');
console.log(`manifest.json: ${manifest.totalDecks} decks, ${manifest.totalQuestions} questions across ${grouped.length} categories.`);
