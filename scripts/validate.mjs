// Validate every deck in /content/topics against the schema.
// Checks: required fields, type/difficulty enums, structural shape,
//         slug==filename, category exists, and GLOBAL id uniqueness.
// Exits 1 on any error (used by CI on every PR). Warnings never fail the build.
//
// Run:  node scripts/validate.mjs
import fs from 'node:fs';
import path from 'node:path';
import { validateDeck } from '../schema/question.mjs';

const ROOT = process.cwd();
const TOPICS_DIR = path.join(ROOT, 'content', 'topics');
const errors = [], warnings = [];

const categories = JSON.parse(fs.readFileSync(path.join(ROOT, 'content', 'categories.json'), 'utf8'));
const catSet = new Set(categories);

const files = fs.readdirSync(TOPICS_DIR).filter(f => f.endsWith('.json'));
if (files.length === 0) errors.push('content/topics: no deck files found');

const idOwner = new Map(); // id -> "slug/filename" for dup detection
let totalQuestions = 0;

for (const file of files) {
  let deck;
  try {
    deck = JSON.parse(fs.readFileSync(path.join(TOPICS_DIR, file), 'utf8'));
  } catch (e) {
    errors.push(`${file}: invalid JSON — ${e.message}`);
    continue;
  }
  validateDeck(deck, file, errors, warnings);

  if (deck.category && !catSet.has(deck.category))
    errors.push(`${file}: category "${deck.category}" not in content/categories.json`);

  for (const q of (deck.questions || [])) {
    totalQuestions++;
    if (q && q.id !== undefined) {
      const key = String(q.id);
      if (idOwner.has(key)) errors.push(`duplicate id "${key}" in ${file} (also in ${idOwner.get(key)})`);
      else idOwner.set(key, file);
    }
  }
}

console.log(`Scanned ${files.length} decks, ${totalQuestions} questions, ${idOwner.size} unique ids.`);
if (warnings.length) {
  console.log(`\n⚠️  ${warnings.length} warning(s):`);
  for (const w of warnings) console.log('  - ' + w);
}
if (errors.length) {
  console.error(`\n❌ ${errors.length} error(s):`);
  for (const e of errors) console.error('  - ' + e);
  process.exit(1);
}
console.log('\n✅ All decks valid.');
