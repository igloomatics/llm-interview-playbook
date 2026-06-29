// Single source of truth for the question/deck shape.
// Plain ESM, zero dependencies — runs anywhere `node` runs (incl. CI).
// When the project later moves to TS/Zod, port these rules over verbatim.

export const TYPES = ['选择', '多选', '填空', '简答', '代码', '代码默写', '提示', '简介'];
export const DIFFICULTIES = ['easy', 'medium', 'hard', '简介'];

// Fields that MUST exist on every question (missing → error).
// `explanation` is per-type instead (提示 steps legitimately have none).
const COMMON_REQUIRED = ['id', 'type', 'difficulty', 'question'];

// Per-type required (error) and recommended (warning) fields.
const PER_TYPE = {
  '选择':     { required: ['options', 'correct', 'explanation'], recommended: [] },
  '多选':     { required: ['options', 'correct', 'explanation'], recommended: [] },
  '填空':     { required: ['answer', 'explanation'],             recommended: [] },
  '简答':     { required: ['explanation'],                       recommended: ['answer'] },
  '代码':     { required: ['code', 'answers', 'acceptedAnswers', 'explanation'], recommended: [] },
  '代码默写': { required: ['code', 'answers', 'acceptedAnswers', 'explanation'], recommended: [] },
  '提示':     { required: ['content'],                           recommended: ['explanation'] },
  '简介':     { required: ['explanation'],                       recommended: [] },
};

// Validate one question. `where` is a label for messages.
export function validateQuestion(q, where, errors, warnings) {
  if (q === null || typeof q !== 'object' || Array.isArray(q)) {
    errors.push(`${where}: not an object`); return;
  }
  for (const f of COMMON_REQUIRED) {
    if (q[f] === undefined || q[f] === null || q[f] === '') errors.push(`${where}: missing "${f}"`);
  }
  if (q.type && !TYPES.includes(q.type)) errors.push(`${where}: unknown type "${q.type}"`);
  if (q.difficulty && !DIFFICULTIES.includes(q.difficulty)) errors.push(`${where}: unknown difficulty "${q.difficulty}"`);

  const rule = PER_TYPE[q.type];
  if (rule) {
    for (const f of rule.required)
      if (q[f] === undefined || q[f] === null) errors.push(`${where}: type ${q.type} requires "${f}"`);
    for (const f of rule.recommended)
      if (q[f] === undefined || q[f] === null) warnings.push(`${where}: type ${q.type} usually has "${f}"`);
  }

  // structural checks
  if (q.options !== undefined && !Array.isArray(q.options)) errors.push(`${where}: "options" must be an array`);
  if (q.type === '选择' && q.correct !== undefined && typeof q.correct !== 'number')
    errors.push(`${where}: 选择 "correct" must be a number (option index)`);
  if (q.type === '多选' && q.correct !== undefined && !Array.isArray(q.correct))
    errors.push(`${where}: 多选 "correct" must be an array of indices`);
  if (Array.isArray(q.options) && typeof q.correct === 'number' && (q.correct < 0 || q.correct >= q.options.length))
    errors.push(`${where}: "correct" index ${q.correct} out of range (0..${q.options.length - 1})`);
}

// Validate one deck/topic file object.
export function validateDeck(deck, filename, errors, warnings) {
  const slugFromFile = filename.replace(/\.json$/, '');
  for (const f of ['slug', 'label', 'category', 'order', 'questions']) {
    if (deck[f] === undefined) errors.push(`${filename}: missing top-level "${f}"`);
  }
  if (deck.slug && deck.slug !== slugFromFile)
    errors.push(`${filename}: slug "${deck.slug}" must equal filename "${slugFromFile}"`);
  if (deck.order !== undefined && typeof deck.order !== 'number')
    errors.push(`${filename}: "order" must be a number`);
  if (!Array.isArray(deck.questions) || deck.questions.length === 0)
    errors.push(`${filename}: "questions" must be a non-empty array`);
  if (deck.intro !== undefined && typeof deck.intro !== 'object')
    errors.push(`${filename}: "intro" must be an object {title,subtitle,description}`);
  if (Array.isArray(deck.questions))
    deck.questions.forEach((q, i) => validateQuestion(q, `${deck.slug || slugFromFile}[${i}] id=${q && q.id}`, errors, warnings));
}
