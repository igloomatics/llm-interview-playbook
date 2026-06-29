# 题库内容目录 `/content`

整个题库以**纯数据文件**维护，与前端代码解耦。想加题、加专题，**只改这里**，不用碰 `index.html`。

```
content/
  categories.json          # 分类的显示顺序（手维护，很少动）
  manifest.json            # 自动生成的书架索引（勿手改，由脚本生成）
  topics/
    <slug>.json            # 一个专题（薄册）= 一个文件 ← 你要动的就是它
```

## 一本薄册长什么样

`content/topics/<slug>.json`：

```jsonc
{
  "slug": "llm-inference-deploy",   // 必须等于文件名（不含 .json），用英文短横线
  "label": "大模型推理与部署",        // 书架按钮 + 显示名（可中文）
  "category": "推理部署",            // 必须是 categories.json 里的某一项
  "order": 100,                     // 同分类内排序，用稀疏值（100/200/300…）方便插队
  "intro": {                        // 可选：专题导读页
    "title": "大模型推理与部署",
    "subtitle": "一句话副标题",
    "description": "Markdown 正文，可用 **加粗**、- 列表、$数学$"
  },
  "questions": [
    {
      "id": "lid-001",              // 全局唯一；新题建议用「专题前缀-序号」
      "type": "选择",
      "difficulty": "hard",
      "question": "题干，支持 $LaTeX$ 与 Markdown",
      "options": ["A. …", "B. …", "C. …", "D. …"],
      "correct": 1,                 // 选择=数字下标；多选=数字数组 [0,2]
      "explanation": "解析"
    }
  ]
}
```

## 各题型必填字段

| type | 必填 |
|------|------|
| `选择` | `options` `correct`(数字) `explanation` |
| `多选` | `options` `correct`(数字数组) `explanation` |
| `填空` | `answer` `explanation` |
| `简答` | `explanation`（建议带 `answer`） |
| `代码` / `代码默写` | `code` `answers` `acceptedAnswers` `explanation` |
| `提示` | `content` |
| `简介` | `explanation` |

公共必填：`id` `type` `difficulty` `question`。完整规则见 [`schema/question.mjs`](../schema/question.mjs)。

## 贡献流程（PR）

1. **加题到已有专题** → 编辑对应的 `content/topics/<slug>.json`，往 `questions` 里加对象。
2. **新建一本专题** → 新增一个 `content/topics/<slug>.json`（它自己声明 `category`/`order`，自动上架）。
3. 本地自检（可选但推荐）：
   ```bash
   npm run check     # = 校验 schema + 重新生成 manifest
   ```
   生成的 `content/manifest.json` 也一起提交。
4. 提 PR。GitHub Actions 会自动校验 schema、查重复 id、查 manifest 是否最新；不过就会打回。

## id 怎么取，不会撞

- 新题用**专题前缀 + 序号**：`lid-001`、`bert-031`…，每个专题独占前缀，跨专题不可能撞；
- CI 还会做一次全局唯一性兜底，撞了直接红灯。

> `manifest.json` 是构建产物，**不要手改**；改完专题文件跑一次 `npm run build:manifest` 即可。
