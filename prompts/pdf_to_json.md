# WUCT Answer Key PDF → JSON Conversion Prompt

## Run Record

| Item | Value |
|---|---|
| Date | 2026-10-29 |
| Model snapshot | `claude-opus-5-5` (Claude Opus 5.5); the main session and all subagents used the same model |
| Tooling | Claude Code (Windows, Git Bash + pdftoppm) |
| Workflow | Main session converted 1 sample by hand (2024_Individual_Exam_Key) → user approved → the remaining 14 files were converted in parallel, one fork subagent each → main session validated and fixed all outputs |
| Rendering | `pdftoppm -r 80 -png` (100 dpi for the scanned 2025_Topic_3_Key; illegible pages re-rendered at higher dpi) |
| Output | `data/<year>/json/<original PDF name>.json`, alongside `pdf/`, same file name as the PDF |

---

## Prompt

Convert every answer-key PDF under `data/*/pdf/` into one JSON file. Keep the source file name (only change the extension to `.json`) and put it in a new `json/` folder in the same year directory.

### Schema

```ts
type key_detail_type = {key: string, point: number}
type key_type = key_detail_type[][]
type question_part = {part: string, stem: string, key_complete?: string, key_breakdown?: key_type, total_point: number, children?: question_part[]}
type exam = question_part[]
```

Example:

```json
[
  {
    "part": "1",
    "stem": "In 1987, Charles Pedersen won the Nobel Prize in Chemistry for his discovery of crown ethers. ...",
    "total_point": 15,
    "children": [
      {
        "part": "a",
        "stem": "<img alt='an illustration of the structure of 18-crown-6 ether'> Given that cations can be found inside crown ether, why do you think that these large molecules bind the small ions so well? Explain your reasoning in 2-3 sentences.",
        "key_complete": "Due to the significant electronegativity difference between oxygen and carbon, the $C-O$ bonds in the ring are highly polarized, ...",
        "key_breakdown": [
          [{"key": "mentioning electronegativity difference or bond polarity", "point": 1},
           {"key": "only mentioning the lone pairs on oxygen", "point": 0.5}],
          [{"key": "mentioning attraction between positive cations and partially negative-charged oxygens", "point": 1}]
        ],
        "total_point": 2
      }
    ]
  }
]
```

### Source Layout

- Black text is the question stem; red regular text is the complete answer; bold red "+N point(s) for …" lines are the scoring rubric; inline "(+N point)" marks show where points are awarded.
- Problems are headed "Problem #N: (X points)"; parts are a/b/c…, sub-parts i/ii/iii…, each ending with "(N points)".
- Some formulas are equation-editor objects that pdftotext extracts as garbage, and some PDFs are scans. **Render every page to an image and transcribe page by page from the images**; do not rely on text extraction.

### Structure Rules

1. Each Problem is a top-level `question_part` (`part: "1"`); parts a/b/c and sub-parts i/ii go into `children` by level.
2. Only leaf nodes have `key_complete` / `key_breakdown`; parent nodes have only `part`, `stem`, `total_point`, `children`.
3. Omit the exam instructions on the cover page and any Scratch Paper pages.
4. Transitional paragraphs and shared data tables between parts go into the `stem` of the part that immediately follows.
5. If i/ii/iii are answer choices to circle rather than separately scored parts, write them into the `stem` instead of splitting them into children.
6. If the source gives no point value for a parent node, use the sum of its children.

### Content Rules

1. **Transcribe verbatim**: do not fix spelling mistakes, typos, or questionable answer diagrams, and do not add derivations or answers the key does not contain (where the key gives no answer, write "(The answer key does not show …)").
2. **Formulas and chemical formulas** use LaTeX `$...$`, e.g. `$\Delta E_n = -3.27\times10^{-17}\,J$`, `$NH_4ClO_4$`. Tables may be written as text.
3. **Images** become `<img alt='specific description of the image'>`; when the answer itself is a drawing (spectrum, resonance structures, Lewis structure, orbital diagram, etc.), put it in `key_complete`.
4. `key_complete` is the full red solution with **point labels such as "(+N point)" removed**; keep grading notes ("work does not need to be shown", "coefficients may be a constant multiple", "follow-through from part (c)", deduction rules, etc.) in `key_complete`.

### Scoring Rules (key_breakdown)

- **Groups in the outer list are additive; items within an inner list are mutually exclusive — only one can be earned.** For each leaf, the sum of each group's maximum must equal `total_point`.
- `key` states the scoring condition itself, without "+1 point for", e.g. "mentioning external voltage".
- When bold rubric lines exist, they take precedence; when only inline "(+1 point)" marks exist, derive the scoring points from them.
- Partial credit becomes mutually exclusive options in the same group, e.g. `[full statement 1, only mentions lone pairs 0.5]`.
- Alternative solutions (OR / Alternate) are merged into one scoring point or placed in the same exclusive group.
- "+1 each, max N points" or "any two of three answers": split into several exclusive groups, or put tiered options in one group (e.g. `[3 correct 3, 2 correct 2, 1 correct 1]`).
- Rules like "circled correctly but no reasoning = 0 / wrong reasoning = 1": write as exclusive options in one group, 0-point options allowed.
- **No negative points**; deduction-only rules ("-0.5 for each incorrect rationale") are kept only in `key_complete`.
- Parts with no rubric at all: one full-credit group, with "the key gives no point breakdown" noted in `key`; when the key lists a clear number of concepts/items, split the points evenly across them.

### Validation

- For every leaf: sum of each group's maximum = `total_point`; for every parent: sum of children = `total_point`.
- On a mismatch, re-check the source page to decide whether it is a transcription error or an inconsistency in the source; **if the source itself is inconsistent, keep the source's stated value** and list it in the report.
- Check for leftover "(+N point)" labels, negative points, and stray `\"` escapes (when generating with Python `r"..."` strings, `\"` keeps the backslash).

---

## Source Point Inconsistencies Found in This Run (source values kept)

| File | Location | Stated in source | Sum of parts / rubric |
|---|---|---|---|
| 2024_Individual_Exam_Key | P1 / P5 | 11 / 12 | 12 / 11 |
| 2024_Topic_1_Key | P2 / P7 | 14 / 9 | 15 / 8 |
| 2024_Topic_2_Key | P2; 4f; whole exam | 14; 5; cover says 100 | 13; 6; problems sum to 101 |
| 2025_Team_Exam_Key | 4c | 6 | 7 (so P4 sums to 18, stated 19) |
| 2025_Topic_2_Key | 1d | 4 | 3.5 |
| 2026_Team_Exam_Key | 1c / 3a | 2 / 3 | 3 / 2 |

## Open Items

- The story background on Topic exam cover pages (after the exam instructions, e.g. the murder-mystery setup in 2024 Topic 3) is currently not included; the schema has no exam-level context field.
