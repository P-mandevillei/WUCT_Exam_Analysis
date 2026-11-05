# Data dictionary review

Reviewed November 5, 2026. The CSV keeps its original four columns: `VariableName,Category,Type,Definition`. There are **44 distinct variable families in 98 rows**, compared with 74 families in 105 original rows. Repeated names with different categorical labels are intentional. Duplicate `(VariableName, Type)` pairs are not.

The selection criterion is whether a feature describes an understandable, observable choice in chemistry question design. The review consolidates duplicates, replaces vague ratings with more specific demands, and distinguishes presented material from required solution operations. It adds 13 variable families. It does not extract feature values, change exam content, or estimate effects on student performance.

## Coding conventions

- **Unit:** one scored subpart, identified by `qid`. Split separately scored tasks when possible. Use the question JSON tree to reconstruct ancestors and reading order. An unscored shared stem supplies context, not an additional scored observation. The existing flattened `parent_part` label is not globally unique and should not be used alone to reconstruct ancestry.
- **Effective stem:** the scored prompt plus the inherited instructions, passages and conditions relevant to that subpart. Include each relevant passage once. Do not include unrelated sibling tasks, other branches, answer keys or a reference solution in the stem. Supplied alternatives are handled separately. Shared text is counted for each scored subpart that needs it, since each subpart is a separate observation.
- **Evidence:** code task demands from the prompt and scoring requirements together. Use a documented shortest accepted solution for solution-operation counts. Record the solution and brief coding rationale with the annotation so another reviewer can reproduce the count. Alternative accepted methods can change counts; use the same adjudication policy throughout the dataset. Do not infer demand from student scores or from the prompt verb alone.
- **Values:** Boolean features use nullable True/False or 1/0. Numeric counts are nonnegative integers, except normalized position, option-length CV and lexical-overlap ratios. `Interconnectedness` and `PhenomenonUse` have explicit ordinal levels. Use null for not applicable or unavailable, rather than treating either as False or zero; record the reason in annotation notes. `OptionCount=0` is a meaningful absence of alternatives.
- **Categorical families:** `ResponseFormat` and `CognitiveProcessType` are single-label per scored subpart. `DistractorErrorType` is single-label **per wrong alternative**. `KnowledgeType`, `Topics`, `Representation` and `ResponseDemand` are multi-label, encoded as one 0/1 column per listed label. The 12 `eqp_` variables are independent Boolean features. In the dictionary, `Type` contains a categorical label or `/` for a scalar feature; it is not a second data-type column.
- **Per-option values:** retain option identifiers and the correct/wrong role for `StemOptionOverlap` and `DistractorErrorType`. A written answer key or scoring rubric is not a supplied answer alternative. Inline pairs such as HIGHER/LOWER are alternatives. For a mixed response, option features describe its selected component only.
- **Missing source information:** use original exam material when possible to judge figures and typography. An image alt description can identify a representation mode when sufficient, but it is not extra student-facing text for `QWord`. If a figure, source formatting or solution is insufficient to judge a feature, record missingness rather than guessing.
- **Topic coverage:** the 18 distinct original topic labels are retained, with the exact duplicate removed. They are a starting vocabulary, not an exhaustive inventory of WUCT chemistry. An uncaptured required topic needs a defined new label before final topic coding; do not use all-zero topic flags to mean missing coverage. Do not automatically tag an umbrella topic whenever a narrower label applies. Topic counts or broad content groups can be derived for reports after the vocabulary is completed and frozen.

### Length and lexical-overlap rules

For `QWord` and the option counts underlying `OptionLengthCV`, strip markup and item/option labels, replace each complete inline or displayed math expression, chemical formula and standalone number with one token, then count remaining whitespace-delimited tokens containing a letter. Ignore punctuation-only tokens. Use the same tokenizer version for all years. `QWord` is now an **effective-stem** count, so it requires recoding if earlier counts used only the local JSON node.

`OptionLengthCV` uses population standard deviation divided by mean. Equal-length alternatives give 0. It summarizes length variation across all alternatives and cannot establish that the key is longer. Keep the underlying option token counts in annotation work if useful; do not add them, max/min ratios and the CV as separate default predictors of the same length construct.

For `StemOptionOverlap`, remove complete formulas and equations, strip markup and labels, lowercase, split remaining text into Unicode alphabetic words, and use **sets of unique words**, with no stemming or synonym expansion. Remove this fixed stopword list from both texts:

```text
a an the and or but if then than as at by for from in into of on onto
to with without about between through during before after above below
is are was were be been being am do does did have has had can could
may might shall should will would it its this that these those there
here which what who whom whose where when how each any some all both
either neither following given shown using use used
```

Keep negation and absolute terms such as `not`, `never`, `only` and `must`. Divide the size of the stem/option set intersection by the size of the option set. An empty option set gives null, not zero. This is a surface-language measure; high overlap can reflect necessary chemistry terminology and is not automatically a flaw. Key overlap, distractor mean/max overlap and a key-minus-distractor difference can be derived from these per-option values instead of defining redundant families.

For `DistractorErrorType`, use the most specific supported cause. For example, a reversed stoichiometric ratio is `mole_ratio`, not the broader `direction` or `unit_error`. If different causes remain equally plausible, use `undetermined`. A reproducible wrong calculation supports an error rationale; it does not prove how frequently students make that error. Keep the rationale or evidence with each annotation.

## Consolidations and removals

| Original entries | Decision and reason |
| --- | --- |
| `QCharacter`, `QWord` | Keep `QWord` as the primary stem-length measure. Character count is a closely related length proxy. |
| `AnswerCharacter`, `AnswerWord`, `similar_length` | Replace with `OptionLengthCV`. This makes option-length homogeneity reproducible and avoids redundant raw and thresholded length features. |
| `NoMath`, `Calculation` | Keep and clarify `Calculation`. The old `NoMath` definition mixed numerical, symbolic and equation demands, so existing values should be recoded rather than simply inverted. |
| `SingleFormula`, `MultipleFormula` | Replace both with `NumEquations`. Zero, one and multiple required relations can be derived without multiple overlapping indicators. |
| `max_six_steps`, `NumSteps` | Keep `NumSteps`; remove the threshold flag and any universal six-step quality rule. |
| `no_all_above`, `AllNoneAbove` | Keep `AllNoneAbove`, covering both all and none. The old variables were related, but not exact inverses because one covered only all. |
| `no_complex_k`, `TypeKFormat` | Keep `TypeKFormat`; remove the inverse flag. |
| `KnowledgeType`, `knowledge_dim` | Merge into `KnowledgeType`, including metacognitive knowledge. Use multi-label dimensions instead of an unsupported highest-knowledge hierarchy. |
| `CognitiveProcessType`, `cognitive_process` | Merge into `CognitiveProcessType`, including evaluate and create. Clarify that routine comparison is not automatically analysis. |
| `KnowledgeSubtype`, `CognitiveProcessSubtype` | Remove unresolved `See_Table_S2/S3` placeholders. They are unusable without a complete operational code list and largely repeat the retained dimensions at a finer level. |
| `GraphDiagram`, `ChemicalStructure`, `Image`, `Equation`, `Equilibria`, `Table`, `Figure`, `MolecularFormula`, `ReactionArrow` | Consolidate presentation modes into `Representation`. Avoid umbrella image/figure flags and separate indicators for pieces of a symbolic expression. Required equation use remains distinct in `NumEquations`. |
| `TranslatingRepresentation`, `CrossRepresentation` | Keep `CrossRepresentation`, requiring an actual connection between modes rather than merely different-looking input and output. |
| `Ordering`, `Evaluating`, `Explaining`, `ExecutingQualitative` | Replace standalone overlapping task flags with `ResponseDemand` labels. Broad qualitative execution is represented through specific outputs such as naming, reaction writing and drawing/labeling, together with the retained knowledge/process dimensions. |
| `Skill_InfoProcessing`, `Skill_ProblemSolving`, `Skill_CriticalThinking` | Remove broad skill judgments. Their observable elements are covered by interpreting data, judging claims, justifying, designing investigations and the cognitive-process family. These are conceptual consolidations, not lossless binary conversions. |
| `clear_concise` | Remove the bundled subjective rating. Length, extraneous data and whether the stem specifies a standalone target provide more concrete writing guidance. |
| `plausible_choices` | Replace the all-or-nothing plausibility judgment with per-distractor error rationales in `DistractorErrorType`. Lack of a documented error does not justify calling an option implausible. |
| `FillInBlank` | Consolidate the response-mode distinction into `ResponseFormat`. A blank may request a number, name or explanation; the actual demand is coded separately. |
| `BookChapter`, `BookSection` | Keep the content vocabulary in `Topics` rather than additional overlapping labels tied to an unspecified textbook edition. |
| Duplicate `Topics / Aqueous reactions` | Remove the exact duplicate. Keep other distinct topic labels; narrow `Periodic trends` to avoid automatically repeating `Ionization energy`. |
| `ConceptsCrossed` | Remove the count based on an undefined coarse-topic vocabulary. Do not equate a fine-topic count with integrated use of core ideas. |
| `Numbers` | Remove raw numeral presence. Formula subscripts and item labels make this a weak demand measure; numerical operations and information inputs have explicit definitions. |
| `Bold`, `Italic`, `Caps`, `Underline`, `Parentheses` | Remove generic typography/punctuation indicators. Chemical notation can trigger them without a meaningful writing decision. Keep the focused, conditional `negative_emphasis` feature. |

`NotQuestion` and `negative_emphasis` remain separate: the first asks whether the task is negative; the second asks whether that negative target is visibly emphasized. Likewise, representation **presence** and required cross-representation **use**, or topic **content** and an epistemic **reasoning lens**, describe different writing decisions and are not duplicates.

## Evaluation of the proposed text features

| Proposal | Decision |
| --- | --- |
| Negative stem | Covered by expanded `NotQuestion`. Match the meaning of the requested task, not arbitrary negation anywhere in the text. |
| Question length; stem word count; sentence count | Keep effective-stem `QWord` as one primary reading-length measure. Do not add closely related total-length and sentence-count proxies by default. |
| Number of options | Add `OptionCount`; do not assume there are four. |
| Option-length homogeneity | Add `OptionLengthCV` in place of the subjective flag. Do not interpret dispersion as evidence that the key is longer. |
| Parallel option syntax | Do not add exact part-of-speech-template matching. Grammar cues are covered by `no_grammar_cues`; formula and numerical alternatives make an exact text-template test brittle. |
| All/none of the above | Already represented by `AllNoneAbove`; remove the partly overlapping inverse flag. |
| Absolute terms | Add `AbsoluteTermCount`; treat it as wording, not proof of a flaw. |
| Stem-key and stem-distractor overlap | Add one per-option family, `StemOptionOverlap`, with fixed normalization. Derive role-specific summaries as needed. |
| Key-nearest-distractor gap | Exclude the embedding score. The proposed cosine difference does not specify a common comparison anchor, and a repaired embedding score would still be hard for writers to interpret. |
| Distractor-distractor similarity | Exclude embedding similarity. Similarity is model-dependent and does not identify whether the shared feature is a misconception, a harmless template or an invalid cue. |
| Interconnectedness | Retain and clarify `Interconnectedness` as the current scored subpart's incoming dependence. |
| Farthest retention distance | Add `FarthestRetentionDistance` with a defined displayed-node order and intervening-node count. It measures separation, not actual retention effort. |
| Number of steps; equations; information chunks | Keep clarified `NumSteps` and `InfoChunks`; add `NumEquations`. Remove the unsupported universal difficulty threshold from the chunk definition. |
| Calculation required | Already represented by clarified `Calculation`. Equation setup and numerical evaluation are different demands. |
| Unit conversion; mole ratio | Add `UnitConversion` and `MoleRatio`; define their boundaries so one does not merely repeat the other. |
| Extraneous data | Retain and clarify `ExtraneousData`. Check accepted solutions rather than assuming any value omitted by one worked answer is extraneous. |
| Representation type; cross-representation required | Consolidate display flags into `Representation`; retain `CrossRepresentation` for necessary translation. |
| Number of topics; fine topic; coarse topic; concept tag | Keep one fine-topic family, `Topics`. Do not add duplicate content taxonomies or a count as another default feature. An actual coarse mapping can be introduced later for reporting if needed. |
| Task type: recall, skill, core-idea use | Adapt into specific `ResponseDemand` outputs plus `PhenomenonUse`. The three broad labels mix task form and reasoning purpose and are not mutually exclusive for mixed tasks. |
| Distractor error type | Add `DistractorErrorType` per wrong alternative, with evidence and an `undetermined` category. Do not define implausible as absence of a documented error. |
| Cognitive complexity | Defer the named Knaus-Murphy-Blecking-Holme rating. A citation alone is not an operational scale, and its levels cannot be substituted with Bloom levels, step counts or percent-correct. A future addition needs the full rubric, scoring rules and calibration examples. |
| Scientific practice elicited | Defer a formal 3D-LAP flag. Its practice-specific criteria differ by response format and must all be checked; the new response-demand labels are not substitutes for that checklist. |
| Concepts crossed | Do not retain a second undefined coarse-topic count. Multiple topic tags alone do not establish integrated reasoning across core ideas. |

## Evaluation of the attached picture

The picture is useful for identifying **what response earns credit**: a prediction, ranking, classification, direct count, equation setup, name, reaction, drawing, description or definition. These are understandable actions that writers can deliberately change. Their useful distinctions are incorporated into `ResponseDemand`. Pure numerical work is already captured by `Calculation` and `NumEquations`, so it does not get an additional duplicate calculation-demand label. Historical recall is grouped with other factual recall; non-content responses have a filtering label.

The image appears to reproduce the non-3D task taxonomy in Greco, Ellias and Stowe's [What Counts in General Chemistry?](https://pubs.acs.org/doi/10.1021/acs.jchemed.6c00309). In that study, this coding followed a separate 3D-LAP review. Thus, its categories should not be treated as an exhaustive taxonomy of all chemistry questions or as an ordered difficulty scale. A request to predict, compare, draw or calculate can also require explanation. The project adaptation codes those outputs independently and captures rewarded reasoning with `justifying` and the separate `PhenomenonUse` rule. It is not a reproduction of the published instrument.

Examples of the intended distinctions:

| Writing choice | Resulting coding distinction |
| --- | --- |
| Ask for an equation setup, then change the question to require a numerical value | `equation_setup_only` describes the first output; `Calculation` becomes True for the numerical task. `NumEquations` may remain 1 in both. |
| Ask students to rank boiling points, then add credit for a molecular explanation | `ranking` remains present; `justifying` is added. `PhenomenonUse` can increase from 1 to 2 when the reasoning explicitly links a chemical model to the physical behavior. |
| Give a particle picture alongside a formula, then require students to infer the formula from that picture | Presentation modes can remain unchanged; `CrossRepresentation` changes only when the connection is necessary. |
| Move a needed shared condition farther from a subpart | `FarthestRetentionDistance` increases even if the dependence level in `Interconnectedness` stays the same. For source A, intervening B and C, and current D, the distance is 2. |

The full [3D-LAP paper and protocol](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0162333) require all criteria for a scientific practice and distinguish constructed from selected responses. This is why `PhenomenonUse` is explicitly a project rule rather than a formal practice rating. The [Knaus et al. cognitive-complexity instrument](https://pubs.acs.org/doi/10.1021/ed900070y) is likewise a separate rubric, not another name for the retained Bloom process categories.

## Validation and scope

The revised CSV was authored and round-tripped through the spreadsheet runtime and checked for four-column structure, nonempty fields, supported data-type labels and unique feature/label pairs. A separate CSV-reader check verifies the saved file. Representative surface and task-demand definitions were visually reviewed. All 18 distinct original topic labels and all 12 original `eqp_` definitions were retained. The feature-extraction notebook currently builds the exam table and does not reference the removed feature names, so no extraction code was changed.

These definitions still need a small coding pilot across exam types before large-scale annotation. That pilot should resolve missing topic coverage and check agreement on reference-solution steps, relevant inherited context and reasoning demands. The revision establishes a codebook; it does not claim that a feature changes difficulty or that the adapted codes have already been validated on WUCT responses.
