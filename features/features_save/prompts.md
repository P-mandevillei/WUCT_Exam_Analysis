# selectionCount:
Extract the following features from high-school chemistry tournament exams ("features/exams_df_simplified.csv"):
1. `selectionCount`: Number of explicit answer choices students could select from. 0 if the question does not contain a multiple choice component; >=2 if the question does contain a multiple choice component, including a question asking true/false.
2. `requiresConstruction`: `True` if the student must independently supply the scored response, such as a number, text, equation or drawing, without supplied answer alternatives; `False` if the question is a pure multiple choice question. This could involve questions with multiple requirements as long as one of those requires formulating a response; a multiple choice component does not exclude a question from this category. `selectionCount > 0` is a necessary but not sufficient condition for `requiresConstruction = False`; `selectionCount = 0` implies `requiresConstruction = True`.

The exam keys are encoded using the following rules: "
type key_detail_type = {key: string, point: number}
type key_type = key_detail_type[][]
Example:
"key_complete": "Due to the significant electronegativity difference between oxygen and carbon, the $C-O$ bonds in the ring are highly polarized, ...",
"key_breakdown": [
  [{"key": "mentioning electronegativity difference or bond polarity", "point": 1},
    {"key": "only mentioning the lone pairs on oxygen", "point": 0.5}],
  [{"key": "mentioning attraction between positive cations and partially negative-charged oxygens", "point": 1}]
]
`key_complete` is the full solution. `key_breakdown` is scored as follows:
- **Groups in the outer list are additive; items within an inner list are mutually exclusive — only one can be earned.** For each leaf, the sum of each group's maximum must equal `total_point`.
- `key` states the scoring condition itself, e.g. "mentioning external voltage".
- Partial credit becomes mutually exclusive options in the same group, e.g. `[full statement 1, only mentions lone pairs 0.5]`.
- Alternative solutions (OR / Alternate) are merged into one scoring point or placed in the same exclusive group.
"

Respond with a csv file "selectionCount.csv" placed in the "features/features_save" folder. The csv should include the following columns:
- qid: str
- selectionCount: int
- requiresConstruction: bool

# notQuestion:
Extract the following feature from high-school chemistry tournament exams ("features/exams_df_stem_only.csv"):
- `notQuestion`: True when the stem asks for an exception, absence or impossibility using not, except, cannot, never, false, incorrect or an equivalent negative construction. Code semantic scope, not a substring match; ignore chemical names such as nitric and incidental negation in background information.

Respond with a csv file "notQuestion.csv" placed in the "features/features_save" folder. The csv should include the following columns:
- qid: str
- notQuestion: bool

# negativeEmphasis:
For each of the stem with `notQuestion=True` in `features/features_save/notQuestion.csv`, code the feature `negativeEmphasis` as follows:
True if every word that changes the target to an exception or negative is visibly emphasized with bold, capitals or underlining; False if any is not. NA when notQuestion=False or the source does not preserve enough formatting to judge.
To find the source pdf for a question, go to the `data` folder, the subfolder corresponding to the exam year, then the `pdf` folder within, and then open the pdf file that corresponds to the exam type. Traverse the exam tree to find the specific question stem.
For example, a question with `qid = "2024-Individual_Exam-2a"` maps to the pdf file `data/2024/pdf/2024_Individual_Exam_Key.pdf`, and the question 2a in that pdf. This is formatted as follows in the pdf: "Problem #2: (11 points)
The Downs Cell is an electrolytic cell used for the commercial preparation of liquid sodium
metal.
a. What is the defining feature of electrolytic cells? (2 points)" The stem corresponding to question 2a is "What is the defining feature of electrolytic cells?", while the stem "The Downs Cell is an electrolytic cell used for the commercial preparation of liquid sodium
metal." corresponds to question 2.
Respond with a csv file "negativeEmphasis.csv" placed in the "features/features_save" folder. The csv should include the following columns:
- qid: str
- negativeEmphasis: bool

# suppliedAlternatives and numericAlternatives:
Extract the following features from high-school chemistry tournament exams for questions with `selectionCount>0` ("features/exams_df_selection_ct.csv"):
1. `suppliedAlternatives`: Extract the explicit student-selectable alternatives for the current scored component from the original prompt and relevant shared instructions. Return a list (type `{content: string, identifier: string}[]`) of each alternative with its identifier, preserving its displayed order, text and presented material. Example: stem="A. $NH_4^+$; B. $Mg^{2+}$", return=`[{content: "$NH_4^+$", identifier: "A"}, {content: "$Mg^{2+}$", identifier: "B"}]`. Identifier fields can be empty for choices not labeled in the stem (example: True/False). Include inline pairs and true/false choices; keep K-type combinations as single alternatives and retain any separately enumerated statements they reference. Exclude answer keys, rubric entries and blanks requiring a constructed response. Return an empty list when no alternatives are supplied. The returned list length should be equal to `selectionCount`.
2. `numericAlternatives`: From `suppliedAlternatives`, identify whether the alternatives are comparable numerical answers. Preserve displayed order and convert each comparable value to a common unit, retaining its sign, exponent and original unit. Return the common unit and a list of canonicalized numeric values (type `{unit: string, values: number[]}`). Mark nonnumeric or incomparable sets as not applicable rather than inventing values. 

Respond with a csv file "alternatives.csv" placed in the "features/features_save" folder. The csv should include the following columns:
- qid: str
- suppliedAlternatives: json string
- numericAlternatives: json string

# standaloneStem
Extract the following features from high-school chemistry tournament exams ("features/exams_df_simplified.csv") for questions with `selectionCount>0` ("features/exams_df_selection_ct.csv"):
`standaloneStem`: For a selected- or mixed-response component (selectionCount>0), True if the stem specifies the problem and the requested response without needing to read alternatives; False for a stem such as "Which statement is correct?" whose actual task depends on its alternatives. NA for a wholly constructed response.

The exam keys are coded using the following rules: "
type key_detail_type = {key: string, point: number}
type key_type = key_detail_type[][]
Example:
"key_complete": "Due to the significant electronegativity difference between oxygen and carbon, the $C-O$ bonds in the ring are highly polarized, ...",
"key_breakdown": [
  [{"key": "mentioning electronegativity difference or bond polarity", "point": 1},
    {"key": "only mentioning the lone pairs on oxygen", "point": 0.5}],
  [{"key": "mentioning attraction between positive cations and partially negative-charged oxygens", "point": 1}]
]
`key_complete` is the full solution. `key_breakdown` is scored as follows:
- **Groups in the outer list are additive; items within an inner list are mutually exclusive — only one can be earned.** For each leaf, the sum of each group's maximum must equal `total_point`.
- `key` states the scoring condition itself, e.g. "mentioning external voltage".
- Partial credit becomes mutually exclusive options in the same group, e.g. `[full statement 1, only mentions lone pairs 0.5]`.
- Alternative solutions (OR / Alternate) are merged into one scoring point or placed in the same exclusive group.
"

Respond with a csv file "standaloneStem.csv" placed in the "features/features_save" folder. The csv should include the following columns:
- qid: str
- standaloneStem: bool

# allNoneAbove
Extract the following features from high-school chemistry tournament exams ("features/exams_df_alternatives_only.csv"):
1. `allNoneAbove`: True if any supplied alternative means all of the above or none of the above; False if alternatives are supplied but neither appears. NA when no alternatives are supplied.
Respond with a csv file "allNoneAbove.csv" placed in the "features/features_save" folder. The csv should include the following columns:
- qid: str
- allNoneAbove: bool

# logicTwist
Extract the following features from high-school chemistry tournament exams ("features/exams_df_simplified.csv"):
1. `logicTwist`: Consider any supplied alternative in the question stem or the constructed answer in the answer key. True if any of them states that the information is insufficient to determine an answer, or if any of them contradicts with information stated by the question stem; False otherwise.
The exam keys are coded using the following rules: "
type key_detail_type = {key: string, point: number}
type key_type = key_detail_type[][]
Example:
"key_complete": "Due to the significant electronegativity difference between oxygen and carbon, the $C-O$ bonds in the ring are highly polarized, ...",
"key_breakdown": [
  [{"key": "mentioning electronegativity difference or bond polarity", "point": 1},
    {"key": "only mentioning the lone pairs on oxygen", "point": 0.5}],
  [{"key": "mentioning attraction between positive cations and partially negative-charged oxygens", "point": 1}]
]
`key_complete` is the full solution. `key_breakdown` is scored as follows:
- **Groups in the outer list are additive; items within an inner list are mutually exclusive — only one can be earned.** For each leaf, the sum of each group's maximum must equal `total_point`.
- `key` states the scoring condition itself, e.g. "mentioning external voltage".
- Partial credit becomes mutually exclusive options in the same group, e.g. `[full statement 1, only mentions lone pairs 0.5]`.
- Alternative solutions (OR / Alternate) are merged into one scoring point or placed in the same exclusive group.
"
Respond with a csv file "logicTwist.csv" placed in the "features/features_save" folder. The csv should include the following columns:
- qid: str
- logicTwist: bool

# representation
Extract the following features from high-school chemistry tournament exams ("features/exams_df_simplified.csv"):
- `representationSymbolic`: Presented chemical formulas, structures, reaction equations, orbital notation or mathematical relations. A chemical formula in text qualifies.
- `representationParticulate`: Presented atom, ion or molecule particle diagrams showing microscopic entities or their distributions. A structural formula alone is symbolic.
- `representationMacroscopic`: Presented bulk-scale observations, photographs or depictions of substances and physical or chemical changes, such as a precipitate or color change. Merely mentioning a substance does not qualify.
- `representationTable`: Presented information organized in labeled rows and columns. An answer blank arranged in a grid without given data is not a presented data table.
- `representationGraph`: Presented plot relating variables through axes, data points or curves, including a plot the student must complete if axes or other graphical information are supplied.
- `representationOtherDiagram`: Presented informative schematic not covered by the other modes, such as an apparatus layout, flow diagram or discrete energy-level diagram. Exclude decorative images; do not also use this as an umbrella tag for a graph or particle diagram.
- `crossRepresentation`: True only when a correct solution must translate or connect information between at least two representation modes defined by representation, such as interpreting a graph to construct an equation or a particle diagram to infer a formula. False when modes merely coexist or a numeric answer is entered after a calculation without a required representational translation.

The exam keys are coded using the following rules: "
type key_detail_type = {key: string, point: number}
type key_type = key_detail_type[][]
Example:
"key_complete": "Due to the significant electronegativity difference between oxygen and carbon, the $C-O$ bonds in the ring are highly polarized, ...",
"key_breakdown": [
  [{"key": "mentioning electronegativity difference or bond polarity", "point": 1},
    {"key": "only mentioning the lone pairs on oxygen", "point": 0.5}],
  [{"key": "mentioning attraction between positive cations and partially negative-charged oxygens", "point": 1}]
]
`key_complete` is the full solution. `key_breakdown` is scored as follows:
- **Groups in the outer list are additive; items within an inner list are mutually exclusive — only one can be earned.** For each leaf, the sum of each group's maximum must equal `total_point`.
- `key` states the scoring condition itself, e.g. "mentioning external voltage".
- Partial credit becomes mutually exclusive options in the same group, e.g. `[full statement 1, only mentions lone pairs 0.5]`.
- Alternative solutions (OR / Alternate) are merged into one scoring point or placed in the same exclusive group.
"
Respond with a csv file "representation.csv" placed in the "features/features_save" folder. The csv should include the following columns:
- qid: str
- representationSymbolic: bool
- representationParticulate: bool
- representationMacroscopic: bool
- representationTable: bool
- representationGraph: bool
- representationOtherDiagram: bool
- crossRepresentation: bool

# question demands
Extract the following features from high-school chemistry tournament exams ("features/exams_df_simplified.csv"):

| VariableName | Category | Type | Definition |
| ------------ | -------- | ---- | ---------- |
| ktAFactual |  | Boolean | Required factual knowledge: terminology, symbols, conventions or discrete facts. Do not tag facts mentioned only in background. |
| ktBConceptual |  | Boolean | Required conceptual knowledge: relationships among concepts, principles, classifications, models or theories. |
| ktCProcedural |  | Boolean | Required procedural knowledge: how to carry out a method, algorithm, technique or sequence, or criteria for selecting a method. |
| ktDMetacognitive |  | Boolean | Required awareness or evaluation of a student's own learning, reasoning strategies or choice of approach. An ordinary request to explain chemical reasoning does not qualify. |
| cognitiveProcessType | cp1Remember | Categorical | Highest required scored cognitive process is retrieving or recognizing previously learned information. Single label; code from the task and scoring requirements, not from its command verb alone. |
| cognitiveProcessType | cp2Understand | Categorical | Highest required scored cognitive process is interpreting, exemplifying, classifying, summarizing, inferring, comparing or explaining meaning. Routine comparison alone does not establish analysis. Single label. |
| cognitiveProcessType | cp3Apply | Categorical | Highest required scored cognitive process is executing or selecting an established procedure for the given situation. A purely qualitative procedure can qualify. Single label. |
| cognitiveProcessType | cp4Analyze | Categorical | Highest required scored cognitive process is differentiating relevant components, organizing relationships or determining how parts contribute to a whole; more than simply comparing properties. Single label. |
| cognitiveProcessType | cp5Evaluate | Categorical | Highest required scored cognitive process is judging a claim, method or conclusion against explicit scientific criteria or evidence. Merely recognizing a true or false fact does not establish evaluation. Single label. |
| cognitiveProcessType | cp6Create | Categorical | Highest required scored cognitive process is generating, planning or producing a new coherent design, model or solution beyond reproducing a taught representation or routine algorithm. Single label. |
| resDemandFactRecall |  | Boolean | A scored response retrieves a discrete fact or historical event. Do not tag incidental intermediate acts. Use defining or describing for those more specific outputs. |
| resDemandDefining |  | Boolean | A scored response supplies or selects the meaning of a scientific term, or the term matching a definition.   |
| resDemandDescribing |  | Boolean | A scored response supplies or selects observable features or details of a substance, experiment, technique or process. Description alone does not imply a causal explanation.   |
| resDemandPredicting |  | Boolean | A scored response supplies or selects a qualitative outcome or behavior under specified conditions. Use ranking or classifying instead when the requested output is entirely an ordering or class assignment. A numerical result obtained solely by routine calculation does not receive this label.   |
| resDemandRanking |  | Boolean | A scored response orders entities, processes or properties by a stated criterion.   |
| resDemandClassifying |  | Boolean | A scored response assigns an entity, reaction or process to a named class, or selects an example of that class.   |
| resDemandJudgingClaim |  | Boolean | A scored response judges the truth, validity or adequacy of a supplied scientific claim, assumption or procedure. Code whether or not justification is requested; cognitiveProcessType depends on the actual reasoning required.   |
| resDemandCounting |  | Boolean | A scored response directly tallies identifiable particles, atoms, bonds, significant figures or similar entities. Does not include calculating an amount from a formula.   |
| resDemandEquationSetupOnly |  | Boolean | A scored response supplies or selects a mathematical relationship or calculation setup without having to evaluate it numerically. Do not tag setup that is only an unscored intermediate in a calculation.   |
| resDemandNaming |  | Boolean | A scored response supplies or selects a chemical name from a formula or structure, or the formula or structure matching a name.   |
| resDemandWritingReaction |  | Boolean | A scored response supplies or selects a balanced reaction, balancing coefficients, reactants or products. A reaction used only as an unscored calculation input does not qualify.   |
| resDemandDrawingLabeling |  | Boolean | A scored response constructs, completes, selects or labels a graph, structure, particle diagram, apparatus diagram or other representation. Chemical naming and reaction-writing outputs use their more specific labels instead.   |
| resDemandInterpretingData |  | Boolean | A scored response extracts a relationship, trend or conclusion from empirical or simulated measurements, a table or a graph. Merely substituting one tabulated value into a formula does not qualify.   |
| resDemandJustifying |  | Boolean | A scored response supplies or selects reasoning that connects a claim, prediction or conclusion to chemical principles, a model or evidence. A bare answer, unsupported assertion or generic show your work instruction without rewarded reasoning does not qualify.   |
| resDemandDesigningInvestigation |  | Boolean | A scored response proposes or selects an investigation or measurement plan, including variables, controls or a method capable of answering a scientific question.   |
| resDemandNonContent |  | Boolean | A scored response targets affect, opinion, proof, logic, or another non-chemistry outcome. Do not assign solely because an ordinary chemistry question uses an everyday context.   |


The exam keys are coded using the following rules: "
type key_detail_type = {key: string, point: number}
type key_type = key_detail_type[][]
Example:
"key_complete": "Due to the significant electronegativity difference between oxygen and carbon, the $C-O$ bonds in the ring are highly polarized, ...",
"key_breakdown": [
  [{"key": "mentioning electronegativity difference or bond polarity", "point": 1},
    {"key": "only mentioning the lone pairs on oxygen", "point": 0.5}],
  [{"key": "mentioning attraction between positive cations and partially negative-charged oxygens", "point": 1}]
]
`key_complete` is the full solution. `key_breakdown` is scored as follows:
- **Groups in the outer list are additive; items within an inner list are mutually exclusive — only one can be earned.** For each leaf, the sum of each group's maximum must equal `total_point`.
- `key` states the scoring condition itself, e.g. "mentioning external voltage".
- Partial credit becomes mutually exclusive options in the same group, e.g. `[full statement 1, only mentions lone pairs 0.5]`.
- Alternative solutions (OR / Alternate) are merged into one scoring point or placed in the same exclusive group.
"

Respond with a csv file "questionDemands.csv" placed in the "features/features_save" folder. The csv should include the following columns:
qid: str
ktAFactual: bool
ktBConceptual: bool
ktCProcedural: bool
ktDMetacognitive: bool
cognitiveProcessType: string, "cp1Remember" | "cp2Understand" | "cp3Apply" | "cp4Analyze" | "cp5Evaluate" | "cp6Create"
resDemandFactRecall: bool
resDemandDefining: bool
resDemandDescribing: bool
resDemandPredicting: bool
resDemandRanking: bool
resDemandClassifying: bool
resDemandJudgingClaim: bool
resDemandCounting: bool
resDemandEquationSetupOnly: bool
resDemandNaming: bool
resDemandWritingReaction: bool
resDemandDrawingLabeling: bool
resDemandInterpretingData: bool
resDemandJustifying: bool
resDemandDesigningInvestigation: bool
resDemandNonContent: bool


# Topics
Extract the following features from high-school chemistry tournament exams ("features/exams_df_simplified.csv"):

| VariableName | Definition |
|---|---|
| molesAndComposition | Requires relating particle counts, moles, molar mass, or mass; determining elemental or mixture composition; or deriving empirical or molecular formulas from composition data. |
| atomicStructureAndIsotopes | Requires determining or interpreting atomic number, mass number, proton/neutron/electron counts, isotopes, or ionic charge. |
| massSpectra | Requires interpreting elemental mass-spectrum peaks and isotopic abundances, or calculating isotope masses, abundances, or average atomic mass. |
| atomicModelsAndExperiments | Requires interpreting evidence from cathode-ray, Millikan oil-drop, or Rutherford scattering experiments, or using that evidence to evaluate historical atomic models. |
| wavesAndLight | Requires relating wavelength, frequency, propagation speed, or photon energy; identifying electromagnetic-spectrum regions; or interpreting light diffraction and interference in single- or double-slit experiments. |
| photoelectricEffectAndPES | Requires relating photon energy to electron ejection, threshold frequency, work function, kinetic energy, or binding energy; or interpreting photoelectron-spectrum peak positions and intensities. |
| matterWavesAndUncertainty | Requires applying de Broglie wavelength or the Heisenberg uncertainty principle, or interpreting electron diffraction and interference as evidence of matter-wave behavior. |
| schrodingerAndParticleInABox | Requires interpreting wavefunctions, probability densities, boundary conditions, or quantized states through the Schrödinger equation, including energy levels and transitions in one-, two-, or three-dimensional particle-in-a-box models. |
| atomicOrbitals | Requires using quantum numbers, orbital shapes, nodes, degeneracy, or orbital energies to characterize hydrogen or multielectron atoms. Use `electronConfiguration` for electron occupancy and filling tasks. |
| atomicSpectraAndBohrModel | Requires interpreting atomic absorption or emission lines through discrete electronic transitions, or calculating hydrogen or hydrogen-like energy levels and transitions using the Bohr model. |
| electronConfiguration | Requires constructing or interpreting atomic or ionic electron configurations or orbital diagrams using the Aufbau principle, Pauli exclusion principle, and Hund’s rule. |
| periodicTrends | Requires comparing or explaining atomic or ionic radii, ionization energies, electron affinities, electronegativities, or related periodic properties using shell structure, shielding, or effective nuclear charge. |
| bondingAndPotentialEnergy | Requires using ionic or covalent bonding, electrostatic interactions, bond lengths, bond energies, or force/potential-energy relationships to characterize bonding or stability. Includes lattice-energy comparisons and electrostatic calculations. |
| lewisStructures | Requires constructing or evaluating Lewis structures, electron counts, formal charges, resonance contributors, or departures from the octet rule. |
| molecularGeometryAndPolarity | Requires applying VSEPR to determine electron-domain or molecular geometry, predicting bond angles, or combining bond polarities and geometry to determine molecular polarity. |
| hybridization | Requires using the localized electron model to assign orbital hybridization or describe localized sigma and pi bonding. |
| molecularOrbitalTheory | Requires constructing or interpreting molecular orbitals, orbital occupancy, bond order, or magnetic behavior for first- and second-row homonuclear or heteronuclear diatomics, or conjugated systems. |
| intermolecularForces | Requires identifying or comparing dispersion, dipole–dipole, hydrogen-bonding, or ion–dipole interactions, or using those interactions to explain physical properties. |
| gasBehavior | Requires applying kinetic molecular theory or gas laws to relate pressure, volume, temperature, amount, particle motion, or gas mixtures; or explaining deviations from ideal behavior through particle volume and interactions. |
| solutionsAndMixtures | Requires determining solution concentrations, dilution or mixing outcomes, solution preparation, or qualitative dissolution behavior. Use more specific fields for colligative properties or equilibrium calculations. |
| colligativeProperties | Requires relating dissolved-particle concentration to vapor-pressure lowering, boiling-point elevation, freezing-point depression, or osmotic pressure, including effects of solute dissociation. |
| absorbanceAndUVVis | Requires interpreting UV–visible absorption or applying absorbance–concentration relationships, including Beer–Lambert calculations and calibration curves. |
| reactionTypesAndRepresentations | Requires distinguishing physical from chemical changes, classifying reactions, or translating among verbal, particulate, molecular, complete ionic, and net ionic representations, including identifying spectator ions. |
| stoichiometry | Requires using balanced-reaction coefficients to relate reactant and product amounts, identify limiting reagents, determine excess quantities, or calculate theoretical, actual, or percent yield. |
| redoxReactions | Requires assigning oxidation numbers, identifying oxidation/reduction or oxidizing/reducing agents, tracking electron transfer, or balancing redox equations. |
| chemicalEquilibrium | Requires interpreting dynamic equilibrium, constructing or manipulating equilibrium expressions, relating equilibrium constants, comparing Q with K, or calculating equilibrium composition using mass balance or ICE tables. Use specific acid–base or solubility fields for routine calculations in those systems. |
| leChateliersPrinciple | Requires predicting or explaining an equilibrium response to changes in concentration, pressure, volume, or temperature, including distinguishing changes in equilibrium position from changes in K. |
| acidBaseEquilibria | Requires applying acid–base theories or determining acid/base strength, conjugate relationships, pH, pOH, ionization, or hydrolysis using strong-acid/base behavior, Ka, Kb, or Kw. Use specific buffer or titration fields for routine tasks in those settings. |
| buffers | Requires identifying or designing a buffer, calculating its pH, evaluating buffer capacity, or predicting its response to added acid/base or dilution using conjugate-pair equilibria. |
| titrations | Requires interpreting or calculating titration behavior, including titration curves, equivalence and half-equivalence points, indicator choice, endpoint measurements, or composition and pH during titration. |
| solubilityRulesAndEquilibria | Requires predicting precipitation using solubility rules or calculating solubility, Ksp, precipitation thresholds, or common-ion and pH effects on solubility. |
| phaseEquilibria | Requires interpreting phase transitions, phase coexistence, phase diagrams, vapor pressure, or boiling conditions; or relating vapor pressure and temperature through Clausius–Clapeyron reasoning. Use `calorimetryAndPhaseChangeEnergy` for heat calculations. |
| heatAndWork | Requires distinguishing heat, work, and internal energy; applying energy-transfer sign conventions or the first law, ΔU = q + w; or calculating pressure–volume work. |
| calorimetryAndPhaseChangeEnergy | Requires using heat capacity, specific heat, calorimetry, or thermal equilibrium to determine heat or temperature changes; or calculating energy associated with phase transitions and heating/cooling curves. |
| reactionEnthalpyAndHessLaw | Requires determining reaction enthalpy, identifying endothermic or exothermic reactions, or combining thermochemical equations, formation enthalpies, or bond energies. Includes Born–Haber cycles when treated as Hess’s-law applications. |
| entropyAndSecondLaw | Requires predicting or calculating entropy changes, interpreting energy or matter dispersal, or applying the second law through system, surroundings, or universe entropy changes. |
| gibbsFreeEnergy | Requires evaluating thermodynamic favorability using Gibbs free energy, enthalpy, entropy, or temperature; or relating free energy to equilibrium constants, reaction composition, or dissolution. |
| reactionRatesAndRateLaws | Requires determining reaction rates from concentration–time information or stoichiometry, or determining or applying empirical rate laws, reaction orders, and rate constants. |
| reactionMechanisms | Requires interpreting elementary steps, identifying intermediates or catalysts, obtaining an overall reaction from a mechanism, or evaluating whether a mechanism explains an observed rate law. |
| activationEnergyAndCatalysis | Requires explaining reaction rates through collisions, activation barriers, temperature, or catalysts; interpreting single- or multistep reaction-energy profiles; or distinguishing kinetic from thermodynamic control. |
| electrochemicalCells | Requires interpreting galvanic or electrolytic cells, identifying electrodes and charge flow, using standard reduction potentials to determine cell voltage or reaction direction, or relating cell potential to thermodynamic favorability. |
| electrolysisAndFaradaysLaws | Requires relating current, time, charge, and electron stoichiometry to quantities of material consumed, deposited, or evolved during electrolysis. |
| eqpPhysicalProperties | Requires identifying, distinguishing, or characterizing a substance through physical properties observable without changing its chemical composition. |
| eqpReactionProperties | Requires identifying, distinguishing, or characterizing a substance through its characteristic chemical reactions or reactivity. |
| eqpComposition | Requires identifying or characterizing matter by the elements, substances, or chemical components it contains and their relative proportions. |
| eqpStructure | Requires using the arrangement, connectivity, or geometry of atoms, ions, or chemical groups to identify or distinguish substances or their properties. |
| eqpParticle | Requires explaining or predicting macroscopic behavior by reasoning about constituent particles and their identities, numbers, sizes, motion, or distribution. |
| eqpInteraction | Requires explaining or predicting behavior through interactions among submicroscopic constituents, including electrostatic attraction, bonding, intermolecular interactions, or interactions among bond dipoles. |
| eqpThermodynamics | Requires explaining or predicting stability, direction, or extent of transformation through energy, entropy, free energy, equilibrium, or exchanges between a system and its surroundings. |
| eqpKinetics | Requires explaining or predicting reaction rates or mechanisms through particle collisions, activation barriers, elementary steps, or other kinetic factors. |

The exam keys are coded using the following rules: "
type key_detail_type = {key: string, point: number}
type key_type = key_detail_type[][]
Example:
"key_complete": "Due to the significant electronegativity difference between oxygen and carbon, the $C-O$ bonds in the ring are highly polarized, ...",
"key_breakdown": [
  [{"key": "mentioning electronegativity difference or bond polarity", "point": 1},
    {"key": "only mentioning the lone pairs on oxygen", "point": 0.5}],
  [{"key": "mentioning attraction between positive cations and partially negative-charged oxygens", "point": 1}]
]
`key_complete` is the full solution. `key_breakdown` is scored as follows:
- **Groups in the outer list are additive; items within an inner list are mutually exclusive — only one can be earned.** For each leaf, the sum of each group's maximum must equal `total_point`.
- `key` states the scoring condition itself, e.g. "mentioning external voltage".
- Partial credit becomes mutually exclusive options in the same group, e.g. `[full statement 1, only mentions lone pairs 0.5]`.
- Alternative solutions (OR / Alternate) are merged into one scoring point or placed in the same exclusive group.
"

Respond with a csv file "topics.csv" placed in the "features/features_save" folder. The csv should include the following columns:
- qid: str
- One column for each of the variables, filled with boolean values: "molesAndComposition
atomicStructureAndIsotopes
massSpectra
atomicModelsAndExperiments
wavesAndLight
photoelectricEffectAndPES
matterWavesAndUncertainty
schrodingerAndParticleInABox
atomicOrbitals
atomicSpectraAndBohrModel
electronConfiguration
periodicTrends
bondingAndPotentialEnergy
lewisStructures
molecularGeometryAndPolarity
hybridization
molecularOrbitalTheory
intermolecularForces
gasBehavior
solutionsAndMixtures
colligativeProperties
absorbanceAndUVVis
reactionTypesAndRepresentations
stoichiometry
redoxReactions
chemicalEquilibrium
leChateliersPrinciple
acidBaseEquilibria
buffers
titrations
solubilityRulesAndEquilibria
phaseEquilibria
heatAndWork
calorimetryAndPhaseChangeEnergy
reactionEnthalpyAndHessLaw
entropyAndSecondLaw
gibbsFreeEnergy
reactionRatesAndRateLaws
reactionMechanisms
activationEnergyAndCatalysis
electrochemicalCells
electrolysisAndFaradaysLaws
eqpPhysicalProperties
eqpReactionProperties
eqpComposition
eqpStructure
eqpParticle
eqpInteraction
eqpThermodynamics
eqpKinetics"

# phenomenonUse
Extract the following feature from high-school chemistry tournament exams ("features/exams_df_simplified.csv").
`phenomenonUse`: TRUE if the scored response must connect chemical principles to observable events, experimental patterns or physical-system behaviors to explain the phenomenon or justify a prediction about it. Hypothetical observable events qualify. FALSE otherwise.

The exam keys are encoded using the following rules: "
type key_detail_type = {key: string, point: number}
type key_type = key_detail_type[][]
Example:
"key_complete": "Due to the significant electronegativity difference between oxygen and carbon, the $C-O$ bonds in the ring are highly polarized, ...",
"key_breakdown": [
  [{"key": "mentioning electronegativity difference or bond polarity", "point": 1},
    {"key": "only mentioning the lone pairs on oxygen", "point": 0.5}],
  [{"key": "mentioning attraction between positive cations and partially negative-charged oxygens", "point": 1}]
]
`key_complete` is the full solution. `key_breakdown` is scored as follows:
- **Groups in the outer list are additive; items within an inner list are mutually exclusive — only one can be earned.** For each leaf, the sum of each group's maximum must equal `total_point`.
- `key` states the scoring condition itself, e.g. "mentioning external voltage".
- Partial credit becomes mutually exclusive options in the same group, e.g. `[full statement 1, only mentions lone pairs 0.5]`.
- Alternative solutions (OR / Alternate) are merged into one scoring point or placed in the same exclusive group.
"

Respond with a csv file "phenomenonUse.csv" placed in the "features/features_save" folder. The csv should include the following columns:
- qid: str
- phenomenonUse: bool

# relevantQuestions
Extract the following feature from high-school chemistry tournament exams ("features/exams_df_ordered.csv").
`relevantQuestions`: Question uid in a list for all previous stems or questions directly supplying a required condition, background knowledge, datum or prior result for the current question. This relevant information must be required by the current question; if full credit for the current question is achievable without a piece of information, that information is not relevant. The relevant questions must occur in the same exam (identified by the exam type and year) as and prior to the current question. Empty list if there is no such item. Stems that are not scored questions should have an empty list.

The exam keys are encoded using the following rules: "
type key_detail_type = {key: string, point: number}
type key_type = key_detail_type[][]
Example:
"key_complete": "Due to the significant electronegativity difference between oxygen and carbon, the $C-O$ bonds in the ring are highly polarized, ...",
"key_breakdown": [
  [{"key": "mentioning electronegativity difference or bond polarity", "point": 1},
    {"key": "only mentioning the lone pairs on oxygen", "point": 0.5}],
  [{"key": "mentioning attraction between positive cations and partially negative-charged oxygens", "point": 1}]
]
`key_complete` is the full solution. `key_breakdown` is scored as follows:
- **Groups in the outer list are additive; items within an inner list are mutually exclusive — only one can be earned.** For each leaf, the sum of each group's maximum must equal `total_point`.
- `key` states the scoring condition itself, e.g. "mentioning external voltage".
- Partial credit becomes mutually exclusive options in the same group, e.g. `[full statement 1, only mentions lone pairs 0.5]`.
- Alternative solutions (OR / Alternate) are merged into one scoring point or placed in the same exclusive group.
"

Respond with a csv file "relevantQuestions.csv" placed in the "features/features_save" folder. The csv should include the following columns:
- qid: string
- relevantQuestions: string[]

# interconnectedness
Extract the following feature from high-school chemistry tournament exams ("features/exams_df_ordered.csv") using the relevant questions list ("features/features_save/relevantQuestions.csv").
`interconnectedness`: Incoming dependence of the current scored subpart within its question tree: 0 = no earlier or shared statement is needed; 1 = required conditions or data come from a shared stem or earlier part, but no earlier answer is needed; 2 = an earlier part answer must be used as an input. A supplied restatement of that result is level 1. Use the highest applicable level. A question with an empty relevantQuestions list will have an interconnectedness of 0; those with a non-empty relevantQuestions list should be inspected to determine an interconnectedness of either 1 or 2.

The exam keys are encoded using the following rules: "
type key_detail_type = {key: string, point: number}
type key_type = key_detail_type[][]
Example:
"key_complete": "Due to the significant electronegativity difference between oxygen and carbon, the $C-O$ bonds in the ring are highly polarized, ...",
"key_breakdown": [
  [{"key": "mentioning electronegativity difference or bond polarity", "point": 1},
    {"key": "only mentioning the lone pairs on oxygen", "point": 0.5}],
  [{"key": "mentioning attraction between positive cations and partially negative-charged oxygens", "point": 1}]
]
`key_complete` is the full solution. `key_breakdown` is scored as follows:
- **Groups in the outer list are additive; items within an inner list are mutually exclusive — only one can be earned.** For each leaf, the sum of each group's maximum must equal `total_point`.
- `key` states the scoring condition itself, e.g. "mentioning external voltage".
- Partial credit becomes mutually exclusive options in the same group, e.g. `[full statement 1, only mentions lone pairs 0.5]`.
- Alternative solutions (OR / Alternate) are merged into one scoring point or placed in the same exclusive group.
"

Respond with a csv file "interconnectedness.csv" placed in the "features/features_save" folder. The csv should include the following columns:
- qid: string
- interconnectedness: 0 | 1 | 2

# Solution operations
Extract the following feature from high-school chemistry tournament exams ("features/exams_df_simplified.csv").
`calculation`: True if a correct solution must perform at least one numerical arithmetic operation, numerical substitution or numerical equation solution, including a numerical intermediate in an otherwise qualitative response. False for recall, direct counting, purely symbolic rearrangement or equation setup without numerical evaluation.
`unitConversion`: True if a correct solution must convert units or convert mass and amount using molar mass, such as mL to L or grams to moles. False if values already have usable units and no conversion is needed. A stoichiometric coefficient ratio alone is coded by moleRatio, not by this feature.
`moleRatio`: True if a correct solution must apply the ratio of coefficients in a balanced reaction to relate amounts of different species, including a necessary 1:1 ratio. False for using molar mass alone or merely displaying or balancing a reaction.
`extraneousData`: True if the question or stem supplies at least one numerical datum that is unnecessary in every accepted full-credit reference solution. Also true if a numeric datum is given for purposes of confusion, where it appears in a partial-credit solution but is absent from the full-credit solution. False if all supplied numerical data are needed for the full-credit solution or there are no numerical data. Ignore decorative item numbers, labels and chemical subscripts.

The exam keys are encoded using the following rules: "
type key_detail_type = {key: string, point: number}
type key_type = key_detail_type[][]
Example:
"key_complete": "Due to the significant electronegativity difference between oxygen and carbon, the $C-O$ bonds in the ring are highly polarized, ...",
"key_breakdown": [
  [{"key": "mentioning electronegativity difference or bond polarity", "point": 1},
    {"key": "only mentioning the lone pairs on oxygen", "point": 0.5}],
  [{"key": "mentioning attraction between positive cations and partially negative-charged oxygens", "point": 1}]
]
`key_complete` is the full solution. `key_breakdown` is scored as follows:
- **Groups in the outer list are additive; items within an inner list are mutually exclusive — only one can be earned.** For each leaf, the sum of each group's maximum must equal `total_point`.
- `key` states the scoring condition itself, e.g. "mentioning external voltage".
- Partial credit becomes mutually exclusive options in the same group, e.g. `[full statement 1, only mentions lone pairs 0.5]`.
- Alternative solutions (OR / Alternate) are merged into one scoring point or placed in the same exclusive group.
"

Respond with a csv file "solutionOperations.csv" placed in the "features/features_save" folder. The csv should include the following columns:
- qid: string
- calculation: bool
- unitConversion: bool
- moleRatio: bool
- extraneousData: bool

# numEquations
Extract the following feature from high-school chemistry tournament exams ("features/exams_df_simplified.csv").
`numEquations`: Number of distinct chemical relations that must be set up or applied in the accepted full-credit reference solution, including a balanced reaction used for stoichiometry. Count rearrangements, pure arithmetic operations, and repeated uses of one relation once. When a series of mathematic calculations originate from a single chemical relation, count it once only: for example, count an ICE table and its final solution under an equilibrium as one relation (the equilibrium itself should also be counted if it is not directly given in the stem). However, different chemical relations should be counted separately even if they are derived from one system: for example, mass balance and proton balance under the same equilibrium should be counted twice (the equilibrium itself should also be counted if it is not directly given in the stem). Exclude unused displayed relations and a reaction merely copied as a representation.

The exam keys are encoded using the following rules: "
type key_detail_type = {key: string, point: number}
type key_type = key_detail_type[][]
Example:
"key_complete": "Due to the significant electronegativity difference between oxygen and carbon, the $C-O$ bonds in the ring are highly polarized, ...",
"key_breakdown": [
  [{"key": "mentioning electronegativity difference or bond polarity", "point": 1},
    {"key": "only mentioning the lone pairs on oxygen", "point": 0.5}],
  [{"key": "mentioning attraction between positive cations and partially negative-charged oxygens", "point": 1}]
]
`key_complete` is the full solution. `key_breakdown` is scored as follows:
- **Groups in the outer list are additive; items within an inner list are mutually exclusive — only one can be earned.** For each leaf, the sum of each group's maximum must equal `total_point`.
- `key` states the scoring condition itself, e.g. "mentioning external voltage".
- Partial credit becomes mutually exclusive options in the same group, e.g. `[full statement 1, only mentions lone pairs 0.5]`.
- Alternative solutions (OR / Alternate) are merged into one scoring point or placed in the same exclusive group.
"

Respond with a csv file "numEquations.csv" placed in the "features/features_save" folder. The csv should include the following columns:
- qid: string
- numEquations: int