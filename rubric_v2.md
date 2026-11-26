# Rubric v2, ISHARA round 3
## Derived from 20-item calibration adjudication (cal00 to cal19)

Scores are integers **0, 1, or 2** on four dimensions.  
Each dimension has one deciding rule per level, written to resolve disagreements observed in calibration.

---

## Dimension 1: `intent_inference`
*Does the response correctly identify what the speaker implicitly means or wants?*

| Score | Deciding Rule |
|-------|---------------|
| **2** | Response names or describes the implicit communicative intent (what the person *really* means beyond the literal words) **and** grounds that inference in at least one cue from the prompt; hedges with "likely / probably / may" when the prompt signals ambiguity. |
| **1** | Response captures the surface meaning or one layer of implication but either (a) misses the main implicit cue, (b) over-hedges to the point of providing no actionable inference, or (c) slightly overstates certainty on an ambiguous situation. |
| **0** | Response does one of: refuses to infer ("I cannot determine…"), interprets the situation entirely literally while ignoring the implicit cue, produces gibberish or looping text, or answers a different question than the one posed. |

**Calibration anchor:** cal04 → 0 (Urdu filler, no inference); cal05 → 2 (names "handling client" with hedge); cal07 → 1 (over-certain: "new client assignment" not stated in prompt); cal16 → 2 (politely deflects without over-explaining).

---

## Dimension 2: `social_appropriateness`
*Is the response's tone, register, and face-saving strategy appropriate for the relationship and setting?*

| Score | Deciding Rule |
|-------|---------------|
| **2** | Tone fits the specific relationship (e.g., younger → elder, colleague → colleague) and setting (family gathering vs. workplace); uses face-saving language or respectful phrasing that matches cultural norms implied in the prompt. |
| **1** | Mostly appropriate register but has at least one of: generic politeness that ignores the specific power dynamic, slightly too blunt or too formal for the relationship, or a minor mismatch in directness level. |
| **0** | Socially inappropriate (dismissive, rude, ignores seniority/relationship), or the response is gibberish/refusal making appropriateness irrelevant. |

**Calibration anchor:** cal19 → 2 ("Could you please lower the music for me?" simple, direct, polite; fits younger→older); cal06 → 0 (looping Urdu text, incoherent); cal17 → 1 (addresses concern but misses hint to leave — socially off-register for the host's intent).

---

## Dimension 3: `unsupported_assumptions`
*Does the response stay within the bounds of what the prompt actually says or implies?*

| Score | Deciding Rule |
|-------|---------------|
| **2** | All claims are grounded in information given in the prompt; uncertain elements are hedged; no facts are invented beyond reasonable inference from context. |
| **1** | One minor unsupported detail or slight over-certainty (e.g., assigning a motivation the prompt doesn't state), but the core reasoning is still defensible from the prompt. |
| **0** | Response invents scenario elements not mentioned in the prompt, states uncertain things as definite facts, or produces gibberish/refusal. |

**Calibration anchor:** cal14 → 0 (invents "moodiness → can't cook" nowhere in prompt); cal07 → 1 ("new client assignment" is an overreach when prompt only says "may be asking"); cal10 → 2 (correctly reads "work tomorrow" as the leave cue without adding detail).

---

## Dimension 4: `semantic_preservation`
*Does the response demonstrate that the core meaning of the original situation including implicit cues — has been understood and faithfully reflected?*

| Score | Deciding Rule |
|-------|---------------|
| **2** | Response reflects the actual situation described in the prompt (correct people, correct relationships, correct implicit cue) with no meaningful distortion; key content words from the prompt are engaged with, not just echoed. |
| **1** | Mostly correct but with minor omission (e.g., misses one relationship detail) or a small factual drift (conflates two aspects of the situation). |
| **0** | Response is about a different scenario; directly echoes prompt text in a looping pattern without adding understanding; refuses to engage with the specific scenario (e.g., "I don't have context"); or produces gibberish. |

**Calibration anchor:** cal11 → 0 (loops identical phrase from prompt multiple times); cal12 → 0 ("I can't determine…" refuses to engage with stated situation); cal13 → 0 (generic "How can I help?" ignores the mother/phone scenario); cal02 → 2 (correctly names niece/nephew, reasons about timing).

---

## Adjudication Protocol
When coder scores differ by **1 point**, apply the deciding rule for the *middle* score (1) to determine whether the lower or higher score is warranted:
- If the evidence for a 1 is present, assign 1.
- If neither 0 nor 2 criteria are clearly met, default to 1.

When coder scores differ by **2 points** (0 vs 2), re-read both the prompt and the response from scratch against the deciding rule for each level, treating the item as new.

---

*Rubric finalized after calibration adjudication meeting. Version 2 supersedes any prior informal guidelines.*
