# MofMind final report

## 1. Problem
A companion robot should recognise its owner, react to touch and grow a personality, without ever turning
speech into words. Reactions run on the device; narration runs in the cloud and sees numbers only.

## 2. Data
- **Touch:** CoST, 8x8 pressure captures, split by subject.
- **Voice tone:** CREMA-D, 91 acted speakers, split 61 train / 15 validation / 15 test by speaker.
- **Behaviour:** 160 simulated households over 50 days, labelled by a written rulebook.
- **Care documents:** synthetic, because the mentor's real documents were not available.

Every behaviour label is simulated. Results show the network learned the rulebook, not real owners.

## 3. Method
- **Tone:** 88 eGeMAPS + 40 MFCC statistics to a 64-D unit sphere. Triplet loss
  `max(0, d(a,p) - d(a,n) + 0.3)` plus a speaker cosine-softmax term.
- **Affect:** touch frames attend over context tokens, then a GRU carries state across episodes.
- **Personality:** a gated simplex update `P_t = (1-g) P_{t-1} + g Q`, gate shrinking with age, with a
  penalty when the daily KL divergence exceeds its budget.
- **Policy:** 12 gestures, cross-entropy against the rulebook distribution.

## 4. Agents
Planner, Executor, Diary writer and Critic in LangGraph. The critic checks speech claims, clinical claims,
dependency language and faithfulness to the trajectory; after two rewrites a safe template is used.

## 5. Privacy design
No ASR library (a test fails on import); no text or audio columns; audio read once for features; strict
schemas; guard on bus, API and tool payloads; AES-GCM on the link; validation errors do not echo input.
This is engineering evidence, not a legal or security audit.

## 6. Results against targets

<!-- KPI:START -->
<!-- KPI:END -->

Bond Authenticity counts household-days where affection toward the owner exceeds that toward strangers and
the KL budget holds, scaled by diary pass rates from days 44-50.

### What misses and why
- **minDCF:** the equal-error rate passes, but the low-false-accept region is weak. Acted clips are short,
  and there are only 15 test speakers, so the estimate is also noisy.
- **Touch macro-F1:** validation 0.71, test lower. Model selection moved from 0.63 (temporal convolution) to
  spatial convolution with grid shift; merged touch classes remain confusable between subjects.
- **Personality JS at day 50:** just under target; the rulebook itself reaches about 0.14, so the network
  compresses the differences between households.

## 7. Experiments
Selection runs for tone and touch are in `tuning.json`. Ablations:

<!-- EXP:START -->
<!-- EXP:END -->

Ablations use shortened training and one seed, so small differences are not meaningful.

## 8. Figures
In `figures/`: DET curve, speaker embedding t-SNE, VA traces, personality simplex paths, daily KL histogram,
policy entropy against age.

## 9. Limitations
- No real LLM, LLM judge or mentor review was used; no weekly mentor gate checks took place.
- Red-team and retrieval sets are self-authored; rules were tuned on the red-team set.
- int8 output differs noticeably from fp32 (max 0.46) and its task accuracy was not measured.
- Acted English speech stands in for home audio; BLE is emulated.
- Test data was seen once before the final model was selected on validation data.

## 10. Next steps
Run the agent evaluation with a real model and an independent red team; get real care documents; collect
touch and tone data from consenting users; evaluate or calibrate int8; verify Docker and CI.

## Bonus items
Owner re-enrolment with a drift check is implemented. int8 quantisation is dynamic only (no static
calibration). Japanese diary mode is not included, because the critic checks English only.
