# The project, explained

A walkthrough of everything in this repository: what was built, why each decision was made, what
the results are, and how to answer the questions you are likely to get. Every number here is on
PTB-XL **fold 10** (2,158 records, never used for training or tuning) unless stated otherwise, and
each has a source file you can point to.

---

## 1. The one-minute version

> We built an ECG screening system that runs entirely on a small, cheap microcontroller, the RP2040.
> Our hardware has three electrodes, which gives exactly one ECG lead, Lead I. From each 10-second
> window the device does four things. It finds the heartbeats, measures clinical intervals (PR,
> QRS, QT), checks whether the signal is clean enough to trust, and classifies five diagnostic
> groups with a tiny neural network.
>
> The network has 5,653 parameters and reaches a macro AUC of 0.829 on held-out data. A model
> 440 times larger does no better on one lead (0.831). The whole pipeline needs 27.7 KB of memory
> and about 300 ms per 10-second window. We verified the firmware window by window against our
> Python reference, including on an emulated RP2040.

Three points carry the talk:

1. **One lead is enough for useful screening**, at a measurable cost (0.05–0.08 AUC versus multi-lead).
2. **The device knows when not to answer**: a quality gate rejects noisy windows.
3. **It really fits**: measured memory and timing, with the firmware verified against Python.

---

## 2. The story arc (how the project evolved)

This order is useful for presenting, and it explains why the final design looks the way it does.

| Stage | What happened | Why it matters |
|---|---|---|
| Mid-term | 3-lead CNN, "AUC 0.8626", ESP32 numbers | Starting point |
| Hardware check | The board is a RAK11300 (RP2040), and RA/LA/RL electrodes give **Lead I only** | The mid-term model could not be fed by the hardware |
| Retrain | Every model retrained on Lead I; 3-lead kept for comparison | Fair, controlled comparison |
| INT8 problem | Quantised Lead I model lost 0.05 AUC | Fixed by z-scoring each window |
| Feature audit | Interval features were broken; the QRS plot was mislabeled | Rebuilt delineation, validated against a commercial algorithm |
| Decision logic | Quality gate + rhythm flags + class thresholds | Makes outputs trustworthy and interpretable |
| Firmware | C++ port, checked against Python on every window | Proves the device computes what we evaluated |
| Device | TFLM on the RP2040, run on an emulator (no board available) | Measured memory and latency |
| Ablation | 12 / 6 / 3 / 1 leads and 50 Hz with one fixed model | Quantifies what each lead set is worth |

---

## 3. Hardware and why "Lead I only"

**What it is.** RAK11300 = Raspberry Pi RP2040 microcontroller + SX1262 LoRa radio. The RP2040 has
two ARM Cortex-M0+ cores at 125 MHz, 264 KB of RAM and 2 MB of flash. It has **no floating-point
unit**, so every float operation runs in software routines stored in its boot ROM.

**Leads.** An ECG lead is the voltage difference between two electrodes. The standard limb leads
are:

- Lead I = LA − RA
- Lead II = LL − RA
- Lead III = LL − LA

Our front end has RA, LA and RL. RL is the "driven right leg" reference, used to cancel noise; it
is not part of any lead. Without a left-leg (LL) electrode, **only Lead I exists**.

**Memory budget.** We set ourselves a target of **< 30 KB SRAM** for the ECG pipeline, although the
chip has 264 KB. This leaves room for the LoRa stack, USB and both cores' stacks, and keeps the
design portable to smaller chips.

**How to explain it:** "The electrode set decides the input. Three electrodes, one of them a
reference, give one lead. So every model had to work on Lead I alone."

Figure: `docs/report/figures/fig_leads.png`.

---

## 4. Data

| Dataset | What we use it for |
|---|---|
| **PTB-XL v1.0.3** | 21,799 ten-second 12-lead ECGs from 18,869 patients; 21,388 have a diagnostic superclass. We use the 100 Hz version (1,000 samples per window). Train on folds 1–9 (19,230), test on fold 10 (2,158). |
| **PTB-XL+** | GE Marquette 12SL interval measurements (a commercial 12-lead algorithm). Used only as a *reference* to validate our PR/QRS/QT. |
| **MIT-BIH Noise Stress Test DB** | Real recordings of electrode motion, muscle noise and baseline wander. Added to clean ECGs to test the quality gate. |

**Key facts:**

- **Patient-disjoint split.** PTB-XL's folds are split by patient, so no patient appears in both
  training and test.
- **Multi-label.** 24 % of records have more than one superclass (e.g. MI + CD), so the network
  has 5 independent sigmoid outputs, not a softmax.
- **Lossless input.** PTB-XL stores 1000 integer steps per mV. The firmware therefore receives
  exactly the training data as 16-bit integers.

Figure: `fig_dataset.png`.

---

## 5. Signal processing (the classical part)

### 5.1 Finding the beats: Pan-Tompkins

**Steps:**

1. Band-pass 5–15 Hz, the range where the QRS complex has most of its energy.
2. Square the derivative, which emphasises steep slopes.
3. Sum over 80 ms, which gives one bump per beat.
4. Pick peaks at least 350 ms apart (the refractory period) and with enough prominence.

**What it feeds:** heart rate, RR-interval statistics (SDNN, RMSSD, pNN50, coefficient of
variation), and the beat positions used for the median beat.

Figure: `fig_signal_steps.png`.

### 5.2 PR / QRS / QT delineation (rebuilt)

**What was wrong.** The old code measured the R wave itself:

- QT median was 0.8 ms;
- PR median was 10 ms;
- "QRS" was the width of the energy bump, about 96 ms for every class.

**What we built** (`scripts/delineation.py`):

1. Re-filter 0.5–40 Hz and move each detected peak to the true R wave.
2. **Median beat:** align all beats on R and take the sample-wise median. Noise averages out.
3. **QRS onset and offset:** walk outwards from the steepest slope until the slope stays below a
   fraction of its maximum.
4. **T end:** tangent method (where the steepest downslope of T meets the baseline).
5. **P onset:** at half the P-wave amplitude. If P is smaller than 0.03 mV, PR is reported as
   "missing", which is itself a sign of atrial fibrillation.

**Validation against GE 12SL (fold 10):**

| Interval | Error (MAE) | Correlation r | Separates CD (AUC) |
|---|---:|---:|---:|
| QRS | 13.9 ms | 0.69 | **0.754** (12SL, 12 leads: 0.755; old feature: 0.483) |
| PR | 28.3 ms (reads ~24 ms short) | 0.67 | 0.603 |
| QT | 40.4 ms | 0.52 | 0.550 |

**How to explain it:** "Our one-lead QRS width identifies conduction problems as well as a
commercial 12-lead measurement does." The 12SL values are expected to be a bit longer, because they
span the earliest onset to the latest offset over all 12 leads.

**Effect on the tabular models:** Lead I XGBoost went from 0.744 to **0.786** with working
intervals.

Figure: `fig_delineation.png`. Detail: `docs/delineation.md`.

### 5.3 Rhythm flags (interpretable findings)

| Flag | Rule | Against PTB-XL label | Sensitivity | Specificity | PPV |
|---|---|---|---:|---:|---:|
| TACHY | HR > 100 bpm | sinus tachycardia | 0.939 | 0.960 | 0.481 |
| BRADY | HR < 60 bpm | sinus bradycardia | 0.921 | 0.846 | 0.153 |
| IRREGULAR | RR coefficient of variation ≥ 0.095 | AF / flutter | 0.905 | 0.868 | 0.333 |
| AF_SUSPECT | irregular **and** no P wave | AF / flutter | 0.551 | **0.991** | **0.818** |
| WIDE_QRS | QRS ≥ 120 ms | 12SL QRS ≥ 120 ms | 0.776 | 0.964 | 0.652 |
| LONG_PR | PR > 200 ms | 1st-degree AV block | 0.380 | 0.946 | 0.211 |

- **Where the thresholds come from.** They are textbook clinical limits, except 0.095, which was
  chosen on the training folds.
- **Why the low PPVs.** For TACHY and BRADY this is mostly labelling: PTB-XL labels "sinus"
  tachycardia only, so fast AF counts as a false positive.
- **Why LONG_PR is weak.** Our PR reads ~24 ms short, so the 200 ms rule misses most cases. A
  ~176 ms threshold is the obvious next step.

Figure: `fig_rhythm_examples.png`.

### 5.4 Quality gate (can this window be trusted?)

**The main check: template correlation.** Correlate every beat with the median beat. Clean beats
agree (≈ 0.96); noise destroys the agreement (≈ 0.4). The threshold is **0.598**, the 2 % quantile
of clean training windows, so by design ~2 % of clean windows are rejected.

**Other checks:**

- flat line (< 0.1 mV);
- ADC saturation;
- fewer than 4 beats, or HR outside 30–220 bpm;
- fewer than 3 usable beats;
- too much power below 0.5 Hz (baseline wander).

**Why not SNR?** PTB-XL marks noisy leads, but SNR, baseline power and amplitude all scored
AUC ≈ 0.5 against those marks. They carry no signal. So we tested with **real recorded noise** from
the MIT-BIH noise database instead.

**Results:**

- **Clean windows:** 97.4 % pass.
- **−6 dB electrode motion:** 82.5 % rejected. The windows that pass score AUC 0.694, against 0.653
  if everything were classified.
- **Muscle noise and baseline wander** hurt the CNN much less than electrode motion.

**If a window fails**, the device reports "unreliable" and does not run the CNN.

Figures: `fig_quality_examples.png`, `fig_noise_stress.png`. Detail: `docs/orchestrator.md`.

---

## 6. The classifier

### 6.1 Architecture (5,653 parameters)

**Layers:**

1. Input: 1,000 samples of z-scored Lead I.
2. Conv1D, 16 filters, stride 2: halves the length immediately.
3. MaxPool.
4. Depthwise-separable Conv1D, 32 filters.
5. MaxPool.
6. Separable Conv1D, 64 filters.
7. **Global average pooling:** replaces a large flatten + dense layer.
8. Dense 32, then 5 sigmoid outputs.

Training uses binary cross-entropy and early stopping on validation AUC.

**Why separable convolutions and global pooling:** they cut parameters and memory by an order of
magnitude, which is what lets the model fit in 25 KB.

Figure: `fig_cnn_arch.png`.

### 6.2 INT8 quantisation, and the normalisation fix

**What INT8 means.** INT8 stores every weight and activation as an 8-bit integer: 256 levels, 4× smaller
than float and much faster on a CPU without an FPU.

**The problem.** With raw millivolts, the input range must cover rare ±7 mV windows. Normal ECGs
then use only a few of the 256 levels:

- AUC fell to 0.780;
- with more calibration data the range grew further and AUC fell to 0.568.

**The fix.** Z-score every window, `(x − mean) / (std + 0.001 mV)`:

| Lead I CNN | float | INT8 |
|---|---:|---:|
| raw mV | 0.832 | 0.780 |
| **z-score (deployed)** | 0.830 | **0.829** |

A bonus: the model no longer depends on the analog front end's absolute gain.

Figure: `fig_int8_normalisation.png`.

### 6.3 Results: Lead I versus three leads

Same models, same training procedure, only the input changes:

| Model | Leads I–III | Lead I |
|---|---:|---:|
| XGBoost (tabular features) | 0.795 | 0.786 |
| Random forest | 0.786 | 0.778 |
| STFT 2D-CNN | 0.828 | 0.785 |
| 1D-CNN, float | 0.883 | 0.830 |
| **1D-CNN, INT8 (deployed)** | 0.866 | **0.829** |
| ResNet + attention (2.5M params) | 0.894 | 0.831 |

**The two points to make:**

1. **Losing Leads II/III costs about 0.05 AUC** with the same features, in every model family.
2. **On Lead I, the 5.7k-parameter CNN equals a 2.5M-parameter network.** The information in one
   lead, not the model size, is the limit.

**Per class (INT8, Lead I):**

| Class | AUC | Change vs 3 leads |
|---|---:|---:|
| NORM | 0.887 | −0.014 |
| STTC | 0.870 | −0.016 |
| CD | 0.812 | −0.044 |
| HYP | 0.791 | −0.046 |
| MI | 0.786 | −0.062 |

MI loses most because locating an infarct requires comparing leads, which one lead cannot do.

Figures: `fig_lead_comparison.png`, `fig_per_class_roc.png`.

### 6.4 Decisions: thresholds

The CNN outputs probabilities; the device needs yes/no decisions. Per-class thresholds were chosen
to maximise F1 on training windows the network never trained on (the 10 % validation slice).

- **Effect:** macro F1 is **0.604**, against 0.515 with a flat 0.5 threshold.
- **Thresholds:** NORM 0.42; STTC 0.38; CD, MI and HYP 0.24.

We also tried "flag CD if the CNN says CD *or* QRS ≥ 120 ms". It did not improve CD F1 (0.655 vs
0.658), so CD comes from the CNN, and WIDE_QRS stays a separate, explainable flag.

---

## 7. The ablation study

**Question:** with one fixed model, how much is each lead set and sampling rate worth?

**Design.** The notebook `notebooks/40_lead_ablation_study.ipynb` was written by Lakshit. It was
executed in full by `scripts/run_lead_ablation.py`, which uses the notebook's own code. It uses one
compact separable CNN (~2.8k parameters), trained identically for every input, with 95 % confidence
intervals from bootstrap resampling.

| Input | Macro AUROC [95 % CI] |
|---|---|
| 12 leads | 0.881 [0.872, 0.890] |
| 6 limb (I, II, III, aVR, aVL, aVF) | 0.854 [0.844, 0.864] |
| 3 limb (I, II, III) | 0.855 [0.845, 0.865] |
| 6 chest (V1–V6) | 0.848 [0.837, 0.859] |
| 6 limb at 50 Hz | 0.856 [0.846, 0.867] |
| **Lead I** | **0.803** [0.791, 0.814] |
| Lead I at 50 Hz | 0.794 [0.782, 0.806] |
| Logistic regression / random forest, 5 waveform statistics, Lead I | 0.609 / 0.626 |

**What it tells us:**

- **12 → 1 lead costs 0.078 AUROC.** The confidence intervals do not overlap, so this is a real gap.
- **Six limb leads = three.** aVR, aVL and aVF are arithmetic combinations of I and II, so they
  add no information.
- **50 Hz costs under 0.01.** 100 Hz is not what limits accuracy.
- **Simple waveform statistics are far worse** (0.61–0.63) than clinical features (0.786) or a CNN.
- **Our deployed CNN (0.830) beats the compact ablation CNN (0.803)** on Lead I, which justifies
  the extra 7 KB of flash.
- **Design consequence:** the cheapest hardware upgrade is a fourth electrode (LL). It gives Leads
  II and III and about +0.05 AUROC.

**Be ready for this question.** The ablation notebook arrived with a results file written before
it was run. Its numbers are higher than the measured ones (e.g. 0.921 for 12 leads), and it
includes a PPG experiment that PTB-XL cannot support (no PPG signals). That file is kept, marked as
"unexecuted", in `results/ablation/`. **Only quote the measured table above.**

Figure: `fig_ablation.png`. Data: `results/ablation/lead_ablation.md`.

---

## 8. Firmware and device

### 8.1 What runs on the chip

**Per 10 s window:** features → quality gate → rhythm flags → (only if the gate passes) INT8 CNN →
thresholds. Feature code and decision logic are C++14 with no dynamic memory. The CNN runs under
**TensorFlow Lite Micro** with ARM's CMSIS-NN kernels.

Figure: `fig_pipeline.png`.

### 8.2 How we know the firmware is right

Each stage is checked against the previous one on real data:

| Check | Result |
|---|---|
| C++ features vs Python (every PTB-XL window) | 21,387 / 21,388 match (the one miss is a float rounding tie) |
| C++ decision logic vs Python (clean + noisy + flat) | 3,778 / 3,778 identical |
| Firmware image on the emulated RP2040, incl. the neural network | **100 / 100** random test windows PASS |

The firmware images contain Python's expected outputs and print PASS or FAIL themselves.

Figure: `fig_verification.png`.

### 8.3 Memory: fitting in 30 KB

| Item | Bytes |
|---|---:|
| TFLM arena (model working memory), incl. the feature workspace | 21,504 (20,788 used) |
| Acquisition buffers (2 × 1,000 int16 samples) | 4,000 |
| Peak stack | 1,636 |
| Interpreter objects | 568 |
| **Total** | **27,708** |

**The trick.** The 5.8 KB feature workspace shares memory with the network's activation area.
Features are finished before the network writes its input, so the two never overlap in time.
Without this the total would be 33.5 KB. At start-up the firmware asks TensorFlow Lite Micro how
big the activation area is, and refuses to run if the workspace would not fit.

**Flash:**

- model + our code ≈ **43 KB** (met the original < 50 KB target);
- the TFLM runtime adds 107 KB;
- whole image 234 KB of 2 MB.

Figure: `fig_arena_overlay.png`.

### 8.4 Speed (emulated RP2040 at 125 MHz)

| Stage | ms per 10 s window |
|---|---:|
| Filtering + R peaks | ~35 |
| Delineation + quality index | ~30 |
| Welch spectrum | ~49 |
| Gate + flags + INT8 input | ~7 |
| **CNN** | **175** |
| **Total** | **~300** (~3 % of one core) |

**Caveat to state.** The emulator counts instruction cycles but not flash-cache misses, so a real
board will be somewhat slower. That is still far inside the 10-second budget.

Compiling the network for size (`-Os`) instead of speed saves 22 KB of flash, but inference becomes
37 % slower (241 ms), so we kept speed.

### 8.5 Two bugs only the real chip revealed

1. **NaN handling.** The RP2040's fast float routines do not follow IEEE rules for NaN. A missing
   PR interval came out as −infinity instead of "missing". Fix: test NaN on the raw bit pattern,
   never compute with it.
2. **Kernel rounding.** Desktop TensorFlow Lite's default kernels (XNNPACK) round differently from
   the device's (CMSIS-NN), by up to 9 output steps. This made 9 % of windows look like failures.
   Fix: evaluate with TFLite's reference kernels, which match the device within 1 step. Headline
   AUC changed by less than 0.001.

**How to explain it:** "Testing the actual binary, not just the algorithm, found bugs that host
tests could not."

---

## 9. Limitations (say these before you are asked)

1. **Data and evaluation.** One public dataset recorded with clinical equipment; one held-out
   fold; ablation configurations trained once each.
2. **Device numbers.** Timing is emulated; power was not measured; no real board was available.
3. **Sampling rate.** 100 Hz limits QRS resolution: ~4 % of windows sit at a measurement floor near
   58 ms.
4. **QT.** Lead I QT agrees only moderately with 12SL (r = 0.52); no flag uses it.
5. **MI.** One lead cannot localise infarcts: MI is the weakest class.
6. **Clinical scope.** This is a screening prototype. Clinical use needs prospective validation and
   regulatory review.

---

## 10. Likely questions, with answers

**Why not use more leads?**
The hardware has three electrodes, one of them a reference, so Lead I is all there is. The ablation
shows what more leads would buy: 3 limb leads +0.05 AUROC, 12 leads +0.08. The cheapest upgrade is
an LL electrode.

**Why is your AUC lower than the mid-term's 0.8626?**
That number was the 3-lead model's validation-split score, and the hardware cannot provide 3 leads.
On the test fold the 3-lead model scores 0.866 INT8. The deployable Lead I model scores 0.829.

**Why not a bigger model?**
We trained one: a 2.5M-parameter ResNet with attention gets 0.831 on Lead I, the same as our
5.7k-parameter CNN. More capacity does not help with one lead.

**How do you know the device computes the same as Python?**
Every feature and decision was compared on all test windows. The final firmware image ran on an
RP2040 emulator and matched Python on 100 random windows, including the neural network output
within one INT8 step.

**Why trust an emulator?**
It runs the exact `.uf2` file a board would run, at the instruction level. Correctness results
carry over directly. Timing is a lower bound because flash-cache effects are not modelled; we say
so, and the firmware is ready to measure itself on a board.

**What does the quality gate do with a bad window?**
It reports the window as unreliable, with the reason (noisy, flat, saturated, baseline drift), and
does not classify it. On clean data that costs 2.6 % of windows.

**Why z-score the input?**
With INT8 there are only 256 levels. Raw millivolts waste most of them covering rare large windows,
and accuracy dropped by 0.05. Per-window normalisation uses the full range and makes the model
independent of the amplifier gain.

**Is 100 Hz enough?**
For classification, yes: 50 Hz costs under 0.01 AUROC. For interval measurement it is the main
limit on QRS precision (10 ms per sample).

**Why are the TACHY / BRADY PPVs low?**
PTB-XL labels sinus tachycardia and bradycardia only. Fast AF, for example, is labelled AF, so our
correct "HR > 100" flag counts as a false positive. Sensitivity and specificity are both above 0.84.

**What about the PPG results in the ablation file?**
They were not produced by a run: PTB-XL has no PPG signals. We do not report them.

**What would you do next?**
Measure on a real board; record with our own front end and re-check the gate thresholds; correct
the PR bias; transmit findings over LoRa.

---

## 11. Numbers cheat sheet

| What | Number |
|---|---|
| Test set | PTB-XL fold 10, 2,158 records |
| Deployed model | INT8 1D-CNN, 5,653 params, 25,184 B |
| Deployed macro AUC | **0.829** (float 0.830) |
| 3-lead same model | 0.866 INT8 / 0.883 float |
| ResNet ceiling, Lead I / 3-lead | 0.831 / 0.894 |
| Ablation 12 / 3 limb / 1 lead | 0.881 / 0.855 / 0.803 |
| Per class (Lead I INT8) | NORM 0.887, STTC 0.870, CD 0.812, HYP 0.791, MI 0.786 |
| Macro F1 (fitted thresholds) | 0.604 |
| QRS vs 12SL | MAE 13.9 ms, r 0.69, CD AUC 0.754 vs 0.755 |
| Gate | 97.4 % clean pass; 82.5 % rejected at −6 dB electrode motion |
| AF_SUSPECT | specificity 0.991, PPV 0.818 |
| Parity | 21,387/21,388 features; 3,778/3,778 decisions; 100/100 on RP2040 |
| SRAM | 27,708 B (arena 20,788 used, stack 1,636) |
| Flash | ~43 KB ours + 107 KB TFLM; 234 KB image |
| Latency | features ~120 ms, CNN 175 ms, total ~300 ms per 10 s |

---

## 12. Glossary

- **AUC / AUROC:** probability that a random positive record scores higher than a random negative
  one. 0.5 is chance, 1.0 is perfect. "Macro" = averaged over the 5 classes.
- **F1:** harmonic mean of precision and recall at a chosen threshold.
- **Sensitivity / specificity / PPV:** fraction of true cases flagged / fraction of non-cases not
  flagged / fraction of flags that are true cases.
- **INT8 quantisation:** storing weights and activations as 8-bit integers instead of 32-bit floats.
- **TFLM (TensorFlow Lite Micro):** Google's neural-network runtime for microcontrollers.
  **CMSIS-NN:** ARM's optimised kernels for it.
- **Tensor arena:** the single memory block TFLM uses for all activations and bookkeeping.
- **Median beat:** the sample-wise median of all beats in a window, aligned on R.
- **12SL:** GE Healthcare's commercial ECG analysis program; PTB-XL+ publishes its measurements.
- **Fold 10:** PTB-XL's recommended held-out test fold, split by patient.
- **rp2040js:** an open-source instruction-level emulator of the RP2040.
