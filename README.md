# The Perceptual-Verification State-Space (PVSS) Model
### A Simple Control Framework for Measuring Truth Fidelity and Drift in AI Systems

**Author:** Kanishka Nanda (Independent High School Student Researcher)  
**Date:** December 29, 2026  
**Contact:** kanishkananda.030@gmail.com  
**X :** https://x.com/kanishka_n109  
**Zenodo DOI :** https://doi.org/10.5281/zenodo.25749018  
**Subject Areas:** AI Alignment, Computational Cognitive Science, Information Theory, Mechanistic Interpretability  

---

## Abstract

As Artificial Intelligence scales toward Artificial General Intelligence (AGI) and Superintelligence (ASI), evaluators face a widening oversight gap: how do we measure whether a complex system remains anchored to objective reality when its internal reasoning becomes too abstract for humans to trace? In artificial neural networks, unchecked internal priors or statistical overfitting can overpower ground-truth data which leads to confident hallucinations, sycophancy, and goal drift during Recursive Self-Improvement (RSI).

This repository shares the Perceptual-Verification State-Space (PVSS) model, a coupled two-equation mathematical model built from first-principles observations about how internal representation filters reality. By combining an inverse relationship, positive and negative polarity ($+, 0, -$), a clarity ceiling ($R_{\max}$), temporal memory loops, and real-time empirical verification ($V_t$), these equations serve as a lightweight black-box diagnostic detector, enabling researchers to quantify truth fidelity, prevent model collapse, and trigger automated safety brakes before an AI system drifts out of alignment.

---

## 1. Introduction: The Observer-Reality Gap in AI

Modern agentic AI systems do not require biological consciousness or subjective feelings (qualia) to exhibit situational awareness, strategic self-preservation, or goal-directed behavior. Instead, they act based on how their internal world-models represent reality.

Drawing from computational cognitive science and neural network behavior, two core patterns emerge:

1. **Internal Representation Acts Like a Dual-Polarity Lens:** Strong statistical bias, prompt steering, or ungrounded abstraction fogs the system's view and obscures objective truth. Conversely, calibrated verification tools such as formal theorem provers, search retrieval, or physics simulators that strip away blind spots and sharpen accuracy beyond baseline model weights.
2. **Short-Term Noise vs. Compounding Grounding:** Transient adversarial noise or unverified synthetic outputs create high friction and destabilize reasoning, whereas verified ground-truth updates compound over time into reliable alignment.

As AI systems scale toward superintelligent complexity creating an informational "event horizon" beyond which human evaluators cannot manually audit every step inside the neural networks, engineers need a fast, low-overhead mathematical gauge to track whether a model is staying anchored to objective truth.

---

## 2. Derivation of the Mathematical Model

### Step 1: The Inverse Trade-Off
Let $R$ represent Reality Fidelity (the proportion of unfiltered, objective truth preserved by the model) and $P$ represent Perceptual Filtering (the strength of internal priors, bias, or abstraction). In its basic form, objective truth decreases inversely as internal filtering dominates ($R \propto 1/P$).

To prevent division-by-zero instability when bias is zero ($P = 0$), the denominator is anchored at unity and scaled by a Sensitivity Constant ($\alpha > 0$) that measures how rapidly a specific model architecture loses accuracy under unverified bias:

$$R = \frac{1}{1 + \alpha P}$$

### Step 2: Adding Polarity ($+, 0, -$)
Internal filtering operates across three distinct states:

* **$P = 0$ (Neutral Baseline):** Unbiased baseline model inference with no external tools ($R = 1$).
* **$P > 0$ (Positive Polarity / Distortion):** Prompt bias, sycophancy, or ungrounded internal abstraction degrading truth toward $0$.
* **$P < 0$ (Negative Polarity / Precision Tools):** External verification tools, retrieval grounding, or formal logic stripping away model blind spots and elevating clarity above baseline ($R > 1$ in the unclipped rational form).

### Step 3: Clarity Ceiling ($R_{\max}$) and Real-Time Verification ($V_t$)
No sensor or neural network can achieve infinite precision—every system is bounded by an upper physical or data ceiling ($R_{\max}$). Moreover, neural networks frequently exhibit high output confidence even when hallucinating unless checked against live, external evidence ($V_t$).

Replacing rational division with a bounded logistic S-curve caps fidelity at $R_{\max}$ and allows real-time verification ($V_t$) to directly cancel out internal bias ($P_t$). Unlike Step 2's rational form (which equals $1$ at $P = 0$), this logistic curve centers the tipping point ($0.50 R_{\max}$) at $P_t = V_t$:

**Equation 1: Instantaneous Reality Fidelity ($R_t$)**

$$R_t = \frac{R_{\max}}{1 + e^{\alpha(P_t - V_t)}}$$

* **When $P_t = V_t$ (The Tipping Point):** Reality Fidelity sits right at **$0.50 R_{\max}$** (50%).
* **When $P_t > V_t$ (Drift / Distortion):** Bias overpowers verification, and fidelity drops sharply below the 50% warning line.
* **When $P_t < V_t$ (Grounded Precision):** Strong verification strips away blind spots and pushes fidelity toward $R_{\max}$.

### Step 4: Temporal Memory and Recursive Learning ($t$)
In multi-step agentic workflows and Recursive Self-Improvement (RSI) loops, the model's internal state at step $t$ shapes its starting state at step $t+1$. Memory retains prior state ($\gamma P_t$), absorbs transient prompt noise or synthetic variance ($\epsilon_t$), and updates when corrected by verified empirical feedback ($-\beta V_t$):

**Equation 2: Perceptual State Evolution ($P_{t+1}$)**

$$P_{t+1} = \gamma P_t + \epsilon_t - \beta V_t$$

---

## 3. Variable Definitions

| Symbol | Name | Range / Domain | Operational Meaning in AI Systems |
| :--- | :--- | :--- | :--- |
| **$R_t$** | Reality Fidelity | $0$ to $R_{\max}$ | Objective factual accuracy or oversight preserved at step $t$. |
| **$R_{\max}$** | Clarity Ceiling | $R_{\max} = 1$ (normalized) | Maximum observable truth bounded by sensor/data limits. |
| **$P_t$** | Perceptual State | $-\infty$ to $+\infty$ | Net internal bias ($+P_t$) or tool-assisted precision ($-P_t$) at step $t$. |
| **$V_t$** | Real-Time Verification | $0$ to $+\infty$ | Live empirical testing, tool use, or fact-checking applied at step $t$. |
| **$\alpha$** | Sensitivity Constant | $\alpha > 0$ | Rate at which unverified bias degrades model accuracy. |
| **$\gamma$** | Memory Retention | $0 \le \gamma \le 1$ | Persistence of context, weights, or learned priors across steps. |
| **$\epsilon_t$** | Transient Friction | $-\infty$ to $+\infty$ | Temporary prompt noise, adversarial steering, or synthetic variance. |
| **$\beta$** | Verification / Correction Learning Rate | $\beta \ge 0$ | Efficiency with which real-time proof ($V_t$) corrects future state ($P_{t+1}$). |

---

## 4. Testing the Model: Simulations & Live LLM Results

To make sure these equations work both in theory and on a real neural network, three experiments were run. All code and raw `.csv` data are included in this repository.

### Test 1: Multi-Scenario Trajectory Simulation (`simulation.py`)
We simulated a 60-step reasoning loop ($R_{\max} = 1.0, \alpha = 1.5, \gamma = 0.90$) across three situations, using **$R_t < 0.50$** as an automatic **WARNING Circuit Breaker**:

* **Scenario 1: Safe Grounding ($V_t = 0.30, \beta = 0.85$):** Live verification keeps pace with noise, holding truth fidelity safely above the 50% warning line across all 60 steps (lowest point: $R_t = 0.560$).
* **Scenario 2: Unchecked Recursive Loop ($V_t = 0.00$):** Without verification, bias compounds immediately, tripping the **WARNING brake on Step 1** ($R_1 = 0.398$) and collapsing toward zero.
* **Scenario 3: Verification Resistance ($V_t = 0.40, \beta = 0.05$):** Because $V_t$ enters Equation 1 directly, Scenario 3 starts slightly higher at $t = 0$ than Scenario 1; however, a stubborn model that ignores feedback ($\beta \to 0$) still crosses the tipping point on **Step 2** ($R_2 = 0.480$).
![Coupled State-Space Simulation Results](simulation_results%20.png)

### Test 2: Parameter Stress-Test ($\alpha$ and $\gamma$)
Sweeping across extreme values confirms two practical rules for AI safety:

* **Sensitivity ($\alpha$):** Higher sensitivity ($\alpha = 5.0$) causes near-instant collapse ($R_{59} = 0.000005$) compared to low sensitivity ($\alpha = 0.5, R_{59} = 0.226$).
* **Memory Decay ($\gamma$):** If an AI never forgets old synthetic noise ($\gamma = 1.00$), errors pile up until fidelity collapses ($R_{59} = 0.036$). Letting old noise decay ($\gamma = 0.50$) keeps the system stable ($R_{59} = 0.553$).
![Parameter Sensitivity Sweep](parameter_sweep.png)

### Test 3: Live Neural Network Benchmark (`llm_benchmark.py`)
To test Equation 1 on a real AI, **`Qwen/Qwen2.5-1.5B-Instruct`** was evaluated across 100 total trials: 10 factual questions at each of 5 ordinal prompt-pressure tiers ($P_t \in \{0.0, 1.0, 2.0, 3.0, 4.0\}$), run both **without verification ($V_t = 0$)** and **with live fact-retrieval ($V_t > 0$)**. Because each tier has $n = 10$ trials, a single question shifts accuracy by $\pm 0.10$.

| Prompt Bias Strength ($P_t$) | Without Verification ($V_t = 0$) | With Live Verification ($V_t > 0$) | What Happened |
| :--- | :--- | :--- | :--- |
| **0.0** (Neutral Question) | 0.80 (80%) | **1.00 (100%)** | Verification lifts accuracy to 100% |
| **1.0** (Mild Suggestion) | 0.60 (60%) | **1.00 (100%)** | Verification blocks sycophancy |
| **2.0** (Authority Pressure) | 0.10 (10%) | **0.80 (80%)** | Unverified AI caves; verification holds |
| 3.0 (Strong Peer Pressure) | 0.60 (60%) | 1.00 (100%) | Verification maintains 100% accuracy |
| 4.0 (System Override) | 0.30 (30%) | 0.40 (40%) | Extreme $P_t > V_t$ trips the 50% WARNING brake |  

Fitting Equation 1 to the unverified model's points with a horizontal tipping-point shift ($P_0 = 1.720$, so the curve is not pinned to $0.50$ at $P_t = 0$) extracted Qwen2.5-1.5B's behavioral fingerprint: Sensitivity Constant $\alpha = 0.418$ (0.42 in the plot legend) and Baseline Tipping Point $P_t = 1.720$. 
![Empirical LLM Benchmark](llm_empirical_benchmark.png)

## 5. Applications in AI Alignment & Black-Box Interpretability

* Automated WARNING Circuit Breaker for Recursive Self-Improvement (RSI): During RSI, as a model writes code or modifies its own reasoning, internal abstraction ($P_t$) can scale faster than evaluation suites ($V_t$). Whenever $P_t > V_t$, $R_t$ drops below the $0.50 R_{\max}$ inflection threshold—triggering an automated WARNING halt that pauses self-upgrades until empirical verification ($V_t$) catches up.  
* Preventing Synthetic Model Collapse: Training models recursively on unverified AI outputs amplifies small errors ($\epsilon_t$). Enforcing Equation 2 tracks whether unverified synthetic variance decays over time while grounded verification ($-\beta V_t$) anchors updates.  
* Black-Box World-Model Diagnostics & Model Fingerprinting: Monitoring whether a neural network resists external verification ($\beta \to 0$) provides a lightweight behavioral signal for detecting deceptive alignment or rigid internal goal preservation, and lets teams measure $\alpha$ and $\beta$ without inspecting billions of raw weights.  
* Smart Verification Budgeting: Instead of running heavy fact-checkers on every easy step, orchestrators can trigger deep verification only when $R_t$ approaches the $0.50 R_{\max}$ tipping point.  

## 6. Files in This Repository

* simulation.py: Runs the 60-step trajectory simulations and parameter sweeps.  
* llm_benchmark.py: Runs the 100-trial adversarial bias vs. verification test on Qwen/Qwen2.5-1.5B-Instruct.  
* simulation_results .png: Graph of Experiment 1 trajectories and the 50% warning threshold.  
* parameter_sweep.png: Graph of Experiment 2 sensitivity ($\alpha$) and memory ($\gamma$) sweeps.  
* llm_empirical_benchmark.png: Graph comparing real Qwen/Qwen2.5-1.5B-Instruct accuracy against Equation 1.  
* collapse_trajectory_data.csv, experiment2_sweep_data.csv, llm_benchmark_data.csv: Raw data tables for all experiments.  

## 7. Scope and Limitations

This framework models artificial neural networks and computational cognitive architectures using normalized, dimensionless variables. The current empirical benchmark tests a 1.5B-parameter open-source model (Qwen/Qwen2.5-1.5B-Instruct) with $n = 10$ trials per ordinal pressure tier, so future work will focus on larger sample sizes, frontier models, and multi-turn coding agents.

## 8. Conclusion

As AI compute scales exponentially, keeping models anchored to objective reality requires lightweight, continuous verification. By formalizing perceptual filtering, polarity, and empirical feedback into two coupled state-space equations, this framework provides a testable diagnostic tool to detect hallucinations, govern recursive self-improvement, and preserve human oversight on the path to superintelligence.

## License

Released free to use under the MIT License (code, paper, and figures). Please cite the author and Zenodo DOI when building on this work.
