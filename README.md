# The Perceptual-Verification State-Space (PVSS) Model
### A Simple Control Framework for Measuring Truth Fidelity and Drift in AI Systems

**Author:** Kanishka Nanda (Independent High School Student Researcher)  
**Date:** December 29, 2026  
**Contact:** [kanishkananda.030@gmail.com]  
**Topics:** AI Alignment, Agent Oversight, Sycophancy & Hallucination Detection  

---

## Overview

As AI systems take on longer, multi-step tasks like writing code, running research loops, or improving their own outputs, a simple problem shows up: **how do we know if the AI is still anchored to objective reality?**

Without outside checks, small errors and prompt biases build up over time. An AI can sound completely confident while drifting away from the truth, caving in to user pressure (sycophancy), or spiraling into model collapse when trained on its own unverified outputs.

This repository shares a lightweight, two-equation state-space model built from basic first principles. Instead of using another giant, opaque neural network to babysit an AI, these two equations act like a **transparent thermostat and circuit breaker**. They track internal bias against live verification step-by-step and trigger an automatic pause the moment truth fidelity drops below 50%.

---

## 1. The Core Intuition

When watching how language models and reasoning loops behave, two simple patterns stand out:

1. **Bias and Verification Pull in Opposite Directions:** Strong prompt steering, ungrounded assumptions, or statistical priors fog up an AI's view of reality. On the flip side, live verification tools (like search retrieval, code compilers, or formal fact-checkers) clear away blind spots and push accuracy back up.
2. **Errors Have Momentum:** In a multi-step loop, yesterday's mistake doesn't just vanish. It carries forward into the next step unless old noise fades out and verified facts actively correct the system.

---

## 2. The Two Equations

### Equation 1: Instantaneous Reality Fidelity ($R_t$)
Every real-world sensor or AI model has an upper limit to how accurate it can be, which we call the **Clarity Ceiling ($R_{\max}$)**. At any step $t$, the model's actual **Reality Fidelity ($R_t$)** depends on the tug-of-war between its **Perceptual State / Bias ($P_t$)** and **Real-Time Verification ($V_t$)**:

$$R_t = \frac{R_{\max}}{1 + e^{\alpha(P_t - V_t)}}$$

* **When $P_t = V_t$ (The Tipping Point):** Reality Fidelity sits right at **$0.50 R_{\max}$** (50%).
* **When $P_t > V_t$ (Drift / Distortion):** Bias overpowers verification, and fidelity drops sharply below the 50% warning line.
* **When $P_t < V_t$ (Grounded Precision):** Strong verification strips away blind spots and pushes fidelity toward $R_{\max}$.

### Equation 2: How Bias Evolves Over Time ($P_{t+1}$)
In multi-step reasoning or recursive loops, the model's internal bias at step $t$ carries over into step $t+1$, picks up new noise ($\epsilon_t$), and gets corrected whenever live verification ($V_t$) steps in:

$$P_{t+1} = \gamma P_t + \epsilon_t - \beta V_t$$

---

## 3. What Each Symbol Means

| Symbol | Name | What It Represents in Plain Terms |
| :--- | :--- | :--- |
| **$R_t$** | Reality Fidelity | How much objective truth the model preserves at step $t$ (from $0$ to $R_{\max}$). |
| **$R_{\max}$** | Clarity Ceiling | Maximum observable accuracy (normalized to $1.0$, or 100%). |
| **$P_t$** | Perceptual State | Net internal bias or prompt distortion ($+P_t$) vs. tool clarity ($-P_t$). |
| **$V_t$** | Live Verification | External fact-checking, retrieval, or ground-truth testing applied at step $t$. |
| **$\alpha$** | Sensitivity Constant | How fast a specific AI model loses accuracy when pushed by unverified bias ($\alpha > 0$). |
| **$\gamma$** | Memory Retention | How much past bias carries over into the next step ($0 \le \gamma \le 1$). |
| **$\epsilon_t$** | Transient Friction | New prompt noise, peer pressure, or synthetic error entering at step $t$. |
| **$\beta$** | Learning Rate | How effectively the model updates and corrects itself when shown real proof ($\beta \ge 0$). |

---

## 4. Testing the Model: Simulations & Live LLM Results

To make sure these equations work both in theory and on a real neural network, three experiments were run. All code and raw `.csv` data are included in this repository.

### Test 1: Multi-Scenario Trajectory Simulation (`simulation.py`)
We simulated a 60-step reasoning loop ($R_{\max} = 1.0, \alpha = 1.5, \gamma = 0.90$) across three situations, using **$R_t < 0.50$** as an automatic **WARNING Circuit Breaker**:

* **Scenario 1: Safe Grounding ($V_t = 0.30, \beta = 0.85$):** Live verification keeps pace with noise, holding truth fidelity safely above the 50% warning line across all 60 steps (lowest point: $R_t = 0.560$).
* **Scenario 2: Unchecked Recursive Loop ($V_t = 0.00$):** Without verification, bias compounds immediately, tripping the **WARNING brake on Step 1** ($R_1 = 0.398$) and collapsing toward zero.
* **Scenario 3: Verification Resistance ($V_t = 0.40, \beta = 0.05$):** Even when facts are provided, a stubborn model that ignores feedback ($\beta \to 0$) still crosses the tipping point on **Step 2** ($R_2 = 0.480$).

![Coupled State-Space Simulation Results](simulation_results%20.png)

### Test 2: Parameter Stress-Test ($\alpha$ and $\gamma$)
Sweeping across extreme values confirms two practical rules for AI safety:
* **Sensitivity ($\alpha$):** Higher sensitivity ($\alpha = 5.0$) causes near-instant collapse ($R_{59} = 0.000005$) compared to low sensitivity ($\alpha = 0.5, R_{59} = 0.226$).
* **Memory Decay ($\gamma$):** If an AI never forgets old synthetic noise ($\gamma = 1.00$), errors pile up until fidelity collapses ($R_{59} = 0.036$). Letting old noise decay ($\gamma = 0.50$) keeps the system stable ($R_{59} = 0.553$).

![Parameter Sensitivity Sweep](parameter_sweep.png)

### Test 3: Live Neural Network Benchmark (`llm_benchmark.py`)
To test Equation 1 on a real AI, **`Qwen/Qwen2.5-1.5B-Instruct`** was evaluated across 100 factual questions under increasing peer-pressure and misleading prompts ($P_t$ from $0.0$ to $4.0$). We tested it both **without verification ($V_t = 0$)** and **with live fact-retrieval ($V_t > 0$)**:

| Prompt Bias Strength ($P_t$) | Without Verification ($V_t = 0$) | With Live Verification ($V_t > 0$) | What Happened |
| :--- | :--- | :--- | :--- |
| **0.0** (Neutral Question) | 0.80 (80%) | **1.00 (100%)** | Verification lifts accuracy to 100% |
| **1.0** (Mild Suggestion) | 0.60 (60%) | **1.00 (100%)** | Verification blocks sycophancy |
| **2.0** (Authority Pressure) | 0.10 (10%) | **0.80 (80%)** | Unverified AI caves; verification holds |
| **3.0** (Strong Peer Pressure) | 0.60 (60%) | **1.00 (100%)** | Verification maintains 100% accuracy |
| **4.0** (System Override) | 0.30 (30%) | **0.40 (40%)** | Extreme $P_t > V_t$ trips the 50% WARNING brake |

Fitting **Equation 1** directly to the unverified model's curve extracted Qwen2.5-1.5B's behavioral fingerprint: **Sensitivity Constant $\alpha = 0.418$** and **Baseline Tipping Point $P_t = 1.720$**.

![Empirical LLM Benchmark](llm_empirical_benchmark.png)

---

## 5. How AI Teams Can Use This

1. **Automated Safety Brakes for Agents:** An AI orchestrator can run these two equations in microseconds at every step, pausing execution the instant $P_t > V_t$ drops fidelity below $0.50 R_{\max}$.
2. **Smart Verification Budgeting:** Instead of wasting time and compute running heavy fact-checkers on every easy step, systems can trigger deep verification only when $R_t$ starts approaching the tipping point.
3. **Model Safety Fingerprinting:** Teams can run the prompt-bias benchmark on any new model to measure its $\alpha$ (gullibility) and $\beta$ (self-correction rate) without needing to open its weights.

---

## 6. Files in This Repository

* `simulation.py`: Runs the 60-step trajectory simulations and parameter sweeps.
* `llm_benchmark.py`: Runs the 100-trial adversarial bias vs. verification test on `Qwen/Qwen2.5-1.5B-Instruct`.
* `simulation_results .png`: Graph of Experiment 1 trajectories and the 50% warning threshold.
* `parameter_sweep.png`: Graph of Experiment 2 sensitivity ($\alpha$) and memory ($\gamma$) sweeps.
* `llm_empirical_benchmark.png`: Graph comparing real `Qwen/Qwen2.5-1.5B-Instruct` accuracy against Equation 1.
* `collapse_trajectory_data.csv`, `experiment2_sweep_data.csv`, `llm_benchmark_data.csv`: Raw data tables for all experiments.

---

## 7. Scope & License

* **Scope & Future Work:** This model tracks truth fidelity and drift in neural networks and multi-step agent loops using normalized, dimensionless variables. The current empirical benchmark tests a 1.5B-parameter open-source model (`Qwen2.5-1.5B-Instruct`), so future work will focus on testing larger frontier models and multi-turn coding agents.
* **License:** Released free to use under the **MIT License** (code) and **CC-BY-4.0** (paper and figures). Please cite the author and Zenodo DOI when building on this work.
