# Autonomous Agent for Closed-Loop Anesthesia
**Author: Tarun Sai Potluri (220962117)**
<br>
*Project for CSE 4478: Reinforcement Learning*

![Python](https://img.shields.io/badge/Python-3.10-blue.svg)
![Gymnasium](https://img.shields.io/badge/Gymnasium-v1.2-green.svg)
![Stable Baselines3](https://img.shields.io/badge/Stable--Baselines3-v2.7-orange.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-v2.8-red.svg)

---

### **Project Overview**

This project demonstrates the development of a deep reinforcement learning (RL) agent to automate propofol administration in a simulated closed-loop anesthesia system. The goal is to train an autonomous agent that can intelligently adjust a propofol infusion pump to maintain a patient's sedation level at a precise target.

The core of the project is a "digital patient" built as a custom [Gymnasium](https://gymnasium.farama.org/) environment. This simulator implements the high-fidelity, 3-compartment **Schnider PK/PD model** to simulate the complex dynamics of how propofol is distributed and cleared by the human body.

A **Soft Actor-Critic (SAC)** agent was trained using [Stable-Baselines3](https://stable-baselines3.readthedocs.io/en/master/) to learn an optimal control policy.

### **Final Results**

The final trained agent (the "best model" saved after 250,000 timesteps) learned a sophisticated and clinically-relevant "bolus-maintenance" strategy. It successfully brings the patient's effect-site concentration ($C_e$) to the target and holds it stable, prioritizing patient safety and smooth control.

![Final SAC Agent Performance](sac_anesthesia_results.png)

#### **Performance Metrics**

The quantitative performance of the final model over the 120-minute simulation:

| Metric | Value |
| :--- | :--- |
| **Root Mean Square Error (RMSE)** | 0.6161 mcg/mL |
| **Mean Absolute Error (MAE)** | 0.3947 mcg/mL |
| **Time in Target Zone (±0.2)** | 23.14% |
| **Settling Time** | 78 minutes |
| **Maximum Overshoot** | 0.7049 mcg/mL |
| **Total Drug Administered** | 1.19 mg |

### **Analysis of Results**

* **Learned Strategy:** The "Control Actions" plot shows the agent learned a "bolus-maintenance" strategy. It starts with a high-infusion "bolus" (spike to 0.025 mg/min) to quickly raise the $C_e$, then drops to a low, stable "maintenance" dose ($\sim$0.01 mg/min) to counteract the patient's drug clearance. This is a non-trivial, realistic strategy.
* **Strengths:** The agent is extremely safe and stable. The low `Total Drug Administered` (1.19 mg) and minimal `Maximum Overshoot` (0.70 mg/mL) show it successfully learned to avoid the `safety_penalty` from the reward function.
* **Limitations:** The main limitation is the **`Settling Time` of 78 minutes**. The agent's policy is "overly-cautious" because the reward function heavily prioritized safety and drug conservation.

### **Development & Environment Design**

The core of this project was engineering a stable environment (`AnesthesiaEnv`) and a reward function that could guide the agent to a successful policy.

#### **State Space**
The agent observes a 3-part vector at each step:
1.  `current_ce`: The current effect-site concentration.
2.  `error`: The difference `current_ce - target_ce`. This explicitly tells the agent its performance relative to the goal.
3.  `time_normalized`: The simulation time scaled from `0.0` to `1.0`. This gives the agent context to perform different actions (e.g., "bolus" at the start, "maintain" at the end).

#### **Reward Shaping**
The final reward function is a sum of five components designed to balance competing objectives:
1.  **`distance_reward`**: A smooth Gaussian reward that peaks at +1.0 when `error` is 0.
2.  **`zone_bonus`**: A "jackpot" bonus for being inside the `±0.2` target zone.
3.  **`smoothness_penalty`**: A small penalty for "jerky" control (large changes in action), encouraging a stable infusion rate.
4.  **`conservation_penalty`**: A small penalty for using more drug, encouraging efficiency.
5.  **`safety_penalty`**: A large, escalating penalty for dangerously high $C_e$ levels ($> 8.0$), ensuring safety.

#### **Development Challenges**
The training logs revealed several key challenges that were overcome:
* **"Do-Nothing" Policy:** Initial attempts with simpler rewards caused the agent to get stuck in a "local minimum" where it would do nothing and accept a small, predictable penalty (a score of -12.0).
* **"Forgetting":** The agent would successfully learn (e.g., `eval_reward = +7.97` at 15k steps) but then "forget" its strategy due to over-exploration (dropping to `eval_reward = -201.85` at 30k steps).
* **The Solution:** These issues were solved by:
    1.  Using `learning_starts=1000` to "warm-up" the replay buffer with random data.
    2.  Implementing the sophisticated 5-part reward function.
    3.  Using an `EvalCallback` to save only the *best* model (which scored **+138.54**) during the entire training run.

### **How to Run**

1.  **Clone the repository:**
    ```bash
    git clone [https://github.com/your-username/your-repo-name.git](https://github.com/your-username/your-repo-name.git)
    cd your-repo-name
    ```
2.  **Install dependencies:**
    This project requires `gymnasium`, `stable-baselines3` (with `torch`), `matplotlib`, and `scipy`.
    ```bash
    pip install gymnasium stable-baselines3[torch] matplotlib scipy
    ```
3.  **Run the Notebook:**
    Open and run the `rl_project.ipynb` notebook in a Jupyter or Google Colab environment. The notebook is divided into:
    * **Cell 1:** `AnesthesiaEnv` class definition (the patient simulator).
    * **Cell 2:** `pip install` for dependencies.
    * **Cell 3:** The main training, evaluation, and plotting script.

### **Future Work**

* **Improve Settling Time:** Add a `time_penalty` to the reward function to incentivize the agent to reach the target zone faster.
* **Patient Variability:** Create a more robust agent by randomizing the patient's `age`, `weight`, and `height` at the start of each training episode.
* **Integrate Vitals:** As proposed in the initial report, add Heart Rate and Blood Pressure to the state space by implementing a more complex PD model.
