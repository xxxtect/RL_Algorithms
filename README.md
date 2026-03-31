# 强化学习算法教学示例

本仓库包含三种经典的深度强化学习算法实现，使用 PyTorch 编写，代码简洁并带有详细中文注释，适合作为强化学习入门的教学示例。

---

## 目录结构

```
D:\RL_Algorithms\
├── DQN\
│   ├── dqn.py           # DQN 算法实现（CartPole 环境）
│   └── requirements.txt
│
├── PPO\
│   ├── ppo.py           # PPO 算法实现（离散 + 连续动作）
│   └── requirements.txt
│
└── DDPG_SAC\
    ├── ddpg_sac.py      # DDPG 和 SAC 算法实现
    └── requirements.txt
```

---

## 算法对比总览

| 算法 | 全名 | 动作空间 | 算法类型 | 探索方式 |
|------|------|----------|----------|----------|
| **DQN** | Deep Q-Network | 离散 | Value-based | ε-greedy |
| **PPO** | Proximal Policy Optimization | 离散/连续 | Policy-based | 策略熵 |
| **DDPG** | Deep Deterministic Policy Gradient | 连续 | Actor-Critic | 外部噪声 |
| **SAC** | Soft Actor-Critic | 连续 | Actor-Critic (最大熵) | 策略熵最大化 |

---

## 1. DQN (Deep Q-Network)

### 核心思想

DQN 结合了 Q-Learning 和深度神经网络，通过价值函数近似来学习最优策略。

### 关键组件

```
┌─────────────────────────────────────────────────────────┐
│  状态 s → Q 网络 → Q(s,a₁), Q(s,a₂), ..., Q(s,aₙ)      │
│                    ↓                                    │
│  经验回放池：存储 (s, a, r, s', done)                   │
│                    ↓                                    │
│  目标网络：定期更新，稳定训练                            │
└─────────────────────────────────────────────────────────┘
```

### 核心公式

**TD 误差计算:**
```python
# 目标 Q 值 = 奖励 + 折扣因子 * 下一状态最大 Q 值
target_q = reward + gamma * max(Q_target(next_state)) * (1 - done)

# TD 误差 = 目标 Q 值 - 当前 Q 值
td_error = target_q - Q(state, action)
```

**ε-greedy 探索:**
```python
if random() < epsilon:
    action = random_action()      # 探索
else:
    action = argmax(Q(state))     # 利用
```

### 运行示例
```bash
cd D:\RL_Algorithms\DQN
pip install -r requirements.txt
python dqn.py
```

---

## 2. PPO (Proximal Policy Optimization)

### PPO vs TRPO 对比

| 特性 | TRPO | PPO |
|------|------|-----|
| 约束方式 | KL 散度约束 `D_KL < δ` | Clip 截断 |
| 优化方法 | 二阶导数 + 共轭梯度 | 一阶导数 + SGD |
| 实现难度 | 复杂 | 简单 |

### Clip 机制核心代码

```python
# 概率比率 r_t(θ) = π_θ(a|s) / π_θ_old(a|s)
ratios = torch.exp(new_log_probs - old_log_probs)

# 截断目标函数
surr1 = ratios * advantages
surr2 = torch.clamp(ratios, 1-ε, 1+ε) * advantages
policy_loss = -torch.min(surr1, surr2).mean()
```

### GAE 优势估计

```python
# TD 误差：δ_t = r_t + γ * V(s_{t+1}) - V(s_t)
td_error = reward + gamma * next_value * (1 - done) - current_value

# GAE 递归：A_t = δ_t + γ * λ * A_{t+1}
gae = td_error + gamma * lam * (1 - done) * gae
```

### 运行示例
```bash
cd D:\RL_Algorithms\PPO
pip install -r requirements.txt
python ppo.py  # Pendulum 连续环境
```

---

## 3. DDPG & SAC (连续控制算法)

### 数学公式对比

| 组件 | DDPG | SAC |
|------|------|-----|
| **策略类型** | 确定性 `μ(s)` | 随机 `π(a|s)` |
| **Target Q** | `r + γ * Q'(s', μ'(s'))` | `r + γ * (Q' - α * log π)` |
| **Actor Loss** | `-E[Q(s, μ(s))]` | `E[α * log π - Q]` |
| **探索方式** | 外部高斯噪声 | 策略熵最大化 |

### Target Q 计算对比

```python
# ============ DDPG ============
with torch.no_grad():
    next_action = actor_target(next_state)          # 确定性动作
    target_q = critic_target(next_state, next_action)
    target_q = reward + gamma * target_q * (1 - done)

# ============ SAC ============
with torch.no_grad():
    next_action, log_prob = actor.sample(next_state)  # 随机采样
    next_q1, next_q2 = critic_target(next_state, next_action)
    next_q = torch.min(next_q1, next_q2)              # 双 Q 取最小
    # 熵项修正
    target_q = reward + gamma * (next_q - alpha * log_prob) * (1 - done)
```

### 双 Q 网络结构（SAC）

```
状态 + 动作 → ┌→ Q1 网络 → q1 ─┐
              │                ├→ min(q1, q2)
              └→ Q2 网络 → q2 ─┘
```

### 自动温度调节（SAC）

```python
# 目标熵：H_target = -action_dim
# 优化 α 使策略熵接近目标熵
alpha_loss = (-alpha * (log_prob + target_entropy)).mean()
```

### 运行示例
```bash
cd D:\RL_Algorithms\DDPG_SAC
pip install -r requirements.txt
python ddpg_sac.py  # 默认训练 SAC
```

---

## 环境说明

### CartPole-v1 (DQN)
- **状态**: 小车位置、速度、杆角度、角速度 (4 维)
- **动作**: 向左/向右推 (2 个离散动作)
- **奖励**: 每存活一步 +1
- **目标**: 保持平衡，最大奖励 500

### Pendulum-v1 (PPO/DDPG/SAC)
- **状态**: `cos(θ), sin(θ), 角速度` (3 维)
- **动作**: 力矩 `[-2, 2]` (连续)
- **奖励**: `-(θ² + 0.1*ω² + 0.001*a²)`
- **目标**: 保持竖直向上（奖励接近 0）

---

## 快速开始

### 1. 安装依赖
```bash
pip install gymnasium torch numpy
pip install gymnasium[classic-control]  # CartPole 环境
```

### 2. 训练各算法

```bash
# DQN - CartPole
python D:\RL_Algorithms\DQN\dqn.py

# PPO - Pendulum (连续)
python D:\RL_Algorithms\PPO\ppo.py

# DDPG - Pendulum
# 修改 ddpg_sac.py 的 main 部分调用 train_ddpg()

# SAC - Pendulum
python D:\RL_Algorithms\DDPG_SAC\ddpg_sac.py
```

---

## 超参数参考

### DQN
```python
learning_rate=0.001, gamma=0.99, 
epsilon=1.0, epsilon_min=0.01, epsilon_decay=0.995,
buffer_capacity=10000, batch_size=64
```

### PPO
```python
learning_rate=3e-4, gamma=0.99, lam=0.95,
clip_epsilon=0.2, k_epochs=10,
entropy_coef=0.01, value_coef=0.5
```

### DDPG
```python
actor_lr=1e-4, critic_lr=1e-3, gamma=0.99,
tau=0.005, noise_std=0.1, batch_size=256
```

### SAC
```python
actor_lr=3e-4, critic_lr=3e-4, alpha_lr=3e-4,
gamma=0.99, tau=0.005, batch_size=256
```

---

## 算法选择指南

| 需求 | 推荐算法 |
|------|----------|
| 离散动作空间 | DQN 或 PPO |
| 连续动作空间 | SAC (优先) 或 DDPG |
| 训练稳定性 | SAC > PPO > DDPG > DQN |
| 样本效率 | SAC > DDPG > PPO > DQN |
| 实现简单性 | DQN > PPO > DDPG > SAC |

---

## 参考资源

- [DQN 论文](https://arxiv.org/abs/1312.5602)
- [PPO 论文](https://arxiv.org/abs/1707.06347)
- [DDPG 论文](https://arxiv.org/abs/1509.02971)
- [SAC 论文](https://arxiv.org/abs/1812.05905)
- [Gymnasium 文档](https://gymnasium.farama.org/)
- [PyTorch 文档](https://pytorch.org/docs/)
