"""
PPO (Proximal Policy Optimization) 算法实现
包含离散动作和连续动作版本
使用 GAE 计算优势函数，实现 Clip 截断机制

PPO vs TRPO 对比:
- TRPO: 使用 KL 散度约束 (D_KL(π_old || π_new) < δ)，需要计算二阶导数 (Hessian 矩阵), 
        实现复杂，需要共轭梯度法求解
- PPO: 使用 Clip 机制限制策略更新幅度，只需一阶导数，实现简单高效
       Clip 机制本质上是隐式地限制了 KL 散度，但无需显式计算

核心思想：通过截断目标函数防止策略更新过大，保证训练稳定性
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Categorical, Normal
import numpy as np
import gymnasium as gym
from collections import deque


# ==================== Actor-Critic 网络 ====================
class ActorCriticDiscrete(nn.Module):
    """
    离散动作空间的 Actor-Critic 网络
    Actor: 输出每个动作的概率
    Critic: 输出状态价值 V(s)
    """
    def __init__(self, state_dim, action_dim, hidden_dim=64):
        super(ActorCriticDiscrete, self).__init__()
        
        # Actor 网络（策略网络）
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim),
            nn.Softmax(dim=-1)  # 输出动作概率分布
        )
        
        # Critic 网络（价值网络）
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)  # 输出单一价值值
        )
    
    def forward(self, x):
        return self.actor(x), self.critic(x)
    
    def get_action(self, state, deterministic=False):
        """
        获取动作
        deterministic=True: 选择概率最大的动作（测试时用）
        deterministic=False: 根据概率分布采样动作（训练时用）
        """
        action_probs, _ = self.forward(torch.FloatTensor(state))
        if deterministic:
            return action_probs.argmax().item()
        dist = Categorical(action_probs)
        action = dist.sample()
        return action.item(), dist.log_prob(action)
    
    def get_dist_and_log_probs(self, states):
        """获取动作分布和对数概率（用于 PPO 更新）"""
        action_probs, _ = self.forward(states)
        dist = Categorical(action_probs)
        return dist, dist.log_probs


class ActorCriticContinuous(nn.Module):
    """
    连续动作空间的 Actor-Critic 网络
    Actor: 输出动作分布的均值和标准差
    Critic: 输出状态价值 V(s)
    """
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super(ActorCriticContinuous, self).__init__()
        
        # Actor 网络 - 输出动作均值
        self.actor_mean = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, action_dim)
            # 注意：这里不用激活函数，均值可以是任意实数
        )
        
        # 动作标准差（可学习参数）
        self.action_log_std = nn.Parameter(torch.zeros(action_dim))
        
        # Critic 网络
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, x):
        action_mean = self.actor_mean(x)
        action_std = torch.exp(self.action_log_std).expand_as(action_mean)
        value = self.critic(x)
        return action_mean, action_std, value
    
    def get_action(self, state, deterministic=False):
        """
        获取动作
        连续动作空间：从正态分布中采样
        """
        action_mean, action_std, _ = self.forward(torch.FloatTensor(state).unsqueeze(0))
        
        if deterministic:
            return action_mean.detach().numpy()[0]
        
        # 创建正态分布
        dist = Normal(action_mean, action_std)
        action = dist.sample()
        # 对动作进行裁剪，确保在合法范围内
        action = torch.clamp(action, -1, 1)
        
        return action.detach().numpy()[0], dist.log_prob(action).sum(dim=-1)
    
    def get_dist_and_log_probs(self, states):
        """获取动作分布和对数概率"""
        action_mean, action_std, _ = self.forward(states)
        dist = Normal(action_mean, action_std)
        return dist, dist.log_prob


# ==================== 经验缓冲区 ====================
class RolloutBuffer:
    """
    PPO 的经验缓冲区
    存储完整轨迹用于 on-policy 学习
    """
    def __init__(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.log_probs = []
        self.values = []
    
    def add(self, state, action, reward, done, log_prob, value):
        self.states.append(state)
        self.actions.append(action)
        self.rewards.append(reward)
        self.dones.append(done)
        self.log_probs.append(log_prob)
        self.values.append(value)
    
    def clear(self):
        self.__init__()
    
    def get(self):
        """返回所有数据"""
        return (
            np.array(self.states),
            np.array(self.actions),
            np.array(self.rewards),
            np.array(self.dones),
            np.array(self.log_probs),
            np.array(self.values)
        )


# ==================== GAE 优势估计 ====================
def compute_gae(rewards, values, dones, gamma=0.99, lam=0.95):
    """
    计算 GAE (Generalized Advantage Estimation)
    
    GAE 是一种方差和偏差的折中方案：
    - λ=0: 类似 TD 误差，低方差高偏差
    - λ=1: 类似蒙特卡洛，高方差低偏差
    
    参数:
        rewards: 每步奖励
        values: Critic 预测的状态价值
        dones: episode 结束标志
        gamma: 折扣因子
        lam: GAE 参数 λ
    
    返回:
        advantages: 优势函数 A(s,a) = Q(s,a) - V(s)
        returns: 回报 G_t = A_t + V(s_t)
    """
    advantages = []
    returns = []
    
    gae = 0  # GAE 累加器
    for t in reversed(range(len(rewards))):
        if t == len(rewards) - 1:
            next_value = 0
        else:
            next_value = values[t + 1]
        
        # 计算 TD 误差：δ_t = r_t + γ * V(s_{t+1}) - V(s_t)
        td_error = rewards[t] + gamma * next_value * (1 - dones[t]) - values[t]
        
        # GAE 递归计算：A_t = δ_t + γ * λ * A_{t+1}
        gae = td_error + gamma * lam * (1 - dones[t]) * gae
        advantages.insert(0, gae)
        
        # 回报 = 优势 + 当前价值估计
        returns.insert(0, advantages[0] + values[t])
    
    return np.array(advantages), np.array(returns)


# ==================== PPO 智能体 ====================
class PPOAgent:
    """
    PPO 智能体（支持离散和连续动作空间）
    
    核心创新：Clip 机制替代 TRPO 的 KL 约束
    ----------------------------------------
    TRPO 的约束优化问题:
        max E[π_new/π_old * A]
        s.t. D_KL(π_old || π_new) < δ
    
    PPO 的截断目标函数:
        L^CLIP(θ) = E[min(r_t(θ) * A_t, clip(r_t(θ), 1-ε, 1+ε) * A_t)]
    
    其中 r_t(θ) = π_θ(a|s) / π_θ_old(a|s) 是概率比率
    
    Clip 机制的作用:
    - 当优势 A > 0 时：限制概率比率不超过 1+ε，防止策略更新过大
    - 当优势 A < 0 时：限制概率比率不低于 1-ε，防止策略更新过大
    - 本质上是信任区域方法的简化版本
    """
    
    def __init__(self, state_dim, action_dim, is_continuous=False,
                 learning_rate=3e-4,
                 gamma=0.99,
                 lam=0.95,           # GAE 参数
                 clip_epsilon=0.2,   # PPO clip 范围
                 k_epochs=10,        # 每个 batch 更新次数
                 entropy_coef=0.01,  # 熵正则化系数
                 value_coef=0.5):    # 价值损失系数
        
        self.gamma = gamma
        self.lam = lam
        self.clip_epsilon = clip_epsilon
        self.k_epochs = k_epochs
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.is_continuous = is_continuous
        
        # 创建网络
        if is_continuous:
            self.policy = ActorCriticContinuous(state_dim, action_dim).to(self.device)
        else:
            self.policy = ActorCriticDiscrete(state_dim, action_dim).to(self.device)
        
        self.policy_old = type(self.policy)(state_dim, action_dim).to(self.device)
        self.policy_old.load_state_dict(self.policy.state_dict())
        
        # 优化器
        self.optimizer = optim.Adam(self.policy.parameters(), lr=learning_rate)
        
        # 经验缓冲区
        self.rollout = RolloutBuffer()
    
    def select_action(self, state, deterministic=False):
        """选择动作"""
        return self.policy_old.get_action(state, deterministic)
    
    def store_transition(self, state, action, reward, done, log_prob, value):
        """存储转移样本"""
        self.rollout.add(state, action, reward, done, log_prob, value)
    
    def update(self):
        """
        PPO 核心更新步骤
        
        损失函数组成:
        L = L^CLIP + c1 * L^VF - c2 * S[π_θ]
        
        其中:
        - L^CLIP: 截断的策略目标（主要损失）
        - L^VF: 价值函数损失
        - S[π_θ]: 策略熵（鼓励探索）
        """
        # 获取所有数据
        states, actions, rewards, dones, old_log_probs, values = self.rollout.get()
        
        # 转换为 tensor
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions) if not self.is_continuous else torch.FloatTensor(actions)
        old_log_probs = torch.FloatTensor(old_log_probs).to(self.device)
        values = torch.FloatTensor(values).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        
        # 计算 GAE 优势
        advantages, returns = compute_gae(rewards.cpu().numpy(), 
                                          values.cpu().numpy(), 
                                          dones.cpu().numpy(),
                                          self.gamma, self.lam)
        advantages = torch.FloatTensor(advantages).to(self.device)
        returns = torch.FloatTensor(returns).to(self.device)
        
        # 标准化优势（重要技巧，提高训练稳定性）
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # 多次更新策略
        for _ in range(self.k_epochs):
            # 获取当前策略的动作分布和对数概率
            if self.is_continuous:
                dist, log_prob_func = self.policy.get_dist_and_log_probs(states)
                log_probs = log_prob_func(actions).sum(dim=-1)
                # 连续动作的熵
                entropy = dist.entropy().mean()
            else:
                dist, log_probs = self.policy.get_dist_and_log_probs(states)
                log_probs = log_probs.gather(1, actions.unsqueeze(1)).squeeze(1)
                # 离散动作的熵
                entropy = -(dist.probs * dist.probs.log()).sum(dim=-1).mean()
            
            # 计算概率比率 r_t(θ) = π_θ(a|s) / π_θ_old(a|s)
            # log(r_t) = log(π_θ) - log(π_θ_old)
            ratios = torch.exp(log_probs - old_log_probs)
            
            # === PPO 核心：Clip 截断目标函数 ===
            # 计算未截断的损失：L1 = r_t * A_t
            surr1 = ratios * advantages
            
            # 计算截断的损失：L2 = clip(r_t, 1-ε, 1+ε) * A_t
            clipped_ratios = torch.clamp(ratios, 1 - self.clip_epsilon, 1 + self.clip_epsilon)
            surr2 = clipped_ratios * advantages
            
            # 取两者的最小值（保守更新）
            policy_loss = -torch.min(surr1, surr2).mean()
            
            # 价值函数损失（MSE）
            value_loss = nn.MSELoss()(values, returns)
            
            # 总损失 = 策略损失 + 价值系数 * 价值损失 - 熵系数 * 熵
            # 注意：熵前面是负号，因为我们要最大化熵（最小化负熵）
            loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            # 梯度裁剪（防止梯度爆炸）
            nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            self.optimizer.step()
        
        # 更新旧策略
        self.policy_old.load_state_dict(self.policy.state_dict())
        
        # 清空缓冲区
        self.rollout.clear()
        
        return loss.item()
    
    def save(self, path):
        torch.save(self.policy.state_dict(), path)
    
    def load(self, path):
        state_dict = torch.load(path)
        self.policy.load_state_dict(state_dict)
        self.policy_old.load_state_dict(state_dict)


# ==================== 训练函数 ====================
def train_ppo(env_name='Pendulum-v1', 
              num_episodes=1000, 
              max_steps=200,
              target_reward=-150):
    """
    训练 PPO 智能体
    
    Pendulum 环境说明:
    - 状态：[cos(theta), sin(theta), dtheta]
    - 动作：力矩 [-2, 2]
    - 奖励：-(theta^2 + 0.1*dtheta^2 + 0.001*action^2)
    - 目标：保持摆锤竖直向上（theta=0），奖励接近 0
    """
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    
    # 判断是否为连续动作空间
    if isinstance(env.action_space, gym.spaces.Box):
        is_continuous = True
        action_dim = env.action_space.shape[0]
    else:
        is_continuous = False
        action_dim = env.action_space.n
    
    print(f"环境：{env_name}")
    print(f"状态维度：{state_dim}, 动作维度：{action_dim}")
    print(f"动作类型：{'连续' if is_continuous else '离散'}")
    
    agent = PPOAgent(state_dim, action_dim, is_continuous=is_continuous)
    
    episode_rewards = []
    recent_rewards = deque(maxlen=100)
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        total_reward = 0
        
        for step in range(max_steps):
            # 选择动作
            if is_continuous:
                action, log_prob = agent.select_action(state)
            else:
                action, log_prob = agent.select_action(state)
            
            # 获取当前状态价值（用于 GAE）
            with torch.no_grad():
                if is_continuous:
                    _, _, value = agent.policy_old(torch.FloatTensor(state).unsqueeze(0).to(agent.device))
                else:
                    _, value = agent.policy_old(torch.FloatTensor(state).unsqueeze(0).to(agent.device))
            value = value.cpu().numpy()[0, 0]
            
            # 执行动作
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # 存储转移
            agent.store_transition(state, action, reward, done, 
                                   log_prob.cpu().numpy()[0] if hasattr(log_prob, 'cpu') else log_prob, 
                                   value)
            
            state = next_state
            total_reward += reward
            
            if done:
                break
        
        # 更新策略
        agent.update()
        
        episode_rewards.append(total_reward)
        recent_rewards.append(total_reward)
        avg_reward = np.mean(recent_rewards)
        
        if (episode + 1) % 20 == 0:
            print(f"回合 {episode + 1}/{num_episodes}, "
                  f"奖励：{total_reward:.2f}, "
                  f"平均奖励：{avg_reward:.2f}")
        
        if avg_reward >= target_reward:
            print(f"\n在回合 {episode + 1} 达到目标奖励 {target_reward}!")
            break
    
    env.close()
    
    agent.save('ppo_' + env_name.replace('-', '_') + '.pth')
    print("模型已保存")
    
    return agent, episode_rewards


# ==================== 测试函数 ====================
def test_ppo(env_name='Pendulum-v1', num_episodes=10, render=False):
    """测试 PPO 智能体"""
    env = gym.make(env_name, render_mode='human' if render else None)
    state_dim = env.observation_space.shape[0]
    
    if isinstance(env.action_space, gym.spaces.Box):
        is_continuous = True
        action_dim = env.action_space.shape[0]
    else:
        is_continuous = False
        action_dim = env.action_space.n
    
    agent = PPOAgent(state_dim, action_dim, is_continuous=is_continuous)
    agent.load('ppo_' + env_name.replace('-', '_') + '.pth')
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        total_reward = 0
        
        for _ in range(200):
            action, _ = agent.select_action(state, deterministic=True)
            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            
            if terminated or truncated:
                break
        
        print(f"测试回合 {episode + 1}: 奖励 = {total_reward:.2f}")
    
    env.close()


if __name__ == '__main__':
    # 训练连续动作版本（Pendulum）
    agent, rewards = train_ppo(env_name='Pendulum-v1', num_episodes=1000)
    
    # 测试
    # test_ppo(render=False)
