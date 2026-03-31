"""
DDPG (Deep Deterministic Policy Gradient) 和 SAC (Soft Actor-Critic) 算法实现
用于连续动作空间控制

两者对比:
========================================
DDPG:
- 确定性策略：μ(s) 直接输出确定动作
- 探索：外部噪声（如 OU 噪声或高斯噪声）
- Target Q: y = r + γ * Q_target(s', μ_target(s'))
- Actor Loss: -E[Q(s, μ(s))] (最大化 Q 值)

SAC:
- 随机策略：π(a|s) 输出动作分布
- 探索：基于最大熵，策略本身具有随机性
- Target Q: y = r + γ * (Q_target(s', a') - α * log π(a'|s'))
  其中 a' ~ π(·|s')
- Actor Loss: E[α * log π(a|s) - Q(s, a)] (最大化熵 + 奖励)
- 双 Q 网络：取两个 Q 网络的最小值缓解过估计
- 自动温度调节：通过优化α来维持目标熵
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.distributions import Normal, TanhNormal
import numpy as np
from collections import deque
import random
import gymnasium as gym
import copy


# ==================== 经验回放池 ====================
class ReplayBuffer:
    """经验回放池（与 DQN 类似）"""
    def __init__(self, capacity=100000):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.float32),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32)
        )
    
    def __len__(self):
        return len(self.buffer)


# ==================== DDPG 网络 ====================
class DDPG_Actor(nn.Module):
    """
    DDPG Actor 网络（确定性策略）
    输入：状态
    输出：确定性动作（经过 tanh 限制在 [-1, 1]）
    """
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(DDPG_Actor, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
            nn.Tanh()  # 限制动作在 [-1, 1]
        )
    
    def forward(self, x):
        return self.network(x)
    
    def get_action(self, state, noise=0.0):
        """
        获取动作（添加外部噪声用于探索）
        """
        action = self.forward(torch.FloatTensor(state))
        action = action.detach().numpy()
        # 添加高斯噪声进行探索
        if noise > 0:
            action += np.random.normal(0, noise, size=action.shape)
        return action


class DDPG_Critic(nn.Module):
    """
    DDPG Critic 网络
    输入：状态 + 动作
    输出：Q 值
    """
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(DDPG_Critic, self).__init__()
        # 状态和动作拼接后输入
        self.network = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, x, a):
        # 拼接状态和动作
        xa = torch.cat([x, a], dim=-1)
        return self.network(xa)


# ==================== DDPG 智能体 ====================
class DDPGAgent:
    """
    DDPG 智能体
    
    核心思想：
    1. 确定性策略梯度：直接学习从状态到动作的映射 μ: S → A
    2. 外部噪声探索：使用 OU 噪声或高斯噪声添加随机性
    3. Target Q 计算：y = r + γ * Q'(s', μ'(s'))
    4. Actor Loss：最大化 Q(s, μ(s))，即 -E[Q(s, μ(s))]
    """
    
    def __init__(self, state_dim, action_dim, action_bounds=1.0,
                 actor_lr=1e-4, critic_lr=1e-3,
                 gamma=0.99,
                 tau=0.005,          # 软更新系数
                 buffer_capacity=100000,
                 batch_size=256,
                 noise_std=0.1):     # 探索噪声标准差
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.action_bounds = action_bounds
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.noise_std = noise_std
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 创建 Actor 和 Critic
        self.actor = DDPG_Actor(state_dim, action_dim).to(self.device)
        self.actor_target = copy.deepcopy(self.actor)
        
        self.critic = DDPG_Critic(state_dim, action_dim).to(self.device)
        self.critic_target = copy.deepcopy(self.critic)
        
        # 优化器
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=critic_lr)
        
        # 经验回放池
        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)
    
    def select_action(self, state, evaluate=False):
        """
        选择动作
        evaluate=True: 不添加噪声（测试时用）
        evaluate=False: 添加噪声进行探索
        """
        if evaluate:
            return self.actor.get_action(state, noise=0.0)
        else:
            return self.actor.get_action(state, noise=self.noise_std)
    
    def store_transition(self, state, action, reward, next_state, done):
        self.replay_buffer.push(state, action, reward, next_state, done)
    
    def update(self):
        """
        更新 DDPG 网络
        
        Critic Loss:
            L = E[(Q(s,a) - y)^2]
            其中 y = r + γ * Q_target(s', μ_target(s'))
        
        Actor Loss:
            L = -E[Q(s, μ(s))]
            最大化 Q 值等价于最小化负 Q 值
        """
        if len(self.replay_buffer) < self.batch_size:
            return
        
        # 采样
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.FloatTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        
        # ==================== 更新 Critic ====================
        # 计算目标 Q 值：y = r + γ * Q_target(s', μ_target(s'))
        with torch.no_grad():
            next_actions = self.actor_target(next_states)
            target_q = self.critic_target(next_states, next_actions)
            target_q = rewards + self.gamma * target_q * (1 - dones)
        
        # 计算当前 Q 值
        current_q = self.critic(states, actions)
        
        # Critic 损失（MSE）
        critic_loss = nn.MSELoss()(current_q, target_q)
        
        # 优化 Critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_optimizer.step()
        
        # ==================== 更新 Actor ====================
        # Actor Loss: -E[Q(s, μ(s))]
        # 最大化 Q 值，即最小化负 Q 值
        pred_actions = self.actor(states)
        actor_loss = -self.critic(states, pred_actions).mean()
        
        # 优化 Actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optimizer.step()
        
        # ==================== 软更新目标网络 ====================
        # θ_target = τ * θ + (1-τ) * θ_target
        for target_param, param in zip(self.critic_target.parameters(), self.critic.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        
        for target_param, param in zip(self.actor_target.parameters(), self.actor.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        
        return actor_loss.item(), critic_loss.item()
    
    def save(self, path):
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'actor_target': self.actor_target.state_dict(),
            'critic_target': self.critic_target.state_dict()
        }, path)
    
    def load(self, path):
        checkpoint = torch.load(path)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.actor_target.load_state_dict(checkpoint['actor_target'])
        self.critic_target.load_state_dict(checkpoint['critic_target'])


# ==================== SAC 网络 ====================
class SAC_Actor(nn.Module):
    """
    SAC Actor 网络（随机策略）
    输出：高斯分布的均值和对数标准差
    使用 Tanh 变换限制动作范围
    """
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(SAC_Actor, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim * 2)  # 输出 mean 和 log_std
        )
        
        # 动作范围
        self.action_dim = action_dim
        self.LOG_STD_MAX = 2
        self.LOG_STD_MIN = -20
    
    def forward(self, x):
        h = self.network(x)
        mean = h[:, :self.action_dim]
        log_std = h[:, self.action_dim:]
        # 限制对数标准差范围
        log_std = torch.clamp(log_std, self.LOG_STD_MIN, self.LOG_STD_MAX)
        return mean, log_std
    
    def get_action(self, state, deterministic=False):
        """
        获取动作
        deterministic=True: 使用均值（测试时用）
        deterministic=False: 采样（训练时用）
        """
        mean, log_std = self.forward(torch.FloatTensor(state).unsqueeze(0))
        std = torch.exp(log_std)
        
        if deterministic:
            return torch.tanh(mean).detach().numpy()[0]
        
        # 使用重参数化技巧采样
        dist = Normal(mean, std)
        z = dist.rsample()  # 重参数化采样
        action = torch.tanh(z)
        
        # 计算对数概率（包含 tanh 变换的修正项）
        log_prob = dist.log_prob(z) - torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        
        return action.detach().numpy()[0], log_prob.detach().numpy()[0, 0]
    
    def sample(self, states):
        """批量采样动作（用于训练）"""
        mean, log_std = self.forward(states)
        std = torch.exp(log_std)
        
        dist = Normal(mean, std)
        z = dist.rsample()
        action = torch.tanh(z)
        
        log_prob = dist.log_prob(z) - torch.log(1 - action.pow(2) + 1e-6)
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        
        return action, log_prob


class SAC_Critic(nn.Module):
    """
    SAC Critic 网络（双 Q 网络）
    使用两个 Q 网络，取最小值缓解过估计
    """
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super(SAC_Critic, self).__init__()
        
        # Q1 网络
        self.q1 = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
        
        # Q2 网络
        self.q2 = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )
    
    def forward(self, x, a):
        xa = torch.cat([x, a], dim=-1)
        return self.q1(xa), self.q2(xa)
    
    def q1_forward(self, x, a):
        xa = torch.cat([x, a], dim=-1)
        return self.q1(xa)


# ==================== SAC 智能体 ====================
class SACAgent:
    """
    SAC (Soft Actor-Critic) 智能体
    
    核心思想：最大熵强化学习
    ----------------------------------------
    目标函数：
        max E[Σ γ^t (r(s_t, a_t) + α * H(π(·|s_t)))]
    
    其中 H 是策略熵，α是温度参数
    
    Target Q 计算（与 DDPG 对比）:
        DDPG: y = r + γ * Q_target(s', μ_target(s'))
        SAC:  y = r + γ * (Q_target(s', a') - α * log π(a'|s'))
              其中 a' ~ π(·|s')
    
    关键差异:
    - SAC 在 Target Q 中减去熵项 α * log π，鼓励探索
    - SAC 使用双 Q 网络取最小值，缓解过估计
    - SAC 的 Actor Loss 包含熵项，最大化 Q - α*logπ
    
    自动温度调节:
    通过优化α来维持目标熵 H_target
    L(α) = E[-α * (log π(a|s) + H_target)]
    """
    
    def __init__(self, state_dim, action_dim, action_bounds=1.0,
                 actor_lr=3e-4, critic_lr=3e-4, alpha_lr=3e-4,
                 gamma=0.99,
                 tau=0.005,
                 buffer_capacity=100000,
                 batch_size=256,
                 target_entropy=None):
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.action_bounds = action_bounds
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 创建网络
        self.actor = SAC_Actor(state_dim, action_dim).to(self.device)
        self.critic = SAC_Critic(state_dim, action_dim).to(self.device)
        self.critic_target = copy.deepcopy(self.critic)
        
        # 优化器
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=actor_lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=critic_lr)
        
        # 自动温度参数 α（可学习）
        if target_entropy is None:
            # 默认目标熵：-action_dim
            self.target_entropy = -action_dim
        else:
            self.target_entropy = target_entropy
        
        self.log_alpha = torch.tensor(np.log(0.1), requires_grad=True, device=self.device)
        self.alpha_optimizer = optim.Adam([self.log_alpha], lr=alpha_lr)
        
        # 经验回放池
        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)
    
    @property
    def alpha(self):
        """获取当前温度参数"""
        return self.log_alpha.exp().item()
    
    def select_action(self, state, deterministic=False):
        """选择动作"""
        return self.actor.get_action(state, deterministic)
    
    def store_transition(self, state, action, reward, next_state, done):
        self.replay_buffer.push(state, action, reward, next_state, done)
    
    def update(self):
        """
        更新 SAC 网络
        
        Critic Loss:
            L = E[(Q1 - y)^2 + (Q2 - y)^2]
            其中 y = r + γ * (min(Q1', Q2') - α * log π(a'|s'))
        
        Actor Loss:
            L = E[α * log π(a|s) - Q(s, a)]
            最小化此损失等价于最大化 E[Q - α * log π]
        
        Alpha Loss:
            L = E[-α * (log π(a|s) + H_target)]
        """
        if len(self.replay_buffer) < self.batch_size:
            return
        
        # 采样
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.FloatTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        
        # ==================== 更新 Critic ====================
        with torch.no_grad():
            # 采样下一个状态的动作
            next_actions, next_log_probs = self.actor.sample(next_states)
            
            # 获取目标 Q 值（双 Q 取最小）
            next_q1, next_q2 = self.critic_target(next_states, next_actions)
            next_q = torch.min(next_q1, next_q2)
            
            # === SAC 核心：Target Q 包含熵项 ===
            # y = r + γ * (Q_target - α * log π)
            target_q = rewards + self.gamma * (next_q - self.log_alpha.exp() * next_log_probs) * (1 - dones)
        
        # 当前 Q 值
        current_q1, current_q2 = self.critic(states, actions)
        
        # Critic 损失
        critic_loss = nn.MSELoss()(current_q1, target_q) + nn.MSELoss()(current_q2, target_q)
        
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_optimizer.step()
        
        # ==================== 更新 Actor ====================
        # 采样当前状态的动作
        curr_actions, curr_log_probs = self.actor.sample(states)
        
        # 获取 Q 值（使用 Q1）
        q1, _ = self.critic(states, curr_actions)
        
        # === SAC Actor Loss: E[α * log π - Q] ===
        # 与 DDPG 对比：DDPG 是 -E[Q(s, μ(s))]
        actor_loss = (self.log_alpha.exp() * curr_log_probs - q1).mean()
        
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optimizer.step()
        
        # ==================== 更新温度参数 α ====================
        # Alpha Loss: E[-α * (log π + H_target)]
        with torch.no_grad():
            _, log_probs = self.actor.sample(states)
        
        alpha_loss = (-self.log_alpha.exp() * (log_probs + self.target_entropy)).mean()
        
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()
        
        # ==================== 软更新目标网络 ====================
        for target_param, param in zip(self.critic_target.parameters(), self.critic.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        
        return actor_loss.item(), critic_loss.item(), self.alpha
    
    def save(self, path):
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'critic_target': self.critic_target.state_dict(),
            'log_alpha': self.log_alpha.cpu().data
        }, path)
    
    def load(self, path):
        checkpoint = torch.load(path)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.critic_target.load_state_dict(checkpoint['critic_target'])
        self.log_alpha = torch.tensor(checkpoint['log_alpha'], device=self.device, requires_grad=True)


# ==================== 训练函数 ====================
def train_ddpg(env_name='Pendulum-v1', num_episodes=500, target_reward=-150):
    """训练 DDPG 智能体"""
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    action_bounds = env.action_space.high[0]
    
    print(f"=== 训练 DDPG ===")
    print(f"环境：{env_name}, 状态：{state_dim}, 动作：{action_dim}")
    
    agent = DDPGAgent(state_dim, action_dim, action_bounds)
    
    episode_rewards = []
    recent_rewards = deque(maxlen=100)
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        total_reward = 0
        
        for step in range(200):
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            agent.store_transition(state, action, reward, next_state, done)
            agent.update()
            
            state = next_state
            total_reward += reward
            
            if done:
                break
        
        episode_rewards.append(total_reward)
        recent_rewards.append(total_reward)
        
        if (episode + 1) % 20 == 0:
            print(f"回合 {episode + 1}: 奖励={total_reward:.2f}, 平均={np.mean(recent_rewards):.2f}")
        
        if np.mean(recent_rewards) >= target_reward:
            print(f"达到目标奖励!")
            break
    
    env.close()
    agent.save('ddpg_model.pth')
    return agent, episode_rewards


def train_sac(env_name='Pendulum-v1', num_episodes=500, target_reward=-150):
    """训练 SAC 智能体"""
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    
    print(f"=== 训练 SAC ===")
    print(f"环境：{env_name}, 状态：{state_dim}, 动作：{action_dim}")
    
    agent = SACAgent(state_dim, action_dim)
    
    episode_rewards = []
    recent_rewards = deque(maxlen=100)
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        total_reward = 0
        
        for step in range(200):
            action = agent.select_action(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            agent.store_transition(state, action, reward, next_state, done)
            agent.update()
            
            state = next_state
            total_reward += reward
            
            if done:
                break
        
        episode_rewards.append(total_reward)
        recent_rewards.append(total_reward)
        
        if (episode + 1) % 20 == 0:
            print(f"回合 {episode + 1}: 奖励={total_reward:.2f}, 平均={np.mean(recent_rewards):.2f}, α={agent.alpha:.4f}")
        
        if np.mean(recent_rewards) >= target_reward:
            print(f"达到目标奖励!")
            break
    
    env.close()
    agent.save('sac_model.pth')
    return agent, episode_rewards


if __name__ == '__main__':
    # 训练 DDPG
    # train_ddpg()
    
    # 训练 SAC
    train_sac()
