"""
DQN (Deep Q-Network) 算法实现
使用 PyTorch 实现标准的 DQN，包含经验回放池和目标网络
环境：CartPole-v1
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
import random
import gymnasium as gym


# ==================== Q 网络定义 ====================
class QNetwork(nn.Module):
    """
    带有单层隐藏层的 Q 网络
    输入：状态 (state)
    输出：每个动作的 Q 值
    """
    def __init__(self, state_dim, action_dim, hidden_dim=64):
        super(QNetwork, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),  # 输入层到隐藏层
            nn.ReLU(),                          # ReLU 激活函数
            nn.Linear(hidden_dim, hidden_dim),  # 隐藏层
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim)   # 输出层：每个动作的 Q 值
        )
    
    def forward(self, x):
        return self.network(x)


# ==================== 经验回放池 ====================
class ReplayBuffer:
    """
    经验回放池 (Experience Replay Buffer)
    存储转移样本 (s, a, r, s', done)，用于打破数据相关性
    """
    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)  # 使用双端队列，自动移除旧数据
    
    def push(self, state, action, reward, next_state, done):
        """存储一个转移样本"""
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size):
        """随机采样一个 batch 的样本"""
        batch = random.sample(self.buffer, batch_size)
        # 将 batch 中的每个元素分开
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards),
            np.array(next_states),
            np.array(dones)
        )
    
    def __len__(self):
        return len(self.buffer)


# ==================== DQN 智能体 ====================
class DQNAgent:
    """
    DQN 智能体
    包含：Q 网络、目标网络、经验回放池、ε-greedy 探索策略
    """
    def __init__(self, state_dim, action_dim, 
                 learning_rate=0.001, 
                 gamma=0.99,           # 折扣因子
                 epsilon=1.0,          # 初始探索率
                 epsilon_min=0.01,     # 最小探索率
                 epsilon_decay=0.995,  # 探索率衰减
                 buffer_capacity=10000,
                 batch_size=64,
                 target_update_freq=10,  # 目标网络更新频率（硬更新）
                 soft_update_tau=0.005): # 软更新系数（如果使用软更新）
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        self.soft_update_tau = soft_update_tau
        self.steps = 0  # 记录步数，用于控制更新频率
        
        # 设备选择
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 创建 Q 网络和目标网络
        self.q_network = QNetwork(state_dim, action_dim).to(self.device)
        self.target_network = QNetwork(state_dim, action_dim).to(self.device)
        # 初始化时复制参数
        self.target_network.load_state_dict(self.q_network.state_dict())
        
        # 优化器
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=learning_rate)
        
        # 经验回放池
        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)
    
    def select_action(self, state):
        """
        ε-greedy 探索策略
        以概率ε随机选择动作（探索），否则选择最优动作（利用）
        """
        if random.random() < self.epsilon:
            # 探索：随机选择动作
            return random.randint(0, self.action_dim - 1)
        else:
            # 利用：选择 Q 值最大的动作
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            with torch.no_grad():
                q_values = self.q_network(state_tensor)
            return q_values.argmax().item()
    
    def store_transition(self, state, action, reward, next_state, done):
        """存储转移样本到经验回放池"""
        self.replay_buffer.push(state, action, reward, next_state, done)
    
    def update(self):
        """
        更新 Q 网络
        核心步骤：
        1. 从经验回放池采样
        2. 计算 TD 误差
        3. 反向传播更新网络
        4. 更新目标网络（硬更新或软更新）
        """
        # 如果经验回放池中的样本不足，不更新
        if len(self.replay_buffer) < self.batch_size:
            return
        
        # 1. 采样一个 batch
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
        
        # 转换为 tensor
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)
        
        # 2. 计算当前 Q 值 (Q(s, a))
        # 获取所有动作的 Q 值，然后选择实际采取的动作对应的 Q 值
        q_values_all = self.q_network(states)
        q_values = q_values_all.gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # 3. 计算目标 Q 值 (y = r + γ * max_a' Q_target(s', a'))
        # 使用目标网络计算下一个状态的最大 Q 值
        with torch.no_grad():
            next_q_values_all = self.target_network(next_states)
            next_q_values_max = next_q_values_all.max(1)[0]  # 取最大 Q 值
            # 目标 Q 值 = 奖励 + 折扣因子 * 下一状态最大 Q 值 * (1 - done)
            # 如果 episode 结束 (done=True)，则目标 Q 值只包含当前奖励
            target_q_values = rewards + self.gamma * next_q_values_max * (1 - dones)
        
        # 4. 计算 TD 误差 (Temporal Difference Error)
        # TD 误差 = 目标 Q 值 - 当前 Q 值
        # 使用 MSE 损失函数
        loss = nn.MSELoss()(q_values, target_q_values)
        
        # 5. 反向传播和优化
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        
        # 6. 更新目标网络
        self.steps += 1
        
        # 硬更新：每隔 target_update_freq 步完全复制参数
        if self.steps % self.target_update_freq == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        
        # 软更新（可选）：每次更新一点点
        # for target_param, q_param in zip(
        #     self.target_network.parameters(), 
        #     self.q_network.parameters()
        # ):
        #     target_param.data.copy_(
        #         self.soft_update_tau * q_param.data + 
        #         (1 - self.soft_update_tau) * target_param.data
        #     )
        
        return loss.item()
    
    def decay_epsilon(self):
        """衰减探索率ε"""
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
    
    def save(self, path):
        """保存模型"""
        torch.save({
            'q_network': self.q_network.state_dict(),
            'target_network': self.target_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon
        }, path)
    
    def load(self, path):
        """加载模型"""
        checkpoint = torch.load(path)
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.target_network.load_state_dict(checkpoint['target_network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint['epsilon']


# ==================== 训练函数 ====================
def train_dqn(env_name='CartPole-v1', 
              num_episodes=500, 
              max_steps=500,
              target_reward=450):
    """
    训练 DQN 智能体
    
    参数:
        env_name: 环境名称
        num_episodes: 训练回合数
        max_steps: 每回合最大步数
        target_reward: 目标平均奖励（达到后停止训练）
    """
    # 创建环境
    env = gym.make(env_name)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    print(f"环境：{env_name}")
    print(f"状态维度：{state_dim}, 动作数量：{action_dim}")
    
    # 创建智能体
    agent = DQNAgent(state_dim, action_dim)
    
    # 记录训练过程
    episode_rewards = []
    recent_rewards = deque(maxlen=100)  # 最近 100 回合的奖励
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        total_reward = 0
        
        for step in range(max_steps):
            # 选择动作
            action = agent.select_action(state)
            
            # 执行动作
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # 存储转移样本
            agent.store_transition(state, action, reward, next_state, done)
            
            # 更新 Q 网络
            loss = agent.update()
            
            # 更新状态和累计奖励
            state = next_state
            total_reward += reward
            
            if done:
                break
        
        # 衰减探索率
        agent.decay_epsilon()
        
        # 记录奖励
        episode_rewards.append(total_reward)
        recent_rewards.append(total_reward)
        avg_reward = np.mean(recent_rewards)
        
        # 打印进度
        if (episode + 1) % 10 == 0:
            print(f"回合 {episode + 1}/{num_episodes}, "
                  f"奖励：{total_reward:.0f}, "
                  f"平均奖励 (最近 100): {avg_reward:.1f}, "
                  f"ε: {agent.epsilon:.3f}")
        
        # 检查是否达到目标
        if avg_reward >= target_reward:
            print(f"\n在回合 {episode + 1} 达到目标奖励 {target_reward}!")
            break
    
    env.close()
    
    # 保存模型
    agent.save('dqn_cartpole.pth')
    print("模型已保存到 dqn_cartpole.pth")
    
    return agent, episode_rewards


# ==================== 测试函数 ====================
def test_dqn(env_name='CartPole-v1', num_episodes=10, render=False):
    """
    测试训练好的 DQN 智能体
    """
    env = gym.make(env_name, render_mode='human' if render else None)
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    # 创建智能体并加载模型
    agent = DQNAgent(state_dim, action_dim)
    agent.load('dqn_cartpole.pth')
    agent.epsilon = 0  # 测试时不探索
    
    for episode in range(num_episodes):
        state, _ = env.reset()
        total_reward = 0
        
        while True:
            action = agent.select_action(state)
            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            
            if terminated or truncated:
                break
        
        print(f"测试回合 {episode + 1}: 奖励 = {total_reward}")
    
    env.close()


if __name__ == '__main__':
    # 训练 DQN
    agent, rewards = train_dqn(num_episodes=500, target_reward=450)
    
    # 测试（需要渲染时设置 render=True）
    # test_dqn(render=False)
