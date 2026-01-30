"""
Simple REINFORCE policy that learns to sample clients.
State: vector of per-client recent AUCs + round number
Action: probability distribution over clients (select top-k by prob)
Reward: global validation AUC improvement (server computes)
This is a minimal example to show integration; for production use PPO or Stable Baselines.
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers

class PolicyNet:
    def __init__(self, num_clients, hidden=64, lr=1e-3):
        self.num_clients = num_clients
        inp = layers.Input(shape=(num_clients+1,))  # per-client aucs + round
        x = layers.Dense(hidden, activation='relu')(inp)
        x = layers.Dense(hidden//2, activation='relu')(x)
        out = layers.Dense(num_clients, activation='softmax')(x)
        self.model = Model(inputs=inp, outputs=out)
        self.opt = optimizers.Adam(lr)

    def get_action(self, state_vector, sample_k=0):
        """
        state_vector: numpy array shape (num_clients+1,)
        returns: selected indices (list) and probs
        """
        probs = self.model(np.array([state_vector])).numpy()[0]
        if sample_k <= 0:
            # choose top-1 by default
            idx = [int(np.argmax(probs))]
        else:
            idx = list(np.argsort(probs)[-sample_k:][::-1])
        return idx, probs

    def train_on_episode(self, episode_states, episode_actions, episode_rewards, gamma=0.99):
        """
        Simple REINFORCE: states list, actions list (ints), rewards list (scalars)
        """
        # compute discounted returns
        returns = []
        G = 0.0
        for r in reversed(episode_rewards):
            G = r + gamma * G
            returns.insert(0, G)
        returns = np.array(returns)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        # gradient ascent
        for s, a, Gt in zip(episode_states, episode_actions, returns):
            with tf.GradientTape() as tape:
                probs = self.model(np.array([s]), training=True)
                action_prob = probs[0, a]
                loss = -tf.math.log(action_prob + 1e-8) * Gt
            grads = tape.gradient(loss, self.model.trainable_variables)
            self.opt.apply_gradients(zip(grads, self.model.trainable_variables))
