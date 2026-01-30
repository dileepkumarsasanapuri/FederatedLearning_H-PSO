import random
import threading
import time

class DynamicClientManager:
    """
    Simulate dynamic clients auto join/leave based on simple probabilities.
    """

    def __init__(self, total_clients, initial_fraction=0.6, join_prob=0.08, leave_prob=0.06, check_interval=4.0):
        self.total_clients = total_clients
        self.join_prob = join_prob
        self.leave_prob = leave_prob
        self.check_interval = check_interval
        self.active = set()
        n_init = max(1, int(total_clients * initial_fraction))
        self.active = set(range(n_init))
        self.lock = threading.Lock()
        self.running = False

    def step(self):
        with self.lock:
            for c in list(self.active):
                if random.random() < self.leave_prob:
                    self.active.remove(c)
            for c in range(self.total_clients):
                if c not in self.active and random.random() < self.join_prob:
                    self.active.add(c)

    def start_background(self):
        self.running = True
        def loop():
            while self.running:
                self.step()
                time.sleep(self.check_interval)
        t = threading.Thread(target=loop, daemon=True)
        t.start()
        return t

    def stop(self):
        self.running = False

    def get_active_clients(self):
        with self.lock:
            return sorted(list(self.active))
