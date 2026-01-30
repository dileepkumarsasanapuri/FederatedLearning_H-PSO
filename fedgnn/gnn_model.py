# fedgnn/gnn_model.py
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model, optimizers, losses, metrics
import os
from spektral.layers import GATConv
from tensorflow.keras import Model, Input
# Spektral imports
from spektral.data import Graph, Dataset
from spektral.layers import GATConv, GlobalAvgPool
from scipy.sparse import issparse, csr_matrix

class ClientGraphDataset(Dataset):
    def __init__(self, X_nodes, A, y_graph, **kwargs):
        self._X = X_nodes.astype(np.float32)
        if issparse(A):
            self._A = A.tocsr()
        else:
            self._A = csr_matrix(A)  # Convert dense to sparse if needed
        self._y = np.array(y_graph).astype(np.int32).reshape(-1)
        print("Final self._y shape in ClientGraphDataset:", self._y.shape)

        super().__init__(**kwargs)

    def read(self):
        # returns a list of Graph objects (here single)
        g = Graph(x=self._X, a=self._A, y=self._y)
        print("Graph x shape:", g.x.shape, "a shape:", g.a.shape, "y shape:", g.y.shape,"g.y",g.y)
        return [g]

def build_gat_model(n_node_features, n_classes, hidden_channels=8, n_heads=8, dropout=0.6):
    X_in = Input(shape=(n_node_features,))
    A_in = Input(shape=(None,), sparse=True)
    print("updated : A_in = Input(shape=(None,), sparse=True)")
    print("X_in:", X_in.shape)
    print("A_in:", A_in.shape)
    x = GATConv(channels=hidden_channels, attn_heads=n_heads, concat_heads=True, dropout_rate=dropout, activation="elu")([X_in, A_in])
    x = GATConv(channels=n_classes, attn_heads=1, concat_heads=False, dropout_rate=dropout, activation="softmax")([x, A_in])
    return Model(inputs=[X_in, A_in], outputs=x)

def save_model_weights_npz(model, path):
    """
    Save model weights as numpy archive for easy server reloading (parameters -> ndarrays).
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    weights = model.get_weights()
    np.savez(path, *weights)
