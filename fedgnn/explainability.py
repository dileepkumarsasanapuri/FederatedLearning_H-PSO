# fedgnn/explainability.py
import numpy as np
import matplotlib.pyplot as plt
import os
import tensorflow as tf

def gradient_saliency_graph(model, graph_x, graph_a, target_class=None):
    """
    Compute gradient saliency over node features for a graph.
    model: Keras model built with Spektral that accepts [X, A] (single graph)
    graph_x: (n_nodes, n_features)
    graph_a: (n_nodes, n_nodes) - can be sparse or dense
    Returns: per-node importance (norm of gradients across features)
    """
    # FIXED: Don't add batch dimension - model expects single graph
    x = tf.convert_to_tensor(graph_x, dtype=tf.float32)
    
    # Handle sparse adjacency matrix
    if hasattr(graph_a, 'toarray'):
        # It's sparse - convert to dense for TF
        a = tf.convert_to_tensor(graph_a.toarray(), dtype=tf.float32)
    else:
        a = tf.convert_to_tensor(graph_a, dtype=tf.float32)

    with tf.GradientTape() as tape:
        tape.watch(x)
        # FIXED: Pass without extra batch dimension
        preds = model([x, a], training=False)
        if target_class is None:
            # Get the most common predicted class
            target_class = tf.argmax(tf.reduce_mean(preds, axis=0))
        # Use mean prediction for the target class across all nodes
        loss = tf.reduce_mean(preds[:, target_class])
    
    grads = tape.gradient(loss, x)
    if grads is None:
        # Gradient computation failed, return zeros
        return np.zeros(graph_x.shape[0])
    
    grads = grads.numpy()  # (n_nodes, n_features)
    node_importance = np.linalg.norm(grads, axis=1)
    return node_importance

def gradient_feature_importance(model, graph_x, graph_a, target_class=None):
    """
    Compute gradient-based feature importance for a single graph.

    Returns:
        feature_importance: 1D array of length n_features
    """
    x = tf.convert_to_tensor(graph_x, dtype=tf.float32)

    # Handle sparse adjacency matrix
    if hasattr(graph_a, "toarray"):
        a = tf.convert_to_tensor(graph_a.toarray(), dtype=tf.float32)
    else:
        a = tf.convert_to_tensor(graph_a, dtype=tf.float32)

    with tf.GradientTape() as tape:
        tape.watch(x)
        preds = model([x, a], training=False)
        if target_class is None:
            target_class = tf.argmax(tf.reduce_mean(preds, axis=0))
        loss = tf.reduce_mean(preds[:, target_class])

    grads = tape.gradient(loss, x)
    if grads is None:
        return np.zeros(graph_x.shape[1], dtype=float)

    grads = grads.numpy()  # (n_nodes, n_features)
    # Aggregate across nodes: mean absolute gradient per feature
    feature_importance = np.mean(np.abs(grads), axis=0)
    return feature_importance

def plot_node_importance(node_imp, out_path=None, title="Node importance"):
    plt.figure(figsize=(8,3))
    plt.bar(range(len(node_imp)), node_imp)
    plt.xlabel("Node index")
    plt.ylabel("Importance (L2 grad)")
    plt.title(title)
    plt.tight_layout()
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        plt.savefig(out_path)
    else:
        plt.show()
    plt.close()

def plot_attention_matrix(att_matrix, out_path=None, title="Attention"):
    plt.figure(figsize=(5,5))
    plt.imshow(att_matrix, cmap='viridis')
    plt.colorbar()
    plt.title(title)
    plt.tight_layout()
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        plt.savefig(out_path)
    else:
        plt.show()
    plt.close()