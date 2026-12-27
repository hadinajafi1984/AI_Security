import numpy as np  # Import NumPy as np for working with arrays and numerical calculations.

np.random.seed(42)  # Fix the random seed so the random weights are the same on every run.

# There are three tokens, each represented by four numbers (features).
X = np.array([
    [1.0, 0.0, 1.0, 0.0],  # Features of the first token.
    [0.0, 2.0, 0.0, 2.0],  # Features of the second token.
    [1.0, 1.0, 1.0, 1.0]   # Features of the third token.
])  # Convert the list above to a NumPy array; X has shape (3, 4).

# Weight matrices used to transform the input into Query, Key, and Value.
W_q = np.random.randn(4, 4)  # Create a 4-by-4 Query weight matrix with random numbers.
W_k = np.random.randn(4, 4)  # Create a Key weight matrix with the same shape.
W_v = np.random.randn(4, 4)  # Create a Value weight matrix with the same shape.

# Calculate Query, Key, and Value from the input using matrix multiplication.
Q = X @ W_q  # Multiply each input row by the Query weights; @ means matrix multiplication.
K = X @ W_k  # Multiply each input row by the Key weights.
V = X @ W_v  # Multiply each input row by the Value weights.

# Calculate attention scores to measure how related each Query is to the Keys.
d_k = K.shape[1]  # Get the number of features in each Key; [1] selects the array's second dimension.

scores = Q @ K.T / np.sqrt(d_k)  # Multiply Q by the transpose of K and divide by the square root of the feature count.

# Softmax converts each row of scores into weights that add up to 1.
def softmax(x):
    exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))  # Subtract each row's maximum for numerical stability, then take the exponential.
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)  # Divide each value by its row's sum and return the normalized weights.

attention_weights = softmax(scores)  # Apply Softmax to the scores to get the attention weights.

# Calculate the attention output by combining Values according to the attention weights.
output = attention_weights @ V  # Each output row is a weighted average of the Values for one token.

print("Query:")  # Print the Query section heading.
print(Q)  # Print the Query matrix values.

print("\nKey:")  # Print a blank line followed by the Key section heading.
print(K)  # Print the Key matrix values.

print("\nValue:")  # Print a blank line followed by the Value section heading.
print(V)  # Print the Value matrix values.

print("\nAttention Weights:")  # Print a blank line followed by the attention weights heading.
print(attention_weights)  # Print each token's attention weights for the other tokens.

print("\nAttention Output:")  # Print a blank line followed by the final attention output heading.
print(output)  # Print the calculated output for each token.
