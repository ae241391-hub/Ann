import numpy as np

# ----- Activation Function -----
def tanh(x):
    return np.tanh(x)

# ----- Inputs -----
x = np.array([0.05, 0.10])   # نفس المثال

# ----- Random Weights (-0.5 , 0.5) -----
np.random.seed(42)  # عشان النتيجة تفضل ثابتة كل مرة

W1 = np.random.uniform(-0.5, 0.5, (2, 2))  # input -> hidden
W2 = np.random.uniform(-0.5, 0.5, (2, 2))  # hidden -> output

# ----- Biases -----
b1 = 0.5
b2 = 0.7

# ----- Forward Pass -----

# Hidden layer
hidden_input = np.dot(x, W1) + b1
hidden_output = tanh(hidden_input)

# Output layer
final_input = np.dot(hidden_output, W2) + b2
final_output = tanh(final_input)

# ----- Print Results -----
print("Weights Input->Hidden:\n", W1)
print("\nWeights Hidden->Output:\n", W2)
print("\nHidden Layer Output:", hidden_output)
print("\nFinal Output:", final_output)
