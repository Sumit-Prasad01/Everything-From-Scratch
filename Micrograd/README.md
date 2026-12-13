# Micrograd - A Tiny Autograd Engine & Neural Network Library

> **From Scratch Implementation** - A minimal, educational implementation of automatic differentiation (autograd) and neural networks inspired by [Andrej Karpathy's micrograd](https://github.com/karpathy/micrograd).

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)

---

## 📖 Overview

This repository implements a **complete automatic differentiation engine** and **neural network library** from scratch using only Python standard library (plus NumPy for demos). It demonstrates the core concepts behind modern deep learning frameworks like PyTorch and TensorFlow.

### Key Features

| Feature | Description |
|---------|-------------|
| **Autograd Engine** | Reverse-mode automatic differentiation with dynamic computational graphs |
| **Value Class** | Scalar values with gradient tracking and backpropagation |
| **Neural Network Modules** | `Neuron`, `Layer`, `MLP` classes with PyTorch-like API |
| **Activation Functions** | ReLU, Linear (extensible) |
| **Graph Visualization** | Computation graph tracing and visualization |
| **Educational Focus** | Clean, readable code with extensive comments |

---

## 🏗️ Architecture

### High-Level Architecture

```mermaid
graph TB
    subgraph "Core Engine"
        Value[Value Class<br/>Scalar + Gradient]
        Backward[Backward Pass<br/>Topological Sort + Chain Rule]
    end
    
    subgraph "Neural Network Layers"
        Neuron[Neuron<br/>Weights + Bias + Activation]
        Layer[Layer<br/>Multiple Neurons]
        MLP[MLP<br/>Multi-Layer Perceptron]
    end
    
    subgraph "Utilities"
        GraphViz[Graph Visualization<br/>NetworkX + Graphviz]
        Demo[Demo Notebooks<br/>Training Examples]
    end
    
    Value --> Backward
    Neuron --> Value
    Layer --> Neuron
    MLP --> Layer
    MLP --> Demo
    Value --> GraphViz
```

### Computational Graph Flow

```mermaid
graph LR
    subgraph "Forward Pass"
        Input[Input Values] --> Op1[Operation +]
        Input --> Op2[Operation *]
        Op1 --> Op3[Operation ReLU]
        Op2 --> Op3
        Op3 --> Output[Output Value]
    end
    
    subgraph "Backward Pass"
        Output --> Grad[grad = 1.0]
        Grad --> Op3_B[∂ReLU/∂x]
        Op3_B --> Op1_B[∂+/∂x]
        Op3_B --> Op2_B[∂*/∂x]
        Op1_B --> Input_Grad[Input Gradients]
        Op2_B --> Input_Grad
    end
```

---

## 📦 Module Structure

```
Micrograd/
├── src/
│   ├── __init__.py
│   ├── engine.py      # Core autograd engine (Value class)
│   └── nn.py          # Neural network modules (Neuron, Layer, MLP)
├── test/
│   ├── test_engine.py # Unit tests for autograd engine
│   └── test_nn.py     # Unit tests for neural network modules
├── visuals/
│   ├── computation_graph.png    # Computation graph visualization
│   ├── dataset.png              # Training dataset visualization
│   └── decision_boundary.png    # Decision boundary after training
├── demo.ipynb           # Complete training demo
├── trace_graph.ipynb    # Computation graph tracing demo
├── requirements.txt     # Dependencies
└── README.md           # This file
```

---

## 🔧 Core Engine (`src/engine.py`)

### `Value` Class

The fundamental building block - a scalar value with automatic gradient computation.

#### Class Interface

| Method | Signature | Description |
|--------|-----------|-------------|
| `__init__` | `Value(data, _children=(), _op='')` | Initialize with data value |
| `__add__` | `self + other` | Addition operation |
| `__mul__` | `self * other` | Multiplication operation |
| `__pow__` | `self ** other` | Power operation (supports Value, int, float) |
| `relu` | `self.relu()` | ReLU activation |
| `backward` | `self.backward()` | Compute gradients via backprop |
| `__neg__` | `-self` | Negation |
| `__sub__` | `self - other` | Subtraction |
| `__truediv__` | `self / other` | Division |
| `__repr__` | `repr(self)` | String representation |

#### Supported Operations

| Operation | Forward | Backward (Gradient) |
|-----------|---------|---------------------|
| Addition | `z = x + y` | `∂z/∂x = 1`, `∂z/∂y = 1` |
| Multiplication | `z = x * y` | `∂z/∂x = y`, `∂z/∂y = x` |
| Power (scalar) | `z = x ** n` | `∂z/∂x = n * x^(n-1)` |
| Power (Value) | `z = x ** y` | `∂z/∂x = y * x^(y-1)`, `∂z/∂y = z * ln(x)` |
| ReLU | `z = max(0, x)` | `∂z/∂x = 1 if x > 0 else 0` |
| Negation | `z = -x` | `∂z/∂x = -1` |

#### Internal Attributes

```python
class Value:
    data: float        # The scalar value
    grad: float        # Gradient (dL/ddata)
    _backward: callable # Local gradient function
    _prev: set         # Parent nodes in computation graph
    _op: str           # Operation that created this node
```

---

## 🧠 Neural Network Modules (`src/nn.py`)

### Class Hierarchy

```mermaid
classDiagram
    class Module {
        +zero_grad()
        +parameters() List[Value]
    }
    
    class Neuron {
        -w: List[Value]
        -b: Value
        -nonlin: bool
        +__call__(x) Value
        +parameters() List[Value]
    }
    
    class Layer {
        -neurons: List[Neuron]
        +__call__(x) List[Value]
        +parameters() List[Value]
    }
    
    class MLP {
        -layers: List[Layer]
        +__call__(x) Value/List[Value]
        +parameters() List[Value]
    }
    
    Module <|-- Neuron
    Module <|-- Layer
    Module <|-- MLP
    Layer --> Neuron
    MLP --> Layer
```

### `Module` (Base Class)

| Method | Description |
|--------|-------------|
| `zero_grad()` | Reset gradients of all parameters to 0 |
| `parameters()` | Return list of all trainable parameters (to be overridden) |

### `Neuron`

A single neuron with weights, bias, and optional non-linearity.

```python
neuron = Neuron(nin=3, nonlin=True)  # 3 inputs, ReLU activation
output = neuron([x1, x2, x3])        # Forward pass
params = neuron.parameters()         # Get [w1, w2, w3, b]
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `nin` | int | Number of input features |
| `nonlin` | bool | Apply ReLU activation (default: True) |

### `Layer`

A collection of neurons operating in parallel.

```python
layer = Layer(nin=3, nout=4, nonlin=True)  # 3 inputs, 4 neurons
output = layer([x1, x2, x3])               # Returns list of 4 Values
params = layer.parameters()                # All weights & biases
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `nin` | int | Input dimension |
| `nout` | int | Number of neurons (output dimension) |
| `**kwargs` | dict | Passed to Neuron (e.g., `nonlin=False`) |

### `MLP` (Multi-Layer Perceptron)

Stack of layers with configurable architecture.

```python
mlp = MLP(nin=3, nouts=[4, 4, 1])  # 3→4→4→1
output = mlp([x1, x2, x3])         # Forward through all layers
params = mlp.parameters()          # All parameters (flattened)
```

| Parameter | Type | Description |
|-----------|------|-------------|
| `nin` | int | Input dimension |
| `nouts` | List[int] | List of output dimensions for each layer |

**Note**: Last layer uses linear activation (no ReLU), hidden layers use ReLU.

---

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone <repo-url>
cd Micrograd

# Install dependencies
pip install -r requirements.txt
```

### Basic Usage

```python
from src.engine import Value
from src.nn import Neuron, Layer, MLP

# --- Autograd Engine ---
# Create values and build computation graph
x = Value(2.0)
y = Value(3.0)
z = x * y + x ** 2  # z = 2*3 + 4 = 10

# Backpropagate
z.backward()
print(f"x.grad = {x.grad}")  # ∂z/∂x = y + 2x = 3 + 4 = 7
print(f"y.grad = {y.grad}")  # ∂z/∂y = x = 2

# --- Neural Network ---
# Create a simple MLP: 3 inputs → 4 hidden → 4 hidden → 1 output
model = MLP(3, [4, 4, 1])

# Forward pass
x = [Value(1.0), Value(-2.0), Value(3.0)]
output = model(x)
print(f"Output: {output.data}")

# Training loop (simplified)
for epoch in range(100):
    # Forward
    y_pred = model(x)
    loss = (y_pred - Value(1.0)) ** 2  # MSE loss
    
    # Backward
    model.zero_grad()
    loss.backward()
    
    # Update (SGD)
    for p in model.parameters():
        p.data -= 0.01 * p.grad
```

---

## 📊 Visualizations

The repository includes pre-generated visualizations in the `visuals/` directory:

| Image | Description |
|-------|-------------|
| ![Computation Graph](visuals/computation_graph.png) | **Computation Graph** - Dynamic graph showing forward/backward pass |
| ![Dataset](visuals/dataset.png) | **Dataset** - Synthetic 2D classification dataset |
| ![Decision Boundary](visuals/decision_boundary.png) | **Decision Boundary** - Learned boundary after training |

### Generating Your Own Visualizations

Run the notebooks to generate custom visualizations:

```bash
# Computation graph tracing
jupyter notebook trace_graph.ipynb

# Full training demo with visualizations
jupyter notebook demo.ipynb
```

---

## 🧪 Testing

```bash
# Run all tests
python -m pytest test/ -v

# Run specific test file
python -m pytest test/test_engine.py -v
python -m pytest test/test_nn.py -v
```

### Test Coverage

| Test File | Coverage |
|-----------|----------|
| `test_engine.py` | Value operations, gradients, backprop, edge cases |
| `test_nn.py` | Neuron, Layer, MLP forward/backward, parameter collection |

---

## 📚 Educational Resources

### Understanding the Code

1. **Start with `engine.py`** - The `Value` class is the heart of autograd
2. **Trace through `backward()`** - Understand topological sort + chain rule
3. **Explore `nn.py`** - See how modules compose Values into networks
4. **Run `demo.ipynb`** - Complete training example with visualization

### Key Concepts Demonstrated

| Concept | File | Line Reference |
|---------|------|----------------|
| Computational Graph Construction | `engine.py` | `__add__`, `__mul__`, `__pow__` |
| Topological Sort | `engine.py` | `backward()` lines 80-91 |
| Chain Rule Application | `engine.py` | `backward()` lines 94-97 |
| Module Parameter Management | `nn.py` | `parameters()` methods |
| Layer Composition | `nn.py` | `Layer.__call__`, `MLP.__call__` |

---

## 🔬 Advanced Usage

### Custom Operations

Extend `Value` with new operations:

```python
def tanh(self):
    x = self.data
    t = (math.exp(2*x) - 1) / (math.exp(2*x) + 1)
    out = Value(t, (self,), 'tanh')
    
    def _backward():
        self.grad += (1 - t**2) * out.grad
    out._backward = _backward
    return out

Value.tanh = tanh
```

### Visualizing Computation Graphs

```python
from trace_graph import trace, draw_dot

# Build a computation
x = Value(2.0)
y = Value(3.0)
z = x * y + x ** 2

# Trace and visualize
nodes, edges = trace(z)
dot = draw_dot(nodes, edges)
dot.render('my_graph', format='png')
```

---

## 📈 Performance Notes

| Aspect | Implementation | Note |
|--------|----------------|------|
| **Graph Construction** | Dynamic (define-by-run) | Like PyTorch |
| **Backpropagation** | Reverse-mode autograd | Efficient for scalar outputs |
| **Memory** | Stores full graph | Not optimized for large models |
| **Speed** | Pure Python | Educational, not production |

---
