import math

from src.engine import Value
from src.nn import Layer, MLP, Neuron


def test_pow_value():
    a = Value(2.0)
    b = Value(3.0)
    c = a**b
    c.backward()

    assert c.data == 8.0
    assert abs(a.grad - 3 * 2**2) < 1e-9
    assert abs(b.grad - 8.0 * math.log(2.0)) < 1e-9


def test_rpow():
    x = Value(3.0)
    y = 2**x
    y.backward()

    assert y.data == 8.0
    assert abs(x.grad - 8.0 * math.log(2.0)) < 1e-9


def test_pow_negative_base_with_value_exponent():
    try:
        Value(-2.0) ** Value(2.0)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError")


def test_mlp_forward_backward():
    mlp = MLP(3, [4, 4, 1])
    out = mlp([1.0, 2.0, 3.0])

    # a 1-neuron last layer must return a Value, not a list
    assert isinstance(out, Value)

    out.backward()
    assert all(p.grad is not None for p in mlp.parameters())
    assert any(p.grad != 0 for p in mlp.parameters())


def test_layer_single_neuron():
    assert isinstance(Layer(2, 1)([1.0, 2.0]), Value)


def test_neuron_linear():
    neuron = Neuron(2, nonlin=False)
    out = neuron([1.0, 2.0])
    out.backward()

    assert any(p.grad != 0 for p in neuron.parameters())
