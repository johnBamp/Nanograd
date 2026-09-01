# Nanograd 
> **A small C++ scalar autograd.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)
[![C++ Standard](https://img.shields.io/badge/C%2B%2B-17%2B-blue.svg?style=flat-square)](https://en.cppreference.com/w/cpp/compiler_support)

**Nanograd** is inspired by Andrej Karpathy's *Micrograd*, as a lightweight, zero-dependency library capable of scalar automatic differentiation, but I wanted to write it from scratch in C++ to get a stronger understanding of the actual computer computation of differentiation worked backwards. 

I also changed up the architecture to use a tape architecture rather than using lambdas to avoid virtual overhead with std::function (which is negligible with tensors, but noticeable with scalars)

*Note this is also a learning project (as of writing this I'm a college freshman) rather than production code.*

### Example
```cpp
#include <iostream>
#include <nanograd>

int main() {
    nano::Graph graph;

    auto x = graph.var(0.75f);
    auto y = graph.var(0.25f);

    auto z = (x * x) + y;
    z = nano::gelu(z);

    std::cout << "z output: " << z << "\n";

    graph.backwards(z);

    std::cout << "dz/dx: " << x.grad() << "\n";
    std::cout << "dz/dy: " << y.grad() << "\n"; 

    return 0;

    graph.zero_grad();
}
```