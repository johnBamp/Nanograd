#include <iostream>
#include <nanograd>

int main() {
    nano::Graph graph;
    graph.reserve(10);

    auto x = graph.var(0.75);
    auto y = graph.var(0.25);
    auto z = graph.var(0.5);

    z = (x * x) + y;

    z = nano::gelu(z);

    std::cout << "z: " << z << "\n";

    graph.backwards(z);

    std::cout << "dz/dx: " << x.grad() << "\n";
    std::cout << "dz/dy: " << y.grad() << "\n";

    graph.zero_grad();

    return 0;
}
