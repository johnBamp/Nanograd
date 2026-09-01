#pragma once
#include <iostream>
#include <vector>
#include <functional>
#include <cmath>
#include <unordered_set>
#include <cmath>

namespace nano {

enum class OpType : uint8_t {
    NONE,
    ADD,
    SUB, 
    MUL,
    DIV, 
    TANH, 
    GELU
};

struct Node {
    float value_ = 0.0f;
    float grad_ = 0.0f;

    OpType op_ = OpType::NONE;

    uint32_t p1_ = 0;
    uint32_t p2_ = 0;
};

class Graph;

struct Var {
    Graph* graph_;
    uint32_t id_;

    float val() const;
    float val();

    float grad() const;

    Var& operator=(float other);

    Var& operator-=(float rhs);
};

class Graph {
public:
    std::vector<Node> nodes_;

    bool grad_guard = false;

    Var var(float value) {
        uint32_t id = static_cast<uint32_t>(nodes_.size());
        nodes_.push_back(Node{value, 0.0f, OpType::NONE, 0, 0});
        return Var{this, id};
    }

    Var push_op(float val, OpType op, uint32_t p1 = 0, uint32_t p2 = 0) {
        uint32_t id = static_cast<uint32_t>(nodes_.size());
        nodes_.push_back(Node{val, 0.0f, op, p1, p2});
        return Var{this, id};
    }

    void zero_grad() {
        for(int i = 0; i < nodes_.size(); ++i) {
            nodes_[i].grad_ = 0;
        }
    }

    void reserve(std::size_t total) {
        nodes_.reserve(total);
    }

    void clear() {
        nodes_.clear();
    }

    void backwards(Var var) {
        uint32_t loss_id = var.id_;

        nodes_[loss_id].grad_ = 1.0f;

        for(int i = static_cast<int>(loss_id); i >= 0; --i) {
            const auto& n = nodes_[i];

            if (n.grad_ == 0.0f || n.op_ == OpType::NONE) continue;

            float g = n.grad_;

            switch (n.op_) {
                case OpType::ADD:
                    nodes_[n.p1_].grad_ += g;
                    nodes_[n.p2_].grad_ += g;
                    break;

                case OpType::SUB:
                    nodes_[n.p1_].grad_ += g;
                    nodes_[n.p2_].grad_ -= g;
                    break;

                case OpType::MUL:
                    nodes_[n.p1_].grad_ += nodes_[n.p2_].value_ * g;
                    nodes_[n.p2_].grad_ += nodes_[n.p1_].value_ * g;
                    break;

                case OpType::DIV: {
                    float inv_r = 1.0f / nodes_[n.p2_].value_;
                    nodes_[n.p1_].grad_ += inv_r * g;
                    nodes_[n.p2_].grad_ -= (nodes_[n.p1_].value_ * inv_r * inv_r) * g;
                    break;
                }

                case OpType::TANH: {
                    nodes_[n.p1_].grad_ += (1.0f - n.value_ * n.value_) * g;
                    break;
                }

                case OpType::GELU: {
                    float x = nodes_[n.p1_].value_;
                    constexpr float SQRT_2_OVER_PI = 0.7978845608f;
                    float gx = SQRT_2_OVER_PI * (x + 0.044715f * (x * x * x));
                    float tanh_gx = std::tanh(gx);
                    float fx = SQRT_2_OVER_PI * (1.0f + 0.134145f * (x * x));
                    
                    float dgelu = 0.5f * (1.0f + tanh_gx) + 
                                  (0.5f * x) * (1.0f - tanh_gx * tanh_gx) * fx;
                    
                    nodes_[n.p1_].grad_ += dgelu * g;
                    break;
                }

                default: break;
            }
        }
    }
};

float Var::val() const { return graph_->nodes_[id_].value_; }

float Var::val() { return graph_->nodes_[id_].value_; }

float Var::grad() const { return graph_->nodes_[id_].grad_; }


Var& Var::operator=(float other) {
    graph_->nodes_[id_].value_ = other;
    return *this;
}

Var operator*(Var lhs, Var rhs) {
    return lhs.graph_->push_op(lhs.val() * rhs.val(), OpType::MUL, lhs.id_, rhs.id_);
}

Var operator/(Var lhs, Var rhs) {
    return lhs.graph_->push_op(lhs.val() / rhs.val(), OpType::DIV, lhs.id_, rhs.id_);
}

Var operator+(Var lhs, Var rhs) {
    return lhs.graph_->push_op(lhs.val() + rhs.val(), OpType::ADD, lhs.id_, rhs.id_);
}

Var operator-(Var lhs, Var rhs) {
    return lhs.graph_->push_op(lhs.val() - rhs.val(), OpType::SUB, lhs.id_, rhs.id_);
}

Var& Var::operator-=(float rhs) {
    graph_->nodes_[id_].value_ -= rhs;
    return *this;
}

Var tanh(Var node) {
    return node.graph_->push_op(std::tanh(node.val()), OpType::TANH, node.id_);
}

Var gelu(Var node) {
    float x = node.val();
    constexpr float SQRT_2_OVER_PI = 0.7978845608f;
    float gx = SQRT_2_OVER_PI * (x + 0.044715f * (x * x * x));
    float val = (0.5f * x) * (1.0f + std::tanh(gx));
    return node.graph_->push_op(val, OpType::GELU, node.id_);
}

std::ostream& operator<<(std::ostream& os, const Var& var) {
    os << var.val();
    return os;
}

} //namespace