#pragma once

#include <sycl/sycl.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace ink::mistral5 {

class Engine {
public:
    Engine(sycl::queue & queue, const std::string & model, int context, int chunk);
    ~Engine();

    int vocab() const;
    int chunk() const;
    bool has_mtp() const;
    const std::vector<float> & forward(const int32_t * tokens, int count, int pos, bool all_logits = false);
    const std::vector<float> & verify(const int32_t * tokens, int count, int pos);
    void commit(int keep);
    std::vector<int32_t> draft(int32_t token, int pos, int count);
    void save(int id, int pos);
    int restore(int id);
    void drop(int id);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
