// pixel_vec.h - a std::vector for image-sized buffers whose every element is written right after resize(): resize() leaves
// new elements uninitialised instead of clearing them on one core first (0.3 GB for a 48 MP RGB16 image).
#pragma once
#include <cstdint>
#include <memory>
#include <new>
#include <utility>
#include <vector>

namespace hhsr {

template <class T>
struct NoInitAlloc : std::allocator<T> {
    template <class U> struct rebind { using other = NoInitAlloc<U>; };
    NoInitAlloc() = default;
    template <class U> NoInitAlloc(const NoInitAlloc<U>&) noexcept {}
    template <class U> void construct(U* p) noexcept { ::new ((void*)p) U; }
    template <class U, class A0, class... A> void construct(U* p, A0&& a0, A&&... a) {
        ::new ((void*)p) U(std::forward<A0>(a0), std::forward<A>(a)...);
    }
};
using Pixels16 = std::vector<uint16_t, NoInitAlloc<uint16_t>>;
using Pixels8 = std::vector<uint8_t, NoInitAlloc<uint8_t>>;

}  // namespace hhsr
