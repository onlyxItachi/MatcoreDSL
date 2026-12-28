#pragma once
#include "scoreH.h"
#include <array>
#include <memory>
#include <vector>

using V = std::vector<float>;
template<std::size_t R> using Dims = std::array<Shape,R>;
struct Call {
  Field x;
  Filters a;
  Table target;
  Map predictions;
  Table loss;
  Shape n,k,h,w,b,c,taps,tb,tc;
};

template<std::size_t R>
struct Snapshot { Dims<R> dims; V values; };
template<std::size_t R> using Owner = std::shared_ptr<const Snapshot<R>>;
struct Reply {
  m::Error code = m::Error::ok;
  Shape failed = 0, completed = 0, effect = 0, publications = 0;
  Owner<5> first;
  Owner<2> last;
};

Reply checked(Call) noexcept;
Reply direct(Call);
