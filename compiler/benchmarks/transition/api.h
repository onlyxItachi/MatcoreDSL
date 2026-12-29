#pragma once
#include <matcore/region.h>

namespace m = matcore::mdsl;
using m::Shape;
using Matrix = m::tensor_view<float, 2>;

m::Result propagateR(Matrix X, Matrix A, Matrix Y, Shape h, Shape k, Shape count) noexcept;
m::Result propagateK(Matrix X, Matrix A, Matrix Y, Shape h, Shape k, Shape count) noexcept;
m::Result propagateM(Matrix X, Matrix A, Matrix Y, Shape h, Shape k, Shape count) noexcept;
m::Result propagateS(Matrix X, Matrix A, Matrix Y, Shape h, Shape k, Shape count) noexcept;
m::Result propagateF(Matrix X, Matrix A, Matrix Y, Shape h, Shape k, Shape count) noexcept;
m::Result propagateT(Matrix X, Matrix A, Matrix Y, Shape h, Shape k, Shape count) noexcept;
