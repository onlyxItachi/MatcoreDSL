#include "api.h"
#include <bit>
#include <cfenv>
#include <cstdio>

#pragma STDC FENV_ACCESS ON
int main() {
  // At +2^25 a binary32 ULP is 4; the middle term drops out before
  // cancellation. For filter two the product is exactly 1 - 2^-46,
  // which rounds to 1 before adding -1. An FMA would give -2^-46.
  float x[]{1,0x1.000002p0f,1};
  float a[]{0x1p25f,1,-0x1p25f,  -1,0x1.fffffcp-1f,0,  1,0,0,  2,0,0,  3,0,0};
  float t[]{-4096,-1,0,1,2}, p[]{-1,-1,-1,-1,-1}, loss = -1;
  constexpr auto rw = m::Access::read_write;
  if (std::fesetround(FE_UPWARD) || std::feclearexcept(FE_ALL_EXCEPT) ||
      std::feraiseexcept(FE_DIVBYZERO)) return 1;
  auto result = score({x,{1,3,1,1},3}, {a,{1,5,3},15}, {t,{1,5},5},
                      {p,{1,1,1,1,5},5,rw}, {&loss,{1,1},1,rw},
                      1,3,1,1,1,5,3,1,5);
  if (!result.ok()) return 2;
  if (std::fegetround()!=FE_UPWARD || std::fetestexcept(FE_ALL_EXCEPT)!=FE_DIVBYZERO) return 3;
  if (std::bit_cast<unsigned>(p[0]) || std::bit_cast<unsigned>(p[1])) return 4;
  if (p[2]!=1 || p[3]!=2 || p[4]!=3) return 5;
  // Every individual +1 ties to even at 2^24. Pairing or accumulating
  // these four terms together before the addition would produce 2^24+4.
  if (loss!=0x1p24f) return 6;

  // Width then height: row sums are 2^24 and 2. Height first gives
  // 2^24+4 and a flattened left fold gives 2^24, both incorrect.
  float pixels[]{4096,1,1, 1,1,0}, one = 1, zero = 0, grid[6]{};
  auto spatial = score({pixels,{1,1,2,3},6}, {&one,{1,1,1},1}, {&zero,{1,1},1},
                       {grid,{1,2,3,1,1},6,rw}, {&loss,{1,1},1,rw},
                       1,1,2,3,1,1,1,1,1);
  if (!spatial.ok() || loss!=16777218.F) return 7;
  if (std::fegetround()!=FE_UPWARD || std::fetestexcept(FE_ALL_EXCEPT)!=FE_DIVBYZERO) return 8;
  std::puts("PASS: rounded contraction, ordered axis sum, caller flags and rounding mode");
}
