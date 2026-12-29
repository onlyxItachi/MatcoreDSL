// Direct test of the compiler-issued private dispatcher, not an import API.
// The public checked adapter bypasses empty and zero-trip calls altogether.
#include "../../lib/runtime/StrictTensorSpec.h"
#include <array>
#include <cstdio>
#include <cstdlib>

using U = std::uint64_t;
using Extra = matcore::mdslc::runtime::closed_host_v1::TensorExtraV2;
extern "C" std::uint32_t __matcore_strict_tensor_v2(
    U, U, const float *, const float *, float *, const U *, const U *, float, const Extra *) noexcept;

int main() {
  // Site 10 of iterate_contract_user: transition(rows,K) * state(K,group,column).
  constexpr U spec = 30 | (3U << 8) | (2U << 16) | (U{1} << 32);
  constexpr U high = U{1} << 63;
  U dims[] = {2,1,1}, count = 2;
  std::array<float,4> matrix{1,2,1,0};
  std::array<float,2> seed{1,2};
  using Padded = std::array<float,4>;
  constexpr Padded clean{99,-9,-9,98};
  Padded out, spare;
  Extra scratch{{nullptr,nullptr},spare.data()+1};
  struct Request {
    U site, spec;
    const float *x, *a;
    float *y;
    const U *dims, *count;
    const Extra *extra;
  } valid{10,spec,seed.data(),matrix.data(),out.data()+1,dims,&count,&scratch};

  auto run = [&](const char *why, Request q, bool accept = false) {
    const U before = count;
    out = spare = clean;
    const auto status = __matcore_strict_tensor_v2(q.site,q.spec,q.x,q.a,q.y,q.dims,q.count,0,q.extra);
    Padded expected = clean, penultimate = clean;
    if (accept) {
      float a=1, b=2;
      for (U i=0; i<count; ++i) {
        penultimate=expected;
        expected={99,a+2*b,a,98};
        a=expected[1]; b=expected[2];
      }
    }
    if (status != static_cast<unsigned>(accept) || before != count ||
        seed != std::array<float,2>{1,2} || matrix != Padded{1,2,1,0} ||
        dims[0] != 2 || dims[1] != 1 || dims[2] != 1 ||
        out != expected || spare != penultimate) {
      std::fprintf(stderr,"contract dispatch: %s\n",why);
      std::abort();
    }
  };
  for (count=1; count<=7; ++count) {
    auto q=valid;
    if (count==1) q.extra=nullptr;
    run("parity",q,true);
    q.x=matrix.data(); // the first two entries equal the seed
    run("shared inputs",q,true);
    q.extra=count==1 ? &scratch : nullptr;
    run("scratch presence",q);
  }
  count=0;
  run("zero must bypass",valid);
  count=high;
  run("signed overflow",valid);
  count=2;
  // Site 9 contracts the last axis against matrix axis 1. With a
  // singleton prefix the payload sizes coincide, not the storage ABI.
  const U rowShape[] = {1,1,2};
  auto row = valid;
  row.site = 9;
  row.spec |= U{1} << 24;
  row.dims = rowShape;
  run("whole right edge",row,true);
  row.spec ^= 1;
  run("substituted slice tag",row);
  auto refuse = [&](const char *why, auto edit) { auto q=valid; edit(q); run(why,q); };
  refuse("frontier", [](auto &q){q.site=4;});
  refuse("wrong matrix axis", [](auto &q){q.spec^=U{1}<<32;});
  refuse("wrong side", [](auto &q){q.spec^=U{1}<<24;});
  refuse("reserved", [](auto &q){q.spec|=high;});
  refuse("missing count", [](auto &q){q.count=nullptr;});
  refuse("missing shape", [](auto &q){q.dims=nullptr;});
  refuse("missing state", [](auto &q){q.x=nullptr;});
  refuse("missing matrix", [](auto &q){q.a=nullptr;});
  refuse("missing result", [](auto &q){q.y=nullptr;});
  refuse("clobber state", [&](auto &q){q.y=seed.data();});
  refuse("clobber matrix", [&](auto &q){q.y=matrix.data();});
  for (float *p : std::array<float *,4>{nullptr,seed.data(),matrix.data(),valid.y}) {
    Extra bad{{nullptr,nullptr},p};
    refuse("bad scratch", [&](auto &q){q.extra=&bad;});
  }
  for (unsigned i : {0,1}) {
    auto bad=scratch;
    bad.inputs[i]=seed.data();
    refuse("mixed payload", [&](auto &q){q.extra=&bad;});
  }
  std::puts("contract dispatch passed");
}
