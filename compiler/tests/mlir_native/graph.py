#!/usr/bin/env python3
"""One/three/four actual source products, including fanout and a dead-result failure."""
import argparse
import importlib.util
from pathlib import Path
import sys
import tempfile

sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("native_checks", Path(__file__).with_name("run.py"))
b1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b1)

SOURCE = r'''#include <matcore/region.h>
#include <vector>
#include <bit>
#include <cfenv>
#include <cstdio>
#include <cstdint>
namespace m = matcore::mdsl;
MATCORE_REGION m::Result pipeline(m::Storage A, m::Storage B, m::Storage C,
    m::Storage D, m::Storage F, m::Storage O, m::Shape M, m::Shape K,
    m::Shape N, m::Shape P, m::Shape Q, m::Shape R) noexcept {
  auto a = m::read(A,M,K);
  auto b = m::read(B,K,N);
  auto c = m::gemm(a,b,m::Numerics::strict_f32);
  m::publish(c,C);
  m::observe(C);
@EXTRA@
  return m::complete();
}
// Independent host oracle: no generated leaf, runtime arithmetic or common
// indexing helper. Every product and sum explicitly rounds before the next.
std::vector<float> multiply(const std::vector<float>& a,const std::vector<float>& b,
    std::size_t M,std::size_t K,std::size_t N) {
  std::vector<float> c(M*N,0.0f);
  for(std::size_t i=0;i<M;++i) for(std::size_t j=0;j<N;++j) {
    volatile float s=0.0f;
    for(std::size_t k=0;k<K;++k) { volatile float p=a[i*K+k]*b[k*N+j]; s=s+p; }
    c[i*N+j]=s;
  }
  return c;
}
bool equal(const float* a,const std::vector<float>& b) {
  for(std::size_t i=0;i<b.size();++i)
    if(std::bit_cast<std::uint32_t>(a[i])!=std::bit_cast<std::uint32_t>(b[i])) return false;
  return true;
}
bool test(std::size_t M,std::size_t K,std::size_t N,std::size_t P,std::size_t Q,
          bool late=false,bool alias=false) {
  constexpr unsigned products=@PRODUCTS@;
  const auto R=P+(late?1:0), W=products==3?Q:P;
  std::vector<float> a(M*K),b(K*N),c(M*N,-71),d(N*P),f(R*Q),out(M*W,-91);
  for(std::size_t i=0;i<a.size();++i)a[i]=float(int(i%7)-3)*0.25f;
  for(std::size_t i=0;i<b.size();++i)b[i]=float(int(i%11)-5)*0.5f;
  for(std::size_t i=0;i<d.size();++i)d[i]=float(int(i%5)-2)*0.25f;
  for(std::size_t i=0;i<f.size();++i)f[i]=float(int(i%3)-1)*0.5f;
  const auto ec=multiply(a,b,M,K,N);
  const auto ed=alias?ec:d;
  const auto ee=multiply(ec,ed,M,N,P);
  const auto eo=products==3&&!late?multiply(ee,f,M,P,Q):ee;
  const auto untouched=out;
  using Access=m::Access;
  m::Storage A{a.data(),M,K,a.size(),Access::read_only};
  m::Storage B{b.data(),K,N,b.size(),Access::read_only};
  m::Storage C{c.data(),M,N,c.size(),Access::read_write};
  m::Storage D{alias?c.data():d.data(),N,P,alias?c.size():d.size(),Access::read_only};
  m::Storage F{f.data(),R,Q,f.size(),Access::read_only};
  m::Storage O{out.data(),M,W,out.size(),Access::read_write};
  std::fenv_t saved; if(std::fegetenv(&saved)||std::fesetround(FE_DOWNWARD))return false;
  std::feclearexcept(FE_ALL_EXCEPT); std::feraiseexcept(FE_DIVBYZERO);
  auto result=pipeline(A,B,C,D,F,O,M,K,N,P,Q,R);
  const bool restored=std::fegetround()==FE_DOWNWARD && std::fetestexcept(FE_ALL_EXCEPT)==FE_DIVBYZERO;
  std::fesetenv(&saved);
  if(!restored || !equal(c.data(),ec) || !result.observation(0).valid() ||
      result.observation(0).rows()!=M || result.observation(0).columns()!=N ||
      !equal(result.observation(0).data(),ec))return false;
  if(late) return !result.ok() && result.error()==m::Error::shape_mismatch &&
      result.failed_frontier()==9 && result.completed_frontier()==8 &&
      result.completed_effect_frontier()==5 && result.publication_count()==1 &&
      result.observation_count()==1 && equal(out.data(),untouched);
  if(!result.ok() || result.publication_count()!=(products==1?1:2) ||
      result.observation_count()!=(products==1?1:2)) return false;
  if(products!=1 && (!result.observation(1).valid() || result.observation(1).rows()!=M ||
      result.observation(1).columns()!=W || !equal(out.data(),eo)||!equal(result.observation(1).data(),eo)))return false;
  // Owning observations remain immutable after external storage changes.
  for(auto &x:c)x=103;
  return equal(result.observation(0).data(),ec);
}
int main(){
  bool ok=test(2,3,4,2,3)&&test(3,1,2,4,2)&&test(0,3,4,2,3)&&
      test(2,0,4,2,3)&&test(2,3,0,2,3)&&test(2,3,4,0,3)&&test(2,3,4,2,0);
  if constexpr(@PRODUCTS@>1)ok=ok&&test(2,3,4,2,3,true)&&test(2,3,4,2,3,false,true);
  if(!ok)return 1;
  std::puts("PASS @PRODUCTS@ source-bound products: arithmetic, empty, failure, alias and FP traces");
}
'''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--driver", type=Path, required=True)
    p.add_argument("--stock-llvm", type=Path)
    p.add_argument("--stock-object", type=Path)
    args = p.parse_args()
    driver = args.driver.resolve(strict=True)
    sanitized = b1.producer_sanitized(b1.cmd([driver, "--version"]))
    scratch = Path(tempfile.mkdtemp(prefix="mdslc-native-math-graph-"))
    print("Retained graph evidence:", scratch, flush=True)
    for products in (1, 3, 4):
        body = ""
        if products > 1:
            body = """  auto d=m::read(D,N,P);
  auto e=m::gemm(c,d,m::Numerics::strict_f32);
  auto f=m::read(F,R,Q);
  auto g=m::gemm(e,f,m::Numerics::strict_f32);
"""
            if products == 4:
                # g is mathematically dead, but its original checks cannot disappear.
                body += "  auto h=m::gemm(c,d,m::Numerics::strict_f32);\n"
            body += "  m::publish(" + ("g" if products == 3 else "h") + ",O);\n  m::observe(O);"
        source = scratch / f"graph{products}.mdsl"
        source.write_text(SOURCE.replace("@EXTRA@", body).replace("@PRODUCTS@", str(products)))
        results = []
        for pipeline in ("hybrid", "mlir-native"):
            exe = scratch / f"graph{products}-{pipeline}"
            b1.cmd([driver, source, "--region", "pipeline", "--pipeline", pipeline,
                    "--candidate", "generated-strict", "-o", exe])
            results.append(b1.cmd([exe]))
            if pipeline == "mlir-native":
                b1.manifest_and_code(exe, "pipeline", args.stock_llvm, args.stock_object, sanitized,
                                     guards=5 if products == 1 else products+8, products=products)
        b1.require(results[0] == results[1] and results[0].startswith(f"PASS {products} source-bound"),
                   "independent graph execution/trace mismatch")
        for index, flags in enumerate([
                ["--native-shims", "optimized"],
                ["--optimization", "publication-read-forwarding"],
                ["--gemm-output-tiles", "5,3"],
                ["--gemm-output-tiles-peel-n", "5,3"]]):
            exe = scratch / f"refused-combination-{products}-{index}"
            b1.cmd([driver, source, "--region", "pipeline", "--pipeline", "mlir-native",
                    "--candidate", "generated-strict", *flags, "-o", exe], refuse="expanded native graph")
            b1.require(not exe.exists() and not Path(str(exe)+".mdslc-private").exists(),
                       "unqualified graph schedule/profile combination published an artifact")
        exe = scratch / f"refused-avx2-{products}"
        b1.cmd([driver, source, "--region", "pipeline", "--pipeline", "mlir-native",
                "--candidate", "generated-strict-avx2", "-o", exe], refuse="expanded native graph")
        b1.require(not exe.exists() and not Path(str(exe)+".mdslc-private").exists(),
                   "unqualified graph ISA combination published an artifact")
        if products > 2:
            exe = scratch / f"refuse-general-fusion-{products}"
            b1.cmd([driver, source, "--region", "pipeline", "--pipeline", "mlir-native",
                    "--candidate", "generated-strict", "--optimization", "strict-fused-pair", "-o", exe],
                   refuse="strict-fused-pair")
            b1.require(not exe.exists() and not Path(str(exe)+".mdslc-private").exists(),
                       "graph expansion silently enabled general fusion")
    pure = scratch / "eligible-pair-plus-third.mdsl"
    pure.write_text('''#include <matcore/region.h>
namespace m=matcore::mdsl;
MATCORE_REGION m::Result pipeline(m::Storage A,m::Storage B,m::Storage D,m::Storage F,m::Storage O) noexcept {
  auto a=m::read(A,2,2); auto b=m::read(B,2,2);
  auto d=m::read(D,2,2); auto f=m::read(F,2,2);
  auto c=m::gemm(a,b,m::Numerics::strict_f32);
  auto e=m::gemm(c,d,m::Numerics::strict_f32);
  auto g=m::gemm(e,f,m::Numerics::strict_f32);
  m::publish(g,O); return m::complete();
}
''')
    exe = scratch / "refused-eligible-pair-plus-third"
    b1.cmd([driver, pure, "--region", "pipeline", "--pipeline", "mlir-native",
            "--candidate", "generated-strict", "--optimization", "strict-fused-pair", "-o", exe],
           refuse="strict-fused-pair requires exactly two")
    b1.require(not exe.exists() and not Path(str(exe)+".mdslc-private").exists(),
               "eligible subpair escaped the qualified pair-only envelope")
    print("PASS general source-bound GEMM graph cardinality; no new fusion policy")


if __name__ == "__main__":
    main()
