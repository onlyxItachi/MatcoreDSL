#include "ClosedRegionAdmissionInternal.h"
#include "../../lib/support/platform_support.h"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <tuple>

namespace fe = matcore::mdslc::frontend;
namespace cr = matcore::mdslc::closed_region;
namespace fs = std::filesystem;
namespace support = matcore::mdslc::support;
namespace {
unsigned checks = 0, failures = 0;
void check(bool good, const std::string &label) {
  ++checks;
  if (!good) { ++failures; std::cerr << "FAIL: " << label << '\n'; }
}
void write(const fs::path &path, const std::string &bytes) {
  fs::create_directories(path.parent_path());
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  file << bytes;
  file.close();
  if (!file) throw std::runtime_error("cannot write test fixture");
}
std::string load(const fs::path &path) {
  std::ifstream input(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(input), {}};
}
struct Fixture {
  support::TempDirectoryV1 temporary;
  fe::Options options;
  fe::ExperimentalRegionHeaders headers;
  Fixture(const std::string &clang, const std::string &resource,
          const fs::path &include, const std::string &source) {
    std::string error;
    auto owned = support::create_temp_directory_v1("mdslc-experimental-region", error);
    if (!owned) throw std::runtime_error(error);
    temporary = std::move(*owned);
    options.input_path = (temporary.path() / "source.mdsl").string();
    options.clang_path = clang;
    options.clang_resource_directory = resource;
    options.compiler_arguments = {"-std=c++20", "-I" + temporary.path().string(),
                                  "-I" + include.string()};
    headers = {(include / "matcore/region.h").string(),
               (include / "matcore/detail/region_storage.h").string()};
    write(options.input_path, source);
  }
  fe::ClosedRegionAdmissionResult admit(const std::string &name = "region") {
    return fe::admitExperimentalRegionHost(options, temporary.path().string(), headers, name);
  }
};
const std::string preamble = "#include <matcore/region.h>\nusing namespace matcore::mdsl;\n";
const std::string signature = "MATCORE_REGION\nResult region(Storage A, Storage B, Storage C, Shape m, Shape k, Shape n) noexcept";
const std::string math = "auto a=read(A,m,k); auto b=read(B,k,n); auto c=gemm(a,b,Numerics::strict_f32); publish(c,C); observe(C);";
std::string program(const std::string &body) { return preamble + signature + " {\n" + body + "\n}\n"; }
void paired(fe::ClosedRegionAdmissionResult &result, const std::string &label) {
  if (!result) return;
  mlir::MLIRContext context;
  auto module = cr::buildModule(result.evidence->program(), context);
  check(bool(module), label + " semantic graph builds: " + module.error);
  if (!module) return;
  std::string error;
  check(fe::verifyClosedRegionMatchesEvidence(*result.evidence, *module.module, error),
        label + " paired frozen replay: " + error);
}
}

int main(int argc, char **argv) {
  if (argc != 4) return 2;
  const fs::path include = fs::absolute(argv[3]).lexically_normal();
  try {
    Fixture first(argv[1], argv[2], include, program(math + "return complete();"));
    auto initial = first.admit();
    check(initial.syntax_valid, "ordinary Clang C++ accepts public source: " + initial.error);
    check(bool(initial), "public mathematical source admitted: " + initial.error);
    paired(initial, "public");
    if (initial) {
      const auto &binding = *initial.evidence->entryBinding();
      check(binding.qualified_name == "region" && !binding.mangled_name.empty() &&
                binding.parameters.size() == 6 && binding.namespaces.empty(),
            "entry has exact host signature and named parameter witness");
      const auto source = initial.evidence->sourceSnapshot();
      check(source.substr(binding.body.offset, 1) == "{" &&
                source.substr(binding.completion.offset, binding.completion.length) == "return complete()",
            "body and terminal completion source ranges are sealed");
      check(bool(fe::detail::ClosedRegionCompilationAccess::host(*initial.evidence)),
            "compiler-only frozen host access exists");
      const auto snapshot = fe::detail::ClosedRegionCompilationAccess::host(*initial.evidence);
      check(snapshot && snapshot->sourceSnapshot() == load(first.options.input_path) &&
                snapshot->arguments().back() == first.options.input_path &&
                std::find(snapshot->arguments().begin(), snapshot->arguments().end(), "-include") ==
                    snapshot->arguments().end(),
            "public admission freezes original main source without an inspection prelude");
    }
    {
      const std::string strict = "m::Numerics::strict_f32";
      const std::string header = preamble + "namespace m=matcore::mdsl;\n";
      const std::string step = "static float step(float x,float c) noexcept {"
          "auto v=m::mul(x,x,m::Numerics::strict_f32);return m::add(v,c,m::Numerics::strict_f32);}\n";
      const auto call = [](const std::string &count, const std::string &body = "step",
                           const std::string &extra = "") {
        return "MATCORE_REGION Result region(float x,float c,Shape n,tensor_view<float,0> out) noexcept {" +
            extra + "auto r=m::iterate(" + count + ",x," + body + ",c);"
            "publish(r,out);return complete();}\n";
      };
      for (const auto &count : {"0", "n", "9223372036854775807ULL"}) {
        Fixture f(argv[1],argv[2],include,header+step+call(count));
        auto accepted=f.admit();
        check(bool(accepted),"closed step with count "+std::string(count)+": "+accepted.error);
        paired(accepted,"ordered iteration");
      }
      auto reject = [&](std::string label,const std::string &source) {
        Fixture f(argv[1],argv[2],include,header+source);
        auto bad=f.admit();
        check(bad.syntax_valid && !bad,"valid C++ outside step envelope: "+label+": "+bad.error);
      };
      for (const auto &count : {"-1", "9223372036854775808ULL", "true", "1.0", "+n", "n+1"})
        reject(count, step+call(count));
      // The field overload must be an implicit instantiation of the real
      // declaration. A type-compatible replacement is still an arbitrary
      // C++ call; this is not permission to silently reinterpret it.
      const auto dense = [](const std::string &callee) {
        return "MATCORE_REGION Result region(Storage x, Storage y, Shape n) noexcept {"
               "auto a=read(x,2,3); auto b=read(y,2,3); auto v=" + callee +
               "(n,a,step,b); publish(v,y);return complete();}\n";
      };
      {
        Fixture f(argv[1],argv[2],include,header+step+dense("m::iterate"));
        auto accepted=f.admit();
        check(bool(accepted),"implicit field step: "+accepted.error);
        paired(accepted,"iteration with distinct field");
      }
      reject("explicit field template arguments",step+dense("m::iterate<m::Value>"));
      for (const std::string mode : {"template<>", "extern template"})
        reject("replaced field step: "+mode,"namespace matcore::mdsl {" + mode +
               " Value iterate<Value>(Shape,Value,float (&)(float,float) noexcept,Value) noexcept; }\n" +
               step+dense("m::iterate"));
      reject("local count",step+call("k","step","auto k=n;"));
      reject("effectful step selection",step+"void side();\n"+call("n","(side(),step)"));
      reject("escape",step+call("n")+"auto escape=&step;\n");
      reject("unused escape",step+call("n")+"static void unused() { auto p=&step; (void)p; }\n");
      reject("non-type template argument",step+call("n")+
             "template<auto F> struct Keep {}; using Leak=Keep<&step>;\n");
      // Lookup is deferred until instantiation. The host wrapper can disappear
      // before IR emission; the C++ admission decision must still account for it.
      reject("deferred host use through generic lambda",
             std::string("struct Arg { operator float() const { return 1.f; } };\n")
             + "static auto later=[](auto a){ return step(a,a); };\n"
             + step+call("n")+"static float unused(){ return later(Arg{}); }\n");
      reject("using declaration",step+call("n")+"namespace alias { using ::step; }\n");
      reject("linker name",step+call("n")+
             "extern \"C\" float _ZL4stepff(float,float) noexcept;\n");
      reject("C variable linker name",step+call("n")+"extern \"C\" int _ZL4stepff;\n");
      reject("global linker name",step+call("n")+"extern int _ZL4stepff;\n");
      {
        Fixture f(argv[1],argv[2],include,header+step+call("n")+
            "extern \"C\" float other(float,float);\nnamespace imported { using ::other; }\n"
            "static auto twice=[](auto x){ return imported::other(x,x); };\n"
            "float unrelated(float a){return twice(a);}\n");
        auto accepted=f.admit();
        check(bool(accepted),"unrelated host function and lambda: "+accepted.error);
      }
      reject("overload",step+"float step(int,int);\n"+call("n"));
      reject("redeclared step","static float step(float,float) noexcept;\n"+step+call("n"));
      reject("public helper",step.substr(7)+call("n"));
      reject("explicit function reference",step+call("n","*(&step)"));
      const auto body = [&](const std::string &code) {
        return "static float step(float x,float c) noexcept {" + code + "}\n"+call("0");
      };
      reject("host call at zero","void bad();\n"+body("bad();return m::add(x,c,"+strict+");"));
      reject("capture","float g;\n"+body("return m::add(x,g,"+strict+");"));
      reject("hidden conversion","struct C { operator float() const; };\n"+body("return m::add(x,C{},"+strict+");"));
      reject("dead operation",body("auto d=m::mul(x,c,"+strict+");return m::add(x,c,"+strict+");"));
      reject("loop-invariant yield",body("return m::add(c,c,"+strict+");"));
      {
        Fixture f(argv[1],argv[2],include,header+body(
            "auto q=m::div(c,x,"+strict+");return m::sub(x,q,"+strict+");"));
        auto accepted=f.admit();
        check(bool(accepted),"strict div/sub step at zero: "+accepted.error);
        paired(accepted,"strict ordered noncommutative step");
      }
      reject("unsupported unary",body("return m::sqrt(x,"+strict+");"));
      reject("unqualified call",body("return add(x,c,"+strict+");"));
      reject("recurse",body("return m::iterate(1,x,step,c);"));

      // The same two matrix operands can denote either domain. The resolved
      // step, not the shape, distinguishes them. Also exercise the rank ends.
      const std::string product = "m::contract<1,0>(a,s,"+strict+")";
      const auto whole = [](const std::string &code) {
        return "static Value update(Value s,Value a) noexcept {"+code+"}\n";
      };
      const auto update = whole("return "+product+";");
      {
        Fixture f(argv[1],argv[2],include,header+step+update+R"cpp(
using V = tensor_value<float,1>;
using T = tensor_value<float,8>;
static V column(V s, Value a) noexcept {
  auto next = m::contract<0,0>(a,s,Numerics::strict_f32);
  return next;
}
static T row(T s, Value a) noexcept {
  return m::contract<7,1>(s,a,Numerics::strict_f32);
}
static Value post(Value s, Value a) noexcept {
  return m::contract<1,0>(s,a,Numerics::strict_f32);
}
MATCORE_REGION Result region(Storage X, Storage A, Shape n,
                            tensor_view<float,1> Y, tensor_view<float,8> Z) noexcept {
  auto x = read(X,2,2);
  auto a = read(A,2,2);
  auto p = m::iterate(n,x,step,a);
  auto q = m::iterate(n,x,update,a);
  auto r = m::iterate(0,q,update,a);
  auto y = read(Y,2);
  auto v = m::iterate(1,y,column,a);
  auto z = read(Z,3,1,1,1,1,1,1,2);
  auto t = m::iterate(n,z,row,a);
  auto u = m::iterate(n,r,post,a);
  return complete();
}
)cpp");
        auto accepted=f.admit();
        check(bool(accepted),"pointwise and whole-state steps: "+accepted.error);
        paired(accepted,"whole-state frozen replay");
        if (accepted) {
          using Domain = cr::Iteration::Domain;
          using Kind = fe::ClosedRegionHelperBinding::Kind;
          const auto &ops = accepted.evidence->program().regions.front().body;
          check(ops.at(2).iteration.value().domain == Domain::Pointwise &&
                ops[2].lhs == ops.at(3).lhs && ops[2].rhs == ops[3].rhs &&
                ops.at(4).lhs == ops[3].result &&
                ops[4].iteration.value().count.kind == cr::Dimension::Kind::Literal &&
                ops[4].iteration.value().count.literal == 0,
                "same inputs with distinct domains, repeated definition and zero trip");
          const auto contraction = [&](unsigned index, unsigned lhs, unsigned rhs,
                                       unsigned axis, unsigned axis2) {
            const auto &it = ops.at(index).iteration.value();
            const auto &op = it.body.at(0);
            check(it.domain == Domain::WholeState && it.body.size() == 1 && it.yield == 3 &&
                  op.kind == cr::Operation::Kind::Contract && op.result == 3 &&
                  op.lhs == lhs && op.rhs == rhs && op.axis == axis && op.axis2 == axis2 &&
                  op.numerical_profile == cr::NumericalProfile::StrictF32,
                  "isolated contraction bindings at operation "+std::to_string(index));
          };
          contraction(3,2,1,1,0);
          contraction(4,2,1,1,0);
          contraction(6,2,1,0,0);
          contraction(8,1,2,7,1);
          contraction(9,1,2,1,0);
          const auto &entry = *accepted.evidence->entryBinding();
          const auto &steps = entry.iteration_steps;
          check(steps.size() == 5 && steps[0].kind == Kind::ScalarStep &&
                std::all_of(steps.begin()+1,steps.end(),[](const auto &s) {
                  return s.kind == Kind::WholeStateStep;
                }) && entry.value_helpers.empty(),
                "source ABI class bound once per step");
          auto stale = entry;
          stale.iteration_steps.at(1).kind = Kind::ScalarStep;
          check(!fe::detail::sameClosedRegionEntryBinding(entry,stale),
                "step ABI class cannot change in an otherwise identical binding");
        }
      }
      // All are well-formed C++, with square matrices and zero trips: no
      // shape error or executed step should be needed to reject the source.
      const auto invoke = [](const std::string &callee = "m::iterate") {
        return "MATCORE_REGION Result region(Storage X,Storage A) noexcept {"
               "auto x=read(X,2,2);auto a=read(A,2,2);auto r="+callee+
               "(0,x,update,a);publish(r,X);return complete();}\n";
      };
      reject("explicit whole-state specialization",update+invoke("m::iterate<Value>"));
      for (const std::string mode : {"template<>", "extern template"}) {
        reject("replaced whole-state iterate: "+mode,"namespace matcore::mdsl {"+mode+
               " Value iterate<Value>(Shape,Value,Value (&)(Value,Value) noexcept,Value) noexcept; }\n"+
               update+invoke());
        reject("replaced step primitive: "+mode,"namespace matcore::mdsl {"+mode+
               " Value contract<1,0,Value,Value>(Value,Value,Numerics) noexcept; }\n"+
               update+invoke());
      }
      reject("step prototype","static Value update(Value,Value) noexcept;\n"+update+invoke());
      reject("step escape",update+invoke()+"auto escape=&update;\n");
      reject("step host call",update+invoke()+"Value leak(Value x){return update(x,x);}\n");
      reject("step host effect","void side();\n"+whole("side();return "+product+";")+invoke());
      reject("captured token","extern Value g;\n"+whole("return m::contract<1,0>(g,s,"+strict+");")+invoke());
      reject("hidden operand effect","void side();\n"+
             whole("return m::contract<1,0>((side(),a),s,"+strict+");")+invoke());
      reject("coupled self-product",whole("return m::contract<1,0>(s,s,"+strict+");")+invoke());
      reject("wrong state axis on left",whole("return m::contract<1,1>(a,s,"+strict+");")+invoke());
      reject("wrong state axis on right",whole("return m::contract<0,0>(s,a,"+strict+");")+invoke());
      reject("reassociation",whole("return m::contract<1,0>(a,s,Numerics::reassociate_f32);")+invoke());
      reject("unqualified contract",whole("return contract<1,0>(a,s,"+strict+");")+invoke());
      reject("different primitive",whole("return m::gemm(a,s,"+strict+");")+invoke());
      reject("second contraction",whole("auto t="+product+";return m::contract<1,0>(a,t,"+strict+");")+invoke());
      reject("ignored contraction",whole("auto t="+product+";return s;")+invoke());
    }
    const std::string vectorSignature =
        "MATCORE_REGION Result region(Storage A, tensor_view<float,1> X, tensor_view<float,1> Y,"
        " Shape m, Shape k) noexcept {";
    const auto vectorSource = [&](std::string body, std::string prefix = {}) {
      return preamble + prefix + vectorSignature + body + "return complete();}";
    };
    for (const bool transposed : {false, true}) {
      auto math = std::string("auto a=read(A,m,k); auto x=read(X,") + (transposed ? "m" : "k") +
          "); auto y=gemv(a,x,Orientation::" + (transposed ? "transpose" : "normal") +
          ",Numerics::strict_f32); publish(y,Y); observe(Y); auto n=extent(y,0); auto late=read(Y,n);";
      Fixture f(argv[1], argv[2], include, vectorSource(math));
      auto result = f.admit();
      check(result.syntax_valid && bool(result), "dynamic GEMV typed source: " + result.error);
      if (result) {
        const auto &region = result.evidence->program().regions.front();
        const auto &body = region.body;
        const auto f32vec = cr::ValueType::tensor(cr::ElementType::F32, 1);
        check(region.resources.at(1).type == f32vec &&
              result.evidence->entryBinding()->parameters.at(1).kind ==
                  fe::ClosedRegionParameterBinding::Kind::TensorView &&
              body.size() == 6 && body[2].kind == cr::Operation::Kind::Gemv &&
              body[2].orientation == (transposed ? cr::MatrixOrientation::Transpose : cr::MatrixOrientation::Normal) &&
              body[5].read_extents.at(0).kind == cr::Dimension::Kind::ValueAxis,
              "GEMV retains rank, orientation, late ordered read and vector axis identity");
      }
      paired(result, "typed GEMV frozen source and witness");
    }
    for (const auto &source : {
             vectorSource("auto a=read(A,m,k); auto x=read(X,k); auto y=gemv(a,x,Orientation::normal,Numerics::reassociate_f32);"),
             vectorSource("auto x=read(X,k);auto n=extent(x,k);"),
             vectorSource("auto x=read(X,k);auto n=extent(x,1);"),
             vectorSource("observe(X);", "namespace matcore::mdsl {template<> struct tensor_view<float,1> {float *data; Shape extents[1]; Shape capacity_elements; Access access;};}"),
             vectorSource("auto x=read(X,k);", "namespace matcore::mdsl {template<unsigned R> struct tensor_value<float,R> {tensor_value()=delete;};}"),
             vectorSource("auto x=read(X,k);","extern template struct matcore::mdsl::tensor_view<float,1>;"),
             preamble + "MATCORE_REGION Result region(tensor_view<double,1> x) noexcept {return complete();}",
             preamble + "MATCORE_REGION Result region(tensor_view<float,9> x) noexcept {return complete();}"}) {
      Fixture f(argv[1], argv[2], include, source);
      const auto refused = f.admit();
      check(refused.syntax_valid && !refused, "valid C++ ranked impostor/unsupported contract refused: " + refused.error);
    }
    const auto scalarSource = [&](std::string body, std::string prefix = {}) {
      return preamble + prefix + "MATCORE_REGION Result region(tensor_view<float,1> X, float a, "
          "tensor_view<float,0> Y, Shape k, float b) noexcept {" + body + "return complete();}";
    };
    {
      Fixture f(argv[1], argv[2], include, scalarSource(
          "auto x=read(X,k); float d=dot(x,x,Numerics::strict_f32); "
          "auto scaled=mul(d,a,Numerics::strict_f32); auto y=add(scaled,b,Numerics::strict_f32); "
          "publish(y,Y); observe(Y);"));
      auto result = f.admit();
      check(result.syntax_valid && bool(result), "strict DOT with scalar imports and rank-zero publication: " + result.error);
      if (result) {
        const auto &r = result.evidence->program().regions.front();
        const auto &params = result.evidence->entryBinding()->parameters;
        const auto scalar = cr::ValueType::scalar(cr::ElementType::F32);
        const auto rankZero = cr::ValueType::tensor(cr::ElementType::F32, 0);
        check(r.scalar_parameters.size() == 2 && r.scalar_parameters[0].parameter_index == 1 &&
              r.scalar_parameters[1].parameter_index == 4 && r.body.size() == 6 &&
              r.scalar_parameters[0].id == r.body[2].rhs && r.scalar_parameters[1].id == r.body[3].rhs &&
              r.body[1].kind == cr::Operation::Kind::Dot && r.body[2].kind == cr::Operation::Kind::ScalarMul &&
              r.body[3].kind == cr::Operation::Kind::ScalarAdd && r.body[4].kind == cr::Operation::Kind::PublishScalar &&
              r.body[4].lhs == r.body[3].result && params.at(1).kind == fe::ClosedRegionParameterBinding::Kind::Scalar &&
              params.at(2).kind == fe::ClosedRegionParameterBinding::Kind::TensorView &&
              params.at(1).type == scalar && params.at(2).type == rankZero && r.resources.at(1).type == rankZero,
              "scalar parameter identity and tensor resource remain distinct through typed staging");
      }
      paired(result, "scalar frozen source and witness");
    }
    {
      Fixture f(argv[1], argv[2], include, scalarSource(
          "const float old=read(Y); auto x=read(X,k); auto s=sum(x,Numerics::strict_f32);"
          "auto d=m::sub(s,old,m::Numerics::strict_f32);"
          "float r=m::div(d,a,m::Numerics::strict_f32);"
          "auto q=m::sqrt(r,m::Numerics::strict_f32);"
          "float e=m::exp(q,m::Numerics::host_libm_f32);"
          "auto y=div(x,e,Numerics::strict_f32);publish(e,Y);publish(y,X);",
          "namespace m=matcore::mdsl;"));
      auto result = f.admit();
      check(result.syntax_valid && bool(result), "scalar snapshot, reduction and tensor map compose: " + result.error);
      paired(result, "typed scalar closure");
      if (result) {
        using K = cr::Operation::Kind;
        using E = cr::ElementwiseKind;
        const auto &region = result.evidence->program().regions.front();
        const auto &ops = region.body;
        check(ops.size() == 10 && ops[0].kind == K::ReadScalar && ops[2].kind == K::Sum &&
              ops[3].kind == K::ElementwiseBinary && ops[3].elementwise == E::Sub &&
              ops[3].lhs == ops[2].result && ops[3].rhs == ops[0].result &&
              ops[4].kind == K::ElementwiseBinary && ops[4].elementwise == E::Div &&
              ops[4].lhs == ops[3].result && ops[4].rhs == region.scalar_parameters[0].id &&
              ops[5].kind == K::Sqrt && ops[5].lhs == ops[4].result && !ops[5].rhs &&
              ops[5].numerical_profile == cr::NumericalProfile::StrictF32 &&
              ops[6].kind == K::Exp && ops[6].lhs == ops[5].result && !ops[6].rhs &&
              ops[6].numerical_profile == cr::NumericalProfile::HostLibmF32 &&
              ops[7].kind == K::ElementwiseBinary && ops[7].elementwise == E::Div &&
              ops[7].lhs == ops[1].result && ops[7].rhs == ops[6].result &&
              ops[8].kind == K::PublishScalar && ops[9].kind == K::Publish,
              "scalar operation identities, argument order and typed tensor reuse");
        auto changed = result.evidence->program();
        changed.regions.front().body.at(3).elementwise = E::Div;
        mlir::MLIRContext context;
        auto module = cr::buildModule(changed, context);
        std::string error;
        check(module && cr::verifyModule(*module.module, error) &&
              !fe::verifyClosedRegionMatchesEvidence(*result.evidence, *module.module, error),
              "legal alternate scalar operator cannot replace the original");
      }
    }
    {
      Fixture f(argv[1], argv[2], include, scalarSource(
          "const float old=read(Y); publish(a,Y); auto late=read(Y); "
          "auto z=add(old,late,Numerics::strict_f32); publish(z,Y); read(Y);"));
      auto result = f.admit();
      check(result.syntax_valid && bool(result), "rank-zero snapshot source: " + result.error);
      paired(result, "separate scalar reads before and after publication");
      if (result) {
        using K = cr::Operation::Kind;
        const auto &r = result.evidence->program().regions.front();
        const auto &ops = r.body;
        const auto snapshot = [&](unsigned index) {
          const auto &op = ops[index];
          return op.kind == K::ReadScalar && op.resource == r.resources.at(1).id &&
                 op.result && op.read_extents.empty() && !op.lhs && !op.rhs;
        };
        check(ops.size() == 6 && snapshot(0) && snapshot(2) && snapshot(5) &&
              ops[0].result != ops[2].result && ops[1].kind == K::PublishScalar &&
              ops[1].resource == ops[0].resource && ops[3].kind == K::ScalarAdd &&
              ops[3].lhs == ops[0].result && ops[3].rhs == ops[2].result &&
              ops[4].kind == K::PublishScalar && ops[4].lhs == ops[3].result,
              "old and late f32 values are distinct and an unused read keeps its frontier");
        if (ops.size() == 6) {
          auto stale = result.evidence->program();
          stale.regions.front().body[3].rhs = ops[0].result;
          mlir::MLIRContext context;
          auto witness = cr::buildModule(stale, context);
          std::string error;
          check(witness && cr::verifyModule(*witness.module, error) &&
                !fe::verifyClosedRegionMatchesEvidence(*result.evidence, *witness.module, error) &&
                error.find("does not match admitted source evidence") != std::string::npos,
                "the older f32 is well typed but cannot replace the sealed late read");
        }
      }
    }
    for (const auto &source : {scalarSource("auto d=read(Y,k);"), scalarSource("auto d=read(X);"),
                               scalarSource("auto d=read(a);"), scalarSource("auto d=extent(read(Y),0);")}) {
      Fixture f(argv[1], argv[2], include, source);
      const auto result = f.admit();
      check(!result.syntax_valid && !result, "only rank-zero storage has an axis-free scalar read");
    }
    for (const auto &source : {
             scalarSource("Shape d=read(Y);"),
             scalarSource("auto d=read(Y)+b;"),
             scalarSource("auto d=read({Y.data,1,Y.access});"),
             scalarSource("auto d=add(read(Y),b,Numerics::strict_f32);"),
             scalarSource("auto d=read(Y);",
                 "namespace matcore::mdsl { float read(tensor_view<float,0>) noexcept; }"),
             scalarSource("auto d=add(a,1.0f,Numerics::strict_f32);"),
             scalarSource("auto d=add(a,1.0,Numerics::strict_f32);"),
             scalarSource("auto d=mul(a,k,Numerics::strict_f32);"),
             scalarSource("auto d=sub(a,k,Numerics::strict_f32);"),
             scalarSource("auto d=div(1.0,b,Numerics::strict_f32);"),
             scalarSource("auto d=div(a,Proxy{},Numerics::strict_f32);",
                 "struct Proxy { operator float() const {return 1.f;} };"),
             scalarSource("auto d=sqrt(k,Numerics::strict_f32);"),
             scalarSource("auto d=exp(static_cast<float>(k),Numerics::host_libm_f32);"),
             scalarSource("auto d=sub(a,b,Numerics::reassociate_f32);"),
             scalarSource("auto d=div(a,b,Numerics::host_libm_f32);"),
             scalarSource("auto d=sqrt(a,Numerics::host_libm_f32);"),
             scalarSource("auto d=exp(a,Numerics::strict_f32);"),
             scalarSource("auto d=exp(a,Numerics::reassociate_f32);"),
             scalarSource("auto d=exp(a,Numerics::host_libm_f32);",
                 "namespace matcore::mdsl { float exp(float,Numerics) noexcept; }"),
             scalarSource("auto d=sub(a,b,Numerics::strict_f32);",
                 "namespace matcore::mdsl { float sub(float,float,Numerics) noexcept; }"),
             scalarSource("auto d=div(a,b,Numerics::strict_f32);",
                 "namespace matcore::mdsl { float div(float,float,Numerics) noexcept; }"),
             scalarSource("auto d=sqrt(a,Numerics::strict_f32);",
                 "namespace matcore::mdsl { float sqrt(float,Numerics) noexcept; }"),
             scalarSource("auto d=add(a,b,Numerics::reassociate_f32);"),
             scalarSource("auto x=read(X,k); auto d=dot(x,x,static_cast<Numerics>(0));"),
             scalarSource("float d=a+b;publish(d,Y);"),
             scalarSource("auto d=mul(a,add(a,b,Numerics::strict_f32),Numerics::strict_f32);"),
             scalarSource("float d=static_cast<float>(k);publish(d,Y);"),
             scalarSource("float d=substitute(a,b,Numerics::strict_f32);",
                 "[[clang::annotate(\"matcore.experimental.add.v1\")]] float substitute(float,float,Numerics) noexcept;"),
             scalarSource("observe(Y);", "namespace matcore::mdsl { template<> struct tensor_view<float,0>; }")}) {
      Fixture f(argv[1], argv[2], include, source);
      const auto refused = f.admit();
      check(refused.syntax_valid && !refused, "valid C++ unsupported scalar semantics refused: " + refused.error);
    }
    const auto vectorMap = [&](std::string body, std::string prefix = {}) {
      return preamble + prefix +
          "MATCORE_REGION Result region(tensor_view<float,1> X,tensor_view<float,1> Y,float bias,"
          "Shape n,Shape p,tensor_view<float,0> Out) noexcept {auto x=read(X,n);auto y=read(Y,p);" +
          body + "return complete();}";
    };
    {
      Fixture f(argv[1], argv[2], include, vectorMap(
          "auto a=add(x,y,Numerics::strict_f32);auto b=mul(a,bias,Numerics::strict_f32);"
          "auto c=add(b,bias,Numerics::strict_f32);auto d=mul(c,x,Numerics::strict_f32);"
          "auto v=sum(d,Numerics::strict_f32);publish(v,Out);observe(Out);"));
      auto result = f.admit();
      check(result.syntax_valid && bool(result), "map/ordered sum source and shape contract: " + result.error);
      if (result) {
        const auto &r = result.evidence->program().regions.front();
        const auto &v = r.body;
        check(v.size()==9 && v[2].kind==cr::Operation::Kind::ElementwiseBinary &&
              v[2].elementwise==cr::ElementwiseKind::Add && v[2].rhs==v[1].result &&
              v[3].elementwise==cr::ElementwiseKind::Mul && v[3].rhs==r.scalar_parameters[0].id &&
              v[4].elementwise==cr::ElementwiseKind::Add && v[5].elementwise==cr::ElementwiseKind::Mul &&
              v[6].kind==cr::Operation::Kind::Sum && v[6].lhs==v[5].result && !v[6].rhs &&
              v[7].kind==cr::Operation::Kind::PublishScalar && v[7].lhs==v[6].result,
              "canonical resolved forms retain operand order, scalar source IDs and reduction use");
      }
      paired(result,"vector arithmetic and sum");
    }
    for (const auto &source : {
             vectorMap("auto d=add(x,y,Numerics::reassociate_f32);"),
             vectorMap("auto d=sum(x,Numerics::reassociate_f32);"),
             vectorMap("auto d=mul(x,n,Numerics::strict_f32);"),
             vectorMap("auto d=mul(x,1.0f,Numerics::strict_f32);"),
             vectorMap("auto d=add(x,bias+bias,Numerics::strict_f32);"),
             vectorMap("auto d=sum(x,static_cast<Numerics>(0));"),
             vectorMap("auto d=sum(x,Numerics::strict_f32);",
                       "namespace matcore::mdsl { float sum(tensor_value<float,1>,Numerics) noexcept; }")}) {
      Fixture f(argv[1],argv[2],include,source);
      const auto result=f.admit();
      check(result.syntax_valid && !result,"valid-C++ unqualified map/reduction rejected: "+result.error);
    }
    for (const auto &source : {vectorMap("auto d=add(bias,x,Numerics::strict_f32);"),
                               vectorMap("auto d=sum(bias,Numerics::strict_f32);"),
                               vectorMap("auto d=mul(x,Out,Numerics::strict_f32);")}) {
      Fixture f(argv[1],argv[2],include,source);
      const auto result=f.admit();
      check(!result.syntax_valid && !result,"no source overload for reversed splat, scalar sum, or rank-zero resource");
    }
    const auto matrix = [&](std::string body, std::string prefix = {}) {
      return preamble+prefix+"MATCORE_REGION Result region(Storage A,Storage B,tensor_view<float,0> Out,"
          "float b,Shape n) noexcept {auto x=read(A,n,n);auto y=read(B,n,n);"+body+"return complete();}";
    };
    {
      Fixture f(argv[1],argv[2],include,matrix("auto p=gemm(x,y,Numerics::strict_f32);"
          "auto q=add(p,b,Numerics::strict_f32);auto r=mul(q,q,Numerics::strict_f32);"
          "auto s=sum(r,Numerics::strict_f32);publish(s,Out);observe(Out);"));
      auto result=f.admit();
      check(result.syntax_valid && bool(result),"canonical GEMM result participates directly in maps: "+result.error);
      if(result) {
        const auto &r=result.evidence->program().regions.front(); const auto &ops=r.body;
        check(ops.size()==8 && ops[2].kind==cr::Operation::Kind::Gemm &&
              ops[3].kind==cr::Operation::Kind::ElementwiseBinary && ops[3].lhs==ops[2].result &&
              ops[3].elementwise==cr::ElementwiseKind::Add && ops[3].rhs==r.scalar_parameters.at(0).id &&
              ops[4].kind==cr::Operation::Kind::ElementwiseBinary && ops[4].elementwise==cr::ElementwiseKind::Mul &&
              ops[4].lhs==ops[3].result && ops[4].rhs==ops[3].result &&
              ops[5].kind==cr::Operation::Kind::Sum && ops[5].lhs==ops[4].result &&
              result.evidence->entryBinding()->parameters.at(0).kind==fe::ClosedRegionParameterBinding::Kind::Storage,
              "matrix uses canonical Storage binding and shared ranked math operations");
      }
      paired(result,"strict matrix polynomial");
    }
    for (const auto &source : {matrix("auto d=mul(b,x,Numerics::strict_f32);"),
             matrix("auto d=dot(x,y,Numerics::strict_f32);"),matrix("auto d=add(b,x,Numerics::strict_f32);")}) {
      Fixture f(argv[1],argv[2],include,source);const auto refused=f.admit();
      check(!refused.syntax_valid && !refused,"no unearned matrix overloads");
    }
    for (const auto &source : {matrix("auto d=add(x,b+b,Numerics::strict_f32);"),
             matrix("auto d=add(x,n,Numerics::strict_f32);"),matrix("auto d=sum(x,Numerics::reassociate_f32);"),
             matrix("auto d=mul(x,1.0F,Numerics::strict_f32);"),
             matrix("auto d=add(x,y,Numerics::reassociate_f32);"),
             matrix("auto d=add(x,y,Numerics::strict_f32);",
                    "namespace matcore::mdsl { Value add(Value,Value,Numerics) noexcept; }"),
             matrix("auto d=mul(x,b,Numerics::strict_f32);",
                    "namespace matcore::mdsl { Value mul(Value,float,Numerics) noexcept; }"),
             matrix("auto d=mul(x,y,Numerics::strict_f32);",
                    "namespace matcore::mdsl { Value mul(Value,Value,Numerics) noexcept; }"),
             matrix("auto d=add(x,b,Numerics::strict_f32);",
                    "namespace matcore::mdsl { Value add(Value,float,Numerics) noexcept; }"),
             preamble+"MATCORE_REGION Result region(tensor_view<double,2> X) noexcept {return complete();}"}) {
      Fixture f(argv[1],argv[2],include,source);const auto refused=f.admit();
      check(refused.syntax_valid && !refused,"valid C++ cannot expand matrix authority: "+refused.error);
    }
    const auto matrixView = [&](std::string body, std::string prefix = {}) {
      return preamble + prefix + "MATCORE_REGION Result region(tensor_view<float,2> X,Shape m,"
          "Storage Y,Shape n) noexcept {" + body + "return complete();}";
    };
    {
      Fixture f(argv[1], argv[2], include, matrixView(
          "Value x=read(X,m,n);auto r=rows(x);auto c=cols(x);publish(x,Y);observe(Y);"
          "auto y=read(Y,r,c);auto z=mul(x,y,Numerics::strict_f32);publish(z,X);observe(X);read(X,m,n);"));
      auto result = f.admit();
      check(result.syntax_valid && bool(result), "mixed matrix views: " + result.error);
      paired(result, "typed and legacy matrix resources");
      if (result) {
        using P = fe::ClosedRegionParameterBinding::Kind;
        using K = cr::Operation::Kind;
        const auto &entry = *result.evidence->entryBinding();
        const auto &region = result.evidence->program().regions.front();
        const auto type = cr::ValueType::tensor(cr::ElementType::F32, 2);
        const auto &x = region.resources.at(0), &y = region.resources.at(1);
        check(x.type == type && y.type == type && x.id != y.id &&
              x.parameter_index == 0 && y.parameter_index == 2 &&
              entry.parameters.at(0).kind == P::TensorView && entry.parameters.at(0).type == type &&
              entry.parameters.at(2).kind == P::Storage && entry.parameters.at(2).type == type,
              "matrix resources share a semantic type, not an identity or C++ binding");
        auto forged = entry;
        forged.parameters.at(0).kind = P::Storage;
        check(!fe::detail::sameClosedRegionEntryBinding(entry, forged),
              "matching semantic rank cannot substitute a different descriptor ABI");
        const auto &ops = region.body;
        check(ops.size() == 8 && ops[0].kind == K::Read && ops[0].resource == x.id &&
              ops[0].read_extents.at(0).reference == region.shape_parameters.at(0).id &&
              ops[0].read_extents.at(1).reference == region.shape_parameters.at(1).id &&
              ops[1].kind == K::Publish && ops[1].lhs == ops[0].result && ops[1].resource == y.id &&
              ops[2].kind == K::Observe && ops[2].resource == y.id &&
              ops[3].kind == K::Read && ops[3].resource == y.id &&
              ops[3].read_extents.at(0).kind == cr::Dimension::Kind::ValueRows &&
              ops[3].read_extents.at(1).kind == cr::Dimension::Kind::ValueColumns &&
              ops[4].kind == K::ElementwiseBinary && ops[4].lhs == ops[0].result && ops[4].rhs == ops[3].result &&
              ops[5].kind == K::Publish && ops[5].lhs == ops[4].result && ops[5].resource == x.id &&
              ops[6].kind == K::Observe && ops[6].resource == x.id &&
              ops[7].kind == K::Read && ops[7].resource == x.id && ops[7].result != ops[0].result,
              "both spellings preserve ordered resources, matrix axes, snapshots and dead reads");
      }
    }
    for (const auto &source : {
             matrixView("auto x=read(X,m,n);",
                        "extern template struct matcore::mdsl::tensor_view<float,2>;"),
             matrixView("observe(X);",
                        "namespace matcore::mdsl {template<> struct tensor_view<float,2>{"
                        "float *data;Shape extents[2];Shape capacity_elements;Access access;};}"),
             matrixView("auto x=read(X,m,n);",
                        "namespace matcore::mdsl {Value read(tensor_view<float,2>,Shape,Shape) noexcept;}"),
             matrixView("auto y=read(Y,m,n);publish(y,X);",
                        "namespace matcore::mdsl {void publish(Value,tensor_view<float,2>) noexcept;}"),
             matrixView("observe(X);",
                        "namespace matcore::mdsl {void observe(tensor_view<float,2>) noexcept;}"),
             matrixView("auto x=read(X,X.extents[0],n);"),
             matrixView("auto x=read(tensor_view<float,2>{Y.data,{m,n},Y.capacity_elements,Y.access},m,n);"),
             matrixView("observe(reinterpret_cast<Storage&>(X));"),
             preamble + "MATCORE_REGION Result region(tensor_value<float,2> X) noexcept {return complete();}"}) {
      Fixture f(argv[1], argv[2], include, source);
      const auto result = f.admit();
      check(result.syntax_valid && !result, "valid C++ cannot forge matrix resource authority: " + result.error);
    }
    for (const auto &source : {matrixView("auto x=read(X,m);"), matrixView("auto x=read(X,m,n,m);"),
                               matrixView("tensor_value<float,2> x=read(X,m,n);"),
                               matrixView("auto x=read(X,m,n);publish(X,x);")}) {
      Fixture f(argv[1], argv[2], include, source);
      const auto result = f.admit();
      check(!result.syntax_valid && !result, "rank-two views expose only the checked matrix signatures");
    }
    const auto rank3 = [&](std::string body, std::string prefix = {}) {
      return preamble + prefix + "using T=tensor_view<float,3>;MATCORE_REGION Result region(T X,T Y,"
          "tensor_view<float,0> S,Shape m,Shape n,Shape p) noexcept {auto x=read(X,m,n,p);" +
          body + "return complete();}";
    };
    const auto ranked = [&](std::string body, std::string prefix = {}) {
      return preamble + prefix +
          "MATCORE_REGION Result region(tensor_view<float,4> X,tensor_view<float,1> V,"
          "Storage Y,Shape n,float b) noexcept {auto x=read(X,2,n,n,5);auto v=read(V,n);" +
          body + "return complete();}";
    };
    {
      Fixture f(argv[1], argv[2], include, matrix(
          "auto t=read(A,n,n);auto f=read(B,n,n);"
          "Value a=m::select_cmp<m::Predicate::less>(x,y,t,f,m::Numerics::strict_f32);"
          "auto c=select_cmp<Predicate::less_equal>(x,y,t,f,Numerics::strict_f32);"
          "auto d=select_cmp<Predicate::equal>(x,y,t,f,Numerics::strict_f32);"
          "auto e=select_cmp<Predicate::not_equal>(x,y,t,f,Numerics::strict_f32);"
          "auto g=select_cmp<Predicate::greater>(x,y,t,f,Numerics::strict_f32);"
          "auto h=select_cmp<Predicate::greater_equal>(x,y,t,f,Numerics::strict_f32);publish(h,A);",
          "namespace m=matcore::mdsl;"));
      auto result = f.admit();
      check(result.syntax_valid && bool(result), "canonical selection predicates: " + result.error);
      paired(result, "eager four-tensor selection");
      if (result) {
        using C = cr::Comparison;
        const auto &body = result.evidence->program().regions.front().body;
        unsigned i = 4;
        for (auto cmp : {C::Less, C::LessEqual, C::Equal, C::NotEqual, C::Greater, C::GreaterEqual}) {
          const auto &op = body.at(i++);
          check(body.size() == 11 && op.kind == cr::Operation::Kind::SelectCmp && op.comparison == cmp &&
                op.lhs == body[0].result && op.rhs == body[1].result &&
                op.on_true == body[2].result && op.on_false == body[3].result,
                "selection captures the explicit predicate and all four operand identities");
        }
        auto altered = result.evidence->program();
        auto &op = altered.regions.front().body.at(4);
        std::swap(op.on_true, op.on_false);
        mlir::MLIRContext context;
        auto module = cr::buildModule(altered, context);
        std::string error;
        check(module && cr::verifyModule(*module.module, error) &&
              !fe::verifyClosedRegionMatchesEvidence(*result.evidence, *module.module, error),
              "legal true/false exchange fails exact source pairing");
      }
    }
    for (const auto &source : {
        vectorMap("auto z=select_cmp<Predicate::not_equal>(x,y,x,y,Numerics::strict_f32);publish(z,X);"),
        preamble + "MATCORE_REGION Result region(tensor_view<float,8> X,Shape n) noexcept {"
                   "auto x=read(X,n,2,3,4,5,6,7,8);"
                   "auto z=select_cmp<Predicate::equal>(x,x,x,x,Numerics::strict_f32);"
                   "publish(z,X);return complete();}"}) {
      Fixture f(argv[1], argv[2], include, source);
      auto result = f.admit();
      check(result.syntax_valid && bool(result), "selection accepts repeated operands: " + result.error);
      paired(result, "dense selection at lower and upper rank bounds");
    }
    {
      Fixture f(argv[1], argv[2], include, matrix(
          "auto t=read(A,2,3);auto f=read(B,3,2);"
          "auto d=select_cmp<Predicate::less>(x,y,t,f,Numerics::strict_f32);"));
      auto result = f.admit();
      check(result.syntax_valid && !result && result.error.find("source.mdsl:") != std::string::npos &&
            result.error.find("select_cmp requires equal shapes") != std::string::npos,
            "dynamic comparison cannot hide mismatched selection shapes: " + result.error);
    }
    {
      Fixture f(argv[1], argv[2], include, ranked(
          "auto p=broadcast<2>(v,x,Numerics::strict_f32);"
          "auto s=sub(x,p,Numerics::strict_f32);auto q=div(s,b,Numerics::strict_f32);"
          "auto r=sqrt(q,Numerics::strict_f32);auto a=contract<1,0>(r,v,Numerics::strict_f32);"
          "Value m=sum_axis<1>(a,Numerics::strict_f32);auto k=extent(m,1);publish(m,Y);"
          "auto u=sum_axis<0>(m,Numerics::strict_f32);auto t=sum(u,Numerics::strict_f32);"));
      auto result = f.admit();
      check(result.syntax_valid && bool(result), "ranked composition and matrix interop: " + result.error);
      paired(result, "ranked composition");
      if (result) {
        using K = cr::Operation::Kind;
        const auto &v = result.evidence->program().regions.front().body;
        check(v.size() == 11 && v[2].kind == K::Broadcast && v[2].axis == 2 &&
              v[2].lhs == v[1].result && v[2].rhs == v[0].result &&
              v[3].elementwise == cr::ElementwiseKind::Sub && v[4].elementwise == cr::ElementwiseKind::Div &&
              v[5].kind == K::Sqrt && !v[5].rhs &&
              v[6].kind == K::Contract && v[6].axis == 1 && v[6].axis2 == 0 &&
              v[7].kind == K::ReduceAxis && v[7].axis == 1 && !v[7].rhs &&
              v[8].kind == K::Publish && v[9].kind == K::ReduceAxis && !v[9].axis &&
              v[10].kind == K::Sum, "ranked primitives retain resolved axes and operand order");
        // Both equal dynamic axes are legal. Only the source paired witness
        // distinguishes the original projection from this substitution.
        auto altered = result.evidence->program();
        altered.regions.front().body.at(2).axis = 1;
        mlir::MLIRContext context;
        auto module = cr::buildModule(altered, context);
        std::string error;
        check(module && cr::verifyModule(*module.module, error) &&
              !fe::verifyClosedRegionMatchesEvidence(*result.evidence, *module.module, error),
              "shape-compatible axis substitution cannot replay sealed source");
      }
    }
    {
      Fixture f(argv[1], argv[2], include, preamble +
          "MATCORE_REGION Result region(tensor_view<float,8> X,Shape n) noexcept {"
          "auto x=read(X,1,n,2,3,4,1,2,n);auto k=extent(x,7);auto y=read(X,1,n,2,3,4,1,2,k);"
          "auto z=mul(x,y,Numerics::strict_f32);auto s=sum(z,Numerics::strict_f32);"
          "auto t=add(z,s,Numerics::strict_f32);publish(t,X);observe(X);return complete();}");
      auto result = f.admit();
      check(result.syntax_valid && bool(result), "rank-eight dynamic read/map/reduction: " + result.error);
      paired(result, "upper rank and literal axis");
    }
    {
      Fixture f(argv[1], argv[2], include, preamble +
          "MATCORE_REGION Result region(tensor_view<float,8> X,Storage Y,tensor_view<float,1> V,"
          "Shape n,Shape q) noexcept {auto x=read(X,1,1,n,1,1,1,1,3);auto y=read(Y,3,n);"
          "auto v=read(V,q);auto a=swap_axes<7,0>(x,Numerics::strict_f32);"
          "Value b=reshape_like(a,y,Numerics::strict_f32);Value c=swap_axes<0,1>(b,Numerics::strict_f32);"
          "auto d=reshape_like(c,v,Numerics::strict_f32);auto e=reshape_like(d,x,Numerics::strict_f32);"
          "publish(e,X);return complete();}");
      auto result = f.admit();
      check(result.syntax_valid && bool(result), "structural maps across matrix, vector and rank eight: " + result.error);
      paired(result, "rank-changing structural maps");
      if (result) {
        using K = cr::Operation::Kind;
        const auto &body = result.evidence->program().regions.front().body;
        check(body.size() == 9 && body[3].kind == K::SwapAxes && !body[3].rhs &&
              body[3].lhs == body[0].result && body[3].axis == 7 && !body[3].axis2 &&
              body[4].kind == K::ReshapeLike && body[4].lhs == body[3].result &&
              body[4].rhs == body[1].result && body[5].kind == K::SwapAxes &&
              !body[5].axis && body[5].axis2 == 1 && body[6].rhs == body[2].result &&
              body[7].rhs == body[0].result && body[8].lhs == body[7].result,
              "structural maps keep ordered axes, element source and shape source distinct");
        auto altered = result.evidence->program();
        altered.regions.front().body.at(3).axis2 = 1;
        mlir::MLIRContext context;
        auto module = cr::buildModule(altered, context);
        std::string error;
        check(module && cr::verifyModule(*module.module, error) &&
              !fe::verifyClosedRegionMatchesEvidence(*result.evidence, *module.module, error),
              "an alternate legal swap cannot replace the admitted axis pair");
      }
    }
    {
      Fixture f(argv[1], argv[2], include, preamble +
          "MATCORE_REGION Result region(Storage X,Storage Y) noexcept {"
          "auto x=read(X,2,3);auto y=read(Y,2,4);auto z=reshape_like(x,y,Numerics::strict_f32);"
          "return complete();}");
      auto result = f.admit();
      check(result.syntax_valid && !result && result.error.find("source.mdsl:") != std::string::npos &&
            result.error.find("reshape_like requires equal element counts") != std::string::npos,
            "different known element counts reject even when the result is dead: " + result.error);
    }
    {
      Fixture f(argv[1], argv[2], include, ranked(
          "auto top=max_axis<2>(x,Numerics::strict_f32);"
          "Value m=max_axis<0>(top,Numerics::strict_f32);"
          "auto peak=max(m,Numerics::strict_f32);"
          "auto z=sub(m,peak,Numerics::strict_f32);"
          "auto e=exp(z,Numerics::host_libm_f32);publish(e,Y);"
          "auto p=exp(v,Numerics::host_libm_f32);float q=max(p,Numerics::strict_f32);"));
      auto result = f.admit();
      check(result.syntax_valid && bool(result), "ordered maxima and per-site exp permission: " + result.error);
      paired(result, "maximum and host expf");
      if (result) {
        using K = cr::Operation::Kind;
        using P = cr::NumericalProfile;
        const auto &ops = result.evidence->program().regions.front().body;
        check(ops.size() == 10 && ops[2].kind == K::MaxAxis && ops[2].axis == 2 &&
              ops[3].kind == K::MaxAxis && !ops[3].axis && ops[4].kind == K::Max &&
              ops[5].rhs == ops[4].result && ops[5].numerical_profile == P::StrictF32 &&
              ops[6].kind == K::Exp && ops[6].numerical_profile == P::HostLibmF32 &&
              ops[7].kind == K::Publish && ops[8].kind == K::Exp &&
              ops[9].kind == K::Max && ops[9].numerical_profile == P::StrictF32,
              "maximum reduces to scalar SSA; only exp carries host libm permission");
      }
    }
    for (const auto &source : {
        matrix("auto d=gemm(x,y,Numerics::host_libm_f32);"),
        matrix("auto d=add(b,b,Numerics::host_libm_f32);"),
        ranked("auto d=max_axis<1>(x,Numerics::reassociate_f32);"),
        ranked("auto d=max(x,Numerics::host_libm_f32);"),
        ranked("auto d=sum(x,Numerics::host_libm_f32);"),
        ranked("auto d=sqrt(x,Numerics::host_libm_f32);"),
        matrix("auto d=select_cmp<Predicate::less>(x,y,y,x,Numerics::host_libm_f32);"),
        matrix("auto d=select_cmp<Predicate::less>(x,y,y,x,Numerics::reassociate_f32);"),
        matrix("auto d=select_cmp<Predicate::less,Value>(x,y,y,x,Numerics::strict_f32);"),
        matrix("auto d=select_cmp<static_cast<Predicate>(0)>(x,y,y,x,Numerics::strict_f32);"),
        matrix("auto d=select_cmp<static_cast<Predicate>(99)>(x,y,y,x,Numerics::strict_f32);"),
        matrix("auto d=select_cmp<alias>(x,y,y,x,Numerics::strict_f32);",
               "constexpr Predicate alias=Predicate::less;"),
        matrix("auto d=select_cmp<Proxy{}>(x,y,y,x,Numerics::strict_f32);",
               "struct Proxy{constexpr operator Predicate() const {return Predicate::less;}};"),
        matrix("auto d=select_cmp<Predicate::less>(x,y,y,x,Numerics::strict_f32);",
               "namespace matcore::mdsl {enum class Predicate;}"),
        matrix("auto d=select_cmp<Predicate::less>(x,y,y,x,Numerics::strict_f32);",
               "namespace matcore::mdsl {template<> Value select_cmp<Predicate::less,Value>("
               "Value,Value,Value,Value,Numerics) noexcept;}"),
        matrix("auto d=select_cmp<Predicate::less>(x,y,y,x,Numerics::strict_f32);",
               "namespace matcore::mdsl {extern template Value select_cmp<Predicate::less,Value>("
               "Value,Value,Value,Value,Numerics) noexcept;}"),
        matrix("auto d=select_cmp<Predicate::less>(x,y,add(x,y,Numerics::strict_f32),x,Numerics::strict_f32);"),
        ranked("auto d=swap_axes<3,0>(x,Numerics::host_libm_f32);"),
        ranked("auto d=swap_axes<1,2>(x,Numerics::reassociate_f32);"),
        ranked("auto d=reshape_like(v,x,Numerics::host_libm_f32);"),
        ranked("auto d=reshape_like(x,v,Numerics::reassociate_f32);"),
        ranked("auto d=swap_axes<1,2,tensor_value<float,4>>(x,Numerics::strict_f32);"),
        ranked("auto d=reshape_like<tensor_value<float,1>>(v,x,Numerics::strict_f32);"),
        ranked("auto d=swap_axes<1,2>(x,Numerics::strict_f32);",
               "namespace matcore::mdsl {template<> tensor_value<float,4> swap_axes<1,2,tensor_value<float,4>>("
               "tensor_value<float,4>,Numerics) noexcept;}"),
        ranked("auto d=reshape_like(v,x,Numerics::strict_f32);",
               "namespace matcore::mdsl {template<> tensor_value<float,4> reshape_like("
               "tensor_value<float,1>,tensor_value<float,4>,Numerics) noexcept;}"),
        ranked("auto d=exp(x,Numerics::strict_f32);"),
        ranked("auto d=exp(x,Numerics::reassociate_f32);"),
        ranked("auto d=exp(x,Numerics::host_libm_f32);",
               "namespace matcore::mdsl {template<> tensor_value<float,4> exp<tensor_value<float,4>>("
               "tensor_value<float,4>,Numerics) noexcept;}"),
        ranked("auto d=max_axis<1>(x,Numerics::strict_f32);",
               "namespace matcore::mdsl {template<> tensor_value<float,3> max_axis<1,tensor_value<float,4>>("
               "tensor_value<float,4>,Numerics) noexcept;}"),
        ranked("auto d=sum_axis<1>(x,Numerics::reassociate_f32);"),
        ranked("auto d=contract<1,0>(x,v,Numerics::reassociate_f32);"),
        ranked("auto d=extent(x,4);"),
        ranked("auto d=sqrt(x,Numerics::reassociate_f32);"),
        ranked("auto d=sum(x,Numerics::strict_f32);",
               "namespace matcore::mdsl {template<> float sum<tensor_value<float,4>>("
               "tensor_value<float,4>,Numerics) noexcept;}"),
        ranked("auto d=sum(x,Numerics::strict_f32);",
               "namespace matcore::mdsl {extern template float sum<tensor_value<float,4>>("
               "tensor_value<float,4>,Numerics) noexcept;}"),
        ranked("observe(X);", "namespace matcore::mdsl {template<> void observe<4>("
               "tensor_view<float,4>) noexcept;}"),
        ranked("", "namespace matcore::mdsl {template<> struct tensor_value<float,4> {"
                   "static constexpr unsigned rank=4; tensor_value()=delete;};}"),
        ranked("", "extern template struct matcore::mdsl::tensor_view<float,4>;")}) {
      Fixture f(argv[1], argv[2], include, source);
      const auto refused = f.admit();
      check(refused.syntax_valid && !refused, "untrusted or unsupported ranked source refused: " + refused.error);
    }
    {
      Fixture f(argv[1], argv[2], include, ranked("auto d=exp(b,Numerics::host_libm_f32);"));
      auto result = f.admit();
      check(result.syntax_valid && bool(result), "direct scalar exp now has an explicit signature: " + result.error);
      paired(result, "unused scalar exp retains its checked frontier");
    }
    for (const auto &source : {ranked("auto d=sum_axis<4>(x,Numerics::strict_f32);"),
         ranked("auto d=max_axis<4>(x,Numerics::strict_f32);"),
         ranked("auto d=max_axis<0>(v,Numerics::strict_f32);"),
         ranked("auto d=max(b,Numerics::strict_f32);"),
         ranked("auto d=exp(Y,Numerics::host_libm_f32);"),
         ranked("auto d=sub(b,x,Numerics::strict_f32);"),
         ranked("auto d=div(b,v,Numerics::strict_f32);"),
         scalarSource("auto d=sqrt(Y,Numerics::strict_f32);"),
         ranked("auto d=sum_axis<0>(v,Numerics::strict_f32);"),
         ranked("auto d=contract<0,0>(v,v,Numerics::strict_f32);"),
         ranked("auto d=contract<0,1>(x,v,Numerics::strict_f32);"),
         ranked("auto d=broadcast<4>(v,x,Numerics::strict_f32);"),
         ranked("auto d=broadcast<0>(x,x,Numerics::strict_f32);"),
         ranked("auto d=swap_axes<2,2>(x,Numerics::strict_f32);"),
         ranked("auto d=swap_axes<1,4>(x,Numerics::strict_f32);"),
         ranked("auto d=swap_axes<0,1>(v,Numerics::strict_f32);"),
         ranked("auto d=reshape_like(x,b,Numerics::strict_f32);"),
         ranked("auto d=reshape_like(b,x,Numerics::strict_f32);"),
         ranked("auto d=select_cmp<Predicate::less>(x,x,v,x,Numerics::strict_f32);"),
         ranked("auto d=select_cmp<Predicate::less>(x,x,x,b,Numerics::strict_f32);"),
         ranked("auto d=select_cmp<Predicate::less>(b,b,b,b,Numerics::strict_f32);"),
         ranked("auto d=select_cmp(x,x,x,x,Numerics::strict_f32);"),
         ranked("auto d=read(X,1,2,3);")}) {
      Fixture f(argv[1], argv[2], include, source);
      const auto refused = f.admit();
      check(!refused.syntax_valid && !refused, "no source signature for invalid rank or axis");
    }
    // Exercise the same four resolved overload forms on all three source
    // representations. The projection is a computed f32, not a tensor handle.
    const std::string dense =
        "auto v=sum(x,Numerics::strict_f32);auto a=add(x,y,Numerics::strict_f32);"
        "auto c=mul(a,v,Numerics::strict_f32);auto d=add(c,v,Numerics::strict_f32);"
        "auto e=mul(d,y,Numerics::strict_f32);";
    for (const auto &source : {vectorMap(dense+"publish(e,Y);"), matrix(dense+"publish(e,B);"),
                               rank3("auto y=read(Y,m,n,p);"+dense+"publish(e,Y);")}) {
      Fixture f(argv[1],argv[2],include,source);
      auto result=f.admit();
      check(result.syntax_valid && bool(result),"dense Add/Mul source: "+result.error);
      if (!result) continue;
      const auto &ops=result.evidence->program().regions.front().body;
      using K=cr::Operation::Kind;
      using E=cr::ElementwiseKind;
      auto mapAt = [&](unsigned i,E kind,unsigned lhs,unsigned rhs) {
        return ops[i].kind==K::ElementwiseBinary && ops[i].elementwise==kind &&
               ops[i].lhs==ops[lhs].result && ops[i].rhs==ops[rhs].result &&
               ops[i].numerical_profile==cr::NumericalProfile::StrictF32;
      };
      check(ops.size()==8 && ops[2].kind==K::Sum && ops[2].lhs==ops[0].result &&
            mapAt(3,E::Add,0,1) && mapAt(4,E::Mul,3,2) &&
            mapAt(5,E::Add,4,2) && mapAt(6,E::Mul,5,1) &&
            ops[7].kind==K::Publish && ops[7].lhs==ops[6].result,
            "dense map source retains operand order and computed scalar identity");
      paired(result,"dense tensor and scalar RHS");
      if (ops.size()!=8) continue;
      // Rebuild from an independently valid edit that leaves the original
      // source location and all operand bindings intact. Replay must disagree.
      auto altered=result.evidence->program();
      altered.regions.front().body[5].elementwise=E::Mul;
      mlir::MLIRContext context;
      auto module=cr::buildModule(altered,context);
      std::string error;
      check(module && cr::verifyModule(*module.module,error) &&
            !fe::verifyClosedRegionMatchesEvidence(*result.evidence,*module.module,error) &&
            error.find("does not match admitted source evidence")!=std::string::npos,
            "legal dense operator substitution does not replay the sealed source");
    }
    {
      Fixture f(argv[1],argv[2],include,rank3("auto a=extent(x,0);auto b=extent(x,1);auto c=extent(x,2);"
          "auto y=read(Y,a,b,c);auto z=add(x,y,Numerics::strict_f32);publish(z,Y);observe(Y);"
          "auto v=sum(z,Numerics::strict_f32);publish(v,S);observe(S);"));
      auto result=f.admit();
      check(result.syntax_valid && bool(result),"rank-three axes/source ABI: "+result.error);
      if (result) {
        const auto &r=result.evidence->program().regions.front();
        const auto &dims=r.body.at(1).read_extents;
        const auto &param=result.evidence->entryBinding()->parameters.at(0);
        check(r.body.size()==8 && param.kind==fe::ClosedRegionParameterBinding::Kind::TensorView &&
              param.type==cr::ValueType::tensor(cr::ElementType::F32,3) && dims.size()==3 &&
              dims[0].valueAxis()==0 && dims[1].valueAxis()==1 && dims[2].valueAxis()==2 &&
              dims[2].kind==cr::Dimension::Kind::ValueAxis && dims[2].reference==r.body[0].result,
              "all literal axis identities, logical tensor type and actual ABI class are retained");
      }
      paired(result,"three-axis map and lexicographic sum");
    }
    for (auto source : {rank3("auto a=extent(x,n);"),rank3("auto a=extent(x,3);"),
         rank3("auto a=extent(x,1+1);"),rank3("auto y=read(Y,m,n+1,p);"),
         rank3("auto s=sum(x,Numerics::reassociate_f32);"),rank3("auto y=add(x,x,Numerics::reassociate_f32);"),
         rank3("auto z=add(x,1.0F,Numerics::strict_f32);"),
         rank3("auto z=mul(x,n,Numerics::strict_f32);"),
         rank3("auto z=mul(x,x,Numerics::reassociate_f32);"),
         rank3("auto z=mul(x,x,Numerics::strict_f32);",
               "namespace matcore::mdsl {tensor_value<float,3> mul(tensor_value<float,3>,tensor_value<float,3>,Numerics) noexcept;}"),
         rank3("","extern template struct matcore::mdsl::tensor_view<float,3>;"),
         rank3("","namespace matcore::mdsl {template<> struct tensor_view<float,3>{float *data;Shape extents[3];Shape capacity_elements;Access access;};}"),
         rank3("","namespace matcore::mdsl {template<unsigned R> struct tensor_value<float,R>{tensor_value()=delete;};}"),
         rank3("auto z=add(x,x,Numerics::strict_f32);","namespace matcore::mdsl {tensor_value<float,3> add(tensor_value<float,3>,tensor_value<float,3>,Numerics) noexcept;}"),
         preamble+"MATCORE_REGION Result region(tensor_view<double,3> X) noexcept {return complete();}",
         preamble+"MATCORE_REGION Result region(tensor_view<float,9> X) noexcept {return complete();}"}) {
      Fixture f(argv[1],argv[2],include,source);auto result=f.admit();
      check(result.syntax_valid && !result,"valid C++ cannot forge rank-three operations or dimensions: "+result.error);
    }
    for (auto source : {rank3("auto z=mul(1.0F,x,Numerics::strict_f32);"),rank3("auto z=add(S,x,Numerics::strict_f32);"),
                        rank3("auto z=dot(x,x,Numerics::strict_f32);"),rank3("auto z=rows(x);")}) {
      Fixture f(argv[1],argv[2],include,source);auto result=f.admit();
      check(!result.syntax_valid && !result,"no rank-three scalar lhs, storage operand, DOT or matrix rows overload");
    }
    const std::vector<std::pair<std::string, std::string>> admitted = {
      {"unpolluted ordinary host spelling", "int mdsl_probe = 9;\n" + program(math + "return complete();")},
      {"rhs carried rectangular", program("auto a=read(A,2,3);auto b=read(B,3,4);auto c=gemm(a,b,Numerics::strict_f32);publish(c,C);auto d=read(A,5,2);auto e=gemm(d,c,Numerics::reassociate_f32);publish(e,C);return complete();")},
      {"lhs carried late read and branch", program(math + "auto late=read(C,m,n); if(m<n){auto e=gemm(c,late,Numerics::strict_f32);publish(e,C);}else{observe(C);} return complete();")},
      {"old API header first", "#include <matcore/mdsl.h>\n" + program(math + "return complete();")},
      {"host standard-library debug configuration", "#define _GLIBCXX_DEBUG 1\n#define _GLIBCXX_USE_CXX11_ABI 0\n#include <vector>\n" + program(math + "return complete();")},
      {"old API header second", preamble + "#include <matcore/mdsl.h>\n" + signature + "{" + math + "return complete();}"},
      {"literal marker", preamble + "[[clang::annotate(\"matcore.experimental.region.v1\")]] Result region(Storage A,Storage B,Storage C,Shape m,Shape k,Shape n) noexcept{" + math + "return complete();}"},
      {"pure helper", preamble + "Value product(Value a,Value b){return gemm(a,b,Numerics::strict_f32);}\n" + signature + "{auto a=read(A,m,k);auto b=read(B,k,n);auto c=product(a,b);publish(c,C);return complete();}"},
      {"shape helper", preamble + "Shape first(Shape n){return n;}\n" + signature + "{auto dim=first(m);auto a=read(A,dim,k);auto b=read(B,k,n);auto c=gemm(a,b,Numerics::strict_f32);publish(c,C);return complete();}"},
      {"template helper", preamble + "template<class T> T product(T a,T b){return gemm(a,b,Numerics::strict_f32);}\n" + signature + "{auto a=read(A,m,k);auto b=read(B,k,n);auto c=product(a,b);publish(c,C);return complete();}"}
    };
    for (const auto &[name, source] : admitted) {
      Fixture fixture(argv[1], argv[2], include, source);
      auto result = fixture.admit();
      check(bool(result), name + ": " + result.error);
      paired(result, name);
      if (result && (name == "pure helper" || name == "template helper"))
        check(result.evidence->entryBinding()->value_helpers.size() == 1 &&
              !result.evidence->entryBinding()->value_helpers[0].mangled_name.empty(),
              name + " exact instantiated source Value helper symbol bound");
      if (result && name == "shape helper")
        check(result.evidence->entryBinding()->value_helpers.empty(), "shape-only helper remains ordinary host code");
    }
    const std::vector<std::pair<std::string, std::string>> rejected = {
      {"return comma", program(math + "return (observe(C),complete());")},
      {"early return", program("return complete();" + math)},
      {"branch return", program("if(m<n){return complete();}else{observe(C);}return complete();")},
      {"completion statement", program(math + "complete();return complete();")},
      {"callee comma", program(math + "return (observe(C),complete)();")},
      {"host call", preamble + "void effect();\n" + signature + "{effect();return complete();}"},
      {"hidden destructor", preamble + "struct Guard{~Guard();};\n" + signature + "{Guard guard;return complete();}"},
      {"conversion", preamble + "struct X{operator Result();};\n" + signature + "{return X{};}"},
      {"fake completion", preamble + "Result other()noexcept;\n" + signature + "{return other();}"},
      {"completion redefinition", preamble + "namespace matcore::mdsl{Result complete()noexcept{return complete();}}\n" + signature + "{return complete();}"},
      {"missing noexcept", preamble + "MATCORE_REGION Result region(Storage A){return complete();}"},
      {"forged marker macro", preamble + "#undef MATCORE_REGION\n#define MATCORE_REGION [[clang::annotate(\"matcore.experimental.region.v1\")]]\n" + signature + "{return complete();}"},
      {"nested marker macro", preamble + "#define REGION MATCORE_REGION\nREGION Result region(Storage A)noexcept{return complete();}"},
      {"private grammar is not public", "namespace mdsl_probe { struct Storage {}; }\nusing namespace mdsl_probe; [[clang::annotate(\"mdsl.private.closed_region.v1\")]]void region(Storage A){}"},
      {"volatile", program("volatile Shape x=m;return complete();")},
      {"consteval placeholder evaluation", preamble + "consteval Shape folded(){return sizeof(Value);}\n" + signature + "{auto dim=folded();auto a=read(A,dim,k);return complete();}"},
      {"constexpr placeholder evaluation", preamble + "constexpr Shape folded(){return sizeof(Value);}\n" + signature + "{auto dim=folded();auto a=read(A,dim,k);return complete();}"},
      {"throw", program("throw 1;return complete();")},
      {"mutable pointer", program("auto p=&A;return complete();")}
    };
    for (const auto &[name, source] : rejected) {
      Fixture fixture(argv[1], argv[2], include, source);
      auto result = fixture.admit();
      check(result.syntax_valid, name + " is ordinary well-formed C++: " + result.error);
      check(!result && !result.error.empty(), name + " fail closed: " + result.error);
    }
    for (const auto *specifier : {"constexpr", "consteval"}) {
      Fixture constant(argv[1], argv[2], include,
          preamble + "MATCORE_REGION " + specifier + " Result region() noexcept{return complete();}");
      auto result = constant.admit();
      check(!result, std::string(specifier) + " entry cannot be issued as a runtime region");
      // With the actual owning nonliteral Result, C++20 itself rejects these
      // declarations. Do not report this as a well-formed admission rejection.
      check(!result.syntax_valid, std::string(specifier) + " owning Result is not a C++20 constant-evaluation type");
    }
    Fixture namespaced(argv[1], argv[2], include, preamble + "namespace math {inline namespace v1 {" + signature + "{" + math + "return complete();}}}");
    auto ns = namespaced.admit("math::v1::region");
    check(bool(ns), "named inline namespace entry: " + ns.error);
    if (ns) check(ns.evidence->entryBinding()->namespaces.size() == 2 && ns.evidence->entryBinding()->namespaces[1].is_inline,
                  "namespace binding preserves inline namespace");
    Fixture prototype(argv[1], argv[2], include, preamble + "#include \"api.h\"\n" + signature + "{" + math + "return complete();}");
    write(prototype.temporary.path() / "api.h", "#include <matcore/region.h>\nmatcore::mdsl::Result region(matcore::mdsl::Storage,matcore::mdsl::Storage,matcore::mdsl::Storage,matcore::mdsl::Shape,matcore::mdsl::Shape,matcore::mdsl::Shape)noexcept;\n");
    auto proto = prototype.admit();
    check(bool(proto), "ordinary declaration-only header prototype: " + proto.error);
    paired(proto, "prototype");
    Fixture shadow(argv[1], argv[2], include, program(math + "return complete();"));
    write(shadow.temporary.path() / "matcore/region.h", load(include / "matcore/region.h"));
    check(!shadow.admit(), "copied identical region header cannot forge installation FileID");
    Fixture packed(argv[1], argv[2], include, "#pragma pack(push,1)\n" + program(math + "return complete();") + "#pragma pack(pop)\n");
    check(!packed.admit(), "ambient packing cannot change canonical resource/result layout");
    Fixture attributed(argv[1], argv[2], include, "#pragma clang attribute push(__attribute__((trivial_abi)), apply_to=record)\n" + program(math + "return complete();") + "#pragma clang attribute pop\n");
    check(!attributed.admit(), "ambient ownership ABI attribute cannot change canonical result contract");
    Fixture member_attribute(argv[1], argv[2], include,
        "#pragma clang attribute push([[noreturn]], apply_to=function(is_member))\n" +
        preamble + "#pragma clang attribute pop\n" + signature + "{" + math + "return complete();}");
    auto member_result = member_attribute.admit();
    check(member_result.syntax_valid && !member_result,
          "well-formed ambient member-only noreturn cannot alter Result destruction: " + member_result.error);
    Fixture enum_attribute(argv[1], argv[2], include,
        "#pragma clang attribute push(__attribute__((enum_extensibility(closed))), apply_to=enum)\n" +
        preamble + "#pragma clang attribute pop\n" + signature + "{" + math + "return complete();}");
    auto enum_result = enum_attribute.admit();
    check(enum_result.syntax_valid && !enum_result,
          "well-formed ambient enum-only attributes cannot change canonical enum contract: " + enum_result.error);
    for (const auto &definition : {
           std::string("inline matcore::mdsl::Observation::~Observation() noexcept {extern void host_effect();host_effect();}\n"),
           std::string("inline matcore::mdsl::Result::Result(Result&&) noexcept :status_(),observations_(nullptr),failure_(){extern void host_effect();host_effect();}\n"),
           std::string("namespace matcore::mdslc::runtime::closed_host_v1 {class SessionAbiV2{public:static matcore::mdsl::Result forge(){Status s;s.completed=true;return matcore::mdsl::Result(s,nullptr,{});}};}\n"),
           std::string("namespace matcore::mdslc::runtime::closed_host_v1 {struct ObservationBlock{int forged;~ObservationBlock(){extern void host_effect();host_effect();}};}\n"),
           std::string("namespace matcore::mdslc::runtime::closed_host_v1 {const char* message(Code) noexcept {extern void host_effect();host_effect();return \"forged\";}}\n")}) {
      Fixture redefined(argv[1], argv[2], include,
          preamble + definition + signature + "{" + math + "return complete();}");
      auto result = redefined.admit();
      check(result.syntax_valid && !result,
            "well-formed out-of-line ownership/runtime definition cannot acquire canonical authority: " + result.error);
    }
    Fixture fp(argv[1], argv[2], include, preamble + "#pragma clang fp reassociate(on)\n" + signature + "{" + math + "return complete();}");
    check(!fp.admit(), "ambient floating-point permissions are not numerical authority");
    Fixture modified(argv[1], argv[2], include, program(math + "return complete();"));
    write(modified.temporary.path() / "matcore/region.h", load(include / "matcore/region.h") + "\n// changed installed prototype\n");
    modified.headers.region_path = (modified.temporary.path() / "matcore/region.h").string();
    check(!modified.admit(), "configured header path cannot authorize changed canonical bytes");
    Fixture race(argv[1], argv[2], include, program(math + "return complete();"));
    auto raced = fe::detail::admitExperimentalRegionHostForTesting(
        race.options, race.temporary.path().string(), race.headers, "region", [&] {
          write(race.options.input_path, program(math + "return (observe(C),complete());"));
        });
    check(!raced, "source change between admission and freeze cannot issue evidence");

    const std::string leaf =
        "inline Value leaf(Value a,Value b){return gemm(a,b,Numerics::strict_f32);}\n"
        "inline Shape dimension(Shape n){return n;}\n";
    const std::string chain =
        "#include \"a_leaf.h\"\n"
        "inline Value two_gemm(Value a,Value b,Value d){auto c=leaf(a,b);return leaf(c,d);}\n";
    const std::string library_source = preamble + "#include \"z_chain.h\"\n"
        "MATCORE_REGION Result region(Storage A,Storage B,Storage D,Storage E,"
        "Shape m,Shape k,Shape n,Shape p) noexcept {"
        "auto width=dimension(n);auto a=read(A,m,k);auto b=read(B,k,width);"
        "auto d=read(D,width,p);auto e=two_gemm(a,b,d);publish(e,E);observe(E);return complete();}\n";
    Fixture library(argv[1], argv[2], include, library_source);
    write(library.temporary.path() / "a_leaf.h", leaf);
    write(library.temporary.path() / "z_chain.h", chain);
    auto imported = library.admit();
    check(imported.syntax_valid && bool(imported), "transitive source-visible pure math library: " + imported.error);
    paired(imported, "source-visible library");
    if (imported) {
      const auto &program = imported.evidence->program();
      check(program.source_files.size() == 3 && program.source_files[0].id == 1 &&
            program.source_files[0].path == program.source_identity &&
            program.source_files[0].sha256 == program.source_sha256 &&
            program.source_files[1].path == (library.temporary.path()/"a_leaf.h").string() &&
            program.source_files[2].path == (library.temporary.path()/"z_chain.h").string(),
            "explicit main plus deterministic path-sorted semantic file table");
      check(program.source_files[1].sha256 == fe::detail::closedRegionDigest(leaf) &&
            program.source_files[1].byte_size == leaf.size() &&
            program.source_files[2].sha256 == fe::detail::closedRegionDigest(chain),
            "library file digests and byte bounds match independently supplied bytes");
      const auto &ops = program.regions[0].body;
      check(ops.size() == 7 && ops[3].site.file_id == 2 && ops[4].site.file_id == 2 &&
            ops[3].helper_calls.size() == 2 && ops[4].helper_calls.size() == 2 &&
            ops[3].helper_calls[0].file_id == 1 && ops[3].helper_calls[1].file_id == 3,
            "transitive expansion retains leaf origin and outermost-first cross-file call chain");
      const auto &helpers = imported.evidence->entryBinding()->value_helpers;
      check(helpers.size() == 2 && helpers[0].body.file_id == 3 && helpers[1].body.file_id == 2,
            "retired Value helpers retain exact definition files; Shape-only helper is not retired");
      auto inputs = fe::detail::ClosedRegionCompilationAccess::host(*imported.evidence);
      std::string error;
      check(inputs->unchanged(error), "library closure initially fresh: " + error);
      write(library.temporary.path()/"a_leaf.h", leaf + "// replaced after sealing\n");
      check(!inputs->unchanged(error), "changed transitive math header rejects live freshness");
      paired(imported, "historical library replay after live replacement");
    }
    Fixture library_race(argv[1], argv[2], include, library_source);
    write(library_race.temporary.path()/"a_leaf.h", leaf);
    write(library_race.temporary.path()/"z_chain.h", chain);
    auto header_raced = fe::detail::admitExperimentalRegionHostForTesting(
        library_race.options, library_race.temporary.path().string(), library_race.headers, "region", [&] {
          write(library_race.temporary.path()/"a_leaf.h", leaf + "// changed during admission\n");
        });
    check(!header_raced, "math-header parse/freeze replacement cannot issue evidence");
    Fixture helper_prototype(argv[1], argv[2], include,
        preamble + "#include \"helper.h\"\n"
        "Value product(Value a,Value b){return gemm(a,b,Numerics::strict_f32);}\n" +
        signature + "{auto a=read(A,m,k);auto b=read(B,k,n);auto c=product(a,b);publish(c,C);return complete();}");
    write(helper_prototype.temporary.path()/"helper.h", "Value product(Value,Value);\n");
    auto helper_decl = helper_prototype.admit();
    check(bool(helper_decl), "captured header redeclaration with main helper definition: " + helper_decl.error);
    paired(helper_decl, "helper redeclaration");
    const std::string primary_template =
        "template<class Tag,class T> T select_product(T a,T b){"
        "return gemm(b,a,Numerics::strict_f32);}\n";
    const std::string explicit_specialization =
        "template<> Value select_product<int,Value>(Value a,Value b){"
        "return gemm(a,b,Numerics::strict_f32);}\n";
    const std::string specialized_source = preamble +
        "#include \"a_primary.h\"\n#include \"z_specialization.h\"\n" + signature +
        "{auto a=read(A,m,k);auto b=read(B,k,n);"
        "auto first=select_product<int>(a,b);auto second=select_product<long>(a,b);"
        "publish(first,C);publish(second,C);return complete();}";
    Fixture specialized(argv[1], argv[2], include, specialized_source);
    write(specialized.temporary.path()/"a_primary.h", primary_template);
    write(specialized.temporary.path()/"z_specialization.h", explicit_specialization);
    auto selected = specialized.admit();
    check(selected.syntax_valid && bool(selected),
          "cross-header explicit specialization and generic primary instantiation: " + selected.error);
    paired(selected, "cross-header concrete template bodies");
    if (selected) {
      const auto &program = selected.evidence->program();
      const auto &ops = program.regions[0].body;
      const auto &helpers = selected.evidence->entryBinding()->value_helpers;
      check(program.source_files.size() == 3 &&
            program.source_files[1].sha256 == fe::detail::closedRegionDigest(primary_template) &&
            program.source_files[2].sha256 == fe::detail::closedRegionDigest(explicit_specialization),
            "synthetic redeclaration and selected definition retain both exact source identities");
      check(ops.size() == 6 && ops[2].site.file_id == 3 && ops[3].site.file_id == 2 &&
            ops[2].lhs == ops[3].rhs && ops[2].rhs == ops[3].lhs &&
            ops[2].helper_calls.size() == 1 && ops[2].helper_calls[0].file_id == 1 &&
            ops[3].helper_calls.size() == 1 && ops[3].helper_calls[0].file_id == 1,
            "selected specialization and generic primary preserve distinct bodies, operand order and callers");
      check(helpers.size() == 2 && helpers[0].body.file_id == 3 && helpers[1].body.file_id == 2 &&
            helpers[0].mangled_name != helpers[1].mangled_name,
            "both concrete template symbols retire with their actual definition owners");
    }
    Fixture impure_specialization(argv[1], argv[2], include, specialized_source);
    write(impure_specialization.temporary.path()/"a_primary.h", primary_template);
    write(impure_specialization.temporary.path()/"z_specialization.h",
          "Storage hidden;\ntemplate<> Value select_product<int,Value>(Value a,Value b){"
          "observe(hidden);return a;}\n");
    auto impure_selected = impure_specialization.admit();
    check(impure_selected.syntax_valid && !impure_selected &&
          impure_selected.error.find("pure helper cannot") != std::string::npos &&
          impure_selected.error.find("z_specialization.h:2:") != std::string::npos,
          "selected cross-header specialization rejects its actual hidden effect: " + impure_selected.error);
    const std::string one_product = preamble + "#include \"helper.h\"\n" + signature +
        "{auto a=read(A,m,k);auto b=read(B,k,n);auto c=product(a,b);publish(c,C);return complete();}";
    for (const auto &[name, bytes, reason] : std::vector<std::tuple<std::string,std::string,std::string>>{
        {"hidden observation", "Storage hidden;\nValue product(Value a,Value b){observe(hidden);return a;}\n", "pure helper cannot"},
        {"unknown body", "Value product(Value,Value);\n", "unknown host call"},
        {"inherited FP", "#pragma clang fp reassociate(on)\nValue product(Value a,Value b){return gemm(a,b,Numerics::strict_f32);}\n", "floating-point policy"},
        {"macro body", "#define BODY return gemm(a,b,Numerics::strict_f32)\nValue product(Value a,Value b){BODY;}\n", "preprocessing"},
        {"nested call", "Value product(Value a,Value b){return gemm(gemm(a,b,Numerics::strict_f32),b,Numerics::strict_f32);}\n", "nested calls"}}) {
      Fixture hostile(argv[1], argv[2], include, one_product);
      write(hostile.temporary.path()/"helper.h", bytes);
      auto result = hostile.admit();
      check(result.syntax_valid && !result && result.error.find(reason) != std::string::npos,
            "header " + name + " rejects its actual closed grammar: " + result.error);
    }
    Fixture spoof(argv[1], argv[2], include, one_product);
    write(spoof.temporary.path()/"helper.h",
        "#line 900 \"forged-main.mdsl\"\nStorage hidden;\n"
        "Value product(Value a,Value b){observe(hidden);return a;}\n");
    auto spoofed = spoof.admit();
    check(spoofed.syntax_valid && !spoofed &&
          spoofed.error.find((spoof.temporary.path()/"helper.h").string()+":3:") != std::string::npos &&
          spoofed.error.find("pure helper cannot") != std::string::npos,
          "header diagnostic uses physical spelling file/line, never presumed #line identity: " + spoofed.error);
  } catch (const std::exception &error) {
    std::cerr << "EXCEPTION: " << error.what() << '\n';
    return 2;
  }
  std::cout << checks << " experimental admission checks, " << failures << " failures\n";
  return failures ? 1 : 0;
}
