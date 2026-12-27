#!/usr/bin/env python3
"""Two independently issued libraries, two ordinary Clang TUs and no compiler internals."""
import os
from pathlib import Path
import re
import shutil

import scalar

b1 = scalar.b1
API = """#pragma once
#include <matcore/region.h>
namespace m=matcore::mdsl;
using T=m::tensor_view<float,4>;
m::Result shift(T,float,T) noexcept;
m::Result scale(T,T,float) noexcept;
"""
TU = """#include "api.h"
m::Observation step(T in, T out) {
  auto result = shift(in,2.0f,out);
  if (!result || result.publication_count()!=1 || result.observation_count()!=1) return {};
  return result.observation(0);
}
"""
APP = """#include "api.h"
#include <utility>
m::Observation step(T,T);
int main() {
  float a[]={3,4}, b[]={0,0};
  T input={a,{1,1,1,2},2}, out={b,{1,1,1,2},2,m::Access::read_write};
  auto before=step(input,out);
  if (!before.valid() || b[0]!=1 || b[1]!=2) return 1;
  auto copy=before;
  before={};
  auto current=scale(out,out,4.0f);
  auto moved=std::move(current);
  if (!moved || b[0]!=4 || b[1]!=8 || moved.observation(0).data()[1]!=8) return 2;
  if (copy.rank()!=4 || copy.extent(3)!=2 || copy.data()[0]!=1 || copy.data()[1]!=2) return 3;
  out.capacity_elements=1;
  auto bad=scale(input,out,9.0f);
  if (bad || bad.error()!=m::Error::insufficient_capacity || !bad.message() ||
      bad.failed_frontier()!=3 || !bad.failure_location().file || bad.publication_count()!=0 ||
      b[0]!=4 || b[1]!=8) return 4;
}
"""


def produce(driver, root, name, op, args):
    source = root / (name + ".mdsl")
    source.write_text(f"""#include "api.h"
#if !defined(__PIC__) || defined(__PIE__)
#error missing shared profile in frozen producer
#endif
MATCORE_REGION m::Result {name}({args}) noexcept {{
  auto x=m::read(Input,1,1,1,2);
  auto y=m::{op}(x,value,m::Numerics::strict_f32);
  m::publish(y,Output);
  m::observe(Output);
  return m::complete();
}}
""")
    dest = root / ("lib" + name + ".so")
    argv = [driver, source, "--region", name, *scalar.FLAGS[2:], "--shared-region", "-o", dest]
    b1.cmd(argv)
    bundle = Path(str(dest) + ".mdslc-private")
    fields = b1.fields(bundle / "shared-region.manifest")
    check = b1.require
    check(fields["library_sha256"] == b1.sha(dest) and fields["soname"] == dest.name
          and fields["source_candidate_sha256"] == b1.fields(bundle / "source-pattern.manifest")["dso_sha256"],
          "wrong library receipt")
    symbols = b1.cmd(["nm", "-D", "--defined-only", dest])
    check(fields["entry"] in symbols and "SessionAbi" not in symbols and "__matcore" not in symbols,
          "missing source entry or leaked private symbols")
    check(not any(x.startswith("libmdslc-") for x in b1.needed(dest)), "candidate interposition")
    b1.cmd(argv, refuse="(?i)exist")
    check(fields["library_sha256"] == b1.sha(dest), "clobbered issued DSO")
    return dest, argv


def check_owners(app, sdk, libraries):
    # SONAMEs alone do not identify a policy: e.g. every realization
    # below is named libscore.so. Include paths with spaces in the check.
    loaded = b1.cmd(["ldd", app])

    def owner(name):
        locations = re.findall(r"^\s*" + re.escape(name) + r" => (.+?) \(0x", loaded, re.MULTILINE)
        b1.require(len(locations) == 1, f"{name} has no unique owner in {loaded}")
        return Path(locations[0]).resolve(strict=True)

    for library in libraries:
        b1.require(owner(library.name).samefile(library), "wrong issued library " + library.name)
    if sdk:
        b1.require(owner("libmatcore_runtime.so.0").is_relative_to(sdk),
                   "application did not load relocated runtime")


def external_program(driver, root, clang, sdk):
    # Sources shared with the SDK walkthrough; no generated C++ or private
    # compiler headers. Two independent producers and two ordinary objects.
    example = shutil.copytree(scalar.HERE.parents[1] / "examples" / "multitu", root / "external project")
    libraries = []
    for name in ("orient", "choose"):
        libraries.append(root / ("lib" + name + ".so"))
        b1.cmd([driver, example / (name + ".mdsl"), "--region", name, *scalar.FLAGS[2:],
                "--shared-region", "-o", libraries[-1]])
    objects = []
    for name in ("step", "main"):
        objects.append(root / ("external-" + name + ".o"))
        b1.cmd([*clang, "-O2", "-c", example / (name + ".cpp"), "-o", objects[-1]])
    for order in (libraries, libraries[::-1]):
        exe = root / ("detector-" + order[0].stem)
        b1.cmd([*clang, *objects, *order, "-Xlinker", "-rpath", "-Xlinker", root, "-o", exe])
        b1.require(b1.cmd([exe]) == "PASS\n", "installed multi-TU execution")
        b1.require({lib.name for lib in order} <= set(b1.needed(exe)), "one region did not link")
        check_owners(exe, sdk, order)


def filter_bank(driver, root, clang, sdk):
    """Use the same two ordinary callers against each isolated realization."""
    src = shutil.copytree(scalar.HERE.parents[1] / "examples" / "filter_bank", root / "filter bank")
    callers = {
        "check": "PASS: 10 independent filter-bank cases\n",
        "rounding": "PASS: rounded contraction, ordered axis sum, caller flags and rounding mode\n",
    }
    for name in callers:
        b1.cmd([*clang, "-O2", "-c", src / (name + ".cpp"), "-o", src / (name + ".o")])
    for policy, reuse, projected in (("none", None, None), ("reuse-last-use", "8,9", None),
                                     ("project-broadcast", None, "7"),
                                     ("project-then-reuse", "9", "7")):
        out = root / policy
        out.mkdir()
        lib = out / "libscore.so"
        b1.cmd([driver, src / "score.mdsl", "--region", "score", *scalar.FLAGS[2:],
                "--optimization", policy, "--shared-region", "-o", lib])
        bundle = out / "libscore.so.mdslc-private"
        pattern = b1.fields(bundle / "source-pattern.manifest")
        b1.require(pattern["optimization"] == policy and pattern.get("reuse_lhs_frontiers") == reuse
                   and pattern.get("projected_broadcast_frontiers") == projected,
                   "incorrect filter-bank realization: " + policy)
        receipt = b1.fields(bundle / "shared-region.manifest")
        b1.require(receipt["library_sha256"] == b1.sha(lib) and
                   receipt["source_candidate_sha256"] == pattern["dso_sha256"] ==
                   b1.sha(bundle / pattern["candidate_soname"]),
                   "wrong filter-bank library receipt")
        b1.require(not any(x.startswith("libmdslc-") for x in b1.needed(lib)),
                   "filter bank depends on a replaceable private candidate")
        for name, expected in callers.items():
            exe = out / name
            b1.cmd([*clang, src / (name + ".o"), lib, "-Xlinker", "-rpath", "-Xlinker", out, "-o", exe])
            check_owners(exe, sdk, [lib])
            b1.require(b1.cmd([exe]) == expected, f"{policy} filter-bank {name} failed")


def main():
    driver, root, sdk = scalar.producer("shared")
    (root / "api.h").write_text(API)
    shift, argv = produce(driver, root, "shift", "sub", "T Input,float value,T Output")
    scale, _ = produce(driver, root, "scale", "mul", "T Input,T Output,float value")
    include = sdk / "include" if sdk else scalar.HERE.parents[1] / "include"
    clang = [os.environ["MDSLC_TEST_CXX"], "--no-default-config", "-std=c++20", "-I", include]
    if b1.producer_sanitized(b1.cmd([driver, "--version"])):
        clang.append("-fsanitize=address,undefined")
    objects = []
    for name, body in (("step", TU), ("main", APP)):
        path = root / (name + ".cpp")
        path.write_text(body)
        objects.append(path.with_suffix(".o"))
        b1.cmd([*clang, "-O2", "-c", path, "-o", objects[-1]])
    for first, second in ((shift, scale), (scale, shift)):
        app = root / ("app-" + first.stem)
        b1.cmd([*clang, *objects, first, second, "-Xlinker", "-rpath", "-Xlinker", root, "-o", app])
        b1.cmd([app])
        check_owners(app, sdk, [first, second])
    external_program(driver, root, clang, sdk)
    filter_bank(driver, root, clang, sdk)
    output = root / "librefused.so"
    argv[-1] = output
    for flag in ("-c", "--shared-region"):
        b1.cmd([*argv, flag], refuse="shared-region")
    source = argv[1]
    original = source.read_text()
    source.write_text(original + "\nint extra(){return 7;}\n")
    b1.cmd(argv, refuse="other functions")
    source.write_text(original)
    (root / "api.h").write_text(API.replace("m::Result shift", "int shift"))
    b1.cmd(argv, refuse="(?i)(return type|overload|conflict|source|declaration)")
    b1.require(not output.exists(), "refused shared region was published")


if __name__ == "__main__":
    main()
