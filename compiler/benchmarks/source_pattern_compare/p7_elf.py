"""Read-only classifiers for the two fixed x86-64 ELF outputs. Never link or load."""
import re
import struct

from p7_support import c, e

LEAVES = ("__matcore_strict_gemm_f32_v1", "_mlir_ciface___matcore_strict_gemm_f32_v1")
STAGES = {
    "O": ("f367c78707e4dd67d72537bf5354a1913fdcdd320aaffa2f3d0fa77c81cca012",
          "70a5c9396f73b7351a7bc22dbcbdf276038ae27ab4225d7761535edce0560770"),
    "Q": ("7864ea0110a3567ad29c0f27d8a64369f05fb4f440625d457a4712b8021d3496",
          "646175b20550acccf4c871209a31f57ad8108adac49d3fb5591c6e5449721384")}
DSO_OPS = {
    "O": ["f3908405ec3593b297c9d27d289a9c080a75924e4bb02aff766d5ca61bbe9484",
          "09e3fcfce801d13bf17115944e8af216c83f48f6d16cc63f9e0ae7c56ce1a0a6"],
    "Q": ["35543af2d95bd7b1281dca97ebb6334e5f59680932bfb075c0bce9d391bbebdb",
          "ffa20d8c4987973d15a653fafad1030338fd35532202b95d40ec4cf7512525e7"]}
HOST_OPS = {
    "_ZN12_GLOBAL__N_14Data4callEj": "81d38ca2d5c9188d4e6dc1abfdef3ca6657ca369d130da591a539fba13283d16",
    "_ZN12_GLOBAL__N_18wall_nowEv": "58b081e364cc0fbf7e8d0e888f4bc63098203642b7dda63867cdbc5e4923b088",
    "_ZN12_GLOBAL__N_112p6_aggregateERNS_4DataEijbj":
        "ec4c6f4c18ef3a502a7653d6ff0437344e7300d23b76b6345e4bbd772543950e"}
HOST_BYTES = {
    "_ZN12_GLOBAL__N_14Data4callEj": "9258ecf2ee1966fc0413874c2ad14187022edfe5166e0494f1cd9ce404f6f752",
    "_ZN12_GLOBAL__N_18wall_nowEv": "838920123e65d1e19955e55670aede3ef09abf93ebc3bf9a62e953962044a19f",
    "_ZN12_GLOBAL__N_112p6_aggregateERNS_4DataEijbj":
        "398d64a311a246e1131580163492c7e958600ac4d1d3add9489321f1e8970a34"}


class Elf:
    """Only the x86-64 little-endian section/symbol/RELA tables used in these joins."""
    def __init__(self, path, elf_type):
        c.require(path.stat().st_size <= 16 << 20, "unexpected ELF size")
        self.raw = path.read_bytes()
        c.require(self.raw[:7] == b"\x7fELF\x02\x01\x01", "expected ELF64 LE")
        typ, mach, _, _, _, off, _, _, _, _, stride, count, strs = struct.unpack_from("<HHIQQQI6H", self.raw, 16)
        c.require(typ == elf_type and mach == 62 and stride == 64 and 0 < strs < count and
                  off+count*stride <= len(self.raw), "invalid ELF section table")
        self.sections = [struct.unpack_from("<IIQQQQIIQQ", self.raw, off+i*stride) for i in range(count)]
        self.names = [self.string(strs,s[0]) for s in self.sections]

    def data(self, idx):
        s = self.sections[idx]
        c.require(s[4]+s[5] <= len(self.raw), "ELF section outside file")
        return self.raw[s[4]:s[4]+s[5]]

    def string(self, idx, off):
        raw = self.data(idx)
        c.require(0 <= off < len(raw) and b"\0" in raw[off:], "bad ELF string offset")
        return raw[off:raw.index(0,off)].decode("utf-8")

    def entries(self, name, fmt):
        idx = self.names.index(name); s = self.sections[idx]; stride = struct.calcsize(fmt)
        c.require(s[9] == stride and s[5] % stride == 0, "unrecognized ELF table")
        return [v for v in struct.iter_unpack(fmt,self.data(idx))]

    def symbols(self, table):
        strtab = self.sections[self.names.index(table)][6]
        return [(self.string(strtab,x[0]), *x[1:]) for x in self.entries(table,"<IBBHQQ")]

    def function(self, name):
        [sym] = [s for s in self.symbols(".symtab") if s[0] == name and s[1]&15 == 2]
        sec = self.sections[sym[3]]
        c.require(self.names[sym[3]]==".text" and sec[2]&4 and sym[5]>0, "function outside code")
        lo = sym[4]-sec[3]; raw = self.data(sym[3])
        c.require(0 <= lo <= len(raw)-sym[5], "function out of bounds")
        return sym[4], raw[lo:lo+sym[5]]

    def plt_name(self, addr):
        sec_i = self.names.index(".plt"); sec = self.sections[sec_i]
        off = addr-sec[3]
        c.require(0 <= off <= sec[5]-6 and off % 16 == 0, "not an entry in closed bfd PLT")
        stub = self.data(sec_i)[off:off+6]
        c.exact(stub[:2],b"\xff\x25")
        got = addr+6+int.from_bytes(stub[2:],"little",signed=True)
        [ent] = [x for x in self.entries(".rela.plt","<QQq") if x[0] == got and x[1]&0xffffffff == 7]
        return self.symbols(".dynsym")[ent[1]>>32][0]

    def rip_target(self, address):
        # The reviewed host has only NUL-terminated diagnostics/JSON labels
        # in .rodata and bfd GLOB_DAT symbol slots in .got. Fail on any other
        # use; a different RIP displacement is not an interchangeable target.
        for section in (".rodata", ".got"):
            i=self.names.index(section); s=self.sections[i]
            if s[3]<=address<s[3]+s[5]:
                offset=address-s[3]
                if section==".rodata":
                    return ["string",self.string(i,offset)]
                [r]=[r for r in self.entries(".rela.dyn","<QQq") if r[0]==address]
                c.exact((r[1]&0xffffffff,r[2]),(6,0))
                return ["global",self.symbols(".dynsym")[r[1]>>32][0]]
        raise ValueError("unexpected RIP-relative observer target")


def blocks(text):
    parts = re.split(r"(?m)^([0-9a-f]+) <([^>]+)>:$", text)
    out = {}
    for addr, name, block in zip(parts[1::3],parts[2::3],parts[3::3]):
        c.require(name not in out,"duplicate disassembled function")
        ops = [(int(m[1],16),m[2].strip()) for line in block.splitlines()
               if (m:=re.fullmatch(r"\s*([0-9a-f]+):\s*(.+)",line))]
        c.require(ops and ops[0][0]==int(addr,16) and [a for a,_ in ops]==sorted({a for a,_ in ops}),
                  "disassembly has no ordered instructions")
        out[name]=(int(addr,16),ops)
    return out


def norm(op, host=False):
    if host:
        op = re.sub(r"-?0x[0-9a-f]+\(%rip\)","(%rip)",op).split("#")[0].strip()
    return re.sub(r"0x[0-9a-f]+ (?=<)","",op)


def dso_join(kind, obj_path, dso_path, raw):
    """Require exact ET_REL bytes except relocation fields with proved linked targets."""
    obj, dso = Elf(obj_path,1), Elf(dso_path,3)
    c.exact(e.sha(obj.raw),STAGES[kind][1])
    reloc = obj.entries(".rela.text","<QQq"); syms = obj.symbols(".symtab")
    dis = blocks(raw); c.exact(set(dis),set(LEAVES))
    text = dso.data(dso.names.index(".text"))
    fields = []; used = 0
    for n, name in enumerate(LEAVES):
        a, expected = obj.function(name); b, linked = dso.function(name)
        c.exact(len(linked),len(expected)); c.exact(dis[name][0],b)
        patched = bytearray(expected); targets = []
        for offset,info,addend in reloc:
            if not a<=offset<a+len(expected):
                continue
            target=syms[info>>32][0]; pos=offset-a
            c.require(info&0xffffffff==4 and addend==-4 and 0<pos<=len(linked)-4 and
                      linked[pos-1]==0xe8 and expected[pos:pos+4]==b"\0"*4,
                      "not an unrelocated direct PLT32 call")
            address=b+pos+4+int.from_bytes(linked[pos:pos+4],"little",signed=True)
            if target == "memset":
                c.exact(dso.plt_name(address),"memset")
            else:
                c.exact((kind,name,target),("Q",LEAVES[1],LEAVES[0]))
                c.exact(address,dso.function(LEAVES[0])[0])
            patched[pos:pos+4]=linked[pos:pos+4]; targets.append([pos,target]); used+=1
        c.exact(bytes(patched),linked)
        count=(5,5) if kind=="O" else (5,1)
        c.exact(len(targets),count[n])
        ops_hash=e.sha("\n".join(norm(op) for _,op in dis[name][1]).encode())
        c.exact(ops_hash,DSO_OPS[kind][n])
        fields.append(dict(symbol=name, address=b, bytes=len(linked), sha256=e.sha(linked),
                           normalized_asm=ops_hash, relocations=targets))
    c.exact(used,len(reloc))
    return dict(text_sha256=e.sha(text), text_bytes=len(text), functions=fields)


def host_instructions(elf,addr,body,rows):
    # The actual linked bytes must agree with EVERY instruction shown by
    # objdump, including immediate clock ID, count, branches and moves.
    ops=[]; codes=[]; pc_next=addr
    for pc,rawline in rows:
        m=re.fullmatch(r"((?:[0-9a-f]{2} )*[0-9a-f]{2})\s+([^\s].*)",rawline)
        c.require(m is not None,"host objdump must include actual instruction bytes")
        code=bytes.fromhex(m[1]); op=m[2]; c.exact(pc,pc_next)
        if pc>=addr+len(body):
            c.require("nop" in op.split()[0] and pc+len(code)<=((addr+len(body)+15)&~15),
                      "non-padding bytes after host symbol")
            i=elf.names.index(".text"); pos=pc-elf.sections[i][3]
            c.exact(elf.data(i)[pos:pos+len(code)],code)
        else:
            c.exact(body[pc-addr:pc-addr+len(code)],code)
        pc_next+=len(code)
        ops.append((pc,op))
        if "%rip" in op:
            c.require(len(code)==7 and code[:2] in (b"\x48\x8d",b"\x48\x8b") and
                      (code[2]&0xc7)==5,"unknown RIP-relative observer instruction")
            target=pc_next+int.from_bytes(code[-4:],"little",signed=True)
            codes.append([code[:3].hex(),elf.rip_target(target)])
        elif op.startswith("callq"):
            c.exact((len(code),code[0]),(5,0xe8))
            codes.append(["call",op.split("<")[1].removesuffix(">")])
        else:
            codes.append(code.hex())
    c.require(pc_next>=addr+len(body),"incomplete host function")
    encoded=e.base.digest(codes)
    return ops,encoded


def host_join(binary, nm, asm):
    elf = Elf(binary,3); dis = blocks(asm)
    c.exact(set(dis),set(HOST_OPS))
    symbols = {s[0]:s[4] for s in elf.symbols(".symtab") if s[3] and s[1]&15 == 2}
    results = {}
    for name, expected in HOST_OPS.items():
        lines=[l.split() for l in nm.splitlines() if l.split()[:1]==[name]]
        addr,body=elf.function(name); c.exact(lines,[[name,"t",f"{addr:x}",f"{len(body):x}"]])
        c.exact(dis[name][0],addr)
        ops,encoded=host_instructions(elf,addr,body,dis[name][1])
        c.exact(encoded,HOST_BYTES[name])
        c.exact(e.sha("\n".join(norm(op,True) for _,op in ops).encode()),expected)
        calls = []
        for pc,op in ops:
            if not op.startswith("callq"):
                continue
            m=re.fullmatch(r"callq\s+0x([0-9a-f]+) <([^>]+)>",op)
            c.require(m is not None and 0<=pc-addr<=len(body)-5 and body[pc-addr]==0xe8,
                      "not a joined direct host call")
            to=pc+5+int.from_bytes(body[pc-addr+1:pc-addr+5],"little",signed=True)
            c.exact(to,int(m[1],16))
            dest=m[2]
            if dest.endswith("@plt"):
                c.exact(elf.plt_name(to),dest[:-4])
            else:
                c.exact(symbols[dest],to)
            calls.append(dest)
        results[name]=dict(address=addr, bytes=len(body), raw_sha256=e.sha(body),
                           classifier=expected, qualified_bytes=encoded, direct_calls=calls)
    sec = elf.sections[elf.names.index(".text")]
    return dict(functions=results,text_start=sec[3],text_bytes=sec[5],
                text_sha256=e.sha(elf.data(elf.names.index(".text"))))
