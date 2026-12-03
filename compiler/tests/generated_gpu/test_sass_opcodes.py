"""Hardware-independent regressions for the strict sm_89 object inspection gate."""
from pathlib import Path
import runpy
import unittest


check = runpy.run_path(str(Path(__file__).with_name("object_contract.py")))["check_assembly"]
HEADER = ("code for sm_89\n.target sm_89\nFunction : __matcore_strict_gemm_f32_v1_kernel\n"
          '.headerflags @"EF_CUDA_SM89 EF_CUDA_VIRTUAL_SM(EF_CUDA_SM89)"\n')
FILL = HEADER + "  /*0000*/   STG.E [R2.64], RZ ;     /* 0x000000ff02007986 */\n"
MUL = " /*0010*/ @!P0 FMUL R11, R0, R7;\n"
ADD = " /*0020*/ FADD R11, R10, R11;\n"
GEMM = FILL + MUL + ADD


class SassOpcodeTests(unittest.TestCase):
    def test_positive_real_row_shapes(self):
        check(FILL, "nvvm", "fill")  # No positive arithmetic requirement for fill.
        check(GEMM + "            /* 0x000fc00000000000 */\n..........\n", "nvvm", "gemm")
        check(FILL + " /*0010*/ @UP0 FMUL.RN R0, R1, R2;\n"
                     " /*0020*/ @!PT FADD.RN R0, R1, R2;", "nvvm", "gemm")

    def test_immediate_and_existing_families_in_both_stages(self):
        for stage, base in (("fill", FILL), ("gemm", GEMM)):
            for opcode in ("FFMA32I", "HFMA2_32I", "FFMA", "HFMA2", "HMMA", "IMMA", "MMA"):
                for token in (opcode, "@!P0 " + opcode + ".RN"):
                    with self.subTest(stage=stage, token=token):
                        with self.assertRaisesRegex(ValueError, "forbidden fused/matrix"):
                            check(base + " /*0030*/ " + token + " R0, R1, 0.5, R3;", "nvvm", stage)
            with self.assertRaisesRegex(ValueError, "flush-to-zero"):
                check(base + " /*0030*/ @!UP0 FMUL.RN.FTZ R0, R1, R2;", "nvvm", stage)

    def test_names_outside_opcode_and_modifiers_do_not_forbid(self):
        benign = ('// /*0030*/ FFMA32I R0, R1, R2, R3;\n'
                  ' /* assembly note: HFMA2_32I, HMMA and .FTZ */\n'
                  'label.FFMA32I:\n'
                  ' /*0040*/ @P0 BRA label.FFMA32I; /* HFMA2_32I */\n'
                  ' /*0050*/ BRA label.FTZ; // .FTZ after semicolon\n'
                  'Function : FFMA32I\n')
        check(GEMM + benign, "nvvm", "gemm")

    def test_names_outside_issued_opcode_do_not_supply_math(self):
        for absent, kept in (("FMUL", ADD), ("FADD", MUL)):
            text = (FILL + kept + f" // {absent} R0, R1, R2;\n"
                    f" /*0030*/ BRA label.{absent}; /* {absent} */\n"
                    f" {absent}:\nFunction : {absent}\n"
                    f" /*0000*/ {absent} R0, R1, R2;\n")
            with self.subTest(absent=absent), self.assertRaisesRegex(ValueError, "missing separate"):
                check(text, "nvvm", "gemm")
        with self.assertRaisesRegex(ValueError, "missing instructions"):
            check(HEADER + " // /*0000*/ NOP;", "nvvm", "fill")

    def test_target_and_real_issued_kernel(self):
        with self.assertRaisesRegex(ValueError, "wrong disassembled CUDA target"):
            check(FILL.replace(".target sm_89", ".target sm_80"), "nvvm", "fill")
        with self.assertRaisesRegex(ValueError, "missing instructions"):
            check(FILL.replace("Function : __matcore_strict_gemm_f32_v1_kernel",
                               "Function : other\n // __matcore_strict_gemm_f32_v1_kernel"), "nvvm", "fill")

    def test_malformed_rows_fail_even_after_both_positive_witnesses(self):
        for suffix in ("/*0030*/", "/*0030*/ @X0 FFMA32I R0, R1, 0.5, R3;",
                       "/*0030*/ @U P0 FFMA32I R0, R1, 0.5, R3;",
                       "/*0030*/ @P0", "/*0030*/ @!p0 FFMA32I R0, R1, 0.5, R3;",
                       "/*0030*/ NOP; FFMA32I R0, R1, 0.5, R3;", "/*0030*/ FMUL.",
                       "/*0030*/ ffma32i R0, R1, 0.5, R3;", "/*0030*/ FMUL;",
                       "/*0030*/ FADD R0,,R1;", "/*0030*/ FFMA32I R0, R1, 0.5, R3",
                       "/*00xz*/ @P0 FFMA32I R0, R1, 0.5, R3;"):
            with self.subTest(suffix=suffix), self.assertRaisesRegex(ValueError, "malformed|unrecognized"):
                check(GEMM + suffix, "nvvm", "gemm")


if __name__ == "__main__":
    unittest.main()
