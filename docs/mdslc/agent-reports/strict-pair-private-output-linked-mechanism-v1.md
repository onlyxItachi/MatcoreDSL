# Both linked contractions lose their per-term accumulator stores

Static inspection of the Release stock DSOs and normal pair objects in `build-fusion` (387b65c) and `build-alias1` (8af58bd), plus the retained native source-private output of the latter's focused test. This is evidence about a code-generation mechanism, not about latency. No ELF was executed by this reviewer.

| Linked stock C-interface wrapper | Producer: A×B→panel | Consumer: panel×D→E |
|---|---|---|
| 387b65c, local wrapper at 0x5100 | Two-term loop stores after each scalar addition at 0x5490/54a6; odd tail stores at 0x54df. | Two-term loop stores at 0x55b0/55c6; odd tail at 0x55ff. |
| 8af58bd, local wrapper at 0x51e0 | Four-term loop 0x5600–564c and scalar remainder 0x5670–5688 have no accumulator store. Both exits reach one write at 0x55a0 per completed nonempty dot. | Four-term loop 0x5780–57cc and remainder 0x57f0–5808 have no accumulator store. Both exits reach one write at 0x5730 per completed nonempty dot. |

The checked Session adapter calls those wrappers directly at 0x91d9 and 0x93e9 respectively. They contain the inlined math; this is not inspection of an uncalled raw leaf. In each new four-term path, the running sum passes through scalar XMM registers in increasing term order, returns to xmm0 at the backedge and continues through the remainder. Separate `mulss`/`addss` instructions remain; there is no FMA, packed reduction or independent partial sum. Initial seed loads and the separate memset fill calls remain. Do not generalize “one final accumulator write” to “only one write in the whole operation.” Alongside the store change, the unroll and remainder structure, register allocation, code size (0x5de→0x709 wrapper bytes), and stack reservation (0xb8→0xf8) change. Elapsed time, if measured, cannot isolate the stores alone.

The old/new stock DSO SHA-256 are `215cc4221b6f924dc029c5532379b054968f8e9c01ab99409abdd3a2cd7cd1b5` / `d4bedc02f1fbaecc0cab599f9b6933e85d55aada63c04f2f74520c396534009a`. Old/new normal object SHA-256 are `c16449759cc5e6472113308c838f0bd5505b3b4b3472472bdc08bfec4b7243a6` / `06f9a47fd581341628bc41b9e8c1a1093d96fc0ca5628ccc42171aed5a7e970f`.

The new focused native artifact at `/tmp/mdslc-native-pair-ztzg8wnz/native-pair.mdslc-private` contains byte-identical LLVM and **complete** object to new stock. The executable needs its binding-derived SONAME; its checked pair call and the private adapter's direct 0x8649→0xc8f0 local-wrapper call are present. The private DSO SHA-256 is `18d8dd2edd46616bf0c5cf1e6f95c8ce48629e00ec4919e37d4345a6147cf209`. Its two final stores are at 0xccb0 and 0xce40. The entire normalized linked wrapper sequence matches new stock (382 non-padding instructions; old stock 325), not merely its two scalar mnemonics. The archived old source-private object and LLVM in the old fusion receipt also match their stock counterparts.

This satisfies the stated two-contraction store-removal mechanism for these artifacts. It does not count dynamically retired instructions, establish a speedup, or waive the separate fresh four-arm ownership/control preflight and timing rules.
