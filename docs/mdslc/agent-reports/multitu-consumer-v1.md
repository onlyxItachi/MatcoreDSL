# Two-region consumer: image orientation and signal selection

[Sources](../../../compiler/examples/multitu/) use only the experimental
public header, ordinary C++20 and x86-64 host FP controls. Build `orient`
and `choose` as separate shared regions from the same installed SDK. Link
the two consumer objects against both DSOs, keeping both loaded. This is
ordinary application composition, not a claim about cross-DSO optimization.

The checked-in tables specify the planar order and the result of selecting
the **original** signal above a calibrated threshold. Every publication
advances one float in the same array; the first region's observation
survives destruction of its Result in another translation unit. Only the
division at frontier 5 in `choose` can reuse its lhs if requested: the
multiply's input is still needed as a selection arm.

Source checks cover the tables, source lines and frontiers. The host requests
downward rounding, a sticky exception, FTZ and supported DAZ, then checks
subnormals, overflow, signed zeros and selected NaN payloads as bits. Six
cases include null empty images, mismatched fallback axes even when empty,
and short planar or final destinations. The latter two `choose` failure
sites must preserve the published and observed scores. Expected output
on success: `PASS` followed by a newline.

No build, link, execution or CI was performed in this assignment. The
integration owner handles the installed-SDK harness and both link orders.
